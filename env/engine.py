"""
Battle engine for the Blazing simulator.

The game is one continuous sequence of turns, there are no rounds:
slot 1, slot 2, slot 3, enemy phase, slot 1, ... Clearing a wave or a map
never resets that order, the next slot in line just acts on the new field.

One call to step() plays one ally slot's turn: optional switch, move, act.
After slot 3 acts, the same call also runs the enemy phase and the heal.
The engine knows nothing about rewards or observation vectors, that is the
Gymnasium wrapper's job.
"""

import numpy as np

from config import CONFIG, load_units, load_stage
from env import enemy_ai
from env.geometry import EPS, dist, by_distance, hitbox_candidates, in_circle, clip_move

ATTACKS = ("none", "basic", "ninjutsu", "secret")


class Unit:
    def __init__(self, uid, data, side, slot, pos=None, max_chakra=8):
        self.uid = uid
        self.name = data["name"]
        self.element = data["element"]
        self.atk = data["atk"]
        self.max_hp = data["hp"]
        self.hp = data["hp"]  # only tracked for enemies, allies share the team pool
        self.moves = {k: data.get(k) for k in ("basic", "ninjutsu", "secret")}
        self.side = side
        self.slot = slot
        self.pos = np.zeros(2) if pos is None else np.array(pos, dtype=float)
        self.chakra = 0
        self.max_chakra = data.get("max_chakra", max_chakra)
        self.cycle = data.get("cycle", ["basic"])
        self.cycle_offset = 0
        self.turns_taken = 0
        self.boss = data.get("boss", False)

    @property
    def alive(self):
        return self.hp > 0

    def spec(self, kind):
        s = self.moves.get(kind)
        if s is None:
            raise ValueError(f"{self.uid} has no {kind}")
        return s

    def __repr__(self):
        return f"Unit({self.uid}, pos={self.pos.round(2).tolist()}, hp={self.hp}, ck={self.chakra})"


class BattleEngine:
    def __init__(self, cfg=None, units=None, stage=None):
        self.cfg = CONFIG if cfg is None else cfg
        self.units = load_units(self.cfg) if units is None else units
        self.stage = load_stage(self.cfg) if stage is None else stage
        self.lineup = [list(p) for p in self.cfg["team"]["slots"]]
        self._validate()
        self.reset()

    # ------------------------------------------------------------------ setup

    def _validate(self):
        c = self.cfg
        reach, aoe = c["ranges"]["reach"], c["ranges"]["aoe"]

        def check_moves(uid, data, kinds):
            for k in kinds:
                s = data.get(k)
                if s is None:
                    raise ValueError(f"{uid} uses {k} but has no {k} spec")
                if s["reach"] not in reach or s["aoe"] not in aoe:
                    raise ValueError(f"{uid} {k} has unknown range label")

        for pair in self.lineup:
            for uid in pair:
                if uid not in self.units["allies"]:
                    raise ValueError(f"unknown ally {uid}")
                data = self.units["allies"][uid]
                check_moves(uid, data, ("basic", "ninjutsu", "secret"))
                if data.get("max_chakra", c["chakra"]["max"]) < data["secret"].get("cost", c["chakra"]["cost"]["secret"]):
                    raise ValueError(f"{uid} max_chakra is below its secret technique cost")
        for m in self.stage["maps"]:
            for w in m["waves"]:
                for e in w["enemies"]:
                    uid = e["unit"]
                    if uid not in self.units["enemies"]:
                        raise ValueError(f"unknown enemy {uid}")
                    data = self.units["enemies"][uid]
                    check_moves(uid, data, set(data.get("cycle", ["basic"])) | {"basic"})

    def reset(self, stage=None, lineup=None):
        """Start a new battle. A new stage or lineup (list of [front, back] ids) can be swapped in."""
        c = self.cfg
        if stage is not None or lineup is not None:
            self.stage = self.stage if stage is None else stage
            self.lineup = self.lineup if lineup is None else [list(p) for p in lineup]
            self._validate()
        self.slots = []
        for s, pair_ids in enumerate(self.lineup):
            pair = []
            for uid in pair_ids:
                u = Unit(uid, self.units["allies"][uid], "ally", s, max_chakra=c["chakra"]["max"])
                u.chakra = min(c["chakra"]["start"], u.max_chakra)
                pair.append(u)
            self.slots.append(pair)

        self.team_max_hp = sum(u.max_hp for pair in self.slots for u in pair)
        self.team_hp = self.team_max_hp
        self.turn = 0          # ally turns played so far
        self.enemy_phases = 0  # enemy phases played so far
        self.acting_slot = 0
        self.enemies = []
        self.done = False
        self.outcome = None
        self.last_hitboxes = []  # area attacks from the latest step, for the renderer
        self.stats = {
            "damage_dealt": 0,
            "damage_taken": 0,
            "enemy_hits": 0,
            "enemy_hits_on_adv": 0,   # hits that landed on an ally with type advantage over the attacker
            "enemy_area_attacks": 0,
            "allies_caught": 0,       # total allies hit across enemy area attacks
            "switches": 0,
            "map_start_turns": [],
            "boss_entry_chakra_field": None,
            "boss_entry_chakra_all": None,     # averages over characters, so these two can be fractional
            "boss_entry_chakra_each": None,    # per character, always whole numbers
            "boss_spawn_turn": None,
            "boss_entries": [],       # one per boss fight: map, chakra on field / all units, turn
            "boss_kill_turns": [],
            "map_start_chakra": [],   # avg chakra of on-field units when each map starts
            "turns": 0,
        }
        self.bonus_turns = 0  # ally turns left with the post-boss chakra bonus
        self._start_map(0)
        self._begin_slot_turn()
        return self

    # ------------------------------------------------------------- accessors

    def front(self, slot):
        return self.slots[slot][0]

    def back(self, slot):
        return self.slots[slot][1]

    def on_field(self):
        return [pair[0] for pair in self.slots]

    def live_enemies(self):
        return [e for e in self.enemies if e.alive]

    def current_map(self):
        return self.stage["maps"][self.map_idx]

    def element_mult(self, attacker, defender):
        d = self.cfg["damage"]
        adv = self.cfg["type_chart"]["advantage"]
        if [attacker, defender] in adv:
            return d["element_advantage"]
        if [defender, attacker] in adv:
            return d["element_disadvantage"]
        return d["element_neutral"]

    def cost(self, unit, kind):
        """Chakra cost of a move. Per-unit "cost" in units.json, else the config default."""
        if kind in ("none", "basic"):
            return 0
        return unit.spec(kind).get("cost", self.cfg["chakra"]["cost"][kind])

    def attack_mask(self, slot=None, switched=False):
        """Valid attack types for the slot's front (or back, if it would switch in)."""
        if slot is None:
            slot = self.acting_slot
        unit = self.back(slot) if switched else self.front(slot)
        mask = np.zeros(len(ATTACKS), dtype=bool)
        mask[ATTACKS.index("none")] = True
        mask[ATTACKS.index("basic")] = True
        for k in ("ninjutsu", "secret"):
            mask[ATTACKS.index(k)] = unit.moves.get(k) is not None and unit.chakra >= self.cost(unit, k)
        return mask

    def move_target(self, pos, move):
        """Where a move action in [-1, 1]^2 takes a unit standing at pos."""
        f = self.cfg["field"]
        m = np.clip(np.asarray(move, dtype=float), -1.0, 1.0)
        if f["movement"] == "free":
            return np.array([(m[0] + 1) / 2 * f["width"], (m[1] + 1) / 2 * f["height"]])
        r = f["ally_move_radius"]
        return clip_move(pos, m * r, r, f["width"], f["height"])

    def move_action(self, pos, goal):
        """The move action that gets a unit at pos as close to goal as the rules allow."""
        f = self.cfg["field"]
        goal = np.asarray(goal, dtype=float)
        if f["movement"] == "free":
            a = goal / np.array([f["width"], f["height"]]) * 2 - 1
        else:
            d = (goal - np.asarray(pos, dtype=float)) / f["ally_move_radius"]
            n = float(np.linalg.norm(d))
            a = d / n if n > 1.0 else d
        return np.clip(a, -1.0, 1.0).astype(np.float32)

    def telegraph(self, enemy):
        """Countdowns the agent is allowed to see, e.g. {"secret": 2}. None = not in its cycle."""
        return {k: enemy_ai.countdown(enemy, k)
                for k, shown in self.cfg["telegraph"].items() if shown}

    # ------------------------------------------------------------- main step

    def step(self, switch, move, attack):
        """
        Play the acting slot's turn.
        switch: bool, move: (dx, dy) in [-1, 1], attack: one of ATTACKS.
        Returns an info dict with damage dealt/taken this step and any events.
        """
        if self.done:
            raise RuntimeError("episode is over, call reset()")
        c = self.cfg
        slot = self.acting_slot
        info = {"slot": slot, "turn": self.turn, "dealt": 0, "taken": 0, "healed": 0,
                "events": [], "progress": None}
        self.last_hitboxes = []

        if not self.attack_mask(slot, switched=bool(switch))[ATTACKS.index(attack)]:
            raise ValueError(f"attack {attack} is not valid for slot {slot}")

        if switch:
            self._switch(slot)
        unit = self.front(slot)

        unit.pos = self.move_target(unit.pos, move)

        bosses = [e for e in self.enemies if e.boss and e.alive]
        if attack != "none":
            info["dealt"] += self._ally_attack(unit, attack, info["events"])
        self.turn += 1
        if any(not e.alive for e in bosses):
            self.stats["boss_kill_turns"].append(self.turn)
            # only when another map follows, so a normal 3-map stage plays exactly as before
            if self.map_idx + 1 < len(self.stage["maps"]):
                self.bonus_turns = c.get("road", {}).get("boss_bonus_turns", 0)

        progress = self._check_progress()
        info["progress"] = progress
        if progress == "stage":
            self._finish("clear")
        else:
            if progress == "map":
                self._start_map(self.map_idx + 1)
            self._advance(info)

        # the safety cap scales with the number of loops in a road
        if not self.done and self.turn >= c["episode"]["max_ally_turns"] * self.stage.get("loops", 1):
            self._finish("timeout")

        self.stats["damage_dealt"] += info["dealt"]
        self.stats["damage_taken"] += info["taken"]
        info["done"] = self.done
        info["outcome"] = self.outcome
        info["terminated"] = self.outcome in ("clear", "wipe")
        info["truncated"] = self.outcome == "timeout"
        return info

    # ---------------------------------------------------------- turn plumbing

    def _begin_slot_turn(self):
        if self.pending_wave is not None and self.turn >= self.pending_wave[1]:
            self._spawn_wave(self.pending_wave[0])
            self.pending_wave = None
        gain = self.cfg["chakra"]["gain_per_slot_turn"]
        if self.bonus_turns > 0:
            gain = self.cfg["road"]["boss_bonus_gain"]
            self.bonus_turns -= 1
        for u in self.slots[self.acting_slot]:
            u.chakra = min(u.max_chakra, u.chakra + gain)

    def _advance(self, info):
        self.acting_slot += 1
        if self.acting_slot >= self.cfg["team"]["num_slots"]:
            self.acting_slot = 0
            info["taken"] += self._enemy_phase(info["events"])
            self.enemy_phases += 1
            if self.team_hp <= 0:
                self._finish("wipe")
                return
            info["healed"] = self._heal()
        self._begin_slot_turn()

    def _finish(self, outcome):
        self.done = True
        self.outcome = outcome
        self.stats["turns"] = self.turn

    def _heal(self):
        amount = int(round(self.cfg["healing"]["after_enemy_phase_frac"] * self.team_max_hp))
        before = self.team_hp
        self.team_hp = min(self.team_max_hp, self.team_hp + amount)
        return self.team_hp - before

    def _switch(self, slot):
        front, back = self.slots[slot]
        back.pos = front.pos.copy()
        self.slots[slot] = [back, front]
        self.stats["switches"] += 1

    # ------------------------------------------------------- maps and waves

    def _start_map(self, m):
        c = self.cfg
        self.map_idx = m
        self.pending_wave = None
        if c["episode"]["refill_hp_on_map_change"]:
            self.team_hp = self.team_max_hp
        if m > 0 and c["episode"].get("reset_chakra_on_map_change", False):
            for pair in self.slots:
                for u in pair:
                    u.chakra = min(c["chakra"]["start"], u.max_chakra)
        for s, pair in enumerate(self.slots):
            for u in pair:
                u.pos = np.array(c["field"]["ally_start_positions"][s], dtype=float)
        self.stats["map_start_turns"].append(self.turn)
        self.stats["map_start_chakra"].append(float(np.mean([u.chakra for u in self.on_field()])))
        self._spawn_wave(0)

    def _spawn_wave(self, w):
        wave = self.current_map()["waves"][w]
        self.enemies = []
        for i, e in enumerate(wave["enemies"]):
            u = Unit(e["unit"], self.units["enemies"][e["unit"]], "enemy", i, e["pos"])
            u.cycle_offset = e.get("cycle_offset", 0)
            # optional per-spawn stat scaling, used by the stage variation code
            u.max_hp = u.hp = max(1, int(round(u.max_hp * e.get("hp_mult", 1.0))))
            u.atk = max(1, int(round(u.atk * e.get("atk_mult", 1.0))))
            self.enemies.append(u)
        self.wave_idx = w

        # stalling metric: chakra at the moment the boss shows up
        if any(e.boss for e in self.enemies) and self.stats["boss_entry_chakra_field"] is None:
            self.stats["boss_entry_chakra_field"] = float(np.mean([u.chakra for u in self.on_field()]))
            self.stats["boss_entry_chakra_all"] = float(np.mean([u.chakra for p in self.slots for u in p]))
            self.stats["boss_entry_chakra_each"] = {u.uid: u.chakra for p in self.slots for u in p}
            self.stats["boss_spawn_turn"] = self.turn
        entries = self.stats["boss_entries"]
        if any(e.boss for e in self.enemies) and (not entries or entries[-1]["map"] != self.map_idx):
            entries.append({"map": self.map_idx, "turn": self.turn,
                            "chakra_field": float(np.mean([u.chakra for u in self.on_field()])),
                            "chakra_all": float(np.mean([u.chakra for p in self.slots for u in p]))})

    def _check_progress(self):
        """None while enemies remain, otherwise what got unlocked: wave, wave_pending, map or stage."""
        if self.live_enemies() or self.pending_wave is not None:
            return None
        waves = self.current_map()["waves"]
        if self.wave_idx + 1 < len(waves):
            nxt = self.wave_idx + 1
            delay = waves[nxt].get("delay_turns", 0)
            if delay <= 0:
                self._spawn_wave(nxt)
                return "wave"
            self.pending_wave = (nxt, self.turn + delay)
            return "wave_pending"
        if self.map_idx + 1 < len(self.stage["maps"]):
            return "map"
        return "stage"

    # -------------------------------------------------------------- damage

    def _damage(self, atk, move_mult, elem, link):
        d = self.cfg["damage"]
        reductions = 0.0  # passives ignored in v1
        raw = atk * move_mult * elem * link * (1.0 - reductions)
        return max(d["min_damage"], int(np.floor(raw + 0.5)))

    def _link_mult(self, unit):
        lk = self.cfg["link"]
        if not lk["enabled"] or (unit.side == "enemy" and not lk["applies_to_enemies"]):
            return 1.0
        group = self.on_field() if unit.side == "ally" else self.live_enemies()
        n = sum(1 for o in group if o is not unit and dist(o.pos, unit.pos) <= lk["radius"] + EPS)
        return 1.0 + lk["bonus_per_ally"] * n

    def _reach(self, spec):
        return self.cfg["ranges"]["reach"][spec["reach"]]

    def _move_mult(self, unit, kind):
        if kind == "basic":
            return self.cfg["damage"]["move_mult"]["basic"]
        return unit.spec(kind)["mult"]

    # -------------------------------------------------------- ally attacks

    def _ally_hits(self, unit, kind, target, hits):
        """
        Every damage instance this attack would cause, main hits first, then
        follow-ups on the target. Works on a copy of enemy HP so it can be used
        to preview options without changing anything.
        """
        hp = {id(e): e.hp for e in self.enemies}
        move_mult = self._move_mult(unit, kind)
        link = self._link_mult(unit)
        out = []
        for e in hits:
            elem = self.element_mult(unit.element, e.element)
            raw = self._damage(unit.atk, move_mult, elem, link)
            dmg = min(raw, hp[id(e)])
            hp[id(e)] -= dmg
            out.append({"type": kind, "src": unit, "dst": e, "raw": raw, "dmg": dmg, "elem": elem})

        fu = self.cfg["follow_up"]
        if fu["enabled"]:
            for f in self.on_field():
                if f is unit:
                    continue
                if fu["skip_if_target_dead"] and hp[id(target)] <= 0:
                    break
                if dist(f.pos, target.pos) > self._reach(f.spec("basic")) + EPS:
                    continue
                elem = self.element_mult(f.element, target.element) if fu["apply_element"] else 1.0
                link_f = self._link_mult(f) if fu["apply_link"] else 1.0
                raw = self._damage(f.atk, fu["mult"], elem, link_f)
                dmg = min(raw, hp[id(target)])
                hp[id(target)] -= dmg
                out.append({"type": "follow_up", "src": f, "dst": target, "raw": raw, "dmg": dmg, "elem": elem})
        return out

    def _ally_attack(self, unit, kind, events):
        """
        Try every enemy in reach as the target and every hitbox placement that
        still covers it, then use the option with the most damage this turn.
        Ties go to the closest target. Nothing in reach = no attack, no chakra spent.
        """
        spec = unit.spec(kind)
        reach = self._reach(spec)
        radius = self.cfg["ranges"]["aoe"][spec["aoe"]]
        live = self.live_enemies()
        in_reach = [e for e in live if dist(unit.pos, e.pos) <= reach + EPS]
        if not in_reach:
            events.append({"type": "miss", "src": unit.uid, "kind": kind})
            return 0
        in_reach = [in_reach[i] for i in by_distance(unit.pos, [e.pos for e in in_reach])]
        count_fu = self.cfg["ally_targeting"]["count_follow_ups"]

        best, best_score, best_center = None, -1.0, None
        for target in in_reach:
            others = [e for e in live if e is not target]
            centers = [target.pos] if radius <= 0 else hitbox_candidates(target.pos, [o.pos for o in others], radius)
            for c in centers:
                hits = [target] + ([] if radius <= 0 else
                                   [others[i] for i in in_circle(c, [o.pos for o in others], radius)])
                plan = self._ally_hits(unit, kind, target, hits)
                score = sum(h["dmg"] for h in plan if count_fu or h["type"] != "follow_up")
                if score > best_score + EPS:
                    best, best_score, best_center = plan, score, c

        unit.chakra -= self.cost(unit, kind)
        if radius > 0:
            self.last_hitboxes.append({"side": "ally", "src": unit.uid, "kind": kind,
                                       "center": np.array(best_center, dtype=float), "radius": radius})
        dealt = 0
        for h in best:
            e = h["dst"]
            e.hp -= h["dmg"]
            dealt += h["dmg"] if self.cfg["reward"]["cap_dealt_at_enemy_hp"] else h["raw"]
            events.append({"type": h["type"], "src": h["src"].uid, "dst": e.uid, "dst_slot": e.slot,
                           "raw": h["raw"], "dmg": h["dmg"], "elem": h["elem"], "killed": not e.alive})
        return dealt

    # ------------------------------------------------------- enemy attacks

    def _hit_ally(self, src, ally, move_mult, kind, events, use_element=True, use_link=True):
        elem = self.element_mult(src.element, ally.element) if use_element else 1.0
        link = self._link_mult(src) if use_link else 1.0
        raw = self._damage(src.atk, move_mult, elem, link)
        taken = min(raw, self.team_hp)
        self.team_hp -= taken
        adv = self.element_mult(ally.element, src.element) > 1.0
        self.stats["enemy_hits"] += 1
        self.stats["enemy_hits_on_adv"] += int(adv)
        events.append({"type": kind, "src": src.uid, "dst": ally.uid, "dst_slot": ally.slot,
                       "raw": raw, "dmg": taken, "elem": elem, "dst_has_adv": adv})
        return taken

    def _enemy_follow_ups(self, attacker, target, events):
        """Every other enemy with the target in its basic reach hits it for follow_up.mult * ATK."""
        fu = self.cfg["follow_up"]
        if not fu["enabled"]:
            return 0
        total = 0
        for f in self.live_enemies():
            if f is attacker:
                continue
            if fu["skip_if_target_dead"] and self.team_hp <= 0:
                break
            if dist(f.pos, target.pos) > self._reach(f.spec("basic")) + EPS:
                continue
            total += self._hit_ally(f, target, fu["mult"], "follow_up", events,
                                    use_element=fu["apply_element"], use_link=fu["apply_link"])
        return total

    def _enemy_phase(self, events):
        taken = 0
        allies = self.on_field()
        for e in self.enemies:
            if not e.alive:
                continue
            if self.team_hp <= 0:
                break
            plan = enemy_ai.plan_turn(e, [a.pos for a in allies], self.cfg)
            e.pos = plan["pos"]
            e.turns_taken += 1
            if plan["target"] is None:
                events.append({"type": "miss", "src": e.uid, "kind": plan["kind"]})
                continue

            kind = plan["kind"]
            radius = self.cfg["ranges"]["aoe"][e.spec(kind)["aoe"]]
            if radius > 0:
                self.stats["enemy_area_attacks"] += 1
                self.stats["allies_caught"] += len(plan["hits"])
                self.last_hitboxes.append({"side": "enemy", "src": e.uid, "kind": kind,
                                           "center": np.array(plan["center"], dtype=float), "radius": radius})

            move_mult = self._move_mult(e, kind)
            for i in plan["hits"]:
                taken += self._hit_ally(e, allies[i], move_mult, kind, events)
            taken += self._enemy_follow_ups(e, allies[plan["target"]], events)
        return taken
