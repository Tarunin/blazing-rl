"""
Gymnasium wrapper around the battle engine.

One env step = one ally slot's turn. The action is a dict:
    switch: 0 or 1
    attack: index into ATTACKS ("none", "basic", "ninjutsu", "secret")
    move:   (dx, dy) in [-1, 1], scaled by the movement radius

Valid attacks depend on whether the slot switches (the back unit has its own
chakra), so the mask in info["action_mask"]["attack"] has shape (2, 4):
row 0 = attacks if we stay, row 1 = attacks if we switch.
"""

import copy

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from config import CONFIG, load_units, load_stage
from env.engine import BattleEngine, ATTACKS
from env.stage_gen import cut_road, episode_setup


def one_hot(i, n):
    v = [0.0] * n
    v[i] = 1.0
    return v


class BlazingEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 3}

    def __init__(self, cfg=None, stage_id=None, render_mode=None):
        self.cfg = copy.deepcopy(CONFIG) if cfg is None else cfg
        self.units = load_units(self.cfg)
        self.base_stage = load_stage(self.cfg, stage_id)
        self.engine = BattleEngine(self.cfg, self.units, self.base_stage)
        self.render_mode = render_mode

        c = self.cfg
        o = c["observation"]
        self.elements = c["type_chart"]["elements"]
        self.n_slots = c["team"]["num_slots"]
        self.n_maps = o["max_maps"]
        self.max_waves = o["max_waves"]
        self.max_enemies = o["max_enemies"]
        self._check_fits(self.base_stage)

        # characters appear in lineup order (slot 1 first pick, slot 1 second pick, ...)
        # and keep that order all episode, no matter who is currently on the field
        self.char_ids = [uid for pair in self.engine.lineup for uid in pair]
        self.telegraphed = [k for k, shown in c["telegraph"].items() if shown]

        # move features: basic reach, then (reach, aoe, mult) for ninjutsu and secret
        self.move_dim = 7
        n_el = len(self.elements)
        self.global_dim = 1 + self.n_maps + self.max_waves + self.n_slots
        self.char_dim = n_el + 8 + self.move_dim
        self.enemy_dim = 1 + n_el + 6 + self.move_dim + 2 * len(self.telegraphed)
        self.obs_dim = self.global_dim + 6 * self.char_dim + self.max_enemies * self.enemy_dim
        self.relational = o.get("relational", False)
        if self.relational:
            self.obs_dim += 2 * self.n_slots + 2 * 6 + 6 * self.max_enemies
        self.road_features = o.get("road_features", False)
        if self.road_features:
            self.obs_dim += 3  # appended last, so a warm start only has to add input columns

        self.observation_space = spaces.Box(0.0, 1.0, (self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Dict({
            "switch": spaces.Discrete(2),
            "attack": spaces.Discrete(len(ATTACKS)),
            "move": spaces.Box(-1.0, 1.0, (2,), dtype=np.float32),
        })
        self.last_info = None

    # ------------------------------------------------------------ gym API

    def reset(self, seed=None, options=None):
        """options can force {"stage": stage_dict, "lineup": [[front, back], ...]} for this episode."""
        super().reset(seed=seed)
        options = {} if options is None else options
        stage, lineup = episode_setup(self.base_stage, self.np_random, self.cfg, self.units)
        stage = options.get("stage", stage)
        lineup = options.get("lineup", lineup)
        # late start (training only): drop into a later loop of the road with random chakra,
        # so late-road situations show up long before the agent can survive that far
        late = stage.get("loops", 1) > 1 and self.cfg.get("road", {}).get("late_start_prob", 0.0) > 0             and self.np_random.random() < self.cfg["road"]["late_start_prob"]
        if late:
            stage = cut_road(stage, int(self.np_random.integers(1, stage["loops"])))
        self._check_fits(stage)
        self.engine.reset(stage=stage, lineup=lineup)
        if late:
            for pair in self.engine.slots:
                for u in pair:
                    u.chakra = int(self.np_random.integers(0, u.max_chakra + 1))
        self.char_ids = [uid for pair in self.engine.lineup for uid in pair]
        self.episode_return = 0.0
        self.last_info = None
        return self._obs(), self._info()

    def step(self, action):
        e = self.engine
        switch = int(action["switch"])
        attack = ATTACKS[int(action["attack"])]
        move = np.asarray(action["move"], dtype=float)

        invalid = not self._masks["attack"][switch][ATTACKS.index(attack)]
        if invalid:
            if self.cfg["env"]["invalid_attack"] == "raise":
                raise ValueError(f"attack {attack} is masked out")
            attack = "basic"

        out = e.step(bool(switch), move, attack)
        reward = self._reward(out)
        self.episode_return += reward
        self.last_info = out

        info = self._info()
        info.update({"dealt": out["dealt"], "taken": out["taken"], "healed": out["healed"],
                     "events": out["events"], "progress": out["progress"],
                     "outcome": out["outcome"], "invalid_action": invalid})
        if out["done"]:
            info["episode"] = {"return": self.episode_return, **self.episode_stats()}
        return self._obs(), reward, out["terminated"], out["truncated"], info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        from env.render import draw_frame
        return draw_frame(self.engine, self.last_info)

    # ------------------------------------------------------------ helpers

    def _check_fits(self, stage):
        # a road repeats 3-map loops, and the map one-hot shows the position inside the loop
        loop_len = stage.get("loop_len", len(stage["maps"]))
        if loop_len > self.n_maps:
            raise ValueError(f"stage loops over {loop_len} maps, observation.max_maps is {self.n_maps}")
        waves = max(len(m["waves"]) for m in stage["maps"])
        if waves > self.max_waves:
            raise ValueError(f"a map has {waves} waves, observation.max_waves is {self.max_waves}")
        biggest = max(len(w["enemies"]) for m in stage["maps"] for w in m["waves"])
        if biggest > self.max_enemies:
            raise ValueError(f"a wave has {biggest} enemies but observation.max_enemies is {self.max_enemies}")

    def _move_feats(self, u, mult_norm):
        o, rg = self.cfg["observation"], self.cfg["ranges"]
        out = [rg["reach"][u.spec("basic")["reach"]] / o["reach_norm"]]
        for k in ("ninjutsu", "secret"):
            sp = u.moves.get(k)
            out += [0.0, 0.0, 0.0] if sp is None else [
                rg["reach"][sp["reach"]] / o["reach_norm"], rg["aoe"][sp["aoe"]] / o["aoe_norm"], sp["mult"] / mult_norm]
        return out

    def action_masks(self):
        e = self.engine
        return {
            "switch": np.ones(2, dtype=bool),
            "attack": np.stack([e.attack_mask(switched=False), e.attack_mask(switched=True)]),
        }

    def _info(self):
        self._masks = self.action_masks()  # cached so step() can check the action without recomputing
        return {"action_mask": self._masks, "acting_slot": self.engine.acting_slot}

    def _reward(self, out):
        rw = self.cfg["reward"]
        scale = self.engine.team_max_hp
        r = (out["dealt"] - out["taken"]) / scale
        if rw["count_healing"]:
            r += out["healed"] / scale
        if out["outcome"] == "clear":
            r += rw["stage_clear_bonus"]
        elif out["outcome"] == "wipe":
            r += rw["team_wipe_penalty"]
        elif out["outcome"] == "timeout":
            r += rw["turn_limit_penalty"]
        return float(r)

    def episode_stats(self):
        """Behavior metrics for one finished episode: stalling, tanking and spacing."""
        st = self.engine.stats
        phases = max(1, self.engine.enemy_phases)
        return {
            "outcome": self.engine.outcome,
            "clear": self.engine.outcome == "clear",
            "turns": self.engine.turn,
            "maps_reached": self.engine.map_idx + 1,
            "damage_taken_per_enemy_phase": st["damage_taken"] / phases,
            "boss_entry_chakra_field": st["boss_entry_chakra_field"],
            "boss_entry_chakra_all": st["boss_entry_chakra_all"],
            "boss_entry_chakra_each": st["boss_entry_chakra_each"],
            "tank_rate": st["enemy_hits_on_adv"] / st["enemy_hits"] if st["enemy_hits"] else None,
            "allies_per_area_attack": st["allies_caught"] / st["enemy_area_attacks"] if st["enemy_area_attacks"] else None,
            "switches": st["switches"],
            # road metrics (a 3-map stage is a road with one loop)
            "start_map": self.engine.stage.get("first_loop", 0) * self.engine.stage.get("loop_len", 3),
            "maps_cleared": self.engine.map_idx + int(self.engine.outcome == "clear"),
            "bosses_defeated": len(st["boss_kill_turns"]),
            "boss_entries": st["boss_entries"],
            "map_start_chakra": st["map_start_chakra"],
        }

    def _obs(self):
        e = self.engine
        c = self.cfg
        o = c["observation"]
        W, H = c["field"]["width"], c["field"]["height"]
        n_el = len(self.elements)

        x = [e.team_hp / e.team_max_hp]
        x += one_hot(e.map_idx % e.stage.get("loop_len", self.n_maps), self.n_maps)
        x += one_hot(e.wave_idx, self.max_waves)
        x += one_hot(e.acting_slot, self.n_slots)

        units = {u.uid: u for pair in e.slots for u in pair}
        on_field = {u.uid for u in e.on_field()}
        for uid in self.char_ids:
            u = units[uid]
            on = uid in on_field
            x += one_hot(self.elements.index(u.element), n_el)
            x += [
                u.atk / o["atk_norm"],
                u.chakra / u.max_chakra,
                u.max_chakra / o["chakra_norm"],
                float(u.chakra >= e.cost(u, "ninjutsu")),
                float(u.chakra >= e.cost(u, "secret")),
                float(on),
                u.pos[0] / W if on else 0.0,
                u.pos[1] / H if on else 0.0,
            ]
            x += self._move_feats(u, o["ally_mult_norm"])

        for i in range(self.max_enemies):
            if i >= len(e.enemies) or not e.enemies[i].alive:
                x += [0.0] * self.enemy_dim
                continue
            en = e.enemies[i]
            x += [1.0]
            x += one_hot(self.elements.index(en.element), n_el)
            x += [
                en.hp / en.max_hp,
                en.max_hp / o["hp_norm"],
                en.atk / o["atk_norm"],
                en.pos[0] / W,
                en.pos[1] / H,
                float(en.boss),
            ]
            x += self._move_feats(en, o["enemy_mult_norm"])
            tele = e.telegraph(en)
            for k in self.telegraphed:
                cd = tele[k]
                x += [0.0, 0.0] if cd is None else [1.0, min(cd / o["countdown_norm"], 1.0)]

        if self.relational:
            x += self._relational(units)
        if self.road_features:
            x += self._road()
        return np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)

    def _road(self):
        """Where we are on a road: loops left after this one, final-loop flag, post-boss bonus turns left."""
        e, r = self.engine, self.cfg["road"]
        st = e.stage
        loop = st.get("first_loop", 0) + e.map_idx // st.get("loop_len", self.n_maps)
        left = st.get("first_loop", 0) + st.get("loops", 1) - 1 - loop
        return [left / max(1, r["max_loops"] - 1), float(left == 0), e.bonus_turns / max(1, r["boss_bonus_turns"])]

    def _relational(self, units):
        """
        Positioning spelled out, so the network doesn't have to derive it from raw coordinates:
          per on-field slot: share of enemies currently targeting it, distance to the nearest enemy
          per character: damage multiplier dealt to / taken from the main threat
          per enemy: which slot it will hit, distance to that slot, acting unit's multiplier on it,
                     its multiplier on its target
        Multipliers are divided by 1.5, so 0.33 = disadvantage, 0.67 = neutral, 1 = advantage.
        """
        from env.geometry import by_distance, dist
        e = self.engine
        W, H = self.cfg["field"]["width"], self.cfg["field"]["height"]
        diag = float(np.hypot(W, H))
        field = e.on_field()
        live = e.live_enemies()
        n = self.n_slots
        x = []
        targets = [by_distance(en.pos, [a.pos for a in field])[0] for en in live]
        for s in range(n):
            share = sum(t == s for t in targets) / len(live) if live else 0.0
            near = min((dist(field[s].pos, en.pos) for en in live), default=diag)
            x += [share, near / diag]
        if live:
            bosses = [en for en in live if en.boss]
            center = np.mean([a.pos for a in field], axis=0)
            threat = bosses[0] if bosses else live[by_distance(center, [en.pos for en in live])[0]]
        for uid in self.char_ids:
            u = units[uid]
            x += [0.0, 0.0] if not live else [e.element_mult(u.element, threat.element) / 1.5,
                                              e.element_mult(threat.element, u.element) / 1.5]
        actor = e.front(e.acting_slot)
        for i in range(self.max_enemies):
            if i >= len(e.enemies) or not e.enemies[i].alive:
                x += [0.0] * 6
                continue
            en = e.enemies[i]
            t = by_distance(en.pos, [a.pos for a in field])[0]
            x += one_hot(t, n)
            x += [dist(en.pos, field[t].pos) / diag, e.element_mult(actor.element, en.element) / 1.5,
                  e.element_mult(en.element, field[t].element) / 1.5]
        return x
