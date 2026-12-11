"""
Rule checks for the battle engine. Each test sets up a tiny custom stage and
places units by hand, so one rule is tested at a time.

Team (front / back): naruto(skill)/gaara(body), sakura(heart)/sasuke(bravery),
kakashi(wisdom)/itachi(heart).
"""

import copy

import numpy as np
import pytest

from config import CONFIG, load_units
from env import enemy_ai
from env.engine import BattleEngine, ATTACKS
from env.geometry import line_hitbox, nearest, dist

UNITS = load_units()
FAR = (6.0, 11.5)  # an enemy parked here cannot reach the allies in one turn (limited movement)

# Most rule tests place units by hand and pass turns with a (0, 0) move, which means
# "stay" only under limited movement. Free movement has its own tests at the bottom.
RULES_CFG = copy.deepcopy(CONFIG)
RULES_CFG["field"]["movement"] = "limited"


def stage_of(*maps):
    """Each map is a list of waves, each wave a list of (unit, pos, cycle_offset) or a dict."""
    out = {"name": "test", "maps": []}
    for m, waves in enumerate(maps):
        wl = []
        for w, wave in enumerate(waves):
            delay = 0
            if isinstance(wave, dict):
                delay, wave = wave["delay"], wave["enemies"]
            wl.append({
                "trigger": "map_start" if w == 0 else "previous_wave_cleared",
                "delay_turns": delay,
                "enemies": [{"unit": u, "pos": list(p), "cycle_offset": o} for u, p, o in wave],
            })
        out["maps"].append({"name": f"m{m}", "waves": wl, "boss_map": m == len(maps) - 1 and len(maps) == 3})
    return out


def make(stage, **overrides):
    """overrides use 'section__key' names, e.g. link__enabled=False."""
    cfg = copy.deepcopy(RULES_CFG)
    for k, v in overrides.items():
        section, key = k.split("__")
        cfg[section][key] = v
    return BattleEngine(cfg, UNITS, stage)


def quiet(stage, **overrides):
    """Engine with link bonus and follow-ups off, for clean damage numbers."""
    overrides.setdefault("link__enabled", False)
    overrides.setdefault("follow_up", dict(CONFIG["follow_up"], enabled=False))
    cfg_fu = overrides.pop("follow_up")
    eng = make(stage, **overrides)
    eng.cfg["follow_up"] = cfg_fu
    return eng


def put(unit, x, y):
    unit.pos = np.array([x, y], dtype=float)


def pass_turn(eng):
    return eng.step(False, (0.0, 0.0), "none")


def events_of(info, kind):
    return [e for e in info["events"] if e["type"] == kind]


# ------------------------------------------------------------------ type chart

def test_type_chart():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    m = eng.element_mult
    assert m("heart", "skill") == 1.5
    assert m("skill", "body") == 1.5
    assert m("body", "heart") == 1.5
    assert m("skill", "heart") == 0.5
    assert m("heart", "body") == 0.5
    assert m("bravery", "wisdom") == 1.5
    assert m("wisdom", "bravery") == 1.5
    assert m("heart", "bravery") == 1.0
    assert m("skill", "skill") == 1.0


def test_damage_rounding_and_floor():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    assert eng._damage(1450, 6.0, 1.5, 1.0) == 13050
    assert eng._damage(1, 1.0, 0.5, 1.0) == 1      # 0.5 rounds up to 1
    assert eng._damage(0.1, 1.0, 0.5, 1.0) == 1    # floor at min_damage
    assert eng._damage(1001, 1.0, 0.5, 1.0) == 501  # 500.5 rounds half up


# ---------------------------------------------------------------------- chakra

def test_chakra_start_and_gain_on_slot_turn():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    # slot 1 already started its turn, so front and back both have 3 + 1
    assert eng.front(0).chakra == 4 and eng.back(0).chakra == 4
    assert eng.front(1).chakra == 3 and eng.back(1).chakra == 3
    # naruto's rasengan costs 5, gaara's sand coffin costs 4
    mask = eng.attack_mask(0)
    assert not mask[ATTACKS.index("ninjutsu")] and not mask[ATTACKS.index("secret")]
    mask = eng.attack_mask(0, switched=True)
    assert mask[ATTACKS.index("ninjutsu")] and not mask[ATTACKS.index("secret")]
    pass_turn(eng)
    assert eng.front(1).chakra == 4 and eng.back(1).chakra == 4
    assert eng.front(0).chakra == 4


def test_chakra_caps_at_max():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    eng.front(1).chakra = 12
    pass_turn(eng)
    assert eng.front(1).chakra == 12  # sakura's max


def test_max_chakra_is_per_character():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    eng.front(0).chakra = 9   # naruto, max 10
    eng.back(0).chakra = 8    # gaara, max 8
    for _ in range(3):
        pass_turn(eng)
    assert eng.front(0).chakra == 10
    assert eng.back(0).chakra == 8


def test_each_unit_pays_its_own_cost():
    eng = quiet(stage_of([[("masked_ninja", (6.0, 3.0), 0)]]))
    eng.enemies[0].hp = 500_000
    eng.front(0).chakra = 0
    eng.step(False, (0, 0), "none")
    eng.front(1).chakra = 12
    eng.step(False, (0, 0), "ninjutsu")  # sakura, cost 6
    assert eng.front(1).chakra == 6
    assert eng.cost(eng.front(1), "secret") == 12
    assert eng.cost(eng.back(0), "ninjutsu") == 4  # gaara


def test_max_chakra_below_secret_cost_is_rejected():
    units = copy.deepcopy(UNITS)
    units["allies"]["sakura"]["max_chakra"] = 6
    with pytest.raises(ValueError):
        BattleEngine(copy.deepcopy(RULES_CFG), units, stage_of([[("sound_ninja", FAR, 0)]]))


def test_secret_spends_all_chakra():
    eng = quiet(stage_of([[("masked_ninja", (3.0, 3.0), 0)]]))
    eng.front(0).chakra = 10
    info = eng.step(False, (0, 0), "secret")
    assert eng.front(0).chakra == 0
    assert info["dealt"] > 0


def test_out_of_reach_attack_spends_no_chakra():
    eng = quiet(stage_of([[("sound_ninja", FAR, 0)]]))
    eng.front(0).chakra = 5
    info = eng.step(False, (0, 0), "ninjutsu")
    assert info["dealt"] == 0
    assert eng.slots[0][0].chakra == 5
    assert events_of(info, "miss")


def test_invalid_attack_raises():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    with pytest.raises(ValueError):
        eng.step(False, (0, 0), "secret")


# ---------------------------------------------------------------------- switch

def test_switch_swaps_partner_and_keeps_position():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    put(eng.front(0), 4.0, 5.0)
    eng.back(0).chakra = 8
    assert not eng.attack_mask(0)[ATTACKS.index("secret")]
    assert eng.attack_mask(0, switched=True)[ATTACKS.index("secret")]
    eng.step(True, (0, 0), "none")
    assert eng.front(0).uid == "gaara" and eng.back(0).uid == "naruto"
    assert np.allclose(eng.front(0).pos, [4.0, 5.0])


def test_switch_only_within_own_slot():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    eng.step(True, (0, 0), "none")
    assert [p[0].uid for p in eng.slots] == ["gaara", "sakura", "kakashi"]


# -------------------------------------------------------------------- movement

def test_move_is_continuous_and_clipped_to_radius():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    put(eng.front(0), 6.0, 6.0)
    eng.step(False, (1.0, 1.0), "none")
    moved = dist(eng.slots[0][0].pos, (6.0, 6.0))
    assert moved == pytest.approx(CONFIG["field"]["ally_move_radius"])

    eng.front(1).pos = np.array([6.0, 6.0])
    eng.step(False, (0.25, -0.1), "none")
    assert np.allclose(eng.slots[1][0].pos, [6.75, 5.7])


def test_move_clamped_to_field():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    put(eng.front(0), 0.5, 0.5)
    eng.step(False, (-1.0, -1.0), "none")
    assert np.allclose(eng.slots[0][0].pos, [0.0, 0.0])


# ------------------------------------------------------------ HP and healing

def test_shared_hp_pool_is_sum_of_all_six():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    expected = sum(UNITS["allies"][u]["hp"] for pair in CONFIG["team"]["slots"] for u in pair)
    assert eng.team_max_hp == expected == eng.team_hp


def test_heal_after_enemy_phase_and_cap():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    heal = int(round(CONFIG["healing"]["after_enemy_phase_frac"] * eng.team_max_hp))
    eng.team_hp = eng.team_max_hp - 2000
    for _ in range(3):
        pass_turn(eng)
    assert eng.team_hp == eng.team_max_hp - 2000 + heal

    eng.team_hp = eng.team_max_hp - 100
    for _ in range(3):
        pass_turn(eng)
    assert eng.team_hp == eng.team_max_hp


def test_turn_order_without_rounds():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    assert not hasattr(eng, "round")
    assert (eng.turn, eng.acting_slot) == (0, 0)
    pass_turn(eng)
    assert (eng.turn, eng.acting_slot) == (1, 1)
    pass_turn(eng)
    assert eng.enemies[0].turns_taken == 0
    pass_turn(eng)
    # enemies acted inside slot 3's step, then slot 1 is up again
    assert eng.enemies[0].turns_taken == 1
    assert (eng.turn, eng.acting_slot, eng.enemy_phases) == (3, 0, 1)


# --------------------------------------------------------------------- damage

def test_basic_attack_uses_element_mult():
    eng = quiet(stage_of([[("sound_ninja", (3.0, 3.0), 0)]]))
    info = eng.step(False, (0, 0), "basic")
    assert info["dealt"] == round(1450 * 1.5)  # skill > body


def test_equal_damage_tie_goes_to_closest_enemy():
    eng = quiet(stage_of([[("rogue_ninja", (3.0, 3.5), 0), ("rogue_ninja", (3.0, 2.9), 0)]]))
    info = eng.step(False, (0, 0), "basic")
    assert events_of(info, "basic")[0]["dst_slot"] == 1


def test_ally_picks_max_damage_target_not_nearest():
    # naruto is skill: neutral on the closer rogue (skill), 1.5x on the farther sound ninja (body)
    eng = quiet(stage_of([[("rogue_ninja", (3.0, 2.8), 0), ("sound_ninja", (3.0, 3.8), 0)]]))
    info = eng.step(False, (0, 0), "basic")
    assert events_of(info, "basic")[0]["dst"] == "sound_ninja"


def test_ally_targeting_ignores_overkill():
    eng = quiet(stage_of([[("rogue_ninja", (3.0, 2.8), 0), ("rogue_ninja", (3.0, 3.8), 0)]]))
    eng.enemies[0].hp = 100
    info = eng.step(False, (0, 0), "basic")
    assert events_of(info, "basic")[0]["dst_slot"] == 1 and info["dealt"] == 1450


def test_ally_area_attack_aims_at_the_clump():
    # gaara ninjutsu: mid reach, small area. One enemy alone and close, two clumped a bit farther.
    eng = quiet(stage_of([[("masked_ninja", (1.5, 3.5), 0),
                           ("masked_ninja", (4.0, 4.5), 0), ("masked_ninja", (4.8, 4.5), 0)]]))
    for e in eng.enemies:
        e.hp = 50_000
    info = eng.step(True, (0, 0), "ninjutsu")
    assert sorted(h["dst_slot"] for h in events_of(info, "ninjutsu")) == [1, 2]


def test_ally_counts_follow_ups_when_choosing():
    # same damage on both rogues, but only the farther one is in sakura's reach for a follow-up
    eng = make(stage_of([[("rogue_ninja", (3.0, 2.8), 0), ("rogue_ninja", (3.0, 3.8), 0)]]),
               link__enabled=False)
    put(eng.front(1), 3.0, 5.5)   # 1.7 from the far rogue, 2.7 from the near one
    put(eng.front(2), 11.0, 0.0)
    info = eng.step(False, (0, 0), "basic")
    assert events_of(info, "basic")[0]["dst_slot"] == 1
    assert len(events_of(info, "follow_up")) == 1


def test_link_bonus_per_nearby_ally():
    eng = quiet(stage_of([[("rogue_ninja", (3.0, 3.0), 0)]]), link__enabled=True)
    put(eng.front(1), 4.0, 2.0)
    put(eng.front(2), 2.0, 2.0)
    info = eng.step(False, (0, 0), "basic")
    assert info["dealt"] == round(1450 * 1.2)  # neutral, two linked allies


# ----------------------------------------------------------------- follow-ups

def test_ally_follow_up_from_ally_in_basic_reach():
    eng = make(stage_of([[("sound_ninja", (3.0, 3.0), 0)]]), link__enabled=False)
    put(eng.front(1), 4.0, 3.0)   # sakura, short reach 2.0, distance 1
    put(eng.front(2), 9.0, 9.0)   # kakashi, too far
    info = eng.step(False, (0, 0), "basic")
    fu = events_of(info, "follow_up")
    assert len(fu) == 1 and fu[0]["src"] == "sakura"
    assert fu[0]["dmg"] == round(0.7 * 1400 * 0.5)  # heart vs body is disadvantaged
    assert info["dealt"] == round(1450 * 1.5) + round(0.7 * 1400 * 0.5)


def test_follow_up_uses_follower_basic_reach():
    eng = make(stage_of([[("sound_ninja", (3.0, 3.0), 0)]]), link__enabled=False)
    put(eng.front(1), 6.0, 3.0)   # sakura short reach 2.0, distance 3, no follow-up
    put(eng.front(2), 6.0, 3.0)   # kakashi mid reach 3.5, distance 3, follows up
    info = eng.step(False, (0, 0), "basic")
    assert [e["src"] for e in events_of(info, "follow_up")] == ["kakashi"]


def test_follow_up_skipped_when_target_dies():
    eng = make(stage_of([[("sound_ninja", (3.0, 3.0), 0), ("sound_ninja", FAR, 0)]]),
               link__enabled=False)
    put(eng.front(1), 4.0, 3.0)
    eng.enemies[0].hp = 100
    info = eng.step(False, (0, 0), "basic")
    assert not events_of(info, "follow_up")


def test_follow_up_only_on_main_target_and_no_chain():
    # gaara ninjutsu: mid reach, small area. Two enemies close together.
    eng = make(stage_of([[("masked_ninja", (3.0, 4.0), 0), ("masked_ninja", (3.6, 4.0), 0)]]),
               link__enabled=False)
    put(eng.front(1), 3.3, 3.0)
    put(eng.front(2), 11.0, 0.0)
    eng.enemies[0].hp = 50_000  # survive the ninjutsu so the follow-up can happen
    info = eng.step(True, (0, 0), "ninjutsu")  # switch gaara in, he inherits (3, 2)
    hits = events_of(info, "ninjutsu")
    assert len(hits) == 2  # area caught both
    fu = events_of(info, "follow_up")
    assert len(fu) == 1 and fu[0]["dst_slot"] == 0  # only the main target, only once


def test_none_action_triggers_no_follow_up():
    eng = make(stage_of([[("sound_ninja", (3.0, 3.0), 0)]]))
    put(eng.front(1), 4.0, 3.0)
    info = pass_turn(eng)
    assert not events_of(info, "follow_up")


def test_enemy_follow_up_on_same_target():
    eng = make(stage_of([[("rogue_ninja", (6.0, 6.0), 0), ("rogue_ninja", (6.5, 6.5), 0)]]))
    put(eng.front(0), 6.0, 5.0)
    put(eng.front(1), 0.0, 0.0)
    put(eng.front(2), 12.0, 0.0)
    pass_turn(eng)
    pass_turn(eng)
    info = pass_turn(eng)  # enemy phase
    basics = events_of(info, "basic")
    fu = events_of(info, "follow_up")
    assert len(basics) == 2 and len(fu) == 2
    assert all(e["dst"] == "naruto" for e in basics + fu)
    atk = UNITS["enemies"]["rogue_ninja"]["atk"]
    assert all(e["dmg"] == round(0.7 * atk) for e in fu)  # skill vs skill, neutral
    assert info["taken"] == 2 * atk + 2 * round(0.7 * atk)


# ------------------------------------------------------------------- enemy AI

def test_nearest_tie_goes_to_lowest_index():
    assert nearest((0, 0), [(1, 0), (0, 1), (-1, 0)]) == 0
    assert nearest((0, 0), [(2, 0), (0, 1), (-1, 0)]) == 1


def test_enemy_targets_nearest_ally_tie_lowest_slot():
    eng = make(stage_of([[("rogue_ninja", (6.0, 6.0), 0)]]))
    put(eng.front(0), 5.0, 6.0)
    put(eng.front(1), 7.0, 6.0)
    put(eng.front(2), 12.0, 0.0)
    plan = enemy_ai.plan_turn(eng.enemies[0], [a.pos for a in eng.on_field()], eng.cfg)
    assert plan["target"] == 0


def test_enemy_moves_toward_target_and_stops_in_reach():
    eng = make(stage_of([[("rogue_ninja", (6.0, 10.0), 0)]]))
    put(eng.front(0), 6.0, 5.0)
    put(eng.front(1), 0.0, 0.0)
    put(eng.front(2), 12.0, 0.0)
    plan = enemy_ai.plan_turn(eng.enemies[0], [a.pos for a in eng.on_field()], eng.cfg)
    assert np.allclose(plan["pos"], [6.0, 8.0])  # moved the full 2.0
    eng.enemies[0].pos = np.array([6.0, 7.0])
    plan = enemy_ai.plan_turn(eng.enemies[0], [a.pos for a in eng.on_field()], eng.cfg)
    assert dist(plan["pos"], (6.0, 5.0)) == pytest.approx(0.8 * 2.0)  # stopped at stop_frac * reach


def test_line_hitbox_slides_toward_second_closest():
    c = line_hitbox((0, 0), [(1.5, 0), (0, 1.5)], 1.0)
    assert abs(c[1]) < 1e-9  # on the line from A1 to A2
    assert dist(c, (0, 0)) <= 1.0 + 1e-9 and dist(c, (1.5, 0)) <= 1.0 + 1e-9


def test_line_hitbox_falls_back_to_third_closest():
    c = line_hitbox((0, 0), [(3.0, 0), (0, 1.5)], 1.0)  # A2 too far to share a hitbox with A1
    assert abs(c[0]) < 1e-9 and dist(c, (0, 1.5)) <= 1.0 + 1e-9


def test_line_hitbox_catches_third_on_second_line_if_possible():
    c = line_hitbox((0, 0), [(1.6, 0), (1.2, 0.6)], 1.0)
    assert abs(c[1]) < 1e-9
    assert all(dist(c, p) <= 1.0 + 1e-9 for p in [(0, 0), (1.6, 0), (1.2, 0.6)])


def test_line_hitbox_stays_on_target_when_nobody_else_fits():
    assert np.allclose(line_hitbox((0, 0), [(5, 0), (0, 5)], 1.0), (0, 0))


def test_enemy_area_attack_catches_clumped_allies():
    eng = make(stage_of([[("white_zetsu", (6.0, 6.0), 2)]]))  # offset 2 = ninjutsu now
    assert enemy_ai.current_action(eng.enemies[0]) == "ninjutsu"
    put(eng.front(0), 6.0, 5.0)
    put(eng.front(1), 7.0, 5.0)
    put(eng.front(2), 12.0, 0.0)
    plan = enemy_ai.plan_turn(eng.enemies[0], [a.pos for a in eng.on_field()], eng.cfg)
    assert plan["target"] == 0 and sorted(plan["hits"]) == [0, 1]


def test_countdowns_and_only_secret_is_telegraphed():
    eng = make(stage_of([[("sound_ninja", FAR, 0), ("pain_deva", FAR, 0)]]))
    sound, pain = eng.enemies
    assert enemy_ai.countdown(sound, "ninjutsu") == 3
    assert enemy_ai.countdown(sound, "secret") is None
    assert enemy_ai.countdown(pain, "secret") == 5
    pain.turns_taken = 5
    assert enemy_ai.countdown(pain, "secret") == 0
    assert eng.telegraph(sound) == {"secret": None}
    assert eng.telegraph(pain) == {"secret": 0}


def test_enemy_misses_when_out_of_reach():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    for _ in range(2):
        pass_turn(eng)
    info = pass_turn(eng)
    assert info["taken"] == 0 and events_of(info, "miss")


# -------------------------------------------------------- waves, maps, episode

def test_next_wave_spawns_when_cleared():
    eng = quiet(stage_of([[("sound_ninja", (3.0, 3.0), 0)], [("rogue_ninja", (6.0, 10.0), 0)]]))
    eng.enemies[0].hp = 1
    info = eng.step(False, (0, 0), "basic")
    assert info["progress"] == "wave"
    assert eng.wave_idx == 1 and eng.enemies[0].uid == "rogue_ninja"
    assert eng.acting_slot == 1  # same round continues


def test_delayed_wave_spawns_after_n_ally_turns():
    eng = quiet(stage_of([[("sound_ninja", (3.0, 3.0), 0)],
                          {"delay": 4, "enemies": [("rogue_ninja", (6.0, 10.0), 0)]}]))
    eng.enemies[0].hp = 1
    info = eng.step(False, (0, 0), "basic")
    assert info["progress"] == "wave_pending"
    for _ in range(3):
        pass_turn(eng)
    assert eng.turn == 4 and eng.wave_idx == 0
    pass_turn(eng)
    assert eng.turn == 5 and eng.wave_idx == 1


def test_map_change_keeps_turn_order_refills_hp_keeps_chakra():
    eng = quiet(stage_of([[("sound_ninja", (3.0, 3.0), 0)]], [[("rogue_ninja", FAR, 0)]]))
    eng.team_hp = 500
    eng.enemies[0].hp = 1
    eng.front(0).chakra = 5
    put(eng.front(1), 9.0, 9.0)
    info = eng.step(False, (0, 0), "ninjutsu")
    assert info["progress"] == "map"
    assert eng.map_idx == 1 and eng.team_hp == eng.team_max_hp
    assert eng.acting_slot == 1 and eng.turn == 1  # slot 2 is simply next, nothing resets
    assert np.allclose(eng.front(1).pos, CONFIG["field"]["ally_start_positions"][1])
    assert eng.front(0).chakra == 0 and eng.back(0).chakra == 4
    assert eng.front(1).chakra == 4  # slot 2 got its normal turn gain


def test_control_chakra_reset_on_map_change():
    eng = quiet(stage_of([[("sound_ninja", (3.0, 3.0), 0)]], [[("rogue_ninja", FAR, 0)]]),
                episode__reset_chakra_on_map_change=True)
    eng.enemies[0].hp = 1
    eng.back(0).chakra = 7
    eng.front(2).chakra = 6
    eng.step(False, (0, 0), "basic")
    assert eng.map_idx == 1
    start = CONFIG["chakra"]["start"]
    assert eng.back(0).chakra == start and eng.front(2).chakra == start
    assert eng.front(1).chakra == start + 1  # slot 2's turn gain comes after the reset


def test_map_cleared_by_slot_3_runs_enemy_phase_on_new_map():
    eng = quiet(stage_of([[("sound_ninja", FAR, 0)]], [[("rogue_ninja", (6.0, 10.0), 0)]]))
    pass_turn(eng)
    pass_turn(eng)
    eng.enemies[0].hp = 1
    put(eng.enemies[0], 9.0, 3.0)
    info = eng.step(False, (0, 0), "basic")
    assert info["progress"] == "map" and eng.map_idx == 1
    assert eng.enemies[0].turns_taken == 1 and eng.acting_slot == 0


def test_boss_entry_chakra_recorded():
    eng = quiet(stage_of([[("sound_ninja", (3.0, 3.0), 0)]],
                         [[("sound_ninja", (3.0, 3.0), 0)]],
                         [[("pain_deva", FAR, 0)]]))
    for slot in range(2):
        eng.enemies[0].hp = 1
        put(eng.enemies[0], *(eng.front(slot).pos + [0.0, 1.0]))
        eng.step(False, (0, 0), "basic")
    assert eng.map_idx == 2 and eng.acting_slot == 2
    # recorded as the boss map starts, before slot 3 gains its turn chakra
    ck = [u.chakra for u in eng.on_field()]
    ck[2] -= CONFIG["chakra"]["gain_per_slot_turn"]
    assert eng.stats["boss_entry_chakra_field"] == pytest.approx(np.mean(ck))


def test_stage_clear_ends_episode():
    eng = quiet(stage_of([[("sound_ninja", (3.0, 3.0), 0)]]))
    eng.enemies[0].hp = 1
    info = eng.step(False, (0, 0), "basic")
    assert info["done"] and info["terminated"] and info["outcome"] == "clear"
    with pytest.raises(RuntimeError):
        pass_turn(eng)


def test_team_wipe_ends_episode():
    eng = quiet(stage_of([[("rogue_ninja", (6.0, 6.0), 0)]]))
    put(eng.front(0), 6.0, 5.0)
    eng.team_hp = 10
    pass_turn(eng)
    pass_turn(eng)
    info = pass_turn(eng)
    assert eng.team_hp == 0
    assert info["outcome"] == "wipe" and info["terminated"]
    assert eng.attack_mask().shape == (4,)  # acting slot still points at a real slot after a wipe


def test_turn_limit_truncates():
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]), episode__max_ally_turns=6)
    # keep the enemy far away so nothing happens
    for _ in range(5):
        eng.enemies[0].pos = np.array(FAR)
        info = pass_turn(eng)
        assert not info["done"]
    eng.enemies[0].pos = np.array(FAR)
    info = pass_turn(eng)
    assert info["truncated"] and not info["terminated"] and info["outcome"] == "timeout"


# --------------------------------------------------------------- whole stage

def greedy_action(eng):
    """Walk at the nearest enemy and use the strongest attack chakra allows."""
    unit = eng.front(eng.acting_slot)
    live = eng.live_enemies()
    if not live:
        return False, (0.0, 0.0), "none"
    tgt = live[nearest(unit.pos, [e.pos for e in live])]
    d = tgt.pos - unit.pos
    n = np.linalg.norm(d)
    move = d / max(n, 1e-9) * min(1.0, max(n - 1.0, 0.0) / CONFIG["field"]["ally_move_radius"])
    mask = eng.attack_mask()
    for k in ("secret", "ninjutsu", "basic"):
        if mask[ATTACKS.index(k)]:
            return False, tuple(move), k


def run_episode(eng, policy):
    eng.reset()
    steps = 0
    while not eng.done:
        eng.step(*policy(eng))
        steps += 1
        assert steps < 10_000
    return eng


def test_full_stage_runs_with_real_data():
    eng = run_episode(BattleEngine(copy.deepcopy(RULES_CFG)), greedy_action)
    assert eng.outcome in ("clear", "wipe", "timeout")
    assert 0 <= eng.team_hp <= eng.team_max_hp


def test_engine_is_deterministic():
    a = run_episode(BattleEngine(copy.deepcopy(RULES_CFG)), greedy_action).stats
    b = run_episode(BattleEngine(copy.deepcopy(RULES_CFG)), greedy_action).stats
    assert a == b


# ------------------------------------------------------------ free movement

def free(stage, **overrides):
    overrides.setdefault("field", dict(RULES_CFG["field"], movement="free"))
    field = overrides.pop("field")
    eng = make(stage, **overrides)
    eng.cfg["field"] = field
    return eng


def test_free_move_is_an_absolute_spot_on_the_field():
    eng = free(stage_of([[("sound_ninja", FAR, 0)]]))
    W, H = eng.cfg["field"]["width"], eng.cfg["field"]["height"]
    assert np.allclose(eng.move_target(np.array([3.0, 2.0]), (1, 1)), [W, H])
    assert np.allclose(eng.move_target(np.array([3.0, 2.0]), (-1, -1)), [0, 0])
    assert np.allclose(eng.move_target(np.array([3.0, 2.0]), (0, 0)), [W / 2, H / 2])
    eng.step(False, (0.5, -0.5), "none")
    assert np.allclose(eng.front(0).pos, [0.75 * W, 0.25 * H])


@pytest.mark.parametrize("movement", ["free", "limited"])
def test_move_action_reaches_the_goal_when_the_rules_allow(movement):
    eng = make(stage_of([[("sound_ninja", FAR, 0)]]))
    eng.cfg["field"]["movement"] = movement
    pos, goal = np.array([3.0, 2.0]), np.array([4.0, 3.5])  # within one limited step
    assert np.allclose(eng.move_target(pos, eng.move_action(pos, goal)), goal, atol=1e-5)
    far = np.array([11.0, 11.0])
    got = eng.move_target(pos, eng.move_action(pos, far))
    if movement == "free":
        assert np.allclose(got, far, atol=1e-5)
    else:
        assert dist(got, pos) == pytest.approx(RULES_CFG["field"]["ally_move_radius"], abs=1e-5)


def test_free_enemy_reaches_its_target_from_anywhere():
    eng = free(stage_of([[("sound_ninja", (11.5, 11.5), 0)]]))
    en = eng.enemies[0]
    plan = enemy_ai.plan_turn(en, [a.pos for a in eng.on_field()], eng.cfg)
    reach = eng.cfg["ranges"]["reach"][en.spec("basic")["reach"]]
    assert plan["target"] is not None
    tgt = eng.on_field()[plan["target"]].pos
    assert dist(plan["pos"], tgt) == pytest.approx(eng.cfg["enemy_ai"]["stop_frac"] * reach)


def test_free_movement_lets_the_nearest_ally_tank_alone():
    # slot 1 stands in front, the others far behind: every enemy hit lands on slot 1
    eng = free(stage_of([[("sound_ninja", (3, 10), 1), ("rogue_ninja", (9, 10), 1)]]))
    for s, spot in enumerate([(6, 8), (2, 0.5), (10, 0.5)]):
        put(eng.front(s), *spot)
    for _ in range(3):
        info = eng.step(False, eng.move_action(eng.front(eng.acting_slot).pos, eng.front(eng.acting_slot).pos), "none")
    hits = [e for e in info["events"] if e["type"] in ("basic", "ninjutsu", "follow_up") and "dst_slot" in e]
    assert hits and all(e["dst_slot"] == 0 for e in hits)


# ------------------------------------------------------------------ road (post-boss chakra bonus)

def _kill_first_enemy_with_everyone_at_zero(eng):
    for pair in eng.slots:
        for u in pair:
            u.chakra = 0
    eng.enemies[0].hp = 1
    put(eng.enemies[0], *(eng.front(0).pos + [0.0, 1.0]))
    eng.step(False, (0, 0), "basic")


def test_boss_kill_gives_plus_two_for_the_next_six_ally_turns():
    eng = quiet(stage_of([[("pain_deva", (3.0, 3.0), 0)]], [[("sound_ninja", FAR, 0)]]))
    _kill_first_enemy_with_everyone_at_zero(eng)
    assert eng.map_idx == 1
    gained = []  # chakra each slot's front unit holds right after its turn starts
    for _ in range(7):
        gained.append((eng.acting_slot, eng.front(eng.acting_slot).chakra))
        pass_turn(eng)
    # slots 2, 3, 1, 2, 3, 1 get +2 twice each, then slot 2 is back to +1
    assert gained == [(1, 2), (2, 2), (0, 2), (1, 4), (2, 4), (0, 4), (1, 5)]
    assert eng.back(1).chakra == 5  # the back unit gets the same bonus
    assert eng.stats["boss_kill_turns"] == [1]


def test_bonus_goes_to_front_and_back_and_respects_max_chakra():
    eng = quiet(stage_of([[("pain_deva", (3.0, 3.0), 0)]], [[("sound_ninja", FAR, 0)]]))
    _kill_first_enemy_with_everyone_at_zero(eng)
    front, back = eng.slots[1]
    assert front.chakra == 2 and back.chakra == 2
    front.chakra = front.max_chakra - 1
    pass_turn(eng)  # slot 2 acts, slot 3 starts with the bonus
    pass_turn(eng)
    pass_turn(eng)  # slot 2 starts again, still inside the 6 bonus turns
    assert front.chakra == front.max_chakra


def test_mid_boss_kill_gives_no_bonus():
    eng = quiet(stage_of([[("masked_ninja", (3.0, 3.0), 0)]], [[("sound_ninja", FAR, 0)]]))
    _kill_first_enemy_with_everyone_at_zero(eng)
    assert eng.front(1).chakra == CONFIG["chakra"]["gain_per_slot_turn"]
    assert eng.bonus_turns == 0 and eng.stats["boss_kill_turns"] == []


def test_every_boss_fight_is_logged_and_turn_cap_scales_with_loops():
    stage = stage_of([[("pain_deva", (3.0, 3.0), 0)]], [[("sound_ninja", (3.0, 3.0), 0)]], [[("kisame", FAR, 0)]])
    stage["loops"] = 2
    eng = quiet(stage)
    assert [b["map"] for b in eng.stats["boss_entries"]] == [0]
    _kill_first_enemy_with_everyone_at_zero(eng)
    for _ in range(2):  # slots 2 and 3 pass
        pass_turn(eng)
    eng.enemies[0].hp = 1
    put(eng.enemies[0], *(eng.front(eng.acting_slot).pos + [0.0, 1.0]))
    eng.step(False, (0, 0), "basic")
    assert eng.map_idx == 2
    assert [b["map"] for b in eng.stats["boss_entries"]] == [0, 2]
    assert len(eng.stats["map_start_chakra"]) == 3
    eng.turn = CONFIG["episode"]["max_ally_turns"]
    pass_turn(eng)
    assert not eng.done  # a 2-loop road gets twice the safety cap


def test_no_bonus_when_the_boss_dies_on_the_last_map():
    eng = quiet(stage_of([[("pain_deva", (3.0, 3.0), 0), ("sound_ninja", FAR, 0)]]))
    _kill_first_enemy_with_everyone_at_zero(eng)
    assert not eng.done and eng.bonus_turns == 0
    assert eng.front(1).chakra == CONFIG["chakra"]["gain_per_slot_turn"]
