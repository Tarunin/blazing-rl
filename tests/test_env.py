"""Checks for the Gymnasium wrapper, renderer and baseline agents."""

import copy

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from agents.baselines import RandomAgent, NinjutsuGreedyAgent, SecretGreedyAgent
from config import CONFIG
from env.blazing_env import BlazingEnv
from env.engine import ATTACKS
from evaluate import run_episode


def test_passes_gymnasium_checker():
    check_env(BlazingEnv(), skip_render_check=True)


def test_observation_shape_and_bounds():
    env = BlazingEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)


def test_no_round_or_turn_counter_in_observation():
    env = BlazingEnv()
    obs0, _ = env.reset()
    # passing turns with enemies far away changes nothing but the acting slot
    for e in env.engine.enemies:
        e.pos = np.array([6.0, 11.5])
    stay = {"switch": 0, "attack": 0, "move": np.zeros(2, dtype=np.float32)}
    for _ in range(3):
        for e in env.engine.enemies:
            e.pos = np.array([6.0, 11.5])
        obs, *_ = env.step(stay)
    assert env.engine.turn == 3
    acting = slice(1 + env.n_maps + env.max_waves, env.global_dim)
    assert np.array_equal(obs[acting], obs0[acting])  # back to slot 1


def test_attack_mask_rows_match_switch_choice():
    env = BlazingEnv()
    _, info = env.reset()
    m = info["action_mask"]["attack"]
    assert m.shape == (2, len(ATTACKS))
    # naruto (front, 4 chakra) can't afford rasengan (5), gaara (back, 4) can afford sand coffin (4)
    assert not m[0][ATTACKS.index("ninjutsu")]
    assert m[1][ATTACKS.index("ninjutsu")]


def test_invalid_attack_falls_back_to_basic():
    env = BlazingEnv()
    env.reset()
    _, _, _, _, info = env.step({"switch": 0, "attack": ATTACKS.index("secret"),
                                 "move": np.zeros(2, dtype=np.float32)})
    assert info["invalid_action"]


def test_invalid_attack_can_raise():
    cfg = copy.deepcopy(CONFIG)
    cfg["env"]["invalid_attack"] = "raise"
    env = BlazingEnv(cfg)
    env.reset()
    with pytest.raises(ValueError):
        env.step({"switch": 0, "attack": ATTACKS.index("secret"), "move": np.zeros(2, dtype=np.float32)})


def test_reward_is_damage_balance_plus_terminal_bonus():
    env = BlazingEnv()
    env.reset()
    total, done, info = 0.0, False, None
    agent = NinjutsuGreedyAgent()
    obs, info = env.reset()
    while not done:
        obs, r, term, trunc, info = env.step(agent.act(obs, info, env))
        expected = (info["dealt"] - info["taken"] + info["healed"]) / env.engine.team_max_hp
        if info["outcome"] == "clear":
            expected += CONFIG["reward"]["stage_clear_bonus"]
        elif info["outcome"] == "wipe":
            expected += CONFIG["reward"]["team_wipe_penalty"]
        assert r == pytest.approx(expected)
        total += r
        done = term or trunc
    assert info["episode"]["return"] == pytest.approx(total)


def test_random_agent_episode_finishes_and_never_raises():
    env = BlazingEnv()
    for seed in range(5):
        ep, _ = run_episode(env, RandomAgent(seed), seed=seed)
        assert ep["outcome"] in ("clear", "wipe", "timeout")


def test_random_agent_only_picks_valid_attacks():
    env = BlazingEnv()
    agent = RandomAgent(0)
    obs, info = env.reset()
    for _ in range(60):
        a = agent.act(obs, info, env)
        assert info["action_mask"]["attack"][a["switch"]][a["attack"]]
        obs, r, term, trunc, info = env.step(a)
        assert not info["invalid_action"]
        if term or trunc:
            break


def fixed_cfg(mode="fixed", shuffle=False):
    cfg = copy.deepcopy(CONFIG)
    cfg["variation"]["mode"] = mode
    cfg["variation"]["shuffle_lineup"] = shuffle
    return cfg


def test_fixed_mode_is_deterministic_across_seeds():
    env = BlazingEnv(fixed_cfg())
    a, _ = run_episode(env, NinjutsuGreedyAgent(), seed=0)
    b, _ = run_episode(env, NinjutsuGreedyAgent(), seed=1)
    assert a == b


def spawns(env):
    return [(e["unit"], tuple(e["pos"]), e["cycle_offset"], e["hp_mult"])
            for m in env.engine.stage["maps"] for w in m["waves"] for e in w["enemies"]]


def test_jitter_same_seed_same_stage_new_seed_new_stage():
    env = BlazingEnv(fixed_cfg("jitter"))
    env.reset(seed=3)
    a = spawns(env)
    env.reset(seed=3)
    assert spawns(env) == a
    env.reset(seed=4)
    b = spawns(env)
    assert b != a
    # same enemies in the same waves, only the details move
    assert [x[0] for x in a] == [x[0] for x in b]
    lo, hi = 1 - CONFIG["variation"]["stat_jitter"], 1 + CONFIG["variation"]["stat_jitter"]
    assert all(lo <= x[3] <= hi for x in b)
    assert all(x[1][1] >= CONFIG["variation"]["min_spawn_y"] for x in b)


def test_jitter_leaves_the_base_stage_alone():
    env = BlazingEnv(fixed_cfg("jitter"))
    before = copy.deepcopy(env.base_stage)
    env.reset(seed=0)
    assert env.base_stage == before


def test_stat_jitter_reaches_the_engine():
    env = BlazingEnv(fixed_cfg("jitter"))
    env.reset(seed=0)
    spec = env.engine.current_map()["waves"][0]["enemies"][0]
    en = env.engine.enemies[0]
    base = env.units["enemies"][spec["unit"]]
    assert en.max_hp == round(base["hp"] * spec["hp_mult"])
    assert en.atk == round(base["atk"] * spec["atk_mult"])


def test_procedural_stages_are_valid_and_varied():
    env = BlazingEnv(fixed_cfg("procedural"))
    bosses = set()
    for seed in range(40):
        obs, _ = env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        st = env.engine.stage
        assert len(st["maps"]) == 3
        boss_wave = st["maps"][2]["waves"][-1]["enemies"]
        assert env.units["enemies"][boss_wave[0]["unit"]].get("boss")
        bosses.add(boss_wave[0]["unit"])
    assert bosses == set(CONFIG["variation"]["procedural"]["bosses"])


def test_random_agent_survives_procedural_stages():
    env = BlazingEnv(fixed_cfg("procedural", shuffle=True))
    for seed in range(5):
        ep, _ = run_episode(env, RandomAgent(seed), seed=seed)
        assert ep["outcome"] in ("clear", "wipe", "timeout")


def test_shuffled_lineup_is_a_permutation_and_obs_follows_it():
    env = BlazingEnv(fixed_cfg(shuffle=True))
    everyone = sorted(u for p in CONFIG["team"]["slots"] for u in p)
    seen = set()
    for seed in range(10):
        env.reset(seed=seed)
        lineup = env.engine.lineup
        assert sorted(u for p in lineup for u in p) == everyone
        assert env.char_ids == [u for p in lineup for u in p]
        seen.add(tuple(map(tuple, lineup)))
    assert len(seen) > 1


def test_reset_options_force_stage_and_lineup():
    env = BlazingEnv(fixed_cfg("procedural", shuffle=True))
    lineup = [["itachi", "sasuke"], ["gaara", "naruto"], ["sakura", "kakashi"]]
    env.reset(seed=0, options={"stage": env.base_stage, "lineup": lineup})
    assert env.engine.lineup == lineup
    assert env.engine.stage is env.base_stage
    assert env.engine.front(0).uid == "itachi"


def test_render_returns_rgb_frame():
    env = BlazingEnv(render_mode="rgb_array")
    env.reset()
    frame = env.render()
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8


@pytest.mark.parametrize("cls, used, never", [(SecretGreedyAgent, "secret", "ninjutsu"),
                                             (NinjutsuGreedyAgent, "ninjutsu", "secret")])
def test_each_greedy_only_spends_on_its_own_jutsu(cls, used, never):
    env = BlazingEnv(fixed_cfg())
    agent = cls()
    obs, info = env.reset()
    fired, done = 0, False
    while not done:
        e = env.engine
        a = agent.act(obs, info, env)
        unit = e.back(e.acting_slot) if a["switch"] else e.front(e.acting_slot)
        assert ATTACKS[a["attack"]] != never
        if unit.chakra >= e.cost(unit, used):
            assert ATTACKS[a["attack"]] == used
            fired += 1
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
    assert fired > 0


def setup_turn(lineup, element, front_ck=None, back_ck=None):
    env = BlazingEnv(fixed_cfg())
    obs, info = env.reset(options={"lineup": lineup})
    e = env.engine
    for en in e.enemies:
        en.element = element
    if front_ck is not None:
        e.front(0).chakra = front_ck
    if back_ck is not None:
        e.back(0).chakra = back_ck
    return env, env._obs(), env._info()


def test_greedy_switches_out_a_bad_basic_matchup():
    # both stuck on basics, sakura (heart) is weak vs body, naruto (skill) is strong
    env, obs, info = setup_turn([["sakura", "naruto"], ["gaara", "itachi"], ["kakashi", "sasuke"]], "body", 0, 0)
    a = NinjutsuGreedyAgent().act(obs, info, env)
    assert a["switch"] == 1 and ATTACKS[a["attack"]] == "basic"


def test_greedy_keeps_the_better_basic_matchup():
    env, obs, info = setup_turn([["naruto", "sakura"], ["gaara", "itachi"], ["kakashi", "sasuke"]], "body", 0, 0)
    assert NinjutsuGreedyAgent().act(obs, info, env)["switch"] == 0


def test_greedy_switches_to_spend_the_back_units_chakra():
    # neutral matchups, front is out of chakra, back can afford its jutsu
    env, obs, info = setup_turn([["kakashi", "gaara"], ["naruto", "itachi"], ["sakura", "sasuke"]], "wisdom", 0, 8)
    for cls, kind in ((NinjutsuGreedyAgent, "ninjutsu"), (SecretGreedyAgent, "secret")):
        a = cls().act(obs, info, env)
        assert a["switch"] == 1 and ATTACKS[a["attack"]] == kind


def test_greedy_keeps_a_front_unit_that_can_fire_its_jutsu():
    env, obs, info = setup_turn([["gaara", "kakashi"], ["naruto", "itachi"], ["sakura", "sasuke"]], "wisdom", 4, 0)
    a = NinjutsuGreedyAgent().act(obs, info, env)
    assert a["switch"] == 0 and ATTACKS[a["attack"]] == "ninjutsu"


def test_every_slot_can_switch_every_turn_once():
    env = BlazingEnv(fixed_cfg())
    env.reset()
    sw = {"switch": 1, "attack": ATTACKS.index("none"), "move": np.zeros(2, dtype=np.float32)}
    for turn in range(9):
        s = env.engine.acting_slot
        before = [u.uid for u in env.engine.slots[s]]
        env.step(sw)
        assert [u.uid for u in env.engine.slots[s]] == before[::-1]  # exactly one swap, no loop
    assert env.engine.stats["switches"] == 9


def test_relational_features_name_the_tank_and_matchups():
    cfg = fixed_cfg()
    cfg["observation"]["relational"] = True
    env = BlazingEnv(cfg)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape and env.observation_space.contains(obs)
    e = env.engine
    # slot 2 (sakura, index 1) steps right next to every enemy: it becomes the tank
    for en in e.enemies:
        en.pos = np.array([6.0, 9.0])
    e.front(1).pos = np.array([6.0, 8.0])
    rel = env._obs()[-(2 * 3 + 2 * 6 + 6 * env.max_enemies):]
    assert rel[2] == 1.0 and rel[0] == 0.0 and rel[4] == 0.0  # all enemies target slot 2
    first_enemy = rel[2 * 3 + 2 * 6:][:6]
    assert list(first_enemy[:3]) == [0.0, 1.0, 0.0]
    # sound ninja (body) vs sakura (heart): body beats heart, so it deals 1.5x
    assert first_enemy[5] == pytest.approx(1.0)


def test_mixed_mode_alternates_home_stage_and_procedural():
    env = BlazingEnv(fixed_cfg("mixed"))
    home = proc = 0
    for seed in range(40):
        env.reset(seed=seed)
        if env.engine.stage["name"] == env.base_stage["name"]:
            home += 1
            assert env.engine.lineup == CONFIG["team"]["slots"]
        else:
            proc += 1
            assert env.engine.stage["name"].startswith("Procedural")
    assert 10 < home < 30 and home + proc == 40


# ------------------------------------------------------------------ roads

def road_cfg(mode, loops=3, **road):
    cfg = copy.deepcopy(CONFIG)
    cfg["variation"]["mode"] = mode
    cfg["road"]["loops"] = loops
    cfg["road"].update(road)
    return cfg


def test_one_loop_road_draws_the_same_stages_as_before():
    from config import load_stage, load_units
    from env.stage_gen import episode_setup, generate_stage, jitter_stage
    cfg, units = road_cfg("jitter", loops=1), load_units()
    base = load_stage(cfg)
    assert episode_setup(base, np.random.default_rng(7), cfg, units)[0] == jitter_stage(base, np.random.default_rng(7), cfg, units)
    cfg["variation"]["mode"] = "procedural"
    assert episode_setup(base, np.random.default_rng(7), cfg, units)[0] == generate_stage(np.random.default_rng(7), cfg, units)


@pytest.mark.parametrize("mode", ["jitter", "procedural", "mixed"])
def test_road_has_three_fresh_loops_each_ending_on_a_boss(mode):
    env = BlazingEnv(road_cfg(mode))
    env.reset(seed=3)
    st = env.engine.stage
    assert len(st["maps"]) == 9 and st["loops"] == 3 and st["loop_len"] == 3
    assert [i for i, m in enumerate(st["maps"]) if m.get("boss_map")] == [2, 5, 8]
    loop1, loop2 = st["maps"][0:3], st["maps"][3:6]
    assert [w["enemies"] for m in loop1 for w in m["waves"]] != [w["enemies"] for m in loop2 for w in m["waves"]]


def test_road_episode_runs_to_the_end_and_logs_every_map():
    env = BlazingEnv(road_cfg("jitter"))
    agent = NinjutsuGreedyAgent()
    obs, info = env.reset(seed=0)
    while True:
        for e in env.engine.enemies:  # every enemy at 1 HP, so the greedy agent rushes through all 9 maps
            e.hp = min(e.hp, 1)
        obs, r, term, trunc, info = env.step(agent.act(obs, info, env))
        assert env.observation_space.contains(obs)  # the map one-hot stays inside its 3 slots
        if term or trunc:
            break
    ep = info["episode"]
    assert ep["clear"] and ep["maps_cleared"] == 9 and len(ep["map_start_chakra"]) == 9
    assert ep["bosses_defeated"] == 3 and [b["map"] for b in ep["boss_entries"]] == [2, 5, 8]


def test_late_start_drops_into_a_later_loop_with_random_chakra():
    env = BlazingEnv(road_cfg("jitter", late_start_prob=1.0))
    firsts = set()
    for seed in range(20):
        env.reset(seed=seed)
        st = env.engine.stage
        firsts.add(st["first_loop"])
        assert len(st["maps"]) == 3 * st["loops"] and st["first_loop"] + st["loops"] == 3
    assert firsts == {1, 2}
    env = BlazingEnv(road_cfg("jitter", late_start_prob=0.0))
    env.reset(seed=0)
    assert env.engine.stage["first_loop"] == 0
