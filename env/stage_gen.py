"""
Stage variation, so a policy can't win by memorizing one fixed battle.

Modes (config["variation"]["mode"]):
    fixed       the hand-made stage, identical every episode
    jitter      the hand-made stage with spawn spots, cycle offsets and enemy
                HP/ATK nudged a little every episode
    procedural  a fresh 3-map stage every episode built from the enemy pools:
                grunt waves, a mid-boss wave, then a random boss
    mixed       jitter on the hand-made stage with the config lineup for a share of
                episodes (mixed_jitter_frac), procedural with a shuffled lineup otherwise

The lineup (who sits in which slot, and who is front or back) can also be
shuffled every episode. All randomness comes from the env's seeded RNG.

Roads (config["road"]["loops"] > 1): every loop is its own 3-map draw from the same
mode, glued together, so loop 2 looks like loop 1 without being identical. In mixed
mode the jitter/procedural pick (and so the lineup) is made once per road.
"""

import copy

import numpy as np


def _clip_spawn(pos, cfg):
    v = cfg["variation"]
    W, H = cfg["field"]["width"], cfg["field"]["height"]
    return [float(np.clip(pos[0], 0.5, W - 0.5)), float(np.clip(pos[1], v["min_spawn_y"], H - 0.5))]


def _vary_enemy(e, rng, cfg, units):
    """Nudge one spawn entry in place: position, cycle offset, HP and ATK."""
    v = cfg["variation"]
    data = units["enemies"][e["unit"]]
    j = v["pos_jitter"]
    e["pos"] = _clip_spawn(np.asarray(e["pos"]) + rng.uniform(-j, j, 2), cfg)
    # bosses keep their scripted offset so the first secret never comes on turn 1
    if v["random_cycle_offset"] and not data.get("boss", False):
        e["cycle_offset"] = int(rng.integers(len(data.get("cycle", ["basic"]))))
    s = v["stat_jitter"]
    e["hp_mult"] = float(rng.uniform(1 - s, 1 + s))
    e["atk_mult"] = float(rng.uniform(1 - s, 1 + s))
    return e


def jitter_stage(stage, rng, cfg, units):
    stage = copy.deepcopy(stage)
    for m in stage["maps"]:
        for w in m["waves"]:
            for e in w["enemies"]:
                _vary_enemy(e, rng, cfg, units)
    return stage


def _wave(others, rng, cfg, units, first, center=None):
    """Grunts spread across the top of the field. A boss or mid-boss (center) stands in the middle."""
    p = cfg["variation"]["procedural"]
    W = cfg["field"]["width"]
    enemies = []
    if center is not None:
        enemies.append({"unit": center, "pos": [W / 2, p["spawn_y"][1]], "cycle_offset": 0})
        xs = [2.5, W - 2.5, 4.0, W - 4.0][:len(others)]
    else:
        xs = np.linspace(2.0, W - 2.0, len(others)) if len(others) > 1 else [W / 2]
    for u, x in zip(others, xs):
        enemies.append({"unit": u, "pos": [float(x), float(rng.uniform(*p["spawn_y"]))], "cycle_offset": 0})
    for e in enemies:
        _vary_enemy(e, rng, cfg, units)
    return {"trigger": "map_start" if first else "previous_wave_cleared", "delay_turns": 0, "enemies": enemies}


def generate_stage(rng, cfg, units):
    p = cfg["variation"]["procedural"]

    def pick(pool, n):
        return [str(x) for x in rng.choice(pool, size=n, replace=True)]

    def between(lo_hi):
        return int(rng.integers(lo_hi[0], lo_hi[1] + 1))

    # map 1: grunt waves that grow
    sizes = sorted(between(p["map1_wave_size"]) for _ in range(between(p["map1_waves"])))
    map1 = [_wave(pick(p["grunts"], n), rng, cfg, units, i == 0) for i, n in enumerate(sizes)]

    # map 2: a grunt wave, then a mid-boss with escorts
    map2 = [_wave(pick(p["grunts"], between(p["map2_wave_size"])), rng, cfg, units, True),
            _wave(pick(p["grunts"], between(p["map2_escorts"])), rng, cfg, units, False,
                  center=pick(p["mid_bosses"], 1)[0])]

    # map 3: optional grunt wave, then the boss with escorts
    map3 = []
    if rng.random() < p["boss_prewave_prob"]:
        map3.append(_wave(pick(p["grunts"], between(p["boss_prewave_size"])), rng, cfg, units, True))
    boss = pick(p["bosses"], 1)[0]
    map3.append(_wave(pick(p["grunts"], between(p["boss_escorts"])), rng, cfg, units, not map3, center=boss))

    return {"name": f"Procedural ({units['enemies'][boss]['name']})",
            "maps": [{"name": "Map 1", "waves": map1},
                     {"name": "Map 2", "waves": map2},
                     {"name": "Map 3 (Boss)", "boss_map": True, "waves": map3}]}


def shuffle_lineup(slots, rng):
    ids = [u for pair in slots for u in pair]
    order = rng.permutation(len(ids))
    ids = [ids[i] for i in order]
    return [ids[i:i + 2] for i in range(0, len(ids), 2)]


def _one_loop(kind, base_stage, rng, cfg, units):
    if kind == "fixed":
        return base_stage
    if kind == "jitter":
        return jitter_stage(base_stage, rng, cfg, units)
    if kind == "procedural":
        return generate_stage(rng, cfg, units)
    raise ValueError(f"unknown variation mode {kind}")


def road_stage(loops):
    """Glue 3-map stages into one road. Boss maps keep their flag, so every loop ends on a boss."""
    maps = []
    for k, st in enumerate(loops):
        for m in st["maps"]:
            m = copy.deepcopy(m)
            m["name"] = f"Loop {k + 1} {m['name']}"
            maps.append(m)
    return {"name": f"Road ({len(loops)} loops): " + ", ".join(st["name"] for st in loops),
            "maps": maps, "loops": len(loops), "loop_len": len(loops[0]["maps"]), "first_loop": 0}


def cut_road(stage, first_loop):
    """The same road, starting at loop first_loop (0-based). Used for late starts in training."""
    out = copy.deepcopy(stage)
    n = stage["loop_len"]
    out["maps"] = out["maps"][first_loop * n:]
    out["first_loop"] = first_loop
    out["loops"] = stage["loops"] - first_loop
    return out


def episode_setup(base_stage, rng, cfg, units):
    """(stage, lineup) for one episode, following config["variation"] and config["road"]."""
    v = cfg["variation"]
    loops = cfg.get("road", {}).get("loops", 1)
    if v["mode"] == "mixed":
        home = rng.random() < v["mixed_jitter_frac"]
        kind = "jitter" if home else "procedural"
        stages = [_one_loop(kind, base_stage, rng, cfg, units) for _ in range(loops)]
        stage = stages[0] if loops == 1 else road_stage(stages)
        lineup = cfg["team"]["slots"] if home else shuffle_lineup(cfg["team"]["slots"], rng)
        return stage, [list(p) for p in lineup]
    # same RNG draw order as before roads existed, so 3-map seeds give the same stages
    stages = [_one_loop(v["mode"], base_stage, rng, cfg, units) for _ in range(loops)]
    stage = stages[0] if loops == 1 else road_stage(stages)
    lineup = cfg["team"]["slots"]
    if v["shuffle_lineup"]:
        lineup = shuffle_lineup(lineup, rng)
    return stage, [list(p) for p in lineup]
