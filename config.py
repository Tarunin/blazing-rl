"""
Single config dict for the Blazing RL project.

Game rules, field geometry, reward shaping and experiment settings all live here.
Unit and stage numbers live in data/units.json and data/stages.json.
The engine should read everything from CONFIG and never hardcode a number.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

CONFIG = {
    "data": {
        "units_file": str(DATA_DIR / "units.json"),
        "stages_file": str(DATA_DIR / "stages.json"),
        "stage_id": "stage_1",
    },

    # Team layout: 3 slots, each with a front and a back character
    "team": {
        "num_slots": 3,
        # (front, back) unit ids per slot, from units.json "allies"
        "slots": [
            ["naruto", "gaara"],
            ["sakura", "sasuke"],
            ["kakashi", "itachi"],
        ],
        "max_switches_per_turn": 1,
    },

    "chakra": {
        "max": 8,  # default, a unit can override it with "max_chakra" in units.json
        "start": 3,
        "gain_per_slot_turn": 1,  # both front and back of the acting slot gain this
        "cost": {"basic": 0, "ninjutsu": 4, "secret": 8},  # defaults, units.json "cost" overrides per jutsu
        "carry_over": True,  # between waves and maps
    },

    "damage": {
        "min_damage": 1,
        "move_mult": {"basic": 1.0},  # ninjutsu and secret use the per-unit mult in units.json
        "element_advantage": 1.5,
        "element_disadvantage": 0.5,
        "element_neutral": 1.0,
        "reductions_enabled": False,  # passive skills are not modeled, so all reductions are 0
    },

    # Heart > Skill > Body > Heart, and Bravery <-> Wisdom both ways.
    # Each pair is (attacker, defender) where the attacker has advantage.
    "type_chart": {
        "elements": ["heart", "skill", "body", "bravery", "wisdom"],
        "advantage": [
            ["heart", "skill"],
            ["skill", "body"],
            ["body", "heart"],
            ["bravery", "wisdom"],
            ["wisdom", "bravery"],
        ],
    },

    # Follow-up attacks: when a unit attacks a target, every other unit on the same
    # side that has the target within its own basic reach also hits it for
    # mult * ATK * element_mult. Works the same for allies and enemies.
    "follow_up": {
        "enabled": True,
        "mult": 0.7,
        "range": "basic_reach",       # each follower uses its own basic attack reach
        "apply_element": True,
        "apply_link": False,
        "primary_target_only": True,  # area attacks only trigger follow-ups on the main target
        "chain": False,               # follow-ups never trigger more follow-ups
        "skip_if_target_dead": True,
        "costs_chakra": False,
    },

    # link bonus like in the game: allies standing close together hit harder and the radius and amount are my own picks
    "link": {
        "enabled": True,
        "radius": 2.5,
        "bonus_per_ally": 0.10,  # link_mult = 1 + bonus * allies within radius
        "applies_to_enemies": False,
    },

    # field size and movement are my own choice for this simulator since the game gives no exact numbers
    "field": {
        "width": 12.0,
        "height": 12.0,
        # "free": allies and enemies can go anywhere each turn. The ally move action
        #   is then an absolute spot on the field, (-1, -1) = bottom left, (1, 1) = top right.
        # "limited": allies step at most ally_move_radius, enemies enemy_move_distance.
        "movement": "free",
        "ally_move_radius": 3.0,     # only used when movement is "limited"
        "enemy_move_distance": 2.0,  # only used when movement is "limited"
        # allies are placed here at the start of every map, index = slot
        "ally_start_positions": [[3.0, 2.0], [6.0, 2.0], [9.0, 2.0]],
    },

    # Range labels from the wiki mapped to field units.
    # reach = max distance from attacker to the hitbox center.
    # aoe = hitbox circle radius, "single" means only the target is hit.
    "ranges": {
        "reach": {"short": 2.0, "mid": 3.5, "long": 5.0},
        "aoe": {"single": 0.0, "small": 1.0, "medium": 1.75, "large": 2.5},
    },

    "healing": {
        "after_enemy_phase_frac": 0.02,  # of team max HP, after every enemy phase
    },

    "enemy_ai": {
        "target": "nearest_ally",
        "tie_break": "lowest_slot",
        # area attacks must hit the closest ally, then slide along the line toward
        # the 2nd closest (or 3rd if the 2nd can't be caught too)
        "hitbox": "line_to_next_closest",
        "line_samples": 21,
        # enemies walk toward their target until it sits at this fraction of the
        # reach of the attack they are about to use, so they end up in range
        "stop_frac": 0.8,
    },

    # There are no rounds and the game is one continuous sequence of turns.
    # Clearing a map never resets the turn order.
    "episode": {
        "max_ally_turns": 300,  # safety cap only, not part of the observation
        "refill_hp_on_map_change": True,
        # control experiment only: with this on, stalling at the end of a map gains nothing
        "reset_chakra_on_map_change": False,
    },

    # Long runs ("road"): several 3-map loops back to back, a boss at the end of every loop.
    # HP still refills on every map change and chakra carries over the whole road.
    # loops=1 is the normal 3-map stage, so loops=1 plays the normal stage.
    "road": {
        "loops": 1,
        "boss_bonus_turns": 6,    # after a boss (not a mid-boss) dies, the next 6 ally turns (2 per slot)...
        "boss_bonus_gain": 2,     # ...give both units of the acting slot this much chakra instead of the usual gain
        "late_start_prob": 0.0,   # training only: share of episodes that start at a later loop with random chakra
        "max_loops": 3,           # scale of the loops-left observation feature
    },

    # Ally attacks pick the target and hitbox that deal the most damage this
    # turn (follow-ups included, overkill not counted). Where to stand is the agent's call.
    "ally_targeting": {
        "mode": "max_damage",
        "count_follow_ups": True,
    },

    # Which enemy attacks show a countdown in the observation.
    # The original game has no telegraphs, and here only secret techniques are telegraphed.
    "telegraph": {
        "secret": True,
        "ninjutsu": False,
    },

    "observation": {
        # extra features that spell out positioning: who each enemy will hit, who is
        # tanking, and every type matchup as a multiplier (see BlazingEnv._relational)
        "relational": False,
        # road position: loops left, final-loop flag, post-boss bonus turns left (see BlazingEnv._road)
        "road_features": False,
        "max_maps": 3,     # one-hot sizes are fixed so procedural stages fit the same vector
        "max_waves": 3,
        "max_enemies": 5,  # fixed number of enemy slots, padded with a present flag
        "atk_norm": 3000.0,
        "hp_norm": 200000.0,  # enemy max HP scale, so the agent can tell a 7k Zetsu from a 30k mid-boss
        "countdown_norm": 6.0,
        "chakra_norm": 12.0,  # for each unit's max chakra
        "reach_norm": 5.0,    # longest reach label
        "aoe_norm": 2.5,      # largest hitbox radius
        "ally_mult_norm": 15.0,
        "enemy_mult_norm": 5.0,
    },

    # Per-episode variation so the policy can't memorize one battle (see env/stage_gen.py).
    # Evaluation on the hand-made stage uses mode "fixed".
    "variation": {
        "mode": "jitter",           # "fixed", "jitter", "procedural" or "mixed"
        # mixed: this share of episodes is jitter on the hand-made stage with the config lineup,
        # the rest are procedural stages with a shuffled lineup
        "mixed_jitter_frac": 0.5,
        "shuffle_lineup": False,    # random slots and front/back each episode
        "pos_jitter": 0.75,         # spawn spots move up to this far in x and y
        "min_spawn_y": 7.0,         # enemies never spawn closer to the allies than this
        "random_cycle_offset": True,  # non-boss enemies start at a random point of their cycle
        "stat_jitter": 0.10,        # enemy HP and ATK scaled by U(0.9, 1.1)
        "procedural": {
            "grunts": ["sound_ninja", "rogue_ninja", "white_zetsu", "sand_ninja", "mist_ninja"],
            "mid_bosses": ["masked_ninja", "puppet_master"],
            "bosses": ["pain_deva", "kisame", "deidara"],
            "map1_waves": [2, 3],         # ranges are inclusive
            "map1_wave_size": [2, 5],  # stage_1 has waves of 3, 4, 5, so it stays inside the training range
            "map2_wave_size": [3, 4],
            "map2_escorts": [1, 2],       # grunts next to the mid-boss
            "boss_prewave_prob": 0.7,
            "boss_prewave_size": [2, 3],
            "boss_escorts": [0, 1],
            "spawn_y": [9.0, 10.5],
        },
    },

    "env": {
        # what to do if an unmasked policy picks an attack it can't afford
        # ("basic" = fall back to a basic attack and flag it in info, "raise" = error)
        "invalid_attack": "basic",
    },

    # Reward: (damage dealt - damage taken) / team max HP, plus terminal terms.
    # Nothing here rewards stalling or chakra directly.
    "reward": {
        "damage_scale": "team_max_hp",
        "cap_dealt_at_enemy_hp": True,  # overkill does not count
        "stage_clear_bonus": 5.0,
        "team_wipe_penalty": -5.0,
        "turn_limit_penalty": 0.0,
        "count_healing": True,  # healed HP cancels out damage taken, so a well-positioned stall nets ~0
    },

    "experiment": {
        "seeds": [0, 1, 2, 3, 4],
        "total_env_steps": 5_000_000,  # the LR anneals over this, 2M was too short to learn positioning
        "eval_every_steps": 20_000,
        "eval_episodes": 50,        # on held-out seeds of the training distribution
        "eval_seed_offset": 2_000_000_000,
        "log_dir": str(ROOT / "runs"),
        "gif_dir": str(ROOT / "gifs"),
    },

    "ppo": {
        "lr": 3e-4,
        "anneal_lr": True,
        # episodes run 60 to 150 ally turns and the clear bonus comes at the very end,
        # 0.99^100 would shrink it to a third, 0.995^100 keeps about 60%
        "gamma": 0.995,
        "gae_lambda": 0.95,
        "clip_eps": 0.2,
        "num_envs": 32,
        "num_workers": 8,      # processes that step the envs in parallel
        "rollout_steps": 128,  # per env, so 4096 transitions per update
        "minibatch_size": 1024,
        "update_epochs": 4,
        "target_kl": 0.03,     # stop the epoch loop early if the policy moves too far
        "entropy_coef": 0.01,  # switch + attack heads
        "move_entropy_coef": 0.0,  # the move std is learned directly, no bonus needed
        "value_coef": 0.5,
        "max_grad_norm": 0.5,
        "hidden_sizes": [256, 256],
        "log_std_init": -0.5,
        "torch_threads": 4,
    },

    # P-DQN with the multi-pass critic (MP-DQN), see agents/pdqn.py
    "pdqn": {
        "q_lr": 2.5e-4,
        "param_lr": 5e-5,
        "gamma": 0.995,          # same horizon reasoning as PPO
        "n_step": 3,             # n-step returns carry the end-of-stage bonus back faster
        "buffer_size": 500_000,
        "batch_size": 128,
        "learning_starts": 20_000,
        "tau": 0.005,            # soft target update
        "eps_start": 1.0,
        "eps_end": 0.05,
        "eps_decay_steps": 1_000_000,
        "param_noise_std": 0.1,  # Gaussian noise on the greedy move
        "num_envs": 16,
        "num_workers": 4,
        "updates_per_vec_step": 1,  # 16 transitions per vector step, so 1 update per 16 (each sample reused ~8 times)
        "max_grad_norm": 10.0,
        "hidden_sizes": [256, 256],
        "torch_threads": 4,
        "buffer_save_every": 250_000,  # replay buffer snapshot (~1 GB) so a crash doesn't restart learning from an empty buffer
    },
}


def load_units(cfg=CONFIG):
    with open(cfg["data"]["units_file"]) as f:
        return json.load(f)


def load_stage(cfg=CONFIG, stage_id=None):
    if stage_id is None:
        stage_id = cfg["data"]["stage_id"]
    with open(cfg["data"]["stages_file"]) as f:
        stages = json.load(f)
    return stages[stage_id]
