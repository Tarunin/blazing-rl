"""
Evaluate an agent on the Blazing env and print the behavior metrics.

    python evaluate.py --agent random --episodes 200
    python evaluate.py --agent greedy_secret --episodes 1 --gif media/gifs/greedy_secret.gif
    python evaluate.py --agent greedy_ninjutsu --episodes 100 --mode procedural --shuffle
    python evaluate.py --agent ppo --checkpoint runs/ppo_jitter/seed0/best.pt --mode fixed --episodes 1 --gif media/gifs/ppo.gif
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from agents.baselines import AGENTS
from config import CONFIG
from env.blazing_env import BlazingEnv


def run_episode(env, agent, seed=None, record=False):
    obs, info = env.reset(seed=seed)
    frames = [env.render()] if record else []
    done = False
    while not done:
        action = agent.act(obs, info, env)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if record:
            frames.append(env.render())
    return info["episode"], frames


def run_episodes_batched(envs, agent, seeds):
    """
    Play one episode per seed, len(envs) at a time, with one batched policy call per turn.
    Same results as calling run_episode on each seed, just faster for a neural agent.
    """
    out = [None] * len(seeds)
    for start in range(0, len(seeds), len(envs)):
        chunk = list(range(start, min(start + len(envs), len(seeds))))
        live = {}
        for env, k in zip(envs, chunk):
            live[k] = (env, *env.reset(seed=seeds[k]))
        while live:
            ks = list(live)
            acts = agent.act_batch(np.stack([live[k][1] for k in ks]),
                                   np.stack([live[k][2]["action_mask"]["attack"] for k in ks]))
            for k, a in zip(ks, acts):
                env = live[k][0]
                obs, r, term, trunc, info = env.step(a)
                if term or trunc:
                    out[k] = info["episode"]
                    del live[k]
                else:
                    live[k] = (env, obs, info)
    return out


def summarize(episodes):
    def mean(key):
        vals = [e[key] for e in episodes if e[key] is not None]
        return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (None, None, 0)

    clears = [e for e in episodes if e["clear"]]
    out = {
        "episodes": len(episodes),
        "clear_rate": len(clears) / len(episodes),
        "outcomes": {k: sum(e["outcome"] == k for e in episodes) for k in ("clear", "wipe", "timeout")},
        "maps_reached": {m: sum(e["maps_reached"] == m for e in episodes) for m in (1, 2, 3)},
        "turns_to_clear": (float(np.mean([e["turns"] for e in clears])), float(np.std([e["turns"] for e in clears])),
                           len(clears)) if clears else (None, None, 0),
        "episode_turns": mean("turns"),
    }
    for key in ("return", "damage_taken_per_enemy_phase", "boss_entry_chakra_all", "boss_entry_chakra_field",
                "tank_rate", "allies_per_area_attack", "switches"):
        out[key] = mean(key)
    return out


def print_summary(name, s):
    print(f"\n=== {name}: {s['episodes']} episodes ===")
    print(f"clear rate      {s['clear_rate']:.2%}   outcomes {s['outcomes']}   furthest map {s['maps_reached']}")
    for key, label in [("return", "return"), ("turns_to_clear", "ally turns to clear"),
                       ("episode_turns", "ally turns per episode"),
                       ("damage_taken_per_enemy_phase", "dmg taken / enemy phase"),
                       ("boss_entry_chakra_all", "boss-entry chakra (avg of 6)"),
                       ("boss_entry_chakra_field", "boss-entry chakra (on field)"),
                       ("tank_rate", "tank rate (hits on adv. unit)"),
                       ("allies_per_area_attack", "allies per enemy area attack"),
                       ("switches", "switches per episode")]:
        m, sd, n = s[key]
        txt = "n/a" if m is None else f"{m:,.3f} +/- {sd:,.3f}  (n={n})"
        print(f"  {label:32s} {txt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=sorted(AGENTS) + ["ppo", "pdqn"], default="greedy_ninjutsu")
    ap.add_argument("--checkpoint", default=None, help="trained model for --agent ppo or pdqn")
    ap.add_argument("--stochastic", action="store_true", help="sample from the learned policy instead of its mode")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--mode", choices=["fixed", "jitter", "procedural", "mixed"], default=None,
                    help="stage variation, defaults to config")
    ap.add_argument("--shuffle", action="store_true", help="shuffle the lineup every episode")
    ap.add_argument("--movement", choices=["free", "limited"], default=None, help="defaults to config")
    ap.add_argument("--loops", type=int, default=None, help="Ninja Road: number of 3-map loops (3 = 9 maps)")
    ap.add_argument("--gif", default=None, help="save a GIF of the first episode here")
    ap.add_argument("--json", default=None, help="dump the summary as JSON here")
    args = ap.parse_args()

    cfg = copy.deepcopy(CONFIG)
    if args.mode is not None:
        cfg["variation"]["mode"] = args.mode
    cfg["variation"]["shuffle_lineup"] = cfg["variation"]["shuffle_lineup"] or args.shuffle
    if args.movement is not None:
        cfg["field"]["movement"] = args.movement
    if args.agent in ("ppo", "pdqn"):
        import torch
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg["observation"]["relational"] = ck.get("obs_relational", False)
        cfg["observation"]["road_features"] = ck.get("obs_road", False)
    if args.loops is not None:
        cfg["road"]["loops"] = args.loops
    env = BlazingEnv(cfg, stage_id=args.stage, render_mode="rgb_array" if args.gif else None)
    if args.agent == "ppo":
        from agents.hybrid_ppo import PPOAgent
        agent = PPOAgent.load(args.checkpoint, deterministic=not args.stochastic)
    elif args.agent == "pdqn":
        from agents.pdqn import PDQNAgent
        agent = PDQNAgent.load(args.checkpoint)
    elif args.agent == "random":
        agent = AGENTS[args.agent](seed=args.seed)
    else:
        agent = AGENTS[args.agent]()

    episodes = []
    for i in range(args.episodes):
        ep, frames = run_episode(env, agent, seed=args.seed + i, record=bool(args.gif) and i == 0)
        episodes.append(ep)
        if frames:
            from env.render import save_gif
            Path(args.gif).parent.mkdir(parents=True, exist_ok=True)
            save_gif(frames, args.gif, fps=env.metadata["render_fps"])
            print(f"saved {len(frames)} frames to {args.gif}")

    s = summarize(episodes)
    shuffled = ", shuffled lineup" if cfg["variation"]["shuffle_lineup"] else ""
    print_summary(f"{args.agent} ({cfg['variation']['mode']}{shuffled})", s)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
