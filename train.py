"""
Single entry point for training.

    python train.py --algo ppo --seed 0 --mode jitter --steps 1000000
    python train.py --algo ppo --seed 0 --mode procedural --shuffle --resume

Writes to runs/<name>/seed<k>/, where <name> is <algo>_<mode> plus a suffix for each
option that changes the setup (_shuffle, _limited, _rel, _noheal, _ckreset, _road3, _late,
_rf, _ft):
    config.json    the exact config used
    metrics.jsonl  one row per evaluation (training stats + eval metrics)
    latest.pt      for resuming, best.pt  best eval score so far
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

from config import CONFIG
from env.blazing_env import BlazingEnv
from evaluate import run_episode, run_episodes_batched, summarize


def make_cfg(mode, shuffle, movement=None):
    cfg = copy.deepcopy(CONFIG)
    cfg["variation"]["mode"] = mode
    cfg["variation"]["shuffle_lineup"] = shuffle
    if movement is not None:
        cfg["field"]["movement"] = movement
    return cfg


def make_evaluator(cfg):
    """Deterministic policy on held-out seeds of the training distribution, plus one run of the hand-made stage."""
    ex = cfg["experiment"]
    cfg = copy.deepcopy(cfg)
    cfg["road"]["late_start_prob"] = 0.0  # evaluation always plays the whole road
    eval_envs = [BlazingEnv(copy.deepcopy(cfg)) for _ in range(ex["eval_episodes"])]
    fixed_cfg = make_cfg("fixed", False, cfg["field"]["movement"])
    for section in ("observation", "episode", "reward", "road"):
        fixed_cfg[section] = copy.deepcopy(cfg[section])
    fixed_env = BlazingEnv(fixed_cfg)
    seeds = [ex["eval_seed_offset"] + i for i in range(ex["eval_episodes"])]

    def evaluate(agent):
        eps = run_episodes_batched(eval_envs, agent, seeds)
        s = summarize(eps)
        fixed, _ = run_episode(fixed_env, agent, seed=0)
        # chakra on the field entering boss 1, 2, 3... (a 3-map stage has only boss 1)
        by_boss = [[e["boss_entries"][b]["chakra_field"] for e in eps if len(e["boss_entries"]) > b]
                   for b in range(cfg["road"]["loops"])]
        return {
            "eval_return": s["return"][0],
            "eval_clear_rate": s["clear_rate"],
            "eval_turns": s["episode_turns"][0],
            "eval_maps_reached": float(np.mean([e["maps_reached"] for e in eps])),
            "eval_maps_cleared": float(np.mean([e["maps_cleared"] for e in eps])),
            "eval_bosses_defeated": float(np.mean([e["bosses_defeated"] for e in eps])),
            "eval_boss_chakra_by_boss": [float(np.mean(v)) if v else None for v in by_boss],
            "eval_boss_chakra_field": s["boss_entry_chakra_field"][0],
            "eval_boss_chakra_all": s["boss_entry_chakra_all"][0],
            "eval_tank_rate": s["tank_rate"][0],
            "eval_allies_per_area": s["allies_per_area_attack"][0],
            "eval_dmg_taken_per_phase": s["damage_taken_per_enemy_phase"][0],
            "eval_switches": s["switches"][0],
            "fixed_return": fixed["return"],
            "fixed_outcome": fixed["outcome"],
            "fixed_turns": fixed["turns"],
            "fixed_boss_chakra_field": fixed["boss_entry_chakra_field"],
        }
    return evaluate


def lock_run(run_dir):
    """
    Hold an OS lock on run_dir/.lock for the life of this process. The OS drops it if
    the process dies, so a stale lock can't block a restart, but two live processes
    can never write to the same run.
    """
    f = open(run_dir / ".lock", "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"{run_dir} is already being trained by another process")
    return f


def trim_metrics(metrics, ckpt_step):
    """A crash between logging and checkpointing leaves rows past the checkpoint, drop them."""
    rows = [line for line in metrics.read_text().splitlines() if line.strip()]
    keep = [r for r in rows if json.loads(r)["step"] <= ckpt_step]
    if len(keep) < len(rows):
        metrics.write_text("".join(r + "\n" for r in keep))
        print(f"dropped {len(rows) - len(keep)} metric rows logged after the checkpoint")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "pdqn"], default="ppo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None, help="env steps, defaults to config")
    ap.add_argument("--mode", choices=["fixed", "jitter", "procedural", "mixed"], default=None)
    ap.add_argument("--shuffle", action="store_true", help="shuffle the lineup every episode")
    ap.add_argument("--movement", choices=["free", "limited"], default=None, help="defaults to config")
    ap.add_argument("--relational", action="store_true", help="add the positioning features to the observation")
    ap.add_argument("--no-heal", action="store_true", help="ablation: healed HP no longer counts in the reward")
    ap.add_argument("--reset-chakra", action="store_true",
                    help="control: chakra resets at every map change, so stalling for chakra is pointless")
    ap.add_argument("--loops", type=int, default=None, help="road: number of 3-map loops (default 1 = normal stage)")
    ap.add_argument("--late-start", type=float, default=0.0, help="road: share of training episodes starting at a later loop")
    ap.add_argument("--road-features", action="store_true",
                    help="add loops left, final-loop flag and bonus turns to the observation")
    ap.add_argument("--init-from", default=None,
                    help="PPO checkpoint to warm start from, {seed} is filled in (new obs inputs get zero weights)")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--resume", action="store_true", help="continue from latest.pt in the run dir if it exists")
    args = ap.parse_args()

    mode = CONFIG["variation"]["mode"] if args.mode is None else args.mode
    shuffle = CONFIG["variation"]["shuffle_lineup"] or args.shuffle
    cfg = make_cfg(mode, shuffle, args.movement)
    cfg["observation"]["relational"] = cfg["observation"]["relational"] or args.relational
    if args.no_heal:
        cfg["reward"]["count_healing"] = False
    if args.reset_chakra:
        cfg["episode"]["reset_chakra_on_map_change"] = True
    if args.loops is not None:
        cfg["road"]["loops"] = args.loops
    cfg["road"]["late_start_prob"] = args.late_start
    cfg["observation"]["road_features"] = cfg["observation"]["road_features"] or args.road_features
    if args.init_from is not None:
        if args.algo != "ppo":
            sys.exit("--init-from is only implemented for PPO")
        args.init_from = args.init_from.replace("{seed}", str(args.seed))
        if not Path(args.init_from).exists():
            sys.exit(f"warm start checkpoint {args.init_from} not found")
    steps = cfg["experiment"]["total_env_steps"] if args.steps is None else args.steps
    loops = cfg["road"]["loops"]
    suffixes = [
        ("_shuffle", shuffle),
        ("_limited", cfg["field"]["movement"] == "limited"),
        ("_rel", cfg["observation"]["relational"]),
        ("_noheal", not cfg["reward"]["count_healing"]),
        ("_ckreset", cfg["episode"]["reset_chakra_on_map_change"]),
        (f"_road{loops}", loops > 1),
        ("_late", args.late_start > 0),
        ("_rf", cfg["observation"]["road_features"]),
        ("_ft", args.init_from is not None),
    ]
    name = f"{args.algo}_{mode}" + "".join(s for s, on in suffixes if on)
    run_dir = Path(args.run_dir or Path(cfg["experiment"]["log_dir"]) / name / f"seed{args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = lock_run(run_dir)  # noqa: F841 (kept open until exit)
    done_file = run_dir / "done.json"
    if args.resume and done_file.exists() and json.loads(done_file.read_text())["steps"] >= steps:
        print(f"{run_dir} already finished {steps:,} steps")
        return
    (run_dir / "config.json").write_text(json.dumps({"algo": args.algo, "seed": args.seed, "steps": steps,
                                                    "init_from": args.init_from, "config": cfg}, indent=2))

    metrics = run_dir / "metrics.jsonl"
    resume = run_dir / "latest.pt" if args.resume and (run_dir / "latest.pt").exists() else None
    if resume is None and metrics.exists():
        metrics.unlink()  # fresh run, old curve would be misleading
    if resume is not None and metrics.exists():
        import torch
        trim_metrics(metrics, torch.load(resume, map_location="cpu", weights_only=False)["step"])
    done_file.unlink(missing_ok=True)

    def log(row):
        with open(metrics, "a") as f:
            f.write(json.dumps(row) + "\n")

    print(f"training {name} seed {args.seed} for {steps:,} steps -> {run_dir}")
    if args.algo == "ppo":
        from agents.hybrid_ppo import train_ppo
        train_ppo(cfg, args.seed, steps, run_dir, make_evaluator(cfg), log, resume=resume, init_from=args.init_from)
    else:
        from agents.pdqn import train_pdqn
        train_pdqn(cfg, args.seed, steps, run_dir, make_evaluator(cfg), log, resume=resume)
    done_file.write_text(json.dumps({"steps": steps}))


if __name__ == "__main__":
    main()
