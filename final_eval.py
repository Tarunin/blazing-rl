"""
Final results table: every trained seed's best.pt and every baseline, on the same
large set of held-out stages, with 95% confidence intervals.

    python final_eval.py                                   # default runs, 500 episodes per mode
    python final_eval.py --runs runs/ppo_jitter runs/pdqn_jitter --episodes 200
    python final_eval.py --modes jitter fixed --workers 4

best.pt was picked on eval seeds offset+0..49, so this uses a separate seed range
(offset + 100_000 + i) to keep the selection from leaking into the final numbers.
Every agent plays exactly the same stages.

Per-job results go to runs/final_eval/<run>/seed<k>_<mode>.json and are reused on
the next call (delete them or pass --force to redo), so a stopped run can continue.
Then it writes summary.json / .md / .csv there and plots/final_bars.png.

Learned runs: mean over seeds, CI across seeds (t-distribution).
Baselines: one "seed" each, so the CI is across episodes instead.
"""

import argparse
import copy
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

SETTINGS = {
    "runs": ["runs/ppo_jitter", "runs/pdqn_jitter", "runs/ppo_mixed_10M", "runs/ppo_jitter_noheal"],
    "baselines": ["greedy_secret", "greedy_ninjutsu", "random"],
    "modes": ["jitter", "procedural", "mixed", "fixed"],
    "episodes": 500,
    "seed_shift": 100_000,      # added to experiment.eval_seed_offset, far from the 50 selection seeds
    "envs_per_job": 50,         # episodes played side by side inside one job
    "workers": 8,
    "out": "runs/final_eval",
    "plot": "plots/final_bars.png",
}

# mode name -> (variation mode, shuffle lineup). Procedural is tested with shuffled lineups, the hardest setting.
MODES = {"jitter": ("jitter", False), "procedural": ("procedural", True), "mixed": ("mixed", False),
         "fixed": ("fixed", False)}

# summary key in evaluate.summarize -> label in the tables
METRICS = [
    ("clear_rate", "clear rate"),
    ("return", "return"),
    ("boss_entry_chakra_field", "chakra at boss"),
    ("tank_rate", "tank rate"),
    ("allies_per_area_attack", "allies per area hit"),
    ("damage_taken_per_enemy_phase", "dmg taken / phase"),
    ("turns", "turns"),
]

LABELS = {"ppo_jitter": "PPO (jitter)", "pdqn_jitter": "P-DQN (jitter)", "ppo_mixed_10M": "PPO (mixed, 10M)",
          "pdqn_mixed_10M": "P-DQN (mixed, 10M)", "ppo_jitter_noheal": "PPO (no heal reward)",
          "ppo_jitter_ckreset": "PPO (chakra reset)", "ppo_mixed_10M_ckreset": "PPO (mixed, chakra reset)",
          "ppo_jitter_limited_5M": "PPO (limited move)", "ppo_jitter_rel": "PPO (relational obs)",
          "greedy_secret": "Secret greedy", "greedy_ninjutsu": "Ninjutsu greedy", "random": "Random"}

# name -> (color, hatch). Colorblind-friendly colors, one per training setup. A chakra-reset
# control keeps the color of the run it is a control for and adds a hatch.
RUN_STYLE = {"ppo_jitter": ("#2a78d6", None), "pdqn_jitter": ("#eb6834", None), "ppo_mixed_10M": ("#1baf7a", None),
             "pdqn_mixed_10M": ("#eda100", None), "ppo_jitter_noheal": ("#e87ba4", None),
             "ppo_jitter_limited_5M": ("#6250d6", None), "ppo_jitter_rel": ("#e34948", None),
             "ppo_jitter_ckreset": ("#2a78d6", "//"), "ppo_mixed_10M_ckreset": ("#1baf7a", "//")}
BASE_STYLE = {"greedy_secret": ("#52514e", "//"), "greedy_ninjutsu": ("#8a8983", "\\\\"), "random": ("#c3c2b7", "..")}
MAIN_RUNS = ["ppo_jitter", "pdqn_jitter", "ppo_mixed_10M", "pdqn_mixed_10M"]
ABLATION_RUNS = ["ppo_jitter", "ppo_jitter_noheal", "ppo_jitter_ckreset", "ppo_jitter_limited_5M", "ppo_jitter_rel",
                 "ppo_mixed_10M", "ppo_mixed_10M_ckreset"]


# ----------------------------------------------------------------- shared helpers (also used by stall_test.py)

def eval_seeds(n):
    from config import CONFIG
    base = CONFIG["experiment"]["eval_seed_offset"] + SETTINGS["seed_shift"]
    return [int(base + i) for i in range(n)]


def run_cfg(run_dir, mode):
    """
    The project CONFIG with the run's movement and observation settings, so data paths
    are always local (a run trained on another machine has that machine's paths in its config.json).
    The reward is the standard one, so returns are comparable across runs.
    """
    from config import CONFIG
    cfg = copy.deepcopy(CONFIG)
    f = None if run_dir is None else Path(run_dir) / "config.json"
    if f is not None and f.exists():
        trained = json.loads(f.read_text())["config"]
        cfg["field"]["movement"] = trained["field"]["movement"]
        cfg["observation"]["relational"] = trained["observation"].get("relational", False)
        # game-rule controls (e.g. chakra reset) change the game itself, so play the run's version
        cfg["episode"]["reset_chakra_on_map_change"] = trained["episode"].get("reset_chakra_on_map_change", False)
    cfg["variation"]["mode"], cfg["variation"]["shuffle_lineup"] = MODES[mode]
    return cfg


def load_agent(ckpt):
    """
    PPO or P-DQN, told apart by the checkpoint keys. Deterministic policy.
    Also returns the observation flags the network was trained with, to merge into
    cfg["observation"] so the input size matches.
    """
    import torch
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    flags = {"relational": ck.get("obs_relational", False), "road_features": ck.get("obs_road", False)}
    if "actor" in ck:
        from agents.pdqn import PDQNAgent
        return PDQNAgent.load(ckpt), flags
    from agents.hybrid_ppo import PPOAgent
    return PPOAgent.load(ckpt, deterministic=True), flags


def t_crit(n):
    """Two-sided 95% t critical value for n samples."""
    if n < 2:
        return None
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, n - 1))
    except ImportError:
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
        return table.get(n - 1, 1.96)


def mean_ci(vals):
    vals = [float(v) for v in vals if v is not None]
    if not vals:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    m = float(np.mean(vals))
    t = t_crit(len(vals))
    if t is None:
        return {"mean": m, "lo": None, "hi": None, "n": 1}
    half = t * float(np.std(vals, ddof=1)) / np.sqrt(len(vals))
    return {"mean": m, "lo": m - half, "hi": m + half, "n": len(vals)}


# ----------------------------------------------------------------- jobs

def episode_row(ep):
    """Keep only what the tables need, so per-job JSONs stay small."""
    keep = ("outcome", "clear", "turns", "maps_reached", "return", "boss_entry_chakra_field",
            "boss_entry_chakra_all", "tank_rate", "allies_per_area_attack", "damage_taken_per_enemy_phase",
            "switches")
    return {k: ep[k] for k in keep}


def run_job(job):
    import torch
    torch.set_num_threads(1)
    from env.blazing_env import BlazingEnv
    from evaluate import run_episode, run_episodes_batched, summarize

    n = 1 if job["mode"] == "fixed" else job["episodes"]
    seeds = eval_seeds(n)
    if job["kind"] == "learned":
        agent, flags = load_agent(job["ckpt"])
        cfg = run_cfg(job["run_dir"], job["mode"])
        cfg["observation"].update(flags)
        envs = [BlazingEnv(copy.deepcopy(cfg)) for _ in range(min(SETTINGS["envs_per_job"], n))]
        eps = run_episodes_batched(envs, agent, seeds)
    else:
        from agents.baselines import AGENTS
        cfg = run_cfg(None, job["mode"])
        agent = AGENTS[job["agent"]](seed=0) if job["agent"] == "random" else AGENTS[job["agent"]]()
        env = BlazingEnv(cfg)
        eps = [run_episode(env, agent, seed=s)[0] for s in seeds]
    out = {"job": {k: job[k] for k in ("name", "seed", "mode")}, "summary": summarize(eps),
           "episodes": [episode_row(e) for e in eps]}
    Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(job["out"]).write_text(json.dumps(out))
    return job["out"]


def make_jobs(runs, baselines, modes, episodes, out_dir, force):
    jobs = []
    for run in runs:
        name = Path(run).name
        for ckpt in sorted(Path(run).glob("seed*/best.pt")):
            seed = int(ckpt.parent.name[4:])
            for mode in modes:
                jobs.append({"kind": "learned", "name": name, "seed": seed, "mode": mode, "episodes": episodes,
                             "ckpt": str(ckpt), "run_dir": str(ckpt.parent),
                             "out": str(Path(out_dir) / name / f"seed{seed}_{mode}.json")})
    for agent in baselines:
        for mode in modes:
            jobs.append({"kind": "baseline", "name": agent, "agent": agent, "seed": 0, "mode": mode,
                         "episodes": episodes, "out": str(Path(out_dir) / agent / f"seed0_{mode}.json")})
    todo = [j for j in jobs if force or not Path(j["out"]).exists()]
    # the longest jobs first, so the pool doesn't end on one straggler
    todo.sort(key=lambda j: (j["mode"] == "fixed", j["kind"] == "learned"), reverse=False)
    return jobs, todo


# ----------------------------------------------------------------- aggregation

def per_episode(eps, key):
    if key == "clear_rate":
        return [float(e["clear"]) for e in eps]
    return [e[key] for e in eps]


def seed_value(summary, key):
    if key == "clear_rate":
        return summary["clear_rate"]
    if key == "turns":
        return summary["episode_turns"][0]
    return summary[key][0]


def aggregate(jobs):
    table = {}
    for j in jobs:
        f = Path(j["out"])
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        table.setdefault(j["name"], {}).setdefault(j["mode"], []).append((j, d))
    out = {}
    for name, by_mode in table.items():
        out[name] = {}
        for mode, items in by_mode.items():
            learned = items[0][0]["kind"] == "learned"
            row = {"kind": "learned" if learned else "baseline", "seeds": sorted(j["seed"] for j, _ in items),
                   "episodes_per_seed": len(items[0][1]["episodes"])}
            for key, _ in METRICS:
                if learned:
                    row[key] = mean_ci([seed_value(d["summary"], key) for _, d in items])
                else:
                    row[key] = mean_ci(per_episode(items[0][1]["episodes"], key))
                if mode == "fixed" and learned:
                    # one episode per seed: report how many seeds cleared rather than a CI
                    row[key]["per_seed"] = [seed_value(d["summary"], key) for _, d in items]
            out[name][mode] = row
    return out


def fmt(c, key):
    if c["mean"] is None:
        return "n/a"
    p = 0 if key in ("damage_taken_per_enemy_phase", "turns") else 2
    if key == "clear_rate":
        m, h = 100 * c["mean"], (None if c["lo"] is None else 100 * (c["hi"] - c["mean"]))
        return f"{m:.1f}%" + ("" if h is None else f" ± {h:.1f}")
    s = f"{c['mean']:,.{p}f}"
    return s if c["lo"] is None else s + f" ± {c['hi'] - c['mean']:,.{p}f}"


def write_tables(summary, modes, out_dir):
    out_dir = Path(out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    order = [n for n in LABELS if n in summary] + [n for n in summary if n not in LABELS]
    lines = ["# Final evaluation", "",
             f"Deterministic policies on {SETTINGS['episodes']} held-out stages per mode (seed offset "
             f"+{SETTINGS['seed_shift']:,}, same stages for every agent). Learned runs: mean over seeds, "
             "± is the 95% CI across seeds. Baselines: ± is the 95% CI across episodes. "
             "Procedural uses shuffled lineups. Fixed is the hand-made stage_1, one episode per seed.", ""]
    for mode in modes:
        lines += [f"## {mode}", "", "| agent | seeds | " + " | ".join(lbl for _, lbl in METRICS) + " |",
                  "|---|---|" + "---|" * len(METRICS)]
        for name in order:
            row = summary[name].get(mode)
            if row is None:
                continue
            seeds = len(row["seeds"]) if row["kind"] == "learned" else "-"
            if mode == "fixed" and row["kind"] == "learned":
                cells = [f"{int(sum(row['clear_rate']['per_seed']))}/{len(row['seeds'])} cleared"] + \
                        [fmt(row[k], k) for k, _ in METRICS[1:]]
            else:
                cells = [fmt(row[k], k) for k, _ in METRICS]
            lines.append(f"| {LABELS.get(name, name)} | {seeds} | " + " | ".join(cells) + " |")
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "mode", "kind", "n_seeds", "metric", "mean", "ci_lo", "ci_hi", "n"])
        for name in order:
            for mode, row in summary[name].items():
                for key, _ in METRICS:
                    c = row[key]
                    w.writerow([name, mode, row["kind"], len(row["seeds"]), key, c["mean"], c["lo"], c["hi"], c["n"]])


# ----------------------------------------------------------------- plot

def plot_bars(summary, modes, path, names=None, heading=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import GRID, INK, INK_2, SURFACE, style

    # learned runs use RUN_STYLE, baselines are grays + hatch
    styles = {**RUN_STYLE, **BASE_STYLE}
    if names is None:
        names = MAIN_RUNS + list(BASE_STYLE)
    names = [n for n in names if n in summary]
    modes = [m for m in modes if m != "fixed"]
    if not names or not modes:
        return None
    panels = [("clear_rate", "Stage clear rate", 100, "%"), ("boss_entry_chakra_field", "Chakra on field when the boss appears", 1, "")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE)
    width = 0.8 / len(names)
    for ax, (key, title, scale, unit) in zip(axes, panels):
        style(ax)
        for i, name in enumerate(names):
            xs, ys, errs = [], [], [[], []]
            for k, mode in enumerate(modes):
                c = summary[name].get(mode, {}).get(key)
                if c is None or c["mean"] is None:
                    continue
                xs.append(k - 0.4 + width * (i + 0.5))
                ys.append(scale * c["mean"])
                lo = c["lo"] if c["lo"] is not None else c["mean"]
                hi = c["hi"] if c["hi"] is not None else c["mean"]
                # a t-interval on few seeds can leave the valid range, the bars show the possible part only
                lo, hi = max(lo, 0.0), (min(hi, 1.0) if key == "clear_rate" else min(hi, 12.0))  # 12 = largest max chakra
                errs[0].append(scale * (c["mean"] - lo))
                errs[1].append(scale * (hi - c["mean"]))
            color, hatch = styles.get(name, ("#8a8983", None))
            ax.bar(xs, ys, width * 0.92, color=color, hatch=hatch, edgecolor=SURFACE, linewidth=0.8,
                   label=LABELS.get(name, name), zorder=2)
            ax.errorbar(xs, ys, yerr=errs, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2, zorder=3)
            # light bars are hard to read, so print the value on each
            for x, y, up in zip(xs, ys, errs[1]):
                ax.text(x, y + up + (2 if scale == 100 else 0.15), f"{y:.0f}" if scale == 100 else f"{y:.1f}",
                        ha="center", va="bottom", fontsize=6, color=INK_2)
        ax.set_xticks(range(len(modes)))
        ax.set_xticklabels([("procedural (shuffled)" if m == "procedural" else m) for m in modes], fontsize=9, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylabel("percent of episodes" if unit == "%" else "chakra (avg of 3)", fontsize=8, color=INK_2)
        ax.spines["bottom"].set_color(GRID)
        if key == "clear_rate":
            ax.set_ylim(0, 112)
    handles, labels = axes[0].get_legend_handles_labels()
    ncol = len(labels) if len(labels) <= 7 else 4
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False, fontsize=8)
    fig.suptitle(heading or "Held-out evaluation, mean over seeds with 95% CI (baselines: CI over episodes)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.17 if ncol == len(labels) else 0.22, wspace=0.18)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=SETTINGS["runs"])
    ap.add_argument("--baselines", nargs="*", default=SETTINGS["baselines"])
    ap.add_argument("--modes", nargs="+", default=SETTINGS["modes"], choices=list(MODES))
    ap.add_argument("--episodes", type=int, default=SETTINGS["episodes"])
    ap.add_argument("--workers", type=int, default=SETTINGS["workers"])
    ap.add_argument("--force", action="store_true", help="redo jobs that already have a result file")
    ap.add_argument("--out", default=SETTINGS["out"])
    ap.add_argument("--plot", default=SETTINGS["plot"])
    args = ap.parse_args()
    SETTINGS["episodes"] = args.episodes

    runs = [r for r in args.runs if Path(r).exists()]
    jobs, todo = make_jobs(runs, args.baselines, args.modes, args.episodes, args.out, args.force)
    print(f"{len(jobs)} jobs, {len(todo)} to run, {args.episodes} episodes per mode, {args.workers} workers")
    if todo:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, path in enumerate(pool.imap_unordered(run_job, todo), 1):
                print(f"  [{i}/{len(todo)}] {path}", flush=True)
    summary = aggregate(jobs)
    write_tables(summary, args.modes, args.out)
    plot = plot_bars(summary, args.modes, args.plot)
    print(f"wrote {args.out}/summary.md, summary.json, summary.csv" + (f" and {plot}" if plot else ""))
    if sum(n in summary for n in ABLATION_RUNS) > 2:
        abl = plot_bars(summary, args.modes, str(Path(args.plot).parent / "ablation_bars.png"), names=ABLATION_RUNS,
                        heading="Ablations and controls, held-out evaluation (mean over seeds, 95% CI)")
        print(f"wrote {abl}")


if __name__ == "__main__":
    main()
