"""
Learning curves and baseline comparisons.

    python -m analysis.plots --runs runs/ppo_jitter --mode jitter
    python -m analysis.plots --runs runs/ppo_jitter runs/pdqn_jitter --mode jitter --out media/plots/jitter

Reads runs/<name>/seed*/metrics.jsonl (mean over seeds, band = min to max) and
runs/baselines/<agent>_<mode>.json for the flat baseline lines.

Colors: colorblind-friendly blue and orange for the learned agents. Baselines are
gray with their own dash styles and direct labels, so nothing relies on color alone.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = ["#2a78d6", "#eb6834"]  # colorblind-friendly blue and orange
SURFACE = "#fcfcfb"
INK, INK_2, INK_3, GRID = "#0b0b0b", "#52514e", "#8a8983", "#e2e1dc"
BASELINES = [("greedy_secret", "Secret greedy", "--"), ("greedy_ninjutsu", "Ninjutsu greedy", "-."),
             ("random", "Random", ":")]
LABELS = {"ppo": "Hybrid PPO", "pdqn": "P-DQN"}

# (metrics.jsonl key, baseline summary key, panel title, y label)
PANELS = [
    ("eval_return", "return", "Mean return", "return"),
    ("eval_clear_rate", "clear_rate", "Stage clear rate", "fraction of episodes"),
    ("eval_boss_chakra_field", "boss_entry_chakra_field", "Chakra on field when the boss appears", "chakra (avg of 3)"),
    ("eval_allies_per_area", "allies_per_area_attack", "Allies caught per enemy area attack", "allies"),
    ("eval_tank_rate", "tank_rate", "Enemy hits landing on a type-advantaged ally", "fraction of hits"),
    ("eval_dmg_taken_per_phase", "damage_taken_per_enemy_phase", "Damage taken per enemy phase", "HP"),
]


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def load_runs(run_dir):
    seeds = []
    for f in sorted(Path(run_dir).glob("seed*/metrics.jsonl")):
        rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        if rows:
            seeds.append(rows)
    return seeds


def curve(seeds, key):
    """Steps and per-seed values on a shared step grid (shortest run wins)."""
    n = min(len(s) for s in seeds)
    steps = np.array([r["step"] for r in seeds[0][:n]])
    vals = np.array([[np.nan if r.get(key) is None else r[key] for r in s[:n]] for s in seeds], dtype=float)
    return steps, vals


BASELINE_DIR = Path("runs/baselines")


def baseline_value(mode, agent, key):
    f = BASELINE_DIR / f"{agent}_{mode}.json"
    if not f.exists():
        return None
    v = json.loads(f.read_text())[key]
    return v[0] if isinstance(v, list) else v


def plot_curves(runs, mode, out, smooth=3, tag=""):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), facecolor=SURFACE)
    for ax, (key, bkey, title, ylab) in zip(axes.flat, PANELS):
        style(ax)
        xmax = 0
        for color, run in zip(SERIES, runs):
            seeds = load_runs(run)
            if not seeds:
                continue
            steps, vals = curve(seeds, key)
            if smooth > 1:
                # trailing average, so the first and last points are not dragged toward zero
                vals = np.array([[np.nanmean(v[max(0, i - smooth + 1):i + 1]) for i in range(len(v))] for v in vals])
            mean = np.nanmean(vals, axis=0)
            name = Path(run).name
            algo = name.split("_")[0]
            label = LABELS.get(algo, algo) + (" + relational obs" if name.endswith("_rel") else "")
            n = len(seeds)
            ax.plot(steps, mean, color=color, linewidth=2, label=f"{label} ({n} seed{'s' if n > 1 else ''})")
            if len(seeds) > 1:
                ax.fill_between(steps, np.nanmin(vals, 0), np.nanmax(vals, 0), color=color, alpha=0.15, linewidth=0)
            xmax = max(xmax, steps[-1])
        placed = []
        for agent, name, ls in BASELINES:
            v = baseline_value(mode, agent, bkey)
            if v is None:
                continue
            ax.axhline(v, color=INK_3 if agent == "random" else INK_2, linestyle=ls, linewidth=1.3, label=name)
            placed.append((v, name))
        # direct labels at the right end, nudged apart when two baselines sit close together
        if xmax and placed:
            lo, hi = ax.get_ylim()
            gap = 0.06 * (hi - lo)
            ys = []
            for v, name in sorted(placed):
                y = v if not ys or v - ys[-1] >= gap else ys[-1] + gap
                ys.append(y)
                ax.text(xmax, y, f" {name}", color=INK_2, fontsize=7, va="center", ha="left")
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylabel(ylab, fontsize=8, color=INK_2)
        ax.set_xlabel("env steps (ally turns)", fontsize=8, color=INK_2)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e6:.1f}M"))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
    fig.suptitle(f"Training on '{mode}' stages, evaluated on held-out seeds (deterministic policy)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 0.97, 0.96))
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"curves_{mode}{tag}.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run folders, each holding seed*/metrics.jsonl")
    ap.add_argument("--mode", default="jitter", help="which baseline JSONs to draw")
    ap.add_argument("--out", default="media/plots")
    ap.add_argument("--smooth", type=int, default=3)
    ap.add_argument("--baselines", default="runs/baselines", help="folder with <agent>_<mode>.json summaries")
    ap.add_argument("--tag", default="", help="added to the file name, e.g. _limited")
    args = ap.parse_args()
    global BASELINE_DIR
    BASELINE_DIR = Path(args.baselines)
    print("saved", plot_curves(args.runs, args.mode, Path(args.out), args.smooth, args.tag))


if __name__ == "__main__":
    main()
