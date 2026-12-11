"""
Figures for the IEEE report, sized for one 3.5 inch column and drawn from the result files.

    python -m analysis.report_figs

Writes report/figs/*.pdf (and a game frame as .png).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from analysis.plots import GRID, INK, INK_2, curve, load_runs

SETTINGS = {
    "out": "report/figs",
    "width": 3.45,  # one IEEE column, inches
    "font": 7.5,
    "frame": ("media/gifs/ppo_stage1.gif", 73),
    "stall_summary": "runs/stall_test/summary.json",
    "road_summary": "runs/road_eval/summary.json",
    "smooth": 5,  # evals averaged in the learning curves (one eval = 20k steps)
}
SHADES = ["#1c4f8f", "#5b9be6", "#b9d4f5"]
COLORS = {"ppo": "#2a78d6", "pdqn": "#eb6834", "mixed": "#1baf7a", "road": "#6250d6", "scratch": "#e34948",
          "greedy": "#52514e"}

plt.rcParams.update({"font.size": SETTINGS["font"], "axes.titlesize": SETTINGS["font"] + 0.5,
                     "legend.fontsize": SETTINGS["font"] - 0.5, "pdf.fonttype": 42, "font.family": "serif",
                     "font.serif": ["Times New Roman", "Times", "DejaVu Serif"]})


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=2)
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    out = Path(SETTINGS["out"])
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", out / f"{name}.pdf")


def fig_frame():
    path, idx = SETTINGS["frame"]
    im = Image.open(path)
    im.seek(idx)
    im = im.convert("RGB")
    out = Path(SETTINGS["out"]) / "frame.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    print("wrote", out)


def fig_curves():
    """Held-out clear rate during training: jitter-trained and mixed-trained, PPO vs P-DQN."""
    fig, axes = plt.subplots(1, 2, figsize=(SETTINGS["width"], 1.55), sharey=True)
    panels = [("(a) trained on jitter", [("runs/ppo_jitter", "PPO", COLORS["ppo"]),
                                          ("runs/pdqn_jitter", "P-DQN", COLORS["pdqn"])]),
              ("(b) trained on mixed", [("runs/ppo_mixed_10M", "PPO", COLORS["ppo"]),
                                         ("runs/pdqn_mixed_10M", "P-DQN", COLORS["pdqn"])])]
    k = SETTINGS["smooth"]
    for ax, (title, runs) in zip(axes, panels):
        style(ax)
        for run, label, color in runs:
            steps, vals = curve(load_runs(run), "eval_clear_rate")
            # trailing average, so the ends are not pulled toward zero
            vals = np.array([[np.nanmean(v[max(0, i - k + 1):i + 1]) for i in range(len(v))] for v in vals])
            ax.plot(steps / 1e6, 100 * vals.mean(0), color=color, linewidth=1.2, label=label)
            ax.fill_between(steps / 1e6, 100 * vals.min(0), 100 * vals.max(0), color=color, alpha=0.15, linewidth=0)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("environment steps (M)", color=INK_2)
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("held-out clear rate (%)", color=INK_2)
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(w_pad=0.6)
    save(fig, "curves")


def fig_stall():
    """Forced-kill test: clear rate and chakra at the boss under three conditions."""
    s = json.loads(Path(SETTINGS["stall_summary"]).read_text())
    cases = [("ppo_jitter", "jitter", "PPO\njitter"), ("pdqn_jitter", "jitter", "P-DQN\njitter"),
             ("ppo_mixed_10M", "procedural", "PPO mixed\nnew stages"),
             ("ppo_jitter_ckreset", "jitter", "PPO\nchakra reset")]
    conds = [("normal", "normal play"), ("nostall", "kill forced on maps 1-2"),
             ("nostall_all", "kill forced before the boss")]
    fig, axes = plt.subplots(2, 1, figsize=(SETTINGS["width"], 2.75), sharex=True,
                             gridspec_kw={"height_ratios": [1.25, 1]})
    for ax, key, scale, ymax, fmt in [(axes[0], "clear_rate", 100, 112, "{:.0f}"),
                                      (axes[1], "boss_chakra", 1, 12.5, "{:.1f}")]:
        style(ax)
        w = 0.8 / len(conds)
        for c, (cond, label) in enumerate(conds):
            xs = np.arange(len(cases)) - 0.4 + w * (c + 0.5)
            m = [scale * s[r][mode][key][cond]["mean"] for r, mode, _ in cases]
            lo = [scale * s[r][mode][key][cond]["lo"] for r, mode, _ in cases]
            hi = [min(scale * s[r][mode][key][cond]["hi"], ymax) for r, mode, _ in cases]
            ax.bar(xs, m, w * 0.92, color=SHADES[c], label=label, zorder=2)
            ax.vlines(xs, lo, hi, color=INK, linewidth=0.6, zorder=3)
            for x, y, h in zip(xs, m, hi):
                ax.text(x, max(y, h) + ymax * 0.015, fmt.format(y), ha="center", va="bottom", fontsize=5.6,
                        color=INK)
        ax.set_ylim(0, ymax)
    axes[0].set_ylabel("clear rate (%)", color=INK_2)
    axes[1].set_ylabel("chakra at boss", color=INK_2)
    axes[0].set_yticks([0, 50, 100])
    axes[1].set_yticks([0, 4, 8, 12])
    axes[1].set_xticks(range(len(cases)))
    axes[1].set_xticklabels([c[2] for c in cases])
    axes[0].legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1,
                   columnspacing=0.8)
    fig.tight_layout(h_pad=0.4)
    save(fig, "stall")


def fig_road():
    """Share of 9-map roads (new stages) still alive after each map."""
    r = json.loads(Path(SETTINGS["road_summary"]).read_text())
    lines = [("ppo_road3_ft", "E2 road-trained, warm start", COLORS["road"], "-", "D"),
             ("ppo_mixed_10M", "E1 PPO mixed, zero-shot", COLORS["mixed"], "-", "s"),
             ("ppo_road3_scratch", "E3 road-trained, from scratch", COLORS["scratch"], "-", "P"),
             ("ppo_jitter", "PPO jitter, zero-shot", COLORS["ppo"], "-", "o"),
             ("pdqn_mixed_10M", "P-DQN mixed, zero-shot", COLORS["pdqn"], "-", "^"),
             ("greedy_secret", "Secret greedy", COLORS["greedy"], "--", "x")]
    fig, ax = plt.subplots(figsize=(SETTINGS["width"], 1.9))
    style(ax)
    xs = np.arange(1, 10)
    for name, label, color, ls, mk in lines:
        surv = r[name]["procedural"]["normal"]["survival"]
        ax.plot(xs, [100 * p["mean"] for p in surv], ls, color=color, marker=mk, markersize=2.8, linewidth=1.1,
                label=label, zorder=3)
        if surv[0]["lo"] is not None:
            ax.fill_between(xs, [100 * p["lo"] for p in surv], [min(100, 100 * p["hi"]) for p in surv], color=color,
                            alpha=0.12, linewidth=0)
    for b in (3, 6, 9):
        ax.axvline(b, color=GRID, linestyle=":", linewidth=0.8, zorder=1)
        ax.text(b, 103, "boss", ha="center", fontsize=6, color=INK_2)
    ax.set_xticks(xs)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("maps cleared (at least)", color=INK_2)
    ax.set_ylabel("roads (%)", color=INK_2)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.27), handlelength=1.8,
              columnspacing=1.0)
    save(fig, "road")


if __name__ == "__main__":
    fig_frame()
    fig_curves()
    fig_stall()
    fig_road()
