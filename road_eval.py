"""
Ninja Road evaluation: 9-map roads (3 loops of a 3-map stage, bosses on maps 3, 6 and 9).

Covers two experiments with the same held-out roads for every agent:
  E1  zero-shot: agents trained on 3-map stages play the full road
  E2-E4  road-trained runs (warm start, from scratch, warm start without late starts)

Conditions per learned seed:
  normal   the policy, untouched
  nostall  at every stall spot before a boss (any loop, boss-map grunt waves included) the
           turn is replaced by the cheapest kill, as in stall_test.py. Shows whether the
           agent still needs stalling once chakra carries across loops and bosses refund it.

Per episode it tracks: full clear, maps cleared, bosses beaten, chakra on the field when
each boss appears, chakra when each map starts, and stall turns per loop.

    python road_eval.py                                      # defaults below
    python road_eval.py --runs runs/ppo_mixed_10M runs/ppo_road3_ft --episodes 100
    python road_eval.py --conditions normal --workers 8

Per-job JSONs go to runs/road_eval/<run>/seed<k>_<mode>_<condition>.json and are reused
(--force redoes them). Writes summary.json / summary.md there and plots/road_*.png.
"""

import argparse
import copy
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from final_eval import BASE_STYLE, LABELS, RUN_STYLE, eval_seeds, load_agent, mean_ci, run_cfg
from stall_test import kill_option

SETTINGS = {
    "runs": ["runs/ppo_jitter", "runs/pdqn_jitter", "runs/ppo_mixed_10M", "runs/pdqn_mixed_10M",
             "runs/ppo_jitter_noheal", "runs/ppo_jitter_ckreset", "runs/ppo_mixed_10M_ckreset",
             "runs/ppo_jitter_limited_5M", "runs/ppo_jitter_rel",
             "runs/ppo_road3_ft", "runs/ppo_road3_ft_nolate", "runs/ppo_road3_scratch"],
    "baselines": ["greedy_secret", "greedy_ninjutsu", "random"],
    "modes": ["jitter", "procedural"],
    "conditions": ["normal", "nostall"],
    "loops": 3,
    "episodes": 200,
    "envs_per_job": 50,
    "workers": 14,
    "reach_margin": 0.9,
    "out": "runs/road_eval",
    "plots": "plots",
}

ROAD_LABELS = {**LABELS, "ppo_road3_ft": "PPO road (warm start)", "ppo_road3_ft_nolate": "PPO road (warm, no late starts)",
               "ppo_road3_scratch": "PPO road (from scratch)"}
# road runs get the hues the 3-map plots use for ablations, they never share a figure
ROAD_STYLE = {**RUN_STYLE, "ppo_road3_ft": ("#6250d6", None), "ppo_road3_ft_nolate": ("#e87ba4", None),
              "ppo_road3_scratch": ("#e34948", None)}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
# figure line-ups: zero-shot vs road-trained, and the ablations zero-shot
MAIN_NAMES = ["ppo_jitter", "ppo_mixed_10M", "pdqn_mixed_10M", "ppo_road3_ft", "ppo_road3_ft_nolate",
              "ppo_road3_scratch", "greedy_secret"]
ABLATION_NAMES = ["ppo_jitter", "ppo_jitter_noheal", "ppo_jitter_ckreset", "ppo_jitter_limited_5M",
                  "ppo_jitter_rel", "ppo_mixed_10M", "ppo_mixed_10M_ckreset"]


# ----------------------------------------------------------------- playing

def road_cfg(run_dir, mode, loops):
    cfg = run_cfg(run_dir, mode)
    cfg["road"]["loops"] = loops
    cfg["road"]["late_start_prob"] = 0.0  # every road starts at map 1
    return cfg


def play(envs, agent, seeds, condition, reach_margin):
    """Batched for networks (act_batch), one env at a time for the heuristic baselines."""
    batched = hasattr(agent, "act_batch")
    out = [None] * len(seeds)
    for start in range(0, len(seeds), len(envs)):
        chunk = list(range(start, min(start + len(envs), len(seeds))))
        live = {}
        for env, k in zip(envs, chunk):
            obs, info = env.reset(seed=seeds[k])
            loops = env.engine.stage.get("loops", 1)
            live[k] = {"env": env, "obs": obs, "info": info, "stall": [0] * loops, "overrides": 0}
        while live:
            ks = list(live)
            if batched:
                acts = agent.act_batch(np.stack([live[k]["obs"] for k in ks]),
                                       np.stack([live[k]["info"]["action_mask"]["attack"] for k in ks]))
            else:
                acts = [agent.act(live[k]["obs"], live[k]["info"], live[k]["env"]) for k in ks]
            for k, a in zip(ks, acts):
                st = live[k]
                e = st["env"].engine
                loop = e.map_idx // e.stage.get("loop_len", 3)
                kill = kill_option(e, st["info"], reach_margin, boss_map=True)
                target = e.live_enemies()[0] if kill is not None else None
                if kill is not None and condition == "nostall":
                    a = kill
                    st["overrides"] += 1
                obs, r, term, trunc, info = st["env"].step(a)
                if target is not None and target.alive:
                    st["stall"][loop] += 1  # could have killed it this turn, left it alive
                if term or trunc:
                    ep = info["episode"]
                    out[k] = {
                        "clear": bool(ep["clear"]), "outcome": ep["outcome"], "turns": ep["turns"],
                        "maps_cleared": ep["maps_cleared"], "bosses_defeated": ep["bosses_defeated"],
                        "boss_chakra": [b["chakra_field"] for b in ep["boss_entries"]],
                        "map_start_chakra": ep["map_start_chakra"],
                        "stall": st["stall"], "overrides": st["overrides"],
                    }
                    del live[k]
                else:
                    st["obs"], st["info"] = obs, info
    return out


def run_job(job):
    import torch
    torch.set_num_threads(1)
    from env.blazing_env import BlazingEnv
    seeds = eval_seeds(job["episodes"])
    if job["kind"] == "learned":
        agent, flags = load_agent(job["ckpt"])
        cfg = road_cfg(job["run_dir"], job["mode"], job["loops"])
        cfg["observation"].update(flags)
        envs = [BlazingEnv(copy.deepcopy(cfg)) for _ in range(min(SETTINGS["envs_per_job"], len(seeds)))]
    else:
        from agents.baselines import AGENTS
        agent = AGENTS[job["agent"]](seed=0) if job["agent"] == "random" else AGENTS[job["agent"]]()
        envs = [BlazingEnv(road_cfg(None, job["mode"], job["loops"]))]
    eps = play(envs, agent, seeds, job["condition"], SETTINGS["reach_margin"])
    Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(job["out"]).write_text(json.dumps({"job": {k: job[k] for k in ("name", "seed", "mode", "condition")},
                                            "episodes": eps}))
    return job["out"]


def make_jobs(runs, baselines, modes, conditions, episodes, loops, out_dir, force):
    jobs = []
    for run in runs:
        name = Path(run).name
        for ckpt in sorted(Path(run).glob("seed*/best.pt")):
            seed = int(ckpt.parent.name[4:])
            for mode in modes:
                for cond in conditions:
                    jobs.append({"kind": "learned", "name": name, "seed": seed, "mode": mode, "condition": cond,
                                 "episodes": episodes, "loops": loops, "ckpt": str(ckpt), "run_dir": str(ckpt.parent),
                                 "out": str(Path(out_dir) / name / f"seed{seed}_{mode}_{cond}.json")})
    for agent in baselines:  # heuristics never stall, so only the normal condition
        for mode in modes:
            jobs.append({"kind": "baseline", "name": agent, "agent": agent, "seed": 0, "mode": mode,
                         "condition": "normal", "episodes": episodes, "loops": loops,
                         "out": str(Path(out_dir) / agent / f"seed0_{mode}_normal.json")})
    todo = [j for j in jobs if force or not Path(j["out"]).exists()]
    todo.sort(key=lambda j: j["kind"] == "learned")  # slow single-env baselines start first
    return jobs, todo


# ----------------------------------------------------------------- aggregation

def seed_metrics(eps, loops):
    def avg(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    m = {"clear_rate": avg([e["clear"] for e in eps]), "maps_cleared": avg([e["maps_cleared"] for e in eps]),
         "turns": avg([e["turns"] for e in eps]), "overrides": avg([e["overrides"] for e in eps])}
    n_maps = 3 * loops
    # survival: share of roads with at least k maps cleared
    m["survival"] = [avg([e["maps_cleared"] >= k for e in eps]) for k in range(1, n_maps + 1)]
    for b in range(loops):
        m[f"boss{b + 1}_beaten"] = avg([e["bosses_defeated"] > b for e in eps])
        m[f"boss{b + 1}_chakra"] = avg([e["boss_chakra"][b] if len(e["boss_chakra"]) > b else None for e in eps])
        # stall turns per loop, over roads that got that far
        m[f"loop{b + 1}_stall"] = avg([e["stall"][b] if e["maps_cleared"] >= 3 * b else None for e in eps])
        if b > 0:  # chakra carried into the first map of a new loop
            m[f"map{3 * b + 1}_start_chakra"] = avg([e["map_start_chakra"][3 * b] if len(e["map_start_chakra"]) > 3 * b
                                                     else None for e in eps])
    return m


def aggregate(jobs, loops):
    table = {}
    for j in jobs:
        f = Path(j["out"])
        if f.exists():
            d = json.loads(f.read_text())
            table.setdefault((j["name"], j["mode"], j["condition"]), []).append((j, seed_metrics(d["episodes"], loops)))
    out = {}
    for (name, mode, cond), items in table.items():
        kind = items[0][0]["kind"]
        row = {"kind": kind, "seeds": sorted(j["seed"] for j, _ in items)}
        for key in items[0][1]:
            if key == "survival":
                row[key] = [mean_ci([m[key][i] for _, m in items]) for i in range(len(items[0][1][key]))]
            else:
                row[key] = mean_ci([m[key] for _, m in items])
        out.setdefault(name, {}).setdefault(mode, {})[cond] = row
    return out


def fmt(c, pct=False, p=1):
    if c is None or c["mean"] is None:
        return "n/a"
    s = 100 if pct else 1
    h = "" if c["lo"] is None else f" ± {s * (c['hi'] - c['mean']):.{p}f}"
    return f"{s * c['mean']:.{p}f}" + ("%" if pct else "") + h


def write_tables(summary, modes, loops, out_dir, episodes):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    order = [n for n in ROAD_LABELS if n in summary] + [n for n in summary if n not in ROAD_LABELS]
    cols = [("clear_rate", "full road clear", True), ("maps_cleared", "maps cleared", False)]
    cols += [(f"boss{b + 1}_beaten", f"boss {b + 1} beaten", True) for b in range(loops)]
    cols += [(f"boss{b + 1}_chakra", f"chakra at boss {b + 1}", False) for b in range(loops)]
    cols += [(f"map{3 * b + 1}_start_chakra", f"chakra entering map {3 * b + 1}", False) for b in range(1, loops)]
    cols += [(f"loop{b + 1}_stall", f"stall turns loop {b + 1}", False) for b in range(loops)]
    lines = ["# Ninja Road evaluation", "",
             f"{3 * loops}-map roads ({loops} loops, bosses every 3 maps), {episodes} held-out roads per mode, same "
             "roads for every agent. Learned runs: mean over seeds, ± is the 95% CI across seeds. Baselines: one run, "
             "no CI. Procedural uses shuffled lineups. Stall turns: a killable last enemy before a boss was left "
             "alive (counted over roads that reached the loop). nostall forces that kill everywhere.", ""]
    for mode in modes:
        lines += [f"## {mode}", "", "| agent | condition | seeds | " + " | ".join(c[1] for c in cols) + " |",
                  "|---|---|---|" + "---|" * len(cols)]
        for name in order:
            for cond, row in summary[name].get(mode, {}).items():
                seeds = len(row["seeds"]) if row["kind"] == "learned" else "-"
                cells = [fmt(row[k], pct, 1 if pct else 2) for k, _, pct in cols]
                lines.append(f"| {ROAD_LABELS.get(name, name)} | {cond} | {seeds} | " + " | ".join(cells) + " |")
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------- plots

def _style_of(name):
    return {**ROAD_STYLE, **BASE_STYLE}.get(name, ("#8a8983", None))


def plot_survival(summary, modes, names, path, heading):
    """How far down the road each agent gets: % of roads with at least k maps cleared."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import GRID, INK, INK_2, SURFACE, style

    names = [n for n in names if n in summary]
    if not names:
        return None
    fig, axes = plt.subplots(1, len(modes), figsize=(6.5 * len(modes), 4.6), facecolor=SURFACE, squeeze=False)
    for ax, mode in zip(axes[0], modes):
        style(ax)
        n_maps = None
        for i, name in enumerate(names):
            row = summary[name].get(mode, {}).get("normal")
            if row is None:
                continue
            ys = [100 * c["mean"] for c in row["survival"]]
            n_maps = len(ys)
            xs = list(range(1, n_maps + 1))
            color, _ = _style_of(name)
            base = row["kind"] == "baseline"
            ax.plot(xs, ys, color=color, lw=1.6, ls="--" if base else "-", marker=MARKERS[i % len(MARKERS)], ms=4,
                    label=ROAD_LABELS.get(name, name), zorder=3)
            if not base:
                lo = [100 * max(c["lo"], 0) if c["lo"] is not None else y for c, y in zip(row["survival"], ys)]
                hi = [100 * min(c["hi"], 1) if c["hi"] is not None else y for c, y in zip(row["survival"], ys)]
                ax.fill_between(xs, lo, hi, color=color, alpha=0.12, lw=0, zorder=2)
        if n_maps:
            for b in range(3, n_maps + 1, 3):  # boss maps
                ax.axvline(b, color=GRID, lw=1.0, ls=":", zorder=1)
                ax.text(b, 103, "boss", ha="center", fontsize=7, color=INK_2)
            ax.set_xticks(range(1, n_maps + 1))
        ax.set_ylim(0, 108)
        ax.set_xlabel("maps cleared (at least)", fontsize=8, color=INK_2)
        ax.set_ylabel("percent of roads", fontsize=8, color=INK_2)
        ax.set_title("procedural (shuffled)" if mode == "procedural" else mode, fontsize=10, color=INK, loc="left")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False, fontsize=8)
    fig.suptitle(heading, fontsize=11, color=INK, x=0.01, ha="left")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.25 if len(labels) > 4 else 0.2, wspace=0.15)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_bars(summary, mode, names, path, loops):
    """Left: full-road clear, normal vs forced kill. Right: chakra when each boss appears."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plots import GRID, INK, INK_2, SURFACE, style

    names = [n for n in names if n in summary and mode in summary[n]]
    if not names:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE)
    width = 0.8 / len(names)
    panels = [(axes[0], [("clear_rate", "normal"), ("clear_rate", "nostall")], ["normal", "forced kill (no stall)"],
               "Full 9-map road clear", 100),
              (axes[1], [(f"boss{b + 1}_chakra", "normal") for b in range(loops)],
               [f"boss {b + 1}" for b in range(loops)], "Chakra on field when the boss appears", 1)]
    for ax, groups, ticks, title, scale in panels:
        style(ax)
        for i, name in enumerate(names):
            xs, ys, lo_e, hi_e = [], [], [], []
            for g, (key, cond) in enumerate(groups):
                c = summary[name][mode].get(cond, {}).get(key)
                if c is None or c["mean"] is None:
                    continue
                cap = 1.0 if scale == 100 else 12.0
                lo = max(c["lo"], 0.0) if c["lo"] is not None else c["mean"]
                hi = min(c["hi"], cap) if c["hi"] is not None else c["mean"]
                xs.append(g - 0.4 + width * (i + 0.5))
                ys.append(scale * c["mean"])
                lo_e.append(scale * (c["mean"] - lo))
                hi_e.append(scale * (hi - c["mean"]))
            color, hatch = _style_of(name)
            ax.bar(xs, ys, width * 0.92, color=color, hatch=hatch, edgecolor=SURFACE, linewidth=0.8,
                   label=ROAD_LABELS.get(name, name), zorder=2)
            ax.errorbar(xs, ys, yerr=[lo_e, hi_e], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2, zorder=3)
            for x, y, up in zip(xs, ys, hi_e):
                ax.text(x, y + up + (2 if scale == 100 else 0.15), f"{y:.0f}" if scale == 100 else f"{y:.1f}",
                        ha="center", va="bottom", fontsize=6, color=INK_2)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(ticks, fontsize=9, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylabel("percent of roads" if scale == 100 else "chakra (avg of 3)", fontsize=8, color=INK_2)
        ax.spines["bottom"].set_color(GRID)
        if scale == 100:
            ax.set_ylim(0, 112)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), frameon=False, fontsize=8)
    mode_name = "procedural (shuffled)" if mode == "procedural" else mode
    fig.suptitle(f"Ninja Road ({3 * loops} maps), {mode_name}: mean over seeds with 95% CI",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.25 if len(labels) > 4 else 0.18, wspace=0.18)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=SETTINGS["runs"])
    ap.add_argument("--baselines", nargs="*", default=SETTINGS["baselines"])
    ap.add_argument("--modes", nargs="+", default=SETTINGS["modes"])
    ap.add_argument("--conditions", nargs="+", default=SETTINGS["conditions"], choices=["normal", "nostall"])
    ap.add_argument("--loops", type=int, default=SETTINGS["loops"])
    ap.add_argument("--episodes", type=int, default=SETTINGS["episodes"])
    ap.add_argument("--workers", type=int, default=SETTINGS["workers"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=SETTINGS["out"])
    ap.add_argument("--plots", default=SETTINGS["plots"])
    args = ap.parse_args()

    runs = [r for r in args.runs if list(Path(r).glob("seed*/best.pt"))]
    jobs, todo = make_jobs(runs, args.baselines, args.modes, args.conditions, args.episodes, args.loops,
                           args.out, args.force)
    print(f"{len(jobs)} jobs, {len(todo)} to run, {args.episodes} roads each, {args.workers} workers", flush=True)
    if todo:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, path in enumerate(pool.imap_unordered(run_job, todo), 1):
                print(f"  [{i}/{len(todo)}] {path}", flush=True)
    summary = aggregate(jobs, args.loops)
    write_tables(summary, args.modes, args.loops, args.out, args.episodes)
    p = Path(args.plots)
    made = [plot_survival(summary, args.modes, MAIN_NAMES + ["greedy_ninjutsu"], p / "road_survival.png",
                          f"How far down a {3 * args.loops}-map Ninja Road each agent gets (mean over seeds, 95% CI)"),
            plot_survival(summary, args.modes, ABLATION_NAMES, p / "road_survival_ablation.png",
                          "Zero-shot on the road: 3-map ablations and controls")]
    made += [plot_bars(summary, m, MAIN_NAMES, p / f"road_bars_{m}.png", args.loops) for m in args.modes]
    print(f"wrote {args.out}/summary.md and " + ", ".join(str(x) for x in made if x))


if __name__ == "__main__":
    main()
