"""
Causal test of stalling, which checks whether keeping the last enemy alive actually helps win.

Each trained seed plays the same held-out stages twice:
  normal    the trained policy, untouched
  no-stall  same policy, except at a "stall spot": a non-boss map is down to one enemy
            and some affordable attack is predicted to kill it this turn. There the
            turn is replaced by that kill (cheapest killing attack, front unit
            preferred, standing just inside its reach). So the only thing taken away
            is the choice to leave a killable last enemy alive; fights the agent can't
            finish in one hit (a lone mid-boss, say) are still played by the policy.

Stall turns = turns at a stall spot after which that enemy is still alive.

If stalling is what charges chakra for the boss, the override should cut chakra at
boss entry, and the boss map should get harder (lower clear rate given the boss was
reached, more damage taken there). Paired per seed, so stage luck cancels out.

    python -m analysis.stall_test                                  # ppo_jitter + pdqn_jitter, 300 jitter stages
    python -m analysis.stall_test --runs runs/ppo_jitter runs/pdqn_jitter runs/ppo_mixed_10M --modes jitter procedural
    python -m analysis.stall_test --episodes 100 --workers 4

Per-job JSONs in runs/stall_test/<run>/seed<k>_<mode>_<condition>.json are reused
(--force redoes them). Writes summary.json / summary.md there and media/plots/stall_test.png.
"""

import argparse
import copy
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from analysis.final_eval import LABELS, MAIN_RUNS, RUN_STYLE, eval_seeds, load_agent, mean_ci, run_cfg

SETTINGS = {
    "runs": ["runs/ppo_jitter", "runs/pdqn_jitter"],
    "modes": ["jitter"],
    "episodes": 300,
    "envs_per_job": 50,
    "workers": 8,
    "reach_margin": 0.9,   # stand at this fraction of the attack's reach, like the greedy baselines
    "out": "runs/stall_test",
    "plot": "media/plots/stall_test.png",
}
CONDITIONS = ["normal", "nostall", "nostall_all"]
# nostall      forced kill at stall spots on maps 1-2
# nostall_all  also on the boss map's opening grunt wave, before the boss shows up
# ablation plot: jitter-trained variants on jitter, the mixed pair on procedural where stalling matters most
ABLATION_GROUPS = [("ppo_jitter", "jitter"), ("ppo_jitter_noheal", "jitter"), ("ppo_jitter_ckreset", "jitter"),
                   ("ppo_jitter_limited_5M", "jitter"), ("ppo_jitter_rel", "jitter"),
                   ("ppo_mixed_10M", "procedural"), ("ppo_mixed_10M_ckreset", "procedural")]

# per-seed metric -> label
METRICS = [
    ("clear_rate", "clear rate"),
    ("clear_given_boss", "clear rate given boss reached"),
    ("boss_reached", "boss reached"),
    ("boss_chakra", "chakra at boss"),
    ("stall_turns", "stall turns on maps 1-2 (killable last enemy left alive)"),
    ("stall_turns_boss_map", "stall turns on the boss map, before the boss"),
    ("stall_eps", "episodes with a stall on maps 1-2"),
    ("boss_dmg", "dmg taken on boss map"),
    ("boss_dmg_per_phase", "boss-map dmg / phase"),
    ("turns", "turns"),
]


# the override

def on_boss_map(e):
    loop_len = e.stage.get("loop_len", len(e.stage["maps"]))
    return e.map_idx % loop_len == loop_len - 1


def kill_option(e, info, reach_margin, boss_map=False):
    """
    At a stall spot, the action that kills the last enemy now, else None.
    A stall spot: non-boss map, no wave waiting to spawn, one enemy left, and an
    affordable attack whose predicted damage covers its HP.
    """
    from env.engine import ATTACKS
    live = e.live_enemies()
    if e.pending_wave is not None or len(live) != 1:
        return None
    # boss_map=True also covers the boss map's grunt waves, as long as no boss is up yet
    if on_boss_map(e) and (not boss_map or any(u.boss for u in live)):
        return None
    target, s = live[0], e.acting_slot
    mask = info["action_mask"]["attack"]
    killers = []  # (cost, switch, kind)
    for switch, unit in ((0, e.front(s)), (1, e.back(s))):
        for kind in ("basic", "ninjutsu", "secret"):
            if not mask[switch][ATTACKS.index(kind)]:
                continue
            # no link bonus and no follow-ups in the estimate, so a predicted kill is a real kill
            dmg = e._damage(unit.atk, e._move_mult(unit, kind), e.element_mult(unit.element, target.element), 1.0)
            if dmg >= target.hp:
                killers.append((e.cost(unit, kind), switch, kind))
    if not killers:
        return None
    _, switch, kind = min(killers)  # cheapest kill, staying on the field when it's a tie
    unit = e.back(s) if switch else e.front(s)
    pos = e.front(s).pos  # a unit that switches in takes the front unit's spot
    d = pos - target.pos
    dist = float(np.linalg.norm(d))
    reach = reach_margin * e.cfg["ranges"]["reach"][unit.spec(kind)["reach"]]
    goal = pos if dist <= reach else target.pos + d / max(dist, 1e-9) * reach
    return {"switch": switch, "attack": ATTACKS.index(kind), "move": e.move_action(pos, goal)}


def play(envs, agent, seeds, condition, reach_margin):
    """
    Like evaluate.run_episodes_batched, plus per-episode stall and boss-map tracking.
    With override=True every stall spot is replaced by the kill.
    """
    out = [None] * len(seeds)
    for start in range(0, len(seeds), len(envs)):
        chunk = list(range(start, min(start + len(envs), len(seeds))))
        live = {}
        for env, k in zip(envs, chunk):
            obs, info = env.reset(seed=seeds[k])
            live[k] = {"env": env, "obs": obs, "info": info, "stall": 0, "stall_bm": 0, "spots": 0, "overrides": 0,
                       "boss_dmg0": None, "boss_ph0": None}
        while live:
            ks = list(live)
            acts = agent.act_batch(np.stack([live[k]["obs"] for k in ks]),
                                   np.stack([live[k]["info"]["action_mask"]["attack"] for k in ks]))
            for k, a in zip(ks, acts):
                st = live[k]
                e = st["env"].engine
                last_map = len(e.stage["maps"]) - 1
                kill = kill_option(e, st["info"], reach_margin, boss_map=True)
                on_boss_map = e.map_idx >= last_map
                if kill is not None:
                    st["spots"] += not on_boss_map
                    target = e.live_enemies()[0]
                    if condition == "nostall_all" or (condition == "nostall" and not on_boss_map):
                        a = kill
                        st["overrides"] += 1
                before_map, dmg_before, ph_before = e.map_idx, e.stats["damage_taken"], e.enemy_phases
                obs, r, term, trunc, info = st["env"].step(a)
                # damage only happens in enemy phases, which come after a map change inside a step,
                # so everything from the step that opened the boss map belongs to the boss map
                if kill is not None and target.alive:
                    st["stall_bm" if on_boss_map else "stall"] += 1  # could have killed it, left it alive
                if before_map < last_map and e.map_idx == last_map:
                    st["boss_dmg0"], st["boss_ph0"] = dmg_before, ph_before
                if term or trunc:
                    ep = info["episode"]
                    boss = st["boss_dmg0"] is not None
                    out[k] = {
                        "clear": bool(ep["clear"]), "outcome": ep["outcome"], "turns": ep["turns"],
                        "maps_reached": ep["maps_reached"], "boss_reached": ep["boss_entry_chakra_field"] is not None,
                        "boss_chakra": ep["boss_entry_chakra_field"], "stall_turns": st["stall"],
                        "stall_turns_boss_map": st["stall_bm"], "spots": st["spots"],
                        "overrides": st["overrides"],
                        "boss_dmg": (e.stats["damage_taken"] - st["boss_dmg0"]) if boss else None,
                        "boss_phases": (e.enemy_phases - st["boss_ph0"]) if boss else None,
                    }
                    del live[k]
                else:
                    st["obs"], st["info"] = obs, info
    return out


# jobs

def run_job(job):
    import torch
    torch.set_num_threads(1)
    from env.blazing_env import BlazingEnv
    agent, flags = load_agent(job["ckpt"])
    cfg = run_cfg(job["run_dir"], job["mode"])
    cfg["observation"].update(flags)
    seeds = eval_seeds(job["episodes"])
    envs = [BlazingEnv(copy.deepcopy(cfg)) for _ in range(min(SETTINGS["envs_per_job"], len(seeds)))]
    eps = play(envs, agent, seeds, job["condition"], job["reach_margin"])
    Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(job["out"]).write_text(json.dumps({"job": {k: job[k] for k in ("name", "seed", "mode", "condition")},
                                            "episodes": eps}))
    return job["out"]


def seed_metrics(eps):
    boss = [e for e in eps if e["boss_reached"]]
    per_phase = [e["boss_dmg"] / e["boss_phases"] for e in boss if e["boss_phases"]]
    return {
        "clear_rate": float(np.mean([e["clear"] for e in eps])),
        "clear_given_boss": float(np.mean([e["clear"] for e in boss])) if boss else None,
        "boss_reached": len(boss) / len(eps),
        "boss_chakra": float(np.mean([e["boss_chakra"] for e in boss])) if boss else None,
        "stall_turns": float(np.mean([e["stall_turns"] for e in eps])),
        "stall_eps": float(np.mean([e["stall_turns"] > 0 for e in eps])),
        "stall_turns_boss_map": float(np.mean([e.get("stall_turns_boss_map", np.nan) for e in eps])),
        "overrides": float(np.mean([e["overrides"] for e in eps])),
        "boss_dmg": float(np.mean([e["boss_dmg"] for e in boss])) if boss else None,
        "boss_dmg_per_phase": float(np.mean(per_phase)) if per_phase else None,
        "turns": float(np.mean([e["turns"] for e in eps])),
    }


def aggregate(jobs):
    per = {}  # (run, mode) -> seed -> condition -> metrics
    for j in jobs:
        f = Path(j["out"])
        if f.exists():
            eps = json.loads(f.read_text())["episodes"]
            per.setdefault((j["name"], j["mode"]), {}).setdefault(j["seed"], {})[j["condition"]] = seed_metrics(eps)
    out = {}
    for (name, mode), seeds in per.items():
        paired = {s: c for s, c in seeds.items() if all(k in c for k in CONDITIONS)}
        row = {"seeds": sorted(paired), "per_seed": paired}
        for key, _ in METRICS + [("overrides", "")]:
            row[key] = {cond: mean_ci([paired[s][cond][key] for s in paired]) for cond in CONDITIONS}
            diffs = [paired[s]["nostall"][key] - paired[s]["normal"][key] for s in paired
                     if paired[s]["nostall"][key] is not None and paired[s]["normal"][key] is not None]
            row[key]["diff"] = mean_ci(diffs)
            diffs = [paired[s]["nostall_all"][key] - paired[s]["normal"][key] for s in paired
                     if paired[s]["nostall_all"][key] is not None and paired[s]["normal"][key] is not None]
            row[key]["diff_all"] = mean_ci(diffs)
        out.setdefault(name, {})[mode] = row
    return out


def fmt(c, key):
    if c["mean"] is None:
        return "n/a"
    pct = key in ("clear_rate", "clear_given_boss", "boss_reached", "stall_eps")
    scale, p = (100, 1) if pct else (1, 0 if "dmg" in key else 2)
    s = f"{scale * c['mean']:,.{p}f}" + ("%" if pct else "")
    return s if c["lo"] is None else s + f" ± {scale * (c['hi'] - c['mean']):,.{p}f}"


def write_tables(summary, out_dir, episodes):
    out_dir = Path(out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = ["# Stall test: normal policy vs no-stall override", "",
             f"{episodes} held-out stages per seed, the same stages in every condition. Mean over seeds, "
             "± is the 95% CI across seeds. 'change' is the paired per-seed difference from normal. "
             "'no-stall 1-2' forces the kill on maps 1-2, 'no-stall all' also on the boss map's opening wave.", ""]
    for name, by_mode in summary.items():
        for mode, row in by_mode.items():
            lines += [f"## {LABELS.get(name, name)}, {mode} ({len(row['seeds'])} seeds)", "",
                      "| metric | normal | no-stall 1-2 | change | no-stall all | change |", "|---|---|---|---|---|---|"]
            for key, label in METRICS:
                c = row[key]
                lines.append(f"| {label} | {fmt(c['normal'], key)} | {fmt(c['nostall'], key)} | {fmt(c['diff'], key)} "
                             f"| {fmt(c['nostall_all'], key)} | {fmt(c['diff_all'], key)} |")
            lines.append(f"| overridden turns / episode | - | {fmt(row['overrides']['nostall'], 'overrides')} | - "
                         f"| {fmt(row['overrides']['nostall_all'], 'overrides')} | - |")
            lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def plot(summary, path, groups=None, heading=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.plots import INK, INK_2, INK_3, SURFACE, style

    if groups is None:
        groups = [(n, m) for n in MAIN_RUNS if n in summary for m in summary[n]]
    groups = [(n, m) for n, m in groups if m in summary.get(n, {})]
    if not groups:
        return None
    colors = {n: RUN_STYLE.get(n, ("#8a8983", None))[0] for n, _ in groups}
    # condition is shape + fill, never color: filled circle, hollow circle, hollow triangle
    cond_marker = {"normal": "o", "nostall": "o", "nostall_all": "v"}
    tall = len(groups) > 6
    panels = [("boss_chakra", "Chakra on field when the boss appears", 1),
              ("clear_given_boss", "Clear rate once the boss map is reached", 100),
              ("clear_rate", "Overall stage clear rate", 100)]
    fig, axes = plt.subplots(3 if tall else 1, 1 if tall else 3, figsize=(13, 11) if tall else (13, 4.4),
                             facecolor=SURFACE)
    for ax, (key, title, scale) in zip(axes, panels):
        style(ax)
        for g, (name, mode) in enumerate(groups):
            row = summary[name][mode]
            xs = [g - 0.24, g, g + 0.24]
            # faint lines: each seed's own normal -> no-stall pair
            for s in row["seeds"]:
                v = [row["per_seed"][s][c][key] for c in CONDITIONS]
                if None not in v:
                    ax.plot(xs, [scale * x for x in v], color=INK_3, linewidth=0.7, alpha=0.6, zorder=1)
            for x, cond in zip(xs, CONDITIONS):
                c = row[key][cond]
                if c["mean"] is None:
                    continue
                y = scale * c["mean"]
                if c["lo"] is not None:
                    hi = min(c["hi"], 1.0) if scale == 100 else min(c["hi"], 12.0)  # 12 = largest max chakra
                    ax.plot([x, x], [scale * max(c["lo"], 0), scale * hi], color=INK, linewidth=1.2, zorder=2)
                # filled = normal, hollow = no-stall, so the condition never depends on color
                face = colors[name] if cond == "normal" else SURFACE
                ax.scatter([x], [y], s=60, zorder=3, marker=cond_marker[cond], color=face,
                           edgecolors=colors[name], linewidths=2)
                ax.text(x, y, f"  {y:.0f}%" if scale == 100 else f"  {y:.1f}", fontsize=7, color=INK_2,
                        va="center", ha="left")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{LABELS.get(n, n)}\n{m}" for n, m in groups], fontsize=8, color=INK)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        if scale == 100:
            ax.set_ylabel("percent of episodes", fontsize=8, color=INK_2)
            ax.set_ylim(0, 105)
        else:
            ax.set_ylabel("chakra (avg of 3)", fontsize=8, color=INK_2)
            ax.set_ylim(bottom=0)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", markersize=8, color=INK_2, label="normal policy"),
               Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=SURFACE,
                      markeredgecolor=INK_2, markeredgewidth=2, label="forced kill, maps 1-2"),
               Line2D([], [], marker="v", linestyle="", markersize=8, markerfacecolor=SURFACE,
                      markeredgecolor=INK_2, markeredgewidth=2, label="forced kill, also boss map before the boss")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    default = ("Forcing the kill whenever the last enemy on maps 1-2 could be finished "
               "(mean over seeds, 95% CI, gray = one seed)")
    fig.suptitle(heading or default,
                 fontsize=11, color=INK, x=0.01, ha="left")
    if tall:
        fig.subplots_adjust(left=0.06, right=0.99, top=0.94, bottom=0.07, hspace=0.45)
    else:
        fig.subplots_adjust(left=0.05, right=0.99, top=0.85, bottom=0.2, wspace=0.22)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=SETTINGS["runs"])
    ap.add_argument("--modes", nargs="+", default=SETTINGS["modes"], choices=["jitter", "procedural", "mixed"])
    ap.add_argument("--episodes", type=int, default=SETTINGS["episodes"])
    ap.add_argument("--workers", type=int, default=SETTINGS["workers"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=SETTINGS["out"])
    ap.add_argument("--plot", default=SETTINGS["plot"])
    args = ap.parse_args()

    jobs = []
    for run in args.runs:
        for ckpt in sorted(Path(run).glob("seed*/best.pt")):
            seed = int(ckpt.parent.name[4:])
            for mode in args.modes:
                for cond in CONDITIONS:
                    jobs.append({"name": Path(run).name, "seed": seed, "mode": mode, "condition": cond,
                                 "episodes": args.episodes, "ckpt": str(ckpt), "run_dir": str(ckpt.parent),
                                 "reach_margin": SETTINGS["reach_margin"],
                                 "out": str(Path(args.out) / Path(run).name / f"seed{seed}_{mode}_{cond}.json")})
    todo = [j for j in jobs if args.force or not Path(j["out"]).exists()]
    print(f"{len(jobs)} jobs, {len(todo)} to run, {args.episodes} episodes each, {args.workers} workers")
    if todo:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, path in enumerate(pool.imap_unordered(run_job, todo), 1):
                print(f"  [{i}/{len(todo)}] {path}", flush=True)
    summary = aggregate(jobs)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    write_tables(summary, args.out, args.episodes)
    p = plot(summary, args.plot)
    if sum(m in summary.get(n, {}) for n, m in ABLATION_GROUPS) > 2:
        a = plot(summary, str(Path(args.plot).parent / "stall_ablation.png"), groups=ABLATION_GROUPS,
                 heading="Stall test on the ablations and controls (forced kill vs normal, 95% CI, gray = one seed)")
        print(f"wrote {a}")
    print(f"wrote {args.out}/summary.md, summary.json" + (f" and {p}" if p else ""))


if __name__ == "__main__":
    main()
