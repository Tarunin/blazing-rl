"""
A4 poster panels for the showcase, one sheet per panel, drawn straight from the result JSONs.

    python poster.py              # every panel
    python poster.py --only 4     # one panel

Writes posters/panel_<n>_<name>.pdf (for printing) and .png (preview).
Big fonts on purpose: the sheets are read from a step or two away.
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

BOOK = None  # PdfPages collecting every sheet when all panels are drawn

from plots import GRID, INK, INK_2, SURFACE

SETTINGS = {
    "out": "posters",
    "size": (8.27, 11.69),  # A4 portrait, inches
    "dpi_png": 110,
    "stall_summary": "runs/stall_test/summary.json",
    "final_summary": "runs/final_eval/summary.json",
    "road_summary": "runs/road_eval/summary.json",
    "game_gif": ("gifs/ppo_stage1.gif", 73),  # boss map, one grunt left alive, everyone charged
    "road_gif": ("gifs/road9_ppo_road3_ft.gif", 150),
    "author": "Tarun Sethi   |   CS 5180 Reinforcement Learning   |   Northeastern University",
}
ACCENT = "#2a78d6"
# ordered conditions get shades of one hue: darkest = the agent's own play
COND_SHADES = ["#1c4f8f", "#5b9be6", "#b9d4f5"]


def load(path):
    return json.loads(Path(path).read_text())


# ----------------------------------------------------------------- sheet layout

def sheet(num, title, lead):
    """A blank A4 sheet with the panel number, title and a short lead paragraph."""
    fig = plt.figure(figsize=SETTINGS["size"], facecolor=SURFACE)
    fig.text(0.07, 0.955, str(num), fontsize=34, color=ACCENT, weight="bold", va="top")
    fig.text(0.16, 0.948, title, fontsize=24, color=INK, weight="bold", va="top")
    fig.text(0.07, 0.845, lead, fontsize=13, color=INK_2, va="top", linespacing=1.5)
    return fig


def takeaway(fig, text, y=0.07):
    """The one line people should leave with, in a tinted box at the bottom."""
    fig.text(0.5, y, text, fontsize=13.5, color=INK, ha="center", va="center", weight="bold", linespacing=1.4,
             bbox=dict(boxstyle="round,pad=0.8", facecolor="#e8f0fb", edgecolor="none"))


def clean(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=12, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped(ax, groups, conds, values, scale, fmt, ymax, cond_labels=None, errs=None, shades=None, fs=12):
    """values[g][c] = mean or None, errs[g][c] = (lo, hi) or None. One cluster per group, one shade per condition."""
    shades = shades or COND_SHADES
    w = 0.8 / len(conds)
    for c, cond in enumerate(conds):
        xs = [g - 0.4 + w * (c + 0.5) for g in range(len(groups))]
        ys = [scale * (values[g][c] or 0) for g in range(len(groups))]
        ax.bar(xs, ys, w * 0.9, color=shades[c], label=(cond_labels or conds)[c], zorder=2)
        for g, (x, y) in enumerate(zip(xs, ys)):
            top = y
            e = errs[g][c] if errs else None
            if e is not None and e[0] is not None:
                lo, hi = scale * e[0], min(scale * e[1], ymax)
                ax.plot([x, x], [lo, hi], color=INK, linewidth=1.2, zorder=3)
                top = hi
            ax.text(x, top + ymax * 0.015, fmt(y), ha="center", va="bottom", fontsize=fs, color=INK, weight="bold")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, fontsize=fs, color=INK)
    ax.set_ylim(0, ymax)
    clean(ax)


def line_h(fs, spacing=1.45):
    """Height of one text line in figure fractions."""
    return fs * spacing / (SETTINGS["size"][1] * 72)


def text_block(fig, x, y, items, width, fs=13, gap=0.012, head_color=INK):
    """items = [(heading or None, body)]. Bold heading, wrapped body under it. Returns the y below the block."""
    for head, body in items:
        if head:
            fig.text(x, y, head, fontsize=fs + 1, color=head_color, weight="bold", va="top")
            y -= line_h(fs + 1)
        lines = textwrap.fill(body, width)
        fig.text(x, y, lines, fontsize=fs, color=INK_2, va="top", linespacing=1.45)
        y -= line_h(fs) * (lines.count("\n") + 1) + gap
    return y


def gif_frame(path, idx):
    im = Image.open(path)
    im.seek(idx)
    return im.convert("RGB")


def picture(fig, rect, img):
    ax = fig.add_axes(rect)
    ax.imshow(img)
    ax.axis("off")
    return ax


def stat_tile(fig, x, y, w, h, big, small, color=ACCENT):
    ax = fig.add_axes([x, y, w, h])
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor="#eef3fb", edgecolor="none", transform=ax.transAxes))
    ax.text(0.5, 0.66, big, fontsize=30, color=color, weight="bold", ha="center", va="center", transform=ax.transAxes)
    ax.text(0.5, 0.27, small, fontsize=11.5, color=INK, ha="center", va="center", transform=ax.transAxes,
            linespacing=1.35)


def node(ax, x, y, w, h, text, face="#eef3fb", fs=12, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.015",
                                facecolor=face, edgecolor="none"))
    ax.text(x, y, text, fontsize=fs, ha="center", va="center", color=color, weight="bold" if bold else "normal",
            linespacing=1.35)


def arrow(ax, a, b, color=INK_2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=color, linewidth=1.6,
                                 shrinkA=2, shrinkB=2))


def save(fig, num, name):
    out = Path(SETTINGS["out"])
    out.mkdir(parents=True, exist_ok=True)
    pdf, png = out / f"panel_{num}_{name}.pdf", out / f"panel_{num}_{name}.png"
    fig.savefig(pdf, facecolor=SURFACE)
    fig.savefig(png, dpi=SETTINGS["dpi_png"], facecolor=SURFACE)
    if BOOK is not None:
        BOOK.savefig(fig, facecolor=SURFACE)
    plt.close(fig)
    return png


# ----------------------------------------------------------------- panels

def panel_stalling(num=4):
    s = load(SETTINGS["stall_summary"])
    # (run, eval mode, label): the main jitter agent, the main generalist, and the chakra-reset control
    cases = [("ppo_jitter", "jitter", "PPO\njitter stages"), ("ppo_mixed_10M", "procedural", "PPO mixed\nnew stages"),
             ("ppo_jitter_ckreset", "jitter", "PPO, chakra\nreset control")]
    conds = ["normal", "nostall", "nostall_all"]
    labels = ["agent plays normally", "kill forced on maps 1-2", "kill forced everywhere before the boss"]

    def vals(key):
        return [[s[r][m][key][c]["mean"] for c in conds] for r, m, _ in cases]

    fig = sheet(num, "Is stalling the reason\nthey win?",
                "Same trained agent, same 300 held-out stages, one change: whenever the last\n"
                "enemy could be killed this turn, the agent is forced to kill it. Everything else\n"
                "is still the agent's own play. If stalling is what charges chakra for the boss,\n"
                "this should drain chakra and lose games.")
    ax1 = fig.add_axes([0.1, 0.50, 0.84, 0.21])
    grouped(ax1, [c[2] for c in cases], conds, vals("clear_rate"), 100, lambda y: f"{y:.0f}%", 115, labels)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_title("Stages cleared", fontsize=15, color=INK, loc="left", pad=12)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=12)

    ax2 = fig.add_axes([0.1, 0.165, 0.84, 0.14])
    grouped(ax2, [c[2].replace("\n", " ") for c in cases], conds, vals("boss_chakra"), 1, lambda y: f"{y:.1f}", 12.5)
    ax2.set_yticks([0, 4, 8, 12])
    ax2.set_title("Chakra on the field when the boss appears (max 8 to 12)", fontsize=15, color=INK, loc="left", pad=12)

    pj = s["ppo_jitter"]["jitter"]
    takeaway(fig, f"Take stalling away and the win rate falls from {100 * pj['clear_rate']['normal']['mean']:.0f}% "
                  f"to {100 * pj['clear_rate']['nostall_all']['mean']:.0f}%.\n"
                  "Chakra reset made early stalling useless: forcing early kills barely\n"
                  "hurts that agent, but forcing boss-map kills drops it to 2%.")
    return save(fig, num, "stalling")


def panel_title(num=1):
    f = load(SETTINGS["final_summary"])
    st = load(SETTINGS["stall_summary"])
    road = load(SETTINGS["road_summary"])
    ppo = f["ppo_jitter"]["jitter"]["clear_rate"]["mean"]
    greedy = max(f[b]["jitter"]["clear_rate"]["mean"] for b in ("greedy_secret", "greedy_ninjutsu"))
    forced = st["ppo_jitter"]["jitter"]["clear_rate"]["nostall_all"]["mean"]
    road9 = road["ppo_road3_ft"]["jitter"]["normal"]["clear_rate"]["mean"]
    road9_new = road["ppo_road3_ft"]["procedural"]["normal"]["clear_rate"]["mean"]

    fig = plt.figure(figsize=SETTINGS["size"], facecolor=SURFACE)
    fig.text(0.07, 0.93, "Can an RL agent\nlearn to stall?", fontsize=42, color=INK, weight="bold", va="top",
             linespacing=1.1)
    fig.text(0.07, 0.76, "Discovering an expert strategy in a Naruto Blazing battle\nsimulator, without ever rewarding it",
             fontsize=16, color=ACCENT, va="top", linespacing=1.35)
    fig.text(0.07, 0.69, SETTINGS["author"], fontsize=11.5, color=INK_2, va="top")
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.665, 0.665], color=GRID, linewidth=1.2))
    y = text_block(fig, 0.07, 0.635, [
        ("The expert trick", "Good players keep the last weak enemy of a map alive on purpose. Every extra turn "
                             "charges chakra, so the team walks into the boss fight with enough chakra for its "
                             "strongest attacks. Players call it stalling."),
        ("The question", "My agents are rewarded only for damage dealt, damage taken and winning. Nothing in the "
                         "reward mentions chakra or stalling. Does a deep RL agent find the trick on its own, and "
                         "is the trick really why it wins?"),
        ("Short answer", "Yes, and yes. Read left to right: the game, the method, the evidence, then the 9-map road."),
    ], width=72, fs=13.5, gap=0.02)
    tiles = [(f"{100 * ppo:.1f}%", f"of stages cleared by PPO\n(best rushing heuristic: {100 * greedy:.0f}%)"),
             (f"{100 * forced:.0f}%", "win rate once we force\nthe agent not to stall"),
             (f"{100 * road9:.0f}%", f"of 9-map roads cleared\n({100 * road9_new:.0f}% on brand-new stages)")]
    for i, (big, small) in enumerate(tiles):
        stat_tile(fig, 0.07 + i * 0.29, 0.13, 0.27, 0.16, big, small)
    fig.text(0.07, 0.085, "All numbers are measured on held-out stages the agents never trained on,\n"
                          "with 5 training seeds per method and the same stages for every agent.",
             fontsize=11.5, color=INK_2, va="top", linespacing=1.4)
    return save(fig, num, "title")


def panel_game(num=2):
    fig = sheet(num, "The game",
                "A turn-based battle simulator I built from the rules of Naruto Blazing.\n"
                "A stage is 3 maps with the boss on map 3. The team shares one HP pool.")
    path, idx = SETTINGS["game_gif"]
    picture(fig, [0.03, 0.365, 0.5, 0.42], gif_frame(path, idx))
    fig.text(0.07, 0.355, "Boss map, one weak enemy left alive on purpose.\nEvery unit is near full chakra (e.g. 10/12).",
             fontsize=11, color=INK_2, va="top", style="italic", linespacing=1.4)
    text_block(fig, 0.56, 0.79, [
        ("Team", "3 slots, each with a front and a back unit. Only the fronts fight; a slot can swap."),
        ("A turn", "Move anywhere on the field, then basic attack, ninjutsu, secret technique or nothing."),
        ("Chakra", "+1 for both units of a slot every time it acts. Carries over between maps."),
        ("Big attacks cost", "Ninjutsu: 4 to 6 chakra, about 5x damage. Secret technique: 8 to 12 chakra, "
                             "14 to 15x damage."),
        ("Enemies", "Walk to the nearest ally and hit it. Only secret techniques are announced."),
    ], width=31, fs=12, gap=0.014)

    ax = fig.add_axes([0.07, 0.115, 0.86, 0.19])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0, 1.0, "Why stalling pays", fontsize=15, color=INK, weight="bold", va="top")
    node(ax, 0.235, 0.42, 0.45, 0.7, "Rush (the greedy heuristics)\n\nKill the last enemy at once.\nBoss arrives, "
         "about 2 chakra each.\nBasic attacks at 1x. Usually loses.", face="#f1efe9", fs=12)
    node(ax, 0.765, 0.42, 0.45, 0.7, "Stall (the expert trick)\n\nLeave one harmless enemy alive.\nEach turn: +1 "
         "chakra, 2% HP healed.\nBoss arrives, secret techniques ready.", face="#e8f0fb", fs=12)
    takeaway(fig, "The reward never mentions chakra. It only pays off later,\nthrough bigger damage on the boss.",
             y=0.06)
    return save(fig, num, "game")


def panel_method(num=3):
    fig = sheet(num, "Method",
                "One step = one slot's turn. The action mixes discrete choices with a\n"
                "continuous position, so I used two deep RL methods built for hybrid actions.")
    ax = fig.add_axes([0.05, 0.6, 0.9, 0.2])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for x, head, body in [
        (0.165, "Observation", "235 numbers\nHP, map, wave, acting slot\nper unit: type, ATK,\nchakra, position, reach\n"
                               "per enemy: HP, position,\nsecret countdown\nno turn counter"),
        (0.5, "Action", "switch front/back: yes, no\nattack: basic, ninjutsu,\nsecret, none\n(unaffordable ones masked)\n"
                        "move: any (x, y) spot"),
        (0.835, "Reward", "damage dealt\nminus damage taken\nplus HP healed\n(as a fraction of max HP)\n"
                          "+5 clear, -5 wipe\nnothing for chakra")]:
        node(ax, x, 0.47, 0.31, 0.94, "", face="#eef3fb")
        ax.text(x, 0.88, head, fontsize=14, color=INK, weight="bold", ha="center", va="center")
        ax.text(x, 0.42, body, fontsize=11, color=INK_2, ha="center", va="center", linespacing=1.35)

    fig.text(0.07, 0.565, "Hybrid PPO (main method, written in PyTorch)", fontsize=15, color=INK, weight="bold", va="top")
    ax = fig.add_axes([0.05, 0.3, 0.9, 0.24])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    node(ax, 0.1, 0.5, 0.17, 0.22, "observation", fs=12)
    node(ax, 0.33, 0.5, 0.18, 0.3, "actor network\n256 x 256", fs=12)
    heads = [(0.85, "1. switch head\ncategorical"), (0.5, "2. attack head\ncategorical + mask"),
             (0.15, "3. move head\nGaussian (x, y)")]
    for hy, label in heads:
        node(ax, 0.62, hy, 0.24, 0.24, label, face="#d6e5f8", fs=11.5)
        arrow(ax, (0.42, 0.5), (0.5, hy))
    arrow(ax, (0.62, 0.73), (0.62, 0.62))
    arrow(ax, (0.62, 0.38), (0.62, 0.27))
    arrow(ax, (0.19, 0.5), (0.24, 0.5))
    ax.text(0.77, 0.5, "each head sees the\nchoices above it\n\nlog prob of the action =\nsum of the 3 heads\n\n"
                       "separate critic network\nestimates the value", fontsize=11, color=INK_2, va="center",
            linespacing=1.35)

    text_block(fig, 0.07, 0.29, [
        ("P-DQN (second method)", "8 discrete choices (switch x attack), each with its own (x, y) from a parameter "
                                  "network. Multi-pass Q-network, double DQN, 3-step returns."),
        ("Baselines", "Random valid actions, and two greedy heuristics that rush the nearest enemy and never stall: "
                      "one spends chakra on ninjutsu, one saves it for the secret technique."),
        ("Training and testing", "Jitter: the hand-made stage with moved spawns and +/-10% enemy stats. Mixed: half "
                                 "jitter, half brand-new random stages with shuffled lineups. 5 seeds per method; "
                                 "results on held-out stages, same stages for every agent, 95% CIs across seeds."),
    ], width=78, fs=12, gap=0.012)
    return save(fig, num, "method")


def panel_results(num=5):
    f = load(SETTINGS["final_summary"])
    agents = [("ppo_jitter", "PPO\njitter"), ("pdqn_jitter", "P-DQN\njitter"), ("ppo_mixed_10M", "PPO\nmixed"),
              ("pdqn_mixed_10M", "P-DQN\nmixed"), ("greedy_secret", "Secret\ngreedy"),
              ("greedy_ninjutsu", "Ninjutsu\ngreedy"), ("random", "Random")]
    modes = ["jitter", "procedural"]
    fig = sheet(num, "Do they win, even on\nstages they never saw?",
                "Clear rate on 500 held-out stages per mode. Jitter = variations of the\n"
                "training stage. New stages = brand-new random stages and lineups.\n"
                "Learned agents: mean of 5 seeds, black line = 95% CI.")
    cr = lambda r, m: f[r][m]["clear_rate"]
    ax1 = fig.add_axes([0.1, 0.47, 0.86, 0.24])
    grouped(ax1, [a[1] for a in agents], modes, [[cr(r, m)["mean"] for m in modes] for r, _ in agents], 100,
            lambda y: f"{y:.0f}", 118, ["jitter stages", "new stages"],
            errs=[[(cr(r, m)["lo"], cr(r, m)["hi"]) if f[r][m]["kind"] == "learned" else None for m in modes]
                  for r, _ in agents], fs=11)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_title("Stages cleared (%)", fontsize=15, color=INK, loc="left", pad=12)
    ax1.legend(loc="upper right", frameon=False, fontsize=12, ncol=2, bbox_to_anchor=(1, 1.13))

    ax2 = fig.add_axes([0.1, 0.18, 0.86, 0.17])
    ys = [f[r]["jitter"]["boss_entry_chakra_field"]["mean"] for r, _ in agents]
    colors = [ACCENT if f[r]["jitter"]["kind"] == "learned" else "#b5b4ad" for r, _ in agents]
    ax2.bar(range(len(agents)), ys, 0.6, color=colors, zorder=2)
    for x, y in enumerate(ys):
        ax2.text(x, y + 0.2, f"{y:.1f}", ha="center", va="bottom", fontsize=11, color=INK, weight="bold")
    ax2.set_xticks(range(len(agents)))
    ax2.set_xticklabels([a[1] for a in agents], fontsize=11, color=INK)
    ax2.set_ylim(0, 12)
    ax2.set_yticks([0, 4, 8, 12])
    clean(ax2)
    ax2.set_title("Average chakra when the boss appears (jitter stages)", fontsize=15, color=INK, loc="left", pad=12)

    pm = f["ppo_mixed_10M"]["procedural"]["clear_rate"]["mean"]
    dm = f["pdqn_mixed_10M"]["procedural"]["clear_rate"]["mean"]
    pj = f["ppo_jitter"]["procedural"]["clear_rate"]["mean"]
    takeaway(fig, "Learned agents charge up before the boss and win; rushers do not.\n"
                  f"On new stages, mixed training matters: PPO goes from {100 * pj:.0f}% to {100 * pm:.0f}%.\n"
                  f"P-DQN fits its training stage but transfers worse ({100 * dm:.0f}%).", y=0.065)
    return save(fig, num, "results")


def panel_controls(num=6):
    s = load(SETTINGS["stall_summary"])
    f = load(SETTINGS["final_summary"])
    runs = [("ppo_jitter", "PPO\n(main)"), ("ppo_jitter_noheal", "No heal\nin reward"),
            ("ppo_jitter_rel", "Relational\nobservation"), ("ppo_jitter_limited_5M", "Limited\nmovement")]
    conds = ["normal", "nostall_all"]
    fig = sheet(num, "Ruling out other\nexplanations",
                "Each variant is a full retrain with one thing changed, then the same\n"
                "forced-kill test as sheet 4 (jitter stages).")
    ax = fig.add_axes([0.1, 0.565, 0.86, 0.18])
    grouped(ax, [r[1] for r in runs], conds, [[s[r]["jitter"]["clear_rate"][c]["mean"] for c in conds] for r, _ in runs],
            100, lambda y: f"{y:.0f}%", 118, ["agent plays normally", "kill forced everywhere before the boss"],
            shades=[COND_SHADES[0], COND_SHADES[2]])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_title("Stages cleared", fontsize=15, color=INK, loc="left", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=12)

    lim, main = f["ppo_jitter_limited_5M"], f["ppo_jitter"]
    gs, gj = f["greedy_secret"], f["ppo_jitter"]
    noheal = s["ppo_jitter_noheal"]["jitter"]["clear_rate"]["nostall_all"]["mean"]
    text_block(fig, 0.07, 0.44, [
        ("No heal in the reward", f"Still stalls, still collapses when forced ({100 * noheal:.0f}%). Stalling is "
                                  "not a way to farm the healing term."),
        ("Relational observation", "Extra features (who each enemy will hit, type matchups): no gain. The plain "
                                   "vector was enough."),
        ("Limited movement", "Enemies walk slower than allies, so the agent learns to kite instead: "
                             f"{main['jitter']['damage_taken_per_enemy_phase']['mean'] / lim['jitter']['damage_taken_per_enemy_phase']['mean']:.0f}x "
                             "less damage per enemy turn and less need to stall. It does not transfer to new "
                             f"stages ({100 * lim['procedural']['clear_rate']['mean']:.0f}%)."),
        ("Honest result: tanking", "Type-aware tanking was not learned. Hits taken by the type-advantaged unit: "
                                   f"{100 * gj['jitter']['tank_rate']['mean']:.0f}% for PPO vs "
                                   f"{100 * gs['jitter']['tank_rate']['mean']:.0f}% for greedy on jitter, "
                                   f"{100 * gj['procedural']['tank_rate']['mean']:.0f}% vs "
                                   f"{100 * gs['procedural']['tank_rate']['mean']:.0f}% on new stages."),
    ], width=84, fs=11.5, gap=0.008)
    takeaway(fig, "Stalling survives every change except the one that\nmakes it unnecessary (kiting).", y=0.055)
    return save(fig, num, "controls")


def panel_road(num=7):
    r = load(SETTINGS["road_summary"])
    fig = sheet(num, "From 3 maps to a\n9-map Ninja Road",
                "Three stages back to back, bosses on maps 3, 6 and 9. HP refills on each\n"
                "map, chakra carries over, and a boss kill gives +2 chakra per turn for the\n"
                "next 6 turns. 200 held-out roads per mode, new random stages every loop.")
    lines = [("ppo_road3_ft", "E2: PPO trained on roads (warm start)", "#6250d6", "-", "D"),
             ("ppo_mixed_10M", "E1: PPO mixed, 3-map agent, zero-shot", "#1baf7a", "-", "s"),
             ("ppo_road3_scratch", "E3: PPO trained on roads from scratch", "#e34948", "-", "P"),
             ("ppo_jitter", "PPO jitter, zero-shot", "#2a78d6", "-", "o"),
             ("greedy_secret", "Secret greedy", "#52514e", "--", "X")]
    ax = fig.add_axes([0.1, 0.545, 0.86, 0.18])
    xs = list(range(1, 10))
    for name, label, color, ls, mk in lines:
        surv = r[name]["procedural"]["normal"]["survival"]
        m = [100 * p["mean"] for p in surv]
        ax.plot(xs, m, ls, color=color, marker=mk, markersize=6, linewidth=2.2, label=label, zorder=3)
        if surv[0]["lo"] is not None:
            ax.fill_between(xs, [100 * p["lo"] for p in surv], [min(100, 100 * p["hi"]) for p in surv],
                            color=color, alpha=0.12, linewidth=0)
    for b in (3, 6, 9):
        ax.axvline(b, color=GRID, linestyle=":", linewidth=1.2, zorder=1)
        ax.text(b, 104, "boss", ha="center", fontsize=11, color=INK_2)
    ax.set_xticks(xs)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("maps cleared (at least)", fontsize=12, color=INK_2)
    clean(ax)
    ax.set_title("Roads still alive after each map, new stages (%)", fontsize=15, color=INK, loc="left", pad=16)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2, frameon=False, fontsize=10.5)

    exps = [("ppo_mixed_10M", "E1\nzero-shot"), ("ppo_road3_ft", "E2\nwarm +\nlate starts"),
            ("ppo_road3_scratch", "E3\nscratch"), ("ppo_road3_ft_nolate", "E4\nwarm")]
    modes = ["jitter", "procedural"]
    cr = lambda n, m: r[n][m]["normal"]["clear_rate"]
    ax2 = fig.add_axes([0.1, 0.2, 0.42, 0.14])
    grouped(ax2, [e[1] for e in exps], modes, [[cr(n, m)["mean"] for m in modes] for n, _ in exps], 100,
            lambda y: f"{y:.0f}", 130, ["jitter", "new stages"],
            errs=[[(cr(n, m)["lo"], cr(n, m)["hi"]) for m in modes] for n, _ in exps], fs=10)
    ax2.set_yticks([0, 50, 100])
    ax2.set_title("Full road cleared (%)\ndark = jitter, light = new stages", fontsize=12, color=INK, loc="left", pad=8)

    e2 = r["ppo_road3_ft"]["procedural"]["normal"]
    pts = [3.0, e2["boss1_chakra"]["mean"], e2["map4_start_chakra"]["mean"], e2["boss2_chakra"]["mean"],
           e2["map7_start_chakra"]["mean"], e2["boss3_chakra"]["mean"]]
    labels = ["start", "boss\n1", "map\n4", "boss\n2", "map\n7", "boss\n3"]
    ax3 = fig.add_axes([0.62, 0.2, 0.34, 0.14])
    ax3.plot(range(6), pts, color="#6250d6", marker="o", linewidth=2.2, zorder=3)
    for i, p in enumerate(pts):
        ax3.text(i, p + 1.0, f"{p:.1f}", ha="center", fontsize=10.5, color=INK, weight="bold")
    ax3.set_xticks(range(6))
    ax3.set_xticklabels(labels, fontsize=10, color=INK, rotation=0)
    ax3.set_ylim(0, 13)
    ax3.set_yticks([0, 4, 8, 12])
    clean(ax3)
    ax3.set_title("Chakra on the field (E2):\ncharge, burst, repeat", fontsize=12, color=INK, loc="left", pad=8)

    z = r["ppo_mixed_10M"]["procedural"]["normal"]["clear_rate"]["mean"]
    takeaway(fig, f"The 3-map agent already clears {100 * z:.0f}% of new 9-map roads:\n"
                  "it re-stalls before every boss. Trained from scratch\n"
                  "on roads, PPO found stalling again by itself.", y=0.06)
    return save(fig, num, "road")


def panel_takeaways(num=8):
    fig = sheet(num, "What I learned", "")
    y = text_block(fig, 0.07, 0.87, [
        ("1. RL found the expert trick on its own.", "PPO reaches the boss with 8.5 to 9.6 chakra and P-DQN with 6.7 "
         "to 9.0, the rushing heuristics with 1.3 to 2.7. Nothing in the reward asked for it."),
        ("2. Stalling causes the wins.", "Forcing the kill drops PPO from 99.7% to 16%. When early stalling was "
         "made useless, only the boss-map stall mattered."),
        ("3. Breadth of training beats the algorithm.", "On brand-new stages, PPO trained on mixed stages clears "
         "88% (51% when trained on one stage). P-DQN mixed: 24%."),
        ("4. The skill scales to longer runs.", "On 9-map roads the 3-map agent re-stalls before every boss. Road "
         "training adds a little; from scratch, stalling is rediscovered."),
    ], width=60, fs=14, gap=0.026)
    fig.add_artist(plt.Line2D([0.07, 0.93], [y + 0.005, y + 0.005], color=GRID, linewidth=1.2))
    y = text_block(fig, 0.07, y - 0.02, [
        ("Limitations", "Placeholder unit stats; passives, field and buddy skills ignored. Type-aware tanking was "
                        "not learned. P-DQN got less tuning than PPO. New stages come from my own generator."),
        ("Next steps", "A 20-map road with harder later loops. Real unit stats and passives. Let the critic pick "
                       "the lineup. A curriculum that makes type-aware tanking pay off."),
    ], width=66, fs=13.5, gap=0.024)
    takeaway(fig, "On the laptop: a greedy rusher losing, PPO stalling and winning,\nand a full 9-map road.",
             y=0.07)
    return save(fig, num, "takeaways")


PANELS = {1: panel_title, 2: panel_game, 3: panel_method, 4: panel_stalling, 5: panel_results, 6: panel_controls,
          7: panel_road, 8: panel_takeaways}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*", default=None)
    args = ap.parse_args()
    global BOOK
    if args.only is None:
        # every sheet also goes into one multi-page PDF, for printing in one go
        Path(SETTINGS["out"]).mkdir(parents=True, exist_ok=True)
        BOOK = PdfPages(Path(SETTINGS["out"]) / "all_panels.pdf")
    for n, fn in PANELS.items():
        if args.only is None or n in args.only:
            print("wrote", fn(n))
    if BOOK is not None:
        BOOK.close()
        print("wrote", Path(SETTINGS["out"]) / "all_panels.pdf")


if __name__ == "__main__":
    main()
