"""
Matplotlib renderer: one frame per env step, stitched into a GIF.

Element colors come from a colorblind-friendly palette, but five hues can't all
be told apart under every kind of color blindness, so color is never the only
cue and every marker carries its element letter and every unit is labelled.
Allies are circles, enemies are squares, the boss is a bigger square.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle
from PIL import Image

ELEMENT_COLOR = {
    "heart": "#e34948",
    "skill": "#008300",
    "body": "#eda100",
    "bravery": "#2a78d6",
    "wisdom": "#e87ba4",
}
ELEMENT_LETTER = {"heart": "H", "skill": "S", "body": "B", "bravery": "Br", "wisdom": "W"}
LETTER_INK = {"heart": "white", "skill": "white", "body": "#0b0b0b", "bravery": "white", "wisdom": "#0b0b0b"}

SURFACE = "#fcfcfb"
FIELD = "#f3f2ee"
GRID = "#e2e1dc"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_3 = "#8a8983"


def _caption(engine, info):
    if info is None:
        return "Start of stage"
    parts = []
    hits = [e for e in info["events"] if e["type"] in ("basic", "ninjutsu", "secret") and "killed" in e]
    misses = [e for e in info["events"] if e["type"] == "miss" and e.get("kind") and "dst" not in e]
    fu = [e for e in info["events"] if e["type"] == "follow_up" and "killed" in e]
    if hits:
        kind = hits[0]["type"]
        parts.append(f"{hits[0]['src']} {kind} for {sum(h['dmg'] for h in hits):,}"
                     + (f" (+{sum(f['dmg'] for f in fu):,} follow-ups)" if fu else ""))
    elif misses and misses[0]["src"] in {u.uid for p in engine.slots for u in p}:
        parts.append(f"{misses[0]['src']} {misses[0]['kind']}: nothing in reach")
    if info["taken"]:
        parts.append(f"enemies dealt {info['taken']:,}")
    return "   |   ".join(parts) if parts else "no damage this turn"


def draw_frame(engine, info=None, dpi=90):
    """Return one RGB frame (H, W, 3) of the current engine state."""
    cfg = engine.cfg
    W, H = cfg["field"]["width"], cfg["field"]["height"]

    fig = plt.figure(figsize=(6.4, 7.6), dpi=dpi, facecolor=SURFACE)
    ax = fig.add_axes([0.04, 0.12, 0.92, 0.74])
    ax.set_xlim(-0.6, W + 0.6)
    ax.set_ylim(-0.6, H + 0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), W, H, facecolor=FIELD, edgecolor=GRID, linewidth=1))
    for v in range(1, int(W)):
        ax.plot([v, v], [0, H], color=GRID, linewidth=0.5, zorder=0)
    for v in range(1, int(H)):
        ax.plot([0, W], [v, v], color=GRID, linewidth=0.5, zorder=0)

    # area attacks from this step
    for hb in engine.last_hitboxes:
        enemy = hb["side"] == "enemy"
        fill = (0.04, 0.04, 0.04, 0.07) if enemy else (1.0, 1.0, 1.0, 0.0)
        ax.add_patch(Circle(hb["center"], hb["radius"], facecolor=fill, edgecolor=INK_2,
                            linestyle="--" if enemy else "-", linewidth=1.3, zorder=1))

    # enemies: squares, HP bar above, secret countdown below
    for en in engine.live_enemies():
        size = 0.95 if en.boss else 0.62
        x, y = en.pos
        ax.add_patch(Rectangle((x - size / 2, y - size / 2), size, size, facecolor=ELEMENT_COLOR[en.element],
                               edgecolor=SURFACE, linewidth=2, zorder=3))
        ax.text(x, y, ELEMENT_LETTER[en.element], ha="center", va="center", fontsize=8,
                color=LETTER_INK[en.element], weight="bold", zorder=4)
        bw = max(size, 0.8)
        ax.add_patch(Rectangle((x - bw / 2, y + size / 2 + 0.1), bw, 0.12, facecolor=GRID, linewidth=0, zorder=3))
        ax.add_patch(Rectangle((x - bw / 2, y + size / 2 + 0.1), bw * en.hp / en.max_hp, 0.12,
                               facecolor=INK_2, linewidth=0, zorder=4))
        label = en.name if en.boss else en.name.split()[0]
        ax.text(x, y + size / 2 + 0.38, f"{label} {en.hp:,}", ha="center", va="bottom",
                fontsize=6.5, color=INK_2, zorder=4)
        tele = engine.telegraph(en)
        if tele.get("secret") is not None:
            cd = tele["secret"]
            ax.text(x, y - size / 2 - 0.12, "SECRET NEXT" if cd == 0 else f"Secret in {cd}",
                    ha="center", va="top", fontsize=7, color=INK, weight="bold" if cd == 0 else "normal", zorder=4)

    # allies: circles, acting slot gets a ring, chakra under the name.
    # units may overlap, so labels of stacked allies are pushed down to stay readable
    placed = []
    for s, pair in enumerate(engine.slots):
        u = pair[0]
        x, y = u.pos
        if s == engine.acting_slot and not engine.done:
            ax.add_patch(Circle((x, y), 0.52, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=2))
        ax.add_patch(Circle((x, y), 0.36, facecolor=ELEMENT_COLOR[u.element], edgecolor=SURFACE,
                            linewidth=2, zorder=3))
        ax.text(x, y, ELEMENT_LETTER[u.element], ha="center", va="center", fontsize=8,
                color=LETTER_INK[u.element], weight="bold", zorder=4)
        back = pair[1]
        ly = y - 0.62
        while any(abs(px - x) < 1.8 and abs(py - ly) < 0.7 for px, py in placed):
            ly -= 0.75
        placed.append((x, ly))
        ax.text(x, ly, f"{u.name.split()[0]} {u.chakra}/{u.max_chakra}", ha="center", va="top",
                fontsize=6.5, color=INK, zorder=4)
        ax.text(x, ly - 0.36, f"back: {back.name.split()[0]} {back.chakra}/{back.max_chakra}",
                ha="center", va="top", fontsize=5.5, color=INK_3, zorder=4)

    # header: map, wave and team HP
    m = engine.current_map()
    n_waves = len(m["waves"])
    road = f"road map {engine.map_idx + 1}/{len(engine.stage['maps'])}   " if engine.stage.get("loops", 1) > 1 else ""
    fig.text(0.04, 0.965, f"{road}{m['name']}   wave {engine.wave_idx + 1}/{n_waves}   ally turn {engine.turn}",
             fontsize=9, color=INK, va="top")
    if getattr(engine, "bonus_turns", 0):
        fig.text(0.96, 0.895, f"boss bonus: +2 chakra, {engine.bonus_turns} turns left", fontsize=8,
                 color=INK, va="top", ha="right")
    frac = engine.team_hp / engine.team_max_hp
    hp_ax = fig.add_axes([0.04, 0.905, 0.92, 0.018])
    hp_ax.axis("off")
    hp_ax.set_xlim(0, 1)
    hp_ax.set_ylim(0, 1)
    hp_ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=GRID, linewidth=0))
    hp_ax.add_patch(Rectangle((0, 0), frac, 1, facecolor=INK_2, linewidth=0))
    fig.text(0.04, 0.895, f"Team HP {engine.team_hp:,} / {engine.team_max_hp:,}", fontsize=8,
             color=INK_2, va="top")
    if engine.done:
        fig.text(0.96, 0.965, engine.outcome.upper(), fontsize=10, color=INK, va="top", ha="right", weight="bold")

    # footer: what just happened, plus the element key
    fig.text(0.04, 0.095, _caption(engine, info), fontsize=7.5, color=INK, va="top")
    key_x = 0.04
    for el, col in ELEMENT_COLOR.items():
        fig.patches.append(Circle((key_x + 0.008, 0.043), 0.008, transform=fig.transFigure,
                                  facecolor=col, edgecolor="none"))
        fig.text(key_x + 0.022, 0.043, f"{ELEMENT_LETTER[el]} {el.capitalize()}", fontsize=7,
                 color=INK_2, va="center")
        key_x += 0.15
    fig.text(0.04, 0.015, "circle = ally (ring = acting)   square = enemy   dashed circle = enemy area attack",
             fontsize=6.5, color=INK_3, va="center")

    fig.canvas.draw()
    frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return frame


def save_gif(frames, path, fps=3, hold_last=6):
    """Write frames to a looping GIF. The last frame is held a little longer."""
    imgs = [Image.fromarray(f) for f in frames]
    imgs += [imgs[-1]] * hold_last
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)
