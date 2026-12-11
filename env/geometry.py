"""Small geometry helpers shared by ally and enemy attacks."""

import math

import numpy as np

EPS = 1e-9


def dist(a, b):
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def nearest(origin, positions):
    """Index of the closest position. Ties go to the lowest index."""
    return by_distance(origin, positions)[0] if len(positions) else None


def by_distance(origin, positions):
    """Indices sorted from closest to farthest. Ties keep the lower index first."""
    return sorted(range(len(positions)), key=lambda i: (round(dist(origin, positions[i]), 9), i))


def in_circle(center, positions, radius):
    return [i for i, p in enumerate(positions) if dist(center, p) <= radius + EPS]


def hitbox_candidates(target, others, radius):
    """
    Circle centers that still cover the target: the target itself, the midpoint
    with each other unit, and the centroid with each pair of other units.
    Used by allies to search for the placement that deals the most damage.
    """
    target = np.asarray(target, dtype=float)
    others = [np.asarray(o, dtype=float) for o in others]
    cands = [target]
    for i, a in enumerate(others):
        cands.append((target + a) / 2.0)
        for b in others[i + 1:]:
            cands.append((target + a + b) / 3.0)
    return [c for c in cands if dist(c, target) <= radius + EPS]


def line_hitbox(target, others, radius, samples=21):
    """
    Enemy hitbox placement. The target (closest ally) must be covered. Then try
    to also catch others[0] (2nd closest) by sliding the center along the
    straight line from the target toward it. If that is impossible, try
    others[1] (3rd closest), and so on. Along the chosen line, prefer the spot
    that catches the most remaining allies, ties go to the midpoint.
    """
    target = np.asarray(target, dtype=float)
    others = [np.asarray(o, dtype=float) for o in others]
    for k, a in enumerate(others):
        d = dist(target, a)
        if d > 2 * radius + EPS:
            continue
        if d < EPS:
            return target.copy()
        u = (a - target) / d
        # center at target + t*u covers the target when t <= r and covers a when t >= d - r
        lo, hi = max(0.0, d - radius), min(radius, d)
        ts = np.append(np.linspace(lo, hi, samples), d / 2.0)
        rest = [o for j, o in enumerate(others) if j != k]
        best_t, best_key = None, None
        for t in ts:
            c = target + t * u
            n = sum(dist(c, o) <= radius + EPS for o in rest)
            key = (n, -abs(t - d / 2.0))
            if best_key is None or key > best_key:
                best_t, best_key = t, key
        return target + best_t * u
    return target.copy()


def clip_move(pos, delta, max_step, width, height):
    """Move by delta, limited to a circle of max_step, then clamp to the field."""
    delta = np.asarray(delta, dtype=float)
    norm = float(np.linalg.norm(delta))
    if norm > max_step:
        delta = delta * (max_step / norm)
    new = np.asarray(pos, dtype=float) + delta
    new[0] = min(max(new[0], 0.0), width)
    new[1] = min(max(new[1], 0.0), height)
    return new


def step_toward(pos, goal, max_step, stop_dist):
    """Walk straight at goal, at most max_step, never closer than stop_dist."""
    pos = np.asarray(pos, dtype=float)
    goal = np.asarray(goal, dtype=float)
    d = dist(pos, goal)
    if d <= stop_dist:
        return pos.copy()
    travel = min(max_step, d - stop_dist)
    return pos + (goal - pos) * (travel / d)
