"""
Scripted enemy behavior.

Every enemy follows its fixed attack cycle and walks toward the nearest ally.
Area attacks must hit that ally, then slide along the line toward the 2nd
closest ally (or the 3rd if the 2nd cannot be caught). Only secret techniques
are telegraphed to the agent, ninjutsu timing stays hidden like the real game.
Nothing here is random.
"""

from env.geometry import dist, by_distance, line_hitbox, in_circle, step_toward


def current_action(enemy):
    """Attack type this enemy uses on its next turn."""
    cycle = enemy.cycle
    return cycle[(enemy.cycle_offset + enemy.turns_taken) % len(cycle)]


def countdown(enemy, kind="secret"):
    """
    Enemy turns until the next attack of this kind, 0 = on its very next turn.
    None if the cycle never uses it.
    """
    cycle = enemy.cycle
    for k in range(len(cycle)):
        if cycle[(enemy.cycle_offset + enemy.turns_taken + k) % len(cycle)] == kind:
            return k
    return None


def plan_turn(enemy, ally_positions, cfg):
    """
    Decide one enemy turn. ally_positions is ordered by slot, so distance ties
    go to the lowest slot.

    Returns the attack kind, the new position, the main target index (None if
    nobody is in reach, so the attack misses) and the ally indices it hits.
    """
    kind = current_action(enemy)
    spec = enemy.spec(kind)
    reach = cfg["ranges"]["reach"][spec["reach"]]
    radius = cfg["ranges"]["aoe"][spec["aoe"]]

    # walk toward whoever is closest right now
    target = by_distance(enemy.pos, ally_positions)[0]
    stop = cfg["enemy_ai"]["stop_frac"] * reach
    max_step = float("inf") if cfg["field"]["movement"] == "free" else cfg["field"]["enemy_move_distance"]
    new_pos = step_toward(enemy.pos, ally_positions[target], max_step, stop)

    # after moving, re-rank allies by distance: A1 is the must-hit target
    order = by_distance(new_pos, ally_positions)
    target = order[0]
    if dist(new_pos, ally_positions[target]) > reach:
        return {"kind": kind, "pos": new_pos, "target": None, "hits": [], "center": None}

    center = ally_positions[target]
    if radius <= 0:
        hits = [target]
    else:
        rest = [ally_positions[i] for i in order[1:]]  # A2, A3 in that order
        center = line_hitbox(ally_positions[target], rest, radius,
                             cfg["enemy_ai"]["line_samples"])
        hits = in_circle(center, ally_positions, radius)
        if target not in hits:
            hits.insert(0, target)

    return {"kind": kind, "pos": new_pos, "target": target, "hits": hits, "center": center}
