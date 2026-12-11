"""
Baseline agents. Every agent exposes act(obs, info, env) and returns an action
dict for BlazingEnv. Learned agents ignore `env`; the greedy heuristic peeks at
the engine for positions because decoding them from the obs vector adds nothing.
"""

import numpy as np

from env.engine import ATTACKS
from env.geometry import nearest


class RandomAgent:
    """Uniform over valid actions: random switch, random valid attack, random move."""

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, info, env=None):
        mask = info["action_mask"]["attack"]
        switch = int(self.rng.integers(2))
        attack = int(self.rng.choice(np.flatnonzero(mask[switch])))
        move = self.rng.uniform(-1.0, 1.0, 2).astype(np.float32)
        return {"switch": switch, "attack": attack, "move": move}


class GreedyAgent:
    """
    Shared logic for the two greedy baselines. They never stall, and each turn they
    walk at the nearest enemy and fire their best affordable attack from `kinds`.
    Subclasses only change `kinds`, so any gap between them comes from how they
    spend chakra, not from movement or switching.

    One score drives both the attack and the switch:
        score(unit, kind) = ATK * move_mult * element_mult(vs threat) * affordable(kind)
    The slot switches when the back unit's best score beats the front's. So chakra
    keeps getting spent (a back unit with a jutsu ready beats a front stuck on basics),
    and when nobody can afford a jutsu, the better basic matchup stays on the field.
    The threat is the boss if one is up, else the enemy nearest the slot's spot.
    """

    kinds = ("basic",)

    def __init__(self, reach_margin=0.9):
        self.reach_margin = reach_margin

    @staticmethod
    def _threat(e, pos):
        live = e.live_enemies()
        bosses = [en for en in live if en.boss]
        if bosses:
            return bosses[0]
        return live[nearest(pos, [en.pos for en in live])]

    def best_attack(self, e, unit, threat):
        """(score, kind) of the unit's strongest affordable attack against the threat."""
        elem = e.element_mult(unit.element, threat.element)
        scores = []
        for kind in self.kinds:
            affordable = float(unit.chakra >= e.cost(unit, kind))
            mult = e.cfg["damage"]["move_mult"]["basic"] if kind == "basic" else unit.spec(kind)["mult"]
            scores.append((unit.atk * mult * elem * affordable, kind))
        return max(scores, key=lambda x: x[0])

    def act(self, obs, info, env):
        e = env.engine
        cfg = e.cfg
        s = e.acting_slot
        live = e.live_enemies()
        pos = e.front(s).pos  # a unit that switches in takes the front unit's spot

        switch = 0
        if live:
            threat = self._threat(e, pos)
            front, back = self.best_attack(e, e.front(s), threat), self.best_attack(e, e.back(s), threat)
            switch = int(back[0] > front[0])  # strictly better, so ties never flip-flop
            kind = back[1] if switch else front[1]
        else:
            kind = "basic"  # nothing on the field, the attack just whiffs
        unit = e.back(s) if switch else e.front(s)

        # stand just inside reach of the nearest enemy, on the side the unit came from
        goal = pos
        if live:
            tgt = live[nearest(pos, [en.pos for en in live])]
            d = pos - tgt.pos
            dist = float(np.linalg.norm(d))
            reach = self.reach_margin * cfg["ranges"]["reach"][unit.spec(kind)["reach"]]
            if dist > reach:
                goal = tgt.pos + d / dist * reach
        return {"switch": switch, "attack": ATTACKS.index(kind), "move": e.move_action(pos, goal)}


class NinjutsuGreedyAgent(GreedyAgent):
    """Fires ninjutsu whenever it is affordable, basic otherwise. Never uses a secret technique."""

    kinds = ("ninjutsu", "basic")


class SecretGreedyAgent(GreedyAgent):
    """
    Never uses ninjutsu. Fires a secret technique the moment it is affordable,
    at whatever is on the field, even one weak enemy at 1 HP. Basic otherwise.
    """

    kinds = ("secret", "basic")


AGENTS = {"random": RandomAgent, "greedy_ninjutsu": NinjutsuGreedyAgent, "greedy_secret": SecretGreedyAgent}
