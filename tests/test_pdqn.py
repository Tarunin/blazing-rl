"""Checks for P-DQN: multi-pass isolation, masking, n-step returns, checkpoint loading."""

from collections import deque

import numpy as np
import torch

from agents.pdqn import K, P, MultiPassQ, ParamActor, PDQNAgent, nstep_flush, split
from env.blazing_env import BlazingEnv
from env.engine import ATTACKS


def test_each_q_value_only_sees_its_own_move():
    torch.manual_seed(0)
    q = MultiPassQ(10, [32, 32])
    obs = torch.rand(4, 10)
    x = torch.rand(4, K, P)
    base = q(obs, x)
    x2 = x.clone()
    x2[:, 3] += 0.5  # change only action 3's move
    out = q(obs, x2)
    changed = (out - base).abs() > 1e-7
    assert changed[:, 3].all() and not changed[:, [0, 1, 2, 4, 5, 6, 7]].any()


def test_greedy_action_is_always_valid():
    torch.manual_seed(1)
    env = BlazingEnv()
    d = env.observation_space.shape[0]
    agent = PDQNAgent(ParamActor(d, [32, 32]), MultiPassQ(d, [32, 32]))
    obs, info = env.reset(seed=0)
    for _ in range(40):
        a = agent.act(obs, info)
        assert info["action_mask"]["attack"][a["switch"]][a["attack"]]
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            obs, info = env.reset()


def test_nstep_returns_and_terminal_discount():
    out = []
    emit = lambda o, k, x, ret, disc, o2, m2: out.append((o, ret, disc, o2))
    w, g = deque(), 0.5
    for t, r in enumerate([1.0, 2.0, 4.0]):
        w.append((t, 0, None, r))
        nstep_flush(w, g, f"s{t + 1}", None, None, emit, n=2)
    # mid-episode: full windows of 2 emit their first step
    assert out == [(0, 1.0 + 0.5 * 2.0, 0.25, "s2"), (1, 2.0 + 0.5 * 4.0, 0.25, "s3")]
    nstep_flush(w, g, "end", None, True, emit, n=2)
    assert out[-1] == (2, 4.0, 0.0, "end")  # real ending: no bootstrap
    w.append((9, 0, None, 1.0))
    nstep_flush(w, g, "cut", None, False, emit, n=2)
    assert out[-1] == (9, 1.0, 0.5, "cut")  # timeout: bootstrap with gamma^1


def test_split_covers_every_switch_attack_pair():
    assert sorted(split(k) for k in range(K)) == [(s, a) for s in range(2) for a in range(len(ATTACKS))]


def test_replay_snapshot_round_trip(tmp_path):
    from agents.pdqn import Replay
    rng = np.random.default_rng(0)
    a = Replay(10, 3)
    for j in range(13):  # wraps around once
        a.add(rng.random(3), j % 8, rng.random((8, 2)), float(j), 0.99, rng.random(3), np.ones(8, bool))
    a.save(tmp_path / "r.npz")
    b = Replay(10, 3)
    b.load(tmp_path / "r.npz")
    assert (b.n, b.i) == (a.n, a.i)
    for f in Replay.FIELDS:
        assert np.array_equal(getattr(a, f), getattr(b, f))
