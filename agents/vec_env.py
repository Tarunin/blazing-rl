"""
Runs many BlazingEnv copies across worker processes.

Each worker holds a few envs and resets them itself when an episode ends, so the
trainer only ever sends actions and gets back batches. Every env has its own seed
stream (seed_base + k * total_envs + env_index), so episodes are reproducible no
matter how the workers get scheduled.
"""

import copy
import multiprocessing as mp

import numpy as np


def _worker(conn, cfg, indices, total, seed_base):
    from env.blazing_env import BlazingEnv  # imported here so spawn workers stay light

    envs = [BlazingEnv(copy.deepcopy(cfg)) for _ in indices]
    counts = [0] * len(envs)

    def reset(j):
        counts[j] += 1
        return envs[j].reset(seed=seed_base + counts[j] * total + indices[j])

    def pack(results):
        obs, rew, term, trunc, mask, final, ep = zip(*results)
        return np.stack(obs), np.array(rew, dtype=np.float32), np.array(term), np.array(trunc), \
            np.stack(mask), list(final), list(ep)

    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            out = []
            for j in range(len(envs)):
                o, info = reset(j)
                out.append((o, 0.0, False, False, info["action_mask"]["attack"], None, None))
            conn.send(pack(out))
        elif cmd == "step":
            out = []
            for j, a in enumerate(data):
                o, r, term, trunc, info = envs[j].step(a)
                final, ep = None, None
                if term or trunc:
                    final, ep = o, info["episode"]  # final obs is needed to bootstrap timeouts
                    o, info = reset(j)
                out.append((o, r, term, trunc, info["action_mask"]["attack"], final, ep))
            conn.send(pack(out))
        elif cmd == "close":
            conn.close()
            return


class SubprocVecEnv:
    def __init__(self, cfg, num_envs, num_workers, seed_base):
        num_workers = min(num_workers, num_envs)
        self.splits = np.array_split(np.arange(num_envs), num_workers)
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for idx in self.splits:
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, cfg, idx.tolist(), num_envs, seed_base), daemon=True)
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)
        self.num_envs = num_envs

    def _gather(self):
        parts = [c.recv() for c in self.conns]
        obs, rew, term, trunc, mask = (np.concatenate([p[k] for p in parts]) for k in range(5))
        final = [f for p in parts for f in p[5]]
        eps = [e for p in parts for e in p[6]]
        return obs, rew, term, trunc, mask, final, eps

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        obs, _, _, _, mask, _, _ = self._gather()
        return obs, mask

    def step(self, actions):
        for c, idx in zip(self.conns, self.splits):
            c.send(("step", [actions[i] for i in idx]))
        return self._gather()

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=2)
