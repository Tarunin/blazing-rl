"""
P-DQN for the hybrid action space (Xiong et al. 2018), with the multi-pass fix
from MP-DQN (Bester et al. 2019).

Discrete action k = (switch, attack), 2 x 4 = 8 choices, masked like in PPO.
Each k has its own continuous parameter x_k = the move (2 numbers in [-1, 1]).

    actor   x(s)       -> all 8 moves at once (tanh)
    critic  Q(s, x)_k  -> value of discrete action k played with move x_k

Plain P-DQN feeds every x_j into every Q_k, so the value of "basic attack"
could change with the move proposed for "secret". The multi-pass version runs
the critic once per k with only x_k filled in and the rest zeroed, so Q_k only
sees its own parameter. All 8 passes go through as one big batch.

Training: Double DQN targets with n-step returns (episodes are ~90 steps and
the clear bonus comes at the end), soft target updates, epsilon-greedy over
valid discrete actions plus Gaussian noise on the move.
"""

import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.hybrid_ppo import atomic_save, mlp
from agents.vec_env import SubprocVecEnv
from env.engine import ATTACKS

N_ATTACKS = len(ATTACKS)
K = 2 * N_ATTACKS  # discrete actions, k = switch * 4 + attack
P = 2              # move parameters per discrete action


def split(k):
    return k // N_ATTACKS, k % N_ATTACKS


class ParamActor(nn.Module):
    def __init__(self, obs_dim, hidden):
        super().__init__()
        self.body, h = mlp(obs_dim, hidden, nn.ReLU)
        self.out = nn.Linear(h, K * P)
        nn.init.uniform_(self.out.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, obs):
        return torch.tanh(self.out(self.body(obs))).view(-1, K, P)  # (B, K, P)


class MultiPassQ(nn.Module):
    def __init__(self, obs_dim, hidden):
        super().__init__()
        self.body, h = mlp(obs_dim + K * P, hidden, nn.ReLU)
        self.out = nn.Linear(h, K)

    def forward(self, obs, params):
        """obs (B, D), params (B, K, P) -> Q (B, K), where Q_k only sees params[:, k]."""
        B = obs.shape[0]
        eye = torch.eye(K, device=obs.device)  # pass k keeps only row k of the params
        x = (params.unsqueeze(1) * eye.view(1, K, K, 1)).reshape(B * K, K * P)
        q = self.out(self.body(torch.cat([obs.repeat_interleave(K, 0), x], -1))).view(B, K, K)
        return q.diagonal(dim1=1, dim2=2)  # pass k, output k


def masked(q, mask):
    return q.masked_fill(~mask, -1e9)


class PDQNAgent:
    """Greedy policy with the same act / act_batch interface as the other agents."""

    def __init__(self, actor, critic):
        self.actor, self.critic = actor.eval(), critic.eval()

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        actor, critic = ParamActor(ck["obs_dim"], ck["hidden"]), MultiPassQ(ck["obs_dim"], ck["hidden"])
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        return cls(actor, critic)

    @torch.no_grad()
    def act_batch(self, obs, masks):
        o = torch.as_tensor(obs, dtype=torch.float32)
        m = torch.as_tensor(masks).reshape(len(obs), K)
        x = self.actor(o)
        k = masked(self.critic(o, x), m).argmax(-1)
        moves = x[torch.arange(len(obs)), k].numpy().astype(np.float32)
        return [{"switch": int(split(int(kk))[0]), "attack": int(split(int(kk))[1]), "move": moves[i]}
                for i, kk in enumerate(k)]

    def act(self, obs, info, env=None):
        return self.act_batch(obs[None], info["action_mask"]["attack"][None])[0]


class Replay:
    def __init__(self, size, obs_dim):
        self.size, self.n, self.i = size, 0, 0
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.next_mask = np.zeros((size, K), bool)
        self.k = np.zeros(size, np.int64)
        self.params = np.zeros((size, K, P), np.float32)
        self.ret = np.zeros(size, np.float32)
        self.disc = np.zeros(size, np.float32)  # gamma^n, or 0 if the episode really ended

    def add(self, obs, k, params, ret, disc, next_obs, next_mask):
        j = self.i
        self.obs[j], self.k[j], self.params[j], self.ret[j], self.disc[j] = obs, k, params, ret, disc
        self.next_obs[j], self.next_mask[j] = next_obs, next_mask
        self.i = (j + 1) % self.size
        self.n = min(self.n + 1, self.size)

    FIELDS = ("obs", "next_obs", "next_mask", "k", "params", "ret", "disc")

    def save(self, path):
        """Only the filled part is written. Temp file + rename so a crash mid-write keeps the old snapshot."""
        tmp = Path(str(path) + ".tmp.npz")
        np.savez(tmp, n=self.n, i=self.i, **{f: getattr(self, f)[:self.n] for f in self.FIELDS})
        os.replace(tmp, path)

    def load(self, path):
        with np.load(path) as d:
            n = min(int(d["n"]), self.size)
            for f in self.FIELDS:
                getattr(self, f)[:n] = d[f][:n]
            self.n, self.i = n, int(d["i"]) % self.size

    def sample(self, b, rng):
        idx = rng.integers(0, self.n, b)
        t = lambda a: torch.as_tensor(a[idx])
        return t(self.obs), t(self.k), t(self.params), t(self.ret), t(self.disc), t(self.next_obs), t(self.next_mask)


def nstep_flush(window, gamma, last_obs, last_mask, terminal, emit, n):
    """
    window holds (obs, k, params, reward) for one env. Emit the oldest transition with
    an n-step return once the window is full, or everything left when the episode ends.
    """
    def emit_first():
        ret = sum(gamma ** i * w[3] for i, w in enumerate(window))
        disc = 0.0 if terminal else gamma ** len(window)
        o, k, x, _ = window[0]
        emit(o, k, x, ret, disc, last_obs, last_mask)
        window.popleft()

    if terminal is None:  # mid-episode
        if len(window) == n:
            emit_first()
        return
    while window:
        emit_first()


def train_pdqn(cfg, seed, total_steps, run_dir, evaluator, log, resume=None):
    p = cfg["pdqn"]
    run_dir = Path(run_dir)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(p["torch_threads"])

    from env.blazing_env import BlazingEnv
    obs_dim = BlazingEnv(cfg).observation_space.shape[0]
    actor, critic = ParamActor(obs_dim, p["hidden_sizes"]), MultiPassQ(obs_dim, p["hidden_sizes"])
    actor_t, critic_t = ParamActor(obs_dim, p["hidden_sizes"]), MultiPassQ(obs_dim, p["hidden_sizes"])
    actor_t.load_state_dict(actor.state_dict())
    critic_t.load_state_dict(critic.state_dict())
    q_opt = torch.optim.Adam(critic.parameters(), lr=p["q_lr"])
    a_opt = torch.optim.Adam(actor.parameters(), lr=p["param_lr"])

    step, best_score, n_updates = 0, -np.inf, 0
    if resume is not None and Path(resume).exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        for net, key in ((actor, "actor"), (critic, "critic"), (actor_t, "actor_t"), (critic_t, "critic_t")):
            net.load_state_dict(ck[key])
        q_opt.load_state_dict(ck["q_opt"])
        a_opt.load_state_dict(ck["a_opt"])
        step, best_score, n_updates = ck["step"], ck["best_score"], ck["updates"]
        print(f"resumed from {resume} at step {step:,}")

    def save(path):
        atomic_save({"actor": actor.state_dict(), "critic": critic.state_dict(),
                    "actor_t": actor_t.state_dict(), "critic_t": critic_t.state_dict(),
                    "q_opt": q_opt.state_dict(), "a_opt": a_opt.state_dict(), "obs_dim": obs_dim,
                    "hidden": p["hidden_sizes"], "step": step, "best_score": best_score, "updates": n_updates,
                    "seed": seed, "obs_relational": cfg["observation"]["relational"]}, path)

    N = p["num_envs"]
    envs = SubprocVecEnv(cfg, N, p["num_workers"], seed_base=(seed + 1) * 10**10 + step)
    obs, masks = envs.reset()
    buf = Replay(p["buffer_size"], obs_dim)
    buf_file = run_dir / "replay.npz"
    learn_from = p["learning_starts"]
    if step > 0:
        if buf_file.exists():
            buf.load(buf_file)
            print(f"replay buffer restored with {buf.n:,} transitions")
        if buf.n < p["learning_starts"]:
            # without a usable snapshot refill before updating, or the critic overfits a tiny buffer
            learn_from = step + p["learning_starts"] - buf.n
            print(f"replay buffer nearly empty, collecting until step {learn_from:,} before updating")
    save_buf_every = p.get("buffer_save_every", 0)
    next_buf_save = (step // save_buf_every + 1) * save_buf_every if save_buf_every else None
    windows = [deque() for _ in range(N)]
    recent = deque(maxlen=100)
    stats = {"q_loss": deque(maxlen=200), "actor_loss": deque(maxlen=200), "q_mean": deque(maxlen=200)}
    ex = cfg["experiment"]
    next_eval = (step // ex["eval_every_steps"] + 1) * ex["eval_every_steps"]
    start_step = step
    t0 = time.time()

    def epsilon():
        frac = min(1.0, step / p["eps_decay_steps"])
        return p["eps_start"] + frac * (p["eps_end"] - p["eps_start"])

    def update():
        o, k, x, ret, disc, o2, m2 = buf.sample(p["batch_size"], rng)
        with torch.no_grad():
            x2 = actor_t(o2)
            # Double DQN: online critic picks the next action, target critic scores it
            k2 = masked(critic(o2, actor(o2)), m2).argmax(-1)
            q2 = critic_t(o2, x2).gather(1, k2[:, None]).squeeze(1)
            target = ret + disc * q2
        q = critic(o, x).gather(1, k[:, None]).squeeze(1)
        q_loss = F.smooth_l1_loss(q, target)
        q_opt.zero_grad()
        q_loss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(), p["max_grad_norm"])
        q_opt.step()

        # actor: push every move toward higher Q, critic weights are not updated here
        for prm in critic.parameters():
            prm.requires_grad_(False)
        a_loss = -critic(o, actor(o)).mean()
        a_opt.zero_grad()
        a_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), p["max_grad_norm"])
        a_opt.step()
        for prm in critic.parameters():
            prm.requires_grad_(True)

        with torch.no_grad():
            for net, tgt in ((critic, critic_t), (actor, actor_t)):
                for a, b in zip(net.parameters(), tgt.parameters()):
                    b.mul_(1 - p["tau"]).add_(p["tau"] * a)
        stats["q_loss"].append(q_loss.item())
        stats["actor_loss"].append(a_loss.item())
        stats["q_mean"].append(q.mean().item())

    while step < total_steps:
        # act: epsilon-greedy over valid discrete actions, noisy moves
        flat_masks = masks.reshape(N, K)
        with torch.no_grad():
            o_t = torch.as_tensor(obs)
            x = actor(o_t)
            greedy = masked(critic(o_t, x), torch.as_tensor(flat_masks)).argmax(-1).numpy()
            x = x.numpy()
        x = np.clip(x + rng.normal(0, p["param_noise_std"], x.shape), -1, 1).astype(np.float32)
        eps = epsilon()
        ks = np.empty(N, np.int64)
        for i in range(N):
            if step < p["learning_starts"] or rng.random() < eps:
                ks[i] = rng.choice(np.flatnonzero(flat_masks[i]))
                x[i, ks[i]] = rng.uniform(-1, 1, P)
            else:
                ks[i] = greedy[i]
        actions = [{"switch": split(int(k))[0], "attack": split(int(k))[1], "move": x[i, k]} for i, k in enumerate(ks)]
        next_obs, rew, term, trunc, next_masks, final, eps_done = envs.step(actions)

        # store n-step transitions
        for i in range(N):
            windows[i].append((obs[i], ks[i], x[i], float(rew[i])))
            if term[i] or trunc[i]:
                # a clear or wipe ends the return, a timeout bootstraps from where it stopped.
                # The final state's mask isn't sent back, so a timeout assumes every action is valid.
                nstep_flush(windows[i], p["gamma"], final[i], np.ones(K, bool), bool(term[i]),
                            buf.add, p["n_step"])
                recent.append(eps_done[i])
            else:
                nstep_flush(windows[i], p["gamma"], next_obs[i], next_masks[i].reshape(K), None, buf.add, p["n_step"])
        obs, masks = next_obs, next_masks
        step += N

        # learn
        if step >= learn_from and buf.n >= p["batch_size"]:
            for _ in range(p["updates_per_vec_step"]):
                update()
                n_updates += 1

        # evaluate, log, checkpoint
        if step >= next_eval or step >= total_steps:
            next_eval += ex["eval_every_steps"]
            ev = evaluator(PDQNAgent(actor, critic))
            actor.train()
            critic.train()
            row = {"step": step, "time_s": round(time.time() - t0, 1), "updates": n_updates,
                   "train_return": float(np.mean([e["return"] for e in recent])) if recent else None,
                   "train_clear_rate": float(np.mean([e["clear"] for e in recent])) if recent else None,
                   "epsilon": eps, **{k: float(np.mean(v)) if v else None for k, v in stats.items()}, **ev}
            log(row)
            score = ev["eval_clear_rate"] * 100 + ev["eval_return"]
            if score > best_score:
                best_score = score
                save(run_dir / "best.pt")
            if next_buf_save is not None and step >= next_buf_save:
                # the buffer is saved first, since a newer model with a slightly older buffer
                # is fine and the reverse would lose data
                buf.save(buf_file)
                next_buf_save += save_buf_every
            save(run_dir / "latest.pt")
            sps = (step - start_step) / max(time.time() - t0, 1e-9)
            print(f"step {step:>9,}  {row['time_s']:>6.0f}s ({sps:4.0f}/s)  train ret {row['train_return'] or 0:6.2f} "
                  f"clear {row['train_clear_rate'] or 0:4.0%} | eval ret {ev['eval_return']:6.2f} "
                  f"clear {ev['eval_clear_rate']:4.0%} boss ck {ev['eval_boss_chakra_field'] or 0:4.1f} "
                  f"| stage_1 {ev['fixed_outcome']:7s} | eps {eps:.2f} q {row['q_mean'] or 0:6.2f}", flush=True)
    envs.close()
    if buf_file.exists():
        buf_file.unlink()  # only needed for resuming, and it's ~1 GB
    return actor, critic
