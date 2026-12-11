"""
Hybrid-action PPO, written from scratch in PyTorch (SB3 has no hybrid action spaces).

The action is sampled autoregressively, so later parts can depend on earlier ones:
    switch ~ Categorical(trunk)
    attack ~ Categorical(trunk, switch), masked with the row of the mask for that switch
    move   ~ Normal(tanh(head(trunk, switch, attack)), std)
The joint log prob is the sum of the three, so the usual PPO clipped objective
works unchanged. Conditioning the move on the attack matters here: where to stand
depends on whether the unit is about to fire a long-range secret or a short basic.

The env clips the move to [-1, 1]. We keep the raw Gaussian sample for the log prob.
"""

import os
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

from agents.vec_env import SubprocVecEnv
from env.engine import ATTACKS


def atomic_save(obj, path):
    """Write to a temp file then rename, so a crash mid-save never leaves a corrupt checkpoint."""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)

N_ATTACKS = len(ATTACKS)
torch.distributions.Distribution.set_default_validate_args(False)  # the arg checks cost more than the tiny MLP


def mlp(inp, hidden, act=nn.Tanh):
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    return nn.Sequential(*layers), d


def ortho(layer, gain):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class HybridActorCritic(nn.Module):
    def __init__(self, obs_dim, hidden=(256, 256), log_std_init=-0.5):
        super().__init__()
        self.trunk, h = mlp(obs_dim, hidden)
        self.switch_head = ortho(nn.Linear(h, 2), 0.01)
        self.attack_head = ortho(nn.Linear(h + 2, N_ATTACKS), 0.01)
        self.move_head = ortho(nn.Linear(h + 2 + N_ATTACKS, 2), 0.01)
        self.log_std = nn.Parameter(torch.full((2,), float(log_std_init)))
        critic, hc = mlp(obs_dim, hidden)
        self.critic = nn.Sequential(critic, ortho(nn.Linear(hc, 1), 1.0))
        for m in list(self.trunk) + list(critic):
            if isinstance(m, nn.Linear):
                ortho(m, np.sqrt(2))

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    def _dists(self, h, mask, switch, attack):
        """Distributions for every head given the (sampled or replayed) earlier choices."""
        sw_oh = F.one_hot(switch, 2).float()
        logits = self.attack_head(torch.cat([h, sw_oh], -1))
        row = mask[torch.arange(len(switch)), switch]  # (B, 4) valid attacks for that switch choice
        attack_dist = Categorical(logits=logits.masked_fill(~row, -1e8))
        if attack is None:
            return attack_dist, None
        at_oh = F.one_hot(attack, N_ATTACKS).float()
        mu = torch.tanh(self.move_head(torch.cat([h, sw_oh, at_oh], -1)))
        move_dist = Normal(mu, self.log_std.exp().expand_as(mu))
        return attack_dist, move_dist

    @torch.no_grad()
    def act(self, obs, mask, deterministic=False):
        h = self.trunk(obs)
        sw_dist = Categorical(logits=self.switch_head(h))
        switch = sw_dist.probs.argmax(-1) if deterministic else sw_dist.sample()
        attack_dist, _ = self._dists(h, mask, switch, None)
        attack = attack_dist.probs.argmax(-1) if deterministic else attack_dist.sample()
        _, move_dist = self._dists(h, mask, switch, attack)
        move = move_dist.mean if deterministic else move_dist.sample()
        logp = sw_dist.log_prob(switch) + attack_dist.log_prob(attack) + move_dist.log_prob(move).sum(-1)
        return switch, attack, move, logp, self.value(obs)

    def evaluate(self, obs, mask, switch, attack, move):
        h = self.trunk(obs)
        sw_dist = Categorical(logits=self.switch_head(h))
        attack_dist, move_dist = self._dists(h, mask, switch, attack)
        logp = sw_dist.log_prob(switch) + attack_dist.log_prob(attack) + move_dist.log_prob(move).sum(-1)
        ent_discrete = sw_dist.entropy() + attack_dist.entropy()
        ent_move = move_dist.entropy().sum(-1)
        return logp, ent_discrete, ent_move, self.value(obs)


def widen_state_dict(old, new):
    """
    Warm start for a network whose observation got extra features appended at the end.
    Every tensor is copied; an input layer that grew keeps its old columns and gets zero
    weights on the new ones, so the widened network acts exactly like the old one at first.
    """
    out = {}
    for k, v in new.items():
        o = old[k]
        if o.shape == v.shape:
            out[k] = o.clone()
        elif o.dim() == 2 and o.shape[0] == v.shape[0] and o.shape[1] < v.shape[1]:
            w = torch.zeros_like(v)
            w[:, :o.shape[1]] = o
            out[k] = w
        else:
            raise ValueError(f"can't warm start {k}: {tuple(o.shape)} -> {tuple(v.shape)}")
    return out


class PPOAgent:
    """Wraps a trained network with the same act(obs, info, env) interface as the baselines."""

    def __init__(self, net, deterministic=True):
        self.net = net.eval()
        self.deterministic = deterministic

    @classmethod
    def load(cls, path, deterministic=True):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = HybridActorCritic(ck["obs_dim"], ck["hidden"], ck["log_std_init"])
        net.load_state_dict(ck["model"])
        return cls(net, deterministic)

    def act(self, obs, info, env=None):
        o = torch.as_tensor(obs, dtype=torch.float32)[None]
        m = torch.as_tensor(info["action_mask"]["attack"])[None]
        sw, at, mv, _, _ = self.net.act(o, m, self.deterministic)
        return {"switch": int(sw), "attack": int(at), "move": np.clip(mv[0].numpy(), -1, 1).astype(np.float32)}

    def act_batch(self, obs, masks):
        """Actions for a stack of observations in one forward pass (used by batched evaluation)."""
        sw, at, mv, _, _ = self.net.act(torch.as_tensor(obs, dtype=torch.float32), torch.as_tensor(masks),
                                        self.deterministic)
        mv = np.clip(mv.numpy(), -1, 1).astype(np.float32)
        return [{"switch": int(sw[i]), "attack": int(at[i]), "move": mv[i]} for i in range(len(obs))]

    @torch.no_grad()
    def state_value(self, obs):
        return float(self.net.value(torch.as_tensor(obs, dtype=torch.float32)[None]))


def to_env_action(sw, at, mv):
    return {"switch": int(sw), "attack": int(at), "move": np.clip(mv, -1.0, 1.0).astype(np.float32)}


def train_ppo(cfg, seed, total_steps, run_dir, evaluator, log, resume=None, init_from=None):
    """
    evaluator(agent) -> dict of eval metrics, log(row) appends a metrics row.
    Saves latest.pt every eval and best.pt on the best eval score.
    init_from: checkpoint to warm start from (fresh optimizer, step 0), ignored when resuming.
    """
    p = cfg["ppo"]
    run_dir = Path(run_dir)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(p["torch_threads"])

    from env.blazing_env import BlazingEnv
    obs_dim = BlazingEnv(cfg).observation_space.shape[0]
    net = HybridActorCritic(obs_dim, p["hidden_sizes"], p["log_std_init"])
    opt = torch.optim.Adam(net.parameters(), lr=p["lr"], eps=1e-5)

    step, n_updates, best_score, ep_count = 0, 0, -np.inf, 0
    if resume is not None and Path(resume).exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optim"])
        step, n_updates, best_score, ep_count = ck["step"], ck["updates"], ck["best_score"], ck["episodes"]
        print(f"resumed from {resume} at step {step:,}")
    elif init_from is not None:
        ck = torch.load(init_from, map_location="cpu", weights_only=False)
        net.load_state_dict(widen_state_dict(ck["model"], net.state_dict()))
        print(f"warm start from {init_from} (obs {ck['obs_dim']} -> {obs_dim})")

    def save(path, extra=None):
        atomic_save({"model": net.state_dict(), "optim": opt.state_dict(), "obs_dim": obs_dim,
                    "hidden": p["hidden_sizes"], "log_std_init": p["log_std_init"], "step": step,
                    "updates": n_updates, "best_score": best_score, "episodes": ep_count,
                    "seed": seed, "obs_relational": cfg["observation"].get("relational", False),
                    "obs_road": cfg["observation"].get("road_features", False),
                    **(extra or {})}, path)

    # training seeds live far above the eval seeds, and a resumed run starts a fresh stream
    envs = SubprocVecEnv(cfg, p["num_envs"], p["num_workers"], seed_base=(seed + 1) * 10**10 + step)
    obs, masks = envs.reset()

    T, N = p["rollout_steps"], p["num_envs"]
    buf = {k: torch.zeros((T, N) + s, dtype=d) for k, s, d in [
        ("obs", (obs_dim,), torch.float32), ("mask", (2, N_ATTACKS), torch.bool),
        ("switch", (), torch.long), ("attack", (), torch.long), ("move", (2,), torch.float32),
        ("logp", (), torch.float32), ("value", (), torch.float32), ("reward", (), torch.float32),
        ("done", (), torch.float32)]}
    recent = deque(maxlen=100)
    next_eval = (step // cfg["experiment"]["eval_every_steps"] + 1) * cfg["experiment"]["eval_every_steps"]
    t0 = time.time()

    while step < total_steps:
        if p["anneal_lr"]:
            for g in opt.param_groups:
                g["lr"] = p["lr"] * max(0.0, 1.0 - step / total_steps)

        # ---- collect a rollout from all envs
        for t in range(T):
            o = torch.as_tensor(obs)
            m = torch.as_tensor(masks)
            sw, at, mv, logp, v = net.act(o, m)
            buf["obs"][t], buf["mask"][t] = o, m
            buf["switch"][t], buf["attack"][t], buf["move"][t] = sw, at, mv
            buf["logp"][t], buf["value"][t] = logp, v
            mv_np = mv.numpy()
            obs, rew, term, trunc, masks, final, eps = envs.step(
                [to_env_action(sw[i], at[i], mv_np[i]) for i in range(N)])
            for i in np.flatnonzero(trunc & ~term):
                # timeout is not a real ending, bootstrap from the value of where we stopped
                with torch.no_grad():
                    rew[i] += p["gamma"] * float(net.value(torch.as_tensor(final[i])[None]))
            buf["reward"][t] = torch.as_tensor(rew)
            buf["done"][t] = torch.as_tensor((term | trunc).astype(np.float32))
            for ep in eps:
                if ep is not None:
                    recent.append(ep)
                    ep_count += 1
            step += N

        # ---- GAE
        with torch.no_grad():
            last_v = net.value(torch.as_tensor(obs))
        adv = torch.zeros(T, N)
        gae = torch.zeros(N)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf["value"][t + 1]
            nonterm = 1.0 - buf["done"][t]
            delta = buf["reward"][t] + p["gamma"] * nv * nonterm - buf["value"][t]
            gae = delta + p["gamma"] * p["gae_lambda"] * nonterm * gae
            adv[t] = gae
        ret = adv + buf["value"]

        # ---- PPO update
        flat = {k: v.reshape((T * N,) + v.shape[2:]) for k, v in buf.items()}
        flat_adv, flat_ret = adv.reshape(-1), ret.reshape(-1)
        stats = {"pg_loss": [], "v_loss": [], "entropy": [], "approx_kl": [], "clipfrac": []}
        stop = False
        for _ in range(p["update_epochs"]):
            perm = torch.randperm(T * N)
            for s in range(0, T * N, p["minibatch_size"]):
                idx = perm[s:s + p["minibatch_size"]]
                logp, ent_d, ent_m, v = net.evaluate(flat["obs"][idx], flat["mask"][idx], flat["switch"][idx],
                                                     flat["attack"][idx], flat["move"][idx])
                ratio = (logp - flat["logp"][idx]).exp()
                a = flat_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - p["clip_eps"], 1 + p["clip_eps"]) * a).mean()
                v_loss = 0.5 * (v - flat_ret[idx]).pow(2).mean()
                ent = p["entropy_coef"] * ent_d.mean() + p["move_entropy_coef"] * ent_m.mean()
                loss = pg + p["value_coef"] * v_loss - ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), p["max_grad_norm"])
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (logp - flat["logp"][idx])).mean().item()
                stats["pg_loss"].append(pg.item())
                stats["v_loss"].append(v_loss.item())
                stats["entropy"].append(ent_d.mean().item())
                stats["approx_kl"].append(kl)
                stats["clipfrac"].append(((ratio - 1).abs() > p["clip_eps"]).float().mean().item())
                if p["target_kl"] is not None and kl > 1.5 * p["target_kl"]:
                    stop = True
                    break
            if stop:
                break
        n_updates += 1

        # ---- evaluate, log, checkpoint
        if step >= next_eval or step >= total_steps:
            next_eval += cfg["experiment"]["eval_every_steps"]
            ev = evaluator(PPOAgent(net))
            net.train()
            row = {"step": step, "time_s": round(time.time() - t0, 1), "updates": n_updates,
                   "train_return": float(np.mean([e["return"] for e in recent])) if recent else None,
                   "train_clear_rate": float(np.mean([e["clear"] for e in recent])) if recent else None,
                   **{k: float(np.mean(v)) for k, v in stats.items()},
                   "move_std": float(net.log_std.detach().exp().mean()), **ev}
            log(row)
            score = ev["eval_clear_rate"] * 100 + ev["eval_return"]
            if score > best_score:
                best_score = score
                save(run_dir / "best.pt")
            save(run_dir / "latest.pt")
            print(f"step {step:>9,}  {row['time_s']:>6.0f}s  train ret {row['train_return'] or 0:6.2f} "
                  f"clear {row['train_clear_rate'] or 0:4.0%} | eval ret {ev['eval_return']:6.2f} "
                  f"clear {ev['eval_clear_rate']:4.0%} boss ck {ev['eval_boss_chakra_field'] or 0:4.1f} "
                  f"| stage_1 {ev['fixed_outcome']:7s} | kl {row['approx_kl']:.3f} ent {row['entropy']:.2f}",
                  flush=True)
    envs.close()
    return net
