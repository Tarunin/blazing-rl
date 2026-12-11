"""Checks for the hybrid PPO network: masking, log probs and checkpoint loading."""

import numpy as np
import torch

from agents.hybrid_ppo import HybridActorCritic, PPOAgent
from env.blazing_env import BlazingEnv
from env.engine import ATTACKS


def batch(env, n=64):
    obs, info = env.reset(seed=0)
    o = torch.as_tensor(np.repeat(obs[None], n, 0))
    m = torch.as_tensor(np.repeat(info["action_mask"]["attack"][None], n, 0))
    return o, m


def test_sampled_attacks_respect_the_mask_row_of_the_switch():
    torch.manual_seed(0)
    env = BlazingEnv()
    net = HybridActorCritic(env.observation_space.shape[0])
    o, m = batch(env, 512)
    m[:, 0] = torch.tensor([True, True, False, False])  # staying: no jutsu
    m[:, 1] = torch.tensor([False, False, False, True])  # switching: only the secret
    sw, at, mv, logp, v = net.act(o, m)
    assert set(at[sw == 0].tolist()) <= {0, 1}
    assert set(at[sw == 1].tolist()) == {ATTACKS.index("secret")}
    assert mv.shape == (512, 2) and v.shape == (512,)


def test_evaluate_reproduces_the_log_prob_from_act():
    torch.manual_seed(1)
    env = BlazingEnv()
    net = HybridActorCritic(env.observation_space.shape[0])
    o, m = batch(env)
    sw, at, mv, logp, v = net.act(o, m)
    logp2, ent_d, ent_m, v2 = net.evaluate(o, m, sw, at, mv)
    assert torch.allclose(logp, logp2, atol=1e-5)
    assert torch.allclose(v, v2, atol=1e-6)
    assert (ent_d >= 0).all()


def test_checkpoint_round_trip_gives_the_same_actions(tmp_path):
    env = BlazingEnv()
    net = HybridActorCritic(env.observation_space.shape[0], [64, 64], -0.5)
    path = tmp_path / "m.pt"
    torch.save({"model": net.state_dict(), "obs_dim": env.observation_space.shape[0],
                "hidden": [64, 64], "log_std_init": -0.5}, path)
    a, b = PPOAgent(net), PPOAgent.load(path)
    obs, info = env.reset(seed=0)
    x, y = a.act(obs, info), b.act(obs, info)
    assert x["switch"] == y["switch"] and x["attack"] == y["attack"]
    assert np.allclose(x["move"], y["move"])
    assert info["action_mask"]["attack"][x["switch"]][x["attack"]]


def test_batched_evaluation_matches_one_by_one():
    from evaluate import run_episode, run_episodes_batched
    torch.manual_seed(2)
    env = BlazingEnv()
    agent = PPOAgent(HybridActorCritic(env.observation_space.shape[0], [64, 64]))
    seeds = [11, 12, 13, 14, 15]
    batched = run_episodes_batched([BlazingEnv() for _ in range(2)], agent, seeds)
    single = [run_episode(env, agent, seed=s)[0] for s in seeds]
    for a, b in zip(batched, single):
        assert a["return"] == b["return"] and a["turns"] == b["turns"]


# ------------------------------------------------------------------ warm start for roads

def test_warm_started_network_acts_exactly_like_the_original():
    import copy
    from agents.hybrid_ppo import widen_state_dict
    from config import CONFIG
    torch.manual_seed(0)
    cfg = copy.deepcopy(CONFIG)
    cfg["road"]["loops"] = 3
    old_dim = BlazingEnv(cfg).observation_space.shape[0]
    cfg["observation"]["road_features"] = True
    env = BlazingEnv(cfg)
    new_dim = env.observation_space.shape[0]
    assert new_dim == old_dim + 3
    old, new = HybridActorCritic(old_dim), HybridActorCritic(new_dim)
    new.load_state_dict(widen_state_dict(old.state_dict(), new.state_dict()))
    obs = torch.rand(64, new_dim)  # any values in the new road features
    mask = torch.ones(64, 2, len(ATTACKS), dtype=torch.bool)
    a_old, a_new = old.act(obs[:, :old_dim], mask, True), new.act(obs, mask, True)
    for x, y in zip(a_old, a_new):
        assert torch.allclose(x, y, atol=1e-6)


def test_road_features_say_where_we_are_on_the_road():
    import copy
    from config import CONFIG
    cfg = copy.deepcopy(CONFIG)
    cfg["road"]["loops"] = 3
    cfg["observation"]["road_features"] = True
    env = BlazingEnv(cfg)
    obs, _ = env.reset(seed=0)
    assert obs[-3:].tolist() == [1.0, 0.0, 0.0]  # 2 loops left of a max 2, not final, no bonus
    env.engine.map_idx = 8
    env.engine.bonus_turns = 3
    assert env._road() == [0.0, 1.0, 0.5]
    cfg["road"]["loops"] = 1
    obs, _ = BlazingEnv(cfg).reset(seed=0)
    assert obs[-3:].tolist() == [0.0, 1.0, 0.0]  # a normal stage is a road whose only loop is the last
