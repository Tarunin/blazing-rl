# Learning to Stall in a Naruto Blazing Battle Simulator

This is my CS 5180 Reinforcement Learning project. I built a turn-based battle simulator inspired by the mobile game *Naruto Shippuden: Ultimate Ninja Blazing* and trained deep RL agents on it to see whether they would find **stalling** on their own.

Stalling is a trick that strong players use. When a map is down to one weak enemy, they keep it alive on purpose so the team charges chakra every turn, and they reach the boss with every character ready to use a secret technique. The reward in my simulator only counts damage, healing and winning, so nothing tells the agent to wait. I wanted to know if the agent learns to stall anyway and whether stalling is really the reason it wins.

<p align="center">
  <img src="gifs/ppo_stage1.gif" width="300" alt="Trained PPO agent stalling before the boss">
  &nbsp;&nbsp;
  <img src="gifs/greedy_secret.gif" width="300" alt="Greedy heuristic that never stalls">
</p>
<p align="center"><em>Left, the trained PPO agent keeps the last enemy alive and reaches the boss fully charged. Right, a greedy heuristic kills everything as soon as it can and runs out of chakra at the boss.</em></p>

## Main results

| Agent | Clear rate, jitter stages | Clear rate, new stages | Chakra at boss |
|---|---|---|---|
| PPO (trained on jitter) | 99.5% | 50.6% | 9.6 |
| P-DQN (trained on jitter) | 98.0% | 5.8% | 6.8 |
| PPO (trained on mixed, 10M steps) | 99.6% | 88.0% | 8.5 |
| P-DQN (trained on mixed, 10M steps) | 86.6% | 24.3% | 9.0 |
| Best greedy heuristic | 6.0% | 4.0% | 2.7 |
| Random | 0% | 0% | 5.6 |

All numbers are on held-out stages (500 per mode) and averaged over 5 seeds. Chakra is the average of the three characters on the field when the boss appears.

- **Both learned agents stall.** They reach the boss with 6.8 to 9.6 chakra while the heuristics that never stall arrive with 1.3 to 2.7.
- **Stalling causes the wins.** In the forced-kill test the agent is made to kill the last enemy whenever an affordable attack could finish it. PPO drops from 99.7% to 15.9% and its chakra at the boss falls from 9.6 to 3.8.
- **The controls do not explain it away.** Removing the healing reward, resetting chakra between maps and adding positioning features to the observation all leave the stalling in place.
- **Varied training matters more than the algorithm on new stages.** Training on a mix of hand-made and generated stages lifts PPO from 50.6% to 88.0% on stages it never saw.
- **It carries over to a 9-map Ninja Road.** With three bosses in a row the agent charges up again before every boss, and an agent trained from scratch on the road learns stalling by itself.

<p align="center">
  <img src="plots/stall_test.png" width="850" alt="Forced-kill test results">
</p>
<p align="center"><em>Forced-kill test. Filled dots are the normal policy, rings force the kill on maps 1 and 2, and triangles also force it on the boss map before the boss appears.</em></p>

<p align="center">
  <img src="plots/final_bars.png" width="850" alt="Clear rate and chakra at the boss for every agent">
</p>

## Ninja Road

A Ninja Road joins three random 3-map stages, so the agent has to beat a boss on maps 3, 6 and 9. HP refills on every map but chakra carries over. I ran four experiments on it. E1 plays the road zero-shot with agents trained on normal stages, E2 fine-tunes from PPO mixed with some episodes starting at later loops, E3 trains from scratch and E4 is E2 without the late starts.

| Experiment | Full clear, jitter roads | Full clear, new roads |
|---|---|---|
| E1 zero-shot (PPO mixed) | 93.7% | 66.2% |
| E2 warm start | 97.0% | 68.0% |
| E3 from scratch | 83.2% | 55.8% |
| E4 warm start, no late starts | 92.5% | 62.2% |

<p align="center">
  <img src="gifs/road9_ppo_road3_ft.gif" width="300" alt="PPO playing a 9-map Ninja Road">
  &nbsp;&nbsp;
  <img src="gifs/random.gif" width="300" alt="Random agent">
</p>
<p align="center"><em>Left, the road-trained PPO agent on a full 9-map road. Right, the random baseline.</em></p>

<p align="center">
  <img src="plots/road_survival.png" width="850" alt="Share of roads that reach each map">
</p>

## How the simulator works

- The team has 3 slots, each with a front and a back character, and fights waves of enemies over 3 maps on a 2-D field with a boss on the last map.
- On its turn a slot can swap its front and back character, move to any point on the field and then pick an attack (basic, ninjutsu, secret technique or nothing). The switch and attack are discrete and the position is continuous, so the action space is hybrid.
- Every character starts with 3 chakra and gains 1 each time its slot acts. A ninjutsu costs 4 to 6 and a secret technique costs 8 to 12, and chakra carries over between maps. Allies standing close together get a link bonus.
- Enemies follow a repeating attack pattern, and bosses hit much harder than normal enemies.
- Stages come in four modes. *Fixed* is my hand-made stage, *jitter* moves and scales it a little every episode, *procedural* builds new stages with a generator and *mixed* draws from all of them.

The unit stats in `data/units.json` are placeholders loosely based on the fan wiki and are not the real game values. Passive skills are left out.

## Methods

- **Hybrid-action PPO** (`agents/hybrid_ppo.py`). Three heads are sampled in order. The switch head is categorical, the attack head sees the chosen character and masks attacks that cost too much, and the move head is a Gaussian that sees both earlier choices.
- **MP-DQN** (`agents/pdqn.py`). A multi-pass P-DQN with double Q-learning, 3-step returns and a replay buffer.
- **Baselines** (`agents/baselines.py`). Random picks among allowed actions. The ninjutsu greedy and secret greedy agents walk to the nearest enemy and use their best affordable attack every turn, so they never stall.

## Repository layout

```
env/            battle engine, enemy AI, stage generator, Gym env and renderer
agents/         hybrid PPO, MP-DQN, baselines and the vectorized env
data/           unit and stage definitions
tests/          rule, env and agent tests (pytest)
train.py        training entry point with resume
evaluate.py     play any agent, print behavior metrics and save a GIF
final_eval.py   main results table on held-out stages
stall_test.py   forced-kill test
road_eval.py    9-map Ninja Road evaluation (E1 to E4)
plots.py        learning curves
report_figs.py  figures for the report
poster.py       showcase poster panels
runs/           configs, training metrics and evaluation summaries for every run
gifs/ plots/    rendered episodes and figures
report/         LaTeX source of the report (IEEE format)
posters/        poster panels as PDF and PNG
```

Model checkpoints are not in the repository because all of them together are about 340 MB. I kept `best.pt` for seed 0 of the four main settings (`ppo_jitter`, `pdqn_jitter`, `ppo_mixed_10M` and `ppo_road3_ft`) so the examples below work right away.

## Running it

Everything runs on a CPU and needs Python 3.10 or newer.

```
python -m pip install -r requirements.txt
python -m pytest -q
```

Watch a trained agent or a baseline play and save a GIF.

```
python evaluate.py --agent ppo --checkpoint runs/ppo_jitter/seed0/best.pt --mode fixed --episodes 1 --gif gifs/ppo.gif
python evaluate.py --agent greedy_secret --episodes 100 --mode jitter
python evaluate.py --agent ppo --checkpoint runs/ppo_road3_ft/seed0/best.pt --loops 3 --episodes 1 --gif gifs/road.gif
```

Train an agent. Each run writes its config, metrics and checkpoints to `runs/<algo>_<mode>/seed<k>/`, and `--resume` continues from the last checkpoint.

```
python train.py --algo ppo --seed 0 --mode jitter --steps 5000000
python train.py --algo pdqn --seed 0 --mode mixed --steps 10000000 --resume
```

Rebuild the results. These scripts read `best.pt` from every seed, so they need the full set of trained runs. The summaries they write are already in `runs/final_eval`, `runs/stall_test` and `runs/road_eval`.

```
python final_eval.py
python stall_test.py
python road_eval.py
python plots.py --runs runs/ppo_jitter runs/pdqn_jitter --mode jitter
python report_figs.py
```

## Report

The full write-up is in `report/main.tex`, with the forced-kill test, the controls and the cases where the agents fail.

This is a fan project for a course and is not affiliated with the makers of Naruto Blazing.
