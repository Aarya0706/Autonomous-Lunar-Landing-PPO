# 🚀 Autonomous Lunar Landing with PPO

A deep reinforcement learning project that trains an agent to land a
spacecraft safely on the moon using Proximal Policy Optimization (PPO) via
Stable-Baselines3, on Gymnasium's `LunarLander-v3` environment.

**Author:** Aarya Shirsath

---

## What makes this implementation different

Beyond the standard "train PPO on LunarLander" setup, this project adds:

- **Landing success-rate tracking**, not just mean reward. A custom callback
  classifies episodes as safe landing / crash / rough-landing-or-timeout, so
  you can see *how the agent is actually failing* during training, not just
  whether the reward number is going up.
- **Checkpointing every 50k steps** — training can resume/inspect
  intermediate policies instead of only having the final model.
- **TensorBoard logging** for live loss and reward curves during training.
- A slightly wider network (`[128, 128]`) and a small entropy bonus
  (`ent_coef=0.01`) to encourage exploration rather than the bare
  Stable-Baselines3 defaults.
- `evaluate.py` reports a full outcome breakdown (safe landing / crash /
  timeout percentages) across N deterministic evaluation episodes, not just
  a single mean ± std.

## Environment

- **Environment:** `LunarLander-v3` (Gymnasium, Box2D physics)
- **Observation space:** 8-dim continuous vector — x/y position, x/y
  velocity, angle, angular velocity, and two leg-ground-contact booleans
- **Action space:** Discrete(4) — do nothing / fire left engine / fire main
  engine / fire right engine

## Project Structure

```
lunar-lander-ppo/
├── models/            # Saved checkpoints + final trained policy
├── logs/               # Monitor CSV + TensorBoard logs
├── videos/             # Recorded evaluation flights (.mp4)
├── plots/               # Learning curve plots
├── train.py             # Training loop with custom callbacks
├── evaluate.py           # Deterministic evaluation + outcome breakdown
├── watch.py              # Live-render the trained agent flying
├── record_video.py       # Export .mp4 recordings of evaluation flights
├── plot_results.py       # Plot reward + success-rate learning curves
└── requirements.txt
```

## Setup

Box2D needs `swig` to compile, so a Conda environment is the smoothest path:

```bash
conda create -n lunar_lander python=3.11 -y
conda activate lunar_lander
conda install -c conda-forge swig -y
pip install -r requirements.txt
```

(Alternatively, on Linux/Mac you can `pip install swig` directly instead of
using conda, then `pip install -r requirements.txt`.)

## Usage

### 1. Train

```bash
python train.py --timesteps 500000
```

Prints rolling mean reward and landing success rate every 10k steps, saves a
checkpoint every 50k steps to `models/`, and writes the final policy to
`models/ppo_lunarlander_final.zip`.

### 2. Evaluate

```bash
python evaluate.py --model models/ppo_lunarlander_final.zip --episodes 20
```

Reports mean/std reward and a safe-landing / crash / timeout breakdown.

### 3. Watch it fly (live render)

```bash
python watch.py --model models/ppo_lunarlander_final.zip --episodes 5
```

### 4. Record flight videos

```bash
python record_video.py --model models/ppo_lunarlander_final.zip --episodes 3
```

### 5. Plot the learning curve

```bash
python plot_results.py --csv logs/training_monitor.csv --out plots/learning_curve.png
```

## Hyperparameters

| Parameter | Value |
|---|---|
| Policy | MlpPolicy, net_arch=[128, 128] |
| Learning rate | 3e-4 |
| Discount factor (γ) | 0.99 |
| GAE lambda | 0.95 |
| Batch size | 64 |
| Rollout steps | 2048 |
| Epochs per update | 10 |
| Clip range | 0.2 |
| Entropy coefficient | 0.01 |

## Notes

- A landing is considered "solved" by Gymnasium's own convention at a
  cumulative episode reward ≥ 200.
- Training for the full 500k timesteps takes roughly 15–30 minutes on a
  modern CPU (no GPU needed — the network is small).
- The pipeline (training loop, checkpointing, success-rate tracking,
  evaluation, video export, and plotting) was tested end-to-end on a short
  run before being handed off; the actual 500k-step training run and final
  performance numbers are left for you to generate and report.
