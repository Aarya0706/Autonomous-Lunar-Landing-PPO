"""
train.py
Trains a PPO agent to solve LunarLander-v3 using Stable-Baselines3.

Includes:
  - Periodic checkpointing (so a crash doesn't lose hours of training)
  - A custom callback that tracks landing success rate (episodes ending
    with reward >= 200), not just raw episode reward
  - TensorBoard logging for live loss/reward curves

Author: Aarya Shirsath
"""

import os
import argparse
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

MODEL_DIR = "models"
LOG_DIR = "logs"
TB_LOG_DIR = os.path.join(LOG_DIR, "tensorboard")
MONITOR_CSV = os.path.join(LOG_DIR, "training_monitor.csv")

SUCCESS_THRESHOLD = 200  # SB3/Gymnasium convention: reward >= 200 counts as a "solved" landing


class SuccessRateCallback(BaseCallback):
    """Tracks a rolling landing success rate across completed episodes and
    prints it periodically, since raw mean reward alone can hide whether
    the agent is actually landing safely vs. just avoiding crashes."""

    def __init__(self, window=100, print_freq=10_000, verbose=0):
        super().__init__(verbose)
        self.window = window
        self.print_freq = print_freq
        self.episode_rewards = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            episode_info = info.get("episode")
            if episode_info is not None:
                self.episode_rewards.append(episode_info["r"])
                if len(self.episode_rewards) > self.window:
                    self.episode_rewards.pop(0)

        if self.n_calls % self.print_freq == 0 and self.episode_rewards:
            recent = self.episode_rewards[-self.window:]
            success_rate = np.mean([r >= SUCCESS_THRESHOLD for r in recent]) * 100
            mean_reward = np.mean(recent)
            print(f"[step {self.n_calls}] mean_reward={mean_reward:.1f} "
                  f"success_rate={success_rate:.1f}% (last {len(recent)} episodes)")

        return True


def make_env():
    env = gym.make("LunarLander-v3")
    env = Monitor(env, MONITOR_CSV)
    return env


def train(total_timesteps: int, seed: int = 42):
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(TB_LOG_DIR, exist_ok=True)

    env = DummyVecEnv([make_env])

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,          # slightly higher entropy bonus to encourage exploration
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=1,
        seed=seed,
        tensorboard_log=TB_LOG_DIR,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=MODEL_DIR,
        name_prefix="ppo_lunarlander_checkpoint",
    )
    success_callback = SuccessRateCallback(window=100, print_freq=10_000)

    print(f"Starting training for {total_timesteps} timesteps...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, success_callback],
        progress_bar=True,
    )

    final_path = os.path.join(MODEL_DIR, "ppo_lunarlander_final")
    model.save(final_path)
    print(f"Training complete. Final model saved to {final_path}.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=500_000,
                         help="Total training timesteps (default: 500,000)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(total_timesteps=args.timesteps, seed=args.seed)
