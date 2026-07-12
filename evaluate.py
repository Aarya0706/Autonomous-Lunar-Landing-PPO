"""
evaluate.py
Runs the trained PPO policy deterministically over N episodes and reports
mean/std reward plus a landing success rate breakdown (safe landing vs.
crash vs. flew off / timed out).

Author: Aarya Shirsath
"""

import argparse
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO

SUCCESS_THRESHOLD = 200
CRASH_THRESHOLD = -100  # rough heuristic: very negative terminal reward usually means a crash


def classify_outcome(total_reward: float) -> str:
    if total_reward >= SUCCESS_THRESHOLD:
        return "safe_landing"
    elif total_reward <= CRASH_THRESHOLD:
        return "crash"
    else:
        return "rough_landing_or_timeout"


def evaluate(model_path: str, episodes: int = 20, seed: int = 0):
    env = gym.make("LunarLander-v3")
    model = PPO.load(model_path)

    rewards = []
    outcomes = {"safe_landing": 0, "crash": 0, "rough_landing_or_timeout": 0}

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        total_reward = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        outcome = classify_outcome(total_reward)
        outcomes[outcome] += 1
        rewards.append(total_reward)
        print(f"Episode {ep + 1:>2}: reward={total_reward:7.2f}  outcome={outcome}")

    env.close()

    rewards = np.array(rewards)
    print("\n--- Summary ---")
    print(f"Episodes: {episodes}")
    print(f"Mean reward: {rewards.mean():.2f} +/- {rewards.std():.2f}")
    print(f"Best episode: {rewards.max():.2f}")
    print(f"Worst episode: {rewards.min():.2f}")
    for outcome, count in outcomes.items():
        print(f"  {outcome}: {count}/{episodes} ({100 * count / episodes:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/ppo_lunarlander_final.zip")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    evaluate(args.model, episodes=args.episodes, seed=args.seed)
