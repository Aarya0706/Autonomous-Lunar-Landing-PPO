"""
watch.py
Renders the trained agent in a live window so you can watch it fly and land.

Author: Aarya Shirsath
"""

import argparse
import gymnasium as gym
from stable_baselines3 import PPO


def watch(model_path: str, episodes: int = 5):
    env = gym.make("LunarLander-v3", render_mode="human")
    model = PPO.load(model_path)

    for ep in range(episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        print(f"Episode {ep + 1}: total_reward={total_reward:.2f}")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/ppo_lunarlander_final.zip")
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()
    watch(args.model, episodes=args.episodes)
