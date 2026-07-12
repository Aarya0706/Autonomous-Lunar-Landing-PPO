"""
record_video.py
Records evaluation flights of the trained agent to .mp4 files using
Gymnasium's RecordVideo wrapper.

Author: Aarya Shirsath
"""

import argparse
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO


def record(model_path: str, episodes: int, out_dir: str):
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=out_dir,
        episode_trigger=lambda ep_id: True,
        name_prefix="lunarlander-ppo",
    )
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
        print(f"Recorded episode {ep + 1}: reward={total_reward:.2f}")

    env.close()
    print(f"Videos saved to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/ppo_lunarlander_final.zip")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--out", type=str, default="videos")
    args = parser.parse_args()
    record(args.model, episodes=args.episodes, out_dir=args.out)
