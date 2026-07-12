"""
plot_results.py
Parses the SB3 Monitor CSV log and plots the learning curve (raw episode
reward + rolling mean), plus a rolling landing-success-rate curve.

Author: Aarya Shirsath
"""

import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt

SUCCESS_THRESHOLD = 200


def plot(csv_path: str, out_path: str, window: int = 50):
    df = pd.read_csv(csv_path, skiprows=1)  # SB3 Monitor writes a comment header row
    df["rolling_reward"] = df["r"].rolling(window, min_periods=1).mean()
    df["is_success"] = (df["r"] >= SUCCESS_THRESHOLD).astype(int)
    df["rolling_success_rate"] = df["is_success"].rolling(window, min_periods=1).mean() * 100

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)

    axes[0].plot(df.index, df["r"], alpha=0.25, label="Episode reward")
    axes[0].plot(df.index, df["rolling_reward"], color="darkorange",
                 label=f"{window}-episode rolling mean")
    axes[0].axhline(SUCCESS_THRESHOLD, color="green", linestyle="--", alpha=0.6,
                     label="Solved threshold (200)")
    axes[0].set_ylabel("Reward")
    axes[0].set_title("PPO LunarLander-v3 — Training Reward")
    axes[0].legend()

    axes[1].plot(df.index, df["rolling_success_rate"], color="teal")
    axes[1].set_ylabel("Success rate (%)")
    axes[1].set_xlabel("Episode")
    axes[1].set_title(f"Rolling Landing Success Rate (window={window})")
    axes[1].set_ylim(0, 100)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="logs/training_monitor.csv")
    parser.add_argument("--out", type=str, default="plots/learning_curve.png")
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()
    plot(args.csv, args.out, window=args.window)
