"""Checks how long a play must be to count as real listening.

Run from the project folder: python src/features/play_threshold.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INPUT_FILE = Path("data/interim/spotify_plays_with_day.csv")
FIGURE_FILE = Path("reports/figures/play_length.png")
THRESHOLD_SECONDS = 30


def plot_play_lengths(seconds):
    # Play lengths go from under 1 second to many minutes, so use a log scale.
    bins = np.logspace(np.log10(0.5), np.log10(1000), 45)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(seconds, bins=bins, color="steelblue")
    ax.axvline(THRESHOLD_SECONDS, color="black", linestyle="--")
    ax.text(THRESHOLD_SECONDS * 0.93, ax.get_ylim()[1] * 0.9, "30 seconds", ha="right")
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 30, 60, 180, 600])
    ax.set_xticklabels(["1 s", "5 s", "30 s", "1 min", "3 min", "10 min"])
    ax.set_xlabel("Length of play (log scale)")
    ax.set_ylabel("Number of plays")
    ax.set_title("Quick skips and real listening are two separate groups")
    fig.tight_layout()
    fig.savefig(FIGURE_FILE, dpi=150)


if __name__ == "__main__":
    plays = pd.read_csv(INPUT_FILE, low_memory=False)
    music = plays[~plays["is_podcast"]]
    seconds = music["ms_played"] / 1000
    plot_play_lengths(seconds)

    for limit in [5, 10, 20, 30, 60]:
        kept = seconds[seconds >= limit]
        print(f"{limit:>2} s: keeps {len(kept) / len(seconds):.1%} of plays, "
              f"{kept.sum() / seconds.sum():.1%} of listening time")
