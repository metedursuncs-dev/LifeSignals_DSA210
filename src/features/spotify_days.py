"""Puts every Spotify play on the day it belongs to.

Run from the project folder: python src/features/spotify_days.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

INPUT_FILE = Path("data/interim/spotify_plays.csv")
OUTPUT_FILE = Path("data/interim/spotify_plays_with_day.csv")
FIGURE_FILE = Path("reports/figures/plays_by_hour.png")

# A study night that ends at 02:00 or 03:00 belongs to the previous day.
# 05:00 is used because it is in the quietest part of the night.
DAY_START_HOUR = 5


def add_day(plays):
    plays = plays.copy()
    # ts is the moment the play ended, in UTC.
    utc_time = pd.to_datetime(plays["ts"], utc=True)
    plays["local_time"] = utc_time.dt.tz_convert("Europe/Istanbul")
    plays["hour"] = plays["local_time"].dt.hour

    shifted_time = plays["local_time"] - pd.Timedelta(hours=DAY_START_HOUR)
    plays["day"] = shifted_time.dt.date
    return plays


def plot_hours(plays):
    counts = plays["hour"].value_counts().reindex(range(24), fill_value=0)
    share = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(share.index, share.values, color="steelblue")
    ax.axvline(DAY_START_HOUR - 0.5, color="black", linestyle="--")
    ax.text(DAY_START_HOUR - 0.3, share.max() * 0.95, "new day starts (05:00)")
    ax.set_xticks(range(24))
    ax.set_xlabel("Hour of day (Istanbul)")
    ax.set_ylabel("Share of plays (%)")
    ax.set_title("When do I listen to music?")
    fig.tight_layout()
    FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_FILE, dpi=150)


if __name__ == "__main__":
    plays = pd.read_csv(INPUT_FILE, low_memory=False)
    plays = add_day(plays)
    plays.to_csv(OUTPUT_FILE, index=False)
    plot_hours(plays)

    calendar_day = plays["local_time"].dt.date
    print("Plays by hour:")
    print(plays["hour"].value_counts().sort_index().to_string())
    print("Plays moved to the previous day:", (plays["day"] != calendar_day).sum())
    print("Days with listening:", plays["day"].nunique())
