"""Turns the list of plays into one row per day.

Run from the project folder: python src/features/daily_table.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

PLAYS_FILE = Path("data/interim/spotify_plays_with_day.csv")
CALENDAR_FILE = Path("data/academic_calendar.csv")
EXAMS_FILE = Path("data/exam_dates.csv")
OUTPUT_FILE = Path("data/processed/daily_features.csv")

REAL_PLAY_MS = 30_000
LAST_NIGHT_HOUR = 5
FIRST_SONGS = 20
STUDY_DAYS = 3


def repeats_in_first_songs(tracks):
    """More songs means more chances to repeat one, so to compare days
    fairly look only at the first 20 songs of each day."""
    if len(tracks) < FIRST_SONGS:
        return np.nan
    return 1 - tracks.iloc[:FIRST_SONGS].nunique() / FIRST_SONGS


def make_daily_features(plays):
    plays = plays.copy()
    plays["day"] = pd.to_datetime(plays["day"])

    # The first and last days are incomplete, so leave them out.
    first_day = plays["day"].min() + pd.Timedelta(days=1)
    last_day = plays["day"].max() - pd.Timedelta(days=1)
    all_days = pd.date_range(first_day, last_day, name="day")

    music = plays[~plays["is_podcast"]].copy()
    podcasts = plays[plays["is_podcast"]]
    music["minutes"] = music["ms_played"] / 60_000
    music["is_short"] = music["ms_played"] < REAL_PLAY_MS
    listened = music[~music["is_short"]]
    at_night = music[music["hour"] < LAST_NIGHT_HOUR]

    daily = pd.DataFrame(index=all_days)
    daily["music_minutes"] = music.groupby("day")["minutes"].sum()
    daily["night_minutes"] = at_night.groupby("day")["minutes"].sum()
    daily["podcast_minutes"] = podcasts.groupby("day")["ms_played"].sum() / 60_000
    daily["songs"] = listened.groupby("day").size()
    # No plays on a day means zero listening, not missing data.
    daily = daily.fillna(0)

    # These have no meaning on a day without music, so they stay empty.
    daily["short_play_share"] = music.groupby("day")["is_short"].mean()
    different_songs = listened.groupby("day")["track"].nunique()
    daily["repeat_share"] = 1 - different_songs / daily["songs"].replace(0, np.nan)
    daily["repeat_share_first20"] = listened.groupby("day")["track"].apply(repeats_in_first_songs)
    return daily.reset_index()


def add_calendar(daily, calendar):
    daily["phase"] = None
    daily["term"] = None
    for _, row in calendar.iterrows():
        inside = daily["day"].between(row["start"], row["end"])
        daily.loc[inside, "phase"] = row["phase"]
        daily.loc[inside, "term"] = row["term"]
    return daily


def mark_midterms(daily, exams):
    """The day of a midterm and the three days before it. Only class days are
    changed, so finals and breaks stay as they are in the calendar."""
    for date in exams.loc[exams["exam"] == "midterm", "date"]:
        near = daily["day"].between(date - pd.Timedelta(days=STUDY_DAYS), date)
        daily.loc[near & (daily["phase"] == "classes"), "phase"] = "midterms"
    return daily


if __name__ == "__main__":
    plays = pd.read_csv(PLAYS_FILE, low_memory=False)
    calendar = pd.read_csv(CALENDAR_FILE, parse_dates=["start", "end"])
    exams = pd.read_csv(EXAMS_FILE, parse_dates=["date"])
    daily = add_calendar(make_daily_features(plays), calendar)
    daily = mark_midterms(daily, exams)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    daily.round(3).to_csv(OUTPUT_FILE, index=False)
    print("Days:", len(daily), "| days without music:", (daily["music_minutes"] == 0).sum())
    print(daily["phase"].value_counts(dropna=False).to_string())
