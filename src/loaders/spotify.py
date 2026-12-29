"""Reads the Spotify listening history into one table.

The extended history has the most detail. The account data export only has
time, track, artist and duration, so it is used only for the months after
the extended history ends.

Run from the project folder: python src/loaders/spotify.py
"""
from pathlib import Path

import pandas as pd

EXTENDED_FOLDER = Path("data/raw/spotify")
ACCOUNT_FOLDER = Path("data/raw/spotify_account")
OUTPUT_FILE = Path("data/interim/spotify_plays.csv")

# Only these columns are kept, so personal fields like ip_addr never get in.
COLUMNS = [
    "ts",
    "ms_played",
    "master_metadata_track_name",
    "master_metadata_album_artist_name",
    "skipped",
    "shuffle",
    "reason_start",
    "reason_end",
    "platform",
]


def load_extended(folder=EXTENDED_FOLDER):
    files = sorted(folder.glob("Streaming_History_Audio_*.json"))
    if len(files) == 0:
        raise FileNotFoundError(f"No Spotify files found in {folder}")

    tables = []
    for file in files:
        table = pd.read_json(file)
        tables.append(table[COLUMNS])

    plays = pd.concat(tables, ignore_index=True)

    # Spotify sometimes logs the same (under 1 second) play more than once.
    plays = plays.drop_duplicates()

    plays = plays.rename(columns={
        "master_metadata_track_name": "track",
        "master_metadata_album_artist_name": "artist",
    })
    # Podcast episodes have no track name.
    plays["is_podcast"] = plays["track"].isna()

    plays["source"] = "extended"
    return plays


def load_account(folder=ACCOUNT_FOLDER):
    tables = []

    for file in sorted(folder.glob("StreamingHistory_music_*.json")):
        table = pd.read_json(file)
        table = table.rename(columns={"trackName": "track", "artistName": "artist"})
        table["is_podcast"] = False
        tables.append(table)

    for file in sorted(folder.glob("StreamingHistory_podcast_*.json")):
        table = pd.read_json(file)
        table["is_podcast"] = True
        tables.append(table)

    if len(tables) == 0:
        return None

    plays = pd.concat(tables, ignore_index=True)
    plays = plays.rename(columns={"msPlayed": "ms_played"})
    # endTime is also UTC but has no seconds: "2026-11-05 14:32"
    plays["ts"] = plays["endTime"].str.replace(" ", "T") + ":00Z"
    plays["source"] = "account"
    return plays[["ts", "ms_played", "track", "artist", "is_podcast", "source"]]


def load_spotify():
    plays = load_extended()
    account = load_account()

    if account is not None:
        last_time = plays["ts"].max()
        new_plays = account[account["ts"] > last_time]
        if len(new_plays) > 0:
            plays = pd.concat([plays, new_plays], ignore_index=True)

    return plays.sort_values("ts").reset_index(drop=True)


if __name__ == "__main__":
    plays = load_spotify()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    plays.to_csv(OUTPUT_FILE, index=False)
    print("Plays:", len(plays))
    print("Podcasts:", plays["is_podcast"].sum())
    print(plays["source"].value_counts().to_string())
    print("Columns:", list(plays.columns))
    print("From", plays["ts"].min(), "to", plays["ts"].max())
