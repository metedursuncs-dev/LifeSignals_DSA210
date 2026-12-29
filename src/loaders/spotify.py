"""Reads the Spotify extended streaming history into one table.

Run from the project folder: python src/loaders/spotify.py
"""
from pathlib import Path

import pandas as pd

RAW_FOLDER = Path("data/raw/spotify")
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


def load_spotify(folder=RAW_FOLDER):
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

    return plays.sort_values("ts").reset_index(drop=True)


if __name__ == "__main__":
    plays = load_spotify()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    plays.to_csv(OUTPUT_FILE, index=False)
    print("Plays:", len(plays))
    print("Podcasts:", plays["is_podcast"].sum())
    print("Columns:", list(plays.columns))
    print("From", plays["ts"].min(), "to", plays["ts"].max())
