"""
Download Premier League betting odds from football-data.co.uk.

Keeps the market-average pre-match odds (AvgH/AvgD/AvgA). football-data collects these
on the Friday (or Tuesday for midweek games) before kick-off, so they are information
you would genuinely have before the match.

    python src/fetch_odds.py      # needs internet; writes data/raw/football_data_odds.csv

Upcoming fixtures come from football-data's fixtures.csv, which usually lists the
next round of Premier League games a few days before they are played.
"""
import io
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "raw" / "football_data_odds.csv"
SEASONS = ["2425", "2526", "2627"]
COLS = ["Date", "HomeTeam", "AwayTeam", "FTR", "AvgH", "AvgD", "AvgA"]


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return pd.read_csv(io.StringIO(r.read().decode("utf-8-sig")))


def main():
    frames = [get(f"https://www.football-data.co.uk/mmz4281/{s}/E0.csv")[COLS] for s in SEASONS]
    fixtures = get("https://www.football-data.co.uk/fixtures.csv")
    fixtures = fixtures[fixtures.Div == "E0"].assign(FTR="")
    frames.append(fixtures[COLS])
    odds = pd.concat(frames, ignore_index=True).dropna(subset=["HomeTeam"])
    odds.to_csv(OUT, index=False)
    print(f"Saved {len(odds)} rows ({len(fixtures)} upcoming) to {OUT}")


if __name__ == "__main__":
    main()
