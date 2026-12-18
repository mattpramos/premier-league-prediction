"""
Injury / suspension features from Fantasy Premier League player status.

FPL-Core-Insights saves a snapshot of every player's FPL status after each gameweek,
including `chance_of_playing_next_round` (0-100, blank = fully fit) and `now_cost`
(price, a decent proxy for how important a player is).

For a match in gameweek N we use the snapshot from gameweek N-1, so we only use
injury news that was public before the match.

Features per team (per gameweek):
  missing_value_share  share of the team's 15 most expensive players' value that is
                       doubtful (chance_of_playing_next_round < 75)
  missing_top15        how many of those 15 players are doubtful

Usage (needs a clone of https://github.com/olbauday/FPL-Core-Insights):
    python src/build_availability.py /path/to/FPL-Core-Insights
Writes data/raw/player_availability.csv (compact extract) and
data/processed/availability_features.csv.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
SEASONS = ["2024-2025", "2025-2026", "2026-2027"]
DOUBTFUL_BELOW = 75   # guess: FPL shows 75% for "minor doubt"; below that is a real doubt
TOP_N = 15
KEEP = ["season", "gw", "id", "team_code", "status", "chance_of_playing_next_round", "now_cost"]


def extract(clone: Path) -> pd.DataFrame:
    frames = []
    for s in SEASONS:
        base = clone / "data" / s
        if (base / "playerstats" / "playerstats.csv").exists():   # 2024-25 layout: one file
            stats = pd.read_csv(base / "playerstats" / "playerstats.csv")
            players = pd.read_csv(base / "players" / "players.csv")
            stats = stats.merge(players[["player_id", "team_code"]], left_on="id", right_on="player_id")
            frames.append(stats.assign(season=s)[KEEP])
            continue
        for gw_dir in sorted((base / "By Gameweek").glob("GW*")):  # later layout: per gameweek
            f, p = gw_dir / "playerstats.csv", gw_dir / "players.csv"
            if not f.exists() or not p.exists():
                continue
            stats = pd.read_csv(f)
            if stats.empty:
                continue
            players = pd.read_csv(p)
            stats = stats.merge(players[["player_id", "team_code"]], left_on="id", right_on="player_id")
            frames.append(stats.assign(season=s)[KEEP])
    return pd.concat(frames, ignore_index=True)


def team_features(raw: pd.DataFrame) -> pd.DataFrame:
    # FPL status: a = available, d = doubtful, i = injured, s = suspended,
    # u = left the club / on loan, n = not available (e.g. loanee). Drop u and n from the squad.
    raw = raw[~raw.status.isin(["u", "n"])].copy()
    # Data quirk: in 2025-26 GW2-10 many fit ('a') players have chance 0 instead of blank,
    # so we trust the status first and only use the % to grade 'd' players.
    raw["doubtful"] = raw.status.isin(["i", "s"]) | (
        (raw.status == "d") & (raw.chance_of_playing_next_round.fillna(100) < DOUBTFUL_BELOW))
    rows = []
    for (season, gw, team), g in raw.groupby(["season", "gw", "team_code"]):
        top = g.nlargest(TOP_N, "now_cost")
        rows.append({
            "season": season,
            "gameweek": gw + 1,            # snapshot after GW N describes availability for GW N+1
            "team_code": team,
            "missing_value_share": top.loc[top.doubtful, "now_cost"].sum() / top.now_cost.sum(),
            "missing_top15": int(top.doubtful.sum()),
        })
    return pd.DataFrame(rows)


def main():
    clone = Path(sys.argv[1])
    raw = extract(clone)
    raw.to_csv(RAW / "player_availability.csv", index=False)
    feats = team_features(raw)
    feats.to_csv(OUT / "availability_features.csv", index=False)
    print(f"{len(raw)} player snapshots -> {len(feats)} team-gameweek rows")


if __name__ == "__main__":
    main()
