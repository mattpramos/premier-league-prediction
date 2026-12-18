"""Cross-check every final score against an independent source (openfootball).

FPL-Core-Insights and openfootball (https://github.com/openfootball/england) are
maintained separately, so agreement between them is a good accuracy check.
Prints any match where the two sources disagree.

Usage:  python src/validate_scores.py
"""
import os
import re
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OF_DIR = os.path.join(ROOT, "data", "raw", "openfootball")
CLEAN = os.path.join(ROOT, "data", "processed", "matches_clean.csv")

# openfootball name (after dropping "FC"/"AFC") -> name used in this project
NAME_MAP = {
    "Bournemouth": "Bournemouth", "Brighton & Hove Albion": "Brighton", "Ipswich Town": "Ipswich Town",
    "Leicester City": "Leicester", "Manchester City": "Man City", "Manchester United": "Man Utd",
    "Newcastle United": "Newcastle", "Nottingham Forest": "Nott'm Forest",
    "Tottenham Hotspur": "Spurs", "West Ham United": "West Ham", "Wolverhampton Wanderers": "Wolves",
    "Leeds United": "Leeds", "Coventry City": "Coventry City", "Hull City": "Hull City",
}


def norm(name):
    name = re.sub(r"^AFC\s+|\s+A?FC$", "", name.strip())
    return NAME_MAP.get(name, name)


LINE = re.compile(r"^\s*(?:\d{1,2}:\d{2}\s+)?([A-Z][^\d(]*?)\s+v\s+([A-Z][^\d(]*?)\s+(\d+)-(\d+)")


def parse(path):
    rows = []
    for line in open(path, encoding="utf-8"):
        m = LINE.match(line)
        if m:
            h, a = m.group(1), m.group(2)
            rows.append((norm(h), norm(a), int(m.group(3)), int(m.group(4))))
    return pd.DataFrame(rows, columns=["home_team", "away_team", "of_home", "of_away"])


def main():
    clean = pd.read_csv(CLEAN)
    clean = clean[clean.finished]
    bad, checked, missing = [], 0, 0
    for f in sorted(os.listdir(OF_DIR)):
        season = f[:4] + "-20" + f[5:7]  # 2024-25 -> 2024-2025
        of = parse(os.path.join(OF_DIR, f))
        ours = clean[clean.season == season].merge(of, on=["home_team", "away_team"], how="left")
        missing += ours.of_home.isna().sum()
        ours = ours.dropna(subset=["of_home"])
        checked += len(ours)
        diff = ours[(ours.home_score != ours.of_home) | (ours.away_score != ours.of_away)]
        bad.append(diff[["season", "kickoff_time", "home_team", "away_team",
                         "home_score", "away_score", "of_home", "of_away"]])
    bad = pd.concat(bad)
    print(f"checked {checked} finished matches, {missing} not found in openfootball, {len(bad)} disagree")
    if len(bad):
        print(bad.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
