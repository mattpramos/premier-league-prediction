"""Refresh data/raw/ with the latest current-season files, then rebuild.

Run this before predicting a new gameweek:
    python src/update_data.py && python src/build_dataset.py

Pulls from two public GitHub repos (no account needed):
  - olbauday/FPL-Core-Insights  (match stats, possession, xG, fixtures)
  - openfootball/england        (independent final scores for cross-checking)
"""
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
SEASON = "2026-2027"          # FPL-Core folder name
OF_SEASON = "2026-27"         # openfootball folder name
FPL = os.environ.get("FPL_CORE_BASE", "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/main")
OF = os.environ.get("OPENFOOTBALL_BASE", "https://raw.githubusercontent.com/openfootball/england/master")
COMPETITIONS = ["Premier League", "Champions League", "Europa League", "Conference League",
                "EFL Cup", "FA Cup", "Community Shield", "Uefa Super Cup"]


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:  # that gameweek/competition has no file yet
            return None
        raise
    except urllib.error.URLError as e:
        if isinstance(e.reason, FileNotFoundError):  # local file:// mirror
            return None
        raise


def url(*parts):
    return "/".join([FPL] + [urllib.parse.quote(p) for p in parts])


def main():
    os.makedirs(RAW, exist_ok=True)
    tmp = os.path.join(RAW, "_tmp.csv")
    for comp in COMPETITIONS:
        frames = []
        for gw in range(0, 39):  # GW0 holds one-off games like the Community Shield
            body = get(url("data", SEASON, "By Tournament", comp, f"GW{gw}", "matches.csv"))
            if body:
                open(tmp, "wb").write(body)
                frames.append(pd.read_csv(tmp))
        if not frames:
            continue
        df = pd.concat(frames).drop_duplicates("match_id")
        name = "premier_league" if comp == "Premier League" else "other_" + comp.lower().replace(" ", "_")
        df.to_csv(os.path.join(RAW, f"{SEASON}_{name}_matches.csv"), index=False)
        print(f"{comp}: {len(df)} matches")
    if os.path.exists(tmp):
        os.remove(tmp)

    teams = get(url("data", SEASON, "teams.csv"))
    open(os.path.join(RAW, f"{SEASON}_teams.csv"), "wb").write(teams)

    of = get(f"{OF}/{OF_SEASON}/1-premierleague.txt")
    if of:
        open(os.path.join(RAW, "openfootball", f"{OF_SEASON}-premierleague.txt"), "wb").write(of)
        print("openfootball scores updated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
