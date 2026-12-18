"""Build the Premier League win/draw/loss modelling table.

Reads the raw per-season CSVs in data/raw/ (from the FPL-Core-Insights repo,
https://github.com/olbauday/FPL-Core-Insights) and writes:

  data/processed/matches_clean.csv     one row per PL match, team names, all match stats
  data/processed/model_table.csv       finished matches + pre-match features + target
  data/processed/upcoming_fixtures.csv unplayed fixtures + the same pre-match features

Every feature for a match uses ONLY matches that kicked off before it, so the
table is safe to train on without leaking the result.

Usage:  python src/build_dataset.py            (from the project folder)
"""
from __future__ import annotations

import glob
import os
import sys
from collections import defaultdict, deque

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from validate_scores import OF_DIR, parse as parse_openfootball  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
SEASONS = ["2024-2025", "2025-2026", "2026-2027"]

# ---- tunable guesses (see FEATURES.md) -------------------------------------
FORM_WINDOW = 5        # "recent form" = last 5 league matches
STRENGTH_WINDOW = 10   # attack/defence strength = last 10 league matches
H2H_WINDOW = 5         # last 5 meetings between the two clubs
ELO_K = 20
ELO_HOME_ADV = 60      # Elo points added to the home side when computing expectation
ELO_START = 1500
ELO_PROMOTED = 1420    # clubs with no PL history in the data start below average
ELO_SEASON_REGRESS = 0.2  # pull 20% back toward 1500 between seasons

# Per-team stats we roll. key -> (home column, away column)
STATS = {
    "goals": ("home_score", "away_score"),
    "xg": ("home_expected_goals_xg", "away_expected_goals_xg"),
    "shots": ("home_total_shots", "away_total_shots"),
    "sot": ("home_shots_on_target", "away_shots_on_target"),
    "big_chances": ("home_big_chances", "away_big_chances"),
    "possession": ("home_possession", "away_possession"),
    "box_touches": ("home_touches_in_opposition_box", "away_touches_in_opposition_box"),
    "pass_pct": ("home_accurate_passes_pct", "away_accurate_passes_pct"),
}


def load_team_names() -> dict[int, str]:
    names = {}
    for s in SEASONS:
        t = pd.read_csv(os.path.join(RAW, f"{s}_teams.csv"))
        names.update(dict(zip(t["code"], t["name"])))
    # make names consistent across seasons
    names = {k: {"Ipswich": "Ipswich Town"}.get(v, v) for k, v in names.items()}
    return names


def load_pl_matches(names: dict[int, str]) -> pd.DataFrame:
    frames = []
    for s in SEASONS:
        df = pd.read_csv(os.path.join(RAW, f"{s}_premier_league_matches.csv"))
        frames.append(df.copy().assign(season=s))
    df = pd.concat(frames, ignore_index=True).copy()
    df = df.drop_duplicates("match_id")
    df["kickoff_time"] = pd.to_datetime(df["kickoff_time"], utc=True, format="mixed")
    df["home_team_code"] = df["home_team"].astype(int)
    df["away_team_code"] = df["away_team"].astype(int)
    df["home_team"] = df["home_team_code"].map(names)
    df["away_team"] = df["away_team_code"].map(names)
    df["finished"] = df["finished"].astype(str).str.lower().eq("true")
    df = df.sort_values(["kickoff_time", "match_id"]).reset_index(drop=True)

    df = apply_score_corrections(df)
    fin = df["finished"]
    df["result"] = np.select(
        [df.home_score > df.away_score, df.home_score < df.away_score],
        ["H", "A"], default="D",
    )
    df.loc[~fin, "result"] = np.nan
    return df


def apply_score_corrections(df: pd.DataFrame) -> pd.DataFrame:
    """FPL-Core-Insights has a few stale final scores. Where the independent
    openfootball record disagrees, trust openfootball and log the change."""
    df["score_corrected"] = False
    log = []
    for f in sorted(os.listdir(OF_DIR)):
        season = f[:4] + "-20" + f[5:7]
        of = parse_openfootball(os.path.join(OF_DIR, f))
        for _, r in of.iterrows():
            idx = df.index[(df.season == season) & (df.home_team == r.home_team)
                           & (df.away_team == r.away_team) & df.finished]
            for i in idx:
                if (df.at[i, "home_score"], df.at[i, "away_score"]) != (r.of_home, r.of_away):
                    log.append({"season": season, "home_team": r.home_team, "away_team": r.away_team,
                                "fplcore_score": f"{df.at[i, 'home_score']:.0f}-{df.at[i, 'away_score']:.0f}",
                                "openfootball_score": f"{r.of_home}-{r.of_away}"})
                    df.at[i, "home_score"], df.at[i, "away_score"] = r.of_home, r.of_away
                    df.at[i, "score_corrected"] = True
    # the rest of those rows' match stats came from the same stale snapshot
    # (e.g. 8 total shots in a 4-1 win), so blank them rather than trust them
    keep = {"home_team", "away_team", "home_score", "away_score", "home_team_code",
            "away_team_code", "home_team_elo", "away_team_elo"}
    stat_cols = [c for c in df.columns if c.startswith(("home_", "away_")) and c not in keep]
    df.loc[df.score_corrected, stat_cols] = np.nan
    pd.DataFrame(log).to_csv(os.path.join(OUT, "score_corrections.csv"), index=False)
    print(f"score corrections applied: {len(log)}")
    return df


def load_all_kickoffs() -> dict[int, list]:
    """Kick-off times per team across every competition (for rest days)."""
    times = defaultdict(list)
    for f in glob.glob(os.path.join(RAW, "*_matches.csv")):
        d = pd.read_csv(f, usecols=["kickoff_time", "home_team", "away_team"])
        d = d.dropna()
        d["kickoff_time"] = pd.to_datetime(d["kickoff_time"], utc=True, format="mixed")
        for _, r in d.iterrows():
            times[int(r.home_team)].append(r.kickoff_time)
            times[int(r.away_team)].append(r.kickoff_time)
    return {k: sorted(set(v)) for k, v in times.items()}


def rest_days(times: list, ko) -> float:
    prev = [t for t in times if t < ko]
    return (ko - prev[-1]).total_seconds() / 86400 if prev else np.nan


def mean_or_nan(vals):
    vals = [v for v in vals if v is not None and not pd.isna(v)]
    return float(np.mean(vals)) if vals else np.nan


def build_features(df: pd.DataFrame, kickoffs: dict[int, list]) -> pd.DataFrame:
    history = defaultdict(list)          # team -> list of per-match dicts (all venues)
    venue_hist = defaultdict(list)       # (team, 'home'/'away', season) -> list of dicts
    h2h = defaultdict(lambda: deque(maxlen=H2H_WINDOW))  # frozenset(teams) -> results
    season_pts = defaultdict(lambda: [0, 0])             # (team, season) -> [pts, games]
    elo = {}
    last_season = None
    rows = []

    for _, m in df.iterrows():
        s = m.season
        if s != last_season and last_season is not None:
            elo = {t: ELO_START + (1 - ELO_SEASON_REGRESS) * (r - ELO_START) for t, r in elo.items()}
        last_season = s

        for t in (m.home_team, m.away_team):
            if t not in elo:  # first season: everyone level; later newcomers = promoted
                elo[t] = ELO_START if s == SEASONS[0] else ELO_PROMOTED
        feat = {"match_id": m.match_id}
        for side, team, opp in (("home", m.home_team, m.away_team), ("away", m.away_team, m.home_team)):
            past = history[team]
            last_f = past[-FORM_WINDOW:]
            last_s = past[-STRENGTH_WINDOW:]
            feat[f"{side}_matches_in_data"] = len(past)
            feat[f"{side}_form_ppg"] = mean_or_nan([p["pts"] for p in last_f])
            for k in STATS:
                feat[f"{side}_form_{k}_for"] = mean_or_nan([p[f"{k}_for"] for p in last_f])
                if k not in ("possession", "pass_pct"):
                    feat[f"{side}_form_{k}_against"] = mean_or_nan([p[f"{k}_against"] for p in last_f])
            feat[f"{side}_clean_sheet_rate"] = mean_or_nan([p["goals_against"] == 0 for p in last_s])
            feat[f"{side}_attack_xg_l10"] = mean_or_nan([p["xg_for"] for p in last_s])
            feat[f"{side}_defence_xga_l10"] = mean_or_nan([p["xg_against"] for p in last_s])
            feat[f"{side}_goals_minus_xg_l10"] = mean_or_nan([p["goals_for"] - p["xg_for"] for p in last_s])
            v = venue_hist[(team, side, s)]
            feat[f"{side}_venue_gf_avg"] = mean_or_nan([p["goals_for"] for p in v])
            feat[f"{side}_venue_ga_avg"] = mean_or_nan([p["goals_against"] for p in v])
            feat[f"{side}_venue_ppg"] = mean_or_nan([p["pts"] for p in v])
            pts, gp = season_pts[(team, s)]
            feat[f"{side}_season_ppg"] = pts / gp if gp else np.nan
            feat[f"{side}_elo"] = elo[team]
            code = m.home_team_code if side == "home" else m.away_team_code
            feat[f"{side}_rest_days"] = rest_days(kickoffs.get(int(code), []), m.kickoff_time)

        meetings = list(h2h[frozenset((m.home_team, m.away_team))])
        feat["h2h_matches"] = len(meetings)
        feat["h2h_home_team_ppg"] = mean_or_nan([3 if w == m.home_team else (1 if w == "D" else 0) for w, _ in meetings])
        feat["h2h_home_team_goal_diff"] = mean_or_nan([gd.get(m.home_team, 0) for _, gd in meetings])

        # differences: what most models actually need
        feat["elo_diff"] = feat["home_elo"] + ELO_HOME_ADV - feat["away_elo"]
        feat["elo_home_win_prob"] = 1 / (1 + 10 ** (-feat["elo_diff"] / 400))
        for k in ("form_ppg", "attack_xg_l10", "defence_xga_l10", "season_ppg", "rest_days", "form_possession_for"):
            feat[f"diff_{k}"] = feat[f"home_{k}"] - feat[f"away_{k}"]
        rows.append(feat)

        if not m.finished:
            continue
        # ---- update state with this result (after features were taken) ----
        hs, as_ = m.home_score, m.away_score
        for side, team, opp_side in (("home", m.home_team, "away"), ("away", m.away_team, "home")):
            gf, ga = (hs, as_) if side == "home" else (as_, hs)
            rec = {"pts": 3 if gf > ga else (1 if gf == ga else 0)}
            for k, (hc, ac) in STATS.items():
                mine, theirs = (m[hc], m[ac]) if side == "home" else (m[ac], m[hc])
                rec[f"{k}_for"], rec[f"{k}_against"] = mine, theirs
            history[team].append(rec)
            venue_hist[(team, side, m.season)].append(rec)
            season_pts[(team, m.season)][0] += rec["pts"]
            season_pts[(team, m.season)][1] += 1
        winner = m.home_team if hs > as_ else (m.away_team if as_ > hs else "D")
        h2h[frozenset((m.home_team, m.away_team))].append(
            (winner, {m.home_team: hs - as_, m.away_team: as_ - hs}))
        rh, ra = elo[m.home_team], elo[m.away_team]
        exp_h = 1 / (1 + 10 ** (-(rh + ELO_HOME_ADV - ra) / 400))
        score_h = 1 if hs > as_ else (0.5 if hs == as_ else 0)
        margin = np.log1p(abs(hs - as_)) + 1  # bigger wins move ratings a bit more
        elo[m.home_team] = rh + ELO_K * margin * (score_h - exp_h)
        elo[m.away_team] = ra - ELO_K * margin * (score_h - exp_h)

    return pd.DataFrame(rows)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    names = load_team_names()
    df = load_pl_matches(names)
    assert df.home_team.notna().all() and df.away_team.notna().all(), "unmapped team code"
    feats = build_features(df, load_all_kickoffs())

    stat_cols = [c for c in df.columns if c.startswith(("home_", "away_")) and c not in ("home_team", "away_team")]
    clean = df[["season", "gameweek", "kickoff_time", "match_id", "home_team", "away_team",
                "finished", "result", "score_corrected"] + stat_cols].rename(
        columns={"home_team_elo": "home_clubelo_source", "away_team_elo": "away_clubelo_source"})
    clean.to_csv(os.path.join(OUT, "matches_clean.csv"), index=False)

    base = df[["season", "gameweek", "kickoff_time", "match_id", "home_team", "away_team",
               "finished", "home_score", "away_score", "result"]]
    table = base.merge(feats, on="match_id")
    table[table.finished].drop(columns="finished").to_csv(os.path.join(OUT, "model_table.csv"), index=False)
    up = table[~table.finished].drop(columns=["finished", "home_score", "away_score", "result"])
    up.to_csv(os.path.join(OUT, "upcoming_fixtures.csv"), index=False)

    print(f"matches: {len(df)}  finished: {df.finished.sum()}  upcoming: {len(up)}")
    print(table[table.finished].result.value_counts(normalize=True).round(3).to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
