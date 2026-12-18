"""
Feature helpers shared by train_models.py and experiments.py:
a re-tunable Elo rating, injury/suspension features and the compact feature list.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"

# Chosen by experiments.py (time-series CV on 2024-25 + 2025-26 only)
ELO_PARAMS = dict(k=15, home_adv=40, regress=0.1, seed="flat")


# ---------------------------------------------------------------- Elo variants
def compute_elo(matches, k=20, home_adv=60, regress=0.2, seed="flat", promoted_gap=80):
    """Run Elo through every finished match in time order.
    seed='flat'    : everyone starts at 1500 in Aug 2024 (current version)
    seed='clubelo' : start from ClubElo's rating before the first match (re-centred on 1500),
                     so 2024-25 doesn't need a warm-up period.
    Returns pre-match ratings per match_id and the ratings after the last finished match."""
    elo, pre, last_season = {}, {}, None
    first = matches.season.iloc[0]
    centre = matches[matches.season == first].home_clubelo_source.mean()
    for m in matches.itertuples():
        if last_season is not None and m.season != last_season:
            mean = np.mean(list(elo.values()))
            elo = {t: mean + (1 - regress) * (r - mean) for t, r in elo.items()}
        last_season = m.season
        for team, src in ((m.home_team, m.home_clubelo_source), (m.away_team, m.away_clubelo_source)):
            if team in elo:
                continue
            if seed == "clubelo" and not np.isnan(src):
                elo[team] = 1500 + (src - centre)
            elif m.season == first and seed == "flat":
                elo[team] = 1500
            else:  # promoted club with no rating: start below the current league average
                elo[team] = np.mean(list(elo.values()) or [1500]) - promoted_gap
        rh, ra = elo[m.home_team], elo[m.away_team]
        pre[m.match_id] = (rh, ra)
        if not m.finished:
            continue
        exp_h = 1 / (1 + 10 ** (-(rh + home_adv - ra) / 400))
        score_h = 1.0 if m.home_score > m.away_score else 0.5 if m.home_score == m.away_score else 0.0
        margin = np.log1p(abs(m.home_score - m.away_score)) + 1
        elo[m.home_team] = rh + k * margin * (score_h - exp_h)
        elo[m.away_team] = ra - k * margin * (score_h - exp_h)
    return pre, elo


def add_elo(df, pre, current, home_adv):
    df = df.copy()
    ratings = [pre.get(mid, (current.get(h), current.get(a)))
               for mid, h, a in zip(df.match_id, df.home_team, df.away_team)]
    df["home_elo"], df["away_elo"] = zip(*ratings)
    df["elo_diff"] = df.home_elo + home_adv - df.away_elo
    df["elo_home_win_prob"] = 1 / (1 + 10 ** (-df.elo_diff / 400))
    return df


# ---------------------------------------------------------------- extra features
def add_availability(df):
    """Join injury/suspension features (see build_availability.py) for both teams."""
    av = pd.read_csv(DATA / "availability_features.csv")
    names = {}
    for s in ["2024-2025", "2025-2026", "2026-2027"]:
        t = pd.read_csv(ROOT / "data" / "raw" / f"{s}_teams.csv")
        names.update(dict(zip(t.code, t.name)))
    av["team"] = av.team_code.map(names).replace({"Ipswich": "Ipswich Town"})
    av = av.drop(columns="team_code")
    season_max = av.groupby("season").gameweek.max()
    latest = av.sort_values("gameweek").groupby(["season", "team"]).tail(1)  # for far-future fixtures
    out = df.copy()
    out["gw_int"] = out.gameweek.astype(int)
    for side in ("home", "away"):
        a = av.rename(columns={"team": f"{side}_team", "gameweek": "gw_int",
                               "missing_value_share": f"{side}_missing_value_share",
                               "missing_top15": f"{side}_missing_top15"})
        out = out.merge(a, on=["season", f"{side}_team", "gw_int"], how="left")
        l = latest.rename(columns={"team": f"{side}_team"}).drop(columns="gameweek")
        for c in ("missing_value_share", "missing_top15"):
            fill = out[["season", f"{side}_team"]].merge(l, on=["season", f"{side}_team"], how="left")[c]
            out[f"{side}_{c}"] = out[f"{side}_{c}"].fillna(fill.where(out.gw_int > out.season.map(season_max)))
    out["diff_missing_value_share"] = out.home_missing_value_share - out.away_missing_value_share
    return out.drop(columns="gw_int")


def add_closeness(df):
    """Draws happen most when teams are evenly matched. Trees can work this out,
    but a linear model needs it spelled out."""
    df = df.copy()
    df["abs_elo_diff"] = df.elo_diff.abs()
    return df


# football-data.co.uk team names -> names used in this project
ODDS_NAMES = {"Man United": "Man Utd", "Tottenham": "Spurs", "Coventry": "Coventry City",
              "Hull": "Hull City", "Ipswich": "Ipswich Town"}


def season_of(date):
    return f"{date.year}-{date.year + 1}" if date.month >= 7 else f"{date.year - 1}-{date.year}"


def add_odds(df):
    """Bookmaker probabilities from market-average odds (see fetch_odds.py).
    1/odds gives each outcome's implied probability; those add up to a bit more than 1
    (the bookmaker's margin), so we divide by the total to make them sum to 1."""
    o = pd.read_csv(ROOT / "data" / "raw" / "football_data_odds.csv")
    o["date"] = pd.to_datetime(o.Date, dayfirst=True)
    o["season"] = o.date.map(season_of)
    o["home_team"] = o.HomeTeam.replace(ODDS_NAMES)
    o["away_team"] = o.AwayTeam.replace(ODDS_NAMES)
    inv = 1 / o[["AvgH", "AvgD", "AvgA"]].values
    o[["mkt_p_home", "mkt_p_draw", "mkt_p_away"]] = inv / inv.sum(axis=1, keepdims=True)
    o = o.drop_duplicates(["season", "home_team", "away_team"], keep="last")
    keep = ["season", "home_team", "away_team", "mkt_p_home", "mkt_p_draw", "mkt_p_away", "FTR"]
    out = df.merge(o[keep].rename(columns={"FTR": "odds_result"}), how="left",
                   on=["season", "home_team", "away_team"])
    out["mkt_home_minus_away"] = out.mkt_p_home - out.mkt_p_away
    return out


COMPACT = ["elo_diff", "abs_elo_diff", "diff_form_ppg", "diff_attack_xg_l10", "diff_defence_xga_l10",
           "diff_season_ppg", "diff_rest_days", "diff_form_possession_for", "home_venue_ppg",
           "away_venue_ppg", "h2h_home_team_ppg", "home_goals_minus_xg_l10", "away_goals_minus_xg_l10",
           "diff_missing_value_share"]


def add_all(df, clean):
    """Recompute Elo with the tuned settings, then add injuries and closeness."""
    pre, cur = compute_elo(clean, **ELO_PARAMS)
    return add_closeness(add_availability(add_elo(df, pre, cur, ELO_PARAMS["home_adv"])))
