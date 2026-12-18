"""
Try ideas for improving the model and keep only the ones that actually help.

Rule: every decision is made with time-series cross-validation on the training
seasons (2024-25, 2025-26). The 2026-27 test season is only reported, never used to
choose, so the final test score stays honest.

    python src/experiments.py      # writes results/experiments.csv
"""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from extra_features import COMPACT, add_availability, add_closeness, add_elo, add_odds, compute_elo

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS = ROOT / "data" / "processed", ROOT / "results"
TEST_SEASON, SEED = "2026-2027", 42
CLASSES = np.array(["A", "D", "H"])
CV = TimeSeriesSplit(5)
NOT_FEATURES = {"season", "gameweek", "kickoff_time", "match_id", "home_team", "away_team",
                "home_score", "away_score", "result", "home_matches_in_data", "away_matches_in_data"}


# ---------------------------------------------------------------- models
def models():
    imp = lambda: SimpleImputer(strategy="median", add_indicator=True)
    # hyper-parameters = the ones train_models.py's grid search picked
    return {
        "LR": make_pipeline(imp(), StandardScaler(), LogisticRegression(C=0.003, max_iter=5000)),
        "RF": make_pipeline(imp(), RandomForestClassifier(500, min_samples_leaf=10, max_features="sqrt",
                                                          random_state=SEED, n_jobs=-1)),
        "GB": make_pipeline(imp(), HistGradientBoostingClassifier(
            learning_rate=0.02, max_iter=100, max_depth=2, min_samples_leaf=30, random_state=SEED)),
    }


def fit_predict(name, X_tr, y_tr, X_te):
    if name == "Ensemble":   # average the three models' probabilities
        return np.mean([fit_predict(n, X_tr, y_tr, X_te) for n in ("LR", "RF", "GB")], axis=0)
    return clone(models()[name]).fit(X_tr, y_tr).predict_proba(X_te)


def cv_probs(name, X, y):
    """Out-of-fold probabilities from time-series CV (each fold trains only on the past)."""
    probs, idx = [], []
    for tr, te in CV.split(X):
        probs.append(fit_predict(name, X.iloc[tr], y.iloc[tr], X.iloc[te]))
        idx.extend(te)
    return np.vstack(probs), y.iloc[idx]


def score(y, p, draw_threshold=None):
    pred = CLASSES[p.argmax(1)]
    if draw_threshold is not None:
        pred = np.where(p[:, 1] >= draw_threshold, "D", pred)
    return accuracy_score(y, pred), log_loss(y, p, labels=CLASSES)


def evaluate(df, features, name, tag, rows, draw_threshold=None):
    df = df.sort_values("kickoff_time")
    tr, te = df[df.season != TEST_SEASON], df[df.season == TEST_SEASON]
    p_cv, y_cv = cv_probs(name, tr[features], tr.result)
    p_te = fit_predict(name, tr[features], tr.result, te[features])
    cv_acc, cv_ll = score(y_cv, p_cv, draw_threshold)
    te_acc, te_ll = score(te.result, p_te, draw_threshold)
    rows.append({"experiment": tag, "model": name, "n_features": len(features),
                 "cv_log_loss": cv_ll, "cv_accuracy": cv_acc, "test_log_loss": te_ll, "test_accuracy": te_acc})
    print(f"{tag:38s} {name:9s} cv_ll={cv_ll:.4f} cv_acc={cv_acc:.3f} | test_ll={te_ll:.4f} test_acc={te_acc:.3f}")
    return p_cv, y_cv


def main():
    RESULTS.mkdir(exist_ok=True)
    base = pd.read_csv(DATA / "model_table.csv", parse_dates=["kickoff_time"]).sort_values("kickoff_time")
    clean = pd.read_csv(DATA / "matches_clean.csv", parse_dates=["kickoff_time"]).sort_values(["kickoff_time", "match_id"])
    base_feats = [c for c in base.columns if c not in NOT_FEATURES]
    rows = []

    # 1. Baseline (what train_models.py does now)
    for n in ("LR", "RF", "GB"):
        evaluate(base, base_feats, n, "0 baseline features", rows)

    # 2. Elo: grid over seed / K / home advantage / regression, judged by Elo-only LR in CV
    train = base[base.season != TEST_SEASON]
    best = None
    for seed, k, ha, rg in product(["flat", "clubelo"], [15, 20, 25, 30, 40], [40, 60, 80], [0.1, 0.2, 0.33]):
        pre, cur = compute_elo(clean, k, ha, rg, seed)
        d = add_elo(train, pre, cur, ha)
        p, y = cv_probs("LR", d[["elo_diff"]], d.result)
        ll = log_loss(y, p, labels=CLASSES)
        if seed == "flat" and (k, ha, rg) == (20, 60, 0.2):
            print(f"current Elo (flat, K=20, +60, 20%) cv_ll={ll:.4f}")
        if best is None or ll < best[0]:
            best = (ll, seed, k, ha, rg)
    _, seed, k, ha, rg = best
    print(f"best Elo: seed={seed} K={k} home_adv={ha} regress={rg} cv_ll={best[0]:.4f}")
    pd.DataFrame([dict(seed=seed, k=k, home_adv=ha, regress=rg)]).to_csv(RESULTS / "best_elo_params.csv", index=False)
    pre, cur = compute_elo(clean, k, ha, rg, seed)
    elo_df = add_elo(base, pre, cur, ha)
    old_elo = base.copy()
    for name, d in (("old Elo", old_elo), ("new Elo", elo_df)):
        evaluate(d, ["elo_diff"], "LR", f"1 Elo only ({name})", rows)
    for n in ("LR", "RF", "GB"):
        evaluate(elo_df, base_feats, n, "1 new Elo + all features", rows)

    # 3. Injuries + closeness features
    full = add_closeness(add_availability(elo_df))
    feats_inj = base_feats + ["home_missing_value_share", "away_missing_value_share",
                              "home_missing_top15", "away_missing_top15", "diff_missing_value_share"]
    for n in ("LR", "RF", "GB"):
        evaluate(full, feats_inj, n, "2 + injuries", rows)
        evaluate(full, feats_inj + ["abs_elo_diff"], n, "3 + injuries + closeness", rows)

    # 4. Compact feature set and ensemble
    for n in ("LR", "RF", "GB", "Ensemble"):
        evaluate(full, COMPACT, n, "4 compact features", rows)
    evaluate(full, feats_inj + ["abs_elo_diff"], "Ensemble", "4 ensemble, all features", rows)

    # 5. Draw threshold: call a draw whenever P(draw) >= t. Pick t by CV accuracy.
    p_cv, y_cv = cv_probs("Ensemble", full.sort_values("kickoff_time").pipe(lambda d: d[d.season != TEST_SEASON])[COMPACT],
                          full.sort_values("kickoff_time").pipe(lambda d: d[d.season != TEST_SEASON]).result)
    ts = np.arange(0.24, 0.36, 0.01)
    accs = [score(y_cv, p_cv, t)[0] for t in ts]
    t_best = float(ts[int(np.argmax(accs))])
    print("draw threshold CV accuracy:", dict(zip(ts.round(2), np.round(accs, 3))))
    evaluate(full, COMPACT, "Ensemble", f"5 compact ensemble, draw if P(D)>={t_best:.2f}", rows, t_best)

    # 6. Betting odds (football-data.co.uk market averages)
    full = add_odds(full).sort_values("kickoff_time")
    tr, te = full[full.season != TEST_SEASON], full[full.season == TEST_SEASON]
    mkt = ["mkt_p_away", "mkt_p_draw", "mkt_p_home"]   # same order as CLASSES (A, D, H)
    y_cv = pd.concat([tr.result.iloc[t] for _, t in CV.split(tr)])
    p_cv = np.vstack([tr[mkt].values[t] for _, t in CV.split(tr)])
    cv_acc, cv_ll = score(y_cv, p_cv)
    te_acc, te_ll = score(te.result, te[mkt].values)
    rows.append({"experiment": "6 bookmaker odds as the prediction", "model": "Market", "n_features": 0,
                 "cv_log_loss": cv_ll, "cv_accuracy": cv_acc, "test_log_loss": te_ll, "test_accuracy": te_acc})
    print(f"{'6 bookmaker odds as the prediction':38s} {'Market':9s} cv_ll={cv_ll:.4f} cv_acc={cv_acc:.3f} | test_ll={te_ll:.4f} test_acc={te_acc:.3f}")
    odds_feats = ["mkt_home_minus_away", "mkt_p_draw"]
    for n in ("LR", "RF", "GB", "Ensemble"):
        evaluate(full, odds_feats, n, "6 odds only, as features", rows)
        evaluate(full, COMPACT + odds_feats, n, "6 compact + odds", rows)

    pd.DataFrame(rows).round(4).to_csv(RESULTS / "experiments.csv", index=False)


if __name__ == "__main__":
    main()
