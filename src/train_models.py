"""
Train and compare win/draw/loss models for Premier League matches.

Steps
1. Load data/processed/model_table.csv (finished matches, pre-match features only).
2. Time-based split: train on 2024-25 + 2025-26, test on 2026-27 so far.
   Never a random split, because that would let the model "see the future".
3. Tune each model with TimeSeriesSplit cross-validation on the training seasons only,
   and pick the best model by that cross-validated log loss (never by the test score).
4. Compare against naive baselines on the test season (accuracy + log loss).
5. Refit the best model on every finished match and predict the upcoming fixtures.

Features: the 14-feature COMPACT set from extra_features.py (tuned Elo, form, xG,
venue record, head-to-head, rest, injuries). experiments.py shows it does as well
as or better than all 61 columns.

Run from the project folder:
    python src/train_models.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from extra_features import COMPACT, add_all, add_odds

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
SEED = 42
TEST_SEASON = "2026-2027"
CLASSES = ["A", "D", "H"]  # sklearn sorts labels alphabetically

# Columns that identify the match or leak the result; everything else is a feature.
NOT_FEATURES = {
    "season", "gameweek", "kickoff_time", "match_id", "home_team", "away_team",
    "home_score", "away_score", "result",
    "home_matches_in_data", "away_matches_in_data",  # bookkeeping, not football
}


def load():
    matches = pd.read_csv(DATA / "model_table.csv", parse_dates=["kickoff_time"])
    upcoming = pd.read_csv(DATA / "upcoming_fixtures.csv", parse_dates=["kickoff_time"])
    clean = pd.read_csv(DATA / "matches_clean.csv", parse_dates=["kickoff_time"]).sort_values(["kickoff_time", "match_id"])
    matches = add_all(matches, clean).sort_values("kickoff_time").reset_index(drop=True)
    upcoming = add_all(upcoming, clean).sort_values("kickoff_time").reset_index(drop=True)
    return matches, upcoming, COMPACT


def build_models(features):
    """Each model is a pipeline: fill missing values (with a 'was missing' flag),
    scale where the model needs it, then classify. Grids are kept small on purpose:
    there are only ~760 training matches, so heavy tuning would just overfit the CV."""
    impute = lambda: SimpleImputer(strategy="median", add_indicator=True)
    elo_only = ["elo_diff"]

    return {
        # --- baselines ---
        "Always home win": (None, None),
        "Class frequencies": (DummyClassifier(strategy="prior"), features),
        "Elo-only logistic regression": (
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), elo_only),
        # --- class models ---
        "Logistic regression": (
            GridSearchCV(
                make_pipeline(impute(), StandardScaler(), LogisticRegression(max_iter=5000)),
                {"logisticregression__C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]},
                cv=TimeSeriesSplit(5), scoring="neg_log_loss"),
            features),
        "Random forest": (
            GridSearchCV(
                make_pipeline(impute(), RandomForestClassifier(
                    n_estimators=500, random_state=SEED, n_jobs=-1)),
                {"randomforestclassifier__min_samples_leaf": [10, 25, 50],
                 "randomforestclassifier__max_features": ["sqrt", 0.3]},
                cv=TimeSeriesSplit(5), scoring="neg_log_loss"),
            features),
        "Gradient boosting": (
            GridSearchCV(
                make_pipeline(impute(), HistGradientBoostingClassifier(
                    random_state=SEED, early_stopping=False)),
                {"histgradientboostingclassifier__learning_rate": [0.02, 0.05],
                 "histgradientboostingclassifier__max_iter": [100, 200],
                 "histgradientboostingclassifier__max_depth": [2, 3],
                 "histgradientboostingclassifier__min_samples_leaf": [30]},
                cv=TimeSeriesSplit(5), scoring="neg_log_loss"),
            features),
        "Neural net (MLP)": (
            GridSearchCV(
                make_pipeline(impute(), StandardScaler(), MLPClassifier(
                    max_iter=2000, early_stopping=True, validation_fraction=0.15,
                    random_state=SEED)),
                {"mlpclassifier__hidden_layer_sizes": [(16,), (32, 16)],
                 "mlpclassifier__alpha": [1.0, 3.0, 10.0]},
                cv=TimeSeriesSplit(5), scoring="neg_log_loss"),
            features),
    }


def always_home_probs(n, train_y):
    """Predict H every time, with the training-set class frequencies as probabilities
    (a hard 100% home win would give an infinite log loss on every non-home result)."""
    freq = train_y.value_counts(normalize=True).reindex(CLASSES).values
    return np.tile(freq, (n, 1)), np.array(["H"] * n)


def main():
    RESULTS.mkdir(exist_ok=True)
    matches, upcoming, features = load()
    train = matches[matches.season != TEST_SEASON]
    test = matches[matches.season == TEST_SEASON]
    print(f"Train: {len(train)} matches (2024-25, 2025-26) | Test: {len(test)} matches (2026-27 GW1-{int(test.gameweek.max())})")
    print(f"Features: {len(features)}\n")

    rows, fitted, test_probs = [], {}, {}
    for name, (model, cols) in build_models(features).items():
        if model is None:
            probs, preds = always_home_probs(len(test), train.result)
        else:
            model.fit(train[cols], train.result)
            probs = model.predict_proba(test[cols])
            preds = model.predict(test[cols])
            fitted[name] = (model, cols)
        test_probs[name] = probs
        best = getattr(model, "best_params_", "")
        rows.append({
            "model": name,
            "cv_log_loss": -model.best_score_ if hasattr(model, "best_score_") else np.nan,
            "accuracy": accuracy_score(test.result, preds),
            "log_loss": log_loss(test.result, probs, labels=CLASSES),
            "draws_predicted": int((preds == "D").sum()),
            "best_params": best,
        })
        print(f"{name:30s} cv_ll={rows[-1]['cv_log_loss']:.3f}  acc={rows[-1]['accuracy']:.3f}  log_loss={rows[-1]['log_loss']:.3f}  {best}")

    # Benchmark: the bookmakers' own probabilities (market-average odds, margin removed).
    # Not a model we train; it shows how close we get to the betting market.
    mkt = add_odds(test)[["mkt_p_away", "mkt_p_draw", "mkt_p_home"]].values   # A, D, H order
    rows.append({"model": "Bookmaker odds (benchmark)", "cv_log_loss": np.nan,
                 "accuracy": accuracy_score(test.result, np.array(CLASSES)[mkt.argmax(1)]),
                 "log_loss": log_loss(test.result, mkt, labels=CLASSES), "draws_predicted": 0, "best_params": ""})
    print(f"{'Bookmaker odds (benchmark)':30s} acc={rows[-1]['accuracy']:.3f}  log_loss={rows[-1]['log_loss']:.3f}")

    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False)

    # Pick the class model with the lowest cross-validated log loss on the TRAINING seasons.
    # (Picking by test score would quietly tune to the test set and overstate accuracy.)
    best_name = comparison.dropna(subset=["cv_log_loss"]).sort_values("cv_log_loss").iloc[0].model
    print(f"\nBest model by cross-validated log loss: {best_name}")

    model, cols = fitted[best_name]
    preds = np.array(CLASSES)[test_probs[best_name].argmax(axis=1)]
    cm = pd.DataFrame(confusion_matrix(test.result, preds, labels=CLASSES),
                      index=[f"actual {c}" for c in CLASSES],
                      columns=[f"pred {c}" for c in CLASSES])
    print(cm)
    cm.to_csv(RESULTS / "confusion_matrix_best.csv")

    # Logistic regression coefficients: an easy way to see which features matter.
    lr = fitted["Logistic regression"][0].best_estimator_
    names = lr[:-1].get_feature_names_out(features)
    coefs = pd.DataFrame(lr[-1].coef_.T, index=names, columns=[f"coef_{c}" for c in lr[-1].classes_])
    coefs["home_minus_away"] = coefs["coef_H"] - coefs["coef_A"]
    coefs.sort_values("home_minus_away", key=abs, ascending=False).to_csv(RESULTS / "logreg_coefficients.csv")

    # Refit the best model on every finished match, then predict the upcoming fixtures.
    model.fit(matches[cols], matches.result)
    probs = model.predict_proba(upcoming[cols])
    out = upcoming[["season", "gameweek", "kickoff_time", "home_team", "away_team"]].copy()
    out["gameweek"] = out.gameweek.astype(int)
    for i, c in enumerate(model.classes_):
        out[{"H": "p_home_win", "D": "p_draw", "A": "p_away_win"}[c]] = probs[:, i].round(3)
    out["prediction"] = model.predict(upcoming[cols])
    out["model"] = best_name
    out.to_csv(RESULTS / "upcoming_predictions.csv", index=False)
    print(f"\nSaved {len(out)} upcoming predictions. Next gameweek:")
    print(out[out.gameweek == out.gameweek.min()].drop(columns=["season", "model"]).to_string(index=False))


if __name__ == "__main__":
    main()
