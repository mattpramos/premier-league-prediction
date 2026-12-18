"""
Make the README charts from the saved results (run train_models.py first).

    python src/make_charts.py

Writes PNGs to images/:
  model_comparison.png    test log loss and accuracy for every model, baseline and the bookmakers
  confusion_matrix.png    what the chosen random forest predicted vs what happened (2026-27 test)
  feature_importance.png  permutation importance of each feature for the random forest
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline

from train_models import RESULTS, SEED, TEST_SEASON, load

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "images"

# Colours: blue = our trained models, orange = bookmakers, gray = naive baselines.
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": TEXT, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlelocation": "left", "figure.dpi": 150,
})

NICE = {
    "elo_diff": "Elo rating gap (home - away)",
    "abs_elo_diff": "How evenly matched (|Elo gap|)",
    "diff_form_ppg": "Form: points per game, last 5",
    "diff_attack_xg_l10": "Attack: xG for, last 10",
    "diff_defence_xga_l10": "Defense: xG against, last 10",
    "diff_season_ppg": "Season points per game",
    "diff_rest_days": "Rest days",
    "diff_form_possession_for": "Possession, last 5",
    "home_venue_ppg": "Home side's home record",
    "away_venue_ppg": "Away side's away record",
    "h2h_home_team_ppg": "Head-to-head record",
    "home_goals_minus_xg_l10": "Home finishing luck (goals - xG)",
    "away_goals_minus_xg_l10": "Away finishing luck (goals - xG)",
    "diff_missing_value_share": "Injuries: share of top-15 squad value doubtful",
}


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def model_comparison():
    df = pd.read_csv(RESULTS / "model_comparison.csv")
    df = df[df.model != "Class frequencies"]  # identical to "Always home win"
    label = {"Always home win": "Always home win (baseline)",
             "Elo-only logistic regression": "Elo-only logistic regression (baseline)",
             "Random forest": "Random forest (chosen)",
             "Bookmaker odds (benchmark)": "Bookmaker odds"}
    df["label"] = df.model.map(label).fillna(df.model)
    df["color"] = [ORANGE if "Bookmaker" in m else GRAY if "baseline" in l else BLUE
                   for m, l in zip(df.model, df.label)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, col, title, fmt, best in [
        (axes[0], "log_loss", "Test log loss (lower is better)", "{:.3f}", "min"),
        (axes[1], "accuracy", "Test accuracy (higher is better)", "{:.1%}", "max"),
    ]:
        d = df.sort_values("log_loss", ascending=False)
        y = np.arange(len(d))
        ax.barh(y, d[col], color=d.color, height=0.6)
        for yi, v in zip(y, d[col]):
            ax.text(v, yi, "  " + fmt.format(v), va="center", fontsize=9.5, color=TEXT)
        ax.set_yticks(y, d.label)
        ax.set_title(title)
        style(ax)
        if col == "log_loss":
            ax.set_xlim(0.95, 1.19)
        else:
            ax.set_xlim(0.35, 0.55)
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, GRAY)]
    fig.legend(handles, ["Trained models", "Bookmakers (not trained)", "Naive baselines"],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Held-out test: 150 matches from 2026-27 (gameweeks 1-15)",
                 x=0.01, ha="left", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(IMAGES / "model_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def confusion():
    cm = pd.read_csv(RESULTS / "confusion_matrix_best.csv", index_col=0)
    order = ["H", "D", "A"]
    names = {"H": "Home win", "D": "Draw", "A": "Away win"}
    m = cm.loc[[f"actual {c}" for c in order], [f"pred {c}" for c in order]].values
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues", ["#f4f8fe", "#84b9f3", "#1757ac"]))
    for i in range(3):
        for j in range(3):
            share = m[i, j] / m[i].sum()
            ax.text(j, i, f"{m[i, j]}\n{share:.0%} of row", ha="center", va="center", fontsize=10,
                    color="white" if m[i, j] > m.max() * 0.55 else TEXT)
    ax.set_xticks(range(3), [names[c] for c in order])
    ax.set_yticks(range(3), [names[c] for c in order])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    acc = np.trace(m) / m.sum()
    ax.set_title(f"Random forest on 2026-27 test ({acc:.0%} correct)")
    fig.tight_layout()
    fig.savefig(IMAGES / "confusion_matrix.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def feature_importance():
    """Permutation importance: shuffle one feature at a time on the held-out test season
    and measure how much worse the log loss gets. Uses the random forest settings that
    cross-validation chose in train_models.py."""
    matches, _, features = load()
    train = matches[matches.season != TEST_SEASON]
    test = matches[matches.season == TEST_SEASON]
    best = pd.read_csv(RESULTS / "model_comparison.csv").set_index("model").loc["Random forest", "best_params"]
    params = eval(best)  # e.g. {'randomforestclassifier__min_samples_leaf': 10, ...}
    rf = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                       RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1))
    rf.set_params(**params).fit(train[features], train.result)
    imp = permutation_importance(rf, test[features], test.result, scoring="neg_log_loss",
                                 n_repeats=50, random_state=SEED, n_jobs=-1)
    out = pd.DataFrame({"feature": features, "importance": imp.importances_mean,
                        "std": imp.importances_std}).sort_values("importance")
    out.to_csv(RESULTS / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5.2))
    y = np.arange(len(out))
    ax.barh(y, out.importance, xerr=out["std"], color=BLUE, height=0.6,
            error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 0})
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_yticks(y, [NICE.get(f, f) for f in out.feature])
    ax.set_xlabel("Increase in test log loss when the feature is shuffled (bigger = more useful)")
    ax.set_title("What the random forest relies on")
    style(ax)
    fig.tight_layout()
    fig.savefig(IMAGES / "feature_importance.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    IMAGES.mkdir(exist_ok=True)
    model_comparison()
    confusion()
    feature_importance()
    print(f"Saved charts to {IMAGES}")
