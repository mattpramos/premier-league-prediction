# Premier League Match Outcome Prediction

Predicting **home win / draw / away win** for Premier League matches with machine learning, using three seasons of match data (2024-25, 2025-26 and 2026-27 so far).

**Headline result:** on a held-out test set of 150 matches from the 2026-27 season, a tuned random forest picks the right result **50.0%** of the time, against 42.0% for "always pick the home team". Its probabilities are about as good as the betting market's over the same matches (test log loss 1.024 against the bookmakers' 1.042), although the market is still slightly better across the two training seasons.

![Model comparison on the 2026-27 test set](images/model_comparison.png)

## Why this is hard
Soccer is low-scoring, so luck plays a big part. Bookmakers, who have more data and money than anyone, are usually right only about half the time. A realistic goal is to get close to the betting market. Beating it consistently is not realistic.

## Data
| | |
|---|---|
| Matches | 1,140 fixtures: 910 finished (used for training and testing) and 230 upcoming (predicted) |
| Seasons | 2024-25, 2025-26 and 2026-27 to gameweek 15. Only 3 seasons on purpose, because squads and managers change a lot year to year |
| Target | `H` / `D` / `A`. Of the finished matches, 41.8% were home wins, 26.6% draws and 31.6% away wins |

**Sources**
- **[FPL-Core-Insights](https://github.com/olbauday/FPL-Core-Insights)**: per-match team stats (possession, xG, shots, big chances and more), fixtures, kick-off times and player injury status.
- **[openfootball/england](https://github.com/openfootball/england)**: an independent record of final scores, used to check the main source.
- **[football-data.co.uk](https://www.football-data.co.uk/englandm.php)**: market-average pre-match betting odds, used as a benchmark.

**Data quality check.** I cross-checked every score against openfootball. 6 of 820 matches disagreed. In each case the main source had a stale mid-match score, so the build replaces them. After the fix, the rebuilt 2024-25 table matches the real final table (Liverpool 84 points, Arsenal 74 ... Southampton 12). All 910 results also match the football-data.co.uk records.

## Method

### Features
Every feature is built **only from matches that kicked off earlier**, so the model never sees the result it is predicting. From about 60 candidate features, the final model uses 14:

- **Team strength:** my own Elo rating (tuned K-factor, home advantage and between-season reset), and how evenly matched the two teams are
- **Form:** points per game over the last 5 matches, and points per game this season
- **Underlying performance:** xG for and against over the last 10 matches, and possession
- **Home field:** the home side's home record and the away side's away record this season
- **Matchups:** head-to-head record
- **Context:** rest days since each team's last match in any competition, and the share of each squad's top-15 players (by value) flagged as injured or doubtful
- **Luck:** goals minus xG ("finishing luck"), which tends to even out over time

Full definitions are in [FEATURES.md](FEATURES.md).

### Training and evaluation
- **Time-based split, never random.** Train on 2024-25 and 2025-26 (760 matches) and test on 2026-27 gameweeks 1 to 15 (150 matches). A random split would let the model learn from future matches.
- **Model selection without touching the test set.** Each model is tuned with 5-fold time-series cross-validation (`TimeSeriesSplit`) on the training seasons. The final model is the one with the best **cross-validated log loss**. The test season is only scored once, at the end.
- **Models compared** (all from scikit-learn): logistic regression, random forest, gradient boosting and a neural net (MLP), against two naive baselines (always home win, and Elo-only logistic regression) and the bookmakers' implied probabilities.
- **Metrics:** accuracy, and **log loss**, which rewards well-calibrated probabilities rather than just the right pick.

## Results
| Model | CV log loss (train) | Test accuracy | Test log loss |
|---|---|---|---|
| Always home win (baseline) | | 42.0% | 1.088 |
| Elo-only logistic regression (baseline) | | 46.7% | 1.042 |
| Logistic regression | 1.031 | 47.3% | 1.124 |
| **Random forest (chosen by CV)** | **1.025** | **50.0%** | **1.024** |
| Gradient boosting | 1.045 | 48.7% | 1.014 |
| Neural net (MLP) | 1.094 | 44.7% | 1.161 |
| Bookmaker odds (benchmark, not trained) | 0.999 | 46.7% | 1.042 |

Lower log loss is better. With only 150 test matches, differences of 0.02 to 0.03 are within noise, so the fair summary is that the random forest, gradient boosting and the bookmakers are roughly level on this test set. Gradient boosting has a slightly better test log loss, but it was not the CV pick, and choosing it after seeing the test score would overstate how good it is.

**Where it goes wrong.** The model almost never predicts a draw (once in 150 matches), even though about 30% of the test matches were draws. Draws end up split between home-win and away-win picks.

![Confusion matrix for the random forest](images/confusion_matrix.png)

**What it relies on.** Permutation importance (shuffle one feature on the test set and measure how much worse the log loss gets) shows that recent defensive xG and the Elo gap carry most of the signal. Head-to-head, rest days and possession add almost nothing. The error bars show how much each estimate varies across 50 shuffles.

![Permutation feature importance](images/feature_importance.png)

## What I learned
- **Draws are close to unpredictable from these stats.** I tried a "closeness" feature and a rule that calls a draw when its probability passes a threshold. The best threshold almost never called a draw. Predicting the more likely winner is the better bet, even when a draw is plausible.
- **Fewer features worked better.** Cutting from 61 features to 14 raised random forest CV accuracy from 49.8% to 51.6% with the same log loss. With only about 760 training matches, extra features mostly add noise.
- **Simple models are hard to beat.** Elo alone gets 46.7%. Every extra feature adds only a little, and the neural net overfits the small dataset.
- **The test set is precious.** Early on I picked the best model by test score. Switching to cross-validated selection gives an honest estimate.
- **Check your data.** The main data source had 6 wrong scores, which I only caught by cross-checking against a second source.
- **The betting market is a strong benchmark.** Across the training seasons it is better calibrated than any of my models (CV log loss 0.999 against 1.025). Using odds as extra features helped only slightly, and they're only posted a few days before kick-off, so they are not in the default model.

Every experiment and its numbers are in [`results/experiments.csv`](results/experiments.csv), produced by `src/experiments.py`.

## Run it
Requires Python 3.10+.

```bash
pip install -r requirements.txt

python src/update_data.py      # download the latest results and fixtures (needs internet)
python src/build_dataset.py    # rebuild data/processed/
python src/validate_scores.py  # cross-check scores against openfootball
python src/train_models.py     # tune, compare and predict upcoming fixtures (about 1.5 minutes)
python src/make_charts.py      # redraw the charts in images/
```

Optional:
```bash
python src/build_availability.py /path/to/FPL-Core-Insights   # rebuild injury features (needs a clone of that repo)
python src/fetch_odds.py                                       # refresh bookmaker odds for the benchmark
python src/experiments.py                                      # re-run the feature and model experiments
```

Predictions for upcoming fixtures are written to [`results/upcoming_predictions.csv`](results/upcoming_predictions.csv). Features are frozen at the latest finished gameweek, so only the next gameweek or two are meaningful. Re-run the pipeline each week.

## Project structure
```
data/raw/          untouched source files
data/processed/    model_table.csv (training), upcoming_fixtures.csv, matches_clean.csv
src/               build, validation, training, experiment and chart scripts
results/           model comparison, experiments, confusion matrix, feature importance, predictions
images/            charts used in this README
```

## Limitations
- 150 test matches is a small sample, so all test numbers carry a few points of uncertainty.
- xG and possession data only go back to 2024-25 in the main source, which limits history.
- Features don't capture line-ups, manager changes or transfers beyond the injury flag.
