# Features in `model_table.csv`

Each row is one finished Premier League match. Every feature is computed **only from matches that kicked off before it**, so nothing leaks the result. Rolling windows carry over between seasons.

**Target:** `result` = `H` (home win), `D` (draw), `A` (away win). Across the 910 finished matches: 41.8% H, 26.6% D, 31.6% A.

Every team feature appears twice, as `home_*` and `away_*`.

| Your predictor | Columns | Notes |
|---|---|---|
| Past matches (form) | `form_ppg`, `form_goals_for/against` | Last 5 league matches. **Guess:** 5 is the usual choice. 3 or 10 are worth trying. |
| Possession | `form_possession_for`, `form_pass_pct_for`, `diff_form_possession_for` | Average possession % over the last 5. |
| Goal stats | `form_xg_for`, `form_shots_for`, `form_sot_for`, `form_big_chances_for`, `form_box_touches_for`, `attack_xg_l10`, `goals_minus_xg_l10` | xG is usually more predictive than goals. `goals_minus_xg_l10` measures finishing luck, which tends to even out over time. |
| Defense | `form_goals_against`, `form_xg_against`, `form_sot_against`, `form_big_chances_against`, `defence_xga_l10`, `clean_sheet_rate` | Defensive versions of the attacking stats. |
| Home field | `home_venue_gf_avg`, `home_venue_ga_avg`, `home_venue_ppg` (the away side gets `away_venue_*`) | Home record for the home side and away record for the away side, **this season only**, so these are empty for the first home or away game of each season. |
| Matchups (head-to-head) | `h2h_matches`, `h2h_home_team_ppg`, `h2h_home_team_goal_diff` | Last 5 meetings in the data. Only 3 seasons exist, so many pairs have 0 to 4 meetings and 30% of rows are empty. **Guess:** expect this to be a weak feature. |
| Strengths / weaknesses | `attack_xg_l10`, `defence_xga_l10`, `season_ppg`, `elo` | xG for and against over the last 10 matches, plus Elo for overall strength. |
| **Added:** Elo rating | `home_elo`, `away_elo`, `elo_diff`, `elo_home_win_prob` | Our own Elo, computed from results. **Guesses:** K=20, +60 home advantage, ratings pulled 20% toward 1500 between seasons, promoted clubs start at 1420. Every club starts at 1500 in Aug 2024, so 2024-25 ratings are still warming up. |
| **Added:** rest days | `rest_days`, `diff_rest_days` | Days since the club's last match in any competition (PL, European, domestic cups). 2024-25 only has league games, so rest days are overstated for European clubs that season. |
| Convenience | `diff_*` | Home minus away for the main features. These differences are useful for logistic regression. |

`*_matches_in_data` says how much history a club had at that point. Rows where it is under 5 have thin rolling features. Most of these are early 2024-25 matches and promoted clubs.

## Missing values
Tree models (random forest, gradient boosting) handle these as they are. For logistic regression or a neural net, either drop rows with `home_matches_in_data < 5`, or impute and add a missing-value flag.

## Not used yet, but available in `matches_clean.csv`
That file has around 100 per-match stats: corners, cards, tackles, duels, long balls and crosses, plus running distance and sprints for 2026-27 only. It also has `home_clubelo_source` and `away_clubelo_source`, the ClubElo ratings from the source data. 133 of those are missing in 2026-27, which is why the table uses our own Elo instead.
