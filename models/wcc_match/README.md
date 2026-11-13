# wcc_match: World Championship 2026 match-winner model

Gukesh D v Javokhir Sindarov, Geneva, 24 Nov – 12 Dec 2026. This is our own model, not a replication.

## Format modelled
From [FIDE's announcement](https://www.fide.com/salesforce-fide-world-championship-match-2026-schedule-format-and-prize-fund-confirmed/):
- 14 classical games (120/40 + 30 min, +30 s from move 41); first to 7.5 wins.
- At 7–7: 4 games 15+10, then 2 games 10+5, then 2 games 3+2, then single 3+2 games with colours reversed until one is decisive. No armageddon.

## Pieces
| File | What |
|---|---|
| `game_model.py` | Per-game W/D/L models. Classical: ordered logit on FIDE standard diff + average, plus age gap, blitz gap, idle months (edge) and both players' 24-month draw tendency (draw band). Rapid/blitz: ordered logit on the FIDE rapid/blitz diff + average. |
| `simulate.py` | Exact match probabilities (score-distribution convolution, closed-form tie-break stages), averaged over the drawing of lots for tie-break colours. Checked against Monte Carlo in `tests/test_simulate.py`. |
| `report.py` | Validation, calibration, final fit, finalists' inputs, match probability, bootstrap range, back-test, Polymarket comparison → `reports/06_match_model.md`. |
| `alternatives.py` | Multinomial logit (Newton's method) and LightGBM vs the ordered logit on the same 2025–26 games, plus each one's match probability → `reports/08_model_comparison.md`. The ordered logit is kept: multinomial ties it, LightGBM is worse. |
| `live.py` | In-match pricing: the match price from the live score, learning this match's drawishness and Gukesh's strength from the games played (Bayesian, priors estimated from elite pairs/events), Polymarket comparison and the fair price after each possible result of the next game. |
| `covid_check.py` | Post-COVID rating lag: junior over-performance by half-year, and training-window variants scored on the same 2025–26 games → `reports/07_covid_era.md`. |

## Data and choices
- Elite classical games (both FIDE ≥ 2600), **2021 onwards**, recency-weighted (2-year half-life); time-format labels from `pipeline/classify_format.py`. Feature windows (e.g. 24-month draw rate) may still look back before 2021; that is not lookahead.
- Why 2021+: FIDE-rated play paused in 2020 while juniors kept improving, so ratings lagged strength in 2021–23 (juniors 16–19 rated 2500+ outscored their rating by ~6 points vs ~3 normally). On 2021+ data the rating-gap coefficient is smaller (0.69 → 0.45 weighted). An age × catch-up-years term did not help and is left out. See `reports/07_covid_era.md`.
- Feature selection: `reports/05_feature_tests.md` (train 2016–2023, test 2024+). Form, rating trend, Glicko-2 and match context showed no reliable gain over FIDE ratings and are left out.
- Rapid/blitz models use games where both players are ≥ 2500 on that list, 2021 onwards (more data; the average-rating term handles level).

## Known limitations
- The 2021 and 2023 World Championship matches are missing from LumbrasGigabase, so the back-test has only 2016, 2018 and 2024.
- No score-dependent behaviour (leader playing safe) in the simulator: the match-context features showed no detectable effect.
- Tie-break models ignore draw tendency and colour-specific form.
- Bootstrap covers classical-model parameter uncertainty only, not rapid/blitz parameters or data errors.

## During the match
```
uv run python -m models.wcc_match.live prepare                     # once, or after a new FIDE list
uv run python -m models.wcc_match.live price --first-white gukesh --results "D D W"
```
Results are W / D / L from Gukesh's side. Set `--first-white` once the lot is drawn (or `--colours` with
14 letters G/S if the schedule doesn't simply alternate). `--no-update` turns off learning from the games.
Priors: a pair's drawishness varies around the model with SD 0.225 in the log draw band (about ±9 points of
draw rate), a player's within-event strength with SD 0.15. Averaging over this uncertainty puts the pre-match
price at 20.5% for Gukesh (19.3% at the point estimate).
