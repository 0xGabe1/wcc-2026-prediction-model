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

## Data and choices
- Elite classical games (both FIDE ≥ 2600), 2016 onwards; time-format labels from `pipeline/classify_format.py`.
- Feature selection: `reports/05_feature_tests.md` (train 2016–2023, test 2024+). Form, rating trend, Glicko-2 and match context showed no reliable gain over FIDE ratings and are left out.
- Rapid/blitz models use games where both players are ≥ 2500 on that list (more data; the average-rating term handles level).

## Known limitations
- The 2021 and 2023 World Championship matches are missing from LumbrasGigabase, so the back-test has only 2016, 2018 and 2024.
- No score-dependent behaviour (leader playing safe) in the simulator: the match-context features showed no detectable effect.
- Tie-break models ignore draw tendency and colour-specific form.
- Bootstrap covers classical-model parameter uncertainty only, not rapid/blitz parameters or data errors.
