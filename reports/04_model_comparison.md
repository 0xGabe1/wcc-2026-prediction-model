# Step 5: predicting elite classical results

Elite = both players FIDE ≥ 2600 on that month's list. 21,793 games, 2015–2026. Train ≤2021, validate 2022–2023, refit ≤2023, test >2023.

## Test-set scores (lower is better)

| model                                  | games | log_loss | brier  |
|----------------------------------------|-------|----------|--------|
| Base rates (no ratings)                | 4846  | 0.9196   | 0.5423 |
| FIDE Elo formula + constant draw rate  | 4846  | 1.0013   | 0.5418 |
| Ordered logit: FIDE diff               | 4846  | 0.9039   | 0.5337 |
| Ordered logit: Glicko-2 diff           | 4846  | 0.9099   | 0.5374 |
| Ordered logit: blend (FIDE weight 1.0) | 4846  | 0.9039   | 0.5337 |

## Choosing the FIDE / Glicko blend (validation years)

| fide_weight | valid_log_loss |
|-------------|----------------|
| 0.0         | 0.86859        |
| 0.25        | 0.86572        |
| 0.5         | 0.86313        |
| 0.75        | 0.86129        |
| 1.0         | 0.86055        |

## Fitted blend model (2015–2023)

| param     | value  |
|-----------|--------|
| white_adv | 0.3655 |
| beta      | 0.801  |
| k0        | 0.4704 |
| k1        | 0.1324 |

## Elite classical results by year

| year | games | white_win | draw  | black_win |
|------|-------|-----------|-------|-----------|
| 2015 | 2797  | 0.256     | 0.595 | 0.149     |
| 2016 | 2581  | 0.251     | 0.613 | 0.136     |
| 2017 | 2846  | 0.227     | 0.636 | 0.136     |
| 2018 | 2354  | 0.243     | 0.628 | 0.129     |
| 2019 | 2707  | 0.233     | 0.625 | 0.143     |
| 2020 | 412   | 0.252     | 0.624 | 0.124     |
| 2021 | 808   | 0.239     | 0.611 | 0.15      |
| 2022 | 1077  | 0.232     | 0.641 | 0.127     |
| 2023 | 1365  | 0.231     | 0.646 | 0.123     |
| 2024 | 1778  | 0.234     | 0.618 | 0.148     |
| 2025 | 2054  | 0.254     | 0.611 | 0.135     |
| 2026 | 1014  | 0.236     | 0.62  | 0.144     |

## By average FIDE rating

| avg_band | games | draw  | white_win | black_win |
|----------|-------|-------|-----------|-----------|
| 2600     | 6616  | 0.606 | 0.244     | 0.15      |
| 2650     | 7962  | 0.61  | 0.249     | 0.141     |
| 2700     | 4332  | 0.638 | 0.231     | 0.131     |
| 2750     | 2538  | 0.656 | 0.228     | 0.115     |
| 2800     | 344   | 0.692 | 0.221     | 0.087     |
| 2850     | 1     | 1.0   | 0.0       | 0.0       |

## Finalists' classical form since 2024 (opponents 2400+)

`expected` uses the blend model and each game's pre-game ratings.

| player   | colour | games | points | expected | over_expected | draw_rate |
|----------|--------|-------|--------|----------|---------------|-----------|
| Gukesh   | white  | 105   | 62.0   | 62.6     | -0.6          | 0.571     |
| Gukesh   | black  | 94    | 48.5   | 47.6     | 0.9           | 0.436     |
| Sindarov | white  | 79    | 56.5   | 51.3     | 5.2           | 0.443     |
| Sindarov | black  | 79    | 45.0   | 41.8     | 3.2           | 0.633     |

## Preview: one classical game, Gukesh v Sindarov (FIDE list 2026-11, latest Glicko)

Not the match model: no form, colour history or match dynamics yet.

| game           | fide_diff | glicko_diff | p_white | p_draw | p_black |
|----------------|-----------|-------------|---------|--------|---------|
| Gukesh White   | -72.0     | -45.0       | 0.129   | 0.687  | 0.184   |
| Sindarov White | 72.0      | 45.0        | 0.319   | 0.615  | 0.066   |
