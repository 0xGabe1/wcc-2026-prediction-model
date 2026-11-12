# Per-game model comparison: ordered logit vs multinomial logit vs LightGBM

Elite classical games (both FIDE ≥ 2600). Train 2021–2024 with recency weights (2-year half-life); test on 3068 games from 2025+. LightGBM hyperparameters and tree count chosen on 2024 (trained on 2021–2023), then refitted on the full training years.

Compact features: fide_diff, fide_avg, edge_age, edge_blitz_diff, edge_idle_months, draw_draw_24m. Raw player features: standard, rapid, blitz, age, draw_24m, idle_months, form_12m for each side.

## 1. Unseen games

Comparison column: log-loss improvement over the current ordered logit, x1000, paired 95% interval (positive = better).

| model                            | log_loss | brier  | pred_draw | actual_draw | pred_white_score | actual_white_score | vs_current_x1000       |
|----------------------------------|----------|--------|-----------|-------------|------------------|--------------------|------------------------|
| Ordered logit, FIDE only         | 0.9007   | 0.533  | 0.626     | 0.614       | 0.548            | 0.555              | -17.9 (-24.2 to -11.5) |
| Ordered logit, compact (current) | 0.8828   | 0.522  | 0.637     | 0.614       | 0.548            | 0.555              | —                      |
| Multinomial logit, compact       | 0.8831   | 0.5225 | 0.637     | 0.614       | 0.547            | 0.555              | -0.4 (-2.2 to 1.5)     |
| LightGBM, compact features       | 0.8889   | 0.5256 | 0.636     | 0.614       | 0.547            | 0.555              | -6.1 (-10.9 to -1.3)   |
| LightGBM, raw player features    | 0.8886   | 0.5257 | 0.633     | 0.614       | 0.546            | 0.555              | -5.8 (-11.0 to -0.5)   |

## 2. Multinomial coefficients (fitted on 2021–2026, per SD of each feature)

Scores are log-odds against a draw. If the ordered logit's structure holds, each feature's White-win and Black-win coefficients are roughly equal and opposite (strength) or equal (drawishness).

| feature          | white_win_vs_draw | black_win_vs_draw |
|------------------|-------------------|-------------------|
| intercept        | -0.994            | -1.559            |
| fide_diff        | 0.259             | -0.159            |
| fide_avg         | -0.024            | -0.037            |
| edge_age         | -0.203            | 0.085             |
| edge_blitz_diff  | 0.165             | -0.139            |
| edge_idle_months | -0.047            | 0.081             |
| draw_draw_24m    | -0.271            | -0.372            |

## 3. Match probability per model (refitted on 2021–2026; same rapid/blitz tie-break models)

W / D / L from Gukesh's side.

| model                            | gukesh_white_wdl      | gukesh_black_wdl      | p_7_7 | gukesh_wins |
|----------------------------------|-----------------------|-----------------------|-------|-------------|
| Ordered logit, FIDE only         | 0.162 / 0.641 / 0.197 | 0.087 / 0.580 / 0.332 | 0.121 | 0.1764      |
| Ordered logit, compact (current) | 0.200 / 0.580 / 0.220 | 0.108 / 0.524 / 0.367 | 0.118 | 0.1933      |
| Multinomial logit, compact       | 0.188 / 0.587 / 0.225 | 0.117 / 0.520 / 0.363 | 0.116 | 0.1905      |
| LightGBM, compact features       | 0.198 / 0.585 / 0.216 | 0.141 / 0.552 / 0.307 | 0.142 | 0.2772      |
| LightGBM, raw player features    | 0.194 / 0.647 / 0.159 | 0.104 / 0.534 / 0.362 | 0.136 | 0.2282      |
