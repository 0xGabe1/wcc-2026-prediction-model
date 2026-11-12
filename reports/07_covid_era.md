# COVID era: does the post-freeze rating lag distort the model?

FIDE-rated play largely stopped from about April to September 2020. Juniors kept improving (online), so their ratings lagged their strength when play resumed.

## 1. Score above FIDE expectation, by age (percentage points per game)

Positive = scores more than the rating predicts. Expectation from a model fitted on 2015 games, so compare across time rather than reading the levels.

### Players rated 2000+

| half    | games | 15 and under | 16-19 | 20-25 | 26+  |
|---------|-------|--------------|-------|-------|------|
| 2018 H1 | 56600 | 3.6          | 2.1   | 1.7   | -1.2 |
| 2018 H2 | 66924 | 3.1          | 1.4   | 1.6   | -1.2 |
| 2019 H1 | 57100 | 2.5          | 1.6   | 1.7   | -1.1 |
| 2019 H2 | 61668 | 2.9          | 1.6   | 0.9   | -1.2 |
| 2020 H1 | 19943 | 3.4          | 2.0   | 1.5   | -1.2 |
| 2020 H2 | 17613 | 3.5          | 1.5   | 1.5   | -1.7 |
| 2021 H1 | 12701 | 3.3          | 2.7   | 0.4   | -2.2 |
| 2021 H2 | 33933 | 3.9          | 3.0   | 2.1   | -2.1 |
| 2022 H1 | 30859 | 4.3          | 3.3   | 1.4   | -1.9 |
| 2022 H2 | 44212 | 3.4          | 2.7   | 1.8   | -2.1 |
| 2023 H1 | 32603 | 4.2          | 3.3   | 1.7   | -2.1 |
| 2023 H2 | 43397 | 4.1          | 1.8   | 2.0   | -2.2 |
| 2024 H1 | 41670 | 3.4          | 2.6   | 1.5   | -1.8 |
| 2024 H2 | 56792 | 2.7          | 1.6   | 1.6   | -2.0 |
| 2025 H1 | 46992 | 1.9          | 1.9   | 1.4   | -1.7 |
| 2025 H2 | 58121 | 2.2          | 1.3   | 1.1   | -1.7 |
| 2026 H1 | 46318 | 1.9          | 1.0   | 1.6   | -1.7 |
| 2026 H2 | 20811 | 3.3          | 1.0   | 1.7   | -2.3 |

### Players rated 2500+

| half    | games | 15 and under | 16-19 | 20-25 | 26+  |
|---------|-------|--------------|-------|-------|------|
| 2018 H1 | 9043  | 1.4          | 4.1   | 2.0   | 0.5  |
| 2018 H2 | 9671  | 6.1          | 2.6   | 2.8   | 1.2  |
| 2019 H1 | 9660  | 2.6          | 2.8   | 3.0   | 0.9  |
| 2019 H2 | 9598  | 6.9          | 3.4   | 2.7   | 0.9  |
| 2020 H1 | 2549  | 8.8          | 2.3   | 3.2   | -0.1 |
| 2020 H2 | 2446  | 6.8          | 3.9   | 2.9   | -0.3 |
| 2021 H1 | 1917  | 3.2          | 6.5   | 1.6   | 0.1  |
| 2021 H2 | 5478  | 5.9          | 5.6   | 3.6   | -0.4 |
| 2022 H1 | 4792  | -5.0         | 6.3   | 1.0   | -0.0 |
| 2022 H2 | 6138  | 5.6          | 5.3   | 2.1   | -0.6 |
| 2023 H1 | 5282  | 6.5          | 4.3   | 2.4   | -0.5 |
| 2023 H2 | 5932  | 8.9          | 2.6   | 2.2   | -0.3 |
| 2024 H1 | 6575  | 4.9          | 3.7   | 2.6   | -0.4 |
| 2024 H2 | 7349  | 3.1          | 1.8   | 1.6   | -0.5 |
| 2025 H1 | 6519  | 7.9          | 2.8   | 1.7   | -0.2 |
| 2025 H2 | 6875  | 7.0          | 3.9   | 1.8   | -0.1 |
| 2026 H1 | 5523  | 8.7          | 3.3   | 2.3   | -0.8 |
| 2026 H2 | 2024  | 7.9          | 3.6   | 3.6   | -1.0 |

## 2. Model variants: train through 2024, test on elite 2025-26 games

Catch-up term = age gap for games in 2021-2023, 0 otherwise (0 for the 2026 match). Coefficients are per standard deviation of the feature. Comparison column: log-loss improvement over plain 2021+, x1000, paired 95% interval.

Test games: 3068

| variant                                | train_games | log_loss | brier  | age_coef | age_catchup_coef | vs_2021+_x1000     |
|----------------------------------------|-------------|----------|--------|----------|------------------|--------------------|
| 2016+ (current model)                  | 15928       | 0.8847   | 0.5225 | -0.122   | 0.0              | -1.0 (-2.9 to 1.0) |
| 2021+                                  | 5028        | 0.8838   | 0.5225 | -0.181   | 0.0              | —                  |
| 2021+, age x catch-up years            | 5028        | 0.8846   | 0.5223 | -0.256   | 0.09             | -0.8 (-2.2 to 0.6) |
| 2021+, recency weighted (2y half-life) | 5028        | 0.8828   | 0.522  | -0.191   | 0.0              | 1.0 (0.4 to 1.6)   |
| 2021+, both                            | 5028        | 0.8836   | 0.522  | -0.266   | 0.113            | 0.2 (-1.5 to 1.8)  |

## 3. Match probability per variant (refitted on all data through 2026)

| variant                                | classical_draw_rate | gukesh_expected_points | p_7_7 | gukesh_wins |
|----------------------------------------|---------------------|------------------------|-------|-------------|
| 2016+ (current model)                  | 0.557               | 5.77                   | 0.097 | 0.1385      |
| 2021+                                  | 0.56                | 5.98                   | 0.115 | 0.1816      |
| 2021+, age x catch-up years            | 0.56                | 5.99                   | 0.115 | 0.1834      |
| 2021+, recency weighted (2y half-life) | 0.552               | 6.02                   | 0.118 | 0.1933      |
| 2021+, both                            | 0.552               | 6.03                   | 0.118 | 0.1942      |
