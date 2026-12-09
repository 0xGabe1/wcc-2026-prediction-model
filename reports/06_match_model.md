# World Championship 2026: match model

Gukesh v Sindarov, Geneva, from 24 Nov 2026. 14 classical games (first to 7.5); at 7–7: 4 × 15+10, then 2 × 10+5, then 2 × 3+2, then single 3+2 games until one is decisive.

## 1. Compact classical model on unseen years (elite, train 2021–2024, test 2025+)

| model                                            | log_loss | brier  | improvement_x1000_vs_baseline |
|--------------------------------------------------|----------|--------|-------------------------------|
| FIDE baseline                                    | 0.8918   | 0.527  | —                             |
| Compact (FIDE + age, blitz, idle, draw tendency) | 0.8742   | 0.5161 | 17.5 (95% 11.3 to 23.8)       |

### Calibration on the test years (binned by predicted draw probability)

| games | predicted_draw | actual_draw | predicted_white_score | actual_white_score |
|-------|----------------|-------------|-----------------------|--------------------|
| 6     | 0.375          | 0.5         | 0.762                 | 0.75               |
| 93    | 0.466          | 0.43        | 0.677                 | 0.667              |
| 647   | 0.563          | 0.507       | 0.575                 | 0.589              |
| 1473  | 0.65           | 0.625       | 0.54                  | 0.536              |
| 674   | 0.738          | 0.73        | 0.522                 | 0.546              |
| 62    | 0.823          | 0.871       | 0.511                 | 0.548              |

## 2. Final models (fitted on 2021–2026; classical recency-weighted, 2-year half-life)

| model                    | params                                                     |
|--------------------------|------------------------------------------------------------|
| classical (std features) | [0.367, 0.478, 0.454, 0.053, -0.183, 0.175, -0.076, 0.156] |
| rapid                    | [0.277, 0.445, 0.08, 0.118]                                |
| blitz                    | [0.118, 0.463, -0.447, 0.204]                              |

## 3. Inputs at the start of the match (FIDE list 2026-11)

| player   | standard | rapid  | blitz  | age  | draw_24m | idle_months | form_12m |
|----------|----------|--------|--------|------|----------|-------------|----------|
| Gukesh   | 2710.0   | 2686.0 | 2659.0 | 20.0 | -0.039   | 2.0         | -0.045   |
| Sindarov | 2782.0   | 2755.0 | 2725.0 | 21.0 | 0.022    | 2.0         | 0.074    |

## 4. Per-game probabilities (Gukesh's point of view)

| time control | Gukesh colour | Gukesh wins | draw  | Sindarov wins |
|--------------|---------------|-------------|-------|---------------|
| classical    | White         | 0.183       | 0.613 | 0.204         |
| classical    | Black         | 0.097       | 0.555 | 0.347         |
| rapid        | White         | 0.242       | 0.504 | 0.253         |
| rapid        | Black         | 0.155       | 0.473 | 0.372         |
| blitz        | White         | 0.306       | 0.302 | 0.391         |
| blitz        | Black         | 0.259       | 0.293 | 0.449         |

## 5. Match probabilities

| gukesh_wins_match | gukesh_wins_in_classical | p_7_7  | gukesh_wins_tiebreak_if_7_7 | sindarov_wins_in_classical | gukesh_expected_points |
|-------------------|--------------------------|--------|-----------------------------|----------------------------|------------------------|
| 0.1908            | 0.149                    | 0.1218 | 0.3424                      | 0.7291                     | 6.0491                 |

## 6. Sensitivity

| variant                                            | gukesh_wins     |
|----------------------------------------------------|-----------------|
| Compact model (main)                               | 0.1908          |
| FIDE ratings only (no extra features)              | 0.174           |
| Compact, bootstrap 5th–95th percentile (40 refits) | 0.1676 – 0.2061 |

### If the match is more (or less) drawish than the model expects

Shifts the classical draw band (k0) only; the strength edge is unchanged. World Championship matches in the data drew 81% of games vs ~70% predicted.

| k0_shift | classical_draw_rate | p_7_7 | gukesh_wins |
|----------|---------------------|-------|-------------|
| -0.2     | 0.498               | 0.107 | 0.1828      |
| 0.0      | 0.584               | 0.122 | 0.1908      |
| 0.2      | 0.675               | 0.145 | 0.2047      |
| 0.4      | 0.764               | 0.184 | 0.226       |
| 0.6      | 0.844               | 0.251 | 0.2542      |
| 0.8      | 0.909               | 0.372 | 0.2852      |
| 1.0      | 0.953               | 0.561 | 0.3119      |

## 7. Back-test: World Championship matches in the data

2021 and 2023 matches are missing from LumbrasGigabase. 2016/2018 are before the training window; 2024 is in-sample.

| match                 | games | predicted_draw_rate | actual_draw_rate |
|-----------------------|-------|---------------------|------------------|
| Carlsen–Caruana 2018  | 11    | 0.723               | 1.0              |
| Carlsen–Karjakin 2016 | 12    | 0.616               | 0.833            |
| Ding–Gukesh 2024      | 14    | 0.766               | 0.643            |

## 8. Polymarket (2026-12-03 10:33 UTC)

**Not a like-for-like comparison.** The model column is the pre-match probability (0–0); the market has priced in the games played so far. For in-match edges use `python -m models.wcc_match.live price`, which conditions on the score.

| player   | model | market_mid | bid   | ask   | edge_vs_ask | volume_usd |
|----------|-------|------------|-------|-------|-------------|------------|
| Gukesh   | 0.191 | 0.053      | 0.052 | 0.055 | 0.136       | 341201     |
| Sindarov | 0.809 | 0.945      | 0.94  | 0.95  | -0.141      | 763387     |

Overround at the asks: +0.005
