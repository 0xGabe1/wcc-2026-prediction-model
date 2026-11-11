# World Championship 2026: match model

Gukesh v Sindarov, Geneva, from 24 Nov 2026. 14 classical games (first to 7.5); at 7–7: 4 × 15+10, then 2 × 10+5, then 2 × 3+2, then single 3+2 games until one is decisive.

## 1. Compact classical model on unseen years (elite, test 2024+)

| model                                            | log_loss | brier  | improvement_x1000_vs_baseline |
|--------------------------------------------------|----------|--------|-------------------------------|
| FIDE baseline                                    | 0.9052   | 0.5342 | —                             |
| Compact (FIDE + age, blitz, idle, draw tendency) | 0.8858   | 0.5217 | 19.4 (95% 14.1 to 24.8)       |

### Calibration on the test years (binned by predicted draw probability)

| games | predicted_draw | actual_draw | predicted_white_score | actual_white_score |
|-------|----------------|-------------|-----------------------|--------------------|
| 4     | 0.282          | 0.25        | 0.832                 | 0.625              |
| 43    | 0.367          | 0.302       | 0.754                 | 0.663              |
| 256   | 0.464          | 0.465       | 0.653                 | 0.666              |
| 1260  | 0.56           | 0.525       | 0.569                 | 0.558              |
| 2073  | 0.65           | 0.626       | 0.539                 | 0.539              |
| 1083  | 0.739          | 0.729       | 0.523                 | 0.53               |
| 126   | 0.825          | 0.802       | 0.515                 | 0.575              |
| 1     | 0.914          | 0.0         | 0.507                 | 0.0                |

## 2. Final models (fitted on all data 2016–2026)

| model                    | params                                                 |
|--------------------------|--------------------------------------------------------|
| classical (std features) | [0.368, 0.688, 0.462, 0.04, -0.13, 0.099, -0.04, 0.17] |
| rapid                    | [0.275, 0.443, 0.073, 0.115]                           |
| blitz                    | [0.119, 0.451, -0.429, 0.219]                          |

## 3. Inputs at the start of the match (FIDE list 2026-11)

| player   | standard | rapid  | blitz  | age  | draw_24m | idle_months | form_12m |
|----------|----------|--------|--------|------|----------|-------------|----------|
| Gukesh   | 2710.0   | 2686.0 | 2659.0 | 20.0 | -0.065   | 2.0         | -0.056   |
| Sindarov | 2782.0   | 2755.0 | 2725.0 | 21.0 | 0.021    | 2.0         | 0.078    |

## 4. Per-game probabilities (Gukesh's point of view)

| time control | Gukesh colour | Gukesh wins | draw  | Sindarov wins |
|--------------|---------------|-------------|-------|---------------|
| classical    | White         | 0.175       | 0.593 | 0.232         |
| classical    | Black         | 0.092       | 0.521 | 0.386         |
| rapid        | White         | 0.244       | 0.501 | 0.255         |
| rapid        | Black         | 0.157       | 0.471 | 0.373         |
| blitz        | White         | 0.306       | 0.307 | 0.387         |
| blitz        | Black         | 0.258       | 0.298 | 0.445         |

## 5. Match probabilities

| gukesh_wins_match | gukesh_wins_in_classical | p_7_7  | gukesh_wins_tiebreak_if_7_7 | sindarov_wins_in_classical | gukesh_expected_points |
|-------------------|--------------------------|--------|-----------------------------|----------------------------|------------------------|
| 0.1387            | 0.1053                   | 0.0974 | 0.3435                      | 0.7973                     | 5.7739                 |

## 6. Sensitivity

| variant                                            | gukesh_wins     |
|----------------------------------------------------|-----------------|
| Compact model (main)                               | 0.1387          |
| FIDE ratings only (no extra features)              | 0.1451          |
| Compact, bootstrap 5th–95th percentile (40 refits) | 0.1273 – 0.1544 |

### If the match is more (or less) drawish than the model expects

Shifts the classical draw band (k0) only; the strength edge is unchanged. World Championship matches in the data drew 81% of games vs ~70% predicted.

| k0_shift | classical_draw_rate | p_7_7 | gukesh_wins |
|----------|---------------------|-------|-------------|
| -0.2     | 0.472               | 0.085 | 0.1315      |
| 0.0      | 0.557               | 0.097 | 0.1387      |
| 0.2      | 0.648               | 0.118 | 0.1521      |
| 0.4      | 0.739               | 0.151 | 0.1738      |
| 0.6      | 0.823               | 0.211 | 0.205       |
| 0.8      | 0.893               | 0.319 | 0.2437      |
| 1.0      | 0.943               | 0.5   | 0.2829      |

## 7. Back-test: World Championship matches in the data

2021 and 2023 matches are missing from LumbrasGigabase. In-sample for 2016/2018 (model fitted on all years).

| match                 | games | predicted_draw_rate | actual_draw_rate |
|-----------------------|-------|---------------------|------------------|
| Carlsen–Caruana 2018  | 11    | 0.731               | 1.0              |
| Carlsen–Karjakin 2016 | 12    | 0.6                 | 0.833            |
| Ding–Gukesh 2024      | 14    | 0.754               | 0.643            |

## 8. Polymarket (2026-11-11 18:10 UTC)

| player   | model | market_mid | bid  | ask  | edge_vs_ask | volume_usd |
|----------|-------|------------|------|------|-------------|------------|
| Gukesh   | 0.139 | 0.235      | 0.23 | 0.24 | -0.101      | 83511      |
| Sindarov | 0.861 | 0.765      | 0.76 | 0.77 | 0.091       | 91302      |

Overround at the asks: +0.010
