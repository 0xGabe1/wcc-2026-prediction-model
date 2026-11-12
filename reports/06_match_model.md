# World Championship 2026: match model

Gukesh v Sindarov, Geneva, from 24 Nov 2026. 14 classical games (first to 7.5); at 7–7: 4 × 15+10, then 2 × 10+5, then 2 × 3+2, then single 3+2 games until one is decisive.

## 1. Compact classical model on unseen years (elite, train 2021–2024, test 2025+)

| model                                            | log_loss | brier | improvement_x1000_vs_baseline |
|--------------------------------------------------|----------|-------|-------------------------------|
| FIDE baseline                                    | 0.9007   | 0.533 | —                             |
| Compact (FIDE + age, blitz, idle, draw tendency) | 0.8828   | 0.522 | 17.9 (95% 11.5 to 24.2)       |

### Calibration on the test years (binned by predicted draw probability)

| games | predicted_draw | actual_draw | predicted_white_score | actual_white_score |
|-------|----------------|-------------|-----------------------|--------------------|
| 12    | 0.374          | 0.333       | 0.763                 | 0.667              |
| 128   | 0.463          | 0.445       | 0.662                 | 0.668              |
| 835   | 0.561          | 0.521       | 0.565                 | 0.571              |
| 1418  | 0.65           | 0.633       | 0.538                 | 0.539              |
| 633   | 0.737          | 0.72        | 0.52                  | 0.545              |
| 42    | 0.816          | 0.81        | 0.515                 | 0.571              |

## 2. Final models (fitted on 2021–2026; classical recency-weighted, 2-year half-life)

| model                    | params                                                    |
|--------------------------|-----------------------------------------------------------|
| classical (std features) | [0.362, 0.453, 0.434, 0.032, -0.19, 0.186, -0.069, 0.161] |
| rapid                    | [0.289, 0.449, 0.094, 0.129]                              |
| blitz                    | [0.117, 0.46, -0.449, 0.201]                              |

## 3. Inputs at the start of the match (FIDE list 2026-11)

| player   | standard | rapid  | blitz  | age  | draw_24m | idle_months | form_12m |
|----------|----------|--------|--------|------|----------|-------------|----------|
| Gukesh   | 2710.0   | 2686.0 | 2659.0 | 20.0 | -0.065   | 2.0         | -0.056   |
| Sindarov | 2782.0   | 2755.0 | 2725.0 | 21.0 | 0.021    | 2.0         | 0.078    |

## 4. Per-game probabilities (Gukesh's point of view)

| time control | Gukesh colour | Gukesh wins | draw  | Sindarov wins |
|--------------|---------------|-------------|-------|---------------|
| classical    | White         | 0.2         | 0.58  | 0.22          |
| classical    | Black         | 0.108       | 0.524 | 0.367         |
| rapid        | White         | 0.24        | 0.511 | 0.248         |
| rapid        | Black         | 0.151       | 0.479 | 0.371         |
| blitz        | White         | 0.307       | 0.302 | 0.391         |
| blitz        | Black         | 0.26        | 0.292 | 0.448         |

## 5. Match probabilities

| gukesh_wins_match | gukesh_wins_in_classical | p_7_7  | gukesh_wins_tiebreak_if_7_7 | sindarov_wins_in_classical | gukesh_expected_points |
|-------------------|--------------------------|--------|-----------------------------|----------------------------|------------------------|
| 0.1933            | 0.1531                   | 0.1177 | 0.3414                      | 0.7292                     | 6.0216                 |

## 6. Sensitivity

| variant                                            | gukesh_wins     |
|----------------------------------------------------|-----------------|
| Compact model (main)                               | 0.1933          |
| FIDE ratings only (no extra features)              | 0.1764          |
| Compact, bootstrap 5th–95th percentile (40 refits) | 0.1685 – 0.2220 |

### If the match is more (or less) drawish than the model expects

Shifts the classical draw band (k0) only; the strength edge is unchanged. World Championship matches in the data drew 81% of games vs ~70% predicted.

| k0_shift | classical_draw_rate | p_7_7 | gukesh_wins |
|----------|---------------------|-------|-------------|
| -0.2     | 0.468               | 0.105 | 0.1872      |
| 0.0      | 0.552               | 0.118 | 0.1933      |
| 0.2      | 0.642               | 0.137 | 0.2046      |
| 0.4      | 0.732               | 0.169 | 0.2227      |
| 0.6      | 0.816               | 0.223 | 0.2479      |
| 0.8      | 0.887               | 0.32  | 0.2776      |
| 1.0      | 0.939               | 0.485 | 0.3054      |

## 7. Back-test: World Championship matches in the data

2021 and 2023 matches are missing from LumbrasGigabase. 2016/2018 are before the training window; 2024 is in-sample.

| match                 | games | predicted_draw_rate | actual_draw_rate |
|-----------------------|-------|---------------------|------------------|
| Carlsen–Caruana 2018  | 11    | 0.707               | 1.0              |
| Carlsen–Karjakin 2016 | 12    | 0.594               | 0.833            |
| Ding–Gukesh 2024      | 14    | 0.745               | 0.643            |

## 8. Polymarket (2026-11-12 14:27 UTC)

| player   | model | market_mid | bid  | ask  | edge_vs_ask | volume_usd |
|----------|-------|------------|------|------|-------------|------------|
| Gukesh   | 0.193 | 0.235      | 0.23 | 0.24 | -0.047      | 83972      |
| Sindarov | 0.807 | 0.76       | 0.75 | 0.77 | 0.037       | 91306      |

Overround at the asks: +0.010
