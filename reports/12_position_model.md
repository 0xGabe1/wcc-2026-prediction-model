# In-game position model: engine eval × rating

Stockfish evals (50,000 nodes) of every position from move 11 on, from the engine pilot's games. Train: 4,962 games / 357,449 positions (2024–2025). Test: 1,312 games / 97,726 positions (2026). Ordered-logit models (definitions in `features/position_model.py`); scores are averaged per game first, so every game counts once and the 95% intervals are over games (positions within a game are strongly correlated).

Improvement columns are in log-loss units × 1000 (positive = better than the comparison model).

## 1. All test positions, against eval only

| model                                        | log_loss | brier  | vs_eval_x1000             |
|----------------------------------------------|----------|--------|---------------------------|
| Rating only (no eval)                        | 0.8772   | 0.5213 | -203.1 (-237.2 to -169.0) |
| Eval only                                    | 0.6741   | 0.3861 | —                         |
| Eval + rating as independent evidence        | 0.6322   | 0.3627 | +41.9 (+23.3 to +60.5)    |
| Eval + constant rating term (fitted jointly) | 0.6048   | 0.3436 | +69.3 (+53.1 to +85.4)    |
| + rating edge fading with the move number    | 0.6033   | 0.3426 | +70.8 (+54.3 to +87.4)    |
| + eval × avg rating, |eval| × rating gap     | 0.6034   | 0.3426 | +70.7 (+54.2 to +87.2)    |

## 2. The same, against eval + constant rating term

| model                                        | log_loss | brier  | vs_additive_x1000         |
|----------------------------------------------|----------|--------|---------------------------|
| Rating only (no eval)                        | 0.8772   | 0.5213 | -272.4 (-295.9 to -248.9) |
| Eval only                                    | 0.6741   | 0.3861 | -69.3 (-85.4 to -53.1)    |
| Eval + rating as independent evidence        | 0.6322   | 0.3627 | -27.4 (-35.7 to -19.0)    |
| Eval + constant rating term (fitted jointly) | 0.6048   | 0.3436 | —                         |
| + rating edge fading with the move number    | 0.6033   | 0.3426 | +1.6 (+0.4 to +2.7)       |
| + eval × avg rating, |eval| × rating gap     | 0.6034   | 0.3426 | +1.5 (+0.3 to +2.6)       |

## 3. Log loss at fixed points in the game (test games still in progress)

| move | games | pregame | eval   | naive  | additive | fading | interaction |
|------|-------|---------|--------|--------|----------|--------|-------------|
| 11   | 1312  | 0.8772  | 0.9917 | 0.8801 | 0.8692   | 0.8694 | 0.8695      |
| 20   | 1292  | 0.8773  | 0.8491 | 0.7772 | 0.7577   | 0.7579 | 0.7578      |
| 30   | 1148  | 0.8992  | 0.6734 | 0.6599 | 0.6305   | 0.6299 | 0.63        |
| 40   | 797   | 0.9496  | 0.507  | 0.5047 | 0.4794   | 0.4771 | 0.4768      |
| 50   | 448   | 1.0204  | 0.4669 | 0.4671 | 0.4527   | 0.4478 | 0.4493      |

## 4. Coefficients (fitted on train)

ev in pawns (White's view), sev = sign(ev)·sqrt|ev|, m = (ply − 20)/40, diff and avg in 100s of FIDE points (avg centred at 2650).

Live model (fading):

| term          | coef    |
|---------------|---------|
| eta: const    | -0.0076 |
| eta: ev       | -0.0776 |
| eta: sev      | 1.2411  |
| eta: ev*m     | 0.134   |
| eta: diff     | 0.7268  |
| eta: diff*m   | -0.1153 |
| log c: const  | 0.5464  |
| log c: m      | 0.1961  |
| log c: |ev|   | -0.4001 |
| log c: |ev|*m | 0.0274  |
| log c: avg    | 0.0922  |

Full interaction model:

| term           | coef    |
|----------------|---------|
| eta: const     | -0.0079 |
| eta: ev        | -0.0622 |
| eta: sev       | 1.2361  |
| eta: ev*m      | 0.1312  |
| eta: diff      | 0.7304  |
| eta: diff*m    | -0.1126 |
| eta: ev*avg    | 0.046   |
| eta: |ev|*diff | -0.0097 |
| log c: const   | 0.5468  |
| log c: m       | 0.1969  |
| log c: |ev|    | -0.3973 |
| log c: |ev|*m  | 0.0267  |
| log c: avg     | 0.0964  |

## 5. What 100 rating points are worth as the game goes on (fading model, avg 2700)

| move | eval | W/D/L equal ratings | W/D/L White +100   | White score gain |
|------|------|---------------------|--------------------|------------------|
| 11   | +0.0 | 0.14 / 0.72 / 0.14  | 0.25 / 0.68 / 0.07 | 0.088            |
| 11   | +1.0 | 0.48 / 0.43 / 0.08  | 0.66 / 0.30 / 0.04 | 0.108            |
| 20   | +0.0 | 0.12 / 0.76 / 0.12  | 0.21 / 0.73 / 0.07 | 0.072            |
| 20   | +1.0 | 0.47 / 0.46 / 0.07  | 0.63 / 0.33 / 0.04 | 0.099            |
| 30   | +0.0 | 0.10 / 0.80 / 0.10  | 0.17 / 0.77 / 0.06 | 0.056            |
| 30   | +1.0 | 0.44 / 0.50 / 0.06  | 0.60 / 0.37 / 0.03 | 0.088            |
| 40   | +0.0 | 0.08 / 0.84 / 0.08  | 0.13 / 0.82 / 0.05 | 0.042            |
| 40   | +1.0 | 0.42 / 0.54 / 0.05  | 0.55 / 0.42 / 0.03 | 0.078            |
| 50   | +0.0 | 0.06 / 0.87 / 0.06  | 0.10 / 0.86 / 0.04 | 0.031            |
| 50   | +1.0 | 0.38 / 0.58 / 0.03  | 0.51 / 0.47 / 0.02 | 0.068            |

## 6. Calibration by eval band (fading model, test positions)

| eval_pawns     | positions | pred_white_win | actual_white_win | pred_draw | actual_draw |
|----------------|-----------|----------------|------------------|-----------|-------------|
| < -3           | 5751      | 0.016          | 0.004            | 0.027     | 0.064       |
| -3 to -1.5     | 3127      | 0.041          | 0.026            | 0.182     | 0.218       |
| -1.5 to -0.75  | 3207      | 0.061          | 0.068            | 0.391     | 0.392       |
| -0.75 to -0.25 | 5660      | 0.074          | 0.105            | 0.556     | 0.482       |
| -0.25 to 0.25  | 41818     | 0.143          | 0.151            | 0.723     | 0.741       |
| 0.25 to 0.75   | 16053     | 0.336          | 0.363            | 0.571     | 0.543       |
| 0.75 to 1.5    | 6920      | 0.52           | 0.523            | 0.401     | 0.411       |
| 1.5 to 3       | 5526      | 0.742          | 0.742            | 0.203     | 0.208       |
| > 3            | 9664      | 0.948          | 0.94             | 0.032     | 0.05        |
