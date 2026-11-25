# In-game position model: engine eval × rating

Stockfish evals (50,000 nodes) of every position from move 11 on, from the engine pilot's games. Train: 5,127 games / 371,049 positions (2024–2025). Test: 1,351 games / 101,266 positions (2026). Ordered-logit models (definitions in `features/position_model.py`); scores are averaged per game first, so every game counts once and the 95% intervals are over games (positions within a game are strongly correlated).

Improvement columns are in log-loss units × 1000 (positive = better than the comparison model).

## 1. All test positions, against eval only

| model                                        | log_loss | brier  | vs_eval_x1000             |
|----------------------------------------------|----------|--------|---------------------------|
| Rating only (no eval)                        | 0.8865   | 0.5266 | -207.0 (-240.5 to -173.6) |
| Eval only                                    | 0.6795   | 0.3894 | —                         |
| Eval + rating as independent evidence        | 0.6409   | 0.3678 | +38.6 (+20.1 to +57.1)    |
| Eval + constant rating term (fitted jointly) | 0.613    | 0.348  | +66.6 (+50.9 to +82.2)    |
| + rating edge fading with the move number    | 0.6113   | 0.3469 | +68.2 (+52.2 to +84.2)    |
| + eval × avg rating, |eval| × rating gap     | 0.6114   | 0.3469 | +68.1 (+52.0 to +84.1)    |

## 2. The same, against eval + constant rating term

| model                                        | log_loss | brier  | vs_additive_x1000         |
|----------------------------------------------|----------|--------|---------------------------|
| Rating only (no eval)                        | 0.8865   | 0.5266 | -273.6 (-297.0 to -250.2) |
| Eval only                                    | 0.6795   | 0.3894 | -66.6 (-82.2 to -50.9)    |
| Eval + rating as independent evidence        | 0.6409   | 0.3678 | -27.9 (-35.7 to -20.1)    |
| Eval + constant rating term (fitted jointly) | 0.613    | 0.348  | —                         |
| + rating edge fading with the move number    | 0.6113   | 0.3469 | +1.6 (+0.5 to +2.8)       |
| + eval × avg rating, |eval| × rating gap     | 0.6114   | 0.3469 | +1.5 (+0.4 to +2.7)       |

## 3. Log loss at fixed points in the game (test games still in progress)

| move | games | pregame | eval   | naive  | additive | fading | interaction |
|------|-------|---------|--------|--------|----------|--------|-------------|
| 11   | 1351  | 0.8865  | 0.9977 | 0.8887 | 0.8776   | 0.878  | 0.878       |
| 20   | 1331  | 0.8868  | 0.8542 | 0.7845 | 0.7642   | 0.7644 | 0.7644      |
| 30   | 1186  | 0.909   | 0.68   | 0.6724 | 0.6424   | 0.6417 | 0.642       |
| 40   | 829   | 0.9596  | 0.5128 | 0.514  | 0.4868   | 0.4844 | 0.4842      |
| 50   | 471   | 1.0314  | 0.4689 | 0.476  | 0.4553   | 0.4502 | 0.4512      |

## 4. Coefficients (fitted on train)

ev in pawns (White's view), sev = sign(ev)·sqrt|ev|, m = (ply − 20)/40, diff and avg in 100s of FIDE points (avg centred at 2650).

Live model (fading):

| term          | coef    |
|---------------|---------|
| eta: const    | -0.0023 |
| eta: ev       | -0.0699 |
| eta: sev      | 1.2185  |
| eta: ev*m     | 0.1226  |
| eta: diff     | 0.7404  |
| eta: diff*m   | -0.1162 |
| log c: const  | 0.5405  |
| log c: m      | 0.1881  |
| log c: |ev|   | -0.4107 |
| log c: |ev|*m | 0.0259  |
| log c: avg    | 0.0431  |

Full interaction model:

| term           | coef    |
|----------------|---------|
| eta: const     | -0.0021 |
| eta: ev        | -0.0725 |
| eta: sev       | 1.2199  |
| eta: ev*m      | 0.1235  |
| eta: diff      | 0.7498  |
| eta: diff*m    | -0.1132 |
| eta: ev*avg    | 0.0069  |
| eta: |ev|*diff | -0.0154 |
| log c: const   | 0.5435  |
| log c: m       | 0.1885  |
| log c: |ev|    | -0.415  |
| log c: |ev|*m  | 0.0266  |
| log c: avg     | 0.0412  |

## 5. What 100 rating points are worth as the game goes on (fading model, avg 2700)

| move | eval | W/D/L equal ratings | W/D/L White +100   | White score gain |
|------|------|---------------------|--------------------|------------------|
| 11   | +0.0 | 0.15 / 0.71 / 0.15  | 0.26 / 0.66 / 0.08 | 0.093            |
| 11   | +1.0 | 0.49 / 0.42 / 0.09  | 0.67 / 0.28 / 0.04 | 0.11             |
| 20   | +0.0 | 0.13 / 0.75 / 0.13  | 0.22 / 0.71 / 0.07 | 0.078            |
| 20   | +1.0 | 0.48 / 0.45 / 0.08  | 0.64 / 0.32 / 0.04 | 0.101            |
| 30   | +0.0 | 0.11 / 0.79 / 0.11  | 0.18 / 0.76 / 0.06 | 0.061            |
| 30   | +1.0 | 0.46 / 0.48 / 0.06  | 0.61 / 0.35 / 0.03 | 0.091            |
| 40   | +0.0 | 0.09 / 0.82 / 0.09  | 0.15 / 0.80 / 0.05 | 0.047            |
| 40   | +1.0 | 0.43 / 0.52 / 0.05  | 0.57 / 0.40 / 0.03 | 0.081            |
| 50   | +0.0 | 0.07 / 0.86 / 0.07  | 0.11 / 0.84 / 0.04 | 0.035            |
| 50   | +1.0 | 0.40 / 0.56 / 0.04  | 0.53 / 0.45 / 0.02 | 0.071            |

## 6. Calibration by eval band (fading model, test positions)

| eval_pawns     | positions | pred_white_win | actual_white_win | pred_draw | actual_draw |
|----------------|-----------|----------------|------------------|-----------|-------------|
| < -3           | 6121      | 0.018          | 0.004            | 0.027     | 0.062       |
| -3 to -1.5     | 3344      | 0.045          | 0.027            | 0.183     | 0.211       |
| -1.5 to -0.75  | 3323      | 0.065          | 0.069            | 0.386     | 0.389       |
| -0.75 to -0.25 | 5838      | 0.078          | 0.104            | 0.551     | 0.483       |
| -0.25 to 0.25  | 43299     | 0.148          | 0.149            | 0.716     | 0.738       |
| 0.25 to 0.75   | 16439     | 0.341          | 0.361            | 0.561     | 0.543       |
| 0.75 to 1.5    | 7148      | 0.523          | 0.516            | 0.393     | 0.416       |
| 1.5 to 3       | 5728      | 0.743          | 0.73             | 0.198     | 0.218       |
| > 3            | 10026     | 0.946          | 0.935            | 0.032     | 0.052       |
