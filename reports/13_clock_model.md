# Clock-aware in-game model

Lichess broadcast database (CC BY-SA 4.0): elite classical games (both FIDE ≥ 2500) with a clock on every move, Stockfish 50,000 nodes from move 11. Train: 10,590 games / 711,929 positions (to 2025). Test: 3,721 games / 254,928 positions (2026). Scores averaged per game, 95% intervals over games. Improvements in log loss × 1000 (positive = better).

Time trouble = log(120 s ÷ seconds per remaining move), 0 when a side has ≥ 120 s a move; moves to go count to move 40 when the event has a move-40 control, else 20.

## 1. All test positions

| model                                                  | log_loss | brier  | vs_base_x1000       |
|--------------------------------------------------------|----------|--------|---------------------|
| Eval + rating (position model)                         | 0.6112   | 0.3449 | —                   |
| + who is shorter of time (edge)                        | 0.6076   | 0.3428 | +3.6 (+2.1 to +5.1) |
| + time trouble makes results more decisive (draw band) | 0.6066   | 0.3421 | +4.6 (+2.6 to +6.6) |
| + time trouble × |eval|, × avg rating                  | 0.6057   | 0.3419 | +5.6 (+3.6 to +7.6) |

## 2. Moves 30–40 (the run-up to the time control)

| model                                                  | log_loss | brier  | vs_base_x1000        |
|--------------------------------------------------------|----------|--------|----------------------|
| Eval + rating (position model)                         | 0.5174   | 0.2865 | —                    |
| + who is shorter of time (edge)                        | 0.5141   | 0.2849 | +3.3 (+0.2 to +6.5)  |
| + time trouble makes results more decisive (draw band) | 0.5111   | 0.2834 | +6.4 (+2.6 to +10.2) |
| + time trouble × |eval|, × avg rating                  | 0.5095   | 0.2827 | +8.0 (+4.1 to +11.8) |

## 3. Draw rate in level positions by the worse clock

| worst clock (|eval| < 1) | positions | actual_draw | base_pred_draw | clock_pred_draw |
|--------------------------|-----------|-------------|----------------|-----------------|
| none (≥ 2 min/move)      | 89611     | 0.68        | 0.647          | 0.659           |
| 1–2 min/move             | 48713     | 0.678       | 0.687          | 0.693           |
| 30–60 s/move             | 40164     | 0.73        | 0.765          | 0.733           |
| < 30 s/move              | 2913      | 0.769       | 0.797          | 0.608           |

## 4. Coefficients

clock_draw:

| term          | coef    |
|---------------|---------|
| eta: const    | 0.0105  |
| eta: ev       | -0.2129 |
| eta: sev      | 1.2829  |
| eta: ev*m     | 0.2312  |
| eta: diff     | 0.6808  |
| eta: diff*m   | -0.0936 |
| eta: tt_diff  | 0.1724  |
| eta: lt_diff  | 0.2104  |
| log c: const  | 0.5839  |
| log c: m      | 0.2401  |
| log c: |ev|   | -0.4384 |
| log c: |ev|*m | 0.079   |
| log c: avg    | 0.0212  |
| log c: tt_sum | -0.1087 |

clock_full:

| term               | coef    |
|--------------------|---------|
| eta: const         | 0.0098  |
| eta: ev            | -0.2012 |
| eta: sev           | 1.2731  |
| eta: ev*m          | 0.2268  |
| eta: diff          | 0.6812  |
| eta: diff*m        | -0.0942 |
| eta: tt_diff       | 0.1696  |
| eta: lt_diff       | 0.2124  |
| eta: tt_diff*avg   | -0.0036 |
| log c: const       | 0.5834  |
| log c: m           | 0.2622  |
| log c: |ev|        | -0.4389 |
| log c: |ev|*m      | 0.0404  |
| log c: avg         | 0.0302  |
| log c: tt_sum      | -0.1473 |
| log c: tt_sum*|ev| | 0.0613  |
| log c: tt_sum*avg  | -0.0183 |

