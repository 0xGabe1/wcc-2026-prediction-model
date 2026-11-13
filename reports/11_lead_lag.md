# Price discovery: Kalshi vs Polymarket

Snapshot 20261113T155114Z. 265,907 aligned minutes, 2026-05-13 to 2026-11-13 15:51 UTC. Gukesh's implied probability on each venue (Gukesh contract and 1 − Sindarov contract averaged). Kalshi = bid/ask mid; Polymarket = its displayed price history (mid unless the spread is wide).

## 0. How close are the venues?

| mean_gap_poly_minus_kalshi | mean_abs_gap | share_minutes_gap_ge_1c | share_minutes_gap_ge_2c | share_minutes_gap_ge_3c |
|----------------------------|--------------|-------------------------|-------------------------|-------------------------|
| -0.0003                    | 0.0176       | 0.685                   | 0.412                   | 0.203                   |

Monthly: end-of-month prices and Kalshi trading.

| month   | kalshi | poly  | mean_abs_gap | kalshi_trades | kalshi_usd |
|---------|--------|-------|--------------|---------------|------------|
| 2026-05 | 0.332  | 0.352 | 0.0247       | null          | null       |
| 2026-06 | 0.34   | 0.332 | 0.0117       | null          | null       |
| 2026-07 | 0.29   | 0.328 | 0.0192       | null          | null       |
| 2026-08 | 0.295  | 0.3   | 0.0137       | null          | null       |
| 2026-09 | 0.308  | 0.28  | 0.0142       | 639           | 32745.0    |
| 2026-10 | 0.25   | 0.252 | 0.028        | 831           | 54173.0    |
| 2026-11 | 0.245  | 0.24  | 0.0091       | 855           | 60259.0    |

## 1. Who closes the gap? (error-correction model)

Δprice on the lagged gap (Polymarket − Kalshi) and 3 lags of both venues' changes. alpha_poly < 0 means Polymarket moves back toward Kalshi; alpha_kalshi > 0 means Kalshi moves toward Polymarket. Kalshi's component share = |alpha_poly| / (|alpha_poly| + |alpha_kalshi|): 1 = Kalshi leads entirely, 0 = Polymarket does. Hasbrouck information share is reported as low/high bounds (it depends on ordering).

| every_min | obs   | alpha_poly | t_alpha_poly | alpha_kalshi | t_alpha_kalshi | kalshi_component_share | kalshi_info_share_low | kalshi_info_share_high |
|-----------|-------|------------|--------------|--------------|----------------|------------------------|-----------------------|------------------------|
| 15        | 17724 | -0.001     | -3.248       | 0.001        | 2.349          | 0.645                  | 0.631                 | 0.67                   |
| 60        | 4428  | -0.004     | -2.878       | 0.002        | 1.921          | 0.629                  | 0.645                 | 0.713                  |
| 240       | 1104  | -0.011     | -2.539       | 0.005        | 1.334          | 0.672                  | 0.714                 | 0.803                  |
| 1440      | 181   | -0.027     | -1.934       | 0.028        | 1.533          | 0.498                  | 0.596                 | 0.626                  |

## 2. Lead-lag correlations of hourly price changes

corr(ΔKalshi this hour, ΔPolymarket `lag` hours later). Positive lags carrying more correlation than the matching negative lags = Kalshi moves first.

| hours | kalshi_then_poly | poly_then_kalshi |
|-------|------------------|------------------|
| 24    | -0.004           | 0.001            |
| 18    | -0.011           | 0.002            |
| 12    | -0.033           | -0.018           |
| 8     | 0.009            | 0.002            |
| 6     | -0.008           | -0.006           |
| 4     | 0.006            | 0.004            |
| 3     | -0.044           | -0.016           |
| 2     | 0.003            | 0.012            |
| 1     | 0.028            | 0.006            |
| 0     | 0.054            | 0.054            |

Sum over lags 1–24 h: Kalshi→Polymarket -0.018, Polymarket→Kalshi -0.010.

## 3. Event study: common moves of ≥ 2¢ within 24 hours

No common moves of that size.


Short-lived moves (≥ 2¢ within 2 h on one venue, the other flat for 4 h): Kalshi only 2, Polymarket only 4.

## 4. Gap episodes: venues ≥ 2¢ apart until back within 1¢

Initiator = venue that moved more in the 6 h before the gap opened; closer = venue that moved more toward the other while it closed. Kalshi-initiated and Polymarket-closed = Kalshi led.

| initiator | closer | episodes | median_hours_open | mean_hours_open |
|-----------|--------|----------|-------------------|-----------------|
| kalshi    | kalshi | 10       | 15.15             | 113.2           |
| poly      | poly   | 8        | 5.55              | 58.3            |
| kalshi    | poly   | 3        | 11.8              | 128.0           |
| poly      | kalshi | 2        | 120.0             | 120.0           |

23 episodes, 23 closed. Median duration 11.8 h. Where both venues moved toward each other, Kalshi did 55% of the closing on average (19 episodes).

Longest episodes:

| opened           | gap   | initiator | closer | kalshi_share_of_close | hours_open | closed |
|------------------|-------|-----------|--------|-----------------------|------------|--------|
| 2026-09-30 03:11 | -0.02 | kalshi    | kalshi | null                  | 731.7      | true   |
| 2026-07-19 15:53 | 0.02  | kalshi    | poly   | null                  | 361.2      | true   |
| 2026-05-14 00:35 | 0.02  | poly      | poly   | 0.17                  | 290.1      | true   |
| 2026-08-04 20:12 | 0.02  | kalshi    | kalshi | 1.0                   | 269.6      | true   |
| 2026-09-17 16:50 | -0.02 | poly      | kalshi | null                  | 233.8      | true   |
| 2026-06-24 21:24 | -0.02 | poly      | poly   | 0.4                   | 96.3       | true   |
| 2026-06-13 11:56 | -0.02 | poly      | poly   | 0.5                   | 65.5       | true   |
| 2026-05-31 15:44 | 0.02  | kalshi    | kalshi | 0.75                  | 54.3       | true   |
| 2026-11-08 15:42 | -0.02 | kalshi    | kalshi | 1.0                   | 40.3       | true   |
| 2026-10-30 15:55 | -0.02 | kalshi    | kalshi | null                  | 18.5       | true   |

_Generated 2026-11-13 15:55 UTC._
