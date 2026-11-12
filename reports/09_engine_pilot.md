# Engine-accuracy pilot

Stockfish 19, 50,000 nodes per position, positions from move 11 onward. 40 players (Gukesh, Sindarov and the most active elite players since 2024); all their classical games from 2024: 6,562 games analysed.

Accuracy = Lichess-style mean move accuracy (0–100). ACPL = average centipawn loss. Blunder = a move losing ≥ 20 points of winning chance.

## 1. Sanity check: accuracy by rating (all analysed player-games)

| rating_band | player_games | accuracy | acpl | blunders_per_100 |
|-------------|--------------|----------|------|------------------|
| 2300.0      | 601          | 92.2     | 32.7 | 1.09             |
| 2400.0      | 947          | 93.7     | 24.4 | 0.77             |
| 2500.0      | 1554         | 94.7     | 19.7 | 0.55             |
| 2600.0      | 5719         | 95.8     | 14.4 | 0.33             |
| 2700.0      | 4002         | 96.1     | 13.2 | 0.3              |
| 2800.0      | 215          | 95.5     | 16.1 | 0.53             |

Correlations (same game, so the last one is *not* usable for prediction):

| accuracy~own_rating | accuracy~opp_rating | accuracy~opp_accuracy | accuracy~score_same_game |
|---------------------|---------------------|-----------------------|--------------------------|
| 0.326               | -0.041              | 0.456                 | 0.447                    |

## 2. Pilot players: accuracy by year

| year | games | accuracy | acpl | blunders_per_100 | score_vs_fide_pp | name               |
|------|-------|----------|------|------------------|------------------|--------------------|
| 2024 | 89    | 96.3     | 12.0 | 0.13             | 7.1              | Gukesh D           |
| 2025 | 59    | 95.3     | 16.4 | 0.39             | -2.1             | Gukesh D           |
| 2026 | 54    | 95.2     | 17.6 | 0.49             | -6.5             | Gukesh D           |
| 2024 | 70    | 96.2     | 13.5 | 0.29             | 1.5              | Sindarov, Javokhir |
| 2025 | 52    | 96.4     | 11.4 | 0.35             | 9.6              | Sindarov, Javokhir |
| 2026 | 44    | 96.9     | 10.0 | 0.24             | 9.8              | Sindarov, Javokhir |

All pilot players, 2024–26 pooled, sorted by accuracy:

| name                       | games | latest_rating | age | accuracy | acpl | score_vs_fide_pp |
|----------------------------|-------|---------------|-----|----------|------|------------------|
| Vachier-Lagrave, Maxime    | 189   | 2718.0        | 36  | 96.76    | 10.2 | -1.0             |
| Aronian, Levon             | 123   | 2725.0        | 44  | 96.69    | 10.4 | 1.6              |
| So, Wesley                 | 137   | 2774.0        | 33  | 96.69    | 10.4 | 3.0              |
| Nepomniachtchi, Ian        | 106   | 2719.0        | 36  | 96.64    | 10.6 | -2.2             |
| Deac, Bogdan-Daniel        | 191   | 2654.0        | 25  | 96.52    | 11.8 | -0.6             |
| Sindarov, Javokhir         | 166   | 2778.0        | 21  | 96.45    | 11.9 | 6.3              |
| Wei, Yi                    | 137   | 2758.0        | 27  | 96.44    | 11.6 | 1.1              |
| Bluebaum, Matthias         | 202   | 2666.0        | 29  | 96.41    | 12.0 | 3.2              |
| Navara, David              | 281   | 2606.0        | 41  | 96.41    | 11.9 | -0.6             |
| Caruana, Fabiano           | 194   | 2789.0        | 34  | 96.39    | 12.3 | 2.3              |
| Praggnanandhaa R           | 248   | 2761.0        | 21  | 96.34    | 12.2 | 3.1              |
| Giri, Anish                | 187   | 2752.0        | 32  | 96.32    | 12.1 | 1.4              |
| Sargsyan, Shant            | 194   | 2630.0        | 24  | 96.31    | 12.3 | 3.2              |
| Harikrishna, Pentala       | 161   | 2648.0        | 40  | 96.26    | 12.0 | -1.4             |
| Mamedyarov, Shakhriyar     | 156   | 2710.0        | 41  | 96.25    | 12.4 | 2.6              |
| Murzin, Volodar            | 228   | 2656.0        | 20  | 96.18    | 12.6 | 4.1              |
| Abdusattorov, Nodirbek     | 235   | 2780.0        | 22  | 96.09    | 12.9 | 5.0              |
| Vidit, Santosh Gujrathi    | 134   | 2697.0        | 32  | 96.06    | 14.1 | -4.0             |
| Svane, Frederik            | 234   | 2655.0        | 22  | 96.04    | 13.8 | 3.2              |
| Niemann, Hans Moke         | 205   | 2725.0        | 23  | 96.02    | 13.2 | 2.6              |
| Sarana, Alexey             | 257   | 2671.0        | 26  | 96.0     | 13.9 | 1.3              |
| Rapport, Richard           | 146   | 2711.0        | 30  | 95.9     | 13.6 | 1.7              |
| Liang, Awonder             | 160   | 2693.0        | 23  | 95.86    | 13.6 | 2.4              |
| Ivanchuk, Vasyl            | 314   | 2628.0        | 57  | 95.83    | 14.5 | 0.4              |
| Erigaisi Arjun             | 240   | 2746.0        | 23  | 95.81    | 14.2 | 1.8              |
| Van Foreest, Jorden        | 272   | 2716.0        | 27  | 95.81    | 14.3 | 2.1              |
| Yakubboev, Nodirbek        | 222   | 2712.0        | 24  | 95.8     | 15.1 | 3.6              |
| Fedoseev, Vladimir         | 168   | 2693.0        | 31  | 95.74    | 15.2 | 1.9              |
| Gukesh D                   | 202   | 2703.0        | 20  | 95.71    | 14.8 | 0.7              |
| Tabatabaei, M. Amin        | 212   | 2728.0        | 25  | 95.7     | 15.6 | 2.9              |
| Aravindh, Chithambaram VR. | 178   | 2677.0        | 27  | 95.7     | 14.9 | 1.7              |
| Theodorou, Nikolas         | 212   | 2633.0        | 26  | 95.64    | 15.3 | 1.0              |
| Shankland, Sam             | 145   | 2653.0        | 35  | 95.64    | 15.8 | -1.2             |
| Mendonca, Leon Luke        | 283   | 2629.0        | 20  | 95.6     | 16.0 | 2.8              |
| Keymer, Vincent            | 214   | 2764.0        | 22  | 95.55    | 15.9 | 0.4              |
| Vokhidov, Shamsiddin       | 200   | 2649.0        | 24  | 95.52    | 15.2 | 3.1              |
| Donchenko, Alexander       | 337   | 2625.0        | 28  | 95.43    | 16.2 | 1.0              |
| Nakamura, Hikaru           | 100   | 2810.0        | 39  | 95.36    | 17.0 | -1.5             |
| Maghsoodloo, Parham        | 231   | 2705.0        | 26  | 95.25    | 16.9 | 0.1              |
| Firouzja, Alireza          | 164   | 2757.0        | 23  | 95.19    | 16.8 | 2.7              |

## 3. Does prior accuracy predict results beyond FIDE? (2025+ games)

Each pilot player's games from 2025, with ≥ 8 analysed games in the previous 12 months: 4,782 player-games. Outcome = score minus the FIDE model's expected score (ordered logit fitted on elite 2021–24). Coefficients in percentage points of score per SD; standard errors clustered by game. |t| > 2 ≈ significant.

### Prior accuracy alone

| term           | pp_per_sd | se   | t     |
|----------------|-----------|------|-------|
| intercept      | 1.19      | 0.34 | 3.49  |
| rating         | -1.04     | 0.41 | -2.51 |
| prior_accuracy | 0.18      | 0.46 | 0.38  |

### Prior result-based form alone (the existing 12-month form feature)

| term      | pp_per_sd | se   | t     |
|-----------|-----------|------|-------|
| intercept | 1.19      | 0.34 | 3.49  |
| rating    | -0.96     | 0.4  | -2.38 |
| form_12m  | -0.16     | 0.44 | -0.35 |

### Both

| term           | pp_per_sd | se   | t     |
|----------------|-----------|------|-------|
| intercept      | 1.19      | 0.34 | 3.49  |
| rating         | -1.01     | 0.42 | -2.39 |
| prior_accuracy | 0.18      | 0.46 | 0.39  |
| form_12m       | -0.16     | 0.44 | -0.36 |

### All engine measures + form

| term               | pp_per_sd | se   | t     |
|--------------------|-----------|------|-------|
| intercept          | 1.19      | 0.34 | 3.49  |
| rating             | -1.15     | 0.44 | -2.63 |
| prior_accuracy     | -1.72     | 2.12 | -0.81 |
| prior_acpl         | -2.43     | 2.35 | -1.03 |
| prior_blunder_rate | 0.63      | 0.67 | 0.94  |
| form_12m           | -0.17     | 0.44 | -0.38 |

## 4. As a model feature: prior-accuracy gap in the ordered logit

Games where both players are pilot players with prior accuracy: train 2025 (503), test 2026 (397). Small sample: read the interval, not the point estimate.

| model                     | log_loss | edge_acc_coef | vs_fide_x1000     |
|---------------------------|----------|---------------|-------------------|
| FIDE only                 | 0.9305   | null          | —                 |
| FIDE + prior-accuracy gap | 0.9299   | 0.012         | 0.5 (-0.2 to 1.3) |

## 5. The finalists going into the match (last 12 months)

| name               | games | accuracy | acpl | blunders_per_100 | score_vs_fide_pp |
|--------------------|-------|----------|------|------------------|------------------|
| Sindarov, Javokhir | 52    | 96.87    | 10.3 | 0.29             | 10.4             |
| Gukesh D           | 57    | 95.12    | 17.8 | 0.46             | -7.9             |

SD of 12-month prior accuracy across pilot player-games: 0.51 points.
