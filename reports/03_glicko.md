# Step 4: classical Glicko-2 ratings

6,122,600 classical games (2005+, duplicates removed), 413,275 players, 262 monthly periods.

## Top 20 by classical Glicko-2, end of 2025-12

Active = played in the last 12 months and RD ≤ 100. `fide` = FIDE standard rating on the 2025-12 list.

| rank | name                     | r      | rd   | fide | games_total | months_idle |
|------|--------------------------|--------|------|------|-------------|-------------|
| 1    | Carlsen, Magnus          | 2744.0 | 54.0 | 2840 | 1216        | 2           |
| 2    | Nakamura, Hikaru         | 2700.0 | 52.0 | 2810 | 1277        | 0           |
| 3    | Caruana, Fabiano         | 2680.0 | 40.0 | 2795 | 1823        | 0           |
| 4    | Anand, Viswanathan       | 2676.0 | 73.0 | 2743 | 794         | 0           |
| 5    | Firouzja, Alireza        | 2650.0 | 42.0 | 2762 | 734         | 0           |
| 6    | So, Wesley               | 2649.0 | 43.0 | 2753 | 1210        | 0           |
| 7    | Giri, Anish              | 2647.0 | 40.0 | 2760 | 1547        | 0           |
| 8    | Erigaisi Arjun           | 2646.0 | 38.0 | 2775 | 900         | 0           |
| 9    | Dominguez Perez, Leinier | 2645.0 | 60.0 | 2738 | 635         | 0           |
| 10   | Keymer, Vincent          | 2644.0 | 39.0 | 2776 | 698         | 0           |
| 11   | Duda, Jan-Krzysztof      | 2644.0 | 52.0 | 2729 | 825         | 0           |
| 12   | Wei, Yi                  | 2639.0 | 39.0 | 2754 | 999         | 0           |
| 13   | Abdusattorov, Nodirbek   | 2637.0 | 38.0 | 2732 | 765         | 0           |
| 14   | Praggnanandhaa R         | 2636.0 | 37.0 | 2761 | 864         | 0           |
| 15   | Gukesh D                 | 2632.0 | 41.0 | 2754 | 881         | 0           |
| 16   | null                     | 2619.0 | 67.0 | null | 207         | 8           |
| 17   | Ding, Liren              | 2619.0 | 51.0 | 2734 | 1005        | 3           |
| 18   | Aronian, Levon           | 2618.0 | 38.0 | 2729 | 1331        | 1           |
| 19   | Mamedyarov, Shakhriyar   | 2614.0 | 41.0 | 2730 | 1368        | 0           |
| 20   | Le, Quang Liem           | 2611.0 | 55.0 | 2731 | 951         | 1           |

## Agreement with FIDE among active players rated 2600+ by FIDE

| players | correlation | mean_diff | median_abs_diff |
|---------|-------------|-----------|-----------------|
| 164     | 0.887       | -136.7    | 134.3           |

Overlap between our active top 20 and FIDE's top 20 (same active players): 18/20

## Finalists: classical Glicko-2 vs FIDE standard, every 6 months

| as_of   | r_Sindarov | r_Gukesh | fide_Sindarov | fide_Gukesh |
|---------|------------|----------|---------------|-------------|
| 2019-01 | 2377.0     | 2357.0   | 2505          | 2497        |
| 2019-07 | 2393.0     | 2396.0   | 2479          | 2520        |
| 2020-01 | 2411.0     | 2394.0   | 2537          | 2542        |
| 2020-07 | 2417.0     | 2413.0   | 2557          | 2563        |
| 2021-01 | 2419.0     | 2413.0   | 2544          | 2563        |
| 2021-07 | 2457.0     | 2437.0   | 2558          | 2578        |
| 2022-01 | 2490.0     | 2485.0   | 2609          | 2614        |
| 2022-07 | 2521.0     | 2544.0   | 2629          | 2684        |
| 2023-01 | 2538.0     | 2558.0   | 2654          | 2725        |
| 2023-07 | 2540.0     | 2602.0   | 2659          | 2744        |
| 2024-01 | 2576.0     | 2604.0   | 2701          | 2725        |
| 2024-07 | 2548.0     | 2629.0   | 2674          | 2763        |
| 2025-01 | 2564.0     | 2665.0   | 2692          | 2777        |
| 2025-07 | 2590.0     | 2657.0   | 2722          | 2776        |
| 2026-01 | 2610.0     | 2625.0   | 2726          | 2754        |
| 2026-07 | 2624.0     | 2591.0   | 2777          | 2717        |

## Finalists now (latest month in the data)

| name               | r      | rd   | sigma  | games_total | months_idle |
|--------------------|--------|------|--------|-------------|-------------|
| Gukesh D           | 2593.3 | 39.7 | 0.0602 | 935         | 1           |
| Sindarov, Javokhir | 2638.7 | 40.3 | 0.0601 | 824         | 1           |
