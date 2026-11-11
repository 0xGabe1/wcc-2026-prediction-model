# Step 3: time-format classification

Output: `data/processed/games_classified.parquet` (columns `format`, `tc_source`). See `pipeline/classify_format.py` for the rules.

## Rule precision (2015+)

Rules 4-6 run with the TimeControl tag hidden, scored against the tag on games that have one.

| tc_source | format    | games   | truth_classical | truth_rapid | truth_blitz | precision |
|-----------|-----------|---------|-----------------|-------------|-------------|-----------|
| elo_tag   | blitz     | 5       | 5               | 0           | 0           | 0.0       |
| elo_tag   | rapid     | 76      | 0               | 76          | 0           | 1.0       |
| keyword   | blitz     | 52810   | 410             | 285         | 52115       | 0.9868    |
| keyword   | exclude   | 442     | 225             | 45          | 172         | null      |
| keyword   | rapid     | 68980   | 307             | 66490       | 2183        | 0.9639    |
| none      | unknown   | 297251  | 198511          | 64762       | 33978       | null      |
| per_day   | classical | 1617854 | 1604591         | 11313       | 1950        | 0.9918    |

## All games, 2015+: format

| format    | games   | pct  |
|-----------|---------|------|
| classical | 3195880 | 69.4 |
| unknown   | 829828  | 18.0 |
| rapid     | 228495  | 5.0  |
| exclude   | 189259  | 4.1  |
| blitz     | 159021  | 3.5  |

## All games, 2015+: which rule decided

| tc_source | games   | pct  |
|-----------|---------|------|
| tag       | 2037418 | 44.3 |
| per_day   | 1391144 | 30.2 |
| none      | 829828  | 18.0 |
| exclude   | 188310  | 4.1  |
| keyword   | 154840  | 3.4  |
| label     | 883     | 0.0  |
| elo_tag   | 60      | 0.0  |

## Elite (avg Elo ≥ 2650), 2015+: format

| format    | games | pct  |
|-----------|-------|------|
| classical | 17769 | 35.5 |
| blitz     | 11446 | 22.9 |
| exclude   | 10291 | 20.6 |
| rapid     | 7233  | 14.4 |
| unknown   | 3327  | 6.6  |

## Elite (avg Elo ≥ 2650), 2015+: which rule decided

| tc_source | games | pct  |
|-----------|-------|------|
| per_day   | 13066 | 26.1 |
| keyword   | 12634 | 25.2 |
| tag       | 10380 | 20.7 |
| exclude   | 10074 | 20.1 |
| none      | 3327  | 6.6  |
| label     | 585   | 1.2  |

## Elite games by year and format

| year | games | classical | rapid | blitz | exclude | unknown |
|------|-------|-----------|-------|-------|---------|---------|
| 2015 | 4524  | 2676      | 612   | 848   | 8       | 380     |
| 2016 | 4536  | 2028      | 738   | 1512  | 58      | 200     |
| 2017 | 5345  | 2580      | 882   | 1338  | 134     | 411     |
| 2018 | 4158  | 1921      | 660   | 1065  | 307     | 205     |
| 2019 | 5298  | 2265      | 830   | 1535  | 327     | 341     |
| 2020 | 2975  | 288       | 38    | 74    | 2559    | 16      |
| 2021 | 3651  | 510       | 224   | 632   | 2197    | 88      |
| 2022 | 3461  | 766       | 459   | 785   | 1190    | 261     |
| 2023 | 4601  | 1139      | 824   | 854   | 1567    | 217     |
| 2024 | 5221  | 1448      | 724   | 1014  | 1321    | 714     |
| 2025 | 4343  | 1482      | 918   | 942   | 533     | 468     |
| 2026 | 1953  | 666       | 324   | 847   | 90      | 26      |

## Finalists, 2015+

| finalist | games | classical | rapid | blitz | exclude | unknown |
|----------|-------|-----------|-------|-------|---------|---------|
| Gukesh   | 1810  | 944       | 224   | 291   | 316     | 35      |
| Sindarov | 1464  | 794       | 176   | 196   | 170     | 128     |

## Finalists: unknown games by event

| finalist | event_key                                                                 | games | median_gpd |
|----------|---------------------------------------------------------------------------|-------|------------|
| Sindarov | 2026 Clutch Chess: Champions Showdown | Lichess | 2026                    | 12    | 12.0       |
| Sindarov | GM Stars Ramadan 2022 | Sharjah UAE | 2022                                | 10    | 5.0        |
| Sindarov | Global Chess League | London, United Kingdom | 2024                       | 9     | 1.0        |
| Sindarov | 1st Kasimdzhanov Masters | Tashkent UZB | 2023                            | 9     | 4.0        |
| Sindarov | 2nd Kasimdzhanov Cup 2024 | Tashkent UZB | 2024                           | 8     | 4.0        |
| Sindarov | Zakovat Gambit Final 2023 | Tashkent UZB | 2023                           | 7     | 4.0        |
| Sindarov | GCT: Sinquefield Cup 2026 | Lichess | 2026                                | 7     | 7.0        |
| Sindarov | FIDE World Bl Team Final | London ENG | 2025                              | 7     | 7.0        |
| Sindarov | Tech Mahindra Global Chess League 2026 | Preliminary Stage | Lichess |... | 7     | 10.0       |
| Gukesh   | 46th FIDE Chess Olympiad Samarkand 2026 | Open | Matches 1-12 | Liches... | 6     | 6.0        |
| Sindarov | 46th FIDE Chess Olympiad Samarkand 2026 | Open | Matches 1-12 | Liches... | 6     | 6.0        |
| Sindarov | USA vs Uzbekistan - WR Chess Rapid and Blitz Miami 2026 | Lichess | 20... | 4     | 4.0        |
| Gukesh   | 1st Puchong Friday IM Oct | Puchong MAS | 2017                            | 4     | 3.0        |
| Gukesh   | FIDE World Cup 2025 | Goa IND | 2025                                      | 4     | null       |
| Sindarov | Esports World Cup C 2025 | Riyadh KSA | 2025                              | 4     | 5.0        |
| Sindarov | FIDE World Cup 2021 | Krasnaya Polyana RUS | 2021                         | 4     | 4.0        |
| Sindarov | Unknown | Unknown | 2024                                                  | 4     | 1.5        |
| Gukesh   | Checkmate: USA vs India | Arlington, TX USA | 2025                        | 3     | 3.0        |
| Sindarov | WR Chess Masters 2024 | London ENG | 2024                                 | 3     | 3.0        |
| Sindarov | UzChess Cup Masters TB1 | Tashkent UZB | 2025                             | 3     | 7.0        |
| Sindarov | UzChess Cup Masters TB2 | Tashkent UZB | 2025                             | 2     | 6.0        |
| Sindarov | Asian Youth Chess Championship-2015 (Under-10 Open) | Unknown | 2015      | 2     | 2.0        |
| Sindarov | FIDE World Bl Team Final | Almaty KAZ | 2024                              | 2     | 7.0        |
| Sindarov | FIDE World Bl Team Pool C | Almaty KAZ | 2024                             | 2     | 4.0        |
| Sindarov | 13th Poti Open 2018 | Poti GEO | 2018                                     | 2     | 3.0        |

## Largest elite events still unknown

| event_key                                                   | games | median_gpd | max_rounds_on_date | source                 |
|-------------------------------------------------------------|-------|------------|--------------------|------------------------|
| SpeedChess Final 2024 | Paris FRA | 2024                    | 118   | 30.0       | 1                  | Legacy Software Dump   |
| Oslo Esports Cup 2022 | Oslo NOR | 2022                     | 105   | 4.0        | 1                  | Legacy Software Dump   |
| Global Chess League | London, United Kingdom | 2024         | 97    | 1.0        | 4                  | LichessBroadcastAPI    |
| 9th FIDE World Cup | Tbilisi GEO | 2017                     | 86    | 4.0        | 1                  | Legacy Software Dump   |
| 8th FIDE World Cup | Baku AZE | 2015                        | 84    | 6.0        | 1                  | Historical Archive     |
| CCT Final RR 2024 | Oslo NOR | 2024                         | 82    | 7.0        | 3                  | Legacy Software Dump   |
| IMSA Basque 2016 | Huai'an CHN | 2016                       | 80    | 6.0        | 3                  | Legacy Software Dump   |
| 10th FIDE World Cup | Khanty-Mansiysk RUS | 2019            | 80    | 6.0        | 1                  | Independent Collection |
| FIDE World Bl Team Final | London ENG | 2025                | 76    | 8.0        | 4                  | Legacy Software Dump   |
| Unknown | Unknown | 2024                                    | 70    | 12.0       | 23                 | LichessBroadcastAPI    |
| 2nd IMSA Basque 2017 | Huai'an CHN | 2017                   | 60    | 6.0        | 3                  | Legacy Software Dump   |
| FTX Crypto Cup 2022 | Miami USA | 2022                      | 59    | 4.0        | 1                  | Legacy Software Dump   |
| China vs World Team 2018 | Liaocheng CHN | 2018             | 49    | 6.0        | 6                  | Legacy Software Dump   |
| Esports World Cup 2025 | Riyadh KSA | 2025                  | 41    | 9.0        | 2                  | Legacy Software Dump   |
| Saint Louis Champions Showdown G05 | Saint Louis USA | 2017 | 36    | 12.0       | 12                 | Legacy Software Dump   |
| FIDE World Cup 2023 | Baku AZE | 2023                       | 36    | 4.0        | 1                  | Legacy Software Dump   |
| 2nd Kasimdzhanov Cup 2024 | Tashkent UZB | 2024             | 35    | 5.0        | 5                  | Legacy Software Dump   |
| Riga FIDE Grand Prix 2019 | Riga LAT | 2019                 | 34    | 7.0        | 1                  | Legacy Software Dump   |
| 1st Kasimdzhanov Masters | Tashkent UZB | 2023              | 34    | 5.0        | 5                  | Legacy Software Dump   |
| American Cup Elim | Saint Louis USA | 2024                  | 33    | 6.0        | 1                  | Legacy Software Dump   |
| American Cup Champ | Saint Louis USA | 2025                 | 32    | 6.0        | 1                  | Legacy Software Dump   |
| FIDE World Cup 2015 | Baku AZE | 2015                       | 31    | 6.0        | 1                  | Legacy Software Dump   |
| Clash of Claims 2024 | Madrid ESP | 2024                    | 27    | 9.0        | 10                 | Legacy Software Dump   |
| FIDE World Cup 2017 | Tbilisi GEO | 2017                    | 27    | 4.0        | 1                  | Legacy Software Dump   |
| Champions Showdown Kings | Saint Louis USA | 2025           | 27    | 3.0        | 1                  | Legacy Software Dump   |
