# Step 3: time-format classification

Output: `data/processed/games_classified.parquet` (columns `format`, `tc_source`). See `pipeline/classify_format.py` for the rules.

## Rule precision (2015+)

Rules 4-6 run with the TimeControl tag hidden, scored against the tag on games that have one.

| tc_source | format    | games   | truth_classical | truth_rapid | truth_blitz | precision |
|-----------|-----------|---------|-----------------|-------------|-------------|-----------|
| elo_tag   | blitz     | 5       | 5               | 0           | 0           | 0.0       |
| elo_tag   | rapid     | 76      | 0               | 76          | 0           | 1.0       |
| keyword   | blitz     | 52796   | 410             | 285         | 52101       | 0.9868    |
| keyword   | exclude   | 442     | 225             | 45          | 172         | null      |
| keyword   | rapid     | 69373   | 307             | 66869       | 2197        | 0.9639    |
| none      | unknown   | 298413  | 199643          | 64853       | 33917       | null      |
| per_day   | classical | 1616192 | 1603415         | 10835       | 1942        | 0.9921    |

## All games, 2015+: format

| format    | games   | pct  |
|-----------|---------|------|
| classical | 3181239 | 69.1 |
| unknown   | 842334  | 18.3 |
| rapid     | 229240  | 5.0  |
| exclude   | 190720  | 4.1  |
| blitz     | 158950  | 3.5  |

## All games, 2015+: which rule decided

| tc_source | games   | pct  |
|-----------|---------|------|
| tag       | 2037297 | 44.3 |
| per_day   | 1370825 | 29.8 |
| none      | 842334  | 18.3 |
| exclude   | 188320  | 4.1  |
| keyword   | 155591  | 3.4  |
| label     | 8056    | 0.2  |
| elo_tag   | 60      | 0.0  |

## Elite (avg Elo ≥ 2650), 2015+: format

| format    | games | pct  |
|-----------|-------|------|
| classical | 17118 | 34.2 |
| blitz     | 11375 | 22.7 |
| exclude   | 11313 | 22.6 |
| rapid     | 7701  | 15.4 |
| unknown   | 2559  | 5.1  |

## Elite (avg Elo ≥ 2650), 2015+: which rule decided

| tc_source | games | pct  |
|-----------|-------|------|
| keyword   | 13108 | 26.2 |
| per_day   | 11790 | 23.5 |
| tag       | 10263 | 20.5 |
| exclude   | 10084 | 20.1 |
| none      | 2559  | 5.1  |
| label     | 2262  | 4.5  |

## Elite games by year and format

| year | games | classical | rapid | blitz | exclude | unknown |
|------|-------|-----------|-------|-------|---------|---------|
| 2015 | 4524  | 2612      | 608   | 847   | 186     | 271     |
| 2016 | 4536  | 2020      | 738   | 1512  | 58      | 208     |
| 2017 | 5345  | 2522      | 878   | 1338  | 304     | 303     |
| 2018 | 4158  | 1903      | 660   | 1065  | 307     | 223     |
| 2019 | 5298  | 2099      | 830   | 1533  | 515     | 321     |
| 2020 | 2975  | 286       | 38    | 74    | 2559    | 18      |
| 2021 | 3651  | 491       | 224   | 632   | 2238    | 66      |
| 2022 | 3461  | 729       | 630   | 785   | 1212    | 105     |
| 2023 | 4601  | 1057      | 872   | 854   | 1667    | 151     |
| 2024 | 5221  | 1344      | 960   | 1014  | 1436    | 467     |
| 2025 | 4343  | 1427      | 939   | 942   | 635     | 400     |
| 2026 | 1953  | 628       | 324   | 779   | 196     | 26      |

## Finalists, 2015+

| finalist | games | classical | rapid | blitz | exclude | unknown |
|----------|-------|-----------|-------|-------|---------|---------|
| Gukesh   | 1810  | 926       | 227   | 291   | 341     | 25      |
| Sindarov | 1464  | 802       | 199   | 196   | 174     | 93      |

## Finalists: unknown games by event

| finalist | event_key                                                                 | games | median_gpd |
|----------|---------------------------------------------------------------------------|-------|------------|
| Sindarov | 2026 Clutch Chess: Champions Showdown | Lichess | 2026                    | 12    | 12.0       |
| Sindarov | GM Stars Ramadan 2022 | Sharjah UAE | 2022                                | 10    | 5.0        |
| Sindarov | 1st Kasimdzhanov Masters | Tashkent UZB | 2023                            | 9     | 4.0        |
| Sindarov | 2nd Kasimdzhanov Cup 2024 | Tashkent UZB | 2024                           | 8     | 4.0        |
| Sindarov | Zakovat Gambit Final 2023 | Tashkent UZB | 2023                           | 7     | 4.0        |
| Sindarov | FIDE World Bl Team Final | London ENG | 2025                              | 7     | 7.0        |
| Sindarov | USA vs Uzbekistan - WR Chess Rapid and Blitz Miami 2026 | Lichess | 20... | 4     | 4.0        |
| Gukesh   | 1st Puchong Friday IM Oct | Puchong MAS | 2017                            | 4     | 3.0        |
| Sindarov | Unknown | Unknown | 2024                                                  | 4     | 1.5        |
| Sindarov | Esports World Cup C 2025 | Riyadh KSA | 2025                              | 4     | 5.0        |
| Sindarov | WR Chess Masters 2024 | London ENG | 2024                                 | 3     | 3.0        |
| Gukesh   | Checkmate: USA vs India | Arlington, TX USA | 2025                        | 3     | 3.0        |
| Sindarov | UzChess Cup Masters TB1 | Tashkent UZB | 2025                             | 3     | 7.0        |
| Sindarov | FIDE World Bl Team Pool C | Almaty KAZ | 2024                             | 2     | 4.0        |
| Sindarov | 13th Poti Open 2018 | Poti GEO | 2018                                     | 2     | 3.0        |
| Sindarov | Asian Games Men 2023 | Hangzhou CHN | 2023                                | 2     | 3.0        |
| Sindarov | UzChess Cup Masters TB2 | Tashkent UZB | 2025                             | 2     | 6.0        |
| Sindarov | FIDE World Bl Team Final | Almaty KAZ | 2024                              | 2     | 7.0        |
| Sindarov | Asian Youth Chess Championship-2015 (Under-10 Open) | Unknown | 2015      | 2     | 2.0        |
| Gukesh   | 1st Gujarat Open 2018 | Ahmedabad IND | 2018                              | 1     | 3.0        |
| Sindarov | Open | Doha, Qatar | 2025                                                 | 1     | 5.0        |
| Sindarov | Moscow Petrosian Memorial op | Moscow | 2015                              | 1     | null       |
| Gukesh   | 17th Delhi Open 2019 | New Delhi IND | 2019                               | 1     | 3.0        |
| Sindarov | 3rd Place Match | Game 2: Dominguez Perez, Leinier - Sindarov, Javokhi... | 1     | 4.0        |
| Sindarov | 26th Abu Dhabi Masters | Abudhabi UAE | 2019                              | 1     | 3.0        |

## Largest elite events still unknown

| event_key                                                   | games | median_gpd | max_rounds_on_date | source                 |
|-------------------------------------------------------------|-------|------------|--------------------|------------------------|
| SpeedChess Final 2024 | Paris FRA | 2024                    | 118   | 30.0       | 1                  | Legacy Software Dump   |
| IMSA Basque 2016 | Huai'an CHN | 2016                       | 80    | 6.0        | 3                  | Legacy Software Dump   |
| FIDE World Bl Team Final | London ENG | 2025                | 76    | 8.0        | 4                  | Legacy Software Dump   |
| Unknown | Unknown | 2024                                    | 70    | 12.0       | 23                 | LichessBroadcastAPI    |
| 2nd IMSA Basque 2017 | Huai'an CHN | 2017                   | 60    | 6.0        | 3                  | Legacy Software Dump   |
| China vs World Team 2018 | Liaocheng CHN | 2018             | 49    | 6.0        | 6                  | Legacy Software Dump   |
| Riga FIDE Grand Prix 2019 | Riga LAT | 2019                 | 46    | 7.0        | 1                  | Legacy Software Dump   |
| Esports World Cup 2025 | Riyadh KSA | 2025                  | 41    | 9.0        | 2                  | Legacy Software Dump   |
| Jerusalem FIDE Grand Prix | Jerusalem ISR | 2019            | 39    | 4.0        | 1                  | Legacy Software Dump   |
| Saint Louis Champions Showdown G05 | Saint Louis USA | 2017 | 36    | 12.0       | 12                 | Legacy Software Dump   |
| 2nd Kasimdzhanov Cup 2024 | Tashkent UZB | 2024             | 35    | 5.0        | 5                  | Legacy Software Dump   |
| 1st Kasimdzhanov Masters | Tashkent UZB | 2023              | 34    | 5.0        | 5                  | Legacy Software Dump   |
| FIDE World Cup 2019 | Khanty-Mansiysk RUS | 2019            | 29    | 12.0       | 1                  | Legacy Software Dump   |
| Champions Showdown Kings | Saint Louis USA | 2025           | 27    | 3.0        | 1                  | Legacy Software Dump   |
| Clash of Claims 2024 | Madrid ESP | 2024                    | 27    | 9.0        | 10                 | Legacy Software Dump   |
| Corsican Circuit Final | Bastia FRA | 2015                  | 26    | 10.0       | 2                  | Legacy Software Dump   |
| 11th London Classic 2019 | London ENG | 2019                | 26    | 6.0        | 1                  | Legacy Software Dump   |
| Hamburg FIDE Grand Prix | Hamburg GER | 2019                | 24    | 4.0        | 1                  | Legacy Software Dump   |
| Vladimir Petrov Memorial op | Jurmala LAT | 2015            | 24    | 6.0        | 6                  | Legacy Software Dump   |
| FIDE World Bl Team Final | Almaty KAZ | 2024                | 24    | 11.0       | 4                  | Legacy Software Dump   |
| Saint Louis Champions Showdown G10 | Saint Louis USA | 2017 | 24    | 8.0        | 8                  | Legacy Software Dump   |
| Corsican Circuit Final | Bastia FRA | 2016                  | 24    | 6.0        | 2                  | Legacy Software Dump   |
| ch-GBR KO 2018 | London ENG | 2018                          | 24    | 6.0        | 1                  | Legacy Software Dump   |
| 10th London Classic 2018 | London ENG | 2018                | 24    | 6.0        | 1                  | Legacy Software Dump   |
| Niemann-Dubov Raketa m | Moscow RUS | 2025                  | 20    | 5.0        | 11                 | Independent Collection |
