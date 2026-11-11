# Data audit: time-format signals and elite coverage (2015+)

Correspondence events (`Corr`, `ICCF`) are excluded from everything below.

## Signal coverage by year

| year | games  | has_tc | both_fide_ids | both_elos | full_date | has_round |
|------|--------|--------|---------------|-----------|-----------|-----------|
| 2015 | 449907 | 0.298  | 0.446         | 0.93      | 0.991     | 1.0       |
| 2016 | 453364 | 0.307  | 0.455         | 0.939     | 0.996     | 1.0       |
| 2017 | 464882 | 0.321  | 0.468         | 0.942     | 0.996     | 1.0       |
| 2018 | 452234 | 0.337  | 0.488         | 0.946     | 0.996     | 1.0       |
| 2019 | 454366 | 0.378  | 0.498         | 0.939     | 0.996     | 1.0       |
| 2020 | 260087 | 0.209  | 0.335         | 0.921     | 0.999     | 1.0       |
| 2021 | 282941 | 0.352  | 0.419         | 0.868     | 0.996     | 1.0       |
| 2022 | 313202 | 0.52   | 0.552         | 0.908     | 0.998     | 1.0       |
| 2023 | 294267 | 0.659  | 0.696         | 0.911     | 0.998     | 1.0       |
| 2024 | 398850 | 0.635  | 0.786         | 0.903     | 0.998     | 1.0       |
| 2025 | 417390 | 0.755  | 0.799         | 0.893     | 0.982     | 1.0       |
| 2026 | 353052 | 0.689  | 0.791         | 0.783     | 0.927     | 1.0       |

## Parsed TimeControl by source

| Source                         | games   | classical | rapid | blitz | unknown |
|--------------------------------|---------|-----------|-------|-------|---------|
| Legacy Software Dump           | 2597948 | 0.655     | 0.043 | 0.024 | 0.278   |
| Independent Collection         | 1450699 | 0.004     | 0.002 | 0.0   | 0.994   |
| LichessBroadcastAPI            | 372172  | 0.265     | 0.114 | 0.088 | 0.533   |
| GreekBase                      | 48889   | 0.069     | 0.0   | 0.002 | 0.929   |
| Historical Archive             | 34946   | 0.002     | 0.0   | 0.0   | 0.998   |
| DanBase                        | 34272   | 0.0       | 0.0   | 0.0   | 1.0     |
| Britbase                       | 17665   | 0.074     | 0.0   | 0.035 | 0.89    |
| SchachverbandRuhrgebiet        | 17073   | 0.0       | 0.0   | 0.0   | 1.0     |
| Community Project              | 8610    | 0.0       | 0.0   | 0.0   | 1.0     |
| Federscacchi                   | 7599    | 0.037     | 0.0   | 0.0   | 0.963   |
| ChessScotland                  | 2615    | 0.0       | 0.0   | 0.0   | 1.0     |
| VargaCsabaZoltan               | 1168    | 0.136     | 0.0   | 0.0   | 0.864   |
| NiedersächsischerSchachverband | 369     | 0.0       | 0.0   | 0.0   | 1.0     |
| NiederrheinischerSchachverband | 366     | 0.0       | 0.0   | 0.0   | 1.0     |
| CanadianChessFederation        | 151     | 0.007     | 0.0   | 0.0   | 0.993   |

## Event-name keywords

| keyword    | share_of_games |
|------------|----------------|
| rapid      | 0.0396         |
| blitz      | 0.038          |
| blindfold  | 0.0006         |
| tiebreak   | 0.0003         |
| armageddon | 0.0001         |
| simul      | 0.0001         |
| chess960   | 0.0            |
| corr       | 0.0            |
| online     | 0.0            |

## Games per player per day vs parsed TimeControl

`games_per_day` = most games either player played that date.

| games_per_day_bucket | games   | tc_classical | tc_rapid | tc_blitz | tc_unknown |
|----------------------|---------|--------------|----------|----------|------------|
| 1                    | 1960152 | 973757       | 6485     | 1417     | 978493     |
| 11+                  | 460778  | 1087         | 6283     | 34956    | 418452     |
| 2                    | 1164249 | 677652       | 10727    | 1514     | 474356     |
| 3-5                  | 443246  | 119276       | 72741    | 10052    | 241177     |
| 6-10                 | 517600  | 11853        | 56324    | 46658    | 402765     |

## Is the literal `Classical` / `Rapid` / `Blitz` tag trustworthy?

Share of games in each games-per-day bucket, by tag value and source (≥1000 games).

| TimeControl | Source               | games   | gpd_1 | gpd_2 | gpd_3-5 | gpd_6-10 | gpd_11+ |
|-------------|----------------------|---------|-------|-------|---------|----------|---------|
| Blitz       | Legacy Software Dump | 61477   | 0.008 | 0.013 | 0.077   | 0.476    | 0.426   |
| Classical   | Legacy Software Dump | 1672995 | 0.547 | 0.384 | 0.064   | 0.005    | 0.0     |
| Classical   | GreekBase            | 2690    | 0.8   | 0.187 | 0.013   | 0.0      | 0.0     |
| Classical   | Britbase             | 1240    | 0.672 | 0.304 | 0.024   | 0.0      | 0.0     |
| Rapid       | Legacy Software Dump | 107204  | 0.043 | 0.067 | 0.497   | 0.375    | 0.017   |

## Finalists: name spellings

| name               | fide_id  | len  |
|--------------------|----------|------|
| Gukesh D           | 46616543 | 1725 |
| Sindarov, Javokhir | 14205483 | 791  |
| Sindarov, Javokhir | null     | 741  |
| Gukesh, Dommaraju  | null     | 98   |
| Gukesh D           | null     | 7    |
| Gukesh             | null     | 1    |
| Sindarov Javohir   | null     | 1    |

## Finalists: games by year

| finalist | year | games | tc_classical | tc_rapid_blitz | tc_unknown | by_fide_id |
|----------|------|-------|--------------|----------------|------------|------------|
| Gukesh   | 2015 | 9     | 8            | 0              | 1          | 1.0        |
| Gukesh   | 2016 | 35    | 13           | 0              | 22         | 1.0        |
| Gukesh   | 2017 | 83    | 47           | 0              | 36         | 1.0        |
| Gukesh   | 2018 | 202   | 107          | 2              | 93         | 1.0        |
| Gukesh   | 2019 | 215   | 84           | 0              | 131        | 1.0        |
| Gukesh   | 2020 | 114   | 0            | 9              | 105        | 1.0        |
| Gukesh   | 2021 | 266   | 43           | 0              | 223        | 1.0        |
| Gukesh   | 2022 | 199   | 56           | 7              | 136        | 1.0        |
| Gukesh   | 2023 | 234   | 23           | 75             | 136        | 1.0        |
| Gukesh   | 2024 | 158   | 48           | 27             | 83         | 1.0        |
| Gukesh   | 2025 | 201   | 0            | 43             | 158        | 1.0        |
| Gukesh   | 2026 | 94    | 35           | 39             | 20         | 1.0        |
| Sindarov | 2015 | 85    | 41           | 1              | 43         | 1.0        |
| Sindarov | 2016 | 63    | 8            | 4              | 51         | 1.0        |
| Sindarov | 2017 | 87    | 42           | 0              | 45         | 1.0        |
| Sindarov | 2018 | 121   | 25           | 0              | 96         | 1.0        |
| Sindarov | 2019 | 118   | 52           | 16             | 50         | 1.0        |
| Sindarov | 2020 | 98    | 11           | 7              | 80         | 1.0        |
| Sindarov | 2021 | 82    | 25           | 5              | 52         | 1.0        |
| Sindarov | 2022 | 113   | 30           | 46             | 37         | 1.0        |
| Sindarov | 2023 | 142   | 25           | 21             | 96         | 1.0        |
| Sindarov | 2024 | 223   | 40           | 61             | 122        | 1.0        |
| Sindarov | 2025 | 179   | 31           | 59             | 89         | 1.0        |
| Sindarov | 2026 | 153   | 18           | 59             | 76         | 1.0        |

## Finalists: head-to-head

| date       | Event                      | White              | Black              | Result  | TimeControl | tc_format | games_per_day |
|------------|----------------------------|--------------------|--------------------|---------|-------------|-----------|---------------|
| 2018-02-04 | 14th Moscow Open A 2018    | Gukesh D           | Sindarov, Javokhir | 0-1     | null        | unknown   | 1             |
| 2022-05-22 | 5th Sharjah Masters 2022   | Sindarov, Javokhir | Gukesh D           | 1-0     | Classical   | classical | 1             |
| 2026-01-17 | Tata Steel Chess Masters   | Sindarov, Javokhir | Gukesh D           | 1/2-1/2 | null        | unknown   | 12            |
| 2026-05-04 | Super Rapid & Blitz Poland | Sindarov, Javokhir | Gukesh D           | 0-1     | 25+10       | rapid     | 8             |
| 2026-05-07 | Super Rapid & Blitz Poland | Gukesh D           | Sindarov, Javokhir | 0-1     | 5+2         | blitz     | 13            |
| 2026-05-07 | Super Rapid & Blitz Poland | Sindarov, Javokhir | Gukesh D           | 1-0     | 5+2         | blitz     | 13            |

## Elite coverage (avg Elo ≥ 2650)

| year | games | events | tc_classical | tc_rapid_blitz | tc_unknown | gpd_1 | draw_rate |
|------|-------|--------|--------------|----------------|------------|-------|-----------|
| 2015 | 4524  | 358    | 0.103        | 0.003          | 0.894      | 0.506 | 0.498     |
| 2016 | 4536  | 289    | 0.04         | 0.008          | 0.952      | 0.41  | 0.478     |
| 2017 | 5345  | 283    | 0.079        | 0.035          | 0.886      | 0.428 | 0.507     |
| 2018 | 4158  | 278    | 0.129        | 0.042          | 0.829      | 0.408 | 0.503     |
| 2019 | 5298  | 238    | 0.084        | 0.087          | 0.829      | 0.372 | 0.501     |
| 2020 | 2975  | 171    | 0.026        | 0.016          | 0.958      | 0.118 | 0.399     |
| 2021 | 3647  | 178    | 0.06         | 0.12           | 0.82       | 0.145 | 0.411     |
| 2022 | 3461  | 211    | 0.073        | 0.175          | 0.752      | 0.212 | 0.434     |
| 2023 | 4601  | 243    | 0.069        | 0.155          | 0.776      | 0.243 | 0.427     |
| 2024 | 5221  | 343    | 0.106        | 0.206          | 0.688      | 0.239 | 0.419     |
| 2025 | 4343  | 386    | 0.108        | 0.28           | 0.612      | 0.309 | 0.442     |
| 2026 | 1953  | 255    | 0.203        | 0.592          | 0.205      | 0.14  | 0.408     |

## Largest elite events with no TimeControl

| event_key                                          | games | median_gpd | source                 |
|----------------------------------------------------|-------|------------|------------------------|
| World Blitz 2017 | Riyadh KSA | 2017               | 623   | 11.0       | Legacy Software Dump   |
| World Blitz 2015 | Berlin GER | 2015               | 470   | 10.0       | Legacy Software Dump   |
| World Blitz 2019 | Moscow RUS | 2019               | 462   | 12.0       | Legacy Software Dump   |
| World Rapid 2017 | Riyadh KSA | 2017               | 461   | 5.0        | Independent Collection |
| World Blitz 2016 | Doha QAT | 2016                 | 430   | 12.0       | Legacy Software Dump   |
| World Blitz 2018 | St Petersburg RUS | 2018        | 373   | 12.0       | Legacy Software Dump   |
| World Rapid 2015 | Berlin GER | 2015               | 344   | 5.0        | Legacy Software Dump   |
| World Rapid 2019 | Moscow RUS | 2019               | 333   | 5.0        | Legacy Software Dump   |
| 8th FIDE World Cup | Baku AZE | 2015               | 326   | 1.0        | Legacy Software Dump   |
| World Rapid 2016 | Doha QAT | 2016                 | 297   | 5.0        | Legacy Software Dump   |
| 10th FIDE World Cup | Khanty-Mansiysk RUS | 2019   | 296   | 1.0        | Legacy Software Dump   |
| 9th FIDE World Cup | Tbilisi GEO | 2017            | 287   | 2.0        | Legacy Software Dump   |
| Bullet Chess Winners 2024 | chess.com INT | 2024   | 287   | 35.0       | Legacy Software Dump   |
| World Rapid 2018 | St Petersburg RUS | 2018        | 282   | 5.0        | Legacy Software Dump   |
| PRO League Group Stage | chess.com INT | 2019      | 279   | 5.0        | Legacy Software Dump   |
| FIDE Grand Swiss | Douglas | 2023                  | 259   | 1.0        | Britbase               |
| Bullet Chess Winners 2023 | chess.com INT | 2023   | 251   | 24.0       | Legacy Software Dump   |
| Meltwater Tour Final 2021 | chess24.com INT | 2021 | 246   | 4.0        | Legacy Software Dump   |
| IMSA Blitz 2016 | Huai'an CHN | 2016               | 241   | 10.0       | Legacy Software Dump   |
| PRO League Group Stage | chess.com INT | 2020      | 236   | 4.0        | Legacy Software Dump   |
| Bullet Chess Losers 2024 | chess.com INT | 2024    | 217   | 47.0       | Legacy Software Dump   |
| PRO League Group Stage | chess.com INT | 2018      | 197   | 4.0        | Legacy Software Dump   |
| 42nd Olympiad 2016 | Baku AZE | 2016               | 195   | 1.0        | Legacy Software Dump   |
| FIDE Grand Swiss 2025 | Lichess | 2025             | 186   | 1.0        | LichessBroadcastAPI    |
| CGC KO 2022 | chess.com INT | 2022                 | 165   | 4.0        | Legacy Software Dump   |
| Eurasian Blitz Chess Cup | Almaty KAZ | 2016       | 162   | 9.0        | Legacy Software Dump   |
| Speed Chess Invitational | chess.com INT | 2020    | 151   | 34.0       | Independent Collection |
| PRO League KO Stage 2020 | chess.com INT | 2020    | 146   | 4.0        | Legacy Software Dump   |
| Opera Euro Rapid Prelim | chess24.com INT | 2021   | 134   | 5.0        | Legacy Software Dump   |
| 2nd IMSA Blitz 2017 | Huai'an CHN | 2017           | 132   | 11.5       | Legacy Software Dump   |
