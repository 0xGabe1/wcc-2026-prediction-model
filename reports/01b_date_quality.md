# Date quality: events with 3+ rounds on one date

Classical events play at most 2 rounds a day. Correspondence events excluded.

## All years

| evidence                           | games   | events | pct_games |
|------------------------------------|---------|--------|-----------|
| ok (≤2 rounds/date)                | 9069058 | 245091 | 70.09     |
| no date                            | 2670203 | 204354 | 20.64     |
| 3+ rounds, format unknown          | 587757  | 12203  | 4.54      |
| 3+ rounds, fast event              | 450826  | 4955   | 3.48      |
| 3+ rounds, classical → dates wrong | 161709  | 3689   | 1.25      |

## 2015+

| evidence                           | games   | events | pct_games |
|------------------------------------|---------|--------|-----------|
| ok (≤2 rounds/date)                | 3745239 | 76368  | 81.51     |
| 3+ rounds, fast event              | 406849  | 4182   | 8.86      |
| 3+ rounds, format unknown          | 248909  | 3385   | 5.42      |
| 3+ rounds, classical → dates wrong | 145028  | 3299   | 3.16      |
| no date                            | 48517   | 2145   | 1.06      |

## Elite (avg Elo ≥ 2650), 2015+

| evidence                           | games | events | pct_games |
|------------------------------------|-------|--------|-----------|
| ok (≤2 rounds/date)                | 25977 | 2355   | 51.89     |
| 3+ rounds, fast event              | 18194 | 632    | 36.34     |
| 3+ rounds, format unknown          | 5230  | 303    | 10.45     |
| no date                            | 506   | 77     | 1.01      |
| 3+ rounds, classical → dates wrong | 155   | 16     | 0.31      |

## By source, 2015+

| Source                         | games   | classical_dates_wrong | unknown_multi_round | pct_wrong | pct_unknown_multi |
|--------------------------------|---------|-----------------------|---------------------|-----------|-------------------|
| Legacy Software Dump           | 2597948 | 117698                | 80132               | 4.53      | 3.08              |
| LichessBroadcastAPI            | 372172  | 26223                 | 85126               | 7.05      | 22.87             |
| Independent Collection         | 1450699 | 1061                  | 74151               | 0.07      | 5.11              |
| GreekBase                      | 48889   | 35                    | 3319                | 0.07      | 6.79              |
| Britbase                       | 17665   | 7                     | 586                 | 0.04      | 3.32              |
| VargaCsabaZoltan               | 1168    | 3                     | 0                   | 0.26      | 0.0               |
| Historical Archive             | 34946   | 1                     | 3220                | 0.0       | 9.21              |
| Community Project              | 8610    | 0                     | 217                 | 0.0       | 2.52              |
| SchachverbandRuhrgebiet        | 17073   | 0                     | 16                  | 0.0       | 0.09              |
| DanBase                        | 34272   | 0                     | 1771                | 0.0       | 5.17              |
| CanadianChessFederation        | 151     | 0                     | 1                   | 0.0       | 0.66              |
| NiederrheinischerSchachverband | 366     | 0                     | 0                   | 0.0       | 0.0               |
| ChessScotland                  | 2615    | 0                     | 158                 | 0.0       | 6.04              |
| Federscacchi                   | 7599    | 0                     | 212                 | 0.0       | 2.79              |
| NiedersächsischerSchachverband | 369     | 0                     | 0                   | 0.0       | 0.0               |

## Largest elite events with confirmed wrong dates

| event_key                                                                 | games | distinct_dates | rounds | source               |
|---------------------------------------------------------------------------|-------|----------------|--------|----------------------|
| FIDE World Cup 2025 | Lichess | 2025                                      | 53    | 6              | 22     | LichessBroadcastAPI  |
| 2026 Norway Chess Open | Oslo, NO | 2026                                  | 38    | 1              | 18     | LichessBroadcastAPI  |
| Unknown | Unknown | 2025                                                  | 16    | 13             | 9      | LichessBroadcastAPI  |
| American Cup Upper Bracket | Lichess | 2026                               | 9     | 1              | 4      | LichessBroadcastAPI  |
| Saint Louis Masters | Lichess | 2026                                      | 6     | 1              | 6      | LichessBroadcastAPI  |
| TePe Sigeman Chess Tournament 2026 | Elite Plaza Hotel, Gustav Adolfs ... | 6     | 2              | 6      | LichessBroadcastAPI  |
| TePe Sigeman & Co Chess Tournament 2024 | Elite Plaza Hotel, Gustav Ad... | 5     | 1              | 5      | LichessBroadcastAPI  |
| 105th British Championships | Hull City Hall, Hull | 2018                 | 4     | 3              | 3      | Legacy Software Dump |
| Salem Saleh Vs Awonder Liang Battle Of Minds Classical | Lichess | 202... | 4     | 1              | 4      | LichessBroadcastAPI  |
| Aktobe Open 2026 Vladimir Dvorkovich Memorial Masters | Lichess | 2026    | 3     | 1              | 3      | LichessBroadcastAPI  |
| 2016 British Chess Championships | Bournemouth Pavilions, Bournemouth ... | 3     | 3              | 3      | Legacy Software Dump |
| 104th British Championships | Venue Cymru, Llandudno | 2017               | 3     | 3              | 3      | Legacy Software Dump |
| 2026 President's Cup: National College Chess Championship | Lichess | ... | 2     | 1              | 2      | LichessBroadcastAPI  |
| XIII American Continental Classical Championship 2018 | Hotel Regency ... | 1     | 1              | 1      | Legacy Software Dump |
| 9th CSC London Chess Classic | Olympia Conference Centre, London | 201... | 1     | 1              | 1      | Legacy Software Dump |

## Largest elite events with 3+ rounds/date and unknown format

| event_key                                           | games | distinct_dates | rounds | source                 |
|-----------------------------------------------------|-------|----------------|--------|------------------------|
| Speed Chess Invitational | chess.com INT | 2020     | 151   | 1              | 4      | Legacy Software Dump   |
| Skilling Open Prelim | chess24.com INT | 2020       | 129   | 3              | 15     | Legacy Software Dump   |
| Magnus Carlsen Inv Prelim | chess24.com INT | 2021  | 125   | 3              | 15     | Legacy Software Dump   |
| Speed Chess Super Swiss | chess.com INT | 2020      | 123   | 1              | 14     | Independent Collection |
| AI Cup Play-In 2023 | chess.com INT | 2023          | 122   | 1              | 9      | Legacy Software Dump   |
| Chessable Masters Play-In | chess.com INT | 2023    | 121   | 1              | 9      | Legacy Software Dump   |
| Chessable Masters Play-In | chess.com INT | 2024    | 120   | 1              | 9      | Legacy Software Dump   |
| NIC Classic Prelim 2021 | chess24.com INT | 2021    | 112   | 3              | 15     | Legacy Software Dump   |
| Julius Baer Play-In 2023 | chess.com INT | 2023     | 107   | 1              | 9      | Legacy Software Dump   |
| Goldmoney Asian Prelim | chess24.com INT | 2021     | 103   | 3              | 15     | Legacy Software Dump   |
| Speed Super Swiss KO 2020 | chess.com INT | 2020    | 103   | 1              | 4      | Legacy Software Dump   |
| Global Chess League | London, United Kingdom | 2024 | 97    | 8              | 27     | LichessBroadcastAPI    |
| Airthings Masters Prelim | chess24.com INT | 2022   | 97    | 4              | 15     | Legacy Software Dump   |
| Julius Baer GenCup Prelim | chess24.com INT | 2022  | 97    | 4              | 15     | Legacy Software Dump   |
| Chessable Masters Prelim | chess24.com INT | 2022   | 93    | 4              | 15     | Legacy Software Dump   |
