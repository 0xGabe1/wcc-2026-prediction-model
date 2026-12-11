# wcc_match: World Championship 2026 match-winner model

Gukesh D v Javokhir Sindarov, Geneva, 24 Nov – 12 Dec 2026. This is our own model, not a replication.

## Format modelled
From [FIDE's announcement](https://www.fide.com/salesforce-fide-world-championship-match-2026-schedule-format-and-prize-fund-confirmed/):
- 14 classical games (120/40 + 30 min, +30 s from move 41); first to 7.5 wins.
- At 7–7: 4 games 15+10, then 2 games 10+5, then 2 games 3+2, then single 3+2 games with colours reversed until one is decisive. No armageddon.

## Pieces
| File | What |
|---|---|
| `game_model.py` | Per-game W/D/L models. Classical: ordered logit on FIDE standard diff + average, plus age gap, blitz gap, idle months (edge) and both players' 24-month draw tendency (draw band). Rapid/blitz: ordered logit on the FIDE rapid/blitz diff + average. |
| `simulate.py` | Exact match probabilities (score-distribution convolution, closed-form tie-break stages), averaged over the drawing of lots for tie-break colours. Checked against Monte Carlo in `tests/test_simulate.py`. |
| `report.py` | Validation, calibration, final fit, finalists' inputs, match probability, bootstrap range, back-test, Polymarket comparison → `reports/06_match_model.md`. |
| `alternatives.py` | Multinomial logit (Newton's method) and LightGBM vs the ordered logit on the same 2025–26 games, plus each one's match probability → `reports/08_model_comparison.md`. The ordered logit is kept: multinomial ties it, LightGBM is worse. |
| `live.py` | In-match pricing: the match price from the live score, learning this match's drawishness and Gukesh's strength from the games played (Bayesian, priors estimated from elite pairs/events), Polymarket comparison and the fair price after each possible result of the next game. |
| `covid_check.py` | Post-COVID rating lag: junior over-performance by half-year, and training-window variants scored on the same 2025–26 games → `reports/07_covid_era.md`. |

## In-game position model (`features/position_model.py`)
P(W/D/L) from the Stockfish eval (50k nodes, as the engine pilot), the move number and both FIDE ratings,
fitted on the engine pilot's 2024–25 games and tested on 2026 (`reports/12_position_model.md`).
- Eval and rating are **not independent evidence**: adding a pre-game model and an eval-only model as separate
  logits is 28 (×1000 log loss) worse than fitting them jointly. The eval already contains part of the rating edge.
- The rating edge fades as the game goes on (100 points: +0.09 expected score at move 11 with a level eval,
  +0.035 at move 50), but stays large: a stronger player keeps outplaying from equal positions.
- Eval × average rating and |eval| × rating gap add nothing once the eval enters non-linearly (√|eval| plus a
  draw band that narrows with |eval|). With a linear eval they appeared to help, but only as stand-ins for that shape.
- Not compared with Ella Papanek's (SIG) published work: no copy found yet. Record any differences here once it is.
- √|eval| has an infinite slope at 0, so evals wobbling around 0.00 swing the price (game 2, 17...Nd7: −0.03
  moved Sindarov's win chance 0.16 → 0.24). To replace with a shape that is flat at 0.
- Limitations: no clock times (none in the training PGNs; see the clock model below); ratings 2490–2760 for
  90% of games, so conversion skill at lower levels is not tested; decided positions (|eval| > 3) are slightly
  under-confident (draws 3% predicted vs 5–6% actual).

## Clock-aware in-game model (`features/clock_model.py`)
Lichess broadcast games (`pipeline/lichess_broadcast.py`: 14,311 elite classical games with a clock on every
move, nearly all 2023+), train to 2025, test 2026 (`reports/13_clock_model.md`).
- Clocks help, modestly: +4.6 (×1000 log loss, CI +2.6 to +6.6) over eval + rating on all positions, +6.4 on
  moves 30–40. For scale, the rating term is worth ~+68.
- The side with more time per remaining move scores better at the same eval; time trouble makes results
  slightly more decisive. Time trouble × average rating ≈ 0: no sign that stronger players cope better.
- Severe time trouble (< 30 s per remaining move) is only possible in zero-increment events (570 games), and
  there the model predicts far too few draws (0.61 vs 0.77 actual). The WCC has no increment before move 40,
  so live use must cap time trouble at the 30 s/move level (where calibration is good) until a
  zero-increment fit is possible.
- Shares the position model's √|eval| term, which is too steep near 0 (see below).
- Live use (`pipeline.live_engine`, from game 4): `clock_model.clock_probs` applies the WCC control (no
  increment before move 41, 30 s after) and the 30 s/move cap; logged as `fair_clock` next to `fair`. In a
  replay of game 3 it rose to 0.289 in the move-40 scramble (no-clock 0.26; Polymarket 0.30–0.31), see
  `reports/14_game3_book_reaction.md`.

## Maia-3 human-move model (`features/maia_baseline.py`, report 16)
Maia-3 5M (CSSLab; Lichess blitz 2023–25; no clock input) run zero-shot over the same broadcast games and split
as the clock model, via `maia3_eval/` (AGPL, own environment).
- Its draw probability, added to the clock model's draw band, gives +25.8 ×10⁻³ log loss on 2026; its edge adds
  nothing beyond the Stockfish eval. It is not yet in the live pricer.
- Not yet ruled out: material or piece structure explaining the draw signal; rating offsets (Maia uses Lichess
  blitz ratings, we pass FIDE); the larger models; longer fine-tuning.
- Value head fine-tuned on classical games (report 16b, `maia3_eval/finetune.py --stage value`): its draw rate
  is now right (53.8% predicted vs 54.1% actual on 2026; released weights 18%), but as an extra input it gives
  +24.1, no better than the released weights' +25.8. The head only rescales features the combined model was
  already rescaling; new information needs the full fine-tune.
- Full fine-tune on classical games (report 16c, `--stage full --epochs 2`): top-1 move match on 2026 rises from
  50.5% to 53.0%, and as an extra input it gives +28.3, a paired +2.6 ×10⁻³ (95% +0.9 to +4.3) over the released
  weights. Real but small: most of Maia-3's signal was already there. Use these weights if Maia goes live.
- **Difference from the published result:** top-1 move match here is 50.5% with the released weights (53.0% fine-tuned) (elite classical, FIDE 2500–2800);
  the paper reports about 55% for Maia-3 5M on its Lichess blitz test set. Likely reasons: a different population
  and format (classical games played by grandmasters are further from its training data), a different rating
  scale for the inputs, and our positions starting at move 11, after the opening book.

## Data and choices
- Elite classical games (both FIDE ≥ 2600), **2021 onwards**, recency-weighted (2-year half-life); time-format labels from `pipeline/classify_format.py`. Feature windows (e.g. 24-month draw rate) may still look back before 2021; that is not lookahead.
- Why 2021+: FIDE-rated play paused in 2020 while juniors kept improving, so ratings lagged strength in 2021–23 (juniors 16–19 rated 2500+ outscored their rating by ~6 points vs ~3 normally). On 2021+ data the rating-gap coefficient is smaller (0.69 → 0.45 weighted). An age × catch-up-years term did not help and is left out. See `reports/07_covid_era.md`.
- Feature selection: `reports/05_feature_tests.md` (train 2016–2023, test 2024+). Form, rating trend, Glicko-2 and match context showed no reliable gain over FIDE ratings and are left out.
- Rapid/blitz models use games where both players are ≥ 2500 on that list, 2021 onwards (more data; the average-rating term handles level).
- Classifier leak, fixed 3 Dec 2026: the per-day rule had labelled untagged rapid / blitz / armageddon games as
  classical: Global Chess League (incl. its per-team-match broadcast names), Champions Chess Tour events, the
  2025 Speed Chess Championship (tag "60+1" is 1 min + 1 s), Champions Showdown 9LX (Chess960), American Cup
  tiebreaks, and Norway Chess armageddons. Fixes: a pair that meets twice on one day with different results is
  not classical; name rules for those series; hand labels (Norway Chess main/women events excluded whole, since
  dropping only the drawn classical games would bias draw rates). Elite 2021+ training games 8,096 → 7,776
  (draw rate 62.4% → 63.0%); position-model games 6,562 → 6,358. Effects: Gukesh–Sindarov draw band log c
  0.282 → 0.358; position model's avg-rating draw term 0.043 → 0.092, test log loss 0.6113 → 0.6033 (on the
  cleaned test set, so not directly comparable); match after game 6: Gukesh 0.039 → 0.036, game 7 draw
  0.546 → 0.565. Remaining known gap: a knockout's classical game 2 is dropped when a same-day tiebreak follows
  (small; slightly fewer drawn game-2s kept).

## Known limitations
- The 2021 and 2023 World Championship matches are missing from LumbrasGigabase, so the back-test has only 2016, 2018 and 2024.
- No score-dependent behaviour (leader playing safe) in the simulator: the match-context features showed no detectable effect.
- Tie-break models ignore draw tendency and colour-specific form.
- Bootstrap covers classical-model parameter uncertainty only, not rapid/blitz parameters or data errors.

## During the match
```
uv run python -m models.wcc_match.live prepare                     # once, or after a new FIDE list
uv run python -m models.wcc_match.live price --first-white gukesh --results "D D W"
```
Results are W / D / L from Gukesh's side. Set `--first-white` once the lot is drawn (or `--colours` with
14 letters G/S if the schedule doesn't simply alternate). `--no-update` turns off learning from the games.
Priors: a pair's drawishness varies around the model with SD 0.225 in the log draw band (about ±9 points of
draw rate), a player's within-event strength with SD 0.15. Averaging over this uncertainty puts the pre-match
price at 20.5% for Gukesh (19.3% at the point estimate).

## Market biases in the per-game markets (`market_bias.py`, report 15)
Tested on the 92 closed classical per-game Polymarket markets (Candidates 2026, WCC 2026 games 2-5), using
trade prices (the API's minute history is the book midpoint, meaningless in thin books).
- Draws: in liquid games draws happened about 12 pp more often than priced, but the 95% interval includes
  zero. The favourite-longshot slope is about 0.8 with a wide interval, so it is consistent with the
  favourite-longshot bias reported for football and tennis, and with the reverse bias Angelini, De Angelis &
  Singleton (2022) find on Betfair; it cannot tell them apart.
- Moves: no tradable overshoot. Choi & Hui (2014) report overreaction to surprising goals in in-play football,
  with a small profit from fading two minutes later. Here a naive fade at the last trade price shows a similar
  profit (+6c a share at 10c+ moves), but it disappears at executable prices (bid after a rise, ask after a
  fall): fading and following both lose about the spread plus fee. The difference: their prices were
  Betfair's liquid exchange quotes; ours are last trades in thin books, where the trade that makes a move sits
  at the far side of the spread. A like-for-like comparison would need quoted prices.

## Live models against the market, move by move (`backtest.py`, report 18)
Every ply of games 1-13 replayed through the live code (`live_engine --replay`), each decision priced at the
market state strictly before the move would have reached us. Move times are rebuilt from the PGN clocks
(`pipeline/wcc_moves.py`): no public source has per-move wall-clock times.
- Timing: within a game the broadcast delay is flat (game 3 about 79 s, game 13 about 35 s), but late starts
  differ by game (up to 3-4 min), so each game is anchored on Lichess's `finishedAt` plus a 60 s buffer; every
  move we logged live had arrived by then. The time control's 30 s increment is already in the clock after
  move 40 (counting it from move 41 shifted every logged game by 60 s).
- The replay prices each game's final ply from the PGN's result header (`live_engine.game_probs`); those plies
  are dropped, as live the result usually comes later.
- Price source: we recorded the per-game book only in game 13 (games 2, 3, 6: the match book only), so games
  2-13 use taker fills from the data API, with the last taker buy / sell as ask / bid. Using the last fill
  instead let the bid-ask bounce look like the market moving toward the model (5-minute markouts roughly
  halved once removed). On game 13 the proxy's mid is within 2.3c of the book's on average (correlation 0.99;
  0.73 for 5-minute changes), and scores and 5-minute / settlement markouts agree; only the 30-60 s markouts
  differ. Paid order-book history (cryptostruct, about €1 per contract-day) would mainly sharpen the short
  horizons.
- Findings (games 2-13, trades source): the market scores better than every model on log loss (clock +0.047,
  material +0.025, Maia +0.031; intervals include zero; 284 decisions in 11 games where all three outcomes had
  a fresh two-sided price). The market moves about 0.2c for each 1c the model
  moves (slope 0.14-0.22): the models react far more than the market to each move. Gaps of 10c+ are followed
  by markouts toward the model of about 1-2c at 5 minutes and 6-8c to the result, both with intervals across
  zero; gaps under 5c show nothing. A taker trading every 5c+ gap made money to settlement in the point
  estimate, but the intervals span zero and seeing moves 60 s later removes it. One-share-per-signal taker
  P&L is not a strategy: signals within a game are heavily correlated, and 12 games are about 12 data points.
- Shrinking toward the market (logit mid + k (logit model - logit mid)): k chosen leave-one-game-out by log
  loss comes out at 0.1-0.4 (median: clock 0.1, Maia 0.25, material 0.3), i.e. trust about a quarter of each
  disagreement. Held out, the shrunk models score about level with the market (log loss +0.005 to +0.010)
  instead of +0.025 to +0.047. Profit to the result at the mid with no costs (the "perfect fills" question)
  is positive in most cells but every interval spans zero; the best held-out cell (material, 2c threshold,
  taker at bid / ask with fee: +13c a share over 219 trades, interval -1c to +30c) is the one to watch, not
  to trust. The 5-minute markout and the theta-0 at-mid P&L do not change with k: shrinking keeps the gap's
  sign, so only which gaps pass a threshold changes.
- Not yet: sizing and position limits, and the quoting (maker) side, which these data cannot test.
