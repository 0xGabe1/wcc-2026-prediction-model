# Pricing the 2026 World Chess Championship

A model of the 2026 World Chess Championship match (Gukesh D v Javokhir Sindarov, Geneva, from 24 Nov 2026),
built end to end. It compares the model with the prediction markets on Polymarket and Kalshi, and includes
tooling to price and trade the match live, game by game.

The project covers the whole path, from a raw 13-million-game PGN database to an order-routing bot:

- **Data engineering:** PGN → Parquet with Polars, FIDE monthly rating lists, a rule-based time-format
  classifier (classical / rapid / blitz) for games whose time control is missing, and duplicate and
  player-identity cleanup.
- **Modelling:** per-game win/draw/loss models, an exact match simulator with the real tie-break format, and
  in-game models driven by the Stockfish evaluation and the players' clocks.
- **Market microstructure:** who trades the market, lead-lag between venues, how fast the order book reacts to
  moves, and whether the per-game markets misprice draws.
- **Live tooling:** a recorder for order books and moves, a live engine pricer, and a trader for the per-game
  markets (dry run by default, kill switch, Telegram alerts).

## Results

| Question | Answer | Report |
|---|---|---|
| Best per-game model? | Ordered logit on the FIDE rating gap plus age, blitz gap, inactivity and each player's 24-month draw tendency. It beats the rating-only baseline by 17.5 ×10⁻³ log loss (95% CI 11.3–23.8) on unseen 2025–26 elite games. | [06](reports/06_match_model.md) |
| Does a more flexible model help? | No. Multinomial logit ties it; LightGBM is worse (−6 ×10⁻³) on the same games. | [08](reports/08_model_comparison.md) |
| Do our own Glicko-2 ratings beat FIDE's? | No. FIDE Elo predicts better on the test years, so the model uses FIDE. | [04](reports/04_model_comparison.md) |
| Pre-match probability that Gukesh wins | 19.1%, while the markets priced him at about 24% in mid-November. | [06](reports/06_match_model.md), [10](reports/10_market.md) |
| Which venue leads price discovery? | Kalshi, modestly: about 63–67% of price discovery at 15–240 min horizons (error-correction model on 266k aligned minutes). The two venues are usually within 2¢. | [11](reports/11_lead_lag.md) |
| Does the book react to individual moves? | No. Within 5–60 s of a move, quote changes are no more frequent than in random windows. The market repriced in slow steps, minutes later. | [14](reports/14_game3_book_reaction.md) |
| Do per-game markets underprice draws? | Suggestive but not established: +11.6 pp (95% CI −2.7 to +25.1) over 38 liquid games. Fading large moves is not profitable after the spread. | [15](reports/15_market_bias.md) |
| Does the clock matter beyond the engine eval? | Yes, modestly: +5.6 ×10⁻³ log loss overall and +8.0 in the run-up to move 40. | [13](reports/13_clock_model.md) |
| Does a human-move model (Maia-3) help? | Yes, a lot more than the clock: adding Maia-3's draw probability to the live model gives +25.8 ×10⁻³ (95% CI 23.0–28.5) on unseen 2026 games. Off the shelf it is badly calibrated for classical chess; it only helps as an extra input. Material explains under half of it (report 17). | [16](reports/16_maia_baseline.md), [17](reports/17_tension_material.md) |
| Does fine-tuning Maia-3 on classical games help? | A little. Two passes over 26.5M classical positions ($1.39 on a rented GPU) raise move-prediction accuracy on 2026 from 50.5% to 53.0%, and add +2.6 ×10⁻³ (95% CI 0.9–4.3) to the live model over the released weights. | [16b](reports/16b_maia_value_finetune.md), [16c](reports/16c_maia_full_finetune.md) |
| Do material, recent form or position tension help the live model? | Material yes (+11.3 ×10⁻³), form a little (+3.3), tension barely (+0.8): after an only-move position, errors are six times as common, but the eval already carries most of that. | [17](reports/17_tension_material.md) |

Each step has a numbered write-up in [`reports/`](reports/). The modelling choices and known limitations are in
[`models/wcc_match/README.md`](models/wcc_match/README.md).

## Methodology rules

- **No lookahead.** Every feature for a game uses only information available before that game, such as the
  rating list in force on the game date.
- **Time-based splits only:** train on earlier years, test on later ones, with no shuffling across time.
- Models and markets are scored with log loss and Brier score on the same games and timestamps. Market prices
  are normalised for overround, and fees and spread are accounted for in any trading result.
- Training data starts in 2021, because ratings lagged strength after the 2020 freeze in rated play
  ([07](reports/07_covid_era.md)).
- Random seeds are pinned, so results reproduce from a clean checkout.

## Layout

```
pipeline/         data building (PGN, FIDE lists, format classifier, moves) and market data collection
features/         pure feature code: ratings, Glicko-2, player features, outcome/position/clock models
models/wcc_match/ game model, match simulator, live pricer, market analysis
reports/          numbered write-ups, one per analysis step
maia3_eval/       runs the Maia-3 human-move model (AGPL-3.0, own environment; see its README)
tests/            pytest suite, one file per module
data/labels/      hand-labelled event formats (with sources) used by the classifier
```

## Running it

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Stockfish must be on your `PATH` for the
engine-based steps.

```bash
uv sync
uv run pytest -q                                  # 161 tests, run without any data
uv run python -m models.wcc_match.report          # match model → reports/06_match_model.md
uv run python -m models.wcc_match.live price --first-white gukesh --results "D W"
```

Raw data is not committed, because of its size and the source licences. To rebuild `data/raw/`:

- **Games:** [LumbrasGigabase](https://lumbrasgigabase.com/) OTB PGN, downloaded by hand.
- **Ratings:** FIDE monthly lists (`pipeline.fide_download`, then `pipeline.fide_list`).
- **Clocks:** the [Lichess broadcast database](https://database.lichess.org/) (CC BY-SA 4.0), via
  `pipeline.lichess_broadcast`.
- **Markets:** the public Polymarket and Kalshi APIs, no key needed (`pipeline.polymarket`,
  `pipeline.price_history`, `pipeline.game_markets`).

Every script's docstring gives its full usage. Live trading needs Polymarket credentials in a local `.env`,
which is never committed.

## How it was built

This project was also a way to learn AI-assisted development: it was built with
[Claude Code](https://claude.com/claude-code). [`CLAUDE.md`](CLAUDE.md) holds the project rules the agent
worked under: correctness rules, conventions, and the commands it may run.

## License

[MIT](LICENSE), except `maia3_eval/`, which imports Maia-3 and is therefore AGPL-3.0. The licence covers the code
only: the source data keeps its own licences (Lichess broadcast data is CC BY-SA 4.0).
