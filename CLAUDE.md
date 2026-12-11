# Chess Prediction → Polymarket

Model the 2026 World Chess Championship (Gukesh D v Javokhir Sindarov, Geneva, from 24 Nov 2026) and bet on
the match-winner market on Polymarket / Kalshi. Also a project for upskilling in AI tooling (Claude Code).

Current phase: the pre-match model, live pricer and market tooling are built. During the match: price each
game with `live`, record both order books, then study how each venue reacts to results.

## Commands
- Install: `uv sync`
- Tests: `uv run pytest -q`
- Lint/format: `uv run ruff check . && uv run ruff format .`
- Match model report: `uv run python -m models.wcc_match.report` → `reports/06_match_model.md`
- Live price: `uv run python -m models.wcc_match.live price --first-white gukesh --results "D W"`
  (run `live prepare` after a new FIDE list; results are W/D/L from Gukesh's side)
- Order-book recorder (game days): `caffeinate -dims uv run python -m pipeline.live_recorder --every 20 --hours 7 --fair <p>`
- Game day, three terminals (each found by game number; see each docstring):
  `caffeinate -dims uv run python -m pipeline.live_engine --game 13` (clock, material and Maia-3 models after every move),
  `caffeinate -dims uv run python -m pipeline.live_stream record --game 13 --hours 7` (game + match order books),
  `uv run python -m pipeline.live_table --game 13 --watch 30` (→ `data/processed/live/g13_{models,market,joined}.parquet`).
  Refit the material / Maia models with `uv run python -m features.live_models fit`.
- Stream book + moves (game days): `caffeinate -dims uv run python -m pipeline.live_stream record --round <lichess round id> --hours 7`; afterwards `pipeline.live_stream report <log>` gives book reaction delays per move
- Live trader, per-game markets (dry run unless `--live`; `touch STOP` to stop): `caffeinate -dims uv run python -m pipeline.live_trader --game <n> [--live --budget 100]`; needs `POLY_PRIVATE_KEY`, `POLY_SIGNATURE_TYPE`, `POLY_FUNDER` in `.env` for live
- Per-game market history (all closed classical game markets: trades + taker prints): `uv run python -m pipeline.game_markets`; draw-level and overshoot tests: `uv run python -m models.wcc_match.market_bias` → `reports/15_market_bias.md`
- Live-model backtest (games 1-13, report 18): `uv run python -m pipeline.wcc_moves fetch` then `build` (move times
  rebuilt from PGN clocks), replay each game with `uv run python -m pipeline.live_engine --game <n> --replay
  --log data/processed/backtest/engine/g<NN>.jsonl`, then `uv run python -m models.wcc_match.backtest` → `reports/18_live_backtest.md`
- Market data: `uv run python -m pipeline.polymarket` (holders, trades, book) and `pipeline.price_history` (minute prices)
- Every script's docstring has its full usage.

## Layout
- `data/raw/`: source data (LumbrasGigabase PGN, FIDE monthly lists, Polymarket/Kalshi snapshots, live order-book logs). **Read-only: never modify or delete.**
- `data/processed/`: derived datasets, rebuilt by the pipeline scripts
- `pipeline/`: data building (PGN → Parquet, FIDE lists, time-format classifier, moves) and market data collection
- `features/`: pure feature code (ratings, Glicko-2, player features, outcome model, engine accuracy)
- `models/wcc_match/`: game model, match simulator, live pricer, market analysis; its `README.md` records modelling choices and limitations
- `reports/`: numbered write-ups, one per analysis step (`00_` … `11_`)
- `tests/`: pytest suite, one file per module
- `notebooks/`: exploration only; nothing in here is imported by other code

## Conventions
- Game models output P(white win), P(draw), P(black win), and the three must sum to 1.
- Training data: elite classical games from **2021 onwards** (post-COVID rating lag; see `reports/07_covid_era.md`).
- Pin random seeds. Results must be reproducible from a clean checkout.

## Correctness rules (non-negotiable)
- **No lookahead.** Features for a game may only use information available before that game starts (e.g. ratings *as of* the game date, not current ratings).
- **Time-based splits only.** Never shuffle-split games across time.
- Compare models to the market with log loss and Brier score on the *same* set of games and timestamps. Convert prices to implied probabilities and note how the overround / vig and taker fees are handled.
- When a result is compared with a published one, record any difference, and why, in the model's README.

## Workflow
- For anything beyond a small fix: explore → plan → implement → test → commit.
- A task is done only when tests pass. Paste the test output; don't just say it passed.
- Never commit secrets. API keys live in `.env` (gitignored).
- Ask before adding a new dependency.
