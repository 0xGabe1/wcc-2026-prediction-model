# Chess Prediction → Polymarket

Predict outcomes of chess games, focussing on the World Chess Championship for use in betting markets. Upskill in AI usage for interviews/ life 

Current phase: replicate published / Kaggle chess-outcome models, then evaluate each one against market-implied probabilities.

## Commands
<!-- TODO: fill in with your actual tooling -->
- Install: `uv sync`
- Tests: `uv run pytest -q`
- Lint/format: `uv run ruff check . && uv run ruff format .`
- Run a model eval: `uv run python -m eval.run --model <name>`

## Layout
<!-- TODO: adjust to match the repo -->
- `data/raw/`: downloaded source data (game dumps, Polymarket snapshots). **Read-only: never modify or delete.**
- `data/processed/`: derived datasets, rebuilt by the pipeline scripts
- `models/<name>/`: one folder per replicated model, with a `README.md` citing the source paper or notebook
- `eval/`: shared evaluation harness (all models are scored the same way)
- `notebooks/`: exploration only; nothing in here is imported by other code

## Conventions
- Each model outputs P(white win), P(draw), P(black win), and the three must sum to 1.
- Pin random seeds. Results must be reproducible from a clean checkout.

## Correctness rules (non-negotiable)
- **No lookahead.** Features for a game may only use information available before that game starts (e.g. ratings *as of* the game date, not current ratings).
- **Time-based splits only.** Never shuffle-split games across time.
- Compare models to the market with log loss and Brier score on the *same* set of games and timestamps. Convert prices to implied probabilities and note how the overround / vig is handled.
- When replicating a paper, record any place our numbers differ from the published ones, and why, in that model's README.

## Workflow
- For anything beyond a small fix: explore → plan → implement → test → commit.
- A task is done only when tests pass. Paste the test output; don't just say it passed.
- Never commit secrets. API keys live in `.env` (gitignored).
- Ask before adding a new dependency.
