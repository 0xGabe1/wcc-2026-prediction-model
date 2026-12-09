"""
Game-day tables: the live models (pipeline.live_engine) next to the Polymarket prices (pipeline.live_stream).

Reads the day's raw logs, data/raw/live/<date>_engine.jsonl and <date>_stream.jsonl (append-only; the
tables can always be rebuilt from them), and writes to data/processed/live/:

  g<N>_models.parquet   one row per ply: time, ply, SAN, eval, clocks, material, Maia-3's raw outputs, and
                        Gukesh win / draw / loss + fair match price from each model:
                          clock     the current live model (report 13)
                          material  clock + material (report 17)
                          maia      clock + fine-tuned Maia-3 (reports 16c, 17)
                        Before move 11 (outside the models' range) every model shows the pre-game
                        probabilities; `models_from` says which applied.
  g<N>_market.parquet   one row per change in a quote or a trade: our receive time, the exchange's time,
                        market ("game": outcomes gukesh / draw / sindarov; "match": outcome gukesh), best
                        bid, best ask, mid, last trade. A Yes quote combines the Yes book with the mirror
                        of the No book (match: of Sindarov's book), as in live_stream.
  g<N>_joined.parquet   each market row with the latest model row received before it (as-of join on our
                        receive times, so no row sees a later move), and model minus mid for each model:
                        the game market against P(outcome), the match market against the fair match price.

Prices are Polymarket's own (0-1); no fee or spread adjustment is made here.

Usage:
  uv run python -m pipeline.live_table --game 13                 # today's logs (UTC date)
  uv run python -m pipeline.live_table --game 13 --watch 30      # rebuild every 30 s during the game
  uv run python -m pipeline.live_table --game 13 --date 20261210
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from pipeline.live_stream import gukesh_quote, outcome_quote, tops_from

RAW = Path("data/raw/live")
OUT = Path("data/processed/live")
MODELS = ("clock", "material", "maia")
OUTCOME_PROB = {"gukesh": "win", "draw": "draw", "sindarov": "loss"}


# --------------------------------------------------------------------------- #
# Pure pieces
# --------------------------------------------------------------------------- #
def exchange_ms(msg: dict | list) -> int | None:
    m = msg[0] if isinstance(msg, list) and msg else msg
    ts = m.get("timestamp") if isinstance(m, dict) else None
    return int(ts) if ts not in (None, "") else None


def trades(msg: dict | list) -> Iterator[tuple[str, float]]:
    """(asset id, price) of each trade in a message."""
    for m in msg if isinstance(msg, list) else [msg]:
        if m.get("event_type") == "last_trade_price" and m.get("price") not in (None, ""):
            yield m["asset_id"], float(m["price"])


def market_rows(stream: Iterable[dict]) -> list[dict]:
    """One row per quote change or trade, per market and outcome, from the stream log's rows."""
    tops: dict[str, tuple[float | None, float | None]] = {}
    tokens: dict[str, str] = {}
    game_tokens: dict[str, dict[str, str]] = {}
    yes_of: dict[str, tuple[str, str, bool]] = {}  # asset id -> (market, outcome, is the Yes side)
    quotes: dict[tuple[str, str], tuple[float | None, float | None]] = {}
    last: dict[tuple[str, str], float] = {}
    rows: list[dict] = []
    for r in stream:
        if r["src"] == "meta":
            tokens, game_tokens = r["tokens"], r.get("game_tokens") or {}
            yes_of = {tokens["gukesh"]: ("match", "gukesh", True)}
            yes_of[tokens["sindarov"]] = ("match", "gukesh", False)
            for o, tk in game_tokens.items():
                yes_of[tk["yes"]] = ("game", o, True)
                yes_of[tk["no"]] = ("game", o, False)
            tops, quotes = {}, {}  # a reconnect starts from fresh book snapshots
            continue
        if r["src"] != "poly" or not tokens:
            continue
        msg = r["msg"]
        tops_from(msg, tops)
        changed: set[tuple[str, str]] = set()
        for asset, price in trades(msg):
            if asset in yes_of:
                market, outcome, yes = yes_of[asset]
                last[(market, outcome)] = price if yes else round(1 - price, 4)
                changed.add((market, outcome))
        now = {("match", "gukesh"): gukesh_quote(tops, tokens)} | {
            ("game", o): outcome_quote(tops, tk["yes"], tk["no"]) for o, tk in game_tokens.items()
        }
        for key, q in now.items():
            if q != quotes.get(key):
                quotes[key] = q
                changed.add(key)
        for market, outcome in sorted(changed):
            bid, ask = quotes.get((market, outcome), (None, None))
            rows.append(
                {
                    "t": r["t"],
                    "exchange_ms": exchange_ms(msg),
                    "market": market,
                    "outcome": outcome,
                    "bid": bid,
                    "ask": ask,
                    "mid": None if bid is None or ask is None else (bid + ask) / 2,
                    "last_trade": last.get((market, outcome)),
                }
            )
    return rows


def model_row(e: dict) -> dict:
    """Flatten one engine-log row; outside the models' range every model takes the pre-game values."""
    pre = (e["g_win"], e["g_draw"], e["g_loss"])
    row = {
        k: e.get(k)
        for k in (
            "t", "round", "ply", "san", "cp", "clock_white", "clock_black", "npm", "pawns",
            "queens", "ocb", "maia_p_white", "maia_p_draw", "maia_p_black", "maia_entropy",
        )
    }  # fmt: skip
    row["models_from"] = e["source"] if e.get("g_clock") is None else "models"
    for m in MODELS:
        g, fair = e.get(f"g_{m}"), e.get(f"fair_{m}")
        if e.get("g_clock") is None:  # before move 11: all models on the pre-game probabilities
            g, fair = pre, e["fair"]
        for name, x in zip(("win", "draw", "loss"), g or (None, None, None)):
            row[f"{m}_{name}"] = x
        row[f"{m}_fair"] = fair
    return row


MODEL_SCHEMA = {
    "t": pl.Float64,
    "round": pl.String,
    "ply": pl.Int64,
    "san": pl.String,
    "cp": pl.Int64,
    "clock_white": pl.Float64,
    "clock_black": pl.Float64,
    "npm": pl.Float64,
    "pawns": pl.Int64,
    "queens": pl.Int64,
    "ocb": pl.Int64,
    **{f"maia_{k}": pl.Float64 for k in ("p_white", "p_draw", "p_black", "entropy")},
    "models_from": pl.String,
    **{f"{m}_{k}": pl.Float64 for m in MODELS for k in ("win", "draw", "loss", "fair")},
}
MARKET_SCHEMA = {
    "t": pl.Float64,
    "exchange_ms": pl.Int64,
    "market": pl.String,
    "outcome": pl.String,
    "bid": pl.Float64,
    "ask": pl.Float64,
    "mid": pl.Float64,
    "last_trade": pl.Float64,
}


def joined(market: pl.DataFrame, models: pl.DataFrame) -> pl.DataFrame:
    """Market rows with the latest earlier model row, and model minus mid per model."""
    j = market.sort("t").join_asof(
        models.sort("t").rename({"t": "model_t"}),
        left_on="t",
        right_on="model_t",
        strategy="backward",
    )
    gaps = []
    for m in MODELS:
        prob = pl.when(pl.col("market") == "match").then(pl.col(f"{m}_fair"))
        for outcome, p in OUTCOME_PROB.items():
            prob = prob.when(pl.col("outcome") == outcome).then(pl.col(f"{m}_{p}"))
        gaps.append((prob.otherwise(None) - pl.col("mid")).alias(f"{m}_minus_mid"))
    return j.with_columns(gaps)


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # a line still being written
                continue
    return rows


def build(game: int, date: str, raw: Path = RAW, out: Path = OUT) -> tuple[int, int]:
    stream = read_jsonl(raw / f"{date}_stream.jsonl")
    metas = [r for r in stream if r["src"] == "meta" and r.get("game") == game]
    if not metas:
        raise SystemExit(f"no stream for game {game} in {raw / f'{date}_stream.jsonl'}")
    round_id = metas[-1]["round"]
    engine = [e for e in read_jsonl(raw / f"{date}_engine.jsonl") if e.get("round") == round_id]
    models = pl.DataFrame([model_row(e) for e in engine], schema=MODEL_SCHEMA, orient="row")
    market = pl.DataFrame(market_rows(stream), schema=MARKET_SCHEMA, orient="row")
    out.mkdir(parents=True, exist_ok=True)
    models.write_parquet(out / f"g{game}_models.parquet")
    market.write_parquet(out / f"g{game}_market.parquet")
    joined(market, models).write_parquet(out / f"g{game}_joined.parquet")
    return models.height, market.height


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--game", type=int, required=True)
    ap.add_argument("--date", default=None, help="log date YYYYMMDD (default: today, UTC)")
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--watch", type=float, default=0, help="rebuild every N seconds (0: once)")
    a = ap.parse_args()
    while True:
        date = a.date or datetime.now(UTC).strftime("%Y%m%d")
        n_models, n_market = build(a.game, date, a.raw, a.out)
        print(
            f"{datetime.now():%H:%M:%S}  game {a.game}: {n_models} model rows, {n_market:,} market rows "
            f"-> {a.out}/g{a.game}_*.parquet",
            flush=True,
        )
        if not a.watch:
            return
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
