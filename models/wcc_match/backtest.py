"""
Backtest of the live in-game models against Polymarket, move by move, over the 2026 World Championship.

Question: when a live model disagrees with the market, is the market wrong (an edge) or is the model wrong
(its error, or over- / under-reaction to the eval)? A taker who trades every disagreement pays for both.

Decision points: one per ply, at `seen` from pipeline.wcc_moves (our own arrival of the move where we logged
it, else the rebuilt play time + a cautious delay). The model rows are the live code replayed on the final
PGN (pipeline.live_engine --replay: pre-game probabilities from earlier results only; models fitted on games
to 2025). Each game's final ply is dropped: the replay prices it from the PGN's result header. The market
state is the last observation strictly before `seen`, so no decision sees a later price or move.

Markets and price sources (each reported separately):
  game / book    the per-game market's book (best bid / ask, Yes book combined with the mirrored No book);
                 recorded live for game 13 only
  game / trades  the per-game market's taker fills from Polymarket's data API, games 2-13 (game 1 had no
                 market), in Yes terms. A taker buy fills at the ask, a taker sell at the bid, so the last
                 buy and the last sell stand in for the ask and the bid, and their average for the mid
                 (no price when either is older than STALE). Using the last fill instead would let the
                 bid-ask bounce pass for the market moving toward the model. Checked against the recorded
                 book on game 13 (section 'Trades proxy against the book')
  match / book   the match market's book (Gukesh, combined with the mirrored Sindarov book), recorded live
                 for games 2 (20 s polls), 3, 6 and 13
Models: clock (the live model on game days), material, maia (reports 13, 16c, 17). Model probabilities are
Gukesh win / draw / loss; the game market's outcomes are gukesh / draw / sindarov; the match market is
compared with each model's fair match price.

Metrics:
  scores     log loss and Brier of the three-way game forecast against the result, model vs market at the
             same decision points (market prices normalised to sum to 1: this removes the overround). Each
             game is averaged first; the difference is bootstrapped over games. Per-game market only: the
             match has one outcome for all games, so it cannot be scored this way.
  markouts   gap d = model - market at the decision. Markout at horizon h = sign(d) * (price(t+h) - price(t)),
             in cents: positive when the market then moves toward the model. 'settle' uses the outcome (game)
             or the match price 10 minutes after the game ends (match). beta_h = slope of the price change on
             d: 1 = the market goes all the way to the model, 0 = the gap is noise as far as the price is
             concerned
  reaction   per move, the market's move against the model's move (both from one decision point to the
             next, market measured REACT after each): slope < 1 means the model moves more than the market
  taker      buy when model - ask - fee > theta, sell when bid - fee - model > theta, one share per signal;
             P&L to settlement and markouts against the mid. Fee = rate * p * (1 - p), rate 0.05 (the
             markets' feeSchedule). On the trades source the bid / ask are the last taker sell / buy

Usage:
  uv run python -m models.wcc_match.backtest     # -> reports/18_live_backtest.md
"""

from __future__ import annotations

import io
import itertools
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import chess.pgn
import numpy as np
import polars as pl

from pipeline import live_table
from pipeline.live_stream import gukesh_quote

MOVES = Path("data/processed/backtest/moves.parquet")
ENGINE = Path("data/processed/backtest/engine")
PGNS = Path("data/raw/lichess_wcc")
GAME_MARKETS = Path("data/raw/polymarket_games")
LIVE = Path("data/raw/live")
REPORT = Path("reports/18_live_backtest.md")

MODELS = ("clock", "material", "maia")
OUTCOMES = ("gukesh", "draw", "sindarov")
OUTCOME_PROB = {"gukesh": "win", "draw": "draw", "sindarov": "loss"}
HORIZONS = (30, 60, 120, 300, 600)
STALE = 600.0  # s: an older fill is no price
REACT = 60.0  # s after each decision point, for the reaction slope
SETTLE_MATCH_AFTER = 600.0  # s after the game's end: the match price used as 'settlement'
FEE_RATE = 0.05
THETAS = (0.0, 0.02, 0.05, 0.10)
KS = (0.3, 0.4, 0.5, 0.6, 0.7, 1.0)  # shrinkage scan; 1.0 = the raw model
KS_LOGO = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
SHRINK_THETAS = (0.0, 0.02, 0.05)
GAP_BUCKETS = (0.0, 0.02, 0.05, 0.10, 1.0)
BOOTSTRAP, SEED = 2000, 0
EPS = 1e-6  # s: market rows at exactly `seen` are treated as after it
STREAMS = {2: "20261125.jsonl", 3: "20261126_stream.jsonl", 6: "20261130_stream.jsonl",
           13: "20261210_stream.jsonl"}  # fmt: skip


# --------------------------------------------------------------------------- #
# Pure pieces
# --------------------------------------------------------------------------- #
def fee(p: float | np.ndarray, rate: float = FEE_RATE) -> float | np.ndarray:
    return rate * p * (1 - p)


def gukesh_result(result: str, gukesh_white: bool) -> str:
    """'gukesh', 'draw' or 'sindarov' from a PGN result."""
    if result == "1/2-1/2":
        return "draw"
    white_won = result == "1-0"
    return "gukesh" if white_won == gukesh_white else "sindarov"


def yes_fill(fill: dict) -> tuple[float, int]:
    """(price of the Yes token, +1 if the taker bought Yes / -1 if sold) of one taker fill."""
    p = float(fill["price"])
    yes = fill.get("outcome", "Yes") == "Yes"
    buy = fill["side"] == "BUY"
    return (p if yes else 1 - p), (1 if buy == yes else -1)


def asof(
    decisions: pl.DataFrame, quotes: pl.DataFrame, at: str, by: Sequence[str], suffix: str = ""
) -> pl.DataFrame:
    """Each decision row with the last quote strictly before decisions[at] (same `by` keys)."""
    q = quotes.sort("t").with_columns(pl.col("t").alias(f"quote_t{suffix}"))
    cols = [c for c in q.columns if c not in by and c != "t"]
    q = q.rename({c: f"{c}{suffix}" for c in cols if not c.startswith("quote_t")})
    left = decisions.with_columns((pl.col(at) - EPS).alias("_at")).sort("_at")
    joined = left.join_asof(
        q, left_on="_at", right_on="t", by=list(by), strategy="backward", check_sortedness=False
    )
    return joined.drop("_at", "t")


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-row log loss of three-way probabilities p (n x 3) against outcome indices y."""
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return ((p - onehot) ** 2).sum(axis=1)


def cluster_bootstrap(
    values: np.ndarray, groups: np.ndarray, n: int = BOOTSTRAP, seed: int = SEED
) -> tuple[float, float, float]:
    """Mean of per-group means, and a 95% interval resampling groups."""
    uniq = np.unique(groups)
    means = np.array([values[groups == g].mean() for g in uniq])
    rng = np.random.default_rng(seed)
    boots = rng.choice(means, size=(n, len(means)), replace=True).mean(axis=1)
    return float(means.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of y on x through the origin."""
    den = float((x * x).sum())
    return float((x * y).sum() / den) if den > 0 else float("nan")


def taker_signals(
    p: np.ndarray, bid: np.ndarray, ask: np.ndarray, theta: float, rate: float = FEE_RATE
) -> tuple[np.ndarray, np.ndarray]:
    """Direction (+1 buy Yes, -1 sell Yes, 0 none) and entry price per row."""
    buy_edge = p - ask - fee(ask, rate)
    sell_edge = bid - fee(bid, rate) - p
    side = np.where(buy_edge > theta, 1, np.where(sell_edge > theta, -1, 0))
    entry = np.where(side == 1, ask, np.where(side == -1, bid, np.nan))
    return side, entry


def shrink(p: np.ndarray, q: np.ndarray, k: float) -> np.ndarray:
    """The model shrunk toward the market on the log-odds scale: logit q + k * (logit p - logit q).
    k = 1 is the model, k = 0 the market; the gap keeps its sign for any k > 0."""
    p, q = np.clip(p, 1e-6, 1 - 1e-6), np.clip(q, 1e-6, 1 - 1e-6)
    lq = np.log(q / (1 - q))
    z = lq + k * (np.log(p / (1 - p)) - lq)
    return 1 / (1 + np.exp(-z))


def taker_pnl(side: np.ndarray, entry: np.ndarray, settle: np.ndarray, rate: float = FEE_RATE):
    """P&L per share to settlement, fee included."""
    return side * (settle - entry) - fee(entry, rate)


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def results(pgns: Path = PGNS) -> pl.DataFrame:
    rows = []
    for path in sorted(pgns.glob("game_*.pgn")):
        h = chess.pgn.read_headers(io.StringIO(path.read_text()))
        gw = "Gukesh" in h["White"]
        rows.append(
            {
                "game": int(h["Round"]),
                "gukesh_white": gw,
                "result": gukesh_result(h["Result"], gw),
            }
        )
    return pl.DataFrame(rows)


def model_table(moves: pl.DataFrame, engine: Path = ENGINE) -> pl.DataFrame:
    """One row per ply: seen time and every model's Gukesh W/D/L and fair match price."""
    rows = []
    for path in sorted(engine.glob("g*.jsonl")):
        game = int(path.stem[1:])
        for e in read_jsonl(path):
            r = live_table.model_row(e)
            r["game"] = game
            rows.append(r)
    models = pl.DataFrame(rows, schema_overrides=live_table.MODEL_SCHEMA).drop("t", "round")
    m = moves.select("game", "ply", pl.col("san").alias("pgn_san"), "seen", "seen_from")
    out = models.join(m, on=["game", "ply"], how="inner")
    bad = out.filter(pl.col("san") != pl.col("pgn_san"))
    if bad.height:
        raise ValueError(f"replay and PGN disagree on {bad.height} plies")
    # The replay prices the final ply from the PGN's result header (live_engine.game_probs); live, the
    # result usually comes later (resignation thinking time), so that ply would leak the outcome.
    last = pl.col("ply") == pl.col("ply").max().over("game")
    return out.filter(~last).drop("pgn_san").sort("game", "ply")


def game_trades(markets: Path = GAME_MARKETS) -> pl.DataFrame:
    """Taker fills of the per-game markets, in Yes terms, keyed by game and outcome (gukesh/draw/sindarov)."""
    rows = []
    for folder in sorted(markets.glob("chess-*-2026-1[12]-*-r*")):
        if folder.name.endswith(".partial"):
            continue
        event = json.loads((folder / "event.json").read_text())
        game = int(folder.name.rsplit("-r", 1)[1])
        gukesh_white = event["title"].startswith("Gukesh")
        colour = {"white": "gukesh" if gukesh_white else "sindarov", "draw": "draw"}
        colour["black"] = "sindarov" if gukesh_white else "gukesh"
        for who, outcome in colour.items():
            for fill in json.loads((folder / f"taker_{who}.json").read_text()):
                price, taker = yes_fill(fill)
                rows.append(
                    {
                        "game": game,
                        "outcome": outcome,
                        "t": float(fill["timestamp"]),
                        "price": price,
                        "taker": taker,
                        "size": float(fill["size"]),
                    }
                )
    return pl.DataFrame(rows).sort("game", "outcome", "t")


def trade_quotes(trades: pl.DataFrame) -> pl.DataFrame:
    """Estimated quotes from fills: after each fill, the last taker buy (ask), the last taker sell (bid),
    their mean (mid) and the time of the older of the two (`older_t`, for staleness)."""
    by = ["game", "outcome"]
    return (
        trades.sort(*by, "t")
        .with_columns(
            pl.when(pl.col("taker") == 1).then(pl.col("price")).alias("ask"),
            pl.when(pl.col("taker") == 1).then(pl.col("t")).alias("ask_t"),
            pl.when(pl.col("taker") == -1).then(pl.col("price")).alias("bid"),
            pl.when(pl.col("taker") == -1).then(pl.col("t")).alias("bid_t"),
        )
        .with_columns(pl.col("ask", "ask_t", "bid", "bid_t").forward_fill().over(by))
        .drop_nulls(["ask", "bid"])
        .with_columns(
            ((pl.col("bid") + pl.col("ask")) / 2).alias("mid"),
            pl.min_horizontal("ask_t", "bid_t").alias("older_t"),
        )
        .select("t", *by, "bid", "ask", "mid", "older_t")
    )


def stream_quotes(game: int, live: Path = LIVE) -> pl.DataFrame:
    """Book quotes (bid / ask / mid) of one game's recorded markets: market 'game' and / or 'match'."""
    path = live / STREAMS[game]
    if game == 2:  # 20 s polls of the match market (pipeline.live_recorder)
        rows = []
        for r in read_jsonl(path):
            tops = {
                who: (
                    r["poly"][who]["bids"][0][0] if r["poly"][who]["bids"] else None,
                    r["poly"][who]["asks"][0][0] if r["poly"][who]["asks"] else None,
                )
                for who in ("gukesh", "sindarov")
            }
            bid, ask = gukesh_quote(tops, {"gukesh": "gukesh", "sindarov": "sindarov"})
            rows.append(
                {"t": r["t"], "market": "match", "outcome": "gukesh", "bid": bid, "ask": ask}
            )
        q = pl.DataFrame(rows)
    else:
        q = pl.DataFrame(
            live_table.market_rows(read_jsonl(path)), schema_overrides=live_table.MARKET_SCHEMA
        ).select("t", "market", "outcome", "bid", "ask")
    return (
        q.filter(pl.col("bid").is_not_null() & pl.col("ask").is_not_null())
        .with_columns(
            ((pl.col("bid") + pl.col("ask")) / 2).alias("mid"),
            pl.lit(game, dtype=pl.Int64).alias("game"),
        )
        .sort("t")
    )


def long_models(models: pl.DataFrame) -> pl.DataFrame:
    """Model probability per (game, ply, outcome, model)."""
    parts = []
    for m in MODELS:
        for outcome, p in OUTCOME_PROB.items():
            parts.append(
                models.select(
                    "game", "ply", "seen", "seen_from", "cp",
                    pl.lit(outcome).alias("outcome"),
                    pl.lit(m).alias("model"),
                    pl.col(f"{m}_{p}").alias("p"),
                )
            )  # fmt: skip
    return pl.concat(parts)


def priced(
    decisions: pl.DataFrame, quotes: pl.DataFrame, price: str, horizons: Sequence[float]
) -> pl.DataFrame:
    """Decisions with the price strictly before `seen`, and at seen + h for each horizon."""
    by = ["game", "outcome"]
    keep = ["t", *by, price] + [
        c for c in ("bid", "ask", "older_t") if c in quotes.columns and c != price
    ]
    q = quotes.select(keep)
    out = asof(decisions, q, "seen", by)
    for h in horizons:
        shifted = decisions.select("game", "outcome", "ply", "model", "seen").with_columns(
            (pl.col("seen") + h).alias("_t")
        )
        fwd = asof(shifted, q.select("t", *by, price), "_t", by, suffix=f"_{h}").select(
            "game", "outcome", "ply", "model", pl.col(f"{price}_{h}"), pl.col(f"quote_t_{h}")
        )
        out = out.join(fwd, on=["game", "outcome", "ply", "model"], how="left")
    return out


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def scores(snap: pl.DataFrame, price: str) -> pl.DataFrame:
    """Per-game mean log loss and Brier of each model and the market, on decision points where all three
    outcomes have a fresh price. snap: long rows (game, ply, outcome, model, p, price, result)."""
    wide = (
        snap.filter(pl.col(price).is_not_null())
        .pivot(on="outcome", index=["game", "ply", "model", "result"], values=["p", price])
        .drop_nulls()
    )
    needed = [f"{c}_{o}" for c in ("p", price) for o in OUTCOMES]
    if wide.height == 0 or any(c not in wide.columns for c in needed):
        empty = {"game": pl.Int64, "ply": pl.Int64, "model": pl.String}
        return pl.DataFrame(
            schema=empty
            | {c: pl.Float64 for c in ("ll_model", "ll_market", "brier_model", "brier_market")}
        )
    y = wide["result"].replace_strict({o: i for i, o in enumerate(OUTCOMES)}).to_numpy()
    pm = np.column_stack([wide[f"p_{o}"].to_numpy() for o in OUTCOMES])
    pm = pm / pm.sum(axis=1, keepdims=True)  # a shrunk forecast need not sum to 1
    qm = np.column_stack([wide[f"{price}_{o}"].to_numpy() for o in OUTCOMES])
    qm = qm / qm.sum(axis=1, keepdims=True)
    return wide.select("game", "ply", "model").with_columns(
        pl.Series("ll_model", log_loss(pm, y)),
        pl.Series("ll_market", log_loss(qm, y)),
        pl.Series("brier_model", brier(pm, y)),
        pl.Series("brier_market", brier(qm, y)),
    )


def score_summary(s: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for m in MODELS:
        d = s.filter(pl.col("model") == m)
        g = d["game"].to_numpy()
        for metric in ("ll", "brier"):
            mod, mkt = d[f"{metric}_model"].to_numpy(), d[f"{metric}_market"].to_numpy()
            diff, lo, hi = cluster_bootstrap(mod - mkt, g)
            rows.append(
                {
                    "model": m,
                    "metric": metric,
                    "games": len(np.unique(g)),
                    "points": len(g),
                    "model_score": cluster_bootstrap(mod, g)[0],
                    "market_score": cluster_bootstrap(mkt, g)[0],
                    "model_minus_market": diff,
                    "lo": lo,
                    "hi": hi,
                }
            )
    return pl.DataFrame(rows)


def markouts(snap: pl.DataFrame, price: str, settle: str) -> pl.DataFrame:
    """Signed markouts (cents) and beta per model and horizon, on rows with a price at the decision."""
    d = snap.filter(pl.col(price).is_not_null() & pl.col("p").is_not_null()).with_columns(
        (pl.col("p") - pl.col(price)).alias("gap")
    )
    rows = []
    for m in MODELS:
        dm = d.filter(pl.col("model") == m)
        for h in [*HORIZONS, "settle"]:
            fut = settle if h == "settle" else f"{price}_{h}"
            x = dm.filter(pl.col(fut).is_not_null())
            if x.height == 0:
                continue
            gap = x["gap"].to_numpy()
            move = (x[fut] - x[price]).to_numpy()
            signed = np.sign(gap) * move * 100
            mean, lo, hi = cluster_bootstrap(signed, x["game"].to_numpy())
            rows.append(
                {
                    "model": m,
                    "horizon": str(h),
                    "points": x.height,
                    "mean_gap_c": float(np.abs(gap).mean() * 100),
                    "markout_c": mean,
                    "lo": lo,
                    "hi": hi,
                    "beta": slope(gap, move),
                }
            )
    return pl.DataFrame(rows)


def markouts_by_gap(snap: pl.DataFrame, price: str, settle: str, horizon: str) -> pl.DataFrame:
    fut = settle if horizon == "settle" else f"{price}_{horizon}"
    d = snap.filter(pl.col(price).is_not_null() & pl.col(fut).is_not_null()).with_columns(
        (pl.col("p") - pl.col(price)).alias("gap")
    )
    rows = []
    for m in MODELS:
        dm = d.filter(pl.col("model") == m)
        for lo_b, hi_b in itertools.pairwise(GAP_BUCKETS):
            x = dm.filter((pl.col("gap").abs() >= lo_b) & (pl.col("gap").abs() < hi_b))
            if x.height == 0:
                continue
            signed = np.sign(x["gap"].to_numpy()) * (x[fut] - x[price]).to_numpy() * 100
            mean, lo, hi = cluster_bootstrap(signed, x["game"].to_numpy())
            rows.append(
                {
                    "model": m,
                    "gap": f"{lo_b * 100:.0f}-{hi_b * 100:.0f}c",
                    "points": x.height,
                    "games": x["game"].n_unique(),
                    "markout_c": mean,
                    "lo": lo,
                    "hi": hi,
                }
            )
    return pl.DataFrame(rows)


def reaction(snap: pl.DataFrame, price: str) -> pl.DataFrame:
    """Slope of the market's move on the model's move, decision to decision (market REACT s after each)."""
    rows = []
    react = f"{price}_{int(REACT)}"
    for m in MODELS:
        d = (
            snap.filter(pl.col("model") == m)
            .sort("game", "outcome", "ply")
            .with_columns(
                pl.col("p").diff().over("game", "outcome").alias("dp"),
                pl.col(react).diff().over("game", "outcome").alias("dq"),
            )
            .drop_nulls(["dp", "dq"])
        )
        for lo_b, hi_b, label in ((0, 1, "all moves"), (0.05, 1, "model moved 5c+")):
            x = d.filter((pl.col("dp").abs() >= lo_b) & (pl.col("dp").abs() < hi_b))
            if x.height == 0:
                continue
            dp, dq = x["dp"].to_numpy(), x["dq"].to_numpy()
            rows.append(
                {
                    "model": m,
                    "moves": label,
                    "points": x.height,
                    "mean_abs_model_move_c": float(np.abs(dp).mean() * 100),
                    "mean_abs_market_move_c": float(np.abs(dq).mean() * 100),
                    "slope": slope(dp, dq),
                    "corr": float(np.corrcoef(dp, dq)[0, 1]) if x.height > 2 else float("nan"),
                }
            )
    return pl.DataFrame(rows)


def taker(snap: pl.DataFrame, settle: str, mid: str = "mid", horizons=(60, 300)) -> pl.DataFrame:
    """Taker P&L per threshold at the decision's bid / ask."""
    d = snap.filter(
        pl.col(mid).is_not_null()
        & pl.col("p").is_not_null()
        & pl.col("bid").is_not_null()
        & pl.col("ask").is_not_null()
    )
    bid, ask = d["bid"].to_numpy(), d["ask"].to_numpy()
    rows = []
    for m in MODELS:
        mask = (d["model"] == m).to_numpy()
        for theta in THETAS:
            side, entry = taker_signals(d["p"].to_numpy()[mask], bid[mask], ask[mask], theta)
            hit = side != 0
            if not hit.any():
                rows.append({"model": m, "theta_c": theta * 100, "trades": 0, "games": 0})
                continue
            games = d["game"].to_numpy()[mask][hit]
            row = {
                "model": m,
                "theta_c": theta * 100,
                "trades": int(hit.sum()),
                "games": len(np.unique(games)),
                "buys": int((side[hit] == 1).sum()),
            }
            st = d[settle].to_numpy()[mask][hit]
            ok = ~np.isnan(st)
            if ok.any():
                pnl = taker_pnl(side[hit][ok], entry[hit][ok], st[ok]) * 100
                mean, lo, hi = cluster_bootstrap(pnl, games[ok])
                row |= {
                    "pnl_settle_c": mean,
                    "lo": lo,
                    "hi": hi,
                    "total_settle_usd": pnl.sum() / 100,
                }
            for h in horizons:
                fut = d[f"{mid}_{h}"].to_numpy()[mask][hit]
                ok = ~np.isnan(fut)
                if ok.any():
                    mk = (side[hit][ok] * (fut[ok] - entry[hit][ok]) - fee(entry[hit][ok])) * 100
                    row[f"markout_{h}s_c"] = cluster_bootstrap(mk, games[ok])[0]
            rows.append(row)
    return pl.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def game_snapshots(models: pl.DataFrame, res: pl.DataFrame, quotes: pl.DataFrame) -> pl.DataFrame:
    """Long decision rows with the quote strictly before each decision and the mid after each horizon.
    Quotes with an `older_t` column (the trades source) count as no price once older than STALE."""
    games = quotes["game"].unique().implode()
    dec = long_models(models).filter(pl.col("game").is_in(games))
    extra = ["older_t"] if "older_t" in quotes.columns else []
    snap = priced(
        dec, quotes.select("t", "game", "outcome", "mid", "bid", "ask", *extra), "mid", HORIZONS
    )
    if extra:
        stale = (pl.col("seen") - pl.col("older_t")) > STALE
        snap = snap.with_columns(
            [pl.when(stale).then(None).otherwise(pl.col(c)).alias(c) for c in ("mid", "bid", "ask")]
        )
    return snap.join(res, on="game").with_columns(
        (pl.col("result") == pl.col("outcome")).cast(pl.Float64).alias("settle")
    )


def match_snapshots(
    models: pl.DataFrame, quotes: pl.DataFrame, ends: dict[int, float]
) -> pl.DataFrame:
    games = quotes["game"].unique().implode()
    dec = (
        models.filter(pl.col("game").is_in(games))
        .select("game", "ply", "seen", "seen_from", "cp", *[f"{m}_fair" for m in MODELS])
        .unpivot(
            index=["game", "ply", "seen", "seen_from", "cp"],
            on=[f"{m}_fair" for m in MODELS],
            variable_name="model",
            value_name="p",
        )
        .with_columns(pl.col("model").str.replace("_fair", ""), pl.lit("gukesh").alias("outcome"))
    )
    q = quotes.select("t", "game", "outcome", "mid", "bid", "ask")
    snap = priced(dec, q, "mid", HORIZONS)
    settle = pl.DataFrame(
        {
            "game": list(ends),
            "outcome": ["gukesh"] * len(ends),
            "seen": [ends[g] + SETTLE_MATCH_AFTER for g in ends],
        }
    )
    st = asof(settle, q.select("t", "game", "outcome", "mid"), "seen", ["game", "outcome"])
    return snap.join(st.select("game", pl.col("mid").alias("settle")), on="game", how="left")


def shrunk(snap: pl.DataFrame, k: float) -> pl.DataFrame:
    """Decision rows with p replaced by the model shrunk toward the decision's mid."""
    d = snap.filter(pl.col("p").is_not_null() & pl.col("mid").is_not_null())
    return d.with_columns(pl.Series("p", shrink(d["p"].to_numpy(), d["mid"].to_numpy(), k)))


def at_mid_pnl(d: pl.DataFrame, theta: float) -> dict:
    """P&L to the result per decision at the mid, no costs: constant lot (one share in the direction of
    the gap, when |gap| > theta) and a lot proportional to the gap (gap * (result - mid); summed over a
    game this is half of (market Brier - model Brier) plus half the summed squared gaps)."""
    gap = (d["p"] - d["mid"]).to_numpy()
    move = (d["settle"] - d["mid"]).to_numpy()
    g = d["game"].to_numpy()
    hit = np.abs(gap) > theta
    out = {"lots": int(hit.sum())}
    if hit.any():
        const = np.sign(gap[hit]) * move[hit] * 100
        out["const_lot_c"], out["const_lo"], out["const_hi"] = cluster_bootstrap(const, g[hit])
        out["const_total_usd"] = float(const.sum() / 100)
    prop = gap * move * 100  # cents per share of 'one share per 1.00 of gap'
    out["gap_sized_c"] = cluster_bootstrap(prop, g)[0]
    return out


def shrink_scan(snap: pl.DataFrame) -> pl.DataFrame:
    rows = []
    for m in MODELS:
        base = snap.filter(pl.col("model") == m)
        for k in KS:
            d = shrunk(base, k)
            ll = score_summary(scores(d, "mid")).filter(
                (pl.col("model") == m) & (pl.col("metric") == "ll")
            )
            br = score_summary(scores(d, "mid")).filter(
                (pl.col("model") == m) & (pl.col("metric") == "brier")
            )
            five = markouts(d, "mid", "settle").filter(
                (pl.col("model") == m) & (pl.col("horizon") == "300")
            )
            tk = taker(d, "settle").filter(pl.col("model") == m)
            for theta in SHRINK_THETAS:
                t = tk.filter(pl.col("theta_c") == theta * 100)
                mid = at_mid_pnl(d.filter(pl.col("settle").is_not_null()), theta)
                rows.append(
                    {
                        "model": m,
                        "k": k,
                        "theta_c": theta * 100,
                        "ll_vs_market": ll["model_minus_market"][0],
                        "brier_vs_market": br["model_minus_market"][0],
                        "markout_5min_c": five["markout_c"][0] if five.height else float("nan"),
                        "mid_lots": mid["lots"],
                        "mid_const_c": mid.get("const_lot_c", float("nan")),
                        "mid_const_lo": mid.get("const_lo", float("nan")),
                        "mid_const_hi": mid.get("const_hi", float("nan")),
                        "mid_gap_sized_c": mid["gap_sized_c"],
                        "taker_trades": int(t["trades"][0]) if t.height else 0,
                        "taker_c": t["pnl_settle_c"][0]
                        if t.height and "pnl_settle_c" in t.columns
                        else float("nan"),
                        "taker_lo": t["lo"][0] if t.height and "lo" in t.columns else float("nan"),
                        "taker_hi": t["hi"][0] if t.height and "hi" in t.columns else float("nan"),
                    }
                )
    return pl.DataFrame(rows)


def leave_one_game_out(snap: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """An honest k: each game is shrunk with the k (from KS_LOGO) that gave the lowest log loss on the
    other games, then the held-out games are pooled and scored like the scan. Returns (k chosen per
    model and game, results)."""
    chosen, held = [], []
    games = sorted(snap["game"].unique().to_list())
    for m in MODELS:
        base = snap.filter(pl.col("model") == m)
        by_k = {k: shrunk(base, k) for k in KS_LOGO}
        ll = {
            k: scores(d, "mid").group_by("game").agg(pl.col("ll_model").mean())
            for k, d in by_k.items()
        }
        for g in games:
            others = {
                k: float(t.filter(pl.col("game") != g)["ll_model"].mean()) for k, t in ll.items()
            }
            k_best = min(others, key=others.get)
            chosen.append({"model": m, "game": g, "k": k_best})
            held.append(by_k[k_best].filter(pl.col("game") == g))
    k_table = (
        pl.DataFrame(chosen)
        .group_by("model")
        .agg(
            pl.col("k").median().alias("median_k"),
            pl.col("k").min().alias("min_k"),
            pl.col("k").max().alias("max_k"),
        )
        .sort("model")
    )
    d = pl.concat(held)
    sc = score_summary(scores(d, "mid"))
    tk = taker(d, "settle")
    rows = []
    for m in MODELS:
        dm = d.filter(pl.col("model") == m)
        for theta in SHRINK_THETAS:
            t = tk.filter((pl.col("model") == m) & (pl.col("theta_c") == theta * 100))
            mid = at_mid_pnl(dm.filter(pl.col("settle").is_not_null()), theta)
            has = t.height > 0 and t["trades"][0] > 0
            rows.append(
                {
                    "model": m,
                    "theta_c": theta * 100,
                    "ll_vs_market": sc.filter((pl.col("model") == m) & (pl.col("metric") == "ll"))[
                        "model_minus_market"
                    ][0],
                    "brier_vs_market": sc.filter(
                        (pl.col("model") == m) & (pl.col("metric") == "brier")
                    )["model_minus_market"][0],
                    "mid_lots": mid["lots"],
                    "mid_const_c": mid.get("const_lot_c", float("nan")),
                    "mid_const_lo": mid.get("const_lo", float("nan")),
                    "mid_const_hi": mid.get("const_hi", float("nan")),
                    "mid_gap_sized_c": mid["gap_sized_c"],
                    "taker_trades": int(t["trades"][0]) if t.height else 0,
                    "taker_c": t["pnl_settle_c"][0] if has else float("nan"),
                    "taker_lo": t["lo"][0] if has else float("nan"),
                    "taker_hi": t["hi"][0] if has else float("nan"),
                }
            )
    return k_table, pl.DataFrame(rows)


def proxy_check(book_snap: pl.DataFrame, trade_snap: pl.DataFrame) -> pl.DataFrame:
    """Trades proxy against the recorded book at the same decisions (one model's rows: prices only)."""
    keys = ["game", "ply", "outcome"]
    b = book_snap.filter(pl.col("model") == MODELS[0]).select(*keys, "bid", "ask", "mid", "mid_300")
    t = trade_snap.filter(pl.col("model") == MODELS[0]).select(
        *keys, "bid", "ask", "mid", "mid_300"
    )
    j = b.join(t, on=keys, suffix="_tr").drop_nulls()
    rows = []
    for o in (*OUTCOMES, "all"):
        x = j if o == "all" else j.filter(pl.col("outcome") == o)
        if x.height < 3:
            continue
        rows.append(
            {
                "outcome": o,
                "points": x.height,
                "book_spread_c": float((x["ask"] - x["bid"]).mean() * 100),
                "proxy_spread_c": float((x["ask_tr"] - x["bid_tr"]).mean() * 100),
                "mean_abs_mid_diff_c": float((x["mid"] - x["mid_tr"]).abs().mean() * 100),
                "corr_mid": float(np.corrcoef(x["mid"], x["mid_tr"])[0, 1]),
                "corr_5min_change": float(
                    np.corrcoef(x["mid_300"] - x["mid"], x["mid_300_tr"] - x["mid_tr"])[0, 1]
                ),
            }
        )
    return pl.DataFrame(rows)


def timing_sensitivity(
    models: pl.DataFrame, res: pl.DataFrame, quotes: pl.DataFrame, shifts=(0.0, 60.0, 180.0)
) -> pl.DataFrame:
    """Key results with every move seen `shift` seconds later than the timing rule says."""
    rows = []
    for shift in shifts:
        snap = game_snapshots(models.with_columns(pl.col("seen") + shift), res, quotes)
        mk = markouts(snap, "mid", "settle").filter(pl.col("horizon").is_in(["300", "settle"]))
        tk = taker(snap, "settle").filter(pl.col("theta_c") == 5.0)
        sc = score_summary(scores(snap, "mid")).filter(pl.col("metric") == "ll")
        for m in MODELS:
            k = mk.filter(pl.col("model") == m)
            rows.append(
                {
                    "shift_s": shift,
                    "model": m,
                    "ll_model_minus_market": sc.filter(pl.col("model") == m)["model_minus_market"][
                        0
                    ],
                    "markout_5min_c": k.filter(pl.col("horizon") == "300")["markout_c"][0],
                    "markout_settle_c": k.filter(pl.col("horizon") == "settle")["markout_c"][0],
                    "taker_5c_trades": tk.filter(pl.col("model") == m)["trades"][0],
                    "taker_5c_pnl_c": tk.filter(pl.col("model") == m)["pnl_settle_c"][0],
                }
            )
    return pl.DataFrame(rows)


def game_sections(snap: pl.DataFrame) -> list[str]:
    return [
        "### Scores against the result (model minus market; negative = model better)\n",
        md(score_summary(scores(snap, "mid")), 4),
        "\n### Markouts of the gap\n",
        md(markouts(snap, "mid", "settle"), 2),
        "\n### Markouts by gap size, 5 minutes\n",
        md(markouts_by_gap(snap, "mid", "settle", "300"), 2),
        "\n### Markouts by gap size, to the result\n",
        md(markouts_by_gap(snap, "mid", "settle", "settle"), 2),
        "\n### Reaction: market move against model move\n",
        md(reaction(snap, "mid"), 2),
        "\n### Taker: one share per signal\n",
        md(taker(snap, "settle"), 2),
    ]


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def md(df: pl.DataFrame, digits: int = 3) -> str:
    if df.height == 0:
        return "(no rows)\n"
    cols = df.columns
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.iter_rows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else f"{v:.{digits}f}")
            else:
                cells.append("" if v is None else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def coverage(
    models: pl.DataFrame, trades: pl.DataFrame, game_book: pl.DataFrame, match_book: pl.DataFrame
):
    per = models.group_by("game").agg(
        pl.len().alias("plies"), pl.col("seen_from").first().alias("move_times")
    )
    tr = trades.group_by("game").agg(pl.len().alias("taker_fills"))
    gb = game_book.group_by("game").agg(pl.len().alias("game_book_rows"))
    mb = match_book.group_by("game").agg(pl.len().alias("match_book_rows"))
    return (
        per.join(tr, on="game", how="left")
        .join(gb, on="game", how="left")
        .join(mb, on="game", how="left")
        .sort("game")
    )


def report(out: Path = REPORT) -> str:
    moves = pl.read_parquet(MOVES)
    models = model_table(moves)
    res = results()
    ends = dict(
        moves.group_by("game").agg(pl.col("seen").max()).iter_rows()
    )  # last move seen ~ game end
    trades = game_trades()
    books = pl.concat([stream_quotes(g) for g in STREAMS])
    game_book = books.filter(pl.col("market") == "game")
    match_book = books.filter(pl.col("market") == "match")

    g_tr = game_snapshots(models, res, trade_quotes(trades))
    g_bk = game_snapshots(models, res, game_book)
    m_bk = match_snapshots(models, match_book, ends)
    g13_tr = g_tr.filter(pl.col("game") == 13)
    logo_k, logo_res = leave_one_game_out(g_tr)

    parts = [
        "# 18 — Live models against the market, move by move (games 1–13)\n",
        (
            "Generated by `uv run python -m models.wcc_match.backtest`. Method, data and caveats in the "
            "module docstring; move times in `pipeline/wcc_moves.py`. Prices in cents; markouts are "
            "positive when the market later moved toward the model. Intervals: 95% bootstrap over games "
            f"({BOOTSTRAP} resamples, seed {SEED}); with one game there is no interval.\n"
        ),
        "## Data\n",
        md(coverage(models, trades, game_book, match_book), 0),
        "\n## Trades proxy against the book (game 13, same decisions)\n",
        md(proxy_check(g_bk, g_tr), 3),
        "\n## Per-game market, trades source (games 2–13)\n",
        *game_sections(g_tr),
        "\n### Shrinking the model toward the market (k = 1: raw model)\n",
        (
            "p_used = logit^-1(logit mid + k (logit model - logit mid)), per outcome, at each decision. "
            "ll / brier: model minus market (negative = better). mid_const: one share per decision with "
            "|gap| > theta at the mid, no costs, to the result (cents per share; 95% interval over games). "
            "mid_gap_sized: a lot proportional to the gap, at the mid. taker: at the bid / ask with the "
            "fee. The k grid is a scan: picking the best k here would be fitting on the same games.\n"
        ),
        md(shrink_scan(g_tr), 3),
        "\n### Shrinkage with k chosen out of sample (leave one game out, lowest log loss on the others)\n",
        "k chosen per held-out game (grid 0, 0.1, ..., 1):\n",
        md(logo_k, 2),
        "\nThe held-out games pooled, each with its own k (columns as in the scan):\n",
        md(logo_res, 3),
        "\n### Timing sensitivity: every move seen later than the rule\n",
        md(timing_sensitivity(models, res, trade_quotes(trades)), 3),
        "\n## Per-game market, game 13: book source\n",
        *game_sections(g_bk),
        "\n## Per-game market, game 13: trades source (compare with the book source above)\n",
        *game_sections(g13_tr),
        "\n## Match market, book source (games 2, 3, 6, 13)\n",
        "Settlement here is the match mid 10 minutes after the game, not the match result.\n",
        "\n### Markouts of the gap\n",
        md(markouts(m_bk, "mid", "settle"), 2),
        "\n### Markouts by gap size, 5 minutes\n",
        md(markouts_by_gap(m_bk, "mid", "settle", "300"), 2),
        "\n### Reaction\n",
        md(reaction(m_bk, "mid"), 2),
        "\n### Taker: one share per signal\n",
        md(taker(m_bk, "settle"), 2),
    ]
    text = "\n".join(parts)
    out.write_text(text)
    return text


def main() -> None:
    print(report())


if __name__ == "__main__":
    main()
