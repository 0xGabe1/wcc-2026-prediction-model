"""
Game-day recorder: poll the Kalshi and Polymarket order books for both players and log every poll.

Each poll appends one JSON line to data/raw/live/<UTC date>.jsonl (append-only raw data):
  {"t": poll start (unix s), "kalshi": {who: {"t": fetched, "bids": [[p, size], ...], "asks": [...]}},
   "poly": {who: {"t": fetched, "book_t": exchange timestamp, "bids": [...], "asks": [...], "last": p}}}
Bids and asks are best-first, prices in dollars (0-1), top DEPTH levels.

It also prints a status line per poll: Gukesh's bid/ask on each venue (combining the Gukesh book with the
mirrored Sindarov book), the mid gap, the cheaper venue for each side after taker fees (both venues charge one), and the edge against
our model's fair price when --fair is given. Lines starting with "!!" flag a cross-venue gap worth acting on.

Usage (run in a second terminal, or in the background from Claude Code):
  caffeinate -dims uv run python -m pipeline.live_recorder --every 20 --hours 7 --fair 0.205
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
from datetime import UTC, datetime
from pathlib import Path

from pipeline.polymarket import CLOB, EVENT_SLUG, GAMMA, get, markets
from pipeline.price_history import KALSHI, KALSHI_TICKERS

OUT = Path("data/raw/live")
DEPTH = 10
KALSHI_FEE = 0.07  # taker fee = 0.07 * contracts * p * (1 - p), rounded up to the cent per order; check kalshi.com/fees
POLY_FEE = 0.03  # fallback taker rate; the live rate comes from the market's feeSchedule (fee = rate * p * (1 - p))
FLAG_GAP = 0.02  # print "!!" when the mids differ by at least this


def kalshi_book(raw: dict) -> dict:
    """Kalshi lists resting yes bids and no bids, worst-first; a no bid at q is a yes ask at 1 - q."""
    book = raw["orderbook_fp"]
    yes = [[float(p), float(s)] for p, s in book.get("yes_dollars") or []]
    no = [[float(p), float(s)] for p, s in book.get("no_dollars") or []]
    return {
        "bids": sorted(yes, reverse=True)[:DEPTH],
        "asks": sorted([[round(1 - p, 4), s] for p, s in no])[:DEPTH],
    }


def poly_book(raw: dict) -> dict:
    bids = sorted(([float(x["price"]), float(x["size"])] for x in raw["bids"]), reverse=True)
    asks = sorted([float(x["price"]), float(x["size"])] for x in raw["asks"])
    last = raw.get("last_trade_price")
    return {
        "book_t": int(raw["timestamp"]) / 1000,
        "bids": bids[:DEPTH],
        "asks": asks[:DEPTH],
        "last": float(last) if last else None,
    }


def gukesh_quote(books: dict[str, dict]) -> tuple[float | None, float | None]:
    """Best price to sell / buy Gukesh on one venue: his own book, or the mirror of Sindarov's.

    Buying Sindarov "No" is not offered as a separate book here, so selling Sindarov at its bid
    is treated as buying Gukesh at 1 - bid (the two outcomes are near-complementary; others are ~0).
    """
    g, s = books["gukesh"], books["sindarov"]
    bids = [b[0][0] for b in (g["bids"],) if b] + [1 - a[0][0] for a in (s["asks"],) if a]
    asks = [a[0][0] for a in (g["asks"],) if a] + [1 - b[0][0] for b in (s["bids"],) if b]
    return (round(max(bids), 4) if bids else None, round(min(asks), 4) if asks else None)


def kalshi_fee(p: float, contracts: int = 100) -> float:
    """Per-contract taker fee for an order of `contracts` (the cent rounding is per order)."""
    return math.ceil(round(KALSHI_FEE * contracts * p * (1 - p) * 100, 6)) / 100 / contracts


def poly_fee(p: float, rate: float = POLY_FEE, exponent: float = 1.0) -> float:
    """Per-share taker fee: rate * (p * (1 - p)) ** exponent, rounded to 5 decimals (Polymarket docs)."""
    return round(rate * (p * (1 - p)) ** exponent, 5)


def buy_cost(venue: str, price: float, poly_rate: float = POLY_FEE) -> float:
    """All-in cost of one contract at `price`, taker side."""
    return price + (kalshi_fee(price) if venue == "kalshi" else poly_fee(price, poly_rate))


def summary(row: dict, fair: float | None = None) -> dict:
    """Gukesh bid/ask per venue, mid gap, the cheapest all-in way to back each player, and edges vs `fair`."""
    out: dict = {"t": row["t"]}
    for venue in ("kalshi", "poly"):
        if venue in row:
            out[venue] = gukesh_quote(row[venue])
    have = [v for v in ("kalshi", "poly") if v in out and None not in out[v]]
    if len(have) == 2:
        mids = {v: sum(out[v]) / 2 for v in have}
        out["gap"] = round(mids["kalshi"] - mids["poly"], 4)
    # Backing Gukesh = paying his ask; backing Sindarov = paying 1 - Gukesh bid.
    best: dict[str, tuple[str, float]] = {}
    for v in have:
        bid, ask = out[v]
        for who, price in (("gukesh", ask), ("sindarov", round(1 - bid, 4))):
            cost = buy_cost(v, price, row.get("poly_fee_rate", POLY_FEE))
            if who not in best or cost < best[who][1]:
                best[who] = (v, round(cost, 4))
    out["best"] = best
    if fair is not None and best:
        p = {"gukesh": fair, "sindarov": 1 - fair}
        out["edge"] = {who: round(p[who] - cost, 4) for who, (_, cost) in best.items()}
    # Cross-venue arbitrage: back Gukesh on one venue and Sindarov on the other for less than $1.
    if len(best) == 2:
        out["arb"] = round(1 - best["gukesh"][1] - best["sindarov"][1], 4)
    return out


def status(s: dict) -> str:
    def q(v: str) -> str:
        return f"{v} {s[v][0]:.2f}/{s[v][1]:.2f}" if v in s and None not in s[v] else f"{v} --"

    parts = [datetime.fromtimestamp(s["t"], UTC).strftime("%H:%M:%S"), q("kalshi"), q("poly")]
    if "gap" in s:
        parts.append(f"gap {100 * s['gap']:+.1f}c")
    for who, (v, cost) in s.get("best", {}).items():
        edge = f" edge {100 * s['edge'][who]:+.1f}c" if "edge" in s else ""
        parts.append(f"{who[0].upper()}@{v} {cost:.3f}{edge}")
    flag = abs(s.get("gap", 0)) >= FLAG_GAP or s.get("arb", -1) > 0
    return ("!! " if flag else "   ") + "  ".join(parts)


def poly_markets() -> tuple[dict[str, str], float]:
    """Yes-token id per player, and the taker fee rate from the market's fee schedule."""
    event = get(f"{GAMMA}/events", {"slug": EVENT_SLUG})[0]
    ms = markets(event)
    tokens = {who.lower(): json.loads(m["clobTokenIds"])[0] for who, m in ms.items()}
    schedules = [m.get("feeSchedule") or {} for m in ms.values() if m.get("feesEnabled")]
    if any(sch.get("exponent", 1) != 1 for sch in schedules):
        raise ValueError(f"unexpected fee schedule {schedules}; update poly_fee")
    rate = max((sch.get("rate", POLY_FEE) for sch in schedules), default=0.0)
    return tokens, rate


def poll(tokens: dict[str, str], poly_rate: float) -> dict:
    row: dict = {"t": time.time(), "poly_fee_rate": poly_rate}
    for venue, fetch in (
        (
            "kalshi",
            lambda who: kalshi_book(
                get(f"{KALSHI}/markets/{KALSHI_TICKERS[who]}/orderbook", {"depth": DEPTH})
            ),
        ),
        ("poly", lambda who: poly_book(get(f"{CLOB}/book", {"token_id": tokens[who]}))),
    ):
        try:
            row[venue] = {who: {"t": time.time(), **fetch(who)} for who in ("gukesh", "sindarov")}
        except (
            urllib.error.URLError,
            TimeoutError,
            KeyError,
            ValueError,
        ) as exc:  # log and keep polling
            row[f"{venue}_error"] = repr(exc)
    return row


def record(every: float, hours: float, fair: float | None) -> None:
    tokens, poly_rate = poly_markets()
    print(f"Polymarket taker fee rate {poly_rate}, Kalshi {KALSHI_FEE}", file=sys.stderr)
    OUT.mkdir(parents=True, exist_ok=True)
    end = time.time() + hours * 3600
    while time.time() < end:
        start = time.time()
        row = poll(tokens, poly_rate)
        path = OUT / f"{datetime.fromtimestamp(row['t'], UTC):%Y%m%d}.jsonl"
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        errors = [k for k in row if k.endswith("_error")]
        print(
            status(summary(row, fair)) + (f"  [{', '.join(errors)}]" if errors else ""), flush=True
        )
        time.sleep(max(0.0, every - (time.time() - start)))
    print(f"done; logged to {OUT}", file=sys.stderr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--every", type=float, default=20, help="seconds between polls")
    ap.add_argument("--hours", type=float, default=7, help="how long to run")
    ap.add_argument("--fair", type=float, help="model probability that Gukesh wins the match")
    args = ap.parse_args()
    record(args.every, args.hours, args.fair)
