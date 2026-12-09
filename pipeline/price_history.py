"""
Minute-level price histories for Kalshi and Polymarket, for lead-lag analysis.

Saves to data/raw/price_history/<UTC timestamp>/:
  kalshi_event.json          event + markets
  kalshi_trades_<who>.json   every trade (microsecond timestamps, taker side)
  kalshi_1m_<who>.json       1-minute candles: yes bid/ask/price OHLC (minutes with activity)
  poly_1m_<who>.json         Polymarket 1-minute price history of the "Yes" token

Window: from FROM_TS (the day after Polymarket listed the match) to now.

Usage:
  uv run python -m pipeline.price_history
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from pipeline.polymarket import CLOB, EVENT_SLUG, GAMMA, get, markets

KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_SERIES = "KXCHESSWORLDCHAMPION"
KALSHI_EVENT = "KXCHESSWORLDCHAMPION-CHESS26"
KALSHI_TICKERS = {"gukesh": f"{KALSHI_EVENT}-GDOM", "sindarov": f"{KALSHI_EVENT}-JSIN"}
FROM_TS = int(datetime(2026, 5, 13, tzinfo=UTC).timestamp())
OUT = Path("data/raw/price_history")
KALSHI_CHUNK = 3 * 86_400  # seconds of 1-minute candles per request
POLY_CHUNK = 7 * 86_400


def kalshi_trades(ticker: str) -> list[dict]:
    rows, cursor = [], None
    while True:
        page = get(
            f"{KALSHI}/markets/trades",
            {"ticker": ticker, "limit": 1000, **({"cursor": cursor} if cursor else {})},
        )
        rows.extend(page["trades"])
        cursor = page.get("cursor")
        if not cursor or not page["trades"]:
            return rows
        time.sleep(0.2)


def chunks(start: int, end: int, size: int) -> list[tuple[int, int]]:
    return [(s, min(s + size, end)) for s in range(start, end, size)]


def kalshi_minutes(ticker: str, start: int, end: int) -> list[dict]:
    rows = []
    for a, b in chunks(start, end, KALSHI_CHUNK):
        rows += get(
            f"{KALSHI}/series/{KALSHI_SERIES}/markets/{ticker}/candlesticks",
            {"start_ts": a, "end_ts": b, "period_interval": 1},
        )["candlesticks"]
        time.sleep(0.2)
    return rows


def poly_minutes(token: str, start: int, end: int) -> list[dict]:
    rows = []
    for a, b in chunks(start, end, POLY_CHUNK):
        rows += get(
            f"{CLOB}/prices-history", {"market": token, "startTs": a, "endTs": b, "fidelity": 1}
        )["history"]
        time.sleep(0.2)
    return rows


def snapshot() -> Path:
    now = int(time.time())
    folder = OUT / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True)
    files: dict[str, object] = {
        "kalshi_event": get(f"{KALSHI}/events/{KALSHI_EVENT}", {"with_nested_markets": "true"}),
    }
    for who, ticker in KALSHI_TICKERS.items():
        files[f"kalshi_trades_{who}"] = kalshi_trades(ticker)
        files[f"kalshi_1m_{who}"] = kalshi_minutes(ticker, FROM_TS, now)
    event = get(f"{GAMMA}/events", {"slug": EVENT_SLUG})[0]
    for who, m in markets(event).items():
        files[f"poly_1m_{who.lower()}"] = poly_minutes(
            json.loads(m["clobTokenIds"])[0], FROM_TS, now
        )
    for name, data in files.items():
        (folder / f"{name}.json").write_text(json.dumps(data))
        if isinstance(data, list):
            print(f"  {name}: {len(data):,} rows", file=sys.stderr)
    for f in folder.iterdir():
        f.chmod(0o444)  # raw data is read-only
    print(f"saved {folder}", file=sys.stderr)
    return folder


if __name__ == "__main__":
    snapshot()
