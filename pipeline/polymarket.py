"""
Snapshot the Polymarket World Championship market (public APIs, no key).

Saves to data/raw/polymarket/<UTC timestamp>/:
  event.json          event + market metadata (gamma API)
  holders_<who>.json  all holders of each outcome token (data API v2)
  trades_<who>.json   every fill, both sides (taker_only=false)
  taker_<who>.json    taker-side fills only (who crossed the spread)
  book_<who>.json     current order book for the "Yes" token (CLOB)
  history_<who>.json  price history of the "Yes" token, 12-hour buckets
  users.json          Polymarket-wide stats (P&L, rewards, rebates) for the biggest holders and traders

Usage:
  uv run python -m pipeline.polymarket
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

EVENT_SLUG = "2026-world-chess-championship-winner"
GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com/v2"
CLOB = "https://clob.polymarket.com"
OUT = Path("data/raw/polymarket")
PLAYERS = ("Gukesh", "Sindarov")
TOP_USERS = 30  # by holdings and by traded volume, per market


def get(url: str, params: dict | None = None, tries: int = 4) -> dict | list:
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "chess-wcc-research"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < tries - 1:
                time.sleep(float(exc.headers.get("Retry-After", 2)))
                continue
            raise
    raise RuntimeError("unreachable")


def paged(path: str, params: dict, limit: int = 1000) -> list[dict]:
    """Walk a v2 cursor-paginated endpoint, re-sending the filters on every page."""
    rows, cursor = [], None
    while True:
        page = get(
            f"{DATA}{path}", {**params, "limit": limit, **({"cursor": cursor} if cursor else {})}
        )
        rows.extend(page["data"])
        cursor = (page.get("pagination") or {}).get("next_cursor")
        if not cursor:
            return rows
        time.sleep(0.2)


def markets(event: dict) -> dict[str, dict]:
    """Player -> market (only the two live markets)."""
    out = {}
    for m in event["markets"]:
        for who in PLAYERS:
            if who in m["question"]:
                out[who] = m
    return out


def top_wallets(holders: list[dict], fills: list[dict], n: int = TOP_USERS) -> set[str]:
    held: dict[str, float] = {}
    for token in holders:
        for h in token["holders"]:
            held[h["proxy_wallet"]] = held.get(h["proxy_wallet"], 0.0) + h["amount"]
    traded: dict[str, float] = {}
    for f in fills:
        traded[f["proxy_wallet"]] = traded.get(f["proxy_wallet"], 0.0) + f["size"] * f["price"]
    top = (
        sorted(held, key=held.get, reverse=True)[:n]
        + sorted(traded, key=traded.get, reverse=True)[:n]
    )
    return set(top)


def snapshot() -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = OUT / stamp
    folder.mkdir(parents=True)
    wallets: set[str] = set()
    event = get(f"{GAMMA}/events", {"slug": EVENT_SLUG})[0]
    (folder / "event.json").write_text(json.dumps(event, indent=1))
    for who, m in markets(event).items():
        cond, yes = m["conditionId"], json.loads(m["clobTokenIds"])[0]
        files = {
            "holders": paged(
                "/holders", {"condition": cond, "include_pnl": "true"}, limit=100
            ),  # max with P&L
            "trades": paged("/trades", {"condition": cond, "taker_only": "false"}),
            "taker": paged("/trades", {"condition": cond, "taker_only": "true"}),
            "book": get(f"{CLOB}/book", {"token_id": yes}),
            "history": get(
                f"{CLOB}/prices-history", {"market": yes, "interval": "max", "fidelity": 720}
            ),
        }
        for name, data in files.items():
            (folder / f"{name}_{who.lower()}.json").write_text(json.dumps(data))
        print(
            f"{who}: {len(files['trades'])} fills, {len(files['taker'])} taker fills",
            file=sys.stderr,
        )
        wallets |= top_wallets(files["holders"], files["trades"])
    users = {}
    for w in sorted(wallets):
        try:
            users[w] = get(f"{DATA}/user-stats", {"user": w}).get("data")
        except urllib.error.HTTPError as exc:  # some wallets (e.g. no profile) are rejected
            users[w] = {"error": exc.code}
        time.sleep(0.2)
    (folder / "users.json").write_text(json.dumps(users))
    for f in folder.iterdir():
        f.chmod(0o444)  # raw data is read-only
    print(f"saved {folder}", file=sys.stderr)
    return folder


if __name__ == "__main__":
    snapshot()
