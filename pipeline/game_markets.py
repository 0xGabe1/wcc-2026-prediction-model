"""
Download every closed per-game classical chess market on Polymarket: the event, and for each of its three
outcome markets (white win / draw / black win) every trade and the minute price history.

Classical per-game events (found via the 'chess' tag and the 'chess' series):
  FIDE Candidates 2026 Open, rounds 3-14 (48 games); Women, rounds 5-14 (40 games)
  FIDE World Chess Championship 2026, games 2-5 so far (game 1 had no market)
Rapid/blitz (GCT Poland) and tournament-winner markets are skipped. The 2023 Grand Swiss round-9 market
has no trades or history left on the API.

Saves to data/raw/polymarket_games/<event slug>/ (an existing folder is skipped, so re-runs only add games):
  event.json                 gamma event with its markets (questions, outcomes, resolution, token ids)
  trades_<outcome>.json      every fill, both sides (data API, taker_only=false)
  taker_<outcome>.json       taker fills only: side is the taker's, so the price is where the book was hit
  history_<outcome>.json     minute prices of the Yes token, from a day before the start to a day after;
                             [] when the API no longer serves it (Polymarket retired the CLOB price history
                             in Dec 2026: HTTP 410; the trades are unaffected)
<outcome> is white, draw or black (who wins, by colour; the event title is "White vs. Black").

Usage:
  uv run python -m pipeline.game_markets            # download what is missing
  uv run python -m pipeline.game_markets --list     # list the games, download nothing
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from pipeline.polymarket import GAMMA, get, paged
from pipeline.price_history import poly_minutes

OUT = Path("data/raw/polymarket_games")
CHESS_TAG = 256
PAGE = 50  # the gamma events endpoint refuses larger pages
CLASSICAL = re.compile(
    r"FIDE Candidates 2026 (Open|Women)|FIDE World Chess Championship 2026|"
    r"^(Gukesh|Sindarov) vs\. (Gukesh|Sindarov): Game \d+$"
)
DAY = 86_400


# --------------------------------------------------------------------------- #
# Pure pieces
# --------------------------------------------------------------------------- #
def is_classical_game(event: Mapping) -> bool:
    """A per-game market (three outcomes) of a classical event we model."""
    return (
        str(event.get("slug", "")).startswith("chess-")
        and len(event.get("markets") or []) == 3
        and bool(CLASSICAL.search(event.get("title", "")))
    )


def players(title: str) -> tuple[str, str]:
    """(White, Black) from 'White vs. Black - ...' or 'White vs. Black: Game N'."""
    head = re.split(r" - |: Game ", title, maxsplit=1)[0]
    white, black = head.split(" vs. ", 1)
    return white.strip(), black.strip()


def outcome_by_colour(question: str, white: str, black: str) -> str:
    """white / draw / black for one of the event's three markets."""
    q = question.lower()
    if "draw" in q:
        return "draw"
    w, b = (
        white.lower().split()[-1],
        black.lower().split()[-1],
    )  # surnames; questions use full names
    if f"will {white.lower()}" in q or (w in q and b not in q):
        return "white"
    if f"will {black.lower()}" in q or (b in q and w not in q):
        return "black"
    raise ValueError(f"cannot tell whose win this is: {question!r} ({white} v {black})")


def start_ts(event: Mapping) -> int:
    raw = event.get("startTime") or event.get("startDate") or event.get("eventDate")
    t = datetime.fromisoformat(str(raw))
    return int((t if t.tzinfo else t.replace(tzinfo=UTC)).timestamp())


def unique(events: Iterable[Mapping]) -> list[Mapping]:
    return list({e["slug"]: e for e in events}.values())


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def all_pages(params: dict) -> list[dict]:
    rows, off = [], 0
    while True:
        page = get(f"{GAMMA}/events", {**params, "limit": PAGE, "offset": off})
        rows += page
        if len(page) < PAGE:
            return rows
        off += PAGE


def discover() -> list[Mapping]:
    """Closed classical per-game events from the chess tag and the chess series."""
    series = get(f"{GAMMA}/series", {"slug": "chess"})
    found = all_pages({"tag_id": CHESS_TAG, "closed": "true"})
    for s in series:
        found += all_pages({"series_id": s["id"], "closed": "true"})
    games = [e for e in unique(found) if is_classical_game(e)]
    return sorted(games, key=lambda e: (start_ts(e), e["slug"]))


def download(event: Mapping, out: Path = OUT) -> Path:
    folder = out / event["slug"]
    if folder.exists():
        return folder
    tmp = folder.with_name(folder.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=True)
    white, black = players(event["title"])
    st = start_ts(event)
    (tmp / "event.json").write_text(json.dumps(event, indent=1))
    for m in event["markets"]:
        who = outcome_by_colour(m["question"], white, black)
        token = json.loads(m["clobTokenIds"])[0]
        trades = paged("/trades", {"condition": m["conditionId"], "taker_only": "false"})
        hist = minutes_or_empty(token, st - DAY, st + DAY)
        (tmp / f"trades_{who}.json").write_text(json.dumps(trades))
        (tmp / f"history_{who}.json").write_text(json.dumps(hist))
        time.sleep(0.2)
    tmp.rename(folder)  # only complete downloads get the real name
    add_taker(folder)
    return folder


def minutes_or_empty(token: str, start: int, end: int) -> list[dict]:
    """Minute prices, or [] once the retired endpoint answers 410 Gone."""
    try:
        return poly_minutes(token, start, end)
    except urllib.error.HTTPError as exc:
        if exc.code == 410:
            return []
        raise


def add_taker(folder: Path) -> None:
    """Add taker_<outcome>.json to a game folder that lacks it (older downloads); existing files are kept."""
    event = json.loads((folder / "event.json").read_text())
    white, black = players(event["title"])
    for m in event["markets"]:
        dest = folder / f"taker_{outcome_by_colour(m['question'], white, black)}.json"
        if dest.exists():
            continue
        rows = paged("/trades", {"condition": m["conditionId"], "taker_only": "true"})
        dest.with_suffix(".partial").write_text(json.dumps(rows))
        dest.with_suffix(".partial").rename(dest)
        time.sleep(0.2)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    games = discover()
    for e in games:
        st = datetime.fromtimestamp(start_ts(e), UTC).strftime("%Y-%m-%d %H:%M")
        print(f"{st}  {e['title'][:85]:<85} vol {float(e.get('volume') or 0):>9,.0f}")
    print(f"{len(games)} closed classical per-game events")
    if a.list:
        return
    for i, e in enumerate(games, 1):
        folder = download(e)
        add_taker(folder)
        n = sum(len(json.loads(p.read_text())) for p in folder.glob("trades_*.json"))
        print(f"[{i}/{len(games)}] {e['slug']}: {n} trades")


if __name__ == "__main__":
    main()
