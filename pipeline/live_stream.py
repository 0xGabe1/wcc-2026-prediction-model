"""
Game-day streamer: the Polymarket order book (websocket) and the Lichess broadcast (streamed PGN) in one log,
to measure how fast the book reacts to moves.

Every message is appended to data/raw/live/<UTC date>_stream.jsonl (append-only raw data), stamped with our
receive time "t" (unix s):
  {"t", "src": "meta", "tokens": {player: yes-token id}, "round": id,         once per connection
   "game_tokens": {outcome: {"yes", "no"}}, "game": n}                         (with --game)
  {"t", "src": "poly", "msg": <raw Polymarket message>}                         book / price_change / last_trade_price
  {"t", "src": "lichess", "ply", "san", "clock", "result"}                      each new ply as it arrives
Polymarket messages carry the exchange's own "timestamp" (ms), so both clocks are kept.

It prints each move, and each change in Gukesh's quote (best bid / ask, combining his book with the mirror
of Sindarov's) with the seconds since the last move arrived.

`report` measures, for every move, the delay until Gukesh's quote next changed, against how often it
changes in a random window of the same length (so a 'reaction' can be told apart from normal quoting).

With --game N it also subscribes to that game's market (Gukesh / draw / Sindarov, Yes and No tokens) and
prints its quotes; the Lichess round is found by number.

Usage:
  caffeinate -dims uv run python -m pipeline.live_stream record --game 13 --hours 7
  caffeinate -dims uv run python -m pipeline.live_stream record --round fnmEB1kH --hours 7
  uv run python -m pipeline.live_stream report data/raw/live/20261126_stream.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import threading
import time
import urllib.request
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import chess.pgn
import numpy as np
import websockets

from pipeline.live_engine import GUKESH_NAME, fetch
from pipeline.live_recorder import poly_markets

OUT = Path("data/raw/live")
POLY_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
LICHESS_STREAM = "https://lichess.org/api/stream/broadcast/round/{round_id}.pgn"
READ_TIMEOUT = 600  # s; a long think means a quiet stream, and a reconnect re-sends the PGN
POLL_EVERY = 2.0  # s between Lichess round-PGN requests
PING_EVERY = 10  # Polymarket drops idle sockets; it answers "PING" with "PONG"
WINDOWS = (5, 15, 30, 60)  # seconds, for the reaction report


# ---------- log ----------


class Log:
    """Thread-safe JSON-lines appender (the Lichess reader runs in a thread)."""

    def __init__(self, out: Path = OUT) -> None:
        self.out, self.lock = out, threading.Lock()
        out.mkdir(parents=True, exist_ok=True)

    def write(self, row: dict) -> None:
        path = self.out / f"{datetime.fromtimestamp(row['t'], UTC):%Y%m%d}_stream.jsonl"
        with self.lock, path.open("a") as f:
            f.write(json.dumps(row) + "\n")


def hms(t: float) -> str:
    return datetime.fromtimestamp(t, UTC).strftime("%H:%M:%S.%f")[:-3]


# ---------- Lichess ----------


class PgnSplitter:
    """Feed streamed lines; returns one game's PGN text each time a game's movetext is complete."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.in_moves = False

    def feed(self, line: str) -> str | None:
        line = line.rstrip("\r\n")
        if not line.strip():
            if self.in_moves:  # blank line after movetext: game complete
                text, self.lines, self.in_moves = "\n".join(self.lines) + "\n", [], False
                return text
            if self.lines:
                self.lines.append("")  # blank between headers and movetext
            return None
        if not line.startswith("["):
            self.in_moves = True
        self.lines.append(line)
        return None


def gukesh_plies(pgn_text: str) -> tuple[list[tuple[int, str, float | None]], str] | None:
    """(ply, SAN, mover's clock) for every ply of the game, and its result; None if not the Gukesh game."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return None
    h = game.headers
    if GUKESH_NAME not in h.get("White", "") + h.get("Black", ""):
        return None
    board, plies = game.board(), []
    for i, node in enumerate(game.mainline(), start=1):
        plies.append((i, board.san(node.move), node.clock()))
        board.push(node.move)
    return plies, h.get("Result", "*")


class MoveTracker:
    """Turns repeated full-game PGNs into new-ply events (and a result event once)."""

    def __init__(self) -> None:
        self.n, self.result, self.seen = 0, "*", False

    def update(self, plies: list[tuple[int, str, float | None]], result: str) -> list[dict]:
        new = [{"ply": p, "san": s, "clock": c} for p, s, c in plies[self.n :]]
        if (
            len(plies) < self.n
        ):  # a correction (takeback in the relay): restart from the shorter game
            new = []
        self.n = len(plies)
        if result != self.result and result != "*":
            new.append({"ply": self.n, "san": None, "clock": None, "result": result})
        self.result = result
        if not self.seen:  # the first PGN after starting holds moves played before we connected
            new = [{**e, "backfill": True} for e in new]
        self.seen = True
        return new


def games_in(text: str) -> Iterator[str]:
    """Each game's PGN in a multi-game PGN text."""
    sp = PgnSplitter()
    for line in (text + "\n\n").splitlines():
        if (g := sp.feed(line)) is not None:
            yield g


def lichess_reader(
    round_id: str, log: Log, stop: threading.Event, on_move, poll: float | None = POLL_EVERY
) -> None:
    """Blocking, until `stop` is set: poll the round PGN every `poll` s, or hold the stream open if None.

    The stream proved unreliable live in game 3 (an open connection stopped receiving updates while a
    fresh request had them), so polling is the default.
    """
    tracker = MoveTracker()
    via = "stream" if poll is None else "poll"

    def emit(text: str) -> None:
        parsed = gukesh_plies(text)
        if parsed is None:
            return
        t = time.time()
        for ev in tracker.update(*parsed):
            row = {"t": t, "src": "lichess", "via": via, "round": round_id, **ev}
            log.write(row)
            if not ev.get("backfill"):
                on_move(row)

    while not stop.is_set():
        try:
            if poll is not None:
                for g in games_in(fetch(round_id)):
                    emit(g)
                stop.wait(poll)
                continue
            url = LICHESS_STREAM.format(round_id=round_id)
            req = urllib.request.Request(url, headers={"User-Agent": "wcc-live-stream"})
            with urllib.request.urlopen(req, timeout=READ_TIMEOUT) as resp:
                splitter = PgnSplitter()
                for raw in resp:
                    if stop.is_set():
                        return
                    if (text := splitter.feed(raw.decode("utf-8", "replace"))) is not None:
                        emit(text)
        except Exception as exc:  # noqa: BLE001 - never die mid-game; network drops, timeouts: retry
            print(f"[lichess] {exc!r}; retrying", file=sys.stderr, flush=True)
        stop.wait(3)


# ---------- Polymarket ----------


def tops_from(msg: dict | list, tops: dict[str, tuple[float | None, float | None]]) -> None:
    """Update {asset_id: (best bid, best ask)} in place from a book snapshot or price_change message."""
    for m in msg if isinstance(msg, list) else [msg]:
        if "bids" in m and "asks" in m:  # full book snapshot
            bids = [float(x["price"]) for x in m["bids"] if float(x["size"]) > 0]
            asks = [float(x["price"]) for x in m["asks"] if float(x["size"]) > 0]
            tops[m["asset_id"]] = (max(bids, default=None), min(asks, default=None))
        for ch in m.get("price_changes") or []:
            bb, ba = ch.get("best_bid"), ch.get("best_ask")
            tops[ch["asset_id"]] = (
                float(bb) if bb not in (None, "", "0") else None,
                float(ba) if ba not in (None, "", "0", "1") else None,
            )


def gukesh_quote(
    tops: dict[str, tuple[float | None, float | None]], tokens: dict[str, str]
) -> tuple[float | None, float | None]:
    """Best price to sell / buy Gukesh: his own book or the mirror of Sindarov's (as in live_recorder)."""
    gb, ga = tops.get(tokens["gukesh"], (None, None))
    sb, sa = tops.get(tokens["sindarov"], (None, None))
    bids = [x for x in (gb, None if sa is None else round(1 - sa, 4)) if x is not None]
    asks = [x for x in (ga, None if sb is None else round(1 - sb, 4)) if x is not None]
    return (max(bids, default=None), min(asks, default=None))


def outcome_quote(
    tops: dict[str, tuple[float | None, float | None]], yes: str, no: str
) -> tuple[float | None, float | None]:
    """Best price to sell / buy an outcome's Yes: its own book or the mirror of its No book."""
    yb, ya = tops.get(yes, (None, None))
    nb, na = tops.get(no, (None, None))
    bids = [x for x in (yb, None if na is None else round(1 - na, 4)) if x is not None]
    asks = [x for x in (ya, None if nb is None else round(1 - nb, 4)) if x is not None]
    return (max(bids, default=None), min(asks, default=None))


def game_quotes(
    tops: dict[str, tuple[float | None, float | None]], game_tokens: dict[str, dict[str, str]]
) -> dict[str, tuple[float | None, float | None]]:
    return {o: outcome_quote(tops, tk["yes"], tk["no"]) for o, tk in game_tokens.items()}


def subscribed(tokens: dict[str, str], game_tokens: dict[str, dict[str, str]] | None) -> list[str]:
    """Asset ids to subscribe: the match market's Yes tokens, plus Yes and No of each game outcome."""
    ids = list(tokens.values())
    for tk in (game_tokens or {}).values():
        ids += [tk["yes"], tk["no"]]
    return ids


def fmt_quotes(q: dict[str, tuple[float | None, float | None]]) -> str:
    return "  ".join(
        f"{o} {'--' if b is None else f'{b:.3f}'}/{'--' if a is None else f'{a:.3f}'}"
        for o, (b, a) in q.items()
    )


async def poly_stream(
    tokens: dict[str, str],
    log: Log,
    end: float,
    state: dict,
    round_id: str,
    game_tokens: dict[str, dict[str, str]] | None = None,
    game: int | None = None,
) -> None:
    tops: dict[str, tuple[float | None, float | None]] = {}
    quote: tuple[float | None, float | None] = (None, None)
    gquote: dict[str, tuple[float | None, float | None]] = {}
    while time.time() < end:
        try:
            async with websockets.connect(POLY_WS, ping_interval=None, max_size=2**24) as ws:
                ids = subscribed(tokens, game_tokens)
                await ws.send(json.dumps({"assets_ids": ids, "type": "market"}))
                meta = {"t": time.time(), "src": "meta", "tokens": tokens, "round": round_id}
                if game_tokens:
                    meta |= {"game_tokens": game_tokens, "game": game}
                log.write(meta)
                last_ping = time.time()
                while time.time() < end:
                    if time.time() - last_ping > PING_EVERY:
                        await ws.send("PING")
                        last_ping = time.time()
                    try:
                        raw = await asyncio.wait_for(ws.recv(), PING_EVERY)
                    except TimeoutError:
                        continue
                    t = time.time()
                    if raw == "PONG":
                        continue
                    msg = json.loads(raw)
                    log.write({"t": t, "src": "poly", "msg": msg})
                    tops_from(msg, tops)
                    since = state.get("last_move_t")
                    lag = f"  +{t - since:6.1f}s after {state['last_move']}" if since else ""
                    q = gukesh_quote(tops, tokens)
                    if q != quote and None not in q:
                        print(f"{hms(t)}  match Gukesh {q[0]:.3f} / {q[1]:.3f}{lag}", flush=True)
                        quote = q
                    if game_tokens:
                        gq = game_quotes(tops, game_tokens)
                        if gq != gquote:
                            print(f"{hms(t)}  game  {fmt_quotes(gq)}{lag}", flush=True)
                            gquote = gq
        except Exception as exc:  # noqa: BLE001 - never die mid-game; dropped socket: reconnect (a fresh snapshot re-syncs the book)
            print(f"[poly] {exc!r}; reconnecting", file=sys.stderr, flush=True)
            await asyncio.sleep(2)


def game_market(game: int) -> tuple[str, dict[str, dict[str, str]]]:
    """Lichess round id and the game market's Yes / No token per outcome (gukesh, draw, sindarov)."""
    from pipeline import live_trader as lt  # imports live_engine, which this module also uses

    markets = lt.game_markets(lt.find_event(game))
    return lt.round_id(game), {o: {"yes": m.yes, "no": m.no} for o, m in markets.items()}


def record(
    round_id: str,
    hours: float,
    out: Path = OUT,
    poll: float | None = POLL_EVERY,
    game_tokens: dict[str, dict[str, str]] | None = None,
    game: int | None = None,
) -> None:
    tokens, _ = poly_markets()
    log, state, stop = Log(out), {}, threading.Event()
    end = time.time() + hours * 3600

    def on_move(row: dict) -> None:
        label = (
            row.get("result")
            or f"{(row['ply'] + 1) // 2}{'.' if row['ply'] % 2 else '...'}{row['san']}"
        )
        state.update(last_move_t=row["t"], last_move=label)
        print(f"{hms(row['t'])}  move  {label}", flush=True)

    reader = threading.Thread(
        target=lichess_reader, args=(round_id, log, stop, on_move, poll), daemon=True
    )
    reader.start()
    try:
        asyncio.run(poly_stream(tokens, log, end, state, round_id, game_tokens, game))
    finally:
        stop.set()
    print(f"done; logged to {out}", file=sys.stderr)


# ---------- report ----------


def read_log(paths: Iterable[Path]) -> Iterator[dict]:
    for path in paths:
        with path.open() as f:
            for line in f:
                yield json.loads(line)


def timelines(rows: Iterable[dict]) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Moves, and the times Gukesh's quote changed (our receive time and exchange time, s)."""
    moves, recv, exch = [], [], []
    tops: dict = {}
    tokens: dict | None = None
    quote = (None, None)
    for r in rows:
        if r["src"] == "meta":
            tokens, tops, quote = r["tokens"], {}, (None, None)
        elif r["src"] == "lichess" and not r.get("backfill"):
            moves.append(r)
        elif r["src"] == "poly" and tokens:
            tops_from(r["msg"], tops)
            q = gukesh_quote(tops, tokens)
            if q != quote and None not in q:
                if None not in quote:  # skip the first quote after (re)connecting
                    recv.append(r["t"])
                    ts = [
                        m.get("timestamp")
                        for m in (r["msg"] if isinstance(r["msg"], list) else [r["msg"]])
                    ]
                    exch.append(max(int(x) for x in ts if x) / 1000 if any(ts) else r["t"])
                quote = q
    return moves, np.array(recv), np.array(exch)


def first_change_after(t: float, changes: np.ndarray) -> float | None:
    i = np.searchsorted(changes, t, side="right")
    return float(changes[i] - t) if i < len(changes) else None


def background_rate(
    changes: np.ndarray, start: float, end: float, window: float, n: int = 2000
) -> float:
    """Share of random windows of this length, between start and end, that contain a quote change."""
    rng = np.random.default_rng(0)
    ts = rng.uniform(start, max(start, end - window), n)
    d = np.array([first_change_after(t, changes) for t in ts], dtype=float)
    return float(np.mean(np.nan_to_num(d, nan=np.inf) <= window))


def report(paths: list[Path]) -> str:
    moves, recv, exch = timelines(read_log(paths))
    if not moves or len(recv) == 0:
        return "No moves or no quote changes in the log."
    order = np.argsort(recv)
    recv, exch = recv[order], exch[order]
    start, end = moves[0]["t"], moves[-1]["t"]
    lines = [
        f"{len(moves)} move events, {len(recv)} Gukesh quote changes between {hms(start)} and {hms(end)}.",
        "",
        "| Move | Arrived (UTC) | Next quote change (s) |",
        "|---|---|---|",
    ]
    delays = []
    for m in moves:
        d = first_change_after(m["t"], recv)
        delays.append(np.inf if d is None else d)
        label = (
            m.get("result") or f"{(m['ply'] + 1) // 2}{'.' if m['ply'] % 2 else '...'}{m['san']}"
        )
        lines.append(f"| {label} | {hms(m['t'])} | {'—' if d is None else f'{d:.1f}'} |")
    delays = np.array(delays)
    lines += [
        "",
        "| Window | Moves followed by a change | Random windows with a change |",
        "|---|---|---|",
    ]
    for w in WINDOWS:
        lines.append(
            f"| {w}s | {np.mean(delays <= w):.2f} | {background_rate(recv, start, end, w):.2f} |"
        )
    lag = recv - exch
    lines += [
        "",
        f"Our receive time minus exchange timestamp: median {np.median(lag):.2f}s, 95th pct {np.quantile(lag, 0.95):.2f}s.",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record")
    rec.add_argument("--game", type=int, help="match game number: also records its game market")
    rec.add_argument("--round", help="Lichess broadcast round id (found from --game if omitted)")
    rec.add_argument("--hours", type=float, default=7)
    rec.add_argument(
        "--lichess-stream", action="store_true", help="use the Lichess stream, not polling"
    )
    rec.add_argument("--out", type=Path, default=OUT, help="log directory (default data/raw/live)")
    rep = sub.add_parser("report")
    rep.add_argument("paths", nargs="+", type=Path)
    args = ap.parse_args()
    if args.cmd == "record":
        round_id, game_tokens = args.round, None
        if args.game is not None:
            g_round, game_tokens = game_market(args.game)
            round_id = round_id or g_round
            print(f"Game {args.game}: round {round_id}, game market tokens found", file=sys.stderr)
        if round_id is None:
            raise SystemExit("give --game or --round")
        poll = None if args.lichess_stream else POLL_EVERY
        record(round_id, args.hours, args.out, poll, game_tokens, args.game)
    else:
        print(report(args.paths))


if __name__ == "__main__":
    main()
