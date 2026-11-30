"""
Live trader for the per-game Polymarket markets ("Gukesh vs. Sindarov: Game N": Gukesh / draw / Sindarov).

Every few seconds:
  1. fetch the game's Lichess broadcast PGN; price every new position with the same models as
     pipeline.live_engine (Stockfish eval -> position model, and the clock model)
  2. fetch the order books of the three outcome markets (Yes and No side of each)
  3. buy the side with the largest expected profit if its edge clears the threshold, with a fill-or-kill
     limit order (fills completely at the limit or better, or not at all: no resting orders, nothing to cancel)

Edge per share = model probability - price - taker fee, where the probability is the less favourable of the
position model and the clock model (both must agree). Price walks up the ask levels while the edge still
clears --min-edge. "Selling" an outcome is buying its No token.

Guards: positions from move 11 on only (the position model's range), no trade on a position whose eval jumped
more than --max-jump centipawns from the previous one (e.g. mid-sacrifice), at most one order per outcome-side
per position, never the opposite side of an outcome already held, prices within [0.02, 0.98], stop when the
game has a result, when the file STOP exists in the working directory, after --hours, or on Ctrl-C.

Limits: --budget total (also capped at the wallet's USDC balance in live mode), --max-order per order,
--max-position per outcome-side; all in dollars including fees. Spend is counted at the worst case (limit
price x shares + fee) and rebuilt from the log on restart, so a restart cannot reset the budget.
Positions are held to resolution; there is no exit logic.

Telegram alerts (start, every order, errors, stop) go out when TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are
in .env; see pipeline/alerts.py for the two-minute setup. --no-alerts turns them off.

Every position, order and response is appended to data/raw/live/<UTC date>_trader_g<N>.jsonl.

Live mode needs, in .env (gitignored):
  POLY_PRIVATE_KEY      the wallet's private key (export it from Polymarket's settings)
  POLY_SIGNATURE_TYPE   0 = plain wallet (EOA), 1 = Polymarket email / Magic account, 2 = browser-wallet proxy
  POLY_FUNDER           the Polymarket proxy wallet address that holds the USDC (types 1 and 2)
Fund that wallet with no more than you are willing to lose: the wallet balance is the real hard limit.

Usage:
  uv run python -m pipeline.live_trader --game 7                 # dry run: logs what it would trade
  caffeinate -dims uv run python -m pipeline.live_trader --game 7 --live --budget 100
  touch STOP                                                     # stop it (then rm STOP)
Earlier results and colours are read from the broadcast; the game market and Lichess round are found by number.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import chess.pgn

from features import clock_model as cm
from features import position_model as pm
from features.engine import START_PLY
from pipeline import alerts
from pipeline import live_engine as le
from pipeline.live_recorder import poly_fee
from pipeline.polymarket import CLOB, GAMMA, get

BROADCAST_ID = "qfkdt8mn"
BROADCAST_JSON = f"https://lichess.org/api/broadcast/{BROADCAST_ID}"
BROADCAST_PGN = f"https://lichess.org/api/broadcast/{BROADCAST_ID}.pgn"
OUT = Path("data/raw/live")
KILL_FILE = Path("STOP")
OUTCOMES = ("gukesh", "draw", "sindarov")
SIDES = ("yes", "no")
PRICE_MIN, PRICE_MAX = 0.02, 0.98
MIN_NOTIONAL = 1.0  # Polymarket's minimum for a marketable order, in dollars
SCORE_GUKESH = {
    "1-0": ("W", "L"),
    "0-1": ("L", "W"),
    "1/2-1/2": ("D", "D"),
}  # (Gukesh White, Black)


# --------------------------------------------------------------------------- #
# Types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Limits:
    budget: float = 100.0
    max_order: float = 20.0
    max_position: float = 40.0
    min_edge: float = 0.05
    max_jump_cp: int = 150
    min_shares: float = 5.0
    min_ply: int = START_PLY


@dataclass(frozen=True)
class Level:
    price: float
    size: float


@dataclass(frozen=True)
class MarketInfo:
    yes: str  # token ids
    no: str
    rate: float
    exponent: float
    tick: str
    neg_risk: bool
    min_shares: float


@dataclass(frozen=True)
class Order:
    outcome: str
    side: str
    token: str
    price: float  # limit: the highest ask level taken
    shares: float
    cost: float  # worst case: sum of level price x shares + fee
    fair: float  # model probability of this side paying out
    edge: float  # per share at the limit level, after fee
    profit: float  # expected profit at the planned fills

    @property
    def key(self) -> tuple[str, str]:
        return (self.outcome, self.side)


@dataclass
class Ledger:
    spent: float = 0.0
    by_key: dict[tuple[str, str], float] = field(default_factory=dict)
    traded: set[tuple[str, str, int]] = field(default_factory=set)  # (outcome, side, ply)

    def add(self, order: Order, ply: int) -> None:
        self.spent += order.cost
        self.by_key[order.key] = self.by_key.get(order.key, 0.0) + order.cost
        self.traded.add((order.outcome, order.side, ply))


# --------------------------------------------------------------------------- #
# Pure pieces
# --------------------------------------------------------------------------- #
def load_env(text: str) -> dict[str, str]:
    """KEY=VALUE lines of a .env file; comments, blanks and surrounding quotes ignored."""
    out = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.removeprefix("export ").split("=", 1)
        out[k.strip()] = v.strip().strip("'\"")
    return out


def pick_event(events: Iterable[Mapping], game: int) -> Mapping:
    """The 'Gukesh vs. Sindarov: Game N' (or 'Sindarov vs. Gukesh: Game N') event among search results."""
    hits = [
        e
        for e in events
        if str(e.get("title", "")).endswith(f": Game {game}")
        and "Gukesh" in e.get("title", "")
        and "Sindarov" in e.get("title", "")
    ]
    if len(hits) != 1:
        raise ValueError(f"expected one Polymarket event for game {game}, found {len(hits)}")
    return hits[0]


def outcome_of(question: str) -> str:
    q = question.lower()
    if "draw" in q:
        return "draw"
    if q.startswith("will gukesh"):
        return "gukesh"
    if q.startswith(("will javokhir sindarov", "will sindarov")):
        return "sindarov"
    raise ValueError(f"unrecognised game market: {question}")


def game_markets(event: Mapping) -> dict[str, MarketInfo]:
    """Outcome -> token ids and fee/tick parameters, from a gamma event."""
    out = {}
    for m in event["markets"]:
        yes, no = json.loads(m["clobTokenIds"])
        fees = m.get("feeSchedule") or {}
        out[outcome_of(m["question"])] = MarketInfo(
            yes=yes,
            no=no,
            rate=float(fees.get("rate", 0.0)) if m.get("feesEnabled") else 0.0,
            exponent=float(fees.get("exponent", 1.0)),
            tick=str(m.get("orderPriceMinTickSize", "0.01")),
            neg_risk=bool(m.get("negRisk", False)),
            min_shares=float(m.get("orderMinSize", 5)),
        )
    if set(out) != set(OUTCOMES):
        raise ValueError(
            f"game event should have Gukesh / draw / Sindarov markets, got {sorted(out)}"
        )
    return out


def results_before(pgn_text: str, game: int) -> tuple[str, list[str]]:
    """Who had White in game 1, and Gukesh's W/D/L in games 1..game-1, from the broadcast PGN."""
    stream, by_round = io.StringIO(pgn_text), {}
    while (h := chess.pgn.read_headers(stream)) is not None:
        rnd = int(h.get("Round", "0").split(".")[0])
        by_round[rnd] = (h.get("White", ""), h.get("Result", "*"))
    if 1 not in by_round:
        raise ValueError("game 1 not in the broadcast PGN")
    first_white = "gukesh" if "Gukesh" in by_round[1][0] else "sindarov"
    results = []
    for rnd in range(1, game):
        white, result = by_round.get(rnd, ("", "*"))
        if result not in SCORE_GUKESH:
            raise ValueError(f"game {rnd} has no result yet ({result})")
        results.append(SCORE_GUKESH[result][0 if "Gukesh" in white else 1])
    return first_white, results


def side_prob(g: Sequence[float], outcome: str, side: str) -> float:
    """P(this side pays out), from Gukesh-view (win, draw, loss)."""
    q = g[OUTCOMES.index(outcome)]
    return q if side == "yes" else 1.0 - q


def fair_prob(
    g_main: Sequence[float], g_clock: Sequence[float] | None, outcome: str, side: str
) -> float:
    """The less favourable of the two models: an edge must hold under both."""
    ps = [side_prob(g_main, outcome, side)]
    if g_clock is not None:
        ps.append(side_prob(g_clock, outcome, side))
    return min(ps)


def asks_of(book: Mapping) -> list[Level]:
    """Ask levels of a CLOB book, best (lowest) first."""
    return sorted(
        (Level(float(a["price"]), float(a["size"])) for a in book.get("asks", [])),
        key=lambda lv: lv.price,
    )


def plan_fill(
    asks: Sequence[Level], fair: float, room: float, info: MarketInfo, limits: Limits
) -> tuple[float, float, float, float, float] | None:
    """Walk the asks while the edge clears min_edge and dollars remain.
    Returns (limit price, shares, worst-case cost, edge at the limit, expected profit) or None."""
    shares = cost = profit = 0.0
    limit = edge = None
    for lv in asks:
        if not PRICE_MIN <= lv.price <= PRICE_MAX:
            break
        per_share = lv.price + poly_fee(lv.price, info.rate, info.exponent)
        e = fair - per_share
        if e < limits.min_edge:
            break
        take = math.floor(min(lv.size, (room - cost) / per_share))
        if take <= 0:
            break
        shares += take
        cost += take * per_share
        profit += take * e
        limit, edge = lv.price, e
    if limit is None or shares < max(limits.min_shares, info.min_shares):
        return None
    if shares * limit < MIN_NOTIONAL:
        return None
    return limit, shares, round(cost, 6), edge, profit


def decide(
    row: Mapping,
    prev_cp: int | None,
    books: Mapping[tuple[str, str], Mapping],
    markets: Mapping[str, MarketInfo],
    ledger: Ledger,
    limits: Limits,
) -> tuple[Order | None, str]:
    """The best order for this position and these books, or None with the reason."""
    if row["source"] != "position" or row["ply"] < limits.min_ply:
        return None, f"source {row['source']}"
    if row["cp"] is None or prev_cp is None:
        return None, "no previous eval"
    if abs(row["cp"] - prev_cp) > limits.max_jump_cp:
        return None, f"eval jump {prev_cp} -> {row['cp']}"
    budget_left = limits.budget - ledger.spent
    best: Order | None = None
    for outcome in OUTCOMES:
        info = markets[outcome]
        for side in SIDES:
            opposite = (outcome, "no" if side == "yes" else "yes")
            if (outcome, side, row["ply"]) in ledger.traded or ledger.by_key.get(opposite, 0) > 0:
                continue
            room = min(
                limits.max_order,
                limits.max_position - ledger.by_key.get((outcome, side), 0.0),
                budget_left,
            )
            if room < MIN_NOTIONAL:
                continue
            fair = fair_prob(row["g"], row.get("g_clock"), outcome, side)
            plan = plan_fill(asks_of(books[(outcome, side)]), fair, room, info, limits)
            if plan is None:
                continue
            price, shares, cost, edge, profit = plan
            token = info.yes if side == "yes" else info.no
            cand = Order(outcome, side, token, price, shares, cost, fair, edge, profit)
            if best is None or cand.profit > best.profit:
                best = cand
    return best, "ok" if best else "no edge"


def edge_table(
    row: Mapping, books: Mapping[tuple[str, str], Mapping], markets: Mapping[str, MarketInfo]
) -> list[dict]:
    """Best ask and edge after fee for every outcome-side (for the log, whether or not it trades)."""
    out = []
    for outcome in OUTCOMES:
        info = markets[outcome]
        for side in SIDES:
            fair = fair_prob(row["g"], row.get("g_clock"), outcome, side)
            asks = asks_of(books[(outcome, side)])
            ask = asks[0] if asks else None
            edge = (
                None
                if ask is None
                else fair - ask.price - poly_fee(ask.price, info.rate, info.exponent)
            )
            out.append(
                {
                    "outcome": outcome,
                    "side": side,
                    "fair": round(fair, 4),
                    "ask": None if ask is None else ask.price,
                    "size": None if ask is None else ask.size,
                    "edge": None if edge is None else round(edge, 4),
                }
            )
    return out


def tag(live: bool) -> str:
    return "[LIVE]" if live else "[DRY]"


def order_text(
    order: Order, filled: bool | None, spent: float, budget: float, live: bool, san: str
) -> str:
    status = {
        True: "FILLED",
        False: "not filled",
        None: "UNKNOWN (counted as spent; check Polymarket)",
    }
    return (
        f"{tag(live)} {status[filled]}: buy {order.outcome} {order.side.upper()} "
        f"{order.shares:g} @ <= {order.price:.2f} after {san}\n"
        f"fair {order.fair:.3f}, edge {order.edge:+.3f}/share, cost ${order.cost:.2f}, "
        f"exp. profit ${order.profit:.2f}\nspent ${spent:.2f} of ${budget:.2f}"
    )


def stop_text(reason: str, ledger: Ledger, live: bool, game: int) -> str:
    held = (
        ", ".join(f"{o} {s.upper()} ${v:.2f}" for (o, s), v in ledger.by_key.items()) or "nothing"
    )
    return f"{tag(live)} game {game} trader stopped ({reason}). Spent ${ledger.spent:.2f}: {held}"


def ledger_from_log(lines: Iterable[str], live: bool) -> Ledger:
    """Spend so far from earlier runs' order records (live and dry runs are kept apart)."""
    ledger = Ledger()
    for line in lines:
        rec = json.loads(line)
        if rec.get("kind") != "order" or rec.get("live") != live or not rec.get("counted"):
            continue
        o = rec["order"]
        ledger.add(Order(**o), rec["ply"])
    return ledger


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #
class Executor(Protocol):
    live: bool

    def place(self, order: Order, info: MarketInfo) -> tuple[bool, dict]: ...


class DryRun:
    """Assumes the planned fills happen (the book was just read)."""

    live = False

    def place(self, order: Order, info: MarketInfo) -> tuple[bool, dict]:
        return True, {"status": "dry"}


class Live:
    def __init__(self, env: Mapping[str, str]) -> None:
        from py_clob_client.client import ClobClient

        missing = [k for k in ("POLY_PRIVATE_KEY", "POLY_SIGNATURE_TYPE") if not env.get(k)]
        if missing:
            raise SystemExit(f"live mode needs {', '.join(missing)} in .env")
        self.sig = int(env["POLY_SIGNATURE_TYPE"])
        self.client = ClobClient(
            CLOB,
            chain_id=137,
            key=env["POLY_PRIVATE_KEY"],
            signature_type=self.sig,
            funder=env.get("POLY_FUNDER") or None,
        )
        self.client.set_api_creds(self.client.create_or_derive_api_creds())

    live = True

    def balance(self) -> float:
        from py_clob_client.clob_types import AssetType, BalanceAllowanceParams

        r = self.client.get_balance_allowance(
            BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=self.sig)
        )
        return int(r["balance"]) / 1e6

    def place(self, order: Order, info: MarketInfo) -> tuple[bool, dict]:
        from py_clob_client.clob_types import OrderArgs, OrderType, PartialCreateOrderOptions
        from py_clob_client.order_builder.constants import BUY

        signed = self.client.create_order(
            OrderArgs(token_id=order.token, price=order.price, size=order.shares, side=BUY),
            PartialCreateOrderOptions(tick_size=info.tick, neg_risk=info.neg_risk),
        )
        from py_clob_client.exceptions import PolyApiException

        try:
            resp = self.client.post_order(signed, OrderType.FOK)
        except PolyApiException as exc:  # 4xx: the exchange rejected it (e.g. FOK could not fill)
            if exc.status_code is not None and 400 <= exc.status_code < 500:
                return False, {"status_code": exc.status_code, "error": exc.error_msg}
            raise  # 5xx / no response: state unknown, the caller counts the spend
        return bool(resp.get("success")) and resp.get("status") == "matched", resp


# --------------------------------------------------------------------------- #
# I/O and loop
# --------------------------------------------------------------------------- #
def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "chess-wcc-research"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode()


def round_id(game: int) -> str:
    rounds = json.loads(fetch_text(BROADCAST_JSON))["rounds"]
    hits = [r["id"] for r in rounds if r["name"] == f"Game {game}"]
    if len(hits) != 1:
        raise SystemExit(f"no Lichess round named 'Game {game}'")
    return hits[0]


def find_event(game: int) -> Mapping:
    found = get(
        f"{GAMMA}/public-search", {"q": f"Gukesh Sindarov Game {game}", "limit_per_type": 20}
    )
    slug = pick_event(found.get("events", []), game)["slug"]
    return get(f"{GAMMA}/events", {"slug": slug})[0]


def fetch_books(markets: Mapping[str, MarketInfo]) -> dict[tuple[str, str], dict]:
    return {
        (o, s): get(f"{CLOB}/book", {"token_id": m.yes if s == "yes" else m.no})
        for o, m in markets.items()
        for s in SIDES
    }


def log_path(game: int) -> Path:
    return OUT / f"{datetime.now(UTC).strftime('%Y%m%d')}_trader_g{game}.jsonl"


def earlier_lines(game: int) -> list[str]:
    lines = []
    for p in sorted(OUT.glob(f"*_trader_g{game}.jsonl")):
        lines += p.read_text().splitlines()
    return lines


def run(
    game: int, limits: Limits, live: bool, every: float, hours: float, use_alerts: bool = True
) -> None:
    env = load_env(Path(".env").read_text()) if Path(".env").exists() else {}
    notifier = alerts.from_env(env) if use_alerts else alerts.Notifier()
    try:
        first_white, results = results_before(fetch_text(BROADCAST_PGN), game)
        rid = round_id(game)
        event = find_event(game)
        markets = game_markets(event)
        pregame, after, now = le.match_setup(results, first_white)
        model = pm.load()
        clock_model = pm.load(cm.PARAMS_OUT) if cm.PARAMS_OUT.exists() else None
        if live:
            executor: Executor = Live(env)
            bal = executor.balance()
            if bal < limits.budget:
                print(f"wallet holds ${bal:.2f}: budget capped from ${limits.budget:.2f}")
                limits = Limits(**{**asdict(limits), "budget": bal})
        else:
            executor = DryRun()
    except BaseException as exc:
        notifier.send(f"{tag(live)} game {game} trader FAILED TO START: {exc!r}"[:500])
        notifier.close()
        raise
    ledger = ledger_from_log(earlier_lines(game), live)
    out = log_path(game)
    OUT.mkdir(parents=True, exist_ok=True)

    def log(rec: dict) -> None:
        with out.open("a") as f:
            f.write(json.dumps({"t": time.time(), "game": game, "live": live, **rec}) + "\n")

    print(
        f"{'LIVE' if live else 'DRY RUN'}  game {game} ({event['title']}), round {rid}, results so far "
        f"{' '.join(results) or '-'}\nmatch price {now:.3f}; limits {asdict(limits)}; "
        f"already spent ${ledger.spent:.2f}\nlog {out}"
    )
    notifier.send(
        f"{tag(live)} game {game} trader started: {event['title']}, results {' '.join(results) or '-'}, "
        f"budget ${limits.budget:.2f}, already spent ${ledger.spent:.2f}, min edge {limits.min_edge:.2f}"
    )
    print(f"telegram alerts {'on' if notifier.enabled else 'off'}")
    log(
        {
            "kind": "start",
            "event": event["slug"],
            "round": rid,
            "results": results,
            "limits": asdict(limits),
            "spent": ledger.spent,
        }
    )

    evaluator = le.Evaluator()
    rows: list[dict] = []
    edges_logged = -1
    end = time.time() + hours * 3600
    reason = f"{hours:g} h limit"
    try:
        while time.time() < end:
            if KILL_FILE.exists():
                print("STOP file found: stopping")
                reason = "STOP file"
                break
            try:
                g = le.parse_round(le.fetch(rid))
                for ply in g.plies[len(rows) :]:
                    cp = evaluator(ply.fen) if ply.ply >= START_PLY else None
                    r = le.price_ply(g, ply, cp, model, pregame, after, rid, clock_model)
                    r["g"] = (r["g_win"], r["g_draw"], r["g_loss"])
                    rows.append(r)
                    log(
                        {
                            "kind": "position",
                            **{
                                k: r[k]
                                for k in (
                                    "ply",
                                    "san",
                                    "cp",
                                    "g",
                                    "g_clock",
                                    "fair",
                                    "fair_clock",
                                    "clock_white",
                                    "clock_black",
                                    "source",
                                )
                            },
                        }
                    )
                    print(le.line(r, g.gukesh_white))
                if g.result != "*":
                    print(f"game over: {g.result}")
                    reason = f"game over {g.result}"
                    break
                if not rows:
                    time.sleep(every)
                    continue
                row = rows[-1]
                prev_cp = rows[-2]["cp"] if len(rows) > 1 else None
                books = fetch_books(markets)
                order, why = decide(row, prev_cp, books, markets, ledger, limits)
                if row["ply"] != edges_logged and row["source"] == "position":
                    table = edge_table(row, books, markets)
                    log({"kind": "edges", "ply": row["ply"], "why": why, "edges": table})
                    best = max(
                        (e for e in table if e["edge"] is not None),
                        key=lambda e: e["edge"],
                        default=None,
                    )
                    if best:
                        print(
                            f"  best edge {best['outcome']} {best['side'].upper()} "
                            f"{best['edge']:+.3f} (fair {best['fair']:.3f}, ask {best['ask']:.2f}); {why}"
                        )
                    edges_logged = row["ply"]
                if order is not None:
                    try:
                        filled, resp = executor.place(order, markets[order.outcome])
                    except Exception as exc:  # noqa: BLE001
                        # unknown state: count the spend, to stay inside the budget
                        filled, resp = None, {"error": repr(exc)}
                    counted = filled is not False
                    if counted:
                        ledger.add(order, row["ply"])
                    else:
                        ledger.traded.add((order.outcome, order.side, row["ply"]))
                    log(
                        {
                            "kind": "order",
                            "ply": row["ply"],
                            "order": asdict(order),
                            "filled": filled,
                            "counted": counted,
                            "response": resp,
                        }
                    )
                    notifier.send(
                        order_text(order, filled, ledger.spent, limits.budget, live, row["san"])
                    )
                    print(
                        f"  {'FILLED' if filled else 'NOT FILLED' if filled is False else 'UNKNOWN'}: "
                        f"buy {order.outcome} {order.side.upper()} {order.shares:g} @ <= {order.price:.2f} "
                        f"(fair {order.fair:.3f}, edge {order.edge:+.3f}, cost ${order.cost:.2f}); "
                        f"spent ${ledger.spent:.2f} / ${limits.budget:.2f}"
                    )
            except Exception as exc:  # noqa: BLE001  network or parse trouble: log and keep going
                print(f"  error: {exc!r}")
                log({"kind": "error", "error": repr(exc)})
                notifier.send(
                    f"{tag(live)} game {game} error (repeats muted 5 min): {exc!r}"[:500],
                    key="err:" + alerts.error_key(repr(exc)),
                )
            time.sleep(every)
    except KeyboardInterrupt:
        print("interrupted")
        reason = "interrupted"
    except BaseException as exc:
        reason = f"CRASHED: {exc!r}"[:300]
        raise
    finally:
        evaluator.close()
        log(
            {
                "kind": "stop",
                "spent": ledger.spent,
                "by_key": {f"{o}:{s}": v for (o, s), v in ledger.by_key.items()},
            }
        )
        print(f"stopped; spent ${ledger.spent:.2f}")
        notifier.send(stop_text(reason, ledger, live, game))
        notifier.close()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--game", type=int, required=True)
    ap.add_argument("--live", action="store_true", help="place real orders (default: dry run)")
    ap.add_argument("--budget", type=float, default=Limits.budget)
    ap.add_argument("--max-order", type=float, default=Limits.max_order)
    ap.add_argument("--max-position", type=float, default=Limits.max_position)
    ap.add_argument("--min-edge", type=float, default=Limits.min_edge)
    ap.add_argument("--max-jump", type=int, default=Limits.max_jump_cp)
    ap.add_argument("--every", type=float, default=2.0, help="seconds between polls")
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--no-alerts", action="store_true", help="do not send Telegram alerts")
    a = ap.parse_args()
    limits = Limits(a.budget, a.max_order, a.max_position, a.min_edge, a.max_jump)
    run(a.game, limits, a.live, a.every, a.hours, not a.no_alerts)


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    main()
