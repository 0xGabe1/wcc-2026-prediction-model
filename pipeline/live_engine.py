"""
Live in-game pricer: follow a World Championship game on the Lichess broadcast, evaluate every new position
with Stockfish and turn it into a fair match price for Gukesh.

Per position:
  eval     Stockfish, features.engine.NODES nodes (the scale the position model was trained on)
  game     P(Gukesh win / draw / loss) from features.position_model (eval, move, FIDE ratings from the PGN);
           before ply START_PLY (move 11, outside the training data) the pre-game probabilities from
           models.wcc_match.live are used instead
  +clock   the same from features.clock_model (eval, rating, both clocks; WCC increments, time trouble
           capped at 30 s/move), logged as g_clock / fair_clock; shown next to the main price
  fair     P(win) * price_after[W] + P(draw) * price_after[D] + P(loss) * price_after[L], where price_after
           is live.price's match price after each result of this game (it carries the match's learned
           drawishness and strength shifts)

Known mismatch: the position model's rating term is raw FIDE, the pre-game model is richer (age, blitz gap,
draw tendencies, learned shifts), so the game probabilities can jump at move 11. Fix planned: feed the
pre-game model's edge and draw band into the position model (see models/wcc_match/README.md).

Each new position appends one JSON line to data/raw/live/<UTC date>_engine.jsonl (append-only), with the
poll time, so it can be lined up with the order-book recorder's log:
  {"t", "round", "ply", "san", "fen", "clock_white", "clock_black", "cp", "p_white", "p_draw", "p_black",
   "g_win", "g_draw", "g_loss", "fair", "source", "g_clock", "fair_clock"}

Usage (game day, next to the order-book recorder):
  uv run python -m pipeline.live_engine --round L3j03TZq --first-white sindarov --results "D"
  uv run python -m pipeline.live_engine --round L3j03TZq --first-white sindarov --results "D" --replay
--results are the games before this one (Gukesh's side). Round ids: lichess.org/api/broadcast/qfkdt8mn.
--replay prices every position of the current PGN once, prints, and exits without writing the log.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from features import clock_model as cm
from features import position_model as pm
from features.engine import NODES, START_PLY, score_cp
from models.wcc_match import live

OUT = Path("data/raw/live")
BROADCAST = "https://lichess.org/api/broadcast/round/{round_id}.pgn"
GUKESH_NAME = "Gukesh"
RESULT_WHITE = {"1-0": (1.0, 0.0, 0.0), "1/2-1/2": (0.0, 1.0, 0.0), "0-1": (0.0, 0.0, 1.0)}


@dataclass(frozen=True)
class Ply:
    ply: int  # plies played after this move (1 = after White's first move)
    san: str
    fen: str
    clock: float | None  # mover's remaining seconds after the move


@dataclass(frozen=True)
class LiveGame:
    white: str
    black: str
    white_elo: float
    black_elo: float
    result: str
    plies: list[Ply]

    @property
    def gukesh_white(self) -> bool:
        return GUKESH_NAME in self.white


# --------------------------------------------------------------------------- #
# Pure pieces
# --------------------------------------------------------------------------- #
def parse_round(pgn_text: str) -> LiveGame:
    """The Gukesh game in a broadcast round's PGN, with every ply's SAN, FEN and clock."""
    stream = io.StringIO(pgn_text)
    while (game := chess.pgn.read_game(stream)) is not None:
        h = game.headers
        if GUKESH_NAME in h.get("White", "") or GUKESH_NAME in h.get("Black", ""):
            plies, board = [], game.board()
            for i, node in enumerate(game.mainline(), start=1):
                san = board.san(node.move)
                board.push(node.move)
                plies.append(Ply(i, san, board.fen(), node.clock()))
            return LiveGame(
                h["White"],
                h["Black"],
                float(h["WhiteElo"]),
                float(h["BlackElo"]),
                h.get("Result", "*"),
                plies,
            )
    raise ValueError("no Gukesh game in this round's PGN")


def to_gukesh(
    p_white: tuple[float, float, float], gukesh_white: bool
) -> tuple[float, float, float]:
    """(White win, draw, Black win) -> (Gukesh win, draw, Gukesh loss)."""
    w, d, b = p_white
    return (w, d, b) if gukesh_white else (b, d, w)


def fair_price(g: tuple[float, float, float], after: dict[str, float]) -> float:
    return g[0] * after["W"] + g[1] * after["D"] + g[2] * after["L"]


def game_probs(
    model: dict, game: LiveGame, ply: int, cp: int | None, pregame: tuple[float, float, float]
) -> tuple[tuple[float, float, float], str]:
    """White-view W/D/L for the position after `ply` plies, and which source gave it."""
    if game.result in RESULT_WHITE and ply == len(game.plies):
        return RESULT_WHITE[game.result], "result"
    if ply < START_PLY or cp is None:
        return to_gukesh(pregame, game.gukesh_white), "pregame"  # to_gukesh is its own inverse
    return pm.position_probs(model, cp, ply, game.white_elo, game.black_elo), "position"


def clock_game_probs(
    clock_model: dict | None, game: LiveGame, ply: int, cp: int | None
) -> tuple[float, float, float] | None:
    """White-view W/D/L from the clock model, when it applies (position-model range, both clocks known)."""
    cw, cb = clocks(game, ply)
    if clock_model is None or ply < START_PLY or cp is None or cw is None or cb is None:
        return None
    if game.result in RESULT_WHITE and ply == len(game.plies):
        return RESULT_WHITE[game.result]
    return cm.clock_probs(clock_model, cp, ply, game.white_elo, game.black_elo, cw, cb)


def clocks(game: LiveGame, ply: int) -> tuple[float | None, float | None]:
    """White's and Black's remaining time after `ply` plies (from the latest move of each)."""
    white = next((p.clock for p in reversed(game.plies[:ply]) if p.ply % 2 == 1), None)
    black = next((p.clock for p in reversed(game.plies[:ply]) if p.ply % 2 == 0), None)
    return white, black


def fmt_clock(s: float | None) -> str:
    return "--:--" if s is None else f"{int(s) // 3600}:{int(s) % 3600 // 60:02d}"


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def fetch(round_id: str, tries: int = 3) -> str:
    req = urllib.request.Request(
        BROADCAST.format(round_id=round_id), headers={"User-Agent": "chess-wcc-research"}
    )
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.read().decode()
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


class Evaluator:
    """One Stockfish process; the hash carries over within the game, as in the training runs."""

    def __init__(self, nodes: int = NODES) -> None:
        self.engine = chess.engine.SimpleEngine.popen_uci("stockfish")
        self.engine.configure({"Threads": 1, "Hash": 64})
        self.limit = chess.engine.Limit(nodes=nodes)

    def __call__(self, fen: str) -> int:
        return score_cp(self.engine.analyse(chess.Board(fen), self.limit)["score"])

    def close(self) -> None:
        self.engine.quit()


def match_setup(
    results: list[str], first_white: str
) -> tuple[tuple[float, float, float], dict[str, float], float]:
    """Pre-game Gukesh W/D/L for this game, match price after each result, and the current match price."""
    res = live.price(live.load(), results, live.colours(first_white))
    nxt = res["next"]
    if nxt is None:
        raise SystemExit("the match is already decided")
    g = nxt["probs"]
    return (g.win, g.draw, g.loss), nxt["price_after"], res["p_gukesh"]


def line(row: dict, gukesh_white: bool) -> str:
    move_no = (row["ply"] + 1) // 2
    dots = "." if row["ply"] % 2 == 1 else "..."
    cp = row["cp"]
    ev = "  --  " if cp is None else f"{cp / 100:+6.2f}"
    return (
        f"{datetime.now().strftime('%H:%M:%S')}  {move_no:>3}{dots}{row['san']:<8} eval {ev}  "
        f"G {row['g_win']:.2f}/{row['g_draw']:.2f}/{row['g_loss']:.2f}  fair {row['fair']:.3f}  "
        f"clk W {fmt_clock(row['clock_white'])} B {fmt_clock(row['clock_black'])}"
        f"{'' if row.get('fair_clock') is None else '  | +clock G ' + '/'.join(f'{x:.2f}' for x in row['g_clock']) + f' fair {row["fair_clock"]:.3f}'}"
        f"{'' if row['source'] == 'position' else '  (' + row['source'] + ')'}"
    )


def price_ply(
    game: LiveGame,
    ply: Ply,
    cp: int | None,
    model: dict,
    pregame: tuple[float, float, float],
    after: dict[str, float],
    round_id: str,
    clock_model: dict | None = None,
) -> dict:
    p_white, source = game_probs(model, game, ply.ply, cp, pregame)
    g = to_gukesh(p_white, game.gukesh_white)
    cw, cb = clocks(game, ply.ply)
    pc = clock_game_probs(clock_model, game, ply.ply, cp)
    gc = None if pc is None else to_gukesh(pc, game.gukesh_white)
    return {
        "t": time.time(),
        "round": round_id,
        "ply": ply.ply,
        "san": ply.san,
        "fen": ply.fen,
        "clock_white": cw,
        "clock_black": cb,
        "cp": cp,
        "p_white": p_white[0],
        "p_draw": p_white[1],
        "p_black": p_white[2],
        "g_win": g[0],
        "g_draw": g[1],
        "g_loss": g[2],
        "fair": fair_price(g, after),
        "source": source,
        "g_clock": gc,
        "fair_clock": None if gc is None else fair_price(gc, after),
    }


def run(
    round_id: str, results: list[str], first_white: str, every: float, hours: float, replay: bool
) -> None:
    pregame, after, now = match_setup(results, first_white)
    model = pm.load()
    clock_model = pm.load(cm.PARAMS_OUT) if cm.PARAMS_OUT.exists() else None
    print(
        f"Match price now {now:.3f}. This game: Gukesh {pregame[0]:.3f} / {pregame[1]:.3f} / {pregame[2]:.3f}. "
        f"After W/D/L: {after['W']:.3f} / {after['D']:.3f} / {after['L']:.3f}"
    )
    evaluator = Evaluator()
    out = OUT / f"{datetime.now(UTC).strftime('%Y%m%d')}_engine.jsonl"
    done, end = 0, time.time() + hours * 3600
    try:
        while True:
            try:
                game = parse_round(fetch(round_id))
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                print(f"  fetch failed: {exc}")
                time.sleep(every)
                continue
            if done == 0:
                expected_white = live.colours(first_white)[len(results)]
                if game.gukesh_white != expected_white:
                    raise SystemExit(
                        f"colour mismatch: PGN has {game.white} White; check --first-white"
                    )
                print(f"{game.white} ({game.white_elo:g}) v {game.black} ({game.black_elo:g})")
            for ply in game.plies[done:]:
                cp = evaluator(ply.fen) if ply.ply >= START_PLY else None
                row = price_ply(game, ply, cp, model, pregame, after, round_id, clock_model)
                print(line(row, game.gukesh_white), flush=True)
                if not replay:
                    with out.open("a") as f:
                        f.write(json.dumps(row) + "\n")
            done = len(game.plies)
            if game.result in RESULT_WHITE:
                print(
                    f"Game over: {game.result}. Match price now {fair_price(to_gukesh(RESULT_WHITE[game.result], game.gukesh_white), after):.3f}"
                )
                return
            if replay or time.time() > end:
                return
            time.sleep(every)
    finally:
        evaluator.close()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--round", required=True, help="Lichess broadcast round id")
    ap.add_argument("--first-white", choices=["gukesh", "sindarov"], required=True)
    ap.add_argument("--results", default="", help='earlier games, Gukesh side, e.g. "D"')
    ap.add_argument("--every", type=float, default=10.0, help="seconds between polls")
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--replay", action="store_true", help="price the PGN so far once, no log")
    a = ap.parse_args()
    run(a.round, live.parse_results(a.results), a.first_white, a.every, a.hours, a.replay)


if __name__ == "__main__":
    main()
