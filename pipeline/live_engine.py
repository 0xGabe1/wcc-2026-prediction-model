"""
Live in-game pricer: follow a World Championship game on the Lichess broadcast, evaluate every new position
with Stockfish and turn it into a fair match price for Gukesh.

Per position:
  eval     Stockfish, features.engine.NODES nodes (the scale the position model was trained on)
  game     P(Gukesh win / draw / loss) from features.position_model (eval, move, FIDE ratings from the PGN);
           before ply START_PLY (move 11, outside the training data) the pre-game probabilities from
           models.wcc_match.live are used instead
  +clock   the same from features.clock_model (eval, rating, both clocks; WCC increments, time trouble
           capped at 30 s/move), logged as g_clock / fair_clock: the current live model
  +material  clock + material in the draw band (features.live_models), g_material / fair_material
  +maia    clock + fine-tuned Maia-3's draw band and policy entropy (features.live_models), g_maia /
           fair_maia. Maia-3 runs as a separate process (maia3_eval/maia_live.py, AGPL, in Maia-3's own
           venv); if it fails or is slow (> 5 s) the Maia fields are null and the other models carry on.
  fair     P(win) * price_after[W] + P(draw) * price_after[D] + P(loss) * price_after[L], where price_after
           is live.price's match price after each result of this game (it carries the match's learned
           drawishness and strength shifts)

Known mismatch: the position model's rating term is raw FIDE, the pre-game model is richer (age, blitz gap,
draw tendencies, learned shifts), so the game probabilities can jump at move 11. Fix planned: feed the
pre-game model's edge and draw band into the position model (see models/wcc_match/README.md).

Each new position appends one JSON line to data/raw/live/<UTC date>_engine.jsonl (append-only), with the
poll time, so it can be lined up with the order-book recorder's log:
  {"t", "round", "ply", "san", "fen", "clock_white", "clock_black", "cp", "p_white", "p_draw", "p_black",
   "g_win", "g_draw", "g_loss", "fair", "source", "g_clock", "fair_clock", "g_material", "fair_material",
   "g_maia", "fair_maia", "maia_p_white", "maia_p_draw", "maia_p_black", "maia_entropy",
   "npm", "pawns", "queens", "ocb"}
pipeline.live_table turns it into a per-ply table next to the market prices.

Usage (game day, next to pipeline.live_stream):
  caffeinate -dims uv run python -m pipeline.live_engine --game 13     # round, colours, results from the broadcast
  uv run python -m pipeline.live_engine --game 12 --replay             # price a finished game, no log
  uv run python -m pipeline.live_engine --round L3j03TZq --first-white sindarov --results "D"
  uv run python -m pipeline.live_engine --round L3j03TZq --first-white sindarov --results "D" --replay
--results are the games before this one (Gukesh's side). Round ids: lichess.org/api/broadcast/qfkdt8mn.
--replay prices every position of the current PGN once, prints, and exits without writing the log.
"""

from __future__ import annotations

import argparse
import io
import json
import queue
import subprocess
import threading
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
from features import live_models as lm
from features import position_model as pm
from features import tension
from features.engine import NODES, START_PLY, score_cp
from models.wcc_match import live

OUT = Path("data/raw/live")
MAIA_PYTHON = Path("../maia3/.venv/bin/python")
MAIA_SCRIPT = Path("maia3_eval/maia_live.py")
MAIA_CKPT = Path("data/processed/maia3/ckpt/maia3-5m-full.pt")
MAIA_TIMEOUT = 5.0  # s per position; a slower reply counts as a failure
MAIA_START_TIMEOUT = 180.0  # s to load the model
BROADCAST = "https://lichess.org/api/broadcast/round/{round_id}.pgn"
GUKESH_NAME = "Gukesh"
RESULT_WHITE = {"1-0": (1.0, 0.0, 0.0), "1/2-1/2": (0.0, 1.0, 0.0), "0-1": (0.0, 0.0, 1.0)}


@dataclass(frozen=True)
class Ply:
    ply: int  # plies played after this move (1 = after White's first move)
    san: str
    fen: str
    clock: float | None  # mover's remaining seconds after the move
    uci: str = ""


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
                plies.append(Ply(i, san, board.fen(), node.clock(), node.move.uci()))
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


def extra_game_probs(
    material_model: dict | None,
    maia_model: dict | None,
    game: LiveGame,
    ply: int,
    cp: int | None,
    maia: dict | None,
) -> tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]:
    """White-view W/D/L from the material and Maia models (None where a model does not apply or is
    missing). Same range as the clock model; Maia also needs Maia-3's output for the position."""
    cw, cb = clocks(game, ply)
    if ply < START_PLY or cp is None or cw is None or cb is None:
        return None, None
    if game.result in RESULT_WHITE and ply == len(game.plies):
        final = RESULT_WHITE[game.result]
        return final if material_model else None, final if maia_model else None
    base = cm.live_columns(cp, ply, game.white_elo, game.black_elo, cw, cb)
    board = chess.Board(game.plies[ply - 1].fen)
    mat = None if material_model is None else lm.material_probs(material_model, base, board)
    mai = None if maia_model is None or maia is None else lm.maia_probs(maia_model, base, maia, ply)
    return mat, mai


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


class MaiaClient:
    """The live Maia-3 scorer (maia3_eval/maia_live.py, AGPL) as a separate process, over stdin / stdout.

    A failed or slow reply returns None; the process is then restarted once, and after a second failure
    Maia is switched off for the rest of the game (the other models carry on).
    """

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.replies: queue.Queue = queue.Queue()
        self.restarts, self.enabled = 0, True
        self.start()

    def start(self) -> None:
        self.proc = subprocess.Popen(
            [str(MAIA_PYTHON), str(MAIA_SCRIPT), "--checkpoint", str(MAIA_CKPT)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.replies = queue.Queue()
        threading.Thread(target=self._read, args=(self.proc, self.replies), daemon=True).start()
        ready = self._next(MAIA_START_TIMEOUT)
        if not (ready or {}).get("ready"):
            self.fail("did not start")

    @staticmethod
    def _read(proc: subprocess.Popen, replies: queue.Queue) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                replies.put(json.loads(line))
            except json.JSONDecodeError:
                continue
        replies.put(None)  # process ended

    def _next(self, timeout: float) -> dict | None:
        try:
            return self.replies.get(timeout=timeout)
        except queue.Empty:
            return None

    def fail(self, why: str) -> None:
        print(f"  Maia: {why}", flush=True)
        self.close()
        if self.restarts == 0:
            self.restarts = 1
            print("  Maia: restarting", flush=True)
            self.start()
        else:
            self.enabled = False
            print("  Maia: off for the rest of this game", flush=True)

    def __call__(self, moves: list[str], white_elo: float, black_elo: float) -> dict | None:
        if not self.enabled or self.proc is None or self.proc.stdin is None:
            return None
        req = {"moves": moves, "white_elo": int(white_elo), "black_elo": int(black_elo)}
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            self.fail("process gone")
            return None
        reply = self._next(MAIA_TIMEOUT)
        if reply is None:
            self.fail("no reply")
            return None
        if "error" in reply or reply.get("ply") != len(moves):
            print(f"  Maia: {reply.get('error', 'reply for the wrong ply')}", flush=True)
            return None
        return reply

    def close(self) -> None:
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc = None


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


def wdl(g: list[float] | tuple[float, ...] | None) -> str:
    return "  --  /  --  /  --  " if g is None else "/".join(f"{x:.3f}" for x in g)


def line(row: dict, gukesh_white: bool) -> str:
    """One printed line per move: eval, clocks, then Gukesh W/D/L from each model (clock = current live
    model, material, Maia); before move 11 only the pre-game probabilities."""
    move_no = (row["ply"] + 1) // 2
    dots = "." if row["ply"] % 2 == 1 else "..."
    cp = row["cp"]
    ev = "  --  " if cp is None else f"{cp / 100:+6.2f}"
    head = (
        f"{datetime.now().strftime('%H:%M:%S')}  {move_no:>3}{dots}{row['san']:<8} eval {ev}  "
        f"clk W {fmt_clock(row['clock_white'])} B {fmt_clock(row['clock_black'])}  G win/draw/loss "
    )
    if row.get("g_clock") is None:
        return head + f"{wdl((row['g_win'], row['g_draw'], row['g_loss']))} ({row['source']})"
    return (
        head
        + f"clock {wdl(row['g_clock'])}  material {wdl(row.get('g_material'))}  "
        + f"maia {wdl(row.get('g_maia'))}  match fair {row['fair_clock']:.3f}"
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
    material_model: dict | None = None,
    maia_model: dict | None = None,
    maia: dict | None = None,
) -> dict:
    p_white, source = game_probs(model, game, ply.ply, cp, pregame)
    g = to_gukesh(p_white, game.gukesh_white)
    cw, cb = clocks(game, ply.ply)
    pc = clock_game_probs(clock_model, game, ply.ply, cp)
    gc = None if pc is None else to_gukesh(pc, game.gukesh_white)
    pm_, px = extra_game_probs(material_model, maia_model, game, ply.ply, cp, maia)
    gm = None if pm_ is None else to_gukesh(pm_, game.gukesh_white)
    gx = None if px is None else to_gukesh(px, game.gukesh_white)
    mat = tension.material(chess.Board(ply.fen))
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
        "g_material": gm,
        "fair_material": None if gm is None else fair_price(gm, after),
        "g_maia": gx,
        "fair_maia": None if gx is None else fair_price(gx, after),
        "maia_p_white": None if maia is None else maia["p_white"],
        "maia_p_draw": None if maia is None else maia["p_draw"],
        "maia_p_black": None if maia is None else maia["p_black"],
        "maia_entropy": None if maia is None else maia["entropy"],
        "npm": mat[0],
        "pawns": mat[1],
        "queens": mat[2],
        "ocb": mat[3],
    }


def run(
    round_id: str,
    results: list[str],
    first_white: str,
    every: float,
    hours: float,
    replay: bool,
    use_maia: bool = True,
    log: Path | None = None,
) -> None:
    pregame, after, now = match_setup(results, first_white)
    model = pm.load()
    clock_model = pm.load(cm.PARAMS_OUT)
    material_model = pm.load(lm.MATERIAL_OUT)
    maia_model = pm.load(lm.MAIA_OUT) if use_maia else None
    maia = MaiaClient() if use_maia else None
    print(
        f"Match price now {now:.3f}. This game: Gukesh {pregame[0]:.3f} / {pregame[1]:.3f} / {pregame[2]:.3f}. "
        f"After W/D/L: {after['W']:.3f} / {after['D']:.3f} / {after['L']:.3f}"
    )
    evaluator = Evaluator()
    out = log or OUT / f"{datetime.now(UTC).strftime('%Y%m%d')}_engine.jsonl"
    write = log is not None or not replay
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
                m = None
                if maia is not None and ply.ply >= START_PLY:
                    moves = [q.uci for q in game.plies[: ply.ply]]
                    m = maia(moves, game.white_elo, game.black_elo)
                row = price_ply(
                    game,
                    ply,
                    cp,
                    model,
                    pregame,
                    after,
                    round_id,
                    clock_model,
                    material_model,
                    maia_model,
                    m,
                )
                print(line(row, game.gukesh_white), flush=True)
                if write:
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
        if maia is not None:
            maia.close()


def game_setup(game: int) -> tuple[str, str, list[str]]:
    """Lichess round id, who had White in game 1, and Gukesh's results before game `game`, from the broadcast."""
    from pipeline import live_trader as lt  # live_trader imports this module

    first_white, results = lt.results_before(lt.fetch_text(lt.BROADCAST_PGN), game)
    return lt.round_id(game), first_white, results


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--game", type=int, help="match game number: finds round, colours and results")
    ap.add_argument("--round", help="Lichess broadcast round id (overrides --game)")
    ap.add_argument("--first-white", choices=["gukesh", "sindarov"])
    ap.add_argument("--results", default=None, help='earlier games, Gukesh side, e.g. "D"')
    ap.add_argument("--every", type=float, default=10.0, help="seconds between polls")
    ap.add_argument("--hours", type=float, default=7.0)
    ap.add_argument("--replay", action="store_true", help="price the PGN so far once and exit")
    ap.add_argument(
        "--log", type=Path, help="write rows here (also in --replay); default: the day's log"
    )
    ap.add_argument("--no-maia", action="store_true", help="run without the Maia-3 model")
    a = ap.parse_args()
    round_id, first_white, results = a.round, a.first_white, a.results
    if a.game is not None:
        g_round, g_first, g_results = game_setup(a.game)
        round_id = round_id or g_round
        first_white = first_white or g_first
        results = " ".join(g_results) if results is None else results
        print(
            f"Game {a.game}: round {round_id}, game 1 White {first_white}, results {results or '-'}"
        )
    if round_id is None or first_white is None:
        raise SystemExit("give --game, or --round and --first-white")
    run(
        round_id,
        live.parse_results(results or ""),
        first_white,
        a.every,
        a.hours,
        a.replay,
        use_maia=not a.no_maia,
        log=a.log,
    )


if __name__ == "__main__":
    main()
