"""
Engine evaluations and move-quality measures.

For each game, every position from move 11 onward (ply START_PLY; earlier moves
are mostly opening theory) is evaluated by Stockfish at a fixed node budget, so
results don't depend on machine speed. Evaluations are stored per game as a list
of centipawns from White's point of view (mate = +-MATE_CP).

Measures per side (Lichess-style, from win percentages so a pawn lost in a won
position counts for less than one lost in a balanced position):
  accuracy   mean per-move accuracy, 0-100
  acpl       average centipawn loss (evals clipped to +-CP_CLIP)
  blunders   moves losing >= BLUNDER_WP percentage points of winning chance

Runner: worker processes with one engine each; results are flushed to
data/processed/engine/ in chunks, and already-analysed games are skipped, so the
run can be stopped and resumed.
"""

from __future__ import annotations

import io
import math
import multiprocessing as mp
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import polars as pl

START_PLY = 20
NODES = 50_000
MATE_CP = 10_000
CP_CLIP = 1_000
BLUNDER_WP = 20.0
ENGINE_DIR = Path("data/processed/engine")
FLUSH_EVERY = 200


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def fens_from(movetext: str, start_ply: int = START_PLY) -> list[str]:
    """FENs of the positions after ply start_ply, start_ply + 1, ..., end. Empty if unparsable or too short."""
    try:
        game = chess.pgn.read_game(io.StringIO(movetext))
    except (ValueError, IndexError):
        return []
    if game is None or game.errors:
        return []
    board, fens = game.board(), []
    for ply, move in enumerate(game.mainline_moves(), start=1):
        board.push(move)
        if ply >= start_ply:
            fens.append(board.fen())
    if start_ply == 0:
        fens.insert(0, game.board().fen())
    return fens if len(fens) >= 2 else []


def win_pct(cp: float) -> float:
    """Lichess's winning chance (0-100) for the side whose eval this is."""
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * cp)) - 1.0)


def move_accuracy(wp_before: float, wp_after: float) -> float:
    """Lichess's per-move accuracy from the mover's winning chance before and after."""
    return min(100.0, max(0.0, 103.1668 * math.exp(-0.04354 * (wp_before - wp_after)) - 3.1669))


def game_measures(
    evals: Sequence[int], start_ply: int = START_PLY
) -> dict[str, float | int | None]:
    """Per-side accuracy, ACPL, blunders and move count from White-POV evals of consecutive positions.

    evals[k] is the position after ply start_ply + k; the move from k to k+1 is ply start_ply + k + 1,
    made by White when start_ply + k is even.
    """
    out: dict[str, list[float]] = {
        f"{s}_{m}": [] for s in ("white", "black") for m in ("acc", "cpl", "blunder")
    }
    for k in range(len(evals) - 1):
        side, sign = ("white", 1) if (start_ply + k) % 2 == 0 else ("black", -1)
        before, after = sign * evals[k], sign * evals[k + 1]
        wb, wa = win_pct(before), win_pct(after)
        out[f"{side}_acc"].append(move_accuracy(wb, wa))
        cb, ca = max(-CP_CLIP, min(CP_CLIP, before)), max(-CP_CLIP, min(CP_CLIP, after))
        out[f"{side}_cpl"].append(max(0.0, cb - ca))
        out[f"{side}_blunder"].append(float(wb - wa >= BLUNDER_WP))
    res: dict[str, float | int | None] = {}
    for side in ("white", "black"):
        acc = out[f"{side}_acc"]
        res[f"{side}_moves"] = len(acc)
        res[f"{side}_accuracy"] = sum(acc) / len(acc) if acc else None
        res[f"{side}_acpl"] = sum(out[f"{side}_cpl"]) / len(acc) if acc else None
        res[f"{side}_blunders"] = int(sum(out[f"{side}_blunder"]))
    return res


def score_cp(score: chess.engine.PovScore) -> int:
    return int(score.white().score(mate_score=MATE_CP))


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
_engine: chess.engine.SimpleEngine | None = None
_limit: chess.engine.Limit | None = None


def _init_worker(nodes: int) -> None:
    global _engine, _limit
    _engine = chess.engine.SimpleEngine.popen_uci("stockfish")
    _engine.configure({"Threads": 1, "Hash": 64})
    _limit = chess.engine.Limit(nodes=nodes)


def _analyse(task: tuple[int, list[str]]) -> tuple[int, list[int]]:
    game_id, fens = task
    assert _engine is not None
    _engine.configure({"Clear Hash": None})  # games are independent: no carry-over between them
    return game_id, [score_cp(_engine.analyse(chess.Board(f), _limit)["score"]) for f in fens]


def done_ids(directory: Path = ENGINE_DIR) -> set[int]:
    parts = list(directory.glob("evals-*.parquet"))
    if not parts:
        return set()
    return set(pl.read_parquet(parts, columns=["game_id"])["game_id"].to_list())


def run(
    games: pl.DataFrame,
    workers: int,
    nodes: int = NODES,
    directory: Path = ENGINE_DIR,
    start_ply: int = START_PLY,
) -> None:
    """Evaluate games (game_id, movetext) not already in directory; flush results in chunks."""
    directory.mkdir(parents=True, exist_ok=True)
    finished = done_ids(directory)
    todo = games.filter(~pl.col("game_id").is_in(list(finished)))
    tasks = [
        (gid, fens_from(mt, start_ply))
        for gid, mt in todo.select("game_id", "movetext").iter_rows()
    ]
    skipped = sum(1 for _, f in tasks if not f)
    tasks = [t for t in tasks if t[1]]
    n_pos = sum(len(f) for _, f in tasks)
    print(
        f"{len(finished):,} already done; {len(tasks):,} games / {n_pos:,} positions to analyse "
        f"({skipped} unparsable or too short)",
        file=sys.stderr,
    )
    part = len(list(directory.glob("evals-*.parquet")))
    t0, buffer, positions = time.time(), [], 0

    def flush(rows: Iterable[tuple[int, list[int]]], part: int) -> None:
        pl.DataFrame(
            list(rows), schema={"game_id": pl.UInt32, "evals": pl.List(pl.Int32)}, orient="row"
        ).write_parquet(directory / f"evals-{part:05d}.parquet")

    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(nodes,)) as pool:
        for gid, evals in pool.imap_unordered(_analyse, tasks, chunksize=1):
            buffer.append((gid, evals))
            positions += len(evals)
            if len(buffer) >= FLUSH_EVERY:
                flush(buffer, part)
                part, buffer = part + 1, []
                rate = positions / (time.time() - t0)
                print(
                    f"  {positions:,}/{n_pos:,} positions, {rate:.0f}/s, "
                    f"~{(n_pos - positions) / rate / 60:.0f} min left",
                    file=sys.stderr,
                )
    if buffer:
        flush(buffer, part)
    print(f"done: {positions:,} positions in {time.time() - t0:,.0f}s", file=sys.stderr)


def measures(directory: Path = ENGINE_DIR) -> pl.DataFrame:
    """One row per analysed game with both sides' measures."""
    evals = pl.read_parquet(list(directory.glob("evals-*.parquet")))
    rows = [{"game_id": gid, **game_measures(ev)} for gid, ev in evals.iter_rows()]
    return pl.DataFrame(rows, schema_overrides={"game_id": pl.UInt32})
