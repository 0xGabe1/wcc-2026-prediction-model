"""
Tension and in-game form: does the price improve with how hard the position is to play (how many moves
hold it) and with how well each player has played so far in the game?

Multi-PV Stockfish (MULTIPV lines, NODES_MPV nodes in total) on every broadcast-game position from ply
START_PLY. Stored per position: the top lines' evals in centipawns from the side to move's view, best first.

Per-position features (pure functions below; "wp" = Lichess winning chance, 0-100, side to move):
  n_hold      moves (of the top MULTIPV) within HOLD_WP points of the best move: 1 = an only move
  only_move   n_hold == 1
  gap_wp      wp(best) - wp(second best), capped at GAP_CAP: how much the second-best move gives away
In the models these count against the side to move (edge, signed like the clock terms) and widen or
narrow the draw band.

In-game form (from the single-PV evals already in data/processed/engine_broadcast, no new engine run):
  regret      a move's loss of winning chance, wp(before) - wp(after), for the side that moved
  form_*      each side's mean regret over its last FORM_MOVES moves before this position (moves that
              have already been played, so no lookahead)

Material (from the board): non-pawn material in pawns (N/B 3, R 5, Q 9) for both sides together, pawns
on the board, queens on, and opposite-coloured bishops (each side exactly one bishop, on different
colours). Tests whether Maia-3's draw signal (report 16) is mostly material.

Same games, split and scoring as reports 13 and 16. Models (ordered logits, fitted to 2025, tested 2026):
  clock, clock+material, clock+form, clock+tension, clock+all (material, form, tension),
  clock+material+maia, clock+all+maia (Maia-3's draw band and entropy terms from report 16)

Usage:
  uv run python -m features.tension engine [--limit N]   # multi-PV Stockfish (resumable, hours)
  uv run python -m features.tension report [--no-tension] > reports/17_tension_material.md
"""

from __future__ import annotations

import io
import multiprocessing as mp
import sys
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn
import numpy as np
import polars as pl

from features import clock_model as cm
from features import engine
from features import maia_baseline as mb
from features import position_model as pm
from pipeline.audit import configure_tables

MPV_DIR = Path("data/processed/engine_multipv")
MAIA_SCORES = mb.DEFAULT_SCORES
MULTIPV = 4
NODES_MPV = 50_000
WORKERS = 10
FLUSH_EVERY = 100
HOLD_WP = 5.0
GAP_CAP = 50.0
FORM_MOVES = 5
PIECE_VALUE = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


# --------------------------------------------------------------------------- #
# Features (pure)
# --------------------------------------------------------------------------- #
def win_pct(cp: np.ndarray) -> np.ndarray:
    """Lichess winning chance (0-100) for the side whose eval this is (vectorised engine.win_pct)."""
    cp = np.clip(np.asarray(cp, float), -engine.CP_CLIP, engine.CP_CLIP)
    return 50.0 + 50.0 * (2.0 / (1.0 + np.exp(-0.00368208 * cp)) - 1.0)


def tension_from_lines(lines: list[int], hold_wp: float = HOLD_WP) -> tuple[int, float]:
    """(n_hold, gap_wp) from the top lines' evals (side to move's view, best first).
    A single legal move counts as an only move with gap 0 (no choice, no difficulty)."""
    wp = win_pct(np.asarray(lines, float))
    n_hold = int((wp >= wp[0] - hold_wp).sum())
    gap = float(min(wp[0] - wp[1], GAP_CAP)) if len(wp) > 1 else 0.0
    return n_hold, gap


def regrets(evals_white: np.ndarray, start_ply: int) -> np.ndarray:
    """Regret of each move from the stored evals: evals_white[k] is the position after ply
    start_ply + k (White's view). Entry k (k >= 1) is the regret of the move played at ply
    start_ply + k, for the side that made it; entry 0 is NaN (the position before is not stored)."""
    ev = np.asarray(evals_white, float)
    ply = start_ply + np.arange(len(ev))
    wp_white = win_pct(ev)
    out = np.full(len(ev), np.nan)
    # The move at ply p is White's when p is odd (ply 1 = White's first move).
    white_moved = ply[1:] % 2 == 1
    drop_white = wp_white[:-1] - wp_white[1:]
    out[1:] = np.where(white_moved, drop_white, -drop_white)
    return out


def form(reg: np.ndarray, start_ply: int, n: int = FORM_MOVES) -> tuple[np.ndarray, np.ndarray]:
    """Each side's mean regret over its last n moves up to and including the position (NaN-aware;
    0 before a side has a scored move). Returns (form_white, form_black) per position."""
    ply = start_ply + np.arange(len(reg))
    fw, fb = np.zeros(len(reg)), np.zeros(len(reg))
    hist: dict[bool, list[float]] = {True: [], False: []}
    for k in range(len(reg)):
        if not np.isnan(reg[k]):
            hist[bool(ply[k] % 2 == 1)].append(float(reg[k]))
        w, b = hist[True][-n:], hist[False][-n:]
        fw[k] = float(np.mean(w)) if w else 0.0
        fb[k] = float(np.mean(b)) if b else 0.0
    return fw, fb


def material(board: chess.Board) -> tuple[float, int, int, int]:
    """(non-pawn material of both sides in pawns, pawns, queens on, opposite-coloured bishops)."""
    npm = sum(v * len(board.pieces(p, c)) for p, v in PIECE_VALUE.items() for c in chess.COLORS)
    pawns = sum(len(board.pieces(chess.PAWN, c)) for c in chess.COLORS)
    queens = int(any(board.pieces(chess.QUEEN, c) for c in chess.COLORS))
    wb, bb = board.pieces(chess.BISHOP, chess.WHITE), board.pieces(chess.BISHOP, chess.BLACK)
    ocb = 0
    if len(wb) == 1 and len(bb) == 1:
        sq_w, sq_b = next(iter(wb)), next(iter(bb))
        ocb = int(
            (chess.square_file(sq_w) + chess.square_rank(sq_w)) % 2
            != (chess.square_file(sq_b) + chess.square_rank(sq_b)) % 2
        )
    return float(npm), pawns, queens, ocb


def material_rows(
    movetext: str, start_ply: int = engine.START_PLY
) -> list[tuple[int, float, int, int, int]]:
    """(ply, npm, pawns, queens, ocb) for the positions after ply >= start_ply."""
    game = chess.pgn.read_game(io.StringIO(movetext))
    if game is None or game.errors:
        return []
    board, rows = game.board(), []
    for ply, move in enumerate(game.mainline_moves(), start=1):
        board.push(move)
        if ply >= start_ply:
            rows.append((ply, *material(board)))
    return rows


# --------------------------------------------------------------------------- #
# Multi-PV engine runner (same design as features.engine: resumable, flushed in chunks)
# --------------------------------------------------------------------------- #
_engine: chess.engine.SimpleEngine | None = None


def _init_worker() -> None:
    global _engine
    _engine = chess.engine.SimpleEngine.popen_uci("stockfish")
    _engine.configure({"Threads": 1, "Hash": 64})


def _analyse(task: tuple[int, list[str]]) -> tuple[int, list[list[int]]]:
    game_id, fens = task
    assert _engine is not None
    _engine.configure({"Clear Hash": None})
    out = []
    for fen in fens:
        board = chess.Board(fen)
        if board.is_game_over():
            out.append([])
            continue
        infos = _engine.analyse(board, chess.engine.Limit(nodes=NODES_MPV), multipv=MULTIPV)
        out.append([int(i["score"].relative.score(mate_score=engine.MATE_CP)) for i in infos])
    return game_id, out


def run_engine(limit: int = 0) -> None:
    MPV_DIR.mkdir(parents=True, exist_ok=True)
    parts = list(MPV_DIR.glob("mpv-*.parquet"))
    done = set(pl.read_parquet(parts, columns=["game_id"])["game_id"].to_list()) if parts else set()
    games = pl.read_parquet(cm.BROADCAST_GAMES).select("game_id", "movetext")
    games = games.filter(~pl.col("game_id").is_in(list(done)))
    if limit:
        games = games.head(limit)
    tasks = [(g, engine.fens_from(mt)) for g, mt in games.iter_rows()]
    tasks = [t for t in tasks if t[1]]
    n_pos = sum(len(f) for _, f in tasks)
    print(
        f"{len(done):,} done; {len(tasks):,} games / {n_pos:,} positions to analyse",
        file=sys.stderr,
    )
    part, buf, positions, t0 = len(parts), [], 0, time.time()

    def flush(rows: list, part: int) -> None:
        pl.DataFrame(
            rows, schema={"game_id": pl.UInt32, "lines": pl.List(pl.List(pl.Int32))}, orient="row"
        ).write_parquet(MPV_DIR / f"mpv-{part:05d}.parquet")

    with mp.get_context("spawn").Pool(WORKERS, initializer=_init_worker) as pool:
        for gid, lines in pool.imap_unordered(_analyse, tasks, chunksize=1):
            buf.append((gid, lines))
            positions += len(lines)
            if len(buf) >= FLUSH_EVERY:
                flush(buf, part)
                part, buf = part + 1, []
                rate = positions / (time.time() - t0)
                print(
                    f"  {positions:,}/{n_pos:,} positions, {rate:.0f}/s, "
                    f"~{(n_pos - positions) / rate / 60:.0f} min left",
                    file=sys.stderr,
                )
    if buf:
        flush(buf, part)
    print(f"done: {positions:,} positions in {time.time() - t0:,.0f}s", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def tension_table() -> pl.DataFrame:
    """game_id, ply, n_hold, gap_wp for every analysed position."""
    rows = []
    for gid, lines in pl.read_parquet(list(MPV_DIR.glob("mpv-*.parquet"))).iter_rows():
        for k, ln in enumerate(lines):
            if ln:
                rows.append((gid, engine.START_PLY + k, *tension_from_lines(ln)))
    return pl.DataFrame(
        rows,
        schema={"game_id": pl.UInt32, "ply": pl.Int64, "n_hold": pl.Int64, "gap_wp": pl.Float64},
        orient="row",
    )


def form_table(games: pl.DataFrame) -> pl.DataFrame:
    """game_id, ply, form_white, form_black from the stored single-PV evals."""
    rows = []
    for gid, evals in games.select("game_id", "evals").iter_rows():
        reg = regrets(np.asarray(evals, float), engine.START_PLY)
        fw, fb = form(reg, engine.START_PLY)
        rows += [(gid, engine.START_PLY + k, fw[k], fb[k]) for k in range(len(reg))]
    return pl.DataFrame(
        rows,
        schema={
            "game_id": pl.UInt32,
            "ply": pl.Int64,
            "form_white": pl.Float64,
            "form_black": pl.Float64,
        },
        orient="row",
    )


def material_table(games: pl.DataFrame) -> pl.DataFrame:
    rows = [
        (gid, *r)
        for gid, mt in games.select("game_id", "movetext").iter_rows()
        for r in material_rows(mt)
    ]
    return pl.DataFrame(
        rows,
        schema={
            "game_id": pl.UInt32,
            "ply": pl.Int64,
            "npm": pl.Float64,
            "pawns": pl.Int64,
            "queens": pl.Int64,
            "ocb": pl.Int64,
        },
        orient="row",
    )


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def extra_columns(df: pl.DataFrame, with_tension: bool) -> pm.Cols:
    ply = df["ply"].to_numpy()
    mover = np.where(
        ply % 2 == 0, -1.0, 1.0
    )  # White to move after an even ply; hard positions hurt the mover
    cols: pm.Cols = material_columns(
        df["npm"].to_numpy(), df["pawns"].to_numpy(), df["queens"].to_numpy(), df["ocb"].to_numpy()
    ) | {
        # form: mean regret in winning-chance points / 10; positive = playing worse
        "form_edge": (df["form_black"].to_numpy() - df["form_white"].to_numpy()) / 10.0,
        "form_sum": (df["form_black"].to_numpy() + df["form_white"].to_numpy()) / 10.0,
    }
    if with_tension:
        only = (df["n_hold"].to_numpy() == 1).astype(float)
        gap = df["gap_wp"].to_numpy() / 10.0
        cols |= {
            "only_edge": only * mover,
            "gap_edge": gap * mover,
            "only": only,
            "gap": gap,
            "n_hold": df["n_hold"].to_numpy().astype(float),
        }
    return cols


def material_columns(
    npm: np.ndarray, pawns: np.ndarray, queens: np.ndarray, ocb: np.ndarray
) -> pm.Cols:
    """Material columns on the model's scale (counts from `material`; pawns-equivalents / 10)."""
    return {
        "npm": np.asarray(npm, float) / 10.0,
        "pawns": np.asarray(pawns, float) / 10.0,
        "queens": np.asarray(queens, float),
        "ocb": np.asarray(ocb, float),
    }


def column(name: str):
    """Feature function that reads a precomputed column."""
    return lambda c: c[name]


EXTRA_FEATURES = {
    n: column(n)
    for n in (
        "npm",
        "pawns",
        "queens",
        "ocb",
        "form_edge",
        "form_sum",
        "only_edge",
        "gap_edge",
        "only",
        "gap",
        "n_hold",
    )
} | {"|ev|*npm": lambda c: np.abs(c["ev"]) * c["npm"]}
pm.register_features(EXTRA_FEATURES)

C = mb.CLOCK
MATERIAL_C = ("npm", "pawns", "queens", "ocb", "|ev|*npm")
FORM_ETA, FORM_C = ("form_edge",), ("form_sum",)
TENSION_ETA, TENSION_C = ("only_edge", "gap_edge"), ("only", "gap", "n_hold")
MAIA_ETA, MAIA_C = ("ent_edge",), ("maia_draw", "ent")


def specs(with_tension: bool) -> dict[str, pm.Spec]:
    s = {
        "clock": C,
        "clock+material": pm.Spec("m", C.eta, (*C.log_c, *MATERIAL_C)),
        "clock+form": pm.Spec("f", (*C.eta, *FORM_ETA), (*C.log_c, *FORM_C)),
        "clock+maia": pm.Spec("x", (*C.eta, *MAIA_ETA), (*C.log_c, *MAIA_C)),
        "clock+material+maia": pm.Spec("mx", (*C.eta, *MAIA_ETA), (*C.log_c, *MATERIAL_C, *MAIA_C)),
    }
    if with_tension:
        s |= {
            "clock+tension": pm.Spec("t", (*C.eta, *TENSION_ETA), (*C.log_c, *TENSION_C)),
            "clock+all": pm.Spec(
                "a", (*C.eta, *FORM_ETA, *TENSION_ETA), (*C.log_c, *MATERIAL_C, *FORM_C, *TENSION_C)
            ),
            "clock+all+maia": pm.Spec(
                "ax",
                (*C.eta, *FORM_ETA, *TENSION_ETA, *MAIA_ETA),
                (*C.log_c, *MATERIAL_C, *FORM_C, *TENSION_C, *MAIA_C),
            ),
        }
    return s


LABEL = {
    "clock": "Eval + rating + clock (live model)",
    "clock+material": "+ material",
    "clock+form": "+ in-game form (recent regret)",
    "clock+tension": "+ tension (only moves, best-to-second gap)",
    "clock+all": "+ material, form and tension",
    "clock+maia": "+ Maia-3 (draw band, entropy; report 16)",
    "clock+material+maia": "+ material + Maia-3",
    "clock+all+maia": "+ material, form, tension + Maia-3",
}


def report(use_tension: bool = True) -> None:
    configure_tables()
    games = cm.load_games()
    pos = cm.positions(games).drop_nulls(["cp", "clock_white", "clock_black"])
    n_all = pos.height
    pos = (
        pos.join(pl.read_parquet(MAIA_SCORES), on=["game_id", "ply"])
        .join(material_table(games), on=["game_id", "ply"])
        .join(form_table(games), on=["game_id", "ply"])
    )
    have_tension = use_tension and MPV_DIR.exists() and any(MPV_DIR.glob("mpv-*.parquet"))
    if have_tension:
        pos = pos.join(tension_table(), on=["game_id", "ply"])
    train, test = (
        pos.filter(pl.col("year") <= cm.TRAIN_TO),
        pos.filter(pl.col("year") >= cm.TEST_FROM),
    )
    tr = mb.cols_of(train) | extra_columns(train, have_tension)
    te = mb.cols_of(test) | extra_columns(test, have_tension)
    y_tr = pm.outcome_index(train["score"].to_numpy())
    all_specs = specs(have_tension)
    params, probs = {}, {}
    for name, spec in all_specs.items():
        params[name] = pm.fit(spec, tr, y_tr)
        probs[name] = pm.predict(spec, params[name], te)
        print(f"  fitted {name}", file=sys.stderr)

    print("# 17 — Material, in-game form and tension\n")
    print(
        f"Same broadcast games and split as reports 13 and 16: train {train['game_id'].n_unique():,} games / "
        f"{train.height:,} positions (to {cm.TRAIN_TO}), test {test['game_id'].n_unique():,} games / "
        f"{test.height:,} positions ({cm.TEST_FROM}); {n_all - pos.height:,} of {n_all:,} positions dropped "
        "(no Maia row, game over, or no multi-PV result). Tension: Stockfish multi-PV "
        f"{MULTIPV} lines, {NODES_MPV:,} nodes; a move holds if within {HOLD_WP:g} points of winning chance "
        f"of the best. Form: mean regret over each side's last {FORM_MOVES} moves. Log loss / Brier per game, "
        "paired 95% intervals over games, improvements × 1000 vs the clock model (positive = better). "
        "Generated by `uv run python -m features.tension report`.\n"
    )
    mb.LABEL.update(LABEL)
    ply = test["ply"].to_numpy()
    print("## 1. All test positions\n")
    print(mb.scores(test, probs, "clock", np.ones(len(ply), bool)))
    print("\n## 2. Moves 30–40\n")
    print(mb.scores(test, probs, "clock", (ply >= 59) & (ply <= 80)))
    if have_tension:
        print("\n## 3. Only moves: how often, and what follows (test)\n")
        reg = test.join(
            pl.DataFrame(
                [
                    (g, engine.START_PLY + k, r)
                    for g, ev in games.filter(pl.col("year") >= cm.TEST_FROM)
                    .select("game_id", "evals")
                    .iter_rows()
                    for k, r in enumerate(regrets(np.asarray(ev, float), engine.START_PLY))
                ],
                schema={"game_id": pl.UInt32, "ply": pl.Int64, "regret_next": pl.Float64},
                orient="row",
            ).with_columns(pl.col("ply") - 1),
            on=["game_id", "ply"],
        )
        print(
            reg.group_by(pl.col("n_hold").alias("moves_that_hold"))
            .agg(
                pl.len().alias("positions"),
                pl.col("regret_next").mean().round(2).alias("mean_regret_next_move"),
                (pl.col("regret_next") >= 10).mean().round(3).alias("share_losing_10pts"),
            )
            .sort("moves_that_hold")
        )
    print("\n## 4. Coefficients\n")
    for name in [
        n
        for n in ("clock+material", "clock+form", "clock+tension", "clock+all+maia")
        if n in params
    ]:
        print(f"{name}:\n")
        print(pm.coef_table(all_specs[name], params[name]))
        print()


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "engine":
        limit = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--limit" else 0
        run_engine(limit)
    elif cmd == "report":
        report(use_tension="--no-tension" not in sys.argv)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
