# SPDX-License-Identifier: AGPL-3.0-or-later
# Part of maia3_eval (AGPL-3.0; imports Maia-3). See maia3_eval/README.md.
"""
Turn the fine-tuning games into compact training arrays for maia3_eval/finetune.py.

Every position is stored once as 64 uint8 codes (0 = empty, 1-12 = Maia's piece token: P N B R Q K
for the side to move, then the same for the opponent), with the board mirrored when Black is to move,
exactly as maia3.dataset.tokenize_board. The one-hot (64 x 12 per position, 8 positions of history)
is built on the GPU at training time, so nothing large is written. Each position's legal moves are
stored too: Maia's policy is only meaningful over legal moves (it was trained with a legal-move mask;
unmasked, most of its top choices are illegal).

Output: one directory per split (OUT_DIR/train, OUT_DIR/val) of flat binary arrays, written in chunks
so memory stays flat, and read back as memory maps (finetune.Arrays). FIELDS gives each file's dtype
and row width:
  boards     (n_boards, 64)   every position of every game, the start position included
  cur        (n,)             board row of the position to predict from
  start      (n,)             board row of the game's start position (history pads with it)
  move       (n,)             index of the move played in Maia's move list (mover's view)
  value      (n,)             result for the side to move: 0 loss, 1 draw, 2 win
  self_elo, oppo_elo (n,)     ratings of the side to move and its opponent
  legal      (n_legal,)       legal move indices of all positions, concatenated
  legal_off  (n + 1,)         position i's legal moves are legal[legal_off[i]:legal_off[i + 1]]
  game_ids   (games,)         the games stored, in order
Splits by year: train MAIA_FROM..VAL_YEAR-1, val VAL_YEAR.

Usage (Maia-3's environment):
  <maia3 venv>/bin/python maia3_eval/build_dataset.py data/processed/maia3/ft_games.parquet \
      [--out data/processed/maia3/ft] [--workers 4] [--limit N (random sample of games)]
"""

from __future__ import annotations

import argparse
import io
import multiprocessing as mp
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import polars as pl
from maia3.utils import get_all_possible_moves, mirror_move

VAL_YEAR = 2025
CHUNK_GAMES = 20_000
PIECE_CODE = {
    chess.PAWN: 1,
    chess.KNIGHT: 2,
    chess.BISHOP: 3,
    chess.ROOK: 4,
    chess.QUEEN: 5,
    chess.KING: 6,
}
MOVES = {m: i for i, m in enumerate(get_all_possible_moves())}
FIELDS = {  # name -> (dtype, row width)
    "boards": (np.uint8, 64),
    "cur": (np.int64, 1),
    "start": (np.int64, 1),
    "move": (np.int16, 1),
    "value": (np.int8, 1),
    "self_elo": (np.int16, 1),
    "oppo_elo": (np.int16, 1),
    "legal": (np.int16, 1),
    "legal_off": (np.int64, 1),
    "game_ids": (np.int64, 1),
}


def load_field(directory: Path, name: str) -> np.ndarray:
    dtype, width = FIELDS[name]
    arr = np.memmap(directory / f"{name}.bin", dtype=dtype, mode="r")
    return arr.reshape(-1, width) if width > 1 else arr


def board_codes(board: chess.Board) -> np.ndarray:
    """64 codes matching tokenize_board: mirrored for Black to move; side to move's pieces 1-6."""
    b = board.mirror() if board.turn == chess.BLACK else board
    out = np.zeros(64, np.uint8)
    for sq, piece in b.piece_map().items():
        out[sq] = PIECE_CODE[piece.piece_type] + (6 if piece.color == chess.BLACK else 0)
    return out


def move_index(board: chess.Board, mv: chess.Move) -> int | None:
    return MOVES.get(mv.uci() if board.turn == chess.WHITE else mirror_move(mv.uci()))


def encode_game(args: tuple[str, float]) -> tuple[np.ndarray, ...] | None:
    """(boards (n+1, 64), move (n,), value (n,), legal (sum,), legal_len (n,)) or None if unusable."""
    movetext, score = args
    try:
        game = chess.pgn.read_game(io.StringIO(movetext))
    except (ValueError, IndexError):
        return None
    if game is None or game.errors:
        return None
    board = game.board()
    if board.fen() != chess.STARTING_FEN:
        return None
    boards, moves, values, legal, legal_len = [board_codes(board)], [], [], [], []
    for mv in game.mainline_moves():
        idx = move_index(board, mv)
        legal_idx = [i for i in (move_index(board, m) for m in board.legal_moves) if i is not None]
        if idx is None or idx not in legal_idx:
            return None
        mover_score = score if board.turn == chess.WHITE else 1.0 - score
        moves.append(idx)
        values.append(2 if mover_score == 1.0 else 0 if mover_score == 0.0 else 1)
        legal += legal_idx
        legal_len.append(len(legal_idx))
        board.push(mv)
        boards.append(board_codes(board))
    if len(moves) < 2:
        return None
    return (
        np.stack(boards),
        np.asarray(moves, np.int16),
        np.asarray(values, np.int8),
        np.asarray(legal, np.int16),
        np.asarray(legal_len, np.int64),
    )


def build(games: pl.DataFrame, directory: Path, workers: int) -> int:
    """Encode games into directory's .bin files; returns the number of positions."""
    directory.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        files = {
            name: stack.enter_context(open(directory / f"{name}.bin", "wb")) for name in FIELDS
        }
        return _write(games, files, workers)


def _write(games: pl.DataFrame, files: dict, workers: int) -> int:
    n_boards = n_pos = n_legal = skipped = 0
    files["legal_off"].write(np.zeros(1, np.int64).tobytes())
    gids = games["game_id"].to_numpy()
    we_all, be_all = games["white_elo"].to_numpy(), games["black_elo"].to_numpy()
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = games.select("movetext", "score").iter_rows()
        for g, res in enumerate(pool.imap(encode_game, rows, chunksize=64)):
            if res is None:
                skipped += 1
                continue
            boards, move, value, legal, legal_len = res
            n = len(move)
            white = np.arange(n) % 2 == 0
            we, be = int(we_all[g]), int(be_all[g])
            out = {
                "boards": boards,
                "cur": n_boards + np.arange(n, dtype=np.int64),
                "start": np.full(n, n_boards, np.int64),
                "move": move,
                "value": value,
                "self_elo": np.where(white, we, be).astype(np.int16),
                "oppo_elo": np.where(white, be, we).astype(np.int16),
                "legal": legal,
                "legal_off": n_legal + np.cumsum(legal_len),
                "game_ids": np.asarray([gids[g]], np.int64),
            }
            for name, arr in out.items():
                files[name].write(np.ascontiguousarray(arr, dtype=FIELDS[name][0]).tobytes())
            n_boards += len(boards)
            n_pos += n
            n_legal += len(legal)
            if (g + 1) % CHUNK_GAMES == 0:
                print(
                    f"  {g + 1:,}/{games.height:,} games, {n_pos:,} positions, "
                    f"{time.time() - t0:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
    print(f"  skipped {skipped:,} unparsable or non-standard games", file=sys.stderr)
    return n_pos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("games")
    ap.add_argument("--out", default="data/processed/maia3/ft")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    games = pl.read_parquet(a.games).sort("game_id")
    if a.limit:
        games = games.sample(a.limit, seed=0).sort("game_id")
    out = Path(a.out)
    for split, mask in (("train", pl.col("year") < VAL_YEAR), ("val", pl.col("year") == VAL_YEAR)):
        part = games.filter(mask)
        if part.height == 0:
            continue
        n = build(part, out / split, a.workers)
        print(f"{split}: {part.height:,} games, {n:,} positions -> {out / split}", file=sys.stderr)


if __name__ == "__main__":
    main()
