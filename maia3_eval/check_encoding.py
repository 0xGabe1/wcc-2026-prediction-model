# SPDX-License-Identifier: AGPL-3.0-or-later
# Part of maia3_eval (AGPL-3.0; imports Maia-3). See maia3_eval/README.md.
"""
Check that finetune.py's batches (tokens and legal-move masks) equal Maia-3's own inference input (tokenize_board + history padding +
get_historical_tokens) and that the stored move and result labels are right, on the first games of a
built dataset.

Usage (Maia-3's environment):
  <maia3 venv>/bin/python maia3_eval/check_encoding.py GAMES.parquet DATA_DIR [--n 20]
"""

from __future__ import annotations

import argparse
import io
import sys
from collections import deque
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import polars as pl
import torch
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.utils import get_all_possible_moves, mirror_move

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune import HISTORY, Arrays, legal_mask


class Cfg:
    history = HISTORY
    include_time_info = False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("games")
    ap.add_argument("data")
    ap.add_argument("--n", type=int, default=20, help="games to check")
    a = ap.parse_args()
    arr = Arrays(Path(a.data) / "train", "cpu")
    ids = np.asarray(arr.game_ids[: a.n])
    games = pl.read_parquet(a.games).filter(pl.col("game_id").is_in(ids.tolist())).sort("game_id")
    moves = get_all_possible_moves()
    moves_dict = {m: k for k, m in enumerate(moves)}
    i, checked = 0, 0
    for movetext, score in games.select("movetext", "score").iter_rows():
        game = chess.pgn.read_game(io.StringIO(movetext))
        board = game.board()
        hist: deque = deque([tokenize_board(board)], maxlen=HISTORY)
        for mv in game.mainline_moves():
            want = get_historical_tokens(hist, Cfg, 0.0, 0.0, 0.0, 0.0)[:, : 12 * HISTORY]
            tokens, _se, _oe, m_idx, val, legal = arr.batch(np.array([i]))
            assert torch.equal(legal[0], get_legal_moves_mask(board, moves_dict)), (
                f"legal mask at {i}"
            )
            assert torch.equal(tokens[0], want), f"tokens differ at position {i}"
            uci = mv.uci() if board.turn == chess.WHITE else mirror_move(mv.uci())
            assert moves[int(m_idx[0])] == uci, f"move label differs at position {i}"
            s = score if board.turn == chess.WHITE else 1 - score
            assert int(val[0]) == {1.0: 2, 0.5: 1, 0.0: 0}[s], f"value label differs at {i}"
            board.push(mv)
            hist.append(tokenize_board(board))
            i += 1
            checked += 1
    # The vectorised mask against a plain per-position loop, on a large random batch.
    idx = np.sort(np.random.default_rng(0).integers(0, arr.n, 4096))
    loop = np.zeros((len(idx), len(moves)), bool)
    for r, k in enumerate(idx):
        loop[r, arr.legal[arr.legal_off[k] : arr.legal_off[k + 1]]] = True
    assert np.array_equal(legal_mask(arr.legal, arr.legal_off, idx), loop), (
        "vectorised mask differs"
    )
    print(f"OK: {checked:,} positions from {games.height} games match Maia-3's own encoding")


if __name__ == "__main__":
    main()
