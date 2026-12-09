# SPDX-License-Identifier: AGPL-3.0-or-later
# This file imports Maia-3 (AGPL-3.0, https://github.com/CSSLab/maia3), so it is licensed under the AGPL,
# unlike the rest of this repository (MIT). It runs in Maia-3's own environment, not the project's.
"""
Live Maia-3 scorer: a long-running process that scores one position per request, for the live engine
(pipeline/live_engine.py starts it as a separate program and talks to it over stdin / stdout).

Request, one JSON line on stdin:   {"moves": [UCI moves from the start], "white_elo": int, "black_elo": int}
Reply, one JSON line on stdout:    {"ply", "p_white", "p_draw", "p_black", "legal", "p_top", "entropy"}
                                   or {"error": "..."} for a bad request (the process keeps running).
It prints {"ready": true} once the model is loaded.

The position is encoded exactly as in score_positions.py (same functions: the last 8 boards, the
mover's Elo first, legal-move mask), so live outputs match the batch scores the models were fitted on.

Usage (from the repository root):
  ../maia3/.venv/bin/python maia3_eval/maia_live.py --checkpoint data/processed/maia3/ckpt/maia3-5m-full.pt
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections import deque

import chess
import numpy as np
import torch
from maia3.dataset import tokenize_board
from score_positions import encode, load, load_checkpoint, run_model, summarise


def position(moves: list[str], history: int) -> tuple[chess.Board, deque]:
    board = chess.Board()
    hist: deque = deque([tokenize_board(board)], maxlen=history)
    for uci in moves:
        board.push_uci(uci)
        hist.append(tokenize_board(board))
    return board, hist


def score(eng, req: dict) -> dict:
    board, hist = position(req["moves"], eng.cfg.history)
    if board.is_game_over():
        return {"error": "game over on the board"}
    tokens, self_elo, oppo_elo, mask, white = encode(
        eng, board, hist, int(req["white_elo"]), int(req["black_elo"])
    )
    value, probs = run_model(eng, [tokens], [self_elo], [oppo_elo], [mask])
    return {"ply": len(req["moves"]), **summarise(value[0], probs[0], white, int(mask.sum()))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries replies only
        eng = load(a.model, a.device)
        load_checkpoint(eng, a.checkpoint, a.device)
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            with contextlib.redirect_stdout(sys.stderr):
                reply = score(eng, json.loads(line))
        except Exception as exc:  # noqa: BLE001 - a bad request must not kill the live process
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
