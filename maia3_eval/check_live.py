# SPDX-License-Identifier: AGPL-3.0-or-later
# This file imports Maia-3 (AGPL-3.0, https://github.com/CSSLab/maia3), so it is licensed under the AGPL,
# unlike the rest of this repository (MIT). It runs in Maia-3's own environment, not the project's.
"""
Check that the live scorer (maia_live.py) reproduces the batch scores (score_positions.py) the live models
were fitted on: replay random games position by position through maia_live.score and compare with SCORES.

Usage (from the repository root):
  ../maia3/.venv/bin/python maia3_eval/check_live.py data/processed/maia3/all_games.parquet \
      data/processed/maia3/maia3-5m-full_off0.parquet --checkpoint data/processed/maia3/ckpt/maia3-5m-full.pt
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys

import chess.pgn
import numpy as np
import polars as pl
import torch
from maia_live import score
from score_positions import load, load_checkpoint

KEYS = ("p_white", "p_draw", "p_black", "p_top", "entropy")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("games")
    ap.add_argument("scores")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n", type=int, default=10, help="games to replay")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        eng = load("maia3-5m", a.device)
        load_checkpoint(eng, a.checkpoint, a.device)
    scores = pl.read_parquet(a.scores)
    ids = scores["game_id"].unique().to_list()
    games = pl.read_parquet(a.games).filter(pl.col("game_id").is_in(ids))
    games = games.sample(a.n, seed=7)
    worst, n = 0.0, 0
    for row in games.iter_rows(named=True):
        game = chess.pgn.read_game(io.StringIO(row["movetext"]))
        moves = [m.uci() for m in game.mainline_moves()]
        batch = scores.filter(pl.col("game_id") == row["game_id"]).sort("ply")
        for b in batch.iter_rows(named=True):
            live = score(
                eng,
                {
                    "moves": moves[: b["ply"]],
                    "white_elo": row["white_elo"],
                    "black_elo": row["black_elo"],
                },
            )
            if b["legal"] != live["legal"]:
                raise SystemExit(
                    f"game {row['game_id']} ply {b['ply']}: legal {b['legal']} vs {live['legal']}"
                )
            worst = max(worst, *(abs(b[k] - live[k]) for k in KEYS))
            n += 1
    msg = f"{n:,} positions from {a.n} games; largest difference {worst:.2e}"
    if worst > a.tol:
        raise SystemExit(f"MISMATCH: {msg} (tolerance {a.tol})")
    print(f"OK: {msg}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
