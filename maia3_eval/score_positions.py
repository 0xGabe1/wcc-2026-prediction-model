# SPDX-License-Identifier: AGPL-3.0-or-later
# This file imports Maia-3 (AGPL-3.0, https://github.com/CSSLab/maia3), so it is licensed under the AGPL,
# unlike the rest of this repository (MIT). It runs in Maia-3's own environment, not the project's.
"""
Score every position of a set of games with Maia-3: the value head's P(W/D/L) and the policy's
probability of the move actually played.

Input parquet columns: game_id, movetext (PGN), white_elo, black_elo.
Output parquet, one row per position after ply `ply` (ply >= --start-ply; the last position of a game
too): game_id, ply, p_white, p_draw, p_black (value head, White's view), p_played (policy probability
of the move played next), rank_played (1 = Maia's top move), legal (number of legal moves), p_top
(probability of Maia's top move), entropy (of the policy, nats: how spread Maia's prediction is).
p_played / rank_played are null for the final position.

Maia-3 sees the last 8 positions and both players' ratings (the mover's as SelfElo). It has no clock
input. --elo-offset is added to both ratings (Maia was trained on Lichess blitz ratings, not FIDE).

Usage (from the repository root, with Maia-3 installed in its own venv):
  <maia3 venv>/bin/python maia3_eval/score_positions.py IN.parquet OUT.parquet \
      [--model maia3-5m] [--checkpoint CKPT] [--device mps] [--elo-offset 0] [--start-ply 20] [--batch 512]
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from collections import deque

import chess
import chess.pgn
import numpy as np
import polars as pl
import torch
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.uci import Maia3UCIEngine
from maia3.uci import parse_args as maia_args
from maia3.utils import mirror_move, seed_everything


def load(model: str, device: str) -> Maia3UCIEngine:
    cfg = maia_args(["--model", model, "--device", device, "--no-use-amp"])
    seed_everything(cfg.seed)
    eng = Maia3UCIEngine(cfg)
    eng.ensure_model_loaded()
    return eng


def game_items(movetext: str, start_ply: int, history: int):
    """Yield (ply, board, history deque copy, next move or None) for positions after ply >= start_ply."""
    game = chess.pgn.read_game(io.StringIO(movetext))
    if game is None or game.errors:
        return
    board = game.board()
    moves = list(game.mainline_moves())
    hist: deque = deque([tokenize_board(board)], maxlen=history)
    for ply in range(len(moves) + 1):
        if ply >= start_ply:
            nxt = moves[ply] if ply < len(moves) else None
            yield ply, board.copy(stack=False), deque(hist, maxlen=history), nxt
        if ply < len(moves):
            board.push(moves[ply])
            hist.append(tokenize_board(board))


def encode(eng: Maia3UCIEngine, board: chess.Board, hist: deque, white_elo: int, black_elo: int):
    """Model inputs for one position: (tokens, mover's Elo, opponent's Elo, legal-move mask, White to move)."""
    white = board.turn == chess.WHITE
    tokens = get_historical_tokens(hist, eng.cfg, 0.0, 0.0, 0.0, 0.0)
    mask = get_legal_moves_mask(board, eng.all_moves_dict)
    return (
        tokens,
        white_elo if white else black_elo,
        black_elo if white else white_elo,
        mask,
        white,
    )


@torch.no_grad()
def run_model(
    eng: Maia3UCIEngine, tokens, self_elo, oppo_elo, masks
) -> tuple[np.ndarray, np.ndarray]:
    """(value [loss, draw, win] for the mover, legal-masked move probabilities) for a batch."""
    dev = eng.cfg.device
    logits_move, logits_value, _ = eng.model(
        torch.stack(tokens).to(dev),
        torch.tensor(self_elo, dtype=torch.long, device=dev),
        torch.tensor(oppo_elo, dtype=torch.long, device=dev),
    )
    masks = torch.stack(masks).to(dev)
    probs = torch.softmax(logits_move.float().masked_fill(~masks, float("-inf")), dim=-1)
    value = torch.softmax(logits_value.float(), dim=-1)
    return value.cpu().numpy(), probs.cpu().numpy()


def summarise(v: np.ndarray, p: np.ndarray, white: bool, legal: int) -> dict:
    """White-view value and policy summaries for one position (`legal`: number of legal moves)."""
    loss, draw, win = (float(x) for x in v)
    live = p[p > 0]
    return {
        "p_white": win if white else loss,
        "p_draw": draw,
        "p_black": loss if white else win,
        "legal": legal,
        "p_top": float(live.max()),
        "entropy": float(-(live * np.log(live)).sum()),
    }


def load_checkpoint(eng: Maia3UCIEngine, checkpoint: str | None, device: str) -> None:
    if checkpoint:
        eng.model.load_state_dict(torch.load(checkpoint, map_location=device))
        eng.model.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--elo-offset", type=int, default=0)
    ap.add_argument("--start-ply", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="only the first N games (timing runs)")
    ap.add_argument(
        "--checkpoint", default=None, help="fine-tuned state dict from finetune.py (same --model)"
    )
    a = ap.parse_args()

    eng = load(a.model, a.device)
    load_checkpoint(eng, a.checkpoint, a.device)
    moves_dict = eng.all_moves_dict
    games = pl.read_parquet(a.inp)
    if a.limit:
        games = games.head(a.limit)

    out: dict[str, list] = {
        k: []
        for k in (
            "game_id",
            "ply",
            "p_white",
            "p_draw",
            "p_black",
            "p_played",
            "rank_played",
            "legal",
            "p_top",
            "entropy",
        )
    }
    buf: list[tuple] = []

    def flush() -> None:
        if not buf:
            return
        value, probs = run_model(
            eng, [b[2] for b in buf], [b[3] for b in buf], [b[4] for b in buf], [b[5] for b in buf]
        )
        for (gid, ply, _t, _s, _o, mask, white, idx), v, p in zip(buf, value, probs):
            out["game_id"].append(gid)
            out["ply"].append(ply)
            for k, x in summarise(v, p, white, int(mask.sum())).items():
                out[k].append(x)
            if idx is None:
                out["p_played"].append(None)
                out["rank_played"].append(None)
            else:
                out["p_played"].append(float(p[idx]))
                out["rank_played"].append(int((p > p[idx]).sum()) + 1)
        buf.clear()

    t0, n = time.time(), 0
    for g, row in enumerate(games.iter_rows(named=True), start=1):
        we, be = int(row["white_elo"]) + a.elo_offset, int(row["black_elo"]) + a.elo_offset
        for ply, board, hist, nxt in game_items(row["movetext"], a.start_ply, eng.cfg.history):
            if board.is_game_over():
                continue  # checkmate / stalemate: no move to predict, result is known
            tokens, self_elo, oppo_elo, mask, white = encode(eng, board, hist, we, be)
            idx = None
            if nxt is not None:
                uci = nxt.uci() if white else mirror_move(nxt.uci())
                idx = moves_dict.get(uci)
            buf.append((row["game_id"], ply, tokens, self_elo, oppo_elo, mask, white, idx))
            n += 1
            if len(buf) >= a.batch:
                flush()
        if g % 200 == 0:
            print(
                f"  {g}/{games.height} games, {n:,} positions, {time.time() - t0:.0f}s",
                file=sys.stderr,
            )
    flush()
    pl.DataFrame(out).with_columns(pl.col("game_id").cast(pl.UInt32)).write_parquet(a.out)
    print(f"{n:,} positions in {time.time() - t0:.0f}s -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
