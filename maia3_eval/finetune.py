# SPDX-License-Identifier: AGPL-3.0-or-later
# Part of maia3_eval (AGPL-3.0; imports Maia-3). See maia3_eval/README.md.
"""
Fine-tune Maia-3 on over-the-board classical games (arrays from maia3_eval/build_dataset.py).

Stages:
  value  only the value head (fc_value_hid, fc_value) is trained: fixes the blitz draw rate without
         touching the move policy
  full   every weight: policy (cross-entropy on the move played) + value (cross-entropy on the result)

Batches are assembled on the CPU in a prefetch thread (memory-mapped arrays, or --in-memory), then
the input is built on the device: the position and its 7 predecessors in the same game
(padded with the game's start position, as maia3's inference code does), one-hot 12 planes per square,
oldest first, which is what maia3.dataset.get_historical_tokens produces.
Policy loss and top-1 are over legal moves only (illegal logits masked), as in Maia-3's own training
and inference: unmasked, most of the released model's top choices are illegal.

Validation (the VAL_YEAR games, a fixed random subset): value log loss, predicted vs actual draw rate,
policy top-1 against the move played. Checkpoints keep the best validation value log loss (value stage)
or total loss (full stage), saved as a plain state dict, loadable with score_positions.py --checkpoint.

Device: CUDA if present (bfloat16 autocast; losses and masking in float32), else MPS, else CPU.
The reported pos/s is training throughput, validation time excluded.

Usage (Maia-3's environment):
  <maia3 venv>/bin/python maia3_eval/finetune.py --stage value|full [--model maia3-5m] [--init CKPT]
      [--steps 20000 | --epochs 1] [--batch 512] [--lr 1e-3] [--in-memory] [--device cuda]
      [--data data/processed/maia3/ft] [--out NAME]
"""

from __future__ import annotations

import argparse
import math
import queue
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import FIELDS, MOVES, load_field
from score_positions import load

HISTORY = 8
N_MOVES = len(MOVES)
CKPT_DIR = Path("data/processed/maia3/ckpt")


def legal_mask(legal: np.ndarray, legal_off: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(B, N_MOVES) bool: True at each position's legal moves (legal[legal_off[i]:legal_off[i+1]])."""
    lo, hi = legal_off[idx], legal_off[idx + 1]
    lens = (hi - lo).astype(np.int64)
    row = np.repeat(np.arange(len(idx)), lens)
    pos = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens) + np.repeat(lo, lens)
    mask = np.zeros((len(idx), N_MOVES), bool)
    mask[row, legal[pos]] = True
    return mask


class Arrays:
    """Training arrays in build_dataset.py's format (memory-mapped, or in RAM with in_memory),
    with batch assembly: cpu_batch on the CPU (can run in a prefetch thread), then to_device."""

    def __init__(self, directory: Path, device: str, in_memory: bool = False) -> None:
        f = {name: load_field(directory, name) for name in FIELDS}
        if in_memory:
            f = {name: np.array(arr) for name, arr in f.items()}
        self.boards, self.cur, self.start = f["boards"], f["cur"], f["start"]
        self.move, self.value = f["move"], f["value"]
        self.self_elo, self.oppo_elo = f["self_elo"], f["oppo_elo"]
        self.legal, self.legal_off, self.game_ids = f["legal"], f["legal_off"], f["game_ids"]
        self.n, self.device = len(self.cur), device
        self.offsets = np.arange(-(HISTORY - 1), 1)  # oldest first

    def cpu_batch(self, idx: np.ndarray) -> tuple[np.ndarray, ...]:
        """codes (B, 8, 64) uint8, self_elo, oppo_elo, move, value (int64), legal mask (B, N_MOVES)."""
        idx = np.sort(np.asarray(idx))  # sorted reads are kinder to the memory map
        rows = np.maximum(self.cur[idx, None] + self.offsets, self.start[idx, None])
        return (
            np.ascontiguousarray(self.boards[rows]),
            *(
                np.asarray(x[idx], np.int64)
                for x in (self.self_elo, self.oppo_elo, self.move, self.value)
            ),
            legal_mask(self.legal, self.legal_off, idx),
        )

    def to_device(self, b: tuple[np.ndarray, ...]) -> tuple[torch.Tensor, ...]:
        """tokens (B, 64, 96) built on the device, self_elo, oppo_elo, move, value, legal mask."""
        codes, se, oe, mv, val, mask = (
            torch.from_numpy(x).to(self.device, non_blocking=True) for x in b
        )
        onehot = F.one_hot(codes.long(), 13)[..., 1:].float()  # (B, 8, 64, 12); empty -> zeros
        tokens = onehot.permute(0, 2, 1, 3).reshape(len(codes), 64, HISTORY * 12)
        return tokens, se, oe, mv, val, mask

    def batch(self, idx: np.ndarray) -> tuple[torch.Tensor, ...]:
        return self.to_device(self.cpu_batch(idx))


def prefetch(fn, items, depth: int = 6):
    """Yield fn(item) for each item, computed `depth` ahead in a background thread."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    done = object()

    def work() -> None:
        for item in items:
            q.put(fn(item))
        q.put(done)

    threading.Thread(target=work, daemon=True).start()
    while (x := q.get()) is not done:
        yield x


def autocast(device: str):
    """bfloat16 autocast on CUDA; a no-op elsewhere (MPS/CPU run in float32)."""
    return (
        torch.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else nullcontext()
    )


def set_stage(model: torch.nn.Module, stage: str) -> list[torch.nn.Parameter]:
    for name, p in model.named_parameters():
        p.requires_grad = stage == "full" or name.startswith(("fc_value_hid", "fc_value"))
    return [p for p in model.parameters() if p.requires_grad]


@torch.no_grad()
def evaluate(model, data: Arrays, idx: np.ndarray, batch: int) -> dict[str, float]:
    model.eval()
    vloss = ploss = top1 = pdraw = adraw = 0.0
    chunks = [idx[s : s + batch] for s in range(0, len(idx), batch)]
    for b in prefetch(data.cpu_batch, chunks):
        tokens, se, oe, mv, val, legal = data.to_device(b)
        with autocast(data.device):
            logits_move, logits_value, _ = model(tokens, se, oe)
        logits_move = logits_move.float().masked_fill(~legal, -1e4)
        vloss += F.cross_entropy(logits_value.float(), val, reduction="sum").item()
        ploss += F.cross_entropy(logits_move, mv, reduction="sum").item()
        top1 += (logits_move.argmax(-1) == mv).sum().item()
        pdraw += torch.softmax(logits_value.float(), -1)[:, 1].sum().item()
        adraw += (val == 1).sum().item()
    n = len(idx)
    model.train()
    return {
        "value_loss": vloss / n,
        "policy_loss": ploss / n,
        "top1": top1 / n,
        "pred_draw": pdraw / n,
        "actual_draw": adraw / n,
    }


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["value", "full"], required=True)
    ap.add_argument("--model", default="maia3-5m")
    ap.add_argument("--init", default=None, help="start from this checkpoint (state dict)")
    ap.add_argument("--data", default="data/processed/maia3/ft")
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument(
        "--epochs", type=float, default=None, help="overrides --steps: passes over train"
    )
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 value, 5e-5 full")
    ap.add_argument("--value-weight", type=float, default=1.0, help="full stage: value loss weight")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--val-size", type=int, default=100_000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--in-memory", action="store_true", help="load the arrays into RAM (~6 GB)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    eng = load(a.model, a.device)
    model = eng.model
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=a.device))
    model.train()
    params = set_stage(model, a.stage)
    lr = a.lr if a.lr is not None else (1e-3 if a.stage == "value" else 5e-5)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    train = Arrays(Path(a.data) / "train", a.device, a.in_memory)
    val = Arrays(Path(a.data) / "val", a.device, a.in_memory)
    val_idx = np.sort(rng.permutation(val.n)[: a.val_size])
    if a.epochs is not None:
        a.steps = math.ceil(a.epochs * train.n / a.batch)
    opt = torch.optim.AdamW(params, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
        ),
    )

    print(
        f"train {train.n:,} positions, val {len(val_idx):,} (of {val.n:,}); stage {a.stage}, "
        f"{sum(p.numel() for p in params):,} trainable params, lr {lr:g}, {a.steps:,} steps "
        f"({a.steps * a.batch / train.n:.2f} epochs), device {a.device}",
        file=sys.stderr,
    )

    out = CKPT_DIR / f"{a.out or f'{a.model}-{a.stage}'}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    m0 = evaluate(model, val, val_idx, 2048)
    print(
        "step 0 (released weights): " + ", ".join(f"{k} {v:.4f}" for k, v in m0.items()),
        file=sys.stderr,
    )
    best = math.inf
    t0, eval_time = time.time(), 0.0
    batches = prefetch(train.cpu_batch, (rng.integers(0, train.n, a.batch) for _ in range(a.steps)))
    for step, b in enumerate(batches, start=1):
        tokens, se, oe, mv, v, legal = train.to_device(b)
        with autocast(a.device):
            logits_move, logits_value, _ = model(tokens, se, oe)
        loss = F.cross_entropy(logits_value.float(), v)
        if a.stage == "full":
            policy = F.cross_entropy(logits_move.float().masked_fill(~legal, -1e4), mv)
            loss = policy + a.value_weight * loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            te = time.time()
            m = evaluate(model, val, val_idx, 2048)
            score = m["value_loss"] if a.stage == "value" else m["value_loss"] + m["policy_loss"]
            tag = ""
            if score < best:
                best = score
                torch.save(model.state_dict(), out)
                tag = " *saved"
            eval_time += time.time() - te
            rate = step * a.batch / (time.time() - t0 - eval_time)  # training throughput only
            print(
                f"step {step}: "
                + ", ".join(f"{k} {v:.4f}" for k, v in m.items())
                + f", {rate:.0f} pos/s{tag}",
                file=sys.stderr,
                flush=True,
            )
    print(f"best checkpoint -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
