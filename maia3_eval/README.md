# maia3_eval (AGPL-3.0)

Runs [Maia-3](https://github.com/CSSLab/maia3) (CSSLab, University of Toronto), a human-move model, over
the broadcast games so `features/maia_baseline.py` can test it against the live model
(`reports/16_maia_baseline.md`).

**License:** this folder imports Maia-3, which is AGPL-3.0, so the code here is AGPL-3.0. The rest of the
repository is MIT. The MIT code only reads the parquet file this script writes and never imports Maia.

**Setup:** Maia-3 lives in its own environment, outside the project's `pyproject.toml`, so PyTorch is not a
project dependency.

```bash
git clone https://github.com/CSSLab/maia3.git ../maia3
cd ../maia3 && uv venv -p 3.12 .venv && uv pip install --python .venv/bin/python -e . polars && cd -

uv run python -m features.maia_baseline export
../maia3/.venv/bin/python maia3_eval/score_positions.py \
    data/processed/maia3/all_games.parquet data/processed/maia3/maia3-5m_off0.parquet
uv run python -m features.maia_baseline report > reports/16_maia_baseline.md
```

Maia-3 5M scores about 966k positions in 7–8 minutes on an M-series Mac's GPU (MPS).

## Fine-tuning on classical games

| Script | What |
|---|---|
| `build_dataset.py` | Over-the-board classical games 2021–2025, both players rated 2000+ (`uv run python -m pipeline.extract_moves --maia`), encoded as 64 bytes per position plus the move played, the result, both ratings and the legal moves. Train 2021–24, validate 2025; 2026 (the test year of reports 16–17) is never used. |
| `check_encoding.py` | Checks that the training batches (one-hot history planes, legal-move masks, move and result labels) are identical to Maia-3's own inference input. Run it after every dataset build. |
| `finetune.py` | Stage `value`: only the value head, to fix the blitz draw rate. Stage `full`: all weights, policy and value losses. Policy loss and accuracy are over legal moves only. |

```bash
M=../maia3/.venv/bin/python
$M maia3_eval/build_dataset.py data/processed/maia3/ft_games.parquet
$M maia3_eval/check_encoding.py data/processed/maia3/ft_games.parquet data/processed/maia3/ft
$M maia3_eval/finetune.py --stage value --steps 10000
$M maia3_eval/score_positions.py data/processed/maia3/all_games.parquet \
    data/processed/maia3/maia3-5m-value_off0.parquet --checkpoint data/processed/maia3/ckpt/maia3-5m-value.pt
uv run python -m features.maia_baseline report data/processed/maia3/maia3-5m-value_off0.parquet
```

The full fine-tune (report 16c) ran on a rented GPU: 2 passes at batch 2048, about 10,400 positions/s on an
RTX PRO 4500 Blackwell, 1 h 55 min and $1.39 in all. On a 16 GB Mac use the memmap default instead of
`--in-memory`; it runs at about 450 positions/s.

```bash
$M maia3_eval/finetune.py --stage full --epochs 2 --batch 2048 --in-memory --eval-every 3000 \
    --out maia3-5m-full                         # on the GPU box, then copy ckpt/maia3-5m-full.pt back
$M maia3_eval/score_positions.py data/processed/maia3/all_games.parquet \
    data/processed/maia3/maia3-5m-full_off0.parquet --checkpoint data/processed/maia3/ckpt/maia3-5m-full.pt
D=data/processed/maia3
uv run python -m features.maia_baseline compare $D/maia3-5m_off0.parquet $D/maia3-5m-value_off0.parquet \
    $D/maia3-5m-full_off0.parquet
```

## Live scoring (game days)

`maia_live.py` keeps the fine-tuned model loaded and scores one position per JSON request on stdin;
`pipeline/live_engine.py` starts it as a separate process. It uses the same encoding functions as
`score_positions.py`. `check_live.py` replays random games through it and compares with the batch scores
(largest difference 7e-6 on 649 positions):

```bash
$M maia3_eval/check_live.py data/processed/maia3/all_games.parquet \
    data/processed/maia3/maia3-5m-full_off0.parquet --checkpoint data/processed/maia3/ckpt/maia3-5m-full.pt
```

The fine-tuned weights are a derivative of Maia-3 and are therefore AGPL-3.0 as well. They are not in this
repository (`data/` is gitignored).

The released model's policy is only meaningful over legal moves: unmasked, 78% of its top choices on these
games are illegal, because it was trained with a legal-move mask.
