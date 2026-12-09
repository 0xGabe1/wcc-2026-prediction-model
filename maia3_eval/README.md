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
