"""
The in-game models run live after every move (pipeline.live_engine), next to the clock model:

  clock      report 13's clock model (data/processed/clock_model.json), the current live model
  material   clock + material in the draw band (report 17's clock+material spec)
  maia       clock + fine-tuned Maia-3: Maia's draw band and policy entropy (report 17's clock+maia spec,
             with the fully fine-tuned weights of report 16c)

`fit` fits the two new models on the broadcast games up to 2025 (the clock model's training years), saves
them, and prints their 2026 test log loss against the clock model refitted on the same positions.

Live, each model gets the same columns it was trained on: the clock model's single-position columns
(clock_model.live_columns: World Championship time control, time trouble capped) plus material counts from
the board, or Maia-3's outputs for the position (maia3_eval/maia_live.py, run as a separate AGPL process).

Usage:
  uv run python -m features.live_models fit
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

import chess
import numpy as np
import polars as pl

from features import clock_model as cm
from features import maia_baseline as mb
from features import position_model as pm
from features import tension

MAIA_SCORES = mb.MAIA_DIR / "maia3-5m-full_off0.parquet"
MATERIAL_OUT = Path("data/processed/live_material.json")
MAIA_OUT = Path("data/processed/live_maia.json")
_SPECS = tension.specs(with_tension=False)
SPECS = {
    "material": pm.Spec(
        "clock_material", _SPECS["clock+material"].eta, _SPECS["clock+material"].log_c
    ),
    "maia": pm.Spec("clock_maia", _SPECS["clock+maia"].eta, _SPECS["clock+maia"].log_c),
}
OUT = {"material": MATERIAL_OUT, "maia": MAIA_OUT}
MAIA_KEYS = ("p_white", "p_draw", "p_black", "entropy")


# --------------------------------------------------------------------------- #
# Live (one position)
# --------------------------------------------------------------------------- #
def board_material(board: chess.Board) -> pm.Cols:
    npm, pawns, queens, ocb = tension.material(board)
    return tension.material_columns(
        np.array([npm]), np.array([pawns]), np.array([queens]), np.array([ocb])
    )


def maia_cols(maia: Mapping[str, float], ply: int) -> pm.Cols:
    return mb.maia_columns(*(np.array([maia[k]]) for k in MAIA_KEYS), np.array([ply]))


def material_probs(params: dict, base: pm.Cols, board: chess.Board) -> tuple[float, float, float]:
    """White-view W/D/L; `base` from clock_model.live_columns for the same position."""
    return cm.predict_one(params, base | board_material(board))


def maia_probs(
    params: dict, base: pm.Cols, maia: Mapping[str, float], ply: int
) -> tuple[float, float, float]:
    """White-view W/D/L; `maia` is Maia-3's output for the position (p_white, p_draw, p_black, entropy)."""
    return cm.predict_one(params, base | maia_cols(maia, ply))


# --------------------------------------------------------------------------- #
# Fit
# --------------------------------------------------------------------------- #
def training_positions() -> pl.DataFrame:
    games = cm.load_games()
    return (
        cm.positions(games)
        .drop_nulls(["cp", "clock_white", "clock_black"])
        .join(pl.read_parquet(MAIA_SCORES), on=["game_id", "ply"])
        .join(tension.material_table(games), on=["game_id", "ply"])
    )


def columns(df: pl.DataFrame) -> pm.Cols:
    return mb.cols_of(df) | tension.material_columns(
        df["npm"].to_numpy(), df["pawns"].to_numpy(), df["queens"].to_numpy(), df["ocb"].to_numpy()
    )


def fit() -> None:
    pos = training_positions()
    train = pos.filter(pl.col("year") <= cm.TRAIN_TO)
    test = pos.filter(pl.col("year") >= cm.TEST_FROM)
    tr, te = columns(train), columns(test)
    y_tr, y_te = (
        pm.outcome_index(train["score"].to_numpy()),
        pm.outcome_index(test["score"].to_numpy()),
    )
    gid = test["game_id"].to_numpy()

    def test_loss(spec: pm.Spec, coef: np.ndarray) -> np.ndarray:
        return pm.game_means(pm.position_loss(pm.predict(spec, coef, te), y_te), gid)

    base = test_loss(mb.CLOCK, pm.fit(mb.CLOCK, tr, y_tr))
    print(
        f"train {train.height:,} positions (to {cm.TRAIN_TO}), test {test.height:,} positions in "
        f"{len(np.unique(gid)):,} games ({cm.TEST_FROM}); Maia scores {MAIA_SCORES.name}"
    )
    for name, spec in SPECS.items():
        coef = pm.fit(spec, tr, y_tr)
        m, lo, hi = (1000 * v for v in pm.paired_ci(base, test_loss(spec, coef)))
        pm.save(spec, coef, OUT[name])
        print(f"  {name:<9} vs clock: {m:+.1f} ({lo:+.1f} to {hi:+.1f}) x1000 -> {OUT[name]}")


def main() -> None:
    if sys.argv[1:] == ["fit"]:
        fit()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
