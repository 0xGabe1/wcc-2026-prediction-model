"""
Maia-3 zero-shot baseline: does an off-the-shelf human-move model add anything to the clock-aware
in-game model (reports/13_clock_model.md) for elite classical games?

Maia-3 (CSSLab, trained on Lichess blitz 2023-25) is run in its own environment by
maia3_eval/score_positions.py (AGPL; this module only reads its output). Per position it gives
  - a value head: P(W/D/L) for the side to move, trained on blitz results
  - a policy: the probability of each legal move; we keep p(move played), its rank, p(top move) and
    the policy's entropy (how spread the prediction is)
Ratings fed to Maia are the PGN's FIDE ratings (+ the run's offset); Maia has no clock input.

Same games, positions, split and scoring as report 13: broadcast games, train to 2025, test 2026,
log loss / Brier averaged per game, paired 95% intervals over games. Positions where the game is
already over (mate / stalemate on the board) have no Maia row and are dropped from every model.

Models (ordered logits from features.position_model, fitted on the training years):
  clock          report 13's clock_draw spec (the live model)
  maia_raw       Maia's value head as is (no fitting)
  maia_cal       ordered logit on Maia's value: edge = log(pW / pB), draw band = logit(pD)
  clock+value    clock plus Maia's edge and draw terms (clock+edge, clock+draw: each alone)
  clock+entropy  clock plus the mover's policy entropy (difficulty: in the edge, against the side to
                 move, and in the draw band)

Usage:
  uv run python -m features.maia_baseline export     # games -> data/processed/maia3/all_games.parquet
  (then maia3_eval/score_positions.py in Maia-3's own environment; see maia3_eval/README.md)
  uv run python -m features.maia_baseline report [OUT] > reports/16_maia_baseline.md
  uv run python -m features.maia_baseline compare SCORES1 SCORES2 ...   # paired, vs SCORES1
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

from features import clock_model as cm
from features import position_model as pm
from pipeline.audit import configure_tables

MAIA_DIR = Path("data/processed/maia3")
DEFAULT_SCORES = MAIA_DIR / "maia3-5m_off0.parquet"
P_FLOOR = 1e-6


# --------------------------------------------------------------------------- #
# Features (pure)
# --------------------------------------------------------------------------- #
def maia_columns(
    p_white: np.ndarray,
    p_draw: np.ndarray,
    p_black: np.ndarray,
    entropy: np.ndarray,
    ply: np.ndarray,
) -> pm.Cols:
    """Maia-derived columns. White to move after an even number of plies."""
    pw, pd_, pb = (np.clip(np.asarray(x, float), P_FLOOR, 1.0) for x in (p_white, p_draw, p_black))
    mover_sign = np.where(np.asarray(ply) % 2 == 0, -1.0, 1.0)  # a hard position hurts the mover
    ent = np.asarray(entropy, float)
    return {
        "maia_edge": np.log(pw / pb),
        "maia_draw": np.log(pd_ / np.clip(1.0 - pd_, P_FLOOR, 1.0)),
        "ent": ent,
        "ent_edge": ent * mover_sign,
    }


MAIA_FEATURES = {
    "maia_edge": lambda c: c["maia_edge"],
    "maia_draw": lambda c: c["maia_draw"],
    "ent": lambda c: c["ent"],
    "ent_edge": lambda c: c["ent_edge"],
}
pm.register_features(MAIA_FEATURES)

CLOCK = cm.SPECS["clock_draw"]
SPECS = {
    "clock": CLOCK,
    "maia_cal": pm.Spec("maia_cal", ("const", "maia_edge"), ("const", "maia_draw")),
    "clock+value": pm.Spec("clock+value", (*CLOCK.eta, "maia_edge"), (*CLOCK.log_c, "maia_draw")),
    "clock+edge": pm.Spec("clock+edge", (*CLOCK.eta, "maia_edge"), CLOCK.log_c),
    "clock+draw": pm.Spec("clock+draw", CLOCK.eta, (*CLOCK.log_c, "maia_draw")),
    "clock+entropy": pm.Spec("clock+entropy", (*CLOCK.eta, "ent_edge"), (*CLOCK.log_c, "ent")),
}
LABEL = {
    "clock": "Eval + rating + clock (report 13, live model)",
    "maia_raw": "Maia-3 value head, raw (zero-shot)",
    "maia_cal": "Maia-3 value head, recalibrated",
    "clock+value": "Clock model + Maia-3 value",
    "clock+edge": "  of which: Maia-3 edge only",
    "clock+draw": "  of which: Maia-3 draw band only",
    "clock+entropy": "Clock model + Maia-3 policy entropy",
}


def move_summary(df: pl.DataFrame, by: str | None = None) -> pl.DataFrame:
    """Move-prediction accuracy on positions with a next move: top-1 match, mean log p(played), and
    the same log-likelihood for a uniform guess over the legal moves."""
    d = df.filter(pl.col("p_played").is_not_null())
    aggs = [
        pl.len().alias("positions"),
        (pl.col("rank_played") == 1).mean().round(3).alias("top1"),
        (pl.col("rank_played") <= 3).mean().round(3).alias("top3"),
        pl.col("p_played").clip(P_FLOOR, 1.0).log().mean().round(3).alias("mean_log_p"),
        (-pl.col("legal").cast(pl.Float64).log()).mean().round(3).alias("uniform_log_p"),
    ]
    return (d.group_by(by).agg(aggs).sort(by) if by else d.select(aggs)).with_columns(
        pl.col("positions").cast(pl.Int64)
    )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def scores(
    test: pl.DataFrame, probs: dict[str, np.ndarray], base: str, mask: np.ndarray
) -> pl.DataFrame:
    y = pm.outcome_index(test["score"].to_numpy())[mask]
    gid = test["game_id"].to_numpy()[mask]
    loss = {n: pm.game_means(pm.position_loss(p[mask], y), gid) for n, p in probs.items()}
    brier = {n: pm.game_means(pm.position_brier(p[mask], y), gid) for n, p in probs.items()}
    rows = []
    for n in probs:
        imp = pm.paired_ci(loss[base], loss[n]) if n != base else None
        rows.append(
            {
                "model": LABEL[n],
                "log_loss": round(float(loss[n].mean()), 4),
                "brier": round(float(brier[n].mean()), 4),
                f"vs_{base}_x1000": "—"
                if imp is None
                else "{:+.1f} ({:+.1f} to {:+.1f})".format(*(v * 1000 for v in imp)),
            }
        )
    return pl.DataFrame(rows)


def cols_of(df: pl.DataFrame) -> pm.Cols:
    return cm.cols_of(df) | maia_columns(
        df["p_white"].to_numpy(),
        df["p_draw"].to_numpy(),
        df["p_black"].to_numpy(),
        df["entropy"].to_numpy(),
        df["ply"].to_numpy(),
    )


def report(path: Path = DEFAULT_SCORES) -> None:
    configure_tables()
    maia = pl.read_parquet(path)
    pos = cm.positions(cm.load_games()).drop_nulls(["cp", "clock_white", "clock_black"])
    n_all = pos.height
    pos = pos.join(maia, on=["game_id", "ply"], how="inner")
    train, test = (
        pos.filter(pl.col("year") <= cm.TRAIN_TO),
        pos.filter(pl.col("year") >= cm.TEST_FROM),
    )
    tr, te = cols_of(train), cols_of(test)
    y_tr = pm.outcome_index(train["score"].to_numpy())
    params: dict[str, np.ndarray] = {}
    probs = {"clock": np.empty(0)}  # keep "clock" first in the tables
    probs["maia_raw"] = test.select("p_white", "p_draw", "p_black").to_numpy()
    for name, spec in SPECS.items():
        params[name] = pm.fit(spec, tr, y_tr)
        probs[name] = pm.predict(spec, params[name], te)
        print(f"  fitted {name}", file=sys.stderr)

    ply = test["ply"].to_numpy()
    print("# 16 — Maia-3 zero-shot: does a human-move model help the in-game price?\n")
    print(
        f"Maia-3 ({path.stem}; CSSLab, trained on Lichess blitz 2023–25, no clock input) on the "
        f"report 13 broadcast games: train {train['game_id'].n_unique():,} games / {train.height:,} "
        f"positions (to {cm.TRAIN_TO}), test {test['game_id'].n_unique():,} games / {test.height:,} "
        f"positions ({cm.TEST_FROM}). {n_all - pos.height:,} of {n_all:,} positions dropped (game "
        "already over on the board, or no Maia row). Ratings given to Maia: the PGN's FIDE ratings. "
        "Scores averaged per game; improvements in log loss × 1000 vs the clock model, paired 95% "
        "intervals over games (positive = better). Generated by "
        "`uv run python -m features.maia_baseline report`.\n"
    )
    print("## 1. Result prediction, all test positions\n")
    print(scores(test, probs, "clock", np.ones(len(ply), bool)))
    print("\n## 2. Moves 30–40 (the run-up to the time control)\n")
    print(scores(test, probs, "clock", (ply >= 59) & (ply <= 80)))
    print("\n## 3. Calibration of the raw value head (test)\n")
    y = test["score"].to_numpy()
    print(
        pl.DataFrame(
            {
                "maia_pred_draw": [round(float(probs["maia_raw"][:, 1].mean()), 3)],
                "clock_pred_draw": [round(float(probs["clock"][:, 1].mean()), 3)],
                "actual_draw": [round(float((y == 0.5).mean()), 3)],
            }
        )
    )
    print("\n## 4. Move prediction (test positions with a next move)\n")
    test_moves = test.with_columns(
        (pl.col("ply") // 20 * 10 + 1).alias("move_from"),
        (((pl.col("white_standard") + pl.col("black_standard")) / 2) // 100 * 100)
        .cast(pl.Int64)
        .alias("avg_rating"),
    )
    print(move_summary(test_moves))
    print("\nBy move number (from):\n")
    print(move_summary(test_moves, "move_from"))
    print("\nBy average rating:\n")
    print(move_summary(test_moves, "avg_rating"))
    print("\n## 5. Coefficients\n")
    for name in ("maia_cal", "clock+value", "clock+entropy"):
        print(f"{name}:\n")
        print(pm.coef_table(SPECS[name], params[name]))
        print()


def export(out: Path = MAIA_DIR / "all_games.parquet") -> None:
    """Write the broadcast games in the input format of maia3_eval/score_positions.py."""
    out.parent.mkdir(parents=True, exist_ok=True)
    games = (
        pl.read_parquet(cm.BROADCAST_GAMES)
        .select("game_id", "movetext", "white_elo", "black_elo")
        .drop_nulls()
    )
    games.write_parquet(out)
    print(f"{games.height:,} games -> {out}", file=sys.stderr)


def compare(paths: list[Path], specs: tuple[str, ...] = ("clock+value", "clock+entropy")) -> None:
    """Paired comparison of several Maia scorings (e.g. released vs fine-tuned weights).

    Each spec is fitted once per scoring, on the positions every scoring covers, and its per-game test
    log loss is compared with the first scoring's (paired 95% interval over games; positive = better).
    """
    configure_tables()
    keys = None
    for p in paths:
        k = pl.read_parquet(p, columns=["game_id", "ply"])
        keys = k if keys is None else keys.join(k, on=["game_id", "ply"])
    assert keys is not None
    pos = cm.positions(cm.load_games()).drop_nulls(["cp", "clock_white", "clock_black"])
    pos = pos.join(keys, on=["game_id", "ply"])
    loss: dict[tuple[str, str], np.ndarray] = {}
    for p in paths:
        d = pos.join(pl.read_parquet(p), on=["game_id", "ply"]).sort("game_id", "ply")
        tr, te = d.filter(pl.col("year") <= cm.TRAIN_TO), d.filter(pl.col("year") >= cm.TEST_FROM)
        y_tr, y_te = (
            pm.outcome_index(tr["score"].to_numpy()),
            pm.outcome_index(te["score"].to_numpy()),
        )
        gid = te["game_id"].to_numpy()
        for s in specs:
            prob = pm.predict(SPECS[s], pm.fit(SPECS[s], cols_of(tr), y_tr), cols_of(te))
            loss[(s, p.stem)] = pm.game_means(pm.position_loss(prob, y_te), gid)
        print(f"  scored {p.stem}", file=sys.stderr)
    base = paths[0].stem
    rows = []
    for s in specs:
        for p in paths:
            imp = pm.paired_ci(loss[(s, base)], loss[(s, p.stem)]) if p.stem != base else None
            rows.append(
                {
                    "model": LABEL[s],
                    "maia_scores": p.stem,
                    "log_loss": round(float(loss[(s, p.stem)].mean()), 4),
                    f"vs_{base}_x1000": "—"
                    if imp is None
                    else "{:+.1f} ({:+.1f} to {:+.1f})".format(*(v * 1000 for v in imp)),
                }
            )
    print(f"Test positions: {te.height:,} in {len(np.unique(gid)):,} games (2026).\n")
    print(pl.DataFrame(rows))


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        export()
    elif cmd == "report":
        report(Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_SCORES)
    elif cmd == "compare" and len(sys.argv) > 3:
        compare([Path(p) for p in sys.argv[2:]])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
