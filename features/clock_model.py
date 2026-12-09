"""
Clock-aware in-game model: does the time left on each clock change P(W/D/L) beyond the eval and ratings?

Data: pipeline/lichess_broadcast.py's elite classical games (both FIDE >= 2500, a clock on every ply),
evaluated with Stockfish at the same node budget as the position model (features.engine.NODES).
Train: games up to 2025. Test: 2026. Ratings are the PGN's (the event's FIDE ratings, known in advance).

Clock features per position (after `ply` plies; each side's latest clock reading):
  moves_to_go  moves the side still has to make before the next time control: 40 - moves made when the
               event has a move-40 control (or it is unknown: three in four events have one) and the side
               is before it, otherwise HORIZON
  per_move     seconds per remaining move = clock / moves_to_go + increment
  tt_white/tt_black  time trouble: max(0, log(TROUBLE / per_move)), 0 with TROUBLE seconds or more a move
  lt_diff      log(per_move White / per_move Black), clipped to +-3 (who has more time)

Models (ordered logits, fitted jointly with the position model's eval and rating terms):
  base        the position model's "fading" spec (eval shape, rating edge fading with the move)
  clock_edge  + tt_diff (tt_black - tt_white) and lt_diff in White's edge
  clock_draw  + tt_sum (tt_white + tt_black) in the draw band (time trouble -> more decisive)
  clock_full  + tt_sum*|ev| (draw band), tt_diff*avg and tt_sum*avg (do stronger players cope better?)

Usage:
  uv run python -m features.clock_model engine     # Stockfish over all games (resumable, hours)
  uv run python -m features.clock_model report > reports/13_clock_model.md
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

from features import engine
from features import position_model as pm
from pipeline.audit import configure_tables
from pipeline.lichess_broadcast import OUT as BROADCAST_GAMES

ENGINE_DIR = Path("data/processed/engine_broadcast")
PARAMS_OUT = Path("data/processed/clock_model.json")
WORKERS = 8
HORIZON = 20.0
TROUBLE = 120.0
CONTROL_AT = 40
TRAIN_TO, TEST_FROM = 2025, 2026


# --------------------------------------------------------------------------- #
# Clock features (pure)
# --------------------------------------------------------------------------- #
def moves_made(ply: np.ndarray, white: bool) -> np.ndarray:
    """Moves a side has made after `ply` plies."""
    return (ply + 1) // 2 if white else ply // 2


def per_move(
    clock: np.ndarray, made: np.ndarray, control40: np.ndarray, increment: np.ndarray
) -> np.ndarray:
    """Seconds per remaining move before the next control (HORIZON moves when there is none ahead)."""
    to_go = np.where(control40 & (made < CONTROL_AT), CONTROL_AT - made, HORIZON)
    return clock / to_go + increment


def trouble(seconds_per_move: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.log(TROUBLE / np.maximum(seconds_per_move, 1.0)))


def clock_columns(
    ply: np.ndarray,
    clock_white: np.ndarray,
    clock_black: np.ndarray,
    control40: np.ndarray,
    increment: np.ndarray,
) -> pm.Cols:
    ply = np.asarray(ply, dtype=float)
    control40 = np.asarray(control40, dtype=bool)
    increment = np.asarray(increment, dtype=float)
    pw = per_move(
        np.asarray(clock_white, float), moves_made(ply.astype(int), True), control40, increment
    )
    pb = per_move(
        np.asarray(clock_black, float), moves_made(ply.astype(int), False), control40, increment
    )
    return {
        "tt_white": trouble(pw),
        "tt_black": trouble(pb),
        "lt_diff": np.clip(np.log(np.maximum(pw, 1.0) / np.maximum(pb, 1.0)), -3.0, 3.0),
    }


CLOCK_FEATURES = {
    "tt_diff": lambda c: c["tt_black"] - c["tt_white"],
    "lt_diff": lambda c: c["lt_diff"],
    "tt_sum": lambda c: c["tt_white"] + c["tt_black"],
    "tt_sum*|ev|": lambda c: (c["tt_white"] + c["tt_black"]) * np.abs(c["ev"]),
    "tt_diff*avg": lambda c: (c["tt_black"] - c["tt_white"]) * c["avg"],
    "tt_sum*avg": lambda c: (c["tt_white"] + c["tt_black"]) * c["avg"],
}
pm.register_features(CLOCK_FEATURES)

BASE = pm.SPECS["fading"]
SPECS = {
    "base": BASE,
    "clock_edge": pm.Spec("clock_edge", (*BASE.eta, "tt_diff", "lt_diff"), BASE.log_c),
    "clock_draw": pm.Spec("clock_draw", (*BASE.eta, "tt_diff", "lt_diff"), (*BASE.log_c, "tt_sum")),
    "clock_full": pm.Spec(
        "clock_full",
        (*BASE.eta, "tt_diff", "lt_diff", "tt_diff*avg"),
        (*BASE.log_c, "tt_sum", "tt_sum*|ev|", "tt_sum*avg"),
    ),
}
LABEL = {
    "base": "Eval + rating (position model)",
    "clock_edge": "+ who is shorter of time (edge)",
    "clock_draw": "+ time trouble makes results more decisive (draw band)",
    "clock_full": "+ time trouble × |eval|, × avg rating",
}


# --------------------------------------------------------------------------- #
# Live use (World Championship time control)
# --------------------------------------------------------------------------- #
WCC_INCREMENT_FROM = 41  # 120 min / 40 moves, then 30 min; 30 s increment only from move 41
WCC_INCREMENT = 30.0
TROUBLE_CAP = float(
    np.log(TROUBLE / 30.0)
)  # cap at 30 s/move: below that the fit is miscalibrated (report 13)


def wcc_increment(ply: int) -> float:
    """Increment in force for the moves still to come, after `ply` plies (both sides past move 40)."""
    return WCC_INCREMENT if ply >= 2 * (WCC_INCREMENT_FROM - 1) else 0.0


def clock_probs(
    params: dict,
    cp: float,
    ply: int,
    white_elo: float,
    black_elo: float,
    clock_white: float,
    clock_black: float,
) -> tuple[float, float, float]:
    """P(White win, draw, Black win) from a saved clock model, World Championship time control.

    Clocks are each side's time after its latest move. Time trouble is capped at TROUBLE_CAP.
    """
    cols = live_columns(cp, ply, white_elo, black_elo, clock_white, clock_black)
    return predict_one(params, cols)


def live_columns(
    cp: float,
    ply: int,
    white_elo: float,
    black_elo: float,
    clock_white: float,
    clock_black: float,
) -> pm.Cols:
    """Base and clock columns for one position at the World Championship time control (live use)."""
    cols = pm.base_columns(
        np.array([cp]), np.array([ply]), np.array([white_elo]), np.array([black_elo])
    ) | clock_columns(
        np.array([ply]),
        np.array([clock_white]),
        np.array([clock_black]),
        np.array([True]),
        np.array([wcc_increment(ply)]),
    )
    cols["tt_white"] = np.minimum(cols["tt_white"], TROUBLE_CAP)
    cols["tt_black"] = np.minimum(cols["tt_black"], TROUBLE_CAP)
    return cols


def predict_one(params: dict, cols: pm.Cols) -> tuple[float, float, float]:
    """P(White win, draw, Black win) for one position from saved parameters (see pm.save)."""
    spec = pm.Spec(params["name"], tuple(params["eta"]), tuple(params["log_c"]))
    p = pm.predict(spec, np.array(params["coef"]), cols)[0]
    return float(p[0]), float(p[1]), float(p[2])


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_games() -> pl.DataFrame:
    games = pl.read_parquet(BROADCAST_GAMES)
    evals = pl.read_parquet(list(ENGINE_DIR.glob("evals-*.parquet")))
    return games.join(evals, on="game_id")


def positions(games: pl.DataFrame) -> pl.DataFrame:
    """One row per evaluated position with both sides' latest clocks.

    evals[k] is the position after ply START_PLY + k; clocks[i] is the mover's clock after ply i + 1.
    """
    start = engine.START_PLY
    rows = games.select(
        "game_id",
        "year",
        "score",
        "white_elo",
        "black_elo",
        "evals",
        "clocks",
        pl.col("control40").fill_null(True),
        "increment",
    ).with_columns(pl.int_ranges(start, start + pl.col("evals").list.len()).alias("ply"))
    rows = rows.explode("evals", "ply").rename({"evals": "cp"})
    # Latest clock of each side after `ply` plies: White moved last at an odd ply, Black at an even one.
    last_white = pl.when(pl.col("ply") % 2 == 1).then(pl.col("ply")).otherwise(pl.col("ply") - 1)
    last_black = pl.when(pl.col("ply") % 2 == 0).then(pl.col("ply")).otherwise(pl.col("ply") - 1)
    return (
        rows.with_columns(
            pl.col("clocks").list.get(last_white - 1).alias("clock_white"),
            pl.col("clocks").list.get(last_black - 1).alias("clock_black"),
        )
        .drop("clocks")
        .rename({"white_elo": "white_standard", "black_elo": "black_standard"})
    )


def cols_of(df: pl.DataFrame) -> pm.Cols:
    return pm.cols_of(df) | clock_columns(
        df["ply"].to_numpy(),
        df["clock_white"].to_numpy(),
        df["clock_black"].to_numpy(),
        df["control40"].to_numpy(),
        df["increment"].to_numpy(),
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


def trouble_table(test: pl.DataFrame, cols: pm.Cols, probs: dict[str, np.ndarray]) -> pl.DataFrame:
    """Test positions with |eval| < 1 by time trouble of the side to move's opponent / either side."""
    y = test["score"].to_numpy()
    level = np.abs(cols["ev"]) < 1.0
    tt = np.maximum(cols["tt_white"], cols["tt_black"])
    bands = [
        (0.0, 1e-9, "none (≥ 2 min/move)"),
        (1e-9, 0.7, "1–2 min/move"),
        (0.7, 1.4, "30–60 s/move"),
        (1.4, 99.0, "< 30 s/move"),
    ]
    rows = []
    for lo, hi, label in bands:
        m = level & (tt >= lo) & (tt < hi)
        if not m.any():
            continue
        rows.append(
            {
                "worst clock (|eval| < 1)": label,
                "positions": int(m.sum()),
                "actual_draw": round(float((y[m] == 0.5).mean()), 3),
                "base_pred_draw": round(float(probs["base"][m, 1].mean()), 3),
                "clock_pred_draw": round(float(probs["clock_draw"][m, 1].mean()), 3),
            }
        )
    return pl.DataFrame(rows)


def report() -> None:
    configure_tables()
    pos = positions(load_games()).drop_nulls(["cp", "clock_white", "clock_black"])
    train, test = pos.filter(pl.col("year") <= TRAIN_TO), pos.filter(pl.col("year") >= TEST_FROM)
    tr, te = cols_of(train), cols_of(test)
    y_tr = pm.outcome_index(train["score"].to_numpy())
    params, probs = {}, {}
    for name, spec in SPECS.items():
        params[name] = pm.fit(spec, tr, y_tr)
        probs[name] = pm.predict(spec, params[name], te)
        print(f"  fitted {name}", file=sys.stderr)
    pm.save(SPECS["clock_draw"], params["clock_draw"], PARAMS_OUT)

    n_tr, n_te = train["game_id"].n_unique(), test["game_id"].n_unique()
    print("# Clock-aware in-game model\n")
    print(
        f"Lichess broadcast database (CC BY-SA 4.0): elite classical games (both FIDE ≥ 2500) with a clock on "
        f"every move, Stockfish {engine.NODES:,} nodes from move {engine.START_PLY // 2 + 1}. "
        f"Train: {n_tr:,} games / {train.height:,} positions (to {TRAIN_TO}). "
        f"Test: {n_te:,} games / {test.height:,} positions ({TEST_FROM}). Scores averaged per game, "
        "95% intervals over games. Improvements in log loss × 1000 (positive = better).\n"
    )
    print(
        f"Time trouble = log({TROUBLE:g} s ÷ seconds per remaining move), 0 when a side has ≥ {TROUBLE:g} s "
        f"a move; moves to go count to move {CONTROL_AT} when the event has a move-40 control, else "
        f"{HORIZON:g}.\n"
    )
    ply = test["ply"].to_numpy()
    print("## 1. All test positions\n")
    print(scores(test, probs, "base", np.ones(len(ply), bool)))
    print("\n## 2. Moves 30–40 (the run-up to the time control)\n")
    print(scores(test, probs, "base", (ply >= 59) & (ply <= 80)))
    print("\n## 3. Draw rate in level positions by the worse clock\n")
    print(trouble_table(test, te, probs))
    print("\n## 4. Coefficients\n")
    for name in ("clock_draw", "clock_full"):
        print(f"{name}:\n")
        print(pm.coef_table(SPECS[name], params[name]))
        print()
    print(f"Saved clock_draw to {PARAMS_OUT}.", file=sys.stderr)


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "engine":
        engine.run(
            pl.read_parquet(BROADCAST_GAMES).select("game_id", "movetext"),
            workers=WORKERS,
            directory=ENGINE_DIR,
        )
    elif cmd == "report":
        report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
