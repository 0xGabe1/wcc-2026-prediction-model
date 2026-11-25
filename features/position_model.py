"""
In-game position model: P(White win / draw / Black win) from the engine eval, the move number and the ratings.

Data: the engine pilot's games (features/engine_pilot.py): Stockfish evals (White's view, NODES nodes per
position) of every position from ply START_PLY on, joined to the pre-game FIDE ratings and the result.
One row per position. Train on 2024-2025 games, test on 2026 games (time split).

All models are ordered logits (as features/outcome_model.py): White's edge eta = X_eta @ b, draw band
half-width c = exp(X_c @ k), P(White) = sigmoid(eta - c), P(Black) = sigmoid(-c - eta).

Notation per position: ev = eval in pawns (clipped to +-CLIP_PAWNS), m = (ply - START_PLY) / 40 (game phase),
diff = (White - Black FIDE) / 100, avg = (mean FIDE - 2650) / 100.

Every eval model has the same eval shape (fitted on the data, not assumed):
  eta   ~ ev, sev = sign(ev) * sqrt|ev|, ev*m   (small edges matter proportionally more than large ones)
  log c ~ m, |ev|, |ev|*m                       (draw band narrows in unbalanced positions)
A linear eval with a fixed draw band under-predicts draws in level positions and over-predicts them
in slightly unbalanced ones (see reports/12_position_model.md).

Models compared (the question: are eval and rating independent evidence?):
  pregame       rating only, no eval (the pre-game model, refitted on the training games)
  eval          eval only
  naive         pregame eta + eval eta added as independent evidence (no refit)
  additive      eval + a constant rating term, fitted jointly:    eta + diff,  log c + avg
  fading        additive + diff*m (the rating edge fades as the eval absorbs it)   <- saved for live use
  interaction   fading + ev*avg   (stronger players convert advantages more reliably)
                       + |ev|*diff (the rating edge matters more in unbalanced positions)

Live use: evaluate positions with the same engine and node budget (features.engine.NODES) so the evals
have the same scale as the training data.

Usage:
  uv run python -m features.position_model > reports/12_position_model.md
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from features.engine import ENGINE_DIR, NODES, START_PLY
from features.player_features import OUT as GAME_FEATURES
from pipeline.audit import configure_tables

CLIP_PAWNS = 10.0
PHASE_PLIES = 40.0
AVG_CENTRE = 2650.0
TRAIN_TO, TEST_FROM = 2025, 2026
PARAMS_OUT = Path("data/processed/position_model.json")
EPS = 1e-12

# Feature definitions: name -> function of the base columns (ev, m, diff, avg), all numpy arrays.
Cols = dict[str, np.ndarray]
FEATURES: dict[str, Callable[[Cols], np.ndarray]] = {
    "const": lambda c: np.ones_like(c["ev"]),
    "ev": lambda c: c["ev"],
    "ev*m": lambda c: c["ev"] * c["m"],
    "diff": lambda c: c["diff"],
    "diff*m": lambda c: c["diff"] * c["m"],
    "ev*avg": lambda c: c["ev"] * c["avg"],
    "|ev|*diff": lambda c: np.abs(c["ev"]) * c["diff"],
    "m": lambda c: c["m"],
    "avg": lambda c: c["avg"],
    "sev": lambda c: np.sign(c["ev"]) * np.sqrt(np.abs(c["ev"])),
    "|ev|": lambda c: np.abs(c["ev"]),
    "|ev|*m": lambda c: np.abs(c["ev"]) * c["m"],
}


@dataclass(frozen=True)
class Spec:
    name: str
    eta: tuple[str, ...]
    log_c: tuple[str, ...]


EV_ETA = ("const", "ev", "sev", "ev*m")
EV_C = ("const", "m", "|ev|", "|ev|*m")
SPECS = {
    "pregame": Spec("pregame", ("const", "diff"), ("const", "avg")),
    "eval": Spec("eval", EV_ETA, EV_C),
    "additive": Spec("additive", (*EV_ETA, "diff"), (*EV_C, "avg")),
    "fading": Spec("fading", (*EV_ETA, "diff", "diff*m"), (*EV_C, "avg")),
    "interaction": Spec(
        "interaction", (*EV_ETA, "diff", "diff*m", "ev*avg", "|ev|*diff"), (*EV_C, "avg")
    ),
}
LIVE = "fading"


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def base_columns(
    cp: np.ndarray, ply: np.ndarray, white_elo: np.ndarray, black_elo: np.ndarray
) -> Cols:
    """The four base inputs from raw values (cp from White's view, ply = plies played)."""
    cp, ply = np.asarray(cp, dtype=float), np.asarray(ply, dtype=float)
    white_elo, black_elo = np.asarray(white_elo, dtype=float), np.asarray(black_elo, dtype=float)
    return {
        "ev": np.clip(cp / 100.0, -CLIP_PAWNS, CLIP_PAWNS),
        "m": np.maximum(ply - START_PLY, 0.0) / PHASE_PLIES,
        "diff": (white_elo - black_elo) / 100.0,
        "avg": ((white_elo + black_elo) / 2.0 - AVG_CENTRE) / 100.0,
    }


def register_features(extra: dict[str, Callable[[Cols], np.ndarray]]) -> None:
    """Add features (e.g. clock terms) that other models' specs can name; existing names can't be replaced."""
    clash = set(extra) & set(FEATURES)
    if clash:
        raise ValueError(f"feature names already defined: {sorted(clash)}")
    FEATURES.update(extra)


def design(cols: Cols, names: Sequence[str]) -> np.ndarray:
    return np.column_stack([FEATURES[n](cols) for n in names])


# --------------------------------------------------------------------------- #
# Ordered logit (numpy, analytic gradient, BFGS)
# --------------------------------------------------------------------------- #
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def probs(eta: np.ndarray, log_c: np.ndarray) -> np.ndarray:
    """(n, 3) array of P(White win), P(draw), P(Black win)."""
    c = np.exp(log_c)
    pw, pb = _sigmoid(eta - c), _sigmoid(-c - eta)
    return np.column_stack([pw, np.clip(1.0 - pw - pb, EPS, 1.0), pb])


def outcome_index(score: np.ndarray) -> np.ndarray:
    """0 = White win, 1 = draw, 2 = Black win."""
    return np.where(score == 1.0, 0, np.where(score == 0.0, 2, 1))


def nll_and_grad(
    params: np.ndarray,
    x_eta: np.ndarray,
    x_c: np.ndarray,
    y: np.ndarray,
    offset: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Mean negative log-likelihood and its gradient. y = outcome_index; offset is added to eta."""
    k = x_eta.shape[1]
    eta = x_eta @ params[:k] + (0.0 if offset is None else offset)
    log_c = x_c @ params[k:]
    c = np.exp(log_c)
    pw, pb = _sigmoid(eta - c), _sigmoid(-c - eta)
    pd = np.clip(1.0 - pw - pb, EPS, 1.0)
    win, draw, loss = y == 0, y == 1, y == 2
    nll = -(
        np.log(np.clip(pw[win], EPS, 1)).sum()
        + np.log(pd[draw]).sum()
        + np.log(np.clip(pb[loss], EPS, 1)).sum()
    )
    d_eta, d_c = np.zeros_like(eta), np.zeros_like(eta)
    d_eta[win], d_c[win] = -(1 - pw[win]), 1 - pw[win]
    d_eta[loss], d_c[loss] = 1 - pb[loss], 1 - pb[loss]
    gw, gb = pw[draw] * (1 - pw[draw]), pb[draw] * (1 - pb[draw])
    d_eta[draw], d_c[draw] = (gw - gb) / pd[draw], -(gw + gb) / pd[draw]
    d_log_c = d_c * c
    n = len(y)
    return float(nll / n), np.concatenate([x_eta.T @ d_eta, x_c.T @ d_log_c]) / n


def bfgs(
    f: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x0: np.ndarray,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> np.ndarray:
    """Minimise f (returns value and gradient) with BFGS and a backtracking (Armijo) line search."""
    x = np.asarray(x0, dtype=float)
    fx, g = f(x)
    h = np.eye(len(x))
    for _ in range(max_iter):
        if np.max(np.abs(g)) < tol:
            break
        p = -h @ g
        if g @ p >= 0:  # not a descent direction: reset
            h, p = np.eye(len(x)), -g
        t = 1.0
        while True:
            fn, gn = f(x + t * p)
            if fn <= fx + 1e-4 * t * (g @ p) or t < 1e-12:
                break
            t *= 0.5
        s, yv = t * p, gn - g
        x, fx, g = x + s, fn, gn
        sy = s @ yv
        if sy > 1e-12:
            rho = 1.0 / sy
            i = np.eye(len(x))
            h = (i - rho * np.outer(s, yv)) @ h @ (i - rho * np.outer(yv, s)) + rho * np.outer(s, s)
    return x


def fit(spec: Spec, cols: Cols, y: np.ndarray, offset: np.ndarray | None = None) -> np.ndarray:
    x_eta, x_c = design(cols, spec.eta), design(cols, spec.log_c)
    x0 = np.zeros(len(spec.eta) + len(spec.log_c))
    x0[len(spec.eta)] = math.log(0.5)
    return bfgs(lambda p: nll_and_grad(p, x_eta, x_c, y, offset), x0)


def latent(spec: Spec, params: np.ndarray, cols: Cols) -> tuple[np.ndarray, np.ndarray]:
    k = len(spec.eta)
    return design(cols, spec.eta) @ params[:k], design(cols, spec.log_c) @ params[k:]


def predict(spec: Spec, params: np.ndarray, cols: Cols) -> np.ndarray:
    return probs(*latent(spec, params, cols))


def position_probs(
    params: dict, cp: float, ply: int, white_elo: float, black_elo: float
) -> tuple[float, float, float]:
    """P(White win, draw, Black win) for one position, from a saved model (see save / load)."""
    spec = Spec(params["name"], tuple(params["eta"]), tuple(params["log_c"]))
    cols = base_columns(
        np.array([cp]), np.array([ply]), np.array([white_elo]), np.array([black_elo])
    )
    p = predict(spec, np.array(params["coef"]), cols)[0]
    return float(p[0]), float(p[1]), float(p[2])


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def positions(games: pl.DataFrame) -> pl.DataFrame:
    """One row per analysed position. games needs game_id, year, score, white_standard, black_standard, evals.

    evals[k] is the position after ply START_PLY + k (White's view).
    """
    return (
        games.filter(
            pl.col("white_standard").is_not_null() & pl.col("black_standard").is_not_null()
        )
        .select("game_id", "year", "score", "white_standard", "black_standard", "evals")
        .with_columns(pl.int_ranges(START_PLY, START_PLY + pl.col("evals").list.len()).alias("ply"))
        .explode("evals", "ply")
        .rename({"evals": "cp"})
        .drop_nulls("cp")
    )


def load_games() -> pl.DataFrame:
    return pl.read_parquet(ENGINE_DIR).join(pl.read_parquet(GAME_FEATURES), on="game_id")


def cols_of(df: pl.DataFrame) -> Cols:
    return base_columns(
        df["cp"].to_numpy(),
        df["ply"].to_numpy(),
        df["white_standard"].to_numpy(),
        df["black_standard"].to_numpy(),
    )


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def position_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p[np.arange(len(y)), y], EPS, 1.0))


def position_brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return ((p - onehot) ** 2).sum(axis=1)


def game_means(values: np.ndarray, game_id: np.ndarray) -> np.ndarray:
    """Mean per game (so each game counts once when comparing models; positions in a game are correlated)."""
    _, inverse, counts = np.unique(game_id, return_inverse=True, return_counts=True)
    return np.bincount(inverse, weights=values) / counts


def paired_ci(base: np.ndarray, model: np.ndarray) -> tuple[float, float, float]:
    """Mean improvement (base - model) over games with a 95% normal CI."""
    d = base - model
    mean, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    return mean, mean - 1.96 * se, mean + 1.96 * se


# --------------------------------------------------------------------------- #
# Fitting all models
# --------------------------------------------------------------------------- #
@dataclass
class Fitted:
    params: dict[str, np.ndarray]
    test_probs: dict[str, np.ndarray]


def fit_all(train: pl.DataFrame, test: pl.DataFrame) -> Fitted:
    tr, te = cols_of(train), cols_of(test)
    y_tr = outcome_index(train["score"].to_numpy())
    params: dict[str, np.ndarray] = {}
    out: dict[str, np.ndarray] = {}

    # Pre-game model: one row per game (ratings only), then applied to every position.
    games = train.unique("game_id", keep="first").sort("game_id")
    g_cols = cols_of(games)
    params["pregame"] = fit(SPECS["pregame"], g_cols, outcome_index(games["score"].to_numpy()))
    for name in ("pregame", "eval", "additive", "fading", "interaction"):
        if name != "pregame":
            params[name] = fit(SPECS[name], tr, y_tr)
        out[name] = predict(SPECS[name], params[name], te)

    # Naive: add the two models' White edges as if eval and rating were independent evidence.
    eta_pre, _ = latent(SPECS["pregame"], params["pregame"], te)
    eta_ev, log_c_ev = latent(SPECS["eval"], params["eval"], te)
    pre_white_adv = params["pregame"][0]  # counted once (the eval model has its own constant)
    out["naive"] = probs(eta_ev + eta_pre - pre_white_adv, log_c_ev)
    return Fitted(params, out)


def save(spec: Spec, coef: np.ndarray, path: Path = PARAMS_OUT) -> None:
    path.write_text(
        json.dumps(
            {
                "name": spec.name,
                "eta": list(spec.eta),
                "log_c": list(spec.log_c),
                "coef": [float(x) for x in coef],
                "nodes": NODES,
                "start_ply": START_PLY,
                "train_to": TRAIN_TO,
            },
            indent=2,
        )
    )


def load(path: Path = PARAMS_OUT) -> dict:
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
ORDER = ["pregame", "eval", "naive", "additive", "fading", "interaction"]
LABEL = {
    "pregame": "Rating only (no eval)",
    "eval": "Eval only",
    "naive": "Eval + rating as independent evidence",
    "additive": "Eval + constant rating term (fitted jointly)",
    "fading": "+ rating edge fading with the move number",
    "interaction": "+ eval × avg rating, |eval| × rating gap",
}


def comparison(
    test: pl.DataFrame, fitted: Fitted, base: str, plies: np.ndarray | None = None
) -> pl.DataFrame:
    y = outcome_index(test["score"].to_numpy())
    gid = test["game_id"].to_numpy()
    mask = np.ones(len(y), bool) if plies is None else np.isin(test["ply"].to_numpy(), plies)
    loss = {
        n: game_means(position_loss(fitted.test_probs[n][mask], y[mask]), gid[mask]) for n in ORDER
    }
    brier = {
        n: game_means(position_brier(fitted.test_probs[n][mask], y[mask]), gid[mask]) for n in ORDER
    }
    rows = []
    for n in ORDER:
        imp = paired_ci(loss[base], loss[n]) if n != base else (0.0, 0.0, 0.0)
        rows.append(
            {
                "model": LABEL[n],
                "log_loss": round(float(loss[n].mean()), 4),
                "brier": round(float(brier[n].mean()), 4),
                f"vs_{base}_x1000": "—"
                if n == base
                else "{:+.1f} ({:+.1f} to {:+.1f})".format(*(v * 1000 for v in imp)),
            }
        )
    return pl.DataFrame(rows)


def checkpoints(test: pl.DataFrame, fitted: Fitted, plies: Sequence[int]) -> pl.DataFrame:
    y = outcome_index(test["score"].to_numpy())
    ply = test["ply"].to_numpy()
    rows = []
    for p in plies:
        mask = ply == p
        row: dict[str, object] = {"move": p // 2, "games": int(mask.sum())}
        for n in ORDER:
            row[n] = round(float(position_loss(fitted.test_probs[n][mask], y[mask]).mean()), 4)
        rows.append(row)
    return pl.DataFrame(rows)


def calibration(test: pl.DataFrame, p: np.ndarray) -> pl.DataFrame:
    """Predicted vs actual White score by eval band (test positions)."""
    ev = np.clip(test["cp"].to_numpy() / 100.0, -CLIP_PAWNS, CLIP_PAWNS)
    edges = [-99, -3, -1.5, -0.75, -0.25, 0.25, 0.75, 1.5, 3, 99]
    labels = [
        "< -3",
        "-3 to -1.5",
        "-1.5 to -0.75",
        "-0.75 to -0.25",
        "-0.25 to 0.25",
        "0.25 to 0.75",
        "0.75 to 1.5",
        "1.5 to 3",
        "> 3",
    ]
    band = np.digitize(ev, edges[1:-1])
    score = test["score"].to_numpy()
    rows = []
    for b, lab in enumerate(labels):
        m = band == b
        if not m.any():
            continue
        rows.append(
            {
                "eval_pawns": lab,
                "positions": int(m.sum()),
                "pred_white_win": round(float(p[m, 0].mean()), 3),
                "actual_white_win": round(float((score[m] == 1).mean()), 3),
                "pred_draw": round(float(p[m, 1].mean()), 3),
                "actual_draw": round(float((score[m] == 0.5).mean()), 3),
            }
        )
    return pl.DataFrame(rows)


def coef_table(spec: Spec, coef: np.ndarray) -> pl.DataFrame:
    names = [f"eta: {n}" for n in spec.eta] + [f"log c: {n}" for n in spec.log_c]
    return pl.DataFrame({"term": names, "coef": [round(float(c), 4) for c in coef]})


def rating_worth(params: np.ndarray) -> pl.DataFrame:
    """Live model: White win / draw / Black win at eval 0 and +1, +100 vs 0 rating gap, by move."""
    spec = SPECS[LIVE]
    rows = []
    for move in (11, 20, 30, 40, 50):
        for cp in (0, 100):
            p0 = predict(
                spec, params, base_columns(np.array([cp]), np.array([2 * move]), [2700.0], [2700.0])
            )[0]
            p1 = predict(
                spec, params, base_columns(np.array([cp]), np.array([2 * move]), [2750.0], [2650.0])
            )[0]
            rows.append(
                {
                    "move": move,
                    "eval": f"{cp / 100:+.1f}",
                    "W/D/L equal ratings": f"{p0[0]:.2f} / {p0[1]:.2f} / {p0[2]:.2f}",
                    "W/D/L White +100": f"{p1[0]:.2f} / {p1[1]:.2f} / {p1[2]:.2f}",
                    "White score gain": round(float((p1[0] + p1[1] / 2) - (p0[0] + p0[1] / 2)), 3),
                }
            )
    return pl.DataFrame(rows)


def report() -> None:
    configure_tables()
    pos = positions(load_games())
    train, test = pos.filter(pl.col("year") <= TRAIN_TO), pos.filter(pl.col("year") >= TEST_FROM)
    fitted = fit_all(train, test)
    save(SPECS[LIVE], fitted.params[LIVE])

    n_tr, n_te = train["game_id"].n_unique(), test["game_id"].n_unique()
    print("# In-game position model: engine eval × rating\n")
    print(
        f"Stockfish evals ({NODES:,} nodes) of every position from move {START_PLY // 2 + 1} on, from the "
        f"engine pilot's games. Train: {n_tr:,} games / {train.height:,} positions (2024–{TRAIN_TO}). "
        f"Test: {n_te:,} games / {test.height:,} positions ({TEST_FROM}). Ordered-logit models "
        "(definitions in `features/position_model.py`); scores are averaged per game first, so every game "
        "counts once and the 95% intervals are over games (positions within a game are strongly correlated).\n"
    )
    print(
        "Improvement columns are in log-loss units × 1000 (positive = better than the comparison model).\n"
    )
    print("## 1. All test positions, against eval only\n")
    print(comparison(test, fitted, "eval"))
    print("\n## 2. The same, against eval + constant rating term\n")
    print(comparison(test, fitted, "additive"))
    print("\n## 3. Log loss at fixed points in the game (test games still in progress)\n")
    print(checkpoints(test, fitted, [22, 40, 60, 80, 100]))
    print("\n## 4. Coefficients (fitted on train)\n")
    print(
        "ev in pawns (White's view), sev = sign(ev)·sqrt|ev|, m = (ply − 20)/40, diff and avg in 100s of "
        "FIDE points (avg centred at 2650).\n"
    )
    print(f"Live model ({LIVE}):\n")
    print(coef_table(SPECS[LIVE], fitted.params[LIVE]))
    print("\nFull interaction model:\n")
    print(coef_table(SPECS["interaction"], fitted.params["interaction"]))
    print(
        f"\n## 5. What 100 rating points are worth as the game goes on ({LIVE} model, avg 2700)\n"
    )
    print(rating_worth(fitted.params[LIVE]))
    print(f"\n## 6. Calibration by eval band ({LIVE} model, test positions)\n")
    print(calibration(test, fitted.test_probs[LIVE]))
    print(f"\nSaved the {LIVE} model to {PARAMS_OUT}.", file=sys.stderr)


if __name__ == "__main__":
    report()
