"""
Alternative per-game classical models, compared with the ordered logit.

Multinomial logit: separate linear scores for White win and Black win (draw is the
reference class), so rating gap, colour and features can move wins and losses
independently. Fitted exactly by Newton's method with a small ridge penalty.

LightGBM: gradient-boosted trees, multiclass. Two feature sets: the compact
model's features, and each player's raw values (ratings, age, draw tendency,
idle months, form) so the trees can find interactions themselves. Hyperparameters
and number of trees are chosen on a time-based validation year.

All models use the same training years and recency weights, and are scored on
the same unseen games.

Usage:
  uv run python -m models.wcc_match.alternatives > reports/08_model_comparison.md
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import polars as pl

from features.feature_tests import improvement
from features.outcome_model import brier, fit_ordered_logit, game_log_loss, log_loss, ordered_logit
from models.wcc_match.game_model import (
    DRAW,
    EDGE,
    GUKESH,
    HALF_LIFE,
    SINDAROV,
    classical_games,
    classical_row,
    fast_games,
    finalist_inputs,
    fit_classical,
    fit_fast,
    recency_weights,
)
from models.wcc_match.report import FAST_MIN, MATCH_MONTH, fast_pairing, flip, to_game
from models.wcc_match.simulate import Pairing, match
from pipeline.audit import configure_tables

TEST_FROM, VALID_YEAR = 2025, 2024
COMPACT = ["fide_diff", "fide_avg", *EDGE, *DRAW]
PLAYER = ["standard", "rapid", "blitz", "age", "draw_24m", "idle_months", "form_12m"]
RICH = [f"{side}_{x}" for side in ("white", "black") for x in PLAYER]
SEED = 2026
GRID = [
    {"num_leaves": leaves, "min_data_in_leaf": min_leaf}
    for leaves in (4, 8, 16)
    for min_leaf in (100, 300)
]
PROBS = ["p_white", "p_draw", "p_black"]

Predictor = Callable[[pl.DataFrame], pl.DataFrame]


def outcome_class(df: pl.DataFrame) -> np.ndarray:
    """0 = Black wins, 1 = draw, 2 = White wins."""
    return (df["score"] * 2).cast(pl.Int64).to_numpy()


def with_probs(df: pl.DataFrame, p: np.ndarray) -> pl.DataFrame:
    """Attach (n, 3) class probabilities [black, draw, white] as p_white / p_draw / p_black."""
    return df.with_columns(
        pl.Series("p_white", p[:, 2]), pl.Series("p_draw", p[:, 1]), pl.Series("p_black", p[:, 0])
    )


# --------------------------------------------------------------------------- #
# Multinomial logit
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Multinomial:
    """Scores for Black win and White win relative to a draw: X @ coef[:, 0] and X @ coef[:, 1]."""

    coef: np.ndarray  # (n_features + 1, 2), first row = intercept
    means: np.ndarray
    sds: np.ndarray
    columns: tuple[str, ...]

    def design(self, df: pl.DataFrame) -> np.ndarray:
        x = df.select(
            pl.col(c).cast(pl.Float64).fill_null(float(m))
            for c, m in zip(self.columns, self.means, strict=True)
        ).to_numpy()
        return np.column_stack([np.ones(len(x)), (x - self.means) / self.sds])

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        return softmax_with_reference(self.design(df) @ self.coef)


def softmax_with_reference(scores: np.ndarray) -> np.ndarray:
    """(n, 2) scores for [black, white] vs draw (score 0) -> (n, 3) probabilities [black, draw, white]."""
    full = np.column_stack([scores[:, 0], np.zeros(len(scores)), scores[:, 1]])
    full -= full.max(axis=1, keepdims=True)
    e = np.exp(full)
    return e / e.sum(axis=1, keepdims=True)


def newton_multinomial(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    ridge: float = 1e-3,
    tol: float = 1e-10,
    max_iter: int = 50,
) -> np.ndarray:
    """Weighted multinomial logit (draw = reference) by Newton's method. x includes the intercept column."""
    k = x.shape[1]
    target = np.column_stack([(y == 0), (y == 2)]).astype(float)
    w = w / w.sum()
    beta = np.zeros(2 * k)
    penalty = np.full(2 * k, ridge)
    penalty[[0, k]] = 0.0  # no penalty on intercepts
    for _ in range(max_iter):
        p = softmax_with_reference(x @ beta.reshape(2, k).T)[:, [0, 2]]
        grad = (
            np.concatenate([x.T @ (w * (target[:, j] - p[:, j])) for j in range(2)])
            - penalty * beta
        )
        hess = np.empty((2 * k, 2 * k))
        for a in range(2):
            for b in range(2):
                cov = p[:, a] * ((a == b) - p[:, b])
                hess[a * k : (a + 1) * k, b * k : (b + 1) * k] = -(x * (w * cov)[:, None]).T @ x
        hess -= np.diag(penalty)
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.abs(step).max() < tol:
            break
    return beta.reshape(2, k).T


def fit_multinomial(
    train: pl.DataFrame, columns: Sequence[str], weight: str | None = None
) -> Multinomial:
    x = train.select(pl.col(c).cast(pl.Float64) for c in columns)
    means = x.mean().to_numpy()[0]
    sds = x.std().to_numpy()[0]
    sds[sds == 0] = 1.0
    model = Multinomial(np.zeros((len(columns) + 1, 2)), means, sds, tuple(columns))
    w = train[weight].to_numpy() if weight else np.ones(train.height)
    return Multinomial(
        newton_multinomial(model.design(train), outcome_class(train), w), means, sds, tuple(columns)
    )


# --------------------------------------------------------------------------- #
# LightGBM
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Boosted:
    booster: lgb.Booster
    columns: tuple[str, ...]

    def predict(self, df: pl.DataFrame, rounds: int | None = None) -> np.ndarray:
        return np.asarray(self.booster.predict(features(df, self.columns), num_iteration=rounds))


def features(df: pl.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """Float matrix; missing values become NaN (LightGBM routes them itself)."""
    return df.select(pl.col(c).cast(pl.Float64) for c in columns).to_numpy()


def lgb_params(extra: dict) -> dict:
    return {
        "objective": "multiclass",
        "num_class": 3,
        "learning_rate": 0.02,
        "lambda_l2": 1.0,
        "seed": SEED,
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 4,
        "verbose": -1,
        **extra,
    }


def fit_lgb(
    train: pl.DataFrame,
    columns: Sequence[str],
    extra: dict,
    rounds: int,
    weight: str | None = None,
    valid: pl.DataFrame | None = None,
) -> tuple[Boosted, int]:
    """Fit; with a validation set, stop early and return the best number of trees."""

    def dataset(df: pl.DataFrame, w: str | None) -> lgb.Dataset:
        return lgb.Dataset(
            features(df, columns),
            label=outcome_class(df),
            weight=df[w].to_numpy() if w else None,
            feature_name=list(columns),
            free_raw_data=False,
        )

    dtrain = dataset(train, weight)
    kwargs: dict = {}
    if valid is not None:
        kwargs = {
            "valid_sets": [dataset(valid, None)],
            "callbacks": [lgb.early_stopping(100, verbose=False)],
        }
    booster = lgb.train(lgb_params(extra), dtrain, num_boost_round=rounds, **kwargs)
    best = booster.best_iteration if valid is not None and booster.best_iteration > 0 else rounds
    return Boosted(booster, tuple(columns)), best


def tune_lgb(
    train: pl.DataFrame, valid: pl.DataFrame, columns: Sequence[str]
) -> tuple[dict, int, float]:
    """Pick (params, trees) by validation log loss."""
    best: tuple[dict, int, float] | None = None
    for extra in GRID:
        model, rounds = fit_lgb(train, columns, extra, 3000, "weight", valid)
        loss = log_loss(with_probs(valid, model.predict(valid, rounds)))
        if best is None or loss < best[2]:
            best = (extra, rounds, loss)
    assert best is not None
    return best


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #
def fitters() -> dict[str, Callable[[pl.DataFrame, pl.DataFrame | None], Predictor]]:
    """name -> fit(train, valid) -> predict(df) returning df with p_white / p_draw / p_black."""

    def ordered_fide(train: pl.DataFrame, _: pl.DataFrame | None) -> Predictor:
        params = fit_ordered_logit(train, "fide_diff", "fide_avg", weight="weight")
        return lambda df: df.with_columns(ordered_logit(params, "fide_diff", "fide_avg"))

    def ordered_compact(train: pl.DataFrame, _: pl.DataFrame | None) -> Predictor:
        model = fit_classical(train, weight="weight")
        return model.probs

    def multinomial(train: pl.DataFrame, _: pl.DataFrame | None) -> Predictor:
        model = fit_multinomial(train, COMPACT, "weight")
        return lambda df: with_probs(df, model.predict(df))

    def boosted(columns: list[str]) -> Callable[[pl.DataFrame, pl.DataFrame | None], Predictor]:
        def fit(train: pl.DataFrame, valid: pl.DataFrame | None) -> Predictor:
            inner = recency_weights(train.filter(pl.col("year") < VALID_YEAR), HALF_LIFE)
            hold = valid if valid is not None else train.filter(pl.col("year") == VALID_YEAR)
            extra, rounds, _ = tune_lgb(inner, hold, columns)
            model, _ = fit_lgb(train, columns, extra, rounds, "weight")
            print(f"    lightgbm {extra} trees={rounds}", file=sys.stderr)
            return lambda df: with_probs(df, model.predict(df))

        return fit

    return {
        "Ordered logit, FIDE only": ordered_fide,
        "Ordered logit, compact (current)": ordered_compact,
        "Multinomial logit, compact": multinomial,
        "LightGBM, compact features": boosted(COMPACT),
        "LightGBM, raw player features": boosted(RICH),
    }


def finalist_frame(inputs: dict[str, dict[str, float]]) -> pl.DataFrame:
    """Two rows: Gukesh White v Sindarov, then Sindarov White v Gukesh."""
    rows = []
    for white, black in ((GUKESH, SINDAROV), (SINDAROV, GUKESH)):
        w, b = inputs[white], inputs[black]
        rows.append(
            {
                **classical_row(w, b),
                **{f"white_{x}": w[x] for x in PLAYER},
                **{f"black_{x}": b[x] for x in PLAYER},
            }
        )
    return pl.DataFrame(rows)


def main() -> None:
    configure_tables()
    games = classical_games()
    train = recency_weights(games.filter(pl.col("year") < TEST_FROM), HALF_LIFE)
    test = games.filter(pl.col("year") >= TEST_FROM)
    everything = recency_weights(games, HALF_LIFE)
    inputs = finalist_inputs(MATCH_MONTH)
    finalists = finalist_frame(inputs)
    g, s = inputs[GUKESH], inputs[SINDAROV]
    rapid = fast_pairing(fit_fast(fast_games("rapid", FAST_MIN)), g, s, "rapid")
    blitz = fast_pairing(fit_fast(fast_games("blitz", FAST_MIN)), g, s, "blitz")

    losses, rows, match_rows = {}, [], []
    for name, fit in fitters().items():
        print(f"  {name}", file=sys.stderr)
        predict = fit(train, None)
        p = predict(test)
        losses[name] = p.select(game_log_loss()).to_series()
        rows.append(
            {
                "model": name,
                "log_loss": round(log_loss(p), 4),
                "brier": round(brier(p), 4),
                "pred_draw": round(float(p["p_draw"].mean()), 3),
                "actual_draw": round(float((p["score"] == 0.5).mean()), 3),
                "pred_white_score": round(float((p["p_white"] + 0.5 * p["p_draw"]).mean()), 3),
                "actual_white_score": round(float(p["score"].mean()), 3),
            }
        )
        final = fit(everything, None)
        fp = final(finalists).select(PROBS).rows(named=True)
        pair = Pairing(white=to_game(fp[0]), black=flip(to_game(fp[1])))
        res = match(pair, rapid, blitz)
        match_rows.append(
            {
                "model": name,
                "gukesh_white_wdl": f"{pair.white.win:.3f} / {pair.white.draw:.3f} / {pair.white.loss:.3f}",
                "gukesh_black_wdl": f"{pair.black.win:.3f} / {pair.black.draw:.3f} / {pair.black.loss:.3f}",
                "p_7_7": round(res["tied_after_classical"], 3),
                "gukesh_wins": round(res["a_wins"], 4),
            }
        )

    ref = losses["Ordered logit, compact (current)"]
    table = pl.DataFrame(rows).with_columns(
        pl.Series(
            "vs_current_x1000",
            [
                "—"
                if name == "Ordered logit, compact (current)"
                else "{improvement:.1f} ({ci_low:.1f} to {ci_high:.1f})".format(
                    **{k: x * 1000 for k, x in improvement(ref, loss).items()}
                )
                for name, loss in losses.items()
            ],
        )
    )

    print("# Per-game model comparison: ordered logit vs multinomial logit vs LightGBM\n")
    print(
        f"Elite classical games (both FIDE ≥ 2600). Train 2021–{TEST_FROM - 1} with recency weights "
        f"({HALF_LIFE:g}-year half-life); test on {test.height} games from {TEST_FROM}+. "
        f"LightGBM hyperparameters and tree count chosen on {VALID_YEAR} (trained on 2021–{VALID_YEAR - 1}), "
        "then refitted on the full training years.\n"
    )
    print(
        f"Compact features: {', '.join(COMPACT)}. Raw player features: {', '.join(PLAYER)} for each side.\n"
    )
    print("## 1. Unseen games\n")
    print(
        "Comparison column: log-loss improvement over the current ordered logit, x1000, paired 95% interval "
        "(positive = better).\n"
    )
    print(table)

    mn = fit_multinomial(everything, COMPACT, "weight")
    print("\n## 2. Multinomial coefficients (fitted on 2021–2026, per SD of each feature)\n")
    print(
        "Scores are log-odds against a draw. If the ordered logit's structure holds, each feature's "
        "White-win and Black-win coefficients are roughly equal and opposite (strength) or equal (drawishness).\n"
    )
    print(
        pl.DataFrame(
            {
                "feature": ["intercept", *COMPACT],
                "white_win_vs_draw": np.round(mn.coef[:, 1], 3),
                "black_win_vs_draw": np.round(mn.coef[:, 0], 3),
            }
        )
    )

    print(
        "\n## 3. Match probability per model (refitted on 2021–2026; same rapid/blitz tie-break models)\n"
    )
    print("W / D / L from Gukesh's side.\n")
    print(pl.DataFrame(match_rows))


if __name__ == "__main__":
    main()
