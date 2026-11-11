"""
Three-outcome (White win / draw / Black win) models and scoring.

Ordered logit: a latent edge for White

    eta = white_adv + beta * diff / 100

with draw band (-c, +c), where c = exp(k0 + k1 * (avg - 2700) / 100) so the draw
band can widen as the players get stronger:

    P(black win) = sigmoid(-c - eta)
    P(white win) = sigmoid(eta - c)
    P(draw)      = 1 - the other two

Parameters are fitted by maximum likelihood with a small Nelder-Mead optimiser
(no scipy dependency).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import polars as pl

PARAMS = ("white_adv", "beta", "k0", "k1")
EPS = 1e-12


def _sigmoid(x: pl.Expr) -> pl.Expr:
    return 1.0 / (1.0 + (-x).exp())


def ordered_logit(params: Sequence[float], diff: str, avg: str) -> list[pl.Expr]:
    """Expressions for p_white, p_draw, p_black."""
    white_adv, beta, k0, k1 = params
    eta = white_adv + beta * pl.col(diff) / 100.0
    c = (k0 + k1 * (pl.col(avg) - 2700.0) / 100.0).exp()
    p_black = _sigmoid(-c - eta)
    p_white = _sigmoid(eta - c)
    return [p_white.alias("p_white"), (1.0 - p_white - p_black).alias("p_draw"), p_black.alias("p_black")]


def log_loss(df: pl.DataFrame) -> float:
    """Mean negative log-likelihood. Needs score (1 / 0.5 / 0) and p_white, p_draw, p_black."""
    p = (
        pl.when(pl.col("score") == 1.0).then(pl.col("p_white"))
        .when(pl.col("score") == 0.0).then(pl.col("p_black"))
        .otherwise(pl.col("p_draw"))
    )
    return float(df.select(-(p.clip(lower_bound=EPS).log()).mean()).item())


def brier(df: pl.DataFrame) -> float:
    """Three-class Brier score (sum of squared errors over the three outcomes, averaged)."""
    w, d, b = (pl.col("score") == 1.0).cast(pl.Float64), (pl.col("score") == 0.5).cast(pl.Float64), (
        pl.col("score") == 0.0
    ).cast(pl.Float64)
    return float(df.select(
        ((pl.col("p_white") - w) ** 2 + (pl.col("p_draw") - d) ** 2 + (pl.col("p_black") - b) ** 2).mean()
    ).item())


def nelder_mead(
    f: Callable[[list[float]], float], x0: Sequence[float], step: float = 0.2, tol: float = 1e-7,
    max_iter: int = 2000,
) -> list[float]:
    """Minimise f from x0 (standard reflection / expansion / contraction / shrink)."""
    n = len(x0)
    simplex = [list(x0)] + [[x + (step if i == j else 0.0) for j, x in enumerate(x0)] for i in range(n)]
    values = [f(p) for p in simplex]
    for _ in range(max_iter):
        order = sorted(range(n + 1), key=values.__getitem__)
        simplex, values = [simplex[i] for i in order], [values[i] for i in order]
        if abs(values[-1] - values[0]) < tol:
            break
        centroid = [sum(p[j] for p in simplex[:-1]) / n for j in range(n)]

        def along(t: float, centroid: list[float] = centroid, worst: list[float] = simplex[-1]) -> list[float]:
            return [c + t * (w - c) for c, w in zip(centroid, worst, strict=True)]

        reflected = along(-1.0)
        fr = f(reflected)
        if fr < values[0]:
            expanded = along(-2.0)
            fe = f(expanded)
            simplex[-1], values[-1] = (expanded, fe) if fe < fr else (reflected, fr)
        elif fr < values[-2]:
            simplex[-1], values[-1] = reflected, fr
        else:
            contracted = along(0.5)
            fc = f(contracted)
            if fc < values[-1]:
                simplex[-1], values[-1] = contracted, fc
            else:
                best = simplex[0]
                simplex = [best] + [[b + 0.5 * (x - b) for b, x in zip(best, p, strict=True)] for p in simplex[1:]]
                values = [values[0]] + [f(p) for p in simplex[1:]]
    return simplex[min(range(n + 1), key=values.__getitem__)]


def fit_ordered_logit(train: pl.DataFrame, diff: str, avg: str) -> list[float]:
    def loss(params: list[float]) -> float:
        return log_loss(train.select("score", *ordered_logit(params, diff, avg)))

    return nelder_mead(loss, [0.1, 0.5, math.log(0.5), 0.0])


def elo_formula(draw_rate: float, diff: str) -> list[pl.Expr]:
    """FIDE's expected score split into W/D/L with a constant draw rate (the textbook baseline)."""
    e = 1.0 / (1.0 + 10.0 ** (-pl.col(diff) / 400.0))
    half = draw_rate / 2.0
    p_white = (e - half).clip(lower_bound=EPS)
    p_black = (1.0 - e - half).clip(lower_bound=EPS)
    return [p_white.alias("p_white"), (1.0 - p_white - p_black).alias("p_draw"), p_black.alias("p_black")]
