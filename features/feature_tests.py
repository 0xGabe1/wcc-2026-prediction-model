"""
Which candidate features improve on the FIDE-rating baseline?

For each feature: add it alone to the baseline ordered logit (FIDE diff + draw
band by average rating), fit on 2016-2023, score on 2024 onwards. Improvement =
baseline log loss minus feature-model log loss, paired game by game, with a 95%
interval (normal approximation). Features are standardised on the training years;
missing values become the training mean.

Two populations: elite (both FIDE >= 2600) and broad (both >= 2400).

Usage:
  uv run python -m features.feature_tests > reports/05_feature_tests.md
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence

import polars as pl

from features.outcome_model import fit_ordered_logit, game_log_loss, ordered_logit
from features.player_features import OUT as FEATURES
from pipeline.audit import configure_tables

TRAIN = (2016, 2023)
TEST_FROM = 2024
POPULATIONS = {"elite (both 2600+)": 2600, "broad (both 2400+)": 2400}


def load(min_rating: int) -> pl.DataFrame:
    return (
        pl.read_parquet(FEATURES)
        .filter(
            (pl.col("white_standard") >= min_rating)
            & (pl.col("black_standard") >= min_rating)
            & (pl.col("year") >= TRAIN[0])
        )
        .with_columns(pl.col("glicko_diff").alias("edge_glicko_diff"))
    )


def candidates(df: pl.DataFrame) -> tuple[list[str], list[str]]:
    edge = sorted(c for c in df.columns if c.startswith("edge_"))
    draw = sorted(c for c in df.columns if c.startswith("draw_"))
    return edge, draw


def standardise(
    train: pl.DataFrame, test: pl.DataFrame, cols: Sequence[str]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    stats = train.select(
        *[pl.col(c).mean().alias(f"{c}_m") for c in cols],
        *[pl.col(c).std().alias(f"{c}_s") for c in cols],
    ).row(0, named=True)

    def apply(df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            (
                (pl.col(c).fill_null(stats[f"{c}_m"]) - stats[f"{c}_m"]) / (stats[f"{c}_s"] or 1.0)
            ).alias(c)
            for c in cols
        )

    return apply(train), apply(test)


def per_game_loss(
    df: pl.DataFrame, params: Sequence[float], edge: Sequence[str], draw: Sequence[str]
) -> pl.Series:
    return (
        df.select("score", *ordered_logit(params, "fide_diff", "fide_avg", edge, draw))
        .select(game_log_loss())
        .to_series()
    )


def improvement(base: pl.Series, model: pl.Series) -> dict:
    d = base - model
    mean, se = d.mean(), d.std() / math.sqrt(d.len())
    return {"improvement": mean, "ci_low": mean - 1.96 * se, "ci_high": mean + 1.96 * se}


def test_population(min_rating: int) -> tuple[pl.DataFrame, list[float], int, int]:
    df = load(min_rating)
    edge, draw = candidates(df)
    train = df.filter(pl.col("year") <= TRAIN[1])
    test = df.filter(pl.col("year") >= TEST_FROM)
    train, test = standardise(train, test, edge + draw)

    base = fit_ordered_logit(train, "fide_diff", "fide_avg")
    base_loss = per_game_loss(test, base, [], [])
    rows = []
    for kind, feats in (("edge", edge), ("draw", draw)):
        for f in feats:
            e, d = ([f], []) if kind == "edge" else ([], [f])
            params = fit_ordered_logit(train, "fide_diff", "fide_avg", e, d, x0=[*base, 0.0])
            res = improvement(base_loss, per_game_loss(test, params, e, d))
            rows.append({"feature": f, "part": kind, "coef_per_sd": params[4], **res})
            print(f"    {f:28s} {res['improvement']:+.5f}", file=sys.stderr)
    table = (
        pl.DataFrame(rows)
        .with_columns(
            pl.col("coef_per_sd").round(4),
            *[
                (pl.col(c) * 1000).round(3).alias(f"{c}_x1000")
                for c in ("improvement", "ci_low", "ci_high")
            ],
            (pl.col("ci_low") > 0).alias("helps"),
        )
        .drop("improvement", "ci_low", "ci_high")
        .sort("improvement_x1000", descending=True)
    )
    return table, base, train.height, test.height


def combined(min_rating: int, edge: list[str], draw: list[str]) -> dict:
    df = load(min_rating)
    train = df.filter(pl.col("year") <= TRAIN[1])
    test = df.filter(pl.col("year") >= TEST_FROM)
    train, test = standardise(train, test, edge + draw)
    base = fit_ordered_logit(train, "fide_diff", "fide_avg")
    params = fit_ordered_logit(
        train, "fide_diff", "fide_avg", edge, draw, x0=[*base, *[0.0] * (len(edge) + len(draw))]
    )
    res = improvement(per_game_loss(test, base, [], []), per_game_loss(test, params, edge, draw))
    coefs = dict(zip(edge + draw, [round(p, 4) for p in params[4:]], strict=True))
    return {**{k: round(v * 1000, 3) for k, v in res.items()}, "coefs": coefs}


def main() -> None:
    configure_tables()
    print("# Feature tests: does each candidate improve on the FIDE-rating baseline?\n")
    print(
        f"Train {TRAIN[0]}–{TRAIN[1]}, test {TEST_FROM}+. `improvement_x1000` = baseline log loss minus "
        "feature-model log loss on the test years, ×1000 (positive = better), with a 95% interval. "
        "`coef_per_sd`: edge features shift White's edge, draw features widen (+) or narrow (−) the draw band.\n"
    )
    helpful: dict[str, tuple[list[str], list[str]]] = {}
    for name, min_rating in POPULATIONS.items():
        print(f"  {name}", file=sys.stderr)
        table, base, n_train, n_test = test_population(min_rating)
        print(f"\n## {name}: {n_train:,} train games, {n_test:,} test games\n")
        print(f"Baseline params: {[round(p, 3) for p in base]}\n")
        print(table)
        good = table.filter(pl.col("helps"))
        helpful[name] = (
            good.filter(pl.col("part") == "edge")["feature"].to_list(),
            good.filter(pl.col("part") == "draw")["feature"].to_list(),
        )

    broad_edge, broad_draw = helpful["broad (both 2400+)"]
    if broad_edge or broad_draw:
        print("\n## Combined model: every feature that helped on the broad set\n")
        print(f"Edge: {broad_edge}  \nDraw: {broad_draw}\n")
        for name, min_rating in POPULATIONS.items():
            res = combined(min_rating, broad_edge, broad_draw)
            print(
                f"- **{name}**: improvement ×1000 = {res['improvement']} "
                f"(95% {res['ci_low']} to {res['ci_high']}); coefficients {res['coefs']}"
            )


if __name__ == "__main__":
    main()
