"""
COVID era check: does the post-freeze junior rating lag distort the classical model?

1. Junior over-performance vs FIDE expectation by half-year (the effect itself).
2. Model variants trained through 2024 and scored on the same elite 2025-26 games:
   2016+ (current), 2021+, 2021+ with an age x catch-up-years term, 2021+ with
   recency weights, and 2021+ with both.
3. Each variant refitted on all its data and run through the match simulator.

Usage:
  uv run python -m models.wcc_match.covid_check > reports/07_covid_era.md
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import polars as pl

from features import player_features as pf
from features.feature_tests import improvement
from features.outcome_model import brier, game_log_loss, log_loss
from models.wcc_match.game_model import (
    AGE_CATCHUP,
    CATCHUP_YEARS,
    EDGE,
    GUKESH,
    SINDAROV,
    classical_games,
    fast_games,
    finalist_inputs,
    fit_classical,
    fit_fast,
    recency_weights,
)
from models.wcc_match.report import FAST_MIN, MATCH_MONTH, classical_pairing, fast_pairing
from models.wcc_match.simulate import match
from pipeline.audit import configure_tables

TRAIN_TO, TEST_FROM = 2024, 2025
HALF_LIFE = 2.0
AGE_BANDS = [(0, 15, "15 and under"), (16, 19, "16-19"), (20, 25, "20-25"), (26, 200, "26+")]


@dataclass(frozen=True)
class Variant:
    name: str
    first_year: int
    edge: list[str]
    half_life: float | None = None


VARIANTS = [
    Variant("2016+ (current model)", 2016, EDGE),
    Variant("2021+", 2021, EDGE),
    Variant("2021+, age x catch-up years", 2021, [*EDGE, AGE_CATCHUP]),
    Variant(f"2021+, recency weighted ({HALF_LIFE:g}y half-life)", 2021, EDGE, HALF_LIFE),
    Variant("2021+, both", 2021, [*EDGE, AGE_CATCHUP], HALF_LIFE),
]


def junior_residuals(min_rating: int, from_year: int = 2018) -> pl.DataFrame:
    """Mean (actual - FIDE-expected) score per player-game, in percentage points, by half-year and age."""
    games = pl.scan_parquet(pf.OUT).filter(
        pl.col("base_p_white").is_not_null()
        & (pl.col("year") >= from_year)
        & (pl.col("white_standard") >= 2000)
        & (pl.col("black_standard") >= 2000)
    )
    expected = pl.col("base_p_white") + 0.5 * pl.col("base_p_draw")

    def side(colour: str, residual: pl.Expr) -> pl.LazyFrame:
        return games.select(
            "year",
            (pl.col("month").dt.month() <= 6).alias("h1"),
            pl.col(f"{colour}_age").alias("age"),
            pl.col(f"{colour}_standard").alias("rating"),
            residual.alias("residual"),
        )

    band = pl.lit(None, dtype=pl.Utf8)
    for lo, hi, label in reversed(AGE_BANDS):
        band = pl.when(pl.col("age").is_between(lo, hi)).then(pl.lit(label)).otherwise(band)
    rows = (
        pl.concat(
            [side("white", pl.col("score") - expected), side("black", expected - pl.col("score"))]
        )
        .filter(pl.col("age").is_not_null() & (pl.col("rating") >= min_rating))
        .with_columns(
            (
                pl.col("year").cast(pl.Utf8)
                + pl.when(pl.col("h1")).then(pl.lit(" H1")).otherwise(pl.lit(" H2"))
            ).alias("half"),
            band.alias("age_band"),
        )
        .collect()
    )
    table = rows.group_by("half", "age_band").agg(
        (pl.col("residual").mean() * 100).round(1).alias("pp")
    )
    counts = rows.group_by("half").agg((pl.len() // 2).alias("games"))
    return (
        table.pivot(on="age_band", index="half", values="pp")
        .join(counts, on="half")
        .sort("half")
        .select("half", "games", *[b[2] for b in AGE_BANDS])
    )


def train_set(v: Variant, to_year: int) -> pl.DataFrame:
    df = classical_games(first_year=v.first_year).filter(pl.col("year") <= to_year)
    return recency_weights(df, v.half_life) if v.half_life else df


def compare(test: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, list[float]]]:
    losses, rows, params = {}, [], {}
    for v in VARIANTS:
        model = fit_classical(
            train_set(v, TRAIN_TO), edge=v.edge, weight="weight" if v.half_life else None
        )
        p = model.probs(test)
        losses[v.name] = p.select(game_log_loss()).to_series()
        params[v.name] = model.params
        age = dict(zip(model.edge, model.params[4:], strict=False))
        rows.append(
            {
                "variant": v.name,
                "train_games": train_set(v, TRAIN_TO).height,
                "log_loss": round(log_loss(p), 4),
                "brier": round(brier(p), 4),
                "age_coef": round(age["edge_age"], 3),
                "age_catchup_coef": round(age.get(AGE_CATCHUP, 0.0), 3),
            }
        )
        print(f"  fitted {v.name}", file=sys.stderr)
    ref = losses["2021+"]
    out = pl.DataFrame(rows).with_columns(
        pl.Series(
            "vs_2021+_x1000",
            [
                "—"
                if name == "2021+"
                else "{improvement:.1f} ({ci_low:.1f} to {ci_high:.1f})".format(
                    **{k: x * 1000 for k, x in improvement(ref, loss).items()}
                )
                for name, loss in losses.items()
            ],
        )
    )
    return out, params


def match_probabilities() -> pl.DataFrame:
    inputs = finalist_inputs(MATCH_MONTH)
    g, s = inputs[GUKESH], inputs[SINDAROV]
    rapid = fast_pairing(fit_fast(fast_games("rapid", FAST_MIN)), g, s, "rapid")
    blitz = fast_pairing(fit_fast(fast_games("blitz", FAST_MIN)), g, s, "blitz")
    rows = []
    for v in VARIANTS:
        model = fit_classical(
            train_set(v, 2026), edge=v.edge, weight="weight" if v.half_life else None
        )
        pair = classical_pairing(model, g, s)
        res = match(pair, rapid, blitz)
        rows.append(
            {
                "variant": v.name,
                "classical_draw_rate": round((pair.white.draw + pair.black.draw) / 2, 3),
                "gukesh_expected_points": round(res["expected_classical_points_a"], 2),
                "p_7_7": round(res["tied_after_classical"], 3),
                "gukesh_wins": round(res["a_wins"], 4),
            }
        )
        print(f"  match {v.name}", file=sys.stderr)
    return pl.DataFrame(rows)


def main() -> None:
    configure_tables()
    print("# COVID era: does the post-freeze rating lag distort the model?\n")
    print(
        "FIDE-rated play largely stopped from about April to September 2020. Juniors kept improving "
        "(online), so their ratings lagged their strength when play resumed.\n"
    )

    print("## 1. Score above FIDE expectation, by age (percentage points per game)\n")
    print(
        "Positive = scores more than the rating predicts. Expectation from a model fitted on 2015 games, "
        "so compare across time rather than reading the levels.\n"
    )
    for label, rating in (("Players rated 2000+", 2000), ("Players rated 2500+", 2500)):
        print(f"### {label}\n")
        print(junior_residuals(rating))
        print()

    lo, hi = CATCHUP_YEARS
    print(f"## 2. Model variants: train through {TRAIN_TO}, test on elite {TEST_FROM}-26 games\n")
    print(
        f"Catch-up term = age gap for games in {lo}-{hi}, 0 otherwise (0 for the 2026 match). "
        "Coefficients are per standard deviation of the feature. "
        "Comparison column: log-loss improvement over plain 2021+, x1000, paired 95% interval.\n"
    )
    test = classical_games(first_year=TEST_FROM)
    print(f"Test games: {test.height}\n")
    table, _ = compare(test)
    print(table)

    print("\n## 3. Match probability per variant (refitted on all data through 2026)\n")
    print(match_probabilities())


if __name__ == "__main__":
    main()
