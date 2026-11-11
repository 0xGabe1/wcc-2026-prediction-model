"""
Per-game W/D/L models for the World Championship match.

Classical: ordered logit on FIDE standard difference and average, plus the
compact feature set that survived the feature tests (reports/05_feature_tests.md):
  edge: age gap, blitz rating gap, months since last classical game
  draw: both players' draw tendency over 24 months
Fitted on elite games (both FIDE standard >= 2600), 2016 onwards.

Rapid / blitz (tie-breaks): ordered logit on the FIDE rapid / blitz difference
and average, elite games (both >= 2600 on that list), 2016 onwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import polars as pl

from features import player_features as pf
from features.feature_tests import standardise
from features.outcome_model import fit_ordered_logit, ordered_logit
from pipeline.classify_format import OUT as CLASSIFIED
from pipeline.classify_format import RATINGS

ELITE = 2600
FIRST_YEAR = 2016
EDGE = ["edge_age", "edge_blitz_diff", "edge_idle_months"]
DRAW = ["draw_draw_24m"]
GUKESH, SINDAROV = "46616543", "14205483"


@dataclass(frozen=True)
class ClassicalModel:
    params: list[float]
    means: dict[str, float]
    sds: dict[str, float]

    def standardise(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_columns(
            ((pl.col(c).fill_null(self.means[c]) - self.means[c]) / self.sds[c]).alias(c) for c in EDGE + DRAW
        )

    def probs(self, df: pl.DataFrame) -> pl.DataFrame:
        return self.standardise(df).with_columns(ordered_logit(self.params, "fide_diff", "fide_avg", EDGE, DRAW))


def classical_games(min_rating: int = ELITE) -> pl.DataFrame:
    return pl.read_parquet(pf.OUT).filter(
        (pl.col("white_standard") >= min_rating) & (pl.col("black_standard") >= min_rating)
        & (pl.col("year") >= FIRST_YEAR)
    )


def fit_classical(train: pl.DataFrame, x0: list[float] | None = None) -> ClassicalModel:
    cols = EDGE + DRAW
    means = train.select(pl.col(c).mean() for c in cols).row(0, named=True)
    sds = train.select(pl.col(c).std() for c in cols).row(0, named=True)
    std, _ = standardise(train, train.head(0), cols)
    params = fit_ordered_logit(std, "fide_diff", "fide_avg", EDGE, DRAW, x0=x0)
    return ClassicalModel(params, means, sds)


def fast_games(fmt: str, min_rating: int = ELITE) -> pl.DataFrame:
    """Rapid or blitz games with both players' FIDE rating on that list for the game's month."""
    games = (
        pl.scan_parquet(CLASSIFIED)
        .filter((pl.col("format") == fmt) & (pl.col("year") >= FIRST_YEAR) & pl.col("month").is_not_null()
                & pl.col("Result").is_in(["1-0", "0-1", "1/2-1/2"]))
        .select(
            "year",
            pl.date(pl.col("year"), pl.col("month"), 1).alias("m"),
            pl.col("WhiteFideId").cast(pl.Int64, strict=False).alias("w"),
            pl.col("BlackFideId").cast(pl.Int64, strict=False).alias("b"),
            pl.col("Result").replace_strict({"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}, return_dtype=pl.Float64)
            .alias("score"),
        )
    )
    lists = pl.scan_parquet(str(RATINGS / fmt / "*.parquet")).filter(pl.col("rating") >= min_rating).select(
        "fide_id", "month", pl.col("rating").cast(pl.Float64)
    )
    return (
        games.join(lists.rename({"rating": "wr"}), left_on=["w", "m"], right_on=["fide_id", "month"])
        .join(lists.rename({"rating": "br"}), left_on=["b", "m"], right_on=["fide_id", "month"])
        .with_columns((pl.col("wr") - pl.col("br")).alias("diff"), ((pl.col("wr") + pl.col("br")) / 2).alias("avg"))
        .unique(["w", "b", "m", "score", "diff"], keep="first")  # crude duplicate guard across sources
        .collect()
    )


def fit_fast(df: pl.DataFrame) -> list[float]:
    return fit_ordered_logit(df, "diff", "avg")


# --------------------------------------------------------------------------- #
# Finalists' inputs at the start of the match
# --------------------------------------------------------------------------- #
def player_history() -> pl.DataFrame:
    """Running per-player totals (same construction as features.player_features)."""
    g = pf.attach_fide(pf.base_games())
    g, _ = pf.attach_expected(g)
    g = g.join(pf.eco_draw_rates(g), on=["ECO", "year"], how="left")
    return pf.player_months(pf.player_rows(g))


def finalist_inputs(match_month: date) -> dict[str, dict[str, float]]:
    """Per player: FIDE standard / rapid / blitz on the match-month list, age, draw tendency, idle months."""
    period = match_month.year * 12 + match_month.month - 1
    cum = player_history()
    probe = pl.DataFrame({"white_id": [GUKESH], "black_id": [SINDAROV], "period": [period]},
                         schema_overrides={"period": pl.Int32})
    sides = pl.concat([pf.side_features(probe, cum, "white"), pf.side_features(probe, cum, "black")],
                      how="horizontal").row(0, named=True)
    lists = {
        fmt: dict(
            pl.scan_parquet(str(RATINGS / fmt / f"{match_month:%Y-%m}.parquet"))
            .filter(pl.col("fide_id").is_in([int(GUKESH), int(SINDAROV)]))
            .select(pl.col("fide_id").cast(pl.Utf8), pl.col("rating").cast(pl.Float64)).collect().iter_rows()
        )
        for fmt in ("standard", "rapid", "blitz")
    }
    births = dict(pl.read_parquet(pf.FIDE_PLAYERS).filter(pl.col("fide_id").is_in([int(GUKESH), int(SINDAROV)]))
                  .select(pl.col("fide_id").cast(pl.Utf8), "birth_year").iter_rows())
    out = {}
    for pid, side in ((GUKESH, "white"), (SINDAROV, "black")):
        out[pid] = {
            "standard": lists["standard"][pid], "rapid": lists["rapid"][pid], "blitz": lists["blitz"][pid],
            "age": float(match_month.year - births[pid]),
            "draw_24m": sides[f"{side}_draw_24m"], "idle_months": float(sides[f"{side}_idle_months"]),
            "form_12m": sides[f"{side}_form_12m"],
        }
    return out


def classical_row(white: dict[str, float], black: dict[str, float]) -> dict[str, float]:
    return {
        "fide_diff": white["standard"] - black["standard"],
        "fide_avg": (white["standard"] + black["standard"]) / 2,
        "edge_age": white["age"] - black["age"],
        "edge_blitz_diff": white["blitz"] - black["blitz"],
        "edge_idle_months": white["idle_months"] - black["idle_months"],
        "draw_draw_24m": white["draw_24m"] + black["draw_24m"],
    }


def fast_row(white: dict[str, float], black: dict[str, float], fmt: str) -> dict[str, float]:
    return {"diff": white[fmt] - black[fmt], "avg": (white[fmt] + black[fmt]) / 2}
