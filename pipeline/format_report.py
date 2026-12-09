"""
Summarise the Step 3 time-format classification.

Usage:
  uv run python -m pipeline.format_report > reports/02_format_classification.md
"""

from __future__ import annotations

import polars as pl

from pipeline.audit import ELITE_ELO, FROM_YEAR, GUKESH, SINDAROV, configure_tables
from pipeline.classify_format import GAMES, OUT, classify, evaluate, load_labels, monthly_ratings
from pipeline.pgn_to_parquet import load
from pipeline.time_control import parse_time_control

FORMATS = ("classical", "rapid", "blitz", "exclude", "unknown")


def mix(lf: pl.LazyFrame, by: str) -> pl.DataFrame:
    return (
        lf.group_by(by)
        .agg(pl.len().alias("games"))
        .with_columns((pl.col("games") / pl.col("games").sum() * 100).round(1).alias("pct"))
        .sort("games", descending=True)
        .collect()
    )


def by_format(lf: pl.LazyFrame, by: str) -> pl.DataFrame:
    return (
        lf.group_by(by)
        .agg(pl.len().alias("games"), *[(pl.col("format") == f).sum().alias(f) for f in FORMATS])
        .sort(by)
        .collect()
    )


def finalists(lf: pl.LazyFrame) -> pl.LazyFrame:
    names = r"(?i)gukesh|sindarov, javokhir"
    return lf.filter(
        pl.col("WhiteFideId").is_in([GUKESH, SINDAROV])
        | pl.col("BlackFideId").is_in([GUKESH, SINDAROV])
        | pl.col("White").str.contains(names)
        | pl.col("Black").str.contains(names)
    ).with_columns(
        pl.when(
            pl.col("White").str.contains("(?i)gukesh") | pl.col("Black").str.contains("(?i)gukesh")
        )
        .then(pl.lit("Gukesh"))
        .otherwise(pl.lit("Sindarov"))
        .alias("finalist")
    )


def main() -> None:
    configure_tables()
    g = pl.scan_parquet(OUT)
    recent = g.filter(pl.col("year") >= FROM_YEAR)
    elite = recent.filter(pl.col("avg_elo") >= ELITE_ELO)

    print("# Step 3: time-format classification\n")
    print(
        f"Output: `{OUT}` (columns `format`, `tc_source`). See `pipeline/classify_format.py` for the rules."
    )

    print(f"\n## Rule precision ({FROM_YEAR}+)\n")
    print(
        "Rules 4-6 run with the TimeControl tag hidden, scored against the tag on games that have one.\n"
    )
    hidden = classify(load(GAMES), load_labels(), monthly_ratings(), use_tag=False)
    hidden = hidden.filter(pl.col("year") >= FROM_YEAR).with_columns(
        pl.col("TimeControl")
        .map_elements(parse_time_control, return_dtype=pl.Utf8, skip_nulls=False)
        .replace("unknown", None)
        .alias("tag_format")
    )
    print(evaluate(hidden))

    for title, lf in [
        (f"All games, {FROM_YEAR}+", recent),
        (f"Elite (avg Elo ≥ {ELITE_ELO}), {FROM_YEAR}+", elite),
    ]:
        print(f"\n## {title}: format\n")
        print(mix(lf, "format"))
        print(f"\n## {title}: which rule decided\n")
        print(mix(lf, "tc_source"))

    print("\n## Elite games by year and format\n")
    print(by_format(elite, "year"))

    fin = finalists(recent)
    print(f"\n## Finalists, {FROM_YEAR}+\n")
    print(by_format(fin, "finalist"))
    print("\n## Finalists: unknown games by event\n")
    print(
        fin.filter(pl.col("format") == "unknown")
        .group_by("finalist", "event_key")
        .agg(pl.len().alias("games"), pl.col("games_per_day").median().alias("median_gpd"))
        .sort("games", descending=True)
        .head(25)
        .collect()
    )

    print("\n## Largest elite events still unknown\n")
    print(
        elite.filter(pl.col("format") == "unknown")
        .group_by("event_key")
        .agg(
            pl.len().alias("games"),
            pl.col("games_per_day").median().alias("median_gpd"),
            pl.col("rounds_on_date").max().alias("max_rounds_on_date"),
            pl.col("Source").first().alias("source"),
        )
        .sort("games", descending=True)
        .head(25)
        .collect()
    )


if __name__ == "__main__":
    main()
