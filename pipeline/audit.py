"""
Step 2 data audit: which signals can tell us a game's time format, and how well
are the elite players (and the two WCC finalists) covered?

Usage:
  uv run python -m pipeline.audit > reports/01_data_audit.md
  uv run python -m pipeline.audit dates > reports/01b_date_quality.md
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from pipeline.pgn_to_parquet import load
from pipeline.time_control import parse_time_control

GAMES = Path("data/processed/games")
GUKESH, SINDAROV = "46616543", "14205483"
FROM_YEAR = 2015
ELITE_ELO = 2650

KEYWORDS = {
    "rapid": r"rapid|rpd|schnell",
    "blitz": r"blitz|bullet|lightning",
    "blindfold": r"blind",
    "armageddon": r"armageddon",
    "chess960": r"960|fischer random|freestyle",
    "simul": r"simul",
    "corr": r"\bcorr|iccf|correspondence",
    "tiebreak": r"tie-?break|play-?off",
    "online": r"online|internet|lichess|chess\.com",
}


def with_format(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Add tc_format parsed from the TimeControl tag (unknown when absent)."""
    return lf.with_columns(
        pl.col("TimeControl")
        .map_elements(parse_time_control, return_dtype=pl.Utf8, skip_nulls=False)
        .alias("tc_format")
    )


def with_event_key(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.with_columns(
        pl.concat_str(
            pl.col("Event"), pl.col("Site"), pl.col("year").cast(pl.Utf8), separator=" | "
        ).alias("event_key")
    )


def player_day_load(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Add games_per_day: the most games either player played on this game's date.

    Players are keyed by FIDE ID when present, otherwise by name. Games without a
    complete date get null.
    """
    white = pl.coalesce("WhiteFideId", "White").alias("white_key")
    black = pl.coalesce("BlackFideId", "Black").alias("black_key")
    lf = lf.with_columns(white, black)
    per_day = (
        pl.concat(
            [
                lf.select(pl.col("white_key").alias("player"), "date"),
                lf.select(pl.col("black_key").alias("player"), "date"),
            ]
        )
        .filter(pl.col("date").is_not_null())
        .group_by("player", "date")
        .len("n")
    )
    return (
        lf.join(
            per_day.rename({"player": "white_key", "n": "white_n"}),
            on=["white_key", "date"],
            how="left",
        )
        .join(
            per_day.rename({"player": "black_key", "n": "black_n"}),
            on=["black_key", "date"],
            how="left",
        )
        .with_columns(pl.max_horizontal("white_n", "black_n").alias("games_per_day"))
        .drop("white_n", "black_n")
    )


def load_bucket(col: str) -> pl.Expr:
    return (
        pl.when(pl.col(col) <= 1.0)
        .then(pl.lit("1"))
        .when(pl.col(col) <= 2.0)
        .then(pl.lit("2"))
        .when(pl.col(col) <= 5.0)
        .then(pl.lit("3-5"))
        .when(pl.col(col) <= 10.0)
        .then(pl.lit("6-10"))
        .otherwise(pl.lit("11+"))
        .alias(f"{col}_bucket")
    )


# --------------------------------------------------------------------------- #
# Report sections
# --------------------------------------------------------------------------- #
def signal_coverage(lf: pl.LazyFrame) -> pl.DataFrame:
    return (
        lf.filter(pl.col("year") >= FROM_YEAR)
        .group_by("year")
        .agg(
            pl.len().alias("games"),
            pl.col("TimeControl").is_not_null().mean().round(3).alias("has_tc"),
            (pl.col("WhiteFideId").is_not_null() & pl.col("BlackFideId").is_not_null())
            .mean()
            .round(3)
            .alias("both_fide_ids"),
            (pl.col("WhiteElo").is_not_null() & pl.col("BlackElo").is_not_null())
            .mean()
            .round(3)
            .alias("both_elos"),
            pl.col("date").is_not_null().mean().round(3).alias("full_date"),
            pl.col("Round").is_not_null().mean().round(3).alias("has_round"),
        )
        .sort("year")
        .collect()
    )


def tc_by_source(lf: pl.LazyFrame) -> pl.DataFrame:
    return (
        lf.filter(pl.col("year") >= FROM_YEAR)
        .group_by("Source")
        .agg(
            pl.len().alias("games"),
            (pl.col("tc_format") == "classical").mean().round(3).alias("classical"),
            (pl.col("tc_format") == "rapid").mean().round(3).alias("rapid"),
            (pl.col("tc_format") == "blitz").mean().round(3).alias("blitz"),
            (pl.col("tc_format") == "unknown").mean().round(3).alias("unknown"),
        )
        .sort("games", descending=True)
        .collect()
    )


def keyword_shares(lf: pl.LazyFrame) -> pl.DataFrame:
    event = pl.col("Event").fill_null("").str.to_lowercase()
    return (
        lf.filter(pl.col("year") >= FROM_YEAR)
        .select(
            [event.str.contains(rx).mean().round(4).alias(name) for name, rx in KEYWORDS.items()]
        )
        .collect()
        .transpose(include_header=True, header_name="keyword", column_names=["share_of_games"])
        .sort("share_of_games", descending=True)
    )


def load_vs_tc(lf: pl.LazyFrame) -> pl.DataFrame:
    """Does games-per-player-per-day separate formats? Checked on games with a parsed TimeControl."""
    return (
        lf.filter((pl.col("year") >= FROM_YEAR) & pl.col("games_per_day").is_not_null())
        .with_columns(load_bucket("games_per_day"))
        .group_by("games_per_day_bucket")
        .agg(
            pl.len().alias("games"),
            (pl.col("tc_format") == "classical").sum().alias("tc_classical"),
            (pl.col("tc_format") == "rapid").sum().alias("tc_rapid"),
            (pl.col("tc_format") == "blitz").sum().alias("tc_blitz"),
            (pl.col("tc_format") == "unknown").sum().alias("tc_unknown"),
        )
        .sort("games_per_day_bucket")
        .collect()
    )


def classical_label_check(lf: pl.LazyFrame) -> pl.DataFrame:
    """Is the literal 'Classical' tag trustworthy? Games-per-day spread by tag value and source."""
    return (
        lf.filter(
            (pl.col("year") >= FROM_YEAR)
            & pl.col("TimeControl").is_in(["Classical", "Rapid", "Blitz"])
            & pl.col("games_per_day").is_not_null()
        )
        .with_columns(load_bucket("games_per_day"))
        .group_by("TimeControl", "Source")
        .agg(
            pl.len().alias("games"),
            *[
                (pl.col("games_per_day_bucket") == b).mean().round(3).alias(f"gpd_{b}")
                for b in ("1", "2", "3-5", "6-10", "11+")
            ],
        )
        .filter(pl.col("games") >= 1000)
        .sort("TimeControl", "games", descending=[False, True])
        .collect()
    )


def finalists(lf: pl.LazyFrame) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    ids = [GUKESH, SINDAROV]
    names = r"(?i)gukesh|sindarov,?\s*j"
    by_id = pl.col("WhiteFideId").is_in(ids) | pl.col("BlackFideId").is_in(ids)
    by_name = pl.col("White").str.contains(names) | pl.col("Black").str.contains(names)
    games = lf.filter(by_id | by_name).with_columns(
        pl.when(
            pl.col("WhiteFideId").eq(GUKESH)
            | pl.col("BlackFideId").eq(GUKESH)
            | pl.col("White").str.contains("(?i)gukesh")
            | pl.col("Black").str.contains("(?i)gukesh")
        )
        .then(pl.lit("Gukesh"))
        .otherwise(pl.lit("Sindarov"))
        .alias("finalist"),
        by_id.alias("matched_by_id"),
    )
    spellings = (
        pl.concat(
            [
                games.select(pl.col("White").alias("name"), pl.col("WhiteFideId").alias("fide_id")),
                games.select(pl.col("Black").alias("name"), pl.col("BlackFideId").alias("fide_id")),
            ]
        )
        .filter(pl.col("name").str.contains(names))
        .group_by("name", "fide_id")
        .len()
        .sort("len", descending=True)
        .collect()
    )
    per_year = (
        games.filter(pl.col("year") >= FROM_YEAR)
        .group_by("finalist", "year")
        .agg(
            pl.len().alias("games"),
            (pl.col("tc_format") == "classical").sum().alias("tc_classical"),
            (pl.col("tc_format").is_in(["rapid", "blitz"])).sum().alias("tc_rapid_blitz"),
            (pl.col("tc_format") == "unknown").sum().alias("tc_unknown"),
            pl.col("matched_by_id").mean().round(2).alias("by_fide_id"),
        )
        .sort("finalist", "year")
        .collect()
    )
    h2h = (
        games.filter(pl.col("White").str.contains(names) & pl.col("Black").str.contains(names))
        .select(
            "date", "Event", "White", "Black", "Result", "TimeControl", "tc_format", "games_per_day"
        )
        .sort("date")
        .collect()
    )
    return spellings, per_year, h2h


def elite_coverage(lf: pl.LazyFrame) -> pl.DataFrame:
    return (
        lf.filter((pl.col("year") >= FROM_YEAR) & (pl.col("avg_elo") >= ELITE_ELO))
        .group_by("year")
        .agg(
            pl.len().alias("games"),
            pl.col("event_key").n_unique().alias("events"),
            (pl.col("tc_format") == "classical").mean().round(3).alias("tc_classical"),
            (pl.col("tc_format").is_in(["rapid", "blitz"])).mean().round(3).alias("tc_rapid_blitz"),
            (pl.col("tc_format") == "unknown").mean().round(3).alias("tc_unknown"),
            (pl.col("games_per_day") <= 1).mean().round(3).alias("gpd_1"),
            (pl.col("score") == 0.5).mean().round(3).alias("draw_rate"),
        )
        .sort("year")
        .collect()
    )


def elite_unknown_events(lf: pl.LazyFrame) -> pl.DataFrame:
    """Largest elite events with no TimeControl: the ones rules 2-4 (or hand labels) must cover."""
    return (
        lf.filter(
            (pl.col("year") >= FROM_YEAR)
            & (pl.col("avg_elo") >= ELITE_ELO)
            & (pl.col("tc_format") == "unknown")
        )
        .group_by("event_key")
        .agg(
            pl.len().alias("games"),
            pl.col("games_per_day").median().alias("median_gpd"),
            pl.col("Source").first().alias("source"),
        )
        .sort("games", descending=True)
        .head(30)
        .collect()
    )


def with_date_check(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Flag games on a date where their event played 3+ different rounds.

    Classical events play at most 2 rounds a day, so 3+ means either the dates are
    wrong (e.g. an upload date stamped on every game) or the event is rapid/blitz.
    `evidence` says which, using the TimeControl tag and event-name keywords.
    """
    event = pl.col("Event").fill_null("").str.to_lowercase()
    fast_keyword = event.str.contains(KEYWORDS["rapid"] + "|" + KEYWORDS["blitz"] + "|armageddon")
    round_no = pl.col("Round").str.extract(r"^(\d+)").cast(pl.Int32, strict=False)
    lf = lf.with_columns(round_no.alias("round_no"))
    rounds_per_date = (
        lf.filter(pl.col("date").is_not_null())
        .group_by("event_key", "date")
        .agg(pl.col("round_no").n_unique().alias("rounds_on_date"))
    )
    return (
        lf.join(rounds_per_date, on=["event_key", "date"], how="left")
        .with_columns((pl.col("rounds_on_date") >= 3).alias("multi_round_date"))
        .with_columns(
            pl.when(pl.col("date").is_null())
            .then(pl.lit("no date"))
            .when(~pl.col("multi_round_date"))
            .then(pl.lit("ok (≤2 rounds/date)"))
            .when(pl.col("tc_format").is_in(["rapid", "blitz"]) | fast_keyword)
            .then(pl.lit("3+ rounds, fast event"))
            .when(pl.col("tc_format") == "classical")
            .then(pl.lit("3+ rounds, classical → dates wrong"))
            .otherwise(pl.lit("3+ rounds, format unknown"))
            .alias("evidence")
        )
    )


def _evidence_summary(lf: pl.LazyFrame) -> pl.DataFrame:
    return (
        lf.group_by("evidence")
        .agg(pl.len().alias("games"), pl.col("event_key").n_unique().alias("events"))
        .with_columns((pl.col("games") / pl.col("games").sum() * 100).round(2).alias("pct_games"))
        .sort("games", descending=True)
        .collect()
    )


def _top_events(lf: pl.LazyFrame) -> pl.DataFrame:
    return (
        lf.group_by("event_key")
        .agg(
            pl.len().alias("games"),
            pl.col("date").n_unique().alias("distinct_dates"),
            pl.col("round_no").n_unique().alias("rounds"),
            pl.col("Source").first().alias("source"),
        )
        .sort("games", descending=True)
        .head(15)
        .collect()
    )


def date_quality(lf: pl.LazyFrame) -> dict[str, pl.DataFrame]:
    lf = with_date_check(lf)
    recent = lf.filter(pl.col("year") >= FROM_YEAR)
    elite = recent.filter(pl.col("avg_elo") >= ELITE_ELO)
    wrong = pl.col("evidence") == "3+ rounds, classical → dates wrong"
    unknown = pl.col("evidence") == "3+ rounds, format unknown"
    by_source = (
        recent.group_by("Source")
        .agg(
            pl.len().alias("games"),
            wrong.sum().alias("classical_dates_wrong"),
            unknown.sum().alias("unknown_multi_round"),
        )
        .with_columns(
            (pl.col("classical_dates_wrong") / pl.col("games") * 100).round(2).alias("pct_wrong"),
            (pl.col("unknown_multi_round") / pl.col("games") * 100)
            .round(2)
            .alias("pct_unknown_multi"),
        )
        .sort("classical_dates_wrong", descending=True)
        .collect()
    )
    return {
        "All years": _evidence_summary(lf),
        f"{FROM_YEAR}+": _evidence_summary(recent),
        f"Elite (avg Elo ≥ {ELITE_ELO}), {FROM_YEAR}+": _evidence_summary(elite),
        f"By source, {FROM_YEAR}+": by_source,
        "Largest elite events with confirmed wrong dates": _top_events(elite.filter(wrong)),
        "Largest elite events with 3+ rounds/date and unknown format": _top_events(
            elite.filter(unknown)
        ),
    }


def configure_tables() -> None:
    pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
    pl.Config.set_tbl_hide_column_data_types(True)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(250)
    pl.Config.set_fmt_str_lengths(70)


def main_dates() -> None:
    configure_tables()
    lf = with_event_key(with_format(load(GAMES)))
    lf = lf.filter(~pl.col("Event").fill_null("").str.contains(r"(?i)\bcorr|iccf")).cache()
    print("# Date quality: events with 3+ rounds on one date\n")
    print("Classical events play at most 2 rounds a day. Correspondence events excluded.")
    for title, df in date_quality(lf).items():
        print(f"\n## {title}\n")
        print(df)


def main() -> None:
    configure_tables()

    lf = with_event_key(with_format(load(GAMES)))
    lf = lf.filter(~pl.col("Event").fill_null("").str.contains(r"(?i)\bcorr|iccf"))
    lf = player_day_load(lf).cache()

    def section(title: str, df: pl.DataFrame, note: str = "") -> None:
        print(f"\n## {title}\n")
        if note:
            print(f"{note}\n")
        print(df)

    print(f"# Data audit: time-format signals and elite coverage ({FROM_YEAR}+)\n")
    print("Correspondence events (`Corr`, `ICCF`) are excluded from everything below.")
    section("Signal coverage by year", signal_coverage(lf))
    section("Parsed TimeControl by source", tc_by_source(lf))
    section("Event-name keywords", keyword_shares(lf))
    section(
        "Games per player per day vs parsed TimeControl",
        load_vs_tc(lf),
        "`games_per_day` = most games either player played that date.",
    )
    section(
        "Is the literal `Classical` / `Rapid` / `Blitz` tag trustworthy?",
        classical_label_check(lf),
        "Share of games in each games-per-day bucket, by tag value and source (≥1000 games).",
    )
    spellings, per_year, h2h = finalists(lf)
    section("Finalists: name spellings", spellings)
    section("Finalists: games by year", per_year)
    section("Finalists: head-to-head", h2h)
    section(f"Elite coverage (avg Elo ≥ {ELITE_ELO})", elite_coverage(lf))
    section("Largest elite events with no TimeControl", elite_unknown_events(lf))


if __name__ == "__main__":
    import sys

    main_dates() if sys.argv[1:] == ["dates"] else main()
