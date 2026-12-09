"""
Step 3: classify every game as classical / rapid / blitz / exclude / unknown.

Rules, first match wins (`tc_source` records which one decided):
  1. label      hand labels in data/labels/event_formats.csv (event + year + round range)
  2. exclude    simul / blindfold / Chess960 / correspondence events, and online play
  3. tag        the PGN TimeControl tag (pipeline.time_control)
  4. keyword    rapid / blitz / armageddon in the event name; tiebreak / playoff -> exclude
  5. per_day    classical when the player played <= 2 games that day, the event
                played <= 2 rounds that date (dates that look real), and the two players
                did not meet twice that day (a classical match never plays two games
                between the same pair on one day; rapid knockouts do, e.g. GCL 2025)
  6. elo_tag    the game's Elo tags match the players' FIDE rapid or blitz rating
                that month (or the month before) rather than their standard rating.
                Rapid/blitz only: a standard match is too weak (67% precision).
  otherwise unknown.

Usage:
  uv run python -m pipeline.classify_format            # writes data/processed/games_classified.parquet
  uv run python -m pipeline.classify_format evaluate   # rules 4-6 scored against TimeControl tags
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

from pipeline.pgn_to_parquet import load
from pipeline.time_control import parse_time_control

GAMES = Path("data/processed/games")
LABELS = Path("data/labels/event_formats.csv")
RATINGS = Path("data/processed/fide_ratings")
OUT = Path("data/processed/games_classified.parquet")

EXCLUDE_EVENT = r"(?i)simul|blind|960|9lx|fischer ?random|freestyle|\bcorr|iccf|correspondence"
ONLINE_SITE = r"(?i)chess\.com|chess24|lichess\.org|playchess|internet|\bicc\b|tornelo|\bINT$"
ONLINE_EVENT = r"(?i)online|internet|^rated |titled (arena|tuesday)|bullet"
RAPID_EVENT = r"(?i)rapid|rpd|schnell"
BLITZ_EVENT = r"(?i)blitz|lightning|armageddon"
TIEBREAK_EVENT = r"(?i)tie-?break|play-?off"
# Rapid series whose event names carry no format word (games often lack a TimeControl tag):
# Global Chess League (also broadcast per team match, "Triveni - upGrad: White - Black"),
# Champions Chess Tour events (FTX Crypto Cup, Oslo Esports Cup, CCT Finals)
GCL_TEAMS = r"(Alpine|Fyers|Ganges|PBG|Triveni|upGrad|Mumba|Alaskan|Gambits|Chingari)"
RAPID_SERIES = (
    r"(?i)global chess league|\bgcl\b|crypto cup|esports cup|\bcct\b|champions chess tour"
    rf"|^{GCL_TEAMS}[^:]* - {GCL_TEAMS}[^:]*: "
)
BLITZ_SERIES = r"(?i)speed chess championship"


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def add_keys(lf: pl.LazyFrame) -> pl.LazyFrame:
    """game_id (stable row order), event_key, round_no and player keys."""
    return lf.with_row_index("game_id").with_columns(
        pl.concat_str(
            pl.col("Event"),
            pl.col("Site"),
            pl.col("year").cast(pl.Utf8),
            separator=" | ",
            ignore_nulls=True,
        ).alias("event_key"),
        pl.col("Round").str.extract(r"^(\d+)").cast(pl.Int32, strict=False).alias("round_no"),
        # Second part of "3.2": the game within a knockout round (or a board number in Lichess broadcasts)
        pl.col("Round").str.extract(r"^\d+\.(\d+)").cast(pl.Int32, strict=False).alias("game_no"),
        pl.coalesce("WhiteFideId", "White").alias("white_key"),
        pl.coalesce("BlackFideId", "Black").alias("black_key"),
    )


def load_labels(path: Path = LABELS) -> pl.DataFrame:
    ints = {c: pl.Int32 for c in ("round_from", "round_to", "game_from", "game_to")}
    return pl.read_csv(path, schema_overrides={"year": pl.Int16, **ints}).select(
        "event", "site", "year", "round_from", "round_to", "game_from", "game_to", "format"
    )


def monthly_ratings(path: Path = RATINGS) -> pl.LazyFrame:
    """fide_id, month, standard, rapid, blitz (one row per player-month)."""
    long = pl.scan_parquet(str(path / "*" / "*.parquet"))
    return long.group_by("fide_id", "month").agg(
        pl.col("rating").filter(pl.col("list") == name).first().alias(name)
        for name in ("standard", "rapid", "blitz")
    )


# --------------------------------------------------------------------------- #
# Per-rule columns
# --------------------------------------------------------------------------- #
def label_format(lf: pl.LazyFrame, labels: pl.DataFrame) -> pl.LazyFrame:
    """Add label_format from hand labels.

    Blank site / rounds / games in the CSV mean any. A blank year matches only games
    whose year is missing (e.g. playoff games exported without a date).
    """

    def within(value: str, lo: str, hi: str) -> pl.Expr:
        return (pl.col(lo).is_null() | (pl.col(value) >= pl.col(lo))) & (
            pl.col(hi).is_null() | (pl.col(value) <= pl.col(hi))
        )

    matched = (
        lf.select("game_id", "Event", "Site", "year", "round_no", "game_no")
        .join(labels.lazy(), left_on="Event", right_on="event", how="inner")
        .filter(
            (pl.col("year_right").is_null() | (pl.col("year") == pl.col("year_right")))
            & (pl.col("site").is_null() | (pl.col("Site") == pl.col("site")))
            & within("round_no", "round_from", "round_to")
            & within("game_no", "game_from", "game_to")
            # a blank-year row only applies to games whose year is missing too
            & (pl.col("year_right").is_not_null() | pl.col("year").is_null())
        )
        .group_by("game_id")
        .agg(pl.col("format").first().alias("label_format"))
    )
    return lf.join(matched, on="game_id", how="left")


def is_excluded() -> pl.Expr:
    event = pl.col("Event").fill_null("")
    site = pl.col("Site").fill_null("")
    return (
        event.str.contains(EXCLUDE_EVENT)
        | site.str.contains(ONLINE_SITE)
        | event.str.contains(ONLINE_EVENT)
    )


def keyword_format() -> pl.Expr:
    event = pl.col("Event").fill_null("")
    rapid, blitz = event.str.contains(RAPID_EVENT), event.str.contains(BLITZ_EVENT)
    # "Saint Louis Rapid and Blitz 2026 | Blitz": a trailing section name settles it
    section = event.str.extract(r"(?i)[|\-–]\s*(rapid|blitz)\s*$").str.to_lowercase()
    return (
        pl.when(event.str.contains(TIEBREAK_EVENT))
        .then(pl.lit("exclude"))
        .when(section.is_not_null())
        .then(section)
        .when(event.str.contains(BLITZ_SERIES))
        .then(pl.lit("blitz"))
        .when(event.str.contains(RAPID_SERIES))
        .then(pl.lit("rapid"))
        .when(rapid & ~blitz)
        .then(pl.lit("rapid"))
        .when(blitz & ~rapid)
        .then(pl.lit("blitz"))
        .otherwise(None)
        .alias("keyword_format")
    )


def per_day_load(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Add games_per_day (most games either player played that date), rounds_on_date and pair_games
    (distinct games the two players played against each other that date, either colour)."""
    per_player = (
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
    per_event = (
        lf.filter(pl.col("date").is_not_null())
        .group_by("event_key", "date")
        .agg(pl.col("round_no").n_unique().alias("rounds_on_date"))
    )
    pair = pl.concat_list(
        pl.min_horizontal("white_key", "black_key"), pl.max_horizontal("white_key", "black_key")
    )
    per_pair = (
        lf.filter(pl.col("date").is_not_null())
        .with_columns(pair.alias("pair"))
        # the same game is often in the data twice, with move counts that differ by a few moves: count
        # distinct results, so a duplicate is one game and two games with the same result are missed
        .group_by("pair", "date")
        .agg(pl.col("Result").n_unique().alias("pair_games"))
    )
    return (
        lf.join(
            per_player.rename({"player": "white_key", "n": "white_n"}),
            on=["white_key", "date"],
            how="left",
        )
        .join(
            per_player.rename({"player": "black_key", "n": "black_n"}),
            on=["black_key", "date"],
            how="left",
        )
        .join(per_event, on=["event_key", "date"], how="left")
        .with_columns(pair.alias("pair"))
        .join(per_pair, on=["pair", "date"], how="left")
        .with_columns(pl.max_horizontal("white_n", "black_n").alias("games_per_day"))
        .drop("white_n", "black_n", "pair")
    )


def per_day_format() -> pl.Expr:
    return (
        pl.when(
            (pl.col("games_per_day") <= 2)
            & (pl.col("rounds_on_date") <= 2)
            & (pl.col("pair_games") <= 1)
        )
        .then(pl.lit("classical"))
        .otherwise(None)
        .alias("per_day_format")
    )


def _side_evidence(elo: str, prefix: str) -> pl.Expr:
    """Which FIDE list(s) this side's Elo tag matches, this month or last month."""
    tag = pl.col(elo)

    def hit(name: str) -> pl.Expr:
        return (tag == pl.col(f"{prefix}{name}")) | (tag == pl.col(f"{prefix}{name}_prev"))

    std, rpd, btz = (
        hit("standard").fill_null(False),
        hit("rapid").fill_null(False),
        hit("blitz").fill_null(False),
    )
    return (
        pl.when(rpd & ~std & ~btz)
        .then(pl.lit("rapid"))
        .when(btz & ~std & ~rpd)
        .then(pl.lit("blitz"))
        .when(std & ~rpd & ~btz)
        .then(pl.lit("classical"))
        .otherwise(None)
    )


def elo_tag_format(lf: pl.LazyFrame, ratings: pl.LazyFrame) -> pl.LazyFrame:
    """Add elo_tag_format: majority vote, per event, of games whose Elo tags match exactly one FIDE list.

    Only rapid/blitz votes count. A standard-only match was right just 67% of the
    time on tagged 2015+ games, because many PGNs record standard ratings for
    rapid and blitz events, so it is not used as evidence of classical.
    """
    month = pl.col("date").dt.truncate("1mo")
    prev = ratings.with_columns(pl.col("month").dt.offset_by("1mo"))
    cols = ["standard", "rapid", "blitz"]

    def attach(lf: pl.LazyFrame, side: str) -> pl.LazyFrame:
        fid = pl.col(f"{side}FideId").cast(pl.Int64, strict=False)
        cur = ratings.rename({c: f"{side}_{c}" for c in cols})
        old = prev.rename({c: f"{side}_{c}_prev" for c in cols})
        return (
            lf.with_columns(fid.alias("_fid"), month.alias("_month"))
            .join(cur, left_on=["_fid", "_month"], right_on=["fide_id", "month"], how="left")
            .join(old, left_on=["_fid", "_month"], right_on=["fide_id", "month"], how="left")
            .drop("_fid", "_month")
        )

    with_ratings = attach(
        attach(
            lf.select(
                "game_id", "event_key", "date", "WhiteFideId", "BlackFideId", "WhiteElo", "BlackElo"
            ),
            "White",
        ),
        "Black",
    )
    per_game = with_ratings.select(
        "game_id",
        "event_key",
        _side_evidence("WhiteElo", "White_").alias("w"),
        _side_evidence("BlackElo", "Black_").alias("b"),
    ).with_columns(
        pl.when(pl.col("w") == pl.col("b"))
        .then(pl.col("w"))
        .when(pl.col("w").is_null())
        .then(pl.col("b"))
        .when(pl.col("b").is_null())
        .then(pl.col("w"))
        .otherwise(None)
        .alias("game_evidence")
    )
    per_event = (
        per_game.filter(pl.col("game_evidence").is_not_null())
        .group_by("event_key", "game_evidence")
        .len()
        .with_columns((pl.col("len") / pl.col("len").sum().over("event_key")).alias("share"))
        .filter((pl.col("game_evidence") != "classical") & (pl.col("share") >= 0.5))
        .sort("share", descending=True)
        .group_by("event_key")
        .agg(pl.col("game_evidence").first().alias("elo_tag_format"))
    )
    return lf.join(per_event, on="event_key", how="left")


# --------------------------------------------------------------------------- #
# Combine
# --------------------------------------------------------------------------- #
RULES = ("label", "exclude", "tag", "keyword", "per_day", "elo_tag")


def classify(
    lf: pl.LazyFrame, labels: pl.DataFrame, ratings: pl.LazyFrame, use_tag: bool = True
) -> pl.LazyFrame:
    """Add `format` and `tc_source`. use_tag=False hides the TimeControl tag (for evaluation)."""
    lf = add_keys(lf)
    lf = label_format(lf, labels)
    lf = per_day_load(lf)
    lf = elo_tag_format(lf, ratings)
    tag = pl.col("TimeControl").map_elements(
        parse_time_control, return_dtype=pl.Utf8, skip_nulls=False
    )
    lf = lf.with_columns(
        tag.replace("unknown", None).alias("tag_format"),
        pl.when(is_excluded()).then(pl.lit("exclude")).otherwise(None).alias("exclude_format"),
        keyword_format(),
        per_day_format(),
    )
    order = [r for r in RULES if use_tag or r != "tag"]
    fmt = pl.coalesce([pl.col(f"{r}_format") for r in order]).fill_null("unknown")
    source = pl.coalesce(
        [pl.when(pl.col(f"{r}_format").is_not_null()).then(pl.lit(r)) for r in order]
    )
    return lf.with_columns(fmt.alias("format"), source.fill_null("none").alias("tc_source"))


def evaluate(lf: pl.LazyFrame) -> pl.DataFrame:
    """Score rules 4-6 on games whose TimeControl tag gives the truth (tag hidden from the classifier)."""
    return (
        lf.filter(
            pl.col("tag_format").is_not_null() & ~pl.col("tc_source").is_in(["label", "exclude"])
        )
        .group_by("tc_source", "format")
        .agg(
            pl.len().alias("games"),
            *[
                (pl.col("tag_format") == f).sum().alias(f"truth_{f}")
                for f in ("classical", "rapid", "blitz")
            ],
        )
        .with_columns(
            pl.when(pl.col("format").is_in(["classical", "rapid", "blitz"]))
            .then(
                pl.when(pl.col("format") == "classical")
                .then(pl.col("truth_classical"))
                .when(pl.col("format") == "rapid")
                .then(pl.col("truth_rapid"))
                .otherwise(pl.col("truth_blitz"))
                / pl.col("games")
            )
            .round(4)
            .alias("precision")
        )
        .sort("tc_source", "format")
        .collect()
    )


def main() -> None:
    games = load(GAMES)
    labels, ratings = load_labels(), monthly_ratings()
    if sys.argv[1:] == ["evaluate"]:
        from pipeline.audit import configure_tables

        configure_tables()
        lf = classify(games, labels, ratings, use_tag=False).filter(pl.col("year") >= 2015)
        lf = lf.with_columns(
            pl.col("TimeControl")
            .map_elements(parse_time_control, return_dtype=pl.Utf8, skip_nulls=False)
            .replace("unknown", None)
            .alias("tag_format")
        )
        print(evaluate(lf))
        return
    out = classify(games, labels, ratings).drop(
        "label_format",
        "exclude_format",
        "keyword_format",
        "per_day_format",
        "elo_tag_format",
        "tag_format",
        "white_key",
        "black_key",
    )
    out.collect().write_parquet(OUT, compression="zstd")
    print(f"Done: {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
