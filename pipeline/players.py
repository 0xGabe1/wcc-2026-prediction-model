"""
Player identity and duplicate games.

Player id: the FIDE ID on the game if present; otherwise the FIDE ID that name
carries on >= 90% of the games where it appears with one; otherwise "n:" plus
the normalised name. `resolve_by_rating` then fixes many "n:" ids for name
variants ("So, W", "Vachier Lagrave, M", "Anand") by matching name keys against
the FIDE player list and checking the game's Elo tag against that month's list.

Duplicates: the same game is sometimes in several sources under different event
names (e.g. a Lichess broadcast and a ChessBase dump of the same Olympiad). Games
are matched on (year, white id, black id, result, move count); when the key
appears in more than one event, only the copies from the best event are kept.
"""

from __future__ import annotations

import polars as pl

# Higher is better when choosing which copy of a duplicated game to keep.
SOURCE_RANK = {"label": 5, "tag": 4, "keyword": 3, "per_day": 2, "elo_tag": 1}


def normalise_name(col: str) -> pl.Expr:
    return (
        pl.col(col)
        .fill_null("")
        .str.normalize("NFKD")
        .str.replace_all(r"\p{M}", "")
        .str.to_lowercase()
        .str.replace_all(r"[^a-z0-9, ]", " ")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


def name_to_fide(lf: pl.LazyFrame, min_share: float = 0.9) -> pl.LazyFrame:
    """name -> fide_id, from games where the name appears with an ID."""
    pairs = pl.concat(
        [
            lf.select(pl.col("White").alias("name"), pl.col("WhiteFideId").alias("fide_id")),
            lf.select(pl.col("Black").alias("name"), pl.col("BlackFideId").alias("fide_id")),
        ]
    ).filter(pl.col("fide_id").is_not_null() & pl.col("name").is_not_null())
    return (
        pairs.group_by("name", "fide_id")
        .len()
        .with_columns((pl.col("len") / pl.col("len").sum().over("name")).alias("share"))
        .filter(pl.col("share") >= min_share)
        .select("name", "fide_id")
    )


def add_player_ids(lf: pl.LazyFrame, name_map: pl.LazyFrame) -> pl.LazyFrame:
    """Add white_id and black_id."""
    for side in ("White", "Black"):
        mapped = name_map.rename({"name": side, "fide_id": f"_{side}_mapped"})
        lf = (
            lf.join(mapped, on=side, how="left", maintain_order="left")
            .with_columns(
                pl.coalesce(
                    pl.col(f"{side}FideId"),
                    pl.col(f"_{side}_mapped"),
                    pl.lit("n:") + normalise_name(side),
                ).alias(f"{side.lower()}_id")
            )
            .drop(f"_{side}_mapped")
        )
    return lf


def name_keys(col: str, with_surname: bool) -> pl.Expr:
    """Match keys for a name: full name, 'surname initial', and optionally surname alone.

    'Vachier-Lagrave, Maxime' -> ['vachier lagrave maxime', 'vachier lagrave m', 'vachier lagrave'].
    """
    n = normalise_name(col)
    surname = n.str.split(",").list.first().str.strip_chars()
    given = n.str.split(",").list.get(1, null_on_oob=True).str.strip_chars()
    full = n.str.replace_all(",", " ").str.replace_all(r"\s+", " ").str.strip_chars()
    initial = pl.when(given.str.len_chars() > 0).then(surname + " " + given.str.slice(0, 1))
    keys = [full, initial] + ([surname] if with_surname else [])
    return pl.concat_list(keys).list.drop_nulls().list.unique()


def resolve_by_rating(
    lf: pl.LazyFrame, fide_players: pl.LazyFrame, standard: pl.LazyFrame, tolerance: int = 25
) -> pl.LazyFrame:
    """Replace "n:" ids with a FIDE ID when exactly one name-key candidate's standard rating
    (game month or the month before) is within `tolerance` of the game's Elo tag.

    fide_players: fide_id (str), name.   standard: fide_id (str), month (date), rating.
    Needs game_id, White/Black, WhiteElo/BlackElo, year, month, white_id/black_id.
    """
    sides = (
        pl.concat(
            [
                lf.select(
                    "game_id",
                    pl.lit("white").alias("side"),
                    pl.col("White").alias("name"),
                    pl.col("WhiteElo").cast(pl.Int32).alias("elo"),
                    pl.col("white_id").alias("pid"),
                    "year",
                    "month",
                ),
                lf.select(
                    "game_id",
                    pl.lit("black").alias("side"),
                    pl.col("Black").alias("name"),
                    pl.col("BlackElo").cast(pl.Int32).alias("elo"),
                    pl.col("black_id").alias("pid"),
                    "year",
                    "month",
                ),
            ]
        )
        .filter(
            pl.col("pid").str.starts_with("n:")
            & pl.col("elo").is_not_null()
            & pl.col("month").is_not_null()
        )
        .with_columns(pl.date(pl.col("year"), pl.col("month"), 1).alias("m"))
    )

    fide_keys = fide_players.select(
        "fide_id", name_keys("name", with_surname=True).alias("key")
    ).explode("key")
    candidates = (
        sides.select("name")
        .unique()
        .with_columns(name_keys("name", with_surname=False).alias("key"))
        .explode("key")
        .join(fide_keys, on="key")
        .select("name", "fide_id")
        .unique()
    )
    lists = pl.concat([standard, standard.with_columns(pl.col("month").dt.offset_by("1mo"))])
    resolved = (
        sides.join(candidates, on="name")
        .join(lists, left_on=["fide_id", "m"], right_on=["fide_id", "month"])
        .filter((pl.col("rating") - pl.col("elo")).abs() <= tolerance)
        .group_by("game_id", "side")
        .agg(pl.col("fide_id").unique().alias("ids"))
        .filter(pl.col("ids").list.len() == 1)
        .select("game_id", "side", pl.col("ids").list.first().alias("fide_id"))
    )
    for side in ("white", "black"):
        hit = resolved.filter(pl.col("side") == side).select(
            "game_id", pl.col("fide_id").alias(f"_{side}")
        )
        lf = (
            lf.join(hit, on="game_id", how="left", maintain_order="left")
            .with_columns(pl.coalesce(f"_{side}", f"{side}_id").alias(f"{side}_id"))
            .drop(f"_{side}")
        )
    return lf


def dedupe(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Drop cross-event copies and exact repeats of the same game. Needs white_id/black_id."""
    key = ["year", "white_id", "black_id", "Result", "n_moves"]
    quality = pl.col("tc_source").replace_strict(
        SOURCE_RANK, default=0, return_dtype=pl.Int8
    ) * 10 + pl.col("date").is_not_null().cast(pl.Int8)
    best_event = (
        lf.group_by(*key, "event_key")
        .agg(quality.max().alias("q"))
        .sort("q", "event_key", descending=[True, False])
        .group_by(key, maintain_order=True)
        .agg(pl.col("event_key").first().alias("best_event"))
    )
    return (
        lf.join(best_event, on=key, how="left", nulls_equal=True)
        .filter(pl.col("event_key") == pl.col("best_event"))
        .drop("best_event")
        .unique([*key, "event_key", "Round"], keep="first", maintain_order=True)
    )
