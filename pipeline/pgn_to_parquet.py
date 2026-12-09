"""
Explore a large PGN chess database with Polars.

Two steps:
  1. build   -> stream the PGN once, parse headers (fast, no move validation),
                write Parquet in chunks.
  2. explore -> lazy Polars queries over the Parquet.

Usage:
  uv run python -m pipeline.pgn_to_parquet build data/raw/LumbrasGigabase_OTB_Complete.pgn --out data/processed/games/
  uv run python -m pipeline.pgn_to_parquet build data/raw/LumbrasGigabase_OTB_Complete.pgn --out data/processed/games/ --moves   # also keep movetext
  uv run python -m pipeline.pgn_to_parquet explore data/processed/games/
  uv run python -m pipeline.pgn_to_parquet explore data/processed/games/ --otb-only --min-elo 2600
"""

from __future__ import annotations

import argparse
import gzip
import re
import sys
import time
from pathlib import Path

import polars as pl

TAGS = [
    "Event",
    "Site",
    "Date",
    "Round",
    "White",
    "Black",
    "Result",
    "WhiteElo",
    "BlackElo",
    "WhiteTitle",
    "BlackTitle",
    "WhiteFideId",
    "BlackFideId",
    "ECO",
    "Opening",
    "Variation",
    "TimeControl",
    "EventDate",
    "PlyCount",
    "Source",
    "Variant",
]
TAG_SET = set(TAGS)
TAG_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$')
MOVENUM_RE = re.compile(r"(\d+)\.")
COMMENT_RE = re.compile(r"\{[^}]*\}")


# --------------------------------------------------------------------------- #
# Build: PGN -> Parquet
# --------------------------------------------------------------------------- #
def open_pgn(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return open(path, "rb")


def iter_games(path: Path, keep_moves: bool):
    """Yield one dict per game. Header-driven state machine, tolerant of junk."""
    tags: dict[str, str] = {}
    moves: list[str] = []
    in_moves = False

    def flush():
        g = {k: tags.get(k) for k in TAGS}
        text = " ".join(moves)
        # full-move count from the last move number in movetext (ignores comments)
        nums = MOVENUM_RE.findall(COMMENT_RE.sub("", text))
        g["n_moves"] = int(nums[-1]) if nums else 0
        if keep_moves:
            g["movetext"] = text
        return g

    with open_pgn(path) as f:
        for raw in f:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if line[0] == "[":
                if in_moves:  # header after movetext -> new game starts
                    yield flush()
                    tags, moves, in_moves = {}, [], False
                m = TAG_RE.match(line)
                if m and m.group(1) in TAG_SET:
                    tags[m.group(1)] = m.group(2)
            else:
                in_moves = True
                moves.append(line)
        if tags or moves:
            yield flush()


def to_frame(rows: list[dict]) -> pl.DataFrame:
    # Explicit schema so every Parquet part matches (a tag absent from a whole
    # chunk would otherwise become a Null column and break scan_parquet).
    schema = {t: pl.Utf8 for t in TAGS} | {"n_moves": pl.Int32}
    if "movetext" in rows[0]:
        schema["movetext"] = pl.Utf8
    df = pl.DataFrame(rows, schema=schema)
    return df.with_columns(
        pl.col("WhiteElo").cast(pl.Int32, strict=False),
        pl.col("BlackElo").cast(pl.Int32, strict=False),
        pl.col("PlyCount").cast(pl.Int32, strict=False),
        pl.col("n_moves").cast(pl.Int32),
        # Dates like "2023.05.??" -> keep year/month separately, full date when complete
        pl.col("Date").str.slice(0, 4).cast(pl.Int16, strict=False).alias("year"),
        pl.col("Date").str.slice(5, 2).cast(pl.Int8, strict=False).alias("month"),
        pl.col("Date").str.to_date("%Y.%m.%d", strict=False).alias("date"),
    )


def build(pgn: Path, out: Path, keep_moves: bool, chunk: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("part-*.parquet"):
        old.unlink()

    t0, n, part, rows = time.time(), 0, 0, []
    for g in iter_games(pgn, keep_moves):
        rows.append(g)
        n += 1
        if len(rows) >= chunk:
            to_frame(rows).write_parquet(out / f"part-{part:04d}.parquet", compression="zstd")
            part, rows = part + 1, []
            print(f"  {n:>12,} games  {n / (time.time() - t0):>9,.0f} games/s", file=sys.stderr)
    if rows:
        to_frame(rows).write_parquet(out / f"part-{part:04d}.parquet", compression="zstd")
    print(f"Done: {n:,} games -> {out} in {time.time() - t0:,.0f}s", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Explore
# --------------------------------------------------------------------------- #
def load(path: Path) -> pl.LazyFrame:
    lf = pl.scan_parquet(str(path / "*.parquet") if path.is_dir() else str(path))
    site = pl.col("Site").fill_null("").str.to_lowercase()
    event = pl.col("Event").fill_null("").str.to_lowercase()
    return lf.with_columns(
        # White-perspective score
        pl.col("Result")
        .replace_strict(
            {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}, default=None, return_dtype=pl.Float32
        )
        .alias("score"),
        (pl.col("WhiteElo") - pl.col("BlackElo")).alias("elo_diff"),
        ((pl.col("WhiteElo") + pl.col("BlackElo")) / 2).alias("avg_elo"),
        # heuristic online flag (Lichess Elite games etc.)
        (
            site.str.contains("lichess.org|chess.com|internet|online|icc|playchess")
            | event.str.contains(r"^rated |titled arena|bullet|online")
        ).alias("is_online"),
    )


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def explore(path: Path, otb_only: bool, min_elo: int | None) -> None:
    lf = load(path)
    if otb_only:
        lf = lf.filter(~pl.col("is_online"))
    if min_elo:
        lf = lf.filter(pl.min_horizontal("WhiteElo", "BlackElo") >= min_elo)

    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_width_chars(160)
    pl.Config.set_fmt_str_lengths(50)

    section("Overview")
    print(
        lf.select(
            pl.len().alias("games"),
            pl.col("White").n_unique().alias("white_players"),
            pl.col("Event").n_unique().alias("events"),
            pl.col("year").min().alias("min_year"),
            pl.col("year").max().alias("max_year"),
            pl.col("is_online").mean().alias("online_share"),
        ).collect()
    )

    section("Null / missing rate per column")
    cols = [c for c in TAGS if c in lf.collect_schema().names()]
    print(
        lf.select(
            [(pl.col(c).is_null() | (pl.col(c).cast(pl.Utf8) == "?")).mean().alias(c) for c in cols]
        )
        .collect()
        .transpose(include_header=True, header_name="tag", column_names=["missing"])
        .sort("missing", descending=True)
    )

    section("Games by Source tag")
    print(lf.group_by("Source").len().sort("len", descending=True).collect())

    section("Result distribution")
    print(
        lf.group_by("Result")
        .len()
        .with_columns((pl.col("len") / pl.col("len").sum()).round(4).alias("share"))
        .sort("len", descending=True)
        .collect()
    )

    section("Games, rated share & draw rate by decade")
    print(
        lf.filter(pl.col("year").is_between(1800, 2100))
        .group_by((pl.col("year") // 10 * 10).alias("decade"))
        .agg(
            pl.len().alias("games"),
            pl.col("WhiteElo").is_not_null().mean().round(3).alias("rated_share"),
            (pl.col("score") == 0.5).mean().round(3).alias("draw_rate"),
            pl.col("score").mean().round(3).alias("white_score"),
        )
        .sort("decade")
        .collect()
    )

    rated = lf.filter(
        pl.col("WhiteElo").is_not_null()
        & pl.col("BlackElo").is_not_null()
        & pl.col("score").is_not_null()
    )

    section("Draw rate & White score by average Elo (rated games)")
    print(
        rated.group_by((pl.col("avg_elo") // 100 * 100).cast(pl.Int32).alias("avg_elo_bucket"))
        .agg(
            pl.len().alias("games"),
            (pl.col("score") == 1).mean().round(3).alias("white_win"),
            (pl.col("score") == 0.5).mean().round(3).alias("draw"),
            (pl.col("score") == 0).mean().round(3).alias("black_win"),
            pl.col("score").mean().round(3).alias("white_score"),
        )
        .filter(pl.col("games") >= 500)
        .sort("avg_elo_bucket")
        .collect()
    )

    section("Calibration: actual White score vs Elo expected score, by Elo diff")
    print(
        rated.filter(pl.col("elo_diff").abs() <= 600)
        .group_by((pl.col("elo_diff") // 50 * 50).cast(pl.Int32).alias("diff_bucket"))
        .agg(
            pl.len().alias("games"),
            pl.col("score").mean().round(3).alias("actual"),
            (1 / (1 + 10 ** (-pl.col("elo_diff") / 400))).mean().round(3).alias("elo_expected"),
            (pl.col("score") == 0.5).mean().round(3).alias("draw"),
        )
        .with_columns((pl.col("actual") - pl.col("elo_expected")).round(3).alias("resid"))
        .sort("diff_bucket")
        .collect()
    )

    section("Game length (full moves)")
    print(
        lf.select(
            pl.col("n_moves").mean().round(1).alias("mean"),
            *[
                pl.col("n_moves").quantile(q).alias(f"p{int(q * 100)}")
                for q in (0.05, 0.25, 0.5, 0.75, 0.95)
            ],
            (pl.col("n_moves") <= 20).mean().round(3).alias("share_<=20_moves"),
        ).collect()
    )

    section("Top ECO codes")
    print(
        lf.group_by("ECO")
        .agg(
            pl.len().alias("games"),
            (pl.col("score") == 0.5).mean().round(3).alias("draw"),
            pl.col("score").mean().round(3).alias("white_score"),
        )
        .sort("games", descending=True)
        .head(20)
        .collect()
    )

    section("Most active players")
    players = pl.concat(
        [
            lf.select(pl.col("White").alias("player"), pl.col("WhiteElo").alias("elo"), "year"),
            lf.select(pl.col("Black").alias("player"), pl.col("BlackElo").alias("elo"), "year"),
        ]
    )
    print(
        players.group_by("player")
        .agg(
            pl.len().alias("games"),
            pl.col("elo").max().alias("peak_elo"),
            pl.col("year").min().alias("first"),
            pl.col("year").max().alias("last"),
        )
        .sort("games", descending=True)
        .head(25)
        .collect()
    )

    section("Largest events (by games)")
    print(lf.group_by("Event", "year").len().sort("len", descending=True).head(20).collect())

    section("Recent coverage: games per month, last 24 months")
    print(
        lf.filter(pl.col("year").is_not_null() & pl.col("month").is_not_null())
        .group_by("year", "month")
        .len()
        .sort("year", "month")
        .tail(24)
        .collect()
    )


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="parse PGN -> Parquet")
    b.add_argument("pgn", type=Path)
    b.add_argument("--out", type=Path, default=Path("games_parquet"))
    b.add_argument("--moves", action="store_true", help="also store raw movetext (much bigger)")
    b.add_argument("--chunk", type=int, default=500_000, help="games per Parquet part")

    e = sub.add_parser("explore", help="print summary tables")
    e.add_argument("parquet", type=Path)
    e.add_argument("--otb-only", action="store_true", help="drop games flagged as online")
    e.add_argument("--min-elo", type=int, help="both players rated at least this")

    a = ap.parse_args()
    if a.cmd == "build":
        build(a.pgn, a.out, a.moves, a.chunk)
    else:
        explore(a.parquet, a.otb_only, a.min_elo)


if __name__ == "__main__":
    main()
