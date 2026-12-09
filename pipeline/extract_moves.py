"""
Pull the movetext for selected games back out of the raw PGN.

game_id is the game's position in the PGN (the row order of data/processed/games/),
so one streaming pass picks out the wanted games. White / Black are kept so the
match can be checked against the header table.

Selections:
  default  every classical game since 2019 involving a player who played an elite
           (both FIDE >= 2600) classical game from 2021 onwards -> data/processed/moves.parquet
  --maia   Maia-3 fine-tuning set: over-the-board classical games MAIA_FROM-MAIA_TO with both
           players rated >= MAIA_MIN_ELO -> data/processed/maia3/ft_games.parquet (adds white_elo,
           black_elo, score, year). Ends before 2026, the test year of reports 16-17.

Usage:
  uv run python -m pipeline.extract_moves [--maia]
"""

from __future__ import annotations

import sys
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import polars as pl

from features import player_features as pf
from pipeline.pgn_to_parquet import iter_games

PGN = Path("data/raw/LumbrasGigabase_OTB_Complete.pgn")
OUT = Path("data/processed/moves.parquet")
ELITE, ELITE_FROM, HISTORY_FROM = 2600, 2021, 2019
MAIA_OUT = Path("data/processed/maia3/ft_games.parquet")
CLASSIFIED = Path("data/processed/games_classified.parquet")
MAIA_FROM, MAIA_TO, MAIA_MIN_ELO = 2021, 2025, 2000


def selected_games(features: pl.DataFrame) -> pl.DataFrame:
    """game_id, year, white_id, black_id for all games since HISTORY_FROM of players with elite games."""
    elite = features.filter(
        (pl.col("white_standard") >= ELITE)
        & (pl.col("black_standard") >= ELITE)
        & (pl.col("year") >= ELITE_FROM)
    )
    players = pl.concat([elite["white_id"], elite["black_id"]]).unique().implode()
    return features.filter(
        (pl.col("year") >= HISTORY_FROM)
        & (pl.col("white_id").is_in(players) | pl.col("black_id").is_in(players))
    ).select("game_id", "year", "white_id", "black_id")


def maia_games(classified: pl.DataFrame) -> pl.DataFrame:
    """game_id, white_elo, black_elo, score, year of the Maia-3 fine-tuning set."""
    return classified.filter(
        (pl.col("format") == "classical")
        & ~pl.col("is_online")
        & pl.col("year").is_between(MAIA_FROM, MAIA_TO)
        & (pl.col("WhiteElo") >= MAIA_MIN_ELO)
        & (pl.col("BlackElo") >= MAIA_MIN_ELO)
        & pl.col("score").is_not_null()
    ).select(
        "game_id",
        pl.col("WhiteElo").alias("white_elo"),
        pl.col("BlackElo").alias("black_elo"),
        "score",
        "year",
    )


def pick(games: Iterable[dict], wanted: set[int]) -> Iterator[dict]:
    """Yield {game_id, White, Black, movetext} for games whose PGN position is in wanted."""
    last = max(wanted)
    for i, g in enumerate(games):
        if i in wanted:
            yield {
                "game_id": i,
                "White": g["White"],
                "Black": g["Black"],
                "movetext": g["movetext"],
            }
        if i >= last:
            return


def main() -> None:
    maia = "--maia" in sys.argv
    if maia:
        cols = ["game_id", "format", "is_online", "year", "WhiteElo", "BlackElo", "score"]
        wanted = maia_games(pl.read_parquet(CLASSIFIED, columns=cols))
    else:
        wanted = selected_games(pl.read_parquet(pf.OUT))
    ids = set(wanted["game_id"].to_list())
    print(f"extracting {len(ids):,} games", file=sys.stderr)
    t0, rows = time.time(), []
    for row in pick(iter_games(PGN, keep_moves=True), ids):
        rows.append(row)
        if len(rows) % 10_000 == 0:
            print(f"  {len(rows):,} found, {time.time() - t0:,.0f}s", file=sys.stderr)
    out = pl.DataFrame(
        rows, schema={"game_id": pl.UInt32, "White": pl.Utf8, "Black": pl.Utf8, "movetext": pl.Utf8}
    )

    # Check the game_id -> PGN mapping against the header table
    headers = (
        pl.scan_parquet("data/processed/games/*.parquet")
        .with_row_index("game_id")
        .select("game_id", "White", "Black")
        .filter(pl.col("game_id").is_in(list(ids)))
        .collect()
    )
    check = out.join(headers, on="game_id", suffix="_hdr")
    mismatched = check.filter(
        (pl.col("White") != pl.col("White_hdr")) | (pl.col("Black") != pl.col("Black_hdr"))
    )
    print(
        f"found {out.height:,} of {len(ids):,}; name mismatches vs header table: {mismatched.height}",
        file=sys.stderr,
    )
    if mismatched.height:
        raise SystemExit("game_id mapping is wrong; not writing")
    dest = OUT
    if maia:
        out = out.join(wanted, on="game_id").drop("White", "Black")
        dest = MAIA_OUT
        dest.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(dest, compression="zstd")
    print(f"wrote {dest} in {time.time() - t0:,.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
