"""
Parse FIDE rating-list TXT files (fixed-width) into Parquet.

Column positions are read from each file's own header line, because the layout
has changed over the years (e.g. an FOA column was added, and the rating column
is named after the month: JAN15, OCT26, ...).

Two inputs:
  * monthly lists  data/raw/fide_lists/{standard,rapid,blitz}/*.zip
      -> data/processed/fide_ratings/{list}/{YYYY-MM}.parquet
         (fide_id, month, list, rating, games, k), rated players only
  * the combined snapshot data/raw/players_list_foa.txt
      -> data/processed/fide_players.parquet (identity + current ratings)

Usage:
  uv run python -m pipeline.fide_list monthly
  uv run python -m pipeline.fide_list players
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import zipfile
from datetime import date
from pathlib import Path

import polars as pl

from pipeline.fide_download import LISTS, MONTHS

RAW_LISTS = Path("data/raw/fide_lists")
SNAPSHOT = Path("data/raw/players_list_foa.txt")
OUT_RATINGS = Path("data/processed/fide_ratings")
OUT_PLAYERS = Path("data/processed/fide_players.parquet")

# "ID Number" is the only header label containing a space.
HEADER_TOKEN_RE = re.compile(r"ID Number|\S+")
MONTH_COL_RE = re.compile(r"^[A-Z]{3}\d{2}$")
FILE_RE = re.compile(r"^(standard|rapid|blitz)_([a-z]{3})(\d{2})frl\.zip$")


def column_spans(header: str) -> dict[str, tuple[int, int | None]]:
    """Map each header label to its (start, end) slice; the last column runs to end of line."""
    tokens = [(m.group(), m.start()) for m in HEADER_TOKEN_RE.finditer(header)]
    spans: dict[str, tuple[int, int | None]] = {}
    for i, (label, start) in enumerate(tokens):
        end = tokens[i + 1][1] if i + 1 < len(tokens) else None
        spans[label] = (start, end)
    return spans


def parse_fixed_width(text: str) -> pl.DataFrame:
    """Split a fixed-width list into string columns named after the header labels."""
    lines = text.splitlines()
    spans = column_spans(lines[0])
    rows = pl.DataFrame({"line": [ln for ln in lines[1:] if ln.strip()]})
    return rows.select(
        pl.col("line").str.slice(start, None if end is None else end - start).str.strip_chars().alias(label)
        for label, (start, end) in spans.items()
    )


def _int(col: str, dtype: pl.DataType) -> pl.Expr:
    return pl.col(col).replace("", None).cast(dtype, strict=False)


def month_from_file(path: Path) -> tuple[str, date]:
    """'standard_jan15frl.zip' -> ('standard', 2015-01-01)."""
    m = FILE_RE.match(path.name)
    if not m:
        raise ValueError(f"unexpected file name: {path.name}")
    list_type, mon, yy = m.groups()
    return list_type, date(2000 + int(yy), MONTHS.index(mon) + 1, 1)


def monthly_ratings(text: str, list_type: str, month: date) -> pl.DataFrame:
    """One monthly list -> (fide_id, month, list, rating, games, k) for rated players."""
    df = parse_fixed_width(text)
    rating_col = next(c for c in df.columns if MONTH_COL_RE.match(c))
    return (
        df.select(
            _int("ID Number", pl.Int64).alias("fide_id"),
            pl.lit(month).alias("month"),
            pl.lit(list_type).cast(pl.Categorical).alias("list"),
            _int(rating_col, pl.Int16).alias("rating"),
            _int("Gms", pl.Int16).alias("games"),
            _int("K", pl.Int8).alias("k"),
        )
        .filter(pl.col("fide_id").is_not_null() & (pl.col("rating") > 0))
    )


def players_snapshot(text: str) -> pl.DataFrame:
    """Combined FOA snapshot -> player identity plus current standard/rapid/blitz ratings."""
    df = parse_fixed_width(text)
    return df.select(
        _int("ID Number", pl.Int64).alias("fide_id"),
        pl.col("Name").alias("name"),
        pl.col("Fed").alias("fed"),
        pl.col("Sex").alias("sex"),
        pl.col("Tit").replace("", None).alias("title"),
        _int("B-day", pl.Int16).alias("birth_year"),
        _int("SRtng", pl.Int16).alias("standard"),
        _int("RRtng", pl.Int16).alias("rapid"),
        _int("BRtng", pl.Int16).alias("blitz"),
        # 'i' = inactive, 'w' = woman; inactive players keep their last rating.
        pl.col("Flag").str.contains("i").alias("inactive"),
    ).filter(pl.col("fide_id").is_not_null())


def read_zip_text(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".txt"))
        return io.TextIOWrapper(zf.open(name), encoding="utf-8", errors="replace").read()


def build_monthly(raw: Path, out: Path) -> None:
    for list_type in LISTS:
        for path in sorted((raw / list_type).glob("*.zip")):
            _, month = month_from_file(path)
            dest = out / list_type / f"{month:%Y-%m}.parquet"
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            df = monthly_ratings(read_zip_text(path), list_type, month)
            df.write_parquet(dest, compression="zstd")
            print(f"  {list_type:8s} {month:%Y-%m}  {df.height:>9,} rated players", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["monthly", "players"])
    a = ap.parse_args()
    if a.what == "monthly":
        build_monthly(RAW_LISTS, OUT_RATINGS)
    else:
        df = players_snapshot(SNAPSHOT.read_text(encoding="utf-8", errors="replace"))
        OUT_PLAYERS.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(OUT_PLAYERS, compression="zstd")
        print(f"Done: {df.height:,} players -> {OUT_PLAYERS}", file=sys.stderr)


if __name__ == "__main__":
    main()
