"""
Step 4 sanity checks: do our classical Glicko-2 ratings look like FIDE's?

Usage:
  uv run python -m features.ratings_report > reports/03_glicko.md
"""

from __future__ import annotations

from datetime import date

import polars as pl

from features.ratings import OUT_GAMES, OUT_HISTORY
from pipeline.audit import GUKESH, SINDAROV, configure_tables
from pipeline.classify_format import RATINGS

AS_OF = (2025, 12)  # rating state at the end of this month
ACTIVE_MONTHS = 12
MAX_RD = 100.0


def latest_state(history: pl.DataFrame, year: int, month: int) -> pl.DataFrame:
    """Each player's most recent post-period rating up to (year, month)."""
    cutoff = year * 12 + month - 1
    return (
        history.filter(pl.col("period") <= cutoff)
        .sort("period")
        .group_by("player_id")
        .agg(pl.all().last(), pl.col("n").sum().alias("games_total"))
        .with_columns((cutoff - pl.col("period")).alias("months_idle"))
    )


def fide_standard(month: date) -> pl.DataFrame:
    return (
        pl.scan_parquet(str(RATINGS / "standard" / f"{month:%Y-%m}.parquet"))
        .select(pl.col("fide_id").cast(pl.Utf8).alias("player_id"), pl.col("rating").alias("fide"))
        .collect()
    )


def main() -> None:
    configure_tables()
    history = pl.read_parquet(OUT_HISTORY)
    games = pl.read_parquet(OUT_GAMES)
    names = pl.read_parquet("data/processed/fide_players.parquet").select(
        pl.col("fide_id").cast(pl.Utf8).alias("player_id"), "name"
    )

    print("# Step 4: classical Glicko-2 ratings\n")
    print(
        f"{games.height:,} classical games (2005+, duplicates removed), "
        f"{history['player_id'].n_unique():,} players, {history['period'].n_unique()} monthly periods.\n"
    )

    y, m = AS_OF
    state = latest_state(history, y, m).join(names, on="player_id", how="left")
    active = state.filter((pl.col("months_idle") < ACTIVE_MONTHS) & (pl.col("rd") <= MAX_RD))
    fide = fide_standard(date(y, m, 1))

    print(f"## Top 20 by classical Glicko-2, end of {y}-{m:02d}\n")
    print(
        f"Active = played in the last {ACTIVE_MONTHS} months and RD ≤ {MAX_RD:.0f}. "
        f"`fide` = FIDE standard rating on the {y}-{m:02d} list.\n"
    )
    top = (
        active.join(fide, on="player_id", how="left")
        .sort("r", descending=True)
        .head(20)
        .with_row_index("rank", 1)
        .select(
            "rank",
            "name",
            pl.col("r").round(0),
            pl.col("rd").round(0),
            "fide",
            "games_total",
            "months_idle",
        )
    )
    print(top)

    print("\n## Agreement with FIDE among active players rated 2600+ by FIDE\n")
    both = active.join(fide, on="player_id").filter(pl.col("fide") >= 2600)
    print(
        both.select(
            pl.len().alias("players"),
            pl.corr("r", "fide").round(3).alias("correlation"),
            (pl.col("r") - pl.col("fide")).mean().round(1).alias("mean_diff"),
            (pl.col("r") - pl.col("fide")).abs().median().round(1).alias("median_abs_diff"),
        )
    )
    fide_top20 = set(
        fide.join(active.select("player_id"), on="player_id")
        .sort("fide", descending=True)
        .head(20)["player_id"]
    )
    overlap = len(fide_top20 & set(active.sort("r", descending=True).head(20)["player_id"]))
    print(
        f"\nOverlap between our active top 20 and FIDE's top 20 (same active players): {overlap}/20"
    )

    print("\n## Finalists: classical Glicko-2 vs FIDE standard, every 6 months\n")
    rows = []
    for yy in range(2019, 2027):
        for mm in (1, 7):
            if (yy, mm) > (2026, 11):
                continue
            st = latest_state(history, yy, mm).filter(pl.col("player_id").is_in([GUKESH, SINDAROV]))
            fd = fide_standard(date(yy, mm, 1))
            rows.append(
                st.join(fd, on="player_id", how="left").with_columns(
                    pl.lit(f"{yy}-{mm:02d}").alias("as_of")
                )
            )
    traj = pl.concat(rows).with_columns(
        pl.when(pl.col("player_id") == GUKESH)
        .then(pl.lit("Gukesh"))
        .otherwise(pl.lit("Sindarov"))
        .alias("player")
    )
    print(
        traj.pivot(on="player", index="as_of", values=["r", "fide"])
        .with_columns(pl.col("^r_.*$").round(0))
        .sort("as_of")
    )

    print("\n## Finalists now (latest month in the data)\n")
    last = history["period"].max()
    now = latest_state(history, last // 12, last % 12 + 1).filter(
        pl.col("player_id").is_in([GUKESH, SINDAROV])
    )
    print(
        now.join(names, on="player_id").select(
            "name",
            pl.col("r").round(1),
            pl.col("rd").round(1),
            pl.col("sigma").round(4),
            "games_total",
            "months_idle",
        )
    )


if __name__ == "__main__":
    main()
