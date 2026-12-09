"""
Step 4: Glicko-2 ratings from our own game data, one rating period per month.

Only classical games (Step 3) count, after player identity and duplicate removal
(pipeline.players). Every game gets the ratings both players had *before* that
month, so a game's features never use its own result or anything later.

New players start at their first Elo tag (RD 200) when the game has one,
otherwise at 1500 (RD 350). RD grows for every idle month, capped at 350.

Usage:
  uv run python -m features.ratings          # writes the two outputs below
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import polars as pl

from features.glicko2 import (
    DEFAULT_RATING,
    DEFAULT_RD,
    DEFAULT_VOLATILITY,
    SCALE,
    TAU,
    new_volatility,
)
from pipeline.classify_format import RATINGS
from pipeline.players import add_player_ids, dedupe, name_to_fide, resolve_by_rating

CLASSIFIED = Path("data/processed/games_classified.parquet")
FIDE_PLAYERS = Path("data/processed/fide_players.parquet")
OUT_GAMES = Path("data/processed/glicko_games.parquet")
OUT_HISTORY = Path("data/processed/glicko_history.parquet")
START_YEAR = 2005
SEEDED_RD = 200.0
SCORE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def rating_games(classified: pl.LazyFrame, start_year: int = START_YEAR) -> pl.DataFrame:
    """Classical games with a known month and result, player ids, duplicates removed."""
    lf = classified.filter(
        (pl.col("format") == "classical")
        & (pl.col("year") >= start_year)
        & pl.col("month").is_not_null()
        & pl.col("Result").is_in(list(SCORE))
    )
    fide_players = pl.scan_parquet(FIDE_PLAYERS).select(pl.col("fide_id").cast(pl.Utf8), "name")
    standard = pl.scan_parquet(str(RATINGS / "standard" / "*.parquet")).select(
        pl.col("fide_id").cast(pl.Utf8), "month", "rating"
    )
    lf = add_player_ids(lf, name_to_fide(classified))
    lf = dedupe(resolve_by_rating(lf, fide_players, standard))
    return (
        lf.filter(pl.col("white_id") != pl.col("black_id"))
        .select(
            "game_id",
            (pl.col("year").cast(pl.Int32) * 12 + pl.col("month").cast(pl.Int32) - 1).alias(
                "period"
            ),
            "white_id",
            "black_id",
            pl.col("Result").replace_strict(SCORE, return_dtype=pl.Float64).alias("score"),
            pl.col("WhiteElo").alias("white_elo"),
            pl.col("BlackElo").alias("black_elo"),
        )
        .sort("period", "game_id")
        .collect()
    )


def _g(phi: pl.Expr) -> pl.Expr:
    return 1.0 / (1.0 + 3.0 * phi.pow(2) / math.pi**2).sqrt()


def run_period(pre: pl.DataFrame, games: pl.DataFrame, tau: float = TAU) -> pl.DataFrame:
    """One rating period.

    pre:   player_id, r, rd, sigma (pre-period, RD already inflated for idle months)
    games: white_id, black_id, score (white's score)
    returns player_id, r, rd, sigma, n for every player who played.
    """
    long = pl.concat(
        [
            games.select(
                pl.col("white_id").alias("player_id"), pl.col("black_id").alias("opp_id"), "score"
            ),
            games.select(
                pl.col("black_id").alias("player_id"),
                pl.col("white_id").alias("opp_id"),
                (1.0 - pl.col("score")).alias("score"),
            ),
        ]
    )
    me = pre.select(
        "player_id",
        ((pl.col("r") - DEFAULT_RATING) / SCALE).alias("mu"),
        (pl.col("rd") / SCALE).alias("phi"),
        "sigma",
    )
    opp = me.select(
        pl.col("player_id").alias("opp_id"),
        pl.col("mu").alias("mu_j"),
        pl.col("phi").alias("phi_j"),
    )
    terms = (
        long.join(me, on="player_id")
        .join(opp, on="opp_id")
        .with_columns(_g(pl.col("phi_j")).alias("g_j"))
        .with_columns(
            (1.0 / (1.0 + (-pl.col("g_j") * (pl.col("mu") - pl.col("mu_j"))).exp())).alias("e")
        )
    )
    agg = (
        terms.group_by("player_id")
        .agg(
            pl.col("mu").first(),
            pl.col("phi").first(),
            pl.col("sigma").first(),
            (pl.col("g_j").pow(2) * pl.col("e") * (1.0 - pl.col("e"))).sum().alias("v_inv"),
            (pl.col("g_j") * (pl.col("score") - pl.col("e"))).sum().alias("d_sum"),
            pl.len().alias("n"),
        )
        .with_columns((1.0 / pl.col("v_inv")).alias("v"))
        .with_columns((pl.col("v") * pl.col("d_sum")).alias("delta"))
    )

    # The volatility step needs an iterative solve per player; plain Python is fast enough.
    sigma_new = [
        new_volatility(s, p, v, d, tau)
        for s, p, v, d in zip(agg["sigma"], agg["phi"], agg["v"], agg["delta"], strict=True)
    ]
    return (
        agg.with_columns(pl.Series("sigma_new", sigma_new))
        .with_columns((pl.col("phi").pow(2) + pl.col("sigma_new").pow(2)).sqrt().alias("phi_star"))
        .with_columns(
            (1.0 / (1.0 / pl.col("phi_star").pow(2) + 1.0 / pl.col("v")).sqrt()).alias("phi_new")
        )
        .select(
            "player_id",
            (
                (pl.col("mu") + pl.col("phi_new").pow(2) * pl.col("d_sum")) * SCALE + DEFAULT_RATING
            ).alias("r"),
            (pl.col("phi_new") * SCALE).alias("rd"),
            pl.col("sigma_new").alias("sigma"),
            "n",
        )
    )


def _pre_period(state: pl.DataFrame, games: pl.DataFrame, period: int) -> pl.DataFrame:
    """Pre-period ratings for everyone playing this period: inflate returning players, seed new ones."""
    tags = pl.concat(
        [
            games.select(pl.col("white_id").alias("player_id"), pl.col("white_elo").alias("elo")),
            games.select(pl.col("black_id").alias("player_id"), pl.col("black_elo").alias("elo")),
        ]
    )
    players = tags.group_by("player_id").agg(pl.col("elo").drop_nulls().first())
    joined = players.join(state, on="player_id", how="left")
    idle = (period - pl.col("last_period") - 1).clip(lower_bound=0)
    inflated = ((pl.col("rd") / SCALE).pow(2) + idle * pl.col("sigma").pow(2)).sqrt() * SCALE
    return joined.select(
        "player_id",
        pl.when(pl.col("r").is_not_null())
        .then(pl.col("r"))
        .otherwise(pl.col("elo").cast(pl.Float64).fill_null(DEFAULT_RATING))
        .alias("r"),
        pl.when(pl.col("r").is_not_null())
        .then(inflated.clip(upper_bound=DEFAULT_RD))
        .when(pl.col("elo").is_not_null())
        .then(pl.lit(SEEDED_RD))
        .otherwise(pl.lit(DEFAULT_RD))
        .alias("rd"),
        pl.col("sigma").fill_null(DEFAULT_VOLATILITY),
    )


def run_glicko(games: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Returns (per-game pre-game ratings, per player-period post-period ratings)."""
    state = pl.DataFrame(
        schema={
            "player_id": pl.Utf8,
            "r": pl.Float64,
            "rd": pl.Float64,
            "sigma": pl.Float64,
            "last_period": pl.Int32,
        }
    )
    pre_game, history = [], []
    periods = games["period"].unique().sort().to_list()
    for i, period in enumerate(periods):
        g = games.filter(pl.col("period") == period)
        pre = _pre_period(state, g, period)
        pre_game.append(
            g.select("game_id", "period", "white_id", "black_id", "score")
            .join(
                pre.rename(
                    {
                        "player_id": "white_id",
                        "r": "white_r",
                        "rd": "white_rd",
                        "sigma": "white_sigma",
                    }
                ),
                on="white_id",
            )
            .join(
                pre.rename(
                    {
                        "player_id": "black_id",
                        "r": "black_r",
                        "rd": "black_rd",
                        "sigma": "black_sigma",
                    }
                ),
                on="black_id",
            )
        )
        post = run_period(pre, g.select("white_id", "black_id", "score")).with_columns(
            pl.lit(period, pl.Int32).alias("last_period")
        )
        history.append(post.rename({"last_period": "period"}))
        state = pl.concat(
            [state.join(post, on="player_id", how="anti"), post.drop("n")], how="vertical_relaxed"
        )
        if i % 24 == 0:
            print(
                f"  {period // 12}-{period % 12 + 1:02d}  {g.height:>7,} games  {state.height:>8,} players",
                file=sys.stderr,
            )
    return pl.concat(pre_game), pl.concat(history)


def main() -> None:
    games = rating_games(pl.scan_parquet(CLASSIFIED))
    print(f"{games.height:,} classical games, {games['period'].n_unique()} months", file=sys.stderr)
    pre_game, history = run_glicko(games)
    pre_game.write_parquet(OUT_GAMES, compression="zstd")
    history.with_columns(
        (pl.col("period") // 12).alias("year"), (pl.col("period") % 12 + 1).alias("month")
    ).write_parquet(OUT_HISTORY, compression="zstd")
    print(f"Done: {OUT_GAMES}, {OUT_HISTORY}", file=sys.stderr)


if __name__ == "__main__":
    main()
