"""
Candidate features for every rated classical game from 2015 on.

Every feature for a game uses only games from earlier months (or the FIDE list
for that month), never the game itself or anything later.

Residuals ("score vs expectation") come from a fixed baseline: the ordered logit
on FIDE rating difference, fitted on 2015 games only.

Per player, at the time of the game:
  form_3m, form_12m      score minus expected, per game, over the last 3 / 12 months
  form_colour_24m        the same over 24 months, only in games with this game's colour
  form_elite_24m         the same, only against opponents rated 2700+
  draw_24m               draws minus expected draws, per game, 24 months
  draw_colour_24m        the same, only with this game's colour
  rep_draw_24m           how drawish the player's openings (ECO) with this colour are
  trend_12m              FIDE standard rating change over 12 months
  age                    years (FIDE birth year)
  games_3m, idle_months  activity
  rapid, blitz           FIDE rapid / blitz rating that month
Per-player averages are shrunk toward zero: sum / (games + K).

Game-level: edge features are White minus Black; draw features add both players.
Match context: is_match (two-player events and World Cup knockouts) and the
White player's lead in that mini-match before the game.

Usage:
  uv run python -m features.player_features
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

from features.outcome_model import fit_ordered_logit, ordered_logit
from features.ratings import FIDE_PLAYERS, OUT_GAMES
from pipeline.classify_format import OUT as CLASSIFIED
from pipeline.classify_format import RATINGS

OUT = Path("data/processed/game_features.parquet")
FIRST_YEAR = 2015
K_FORM, K_DRAW, K_ECO = 20.0, 30.0, 50.0
WINDOWS = {"3m": 3, "12m": 12, "24m": 24}


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def base_games() -> pl.DataFrame:
    games = pl.scan_parquet(OUT_GAMES).filter(pl.col("period") >= FIRST_YEAR * 12)
    meta = pl.scan_parquet(CLASSIFIED).select(
        "game_id", "event_key", "Event", "round_no", "game_no", "ECO", "date"
    )
    return (
        games.join(meta, on="game_id", how="left")
        .with_columns(
            (pl.col("period") // 12).alias("year"),
            pl.date(pl.col("period") // 12, pl.col("period") % 12 + 1, 1).alias("month"),
            pl.col("white_id").cast(pl.Int64, strict=False).alias("white_fid"),
            pl.col("black_id").cast(pl.Int64, strict=False).alias("black_fid"),
            (pl.col("white_r") - pl.col("black_r")).alias("glicko_diff"),
        )
        .collect()
    )


def fide_wide(ids: pl.Series) -> pl.LazyFrame:
    """fide_id, month, standard, rapid, blitz for the given players only."""
    keep = pl.DataFrame({"fide_id": ids.unique().drop_nulls()}).lazy()
    long = pl.scan_parquet(str(RATINGS / "*" / "*.parquet")).join(keep, on="fide_id", how="semi")
    return long.group_by("fide_id", "month").agg(
        pl.col("rating").filter(pl.col("list") == name).first().cast(pl.Float64).alias(name)
        for name in ("standard", "rapid", "blitz")
    )


def attach_fide(g: pl.DataFrame) -> pl.DataFrame:
    wide = fide_wide(pl.concat([g["white_fid"], g["black_fid"]])).collect()
    ago = wide.select(
        "fide_id", pl.col("month").dt.offset_by("12mo"), pl.col("standard").alias("std_12m_ago")
    )
    for side in ("white", "black"):
        g = g.join(
            wide.rename({c: f"{side}_{c}" for c in ("standard", "rapid", "blitz")}),
            left_on=[f"{side}_fid", "month"],
            right_on=["fide_id", "month"],
            how="left",
        ).join(
            ago.rename({"std_12m_ago": f"{side}_std_12m_ago"}),
            left_on=[f"{side}_fid", "month"],
            right_on=["fide_id", "month"],
            how="left",
        )
    return g.with_columns(
        (pl.col("white_standard") - pl.col("black_standard")).alias("fide_diff"),
        ((pl.col("white_standard") + pl.col("black_standard")) / 2).alias("fide_avg"),
    )


def attach_expected(g: pl.DataFrame) -> tuple[pl.DataFrame, list[float]]:
    """Baseline probabilities from a model fitted on 2015 games only (no later information)."""
    fit = g.filter(
        (pl.col("year") == FIRST_YEAR)
        & (pl.col("white_standard") >= 1800)
        & (pl.col("black_standard") >= 1800)
    )
    params = fit_ordered_logit(fit, "fide_diff", "fide_avg")
    rated = pl.col("fide_diff").is_not_null()
    probs = ordered_logit(params, "fide_diff", "fide_avg")
    return g.with_columns(
        [pl.when(rated).then(p).alias(f"base_{p.meta.output_name()}") for p in probs]
    ), params


def eco_draw_rates(g: pl.DataFrame) -> pl.DataFrame:
    """Draw rate per ECO among games with both players 2400+, using only earlier years, shrunk to the mean."""
    strong = g.filter(
        (pl.col("white_standard") >= 2400)
        & (pl.col("black_standard") >= 2400)
        & pl.col("ECO").is_not_null()
    )
    overall = strong["score"].eq(0.5).mean()
    per_year = strong.group_by("ECO", "year").agg(
        pl.len().alias("n"), (pl.col("score") == 0.5).sum().alias("d")
    )
    years = pl.DataFrame(
        {"year": list(range(FIRST_YEAR, g["year"].max() + 1))}, schema={"year": pl.Int32}
    )
    grid = per_year.select("ECO").unique().join(years, how="cross")
    cum = (
        grid.join(
            per_year.with_columns(pl.col("year").cast(pl.Int32)), on=["ECO", "year"], how="left"
        )
        .fill_null(0)
        .sort("ECO", "year")
        .with_columns(pl.col("n").cum_sum().over("ECO"), pl.col("d").cum_sum().over("ECO"))
        # rate usable in year y = counts through y - 1
        .with_columns((pl.col("year") + 1).alias("year"))
    )
    return cum.select(
        "ECO",
        "year",
        ((pl.col("d") + K_ECO * overall) / (pl.col("n") + K_ECO) - overall).alias("eco_draw"),
    )


# --------------------------------------------------------------------------- #
# Per-player history
# --------------------------------------------------------------------------- #
def player_rows(g: pl.DataFrame) -> pl.DataFrame:
    """One row per player per game, from that player's point of view."""
    exp_white = pl.col("base_p_white") + 0.5 * pl.col("base_p_draw")
    rows = []
    for side, opp, sign in (("white", "black", 1.0), ("black", "white", -1.0)):
        me_score = pl.col("score") if sign > 0 else 1.0 - pl.col("score")
        me_exp = exp_white if sign > 0 else 1.0 - exp_white
        rows.append(
            g.select(
                pl.col(f"{side}_id").alias("player_id"),
                "period",
                pl.lit(side).alias("colour"),
                (me_score - me_exp).alias("resid"),
                ((pl.col("score") == 0.5).cast(pl.Float64) - pl.col("base_p_draw")).alias(
                    "draw_res"
                ),
                pl.col(f"{opp}_standard").alias("opp_std"),
                "eco_draw",
            )
        )
    return pl.concat(rows)


def player_months(rows: pl.DataFrame) -> pl.DataFrame:
    """Per player-month sums, then running totals over months (for window differences)."""
    has = pl.col("resid").is_not_null()
    w, b = pl.col("colour") == "white", pl.col("colour") == "black"
    elite = has & (pl.col("opp_std") >= 2700)
    eco = pl.col("eco_draw").is_not_null()
    sums = (
        rows.group_by("player_id", "period")
        .agg(
            pl.len().alias("n_all"),
            has.sum().alias("n_exp"),
            pl.col("resid").sum().alias("s_resid"),
            pl.col("draw_res").sum().alias("s_draw"),
            (has & w).sum().alias("n_exp_w"),
            pl.col("resid").filter(w).sum().alias("s_resid_w"),
            pl.col("draw_res").filter(w).sum().alias("s_draw_w"),
            (has & b).sum().alias("n_exp_b"),
            pl.col("resid").filter(b).sum().alias("s_resid_b"),
            pl.col("draw_res").filter(b).sum().alias("s_draw_b"),
            elite.sum().alias("n_elite"),
            pl.col("resid").filter(elite).sum().alias("s_resid_elite"),
            (eco & w).sum().alias("n_eco_w"),
            pl.col("eco_draw").filter(w).sum().alias("s_eco_w"),
            (eco & b).sum().alias("n_eco_b"),
            pl.col("eco_draw").filter(b).sum().alias("s_eco_b"),
        )
        .sort("player_id", "period")
    )
    cols = [c for c in sums.columns if c not in ("player_id", "period")]
    return sums.with_columns(
        pl.col(c).cast(pl.Float64).cum_sum().over("player_id") for c in cols
    ).with_columns(pl.col("period").alias("last_period"))


def window_sums(keys: pl.DataFrame, cum: pl.DataFrame, months: int) -> pl.DataFrame:
    """For (row, player_id, period): totals over periods [period - months, period - 1]."""
    cols = [c for c in cum.columns if c not in ("player_id", "period", "last_period")]

    def asof(offset: int) -> pl.DataFrame:
        left = keys.with_columns((pl.col("period") - offset).alias("t")).sort("t")
        right = cum.drop("last_period").rename({"period": "t"}).sort("t")
        return left.join_asof(
            right, on="t", by="player_id", strategy="backward", check_sortedness=False
        ).sort("row")

    upto, before = asof(1), asof(months + 1)
    return upto.select(
        "row", *[(pl.col(c).fill_null(0) - before[c].fill_null(0)).alias(c) for c in cols]
    )


def side_features(g: pl.DataFrame, cum: pl.DataFrame, side: str) -> pl.DataFrame:
    keys = g.select(
        pl.int_range(pl.len()).alias("row"), pl.col(f"{side}_id").alias("player_id"), "period"
    )
    out = keys.select("row")
    w = {name: window_sums(keys, cum, m) for name, m in WINDOWS.items()}
    c = "w" if side == "white" else "b"
    out = out.with_columns(
        (w["3m"]["s_resid"] / (w["3m"]["n_exp"] + K_FORM)).alias("form_3m"),
        (w["12m"]["s_resid"] / (w["12m"]["n_exp"] + K_FORM)).alias("form_12m"),
        (w["24m"][f"s_resid_{c}"] / (w["24m"][f"n_exp_{c}"] + K_FORM)).alias("form_colour_24m"),
        (w["24m"]["s_resid_elite"] / (w["24m"]["n_elite"] + K_FORM)).alias("form_elite_24m"),
        (w["24m"]["s_draw"] / (w["24m"]["n_exp"] + K_DRAW)).alias("draw_24m"),
        (w["24m"][f"s_draw_{c}"] / (w["24m"][f"n_exp_{c}"] + K_DRAW)).alias("draw_colour_24m"),
        (w["24m"][f"s_eco_{c}"] / (w["24m"][f"n_eco_{c}"] + K_FORM)).alias("rep_draw_24m"),
        w["3m"]["n_all"].alias("games_3m"),
    )
    last = (
        keys.with_columns((pl.col("period") - 1).alias("t"))
        .sort("t")
        .join_asof(
            cum.select("player_id", pl.col("period").alias("t"), "last_period").sort("t"),
            on="t",
            by="player_id",
            strategy="backward",
            check_sortedness=False,
        )
        .sort("row")
    )
    idle = (keys["period"] - last["last_period"]).fill_null(24).clip(upper_bound=24)
    return out.with_columns(idle.alias("idle_months")).drop("row").rename(lambda n: f"{side}_{n}")


def match_context(g: pl.DataFrame) -> pl.DataFrame:
    """is_match and White's lead in the mini-match before this game."""
    players = pl.concat(
        [
            g.select("event_key", pl.col("white_id").alias("p")),
            g.select("event_key", pl.col("black_id").alias("p")),
        ]
    )
    two_player = (
        players.group_by("event_key")
        .agg(pl.col("p").n_unique().alias("np"), (pl.len() / 2).alias("games"))
        .filter(
            (pl.col("np") == 2) & (pl.col("games") >= 2)
        )  # one game between two players is not a match
    )
    first = pl.min_horizontal("white_id", "black_id")
    g = g.with_columns(
        (
            pl.col("event_key").is_in(two_player["event_key"].implode())
            | (
                pl.col("Event").fill_null("").str.contains("World Cup")
                & pl.col("game_no").is_not_null()
            )
        ).alias("is_match"),
        pl.concat_str(first, pl.max_horizontal("white_id", "black_id"), separator="|").alias(
            "pair"
        ),
        pl.when(pl.col("white_id") == first)
        .then(pl.col("score"))
        .otherwise(1.0 - pl.col("score"))
        .alias("_first_pts"),
    )
    order = ["event_key", "pair", "round_no", "game_no", "date", "game_id"]
    lead_first = (
        (2.0 * pl.col("_first_pts") - 1.0)
        .cum_sum()
        .shift(1)
        .fill_null(0.0)
        .over(["event_key", "pair"], order_by=order[2:])
    )
    return (
        g.with_columns(
            pl.when(pl.col("is_match"))
            .then(pl.when(pl.col("white_id") == first).then(lead_first).otherwise(-lead_first))
            .otherwise(0.0)
            .alias("match_lead"),
        )
        .with_columns(pl.col("match_lead").abs().alias("match_abs_lead"))
        .drop("pair", "_first_pts")
    )


# --------------------------------------------------------------------------- #
# Assemble
# --------------------------------------------------------------------------- #
def build() -> pl.DataFrame:
    g = attach_fide(base_games())
    g, params = attach_expected(g)
    print(f"  baseline (2015 fit): {[round(p, 3) for p in params]}", file=sys.stderr)
    eco = eco_draw_rates(g)
    g = g.join(eco, left_on=["ECO", "year"], right_on=["ECO", "year"], how="left")
    cum = player_months(player_rows(g))
    g = pl.concat(
        [g, side_features(g, cum, "white"), side_features(g, cum, "black")], how="horizontal"
    )
    g = match_context(g)

    births = (
        pl.read_parquet(FIDE_PLAYERS)
        .select("fide_id", "birth_year")
        .filter(pl.col("birth_year") > 1900)
    )
    for side in ("white", "black"):
        g = g.join(
            births.rename({"birth_year": f"{side}_birth"}),
            left_on=f"{side}_fid",
            right_on="fide_id",
            how="left",
        )
        g = g.with_columns((pl.col("year") - pl.col(f"{side}_birth")).alias(f"{side}_age"))

    edge_pairs = {
        "form_3m": ("white_form_3m", "black_form_3m"),
        "form_12m": ("white_form_12m", "black_form_12m"),
        "form_colour_24m": ("white_form_colour_24m", "black_form_colour_24m"),
        "form_elite_24m": ("white_form_elite_24m", "black_form_elite_24m"),
        "games_3m": ("white_games_3m", "black_games_3m"),
        "idle_months": ("white_idle_months", "black_idle_months"),
    }
    return g.with_columns(
        *[(pl.col(a) - pl.col(b)).alias(f"edge_{name}") for name, (a, b) in edge_pairs.items()],
        (
            pl.col("white_standard")
            - pl.col("white_std_12m_ago")
            - (pl.col("black_standard") - pl.col("black_std_12m_ago"))
        ).alias("edge_trend_12m"),
        (pl.col("white_age") - pl.col("black_age")).alias("edge_age"),
        (
            (pl.col("white_age") <= 21).cast(pl.Float64)
            - (pl.col("black_age") <= 21).cast(pl.Float64)
        ).alias("edge_young"),
        (pl.col("white_rapid") - pl.col("black_rapid")).alias("edge_rapid_diff"),
        (pl.col("white_blitz") - pl.col("black_blitz")).alias("edge_blitz_diff"),
        pl.col("match_lead").alias("edge_match_lead"),
        (pl.col("white_draw_24m") + pl.col("black_draw_24m")).alias("draw_draw_24m"),
        (pl.col("white_draw_colour_24m") + pl.col("black_draw_colour_24m")).alias(
            "draw_draw_colour_24m"
        ),
        (pl.col("white_rep_draw_24m") + pl.col("black_rep_draw_24m")).alias("draw_rep_draw_24m"),
        (pl.col("white_games_3m") + pl.col("black_games_3m")).alias("draw_games_3m"),
        ((pl.col("white_age") + pl.col("black_age")) / 2).alias("draw_mean_age"),
        pl.col("is_match").cast(pl.Float64).alias("draw_is_match"),
        pl.col("match_abs_lead").alias("draw_match_abs_lead"),
    )


def main() -> None:
    g = build()
    g.write_parquet(OUT, compression="zstd")
    feats = [c for c in g.columns if c.startswith(("edge_", "draw_"))]
    print(f"Done: {g.height:,} games, {len(feats)} candidate features -> {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
