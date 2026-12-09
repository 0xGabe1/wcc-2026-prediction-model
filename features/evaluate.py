"""
Step 5: how well do FIDE Elo and our Glicko-2 predict elite classical results?

Elite = both players rated >= 2600 on that month's FIDE standard list (2015+,
when the monthly lists start). Time-based splits only:
  train 2015-2021, validate 2022-2023 (choose the FIDE/Glicko blend),
  refit on 2015-2023, test 2024 onwards.

Usage:
  uv run python -m features.evaluate > reports/04_model_comparison.md
"""

from __future__ import annotations

import polars as pl

from features.outcome_model import brier, elo_formula, fit_ordered_logit, log_loss, ordered_logit
from features.ratings import OUT_GAMES, OUT_HISTORY
from pipeline.audit import GUKESH, SINDAROV, configure_tables
from pipeline.classify_format import RATINGS

ELITE = 2600
GLICKO_OFFSET = 0.0  # only differences enter the models, so no offset is needed
TRAIN_END, VALID_END = 2021, 2023
BLENDS = (0.0, 0.25, 0.5, 0.75, 1.0)  # weight on FIDE diff; the rest on Glicko diff


def fide_lists(min_rating: int = 0) -> pl.LazyFrame:
    # Filter before casting IDs to text: the full lists are ~80M rows.
    return (
        pl.scan_parquet(str(RATINGS / "standard" / "*.parquet"))
        .filter(pl.col("rating") >= min_rating)
        .select(pl.col("fide_id").cast(pl.Utf8), "month", pl.col("rating").cast(pl.Float64))
    )


def dataset(min_rating: int = ELITE) -> pl.DataFrame:
    """Rated classical games with both players' FIDE rating (game month) and pre-month Glicko."""
    games = (
        pl.scan_parquet(OUT_GAMES)
        .filter(pl.col("period") >= 2015 * 12)
        .with_columns(
            pl.date(pl.col("period") // 12, pl.col("period") % 12 + 1, 1).alias("month"),
            (pl.col("period") // 12).alias("year"),
        )
    )
    lists = fide_lists(min_rating)
    return (
        games.join(
            lists.rename({"fide_id": "white_id", "rating": "white_fide"}), on=["white_id", "month"]
        )
        .join(
            lists.rename({"fide_id": "black_id", "rating": "black_fide"}), on=["black_id", "month"]
        )
        .filter((pl.col("white_fide") >= min_rating) & (pl.col("black_fide") >= min_rating))
        .with_columns(
            (pl.col("white_fide") - pl.col("black_fide")).alias("fide_diff"),
            ((pl.col("white_fide") + pl.col("black_fide")) / 2).alias("fide_avg"),
            (pl.col("white_r") - pl.col("black_r")).alias("glicko_diff"),
        )
        .collect()
    )


def with_blend(df: pl.DataFrame, w: float) -> pl.DataFrame:
    return df.with_columns(
        (w * pl.col("fide_diff") + (1 - w) * pl.col("glicko_diff")).alias("blend_diff")
    )


def score_model(name: str, test: pl.DataFrame, probs: list[pl.Expr]) -> dict:
    p = test.select("score", *probs)
    return {
        "model": name,
        "games": p.height,
        "log_loss": round(log_loss(p), 4),
        "brier": round(brier(p), 4),
    }


def compare(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, float, list[float]]:
    train = df.filter(pl.col("year") <= TRAIN_END)
    valid = df.filter(pl.col("year").is_between(TRAIN_END + 1, VALID_END))
    fit_set = df.filter(pl.col("year") <= VALID_END)
    test = df.filter(pl.col("year") > VALID_END)

    # Choose the FIDE/Glicko blend weight on the validation years.
    blend_rows = []
    for w in BLENDS:
        params = fit_ordered_logit(with_blend(train, w), "blend_diff", "fide_avg")
        blend_rows.append(
            {
                "fide_weight": w,
                "valid_log_loss": round(
                    log_loss(
                        with_blend(valid, w).select(
                            "score", *ordered_logit(params, "blend_diff", "fide_avg")
                        )
                    ),
                    5,
                ),
            }
        )
    blends = pl.DataFrame(blend_rows)
    best_w = blends.sort("valid_log_loss")["fide_weight"][0]

    rates = fit_set.select(
        (pl.col("score") == 1.0).mean().alias("w"),
        (pl.col("score") == 0.5).mean().alias("d"),
        (pl.col("score") == 0.0).mean().alias("b"),
    ).row(0)
    fide_params = fit_ordered_logit(fit_set, "fide_diff", "fide_avg")
    glicko_params = fit_ordered_logit(fit_set, "glicko_diff", "fide_avg")
    blend_params = fit_ordered_logit(with_blend(fit_set, best_w), "blend_diff", "fide_avg")
    results = pl.DataFrame(
        [
            score_model(
                "Base rates (no ratings)",
                test,
                [
                    pl.lit(rates[0]).alias("p_white"),
                    pl.lit(rates[1]).alias("p_draw"),
                    pl.lit(rates[2]).alias("p_black"),
                ],
            ),
            score_model(
                "FIDE Elo formula + constant draw rate", test, elo_formula(rates[1], "fide_diff")
            ),
            score_model(
                "Ordered logit: FIDE diff",
                test,
                ordered_logit(fide_params, "fide_diff", "fide_avg"),
            ),
            score_model(
                "Ordered logit: Glicko-2 diff",
                test,
                ordered_logit(glicko_params, "glicko_diff", "fide_avg"),
            ),
            score_model(
                f"Ordered logit: blend (FIDE weight {best_w})",
                with_blend(test, best_w),
                ordered_logit(blend_params, "blend_diff", "fide_avg"),
            ),
        ]
    )
    return results, blends, best_w, blend_params


def draw_rates(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    by_year = (
        df.group_by("year")
        .agg(
            pl.len().alias("games"),
            (pl.col("score") == 1.0).mean().round(3).alias("white_win"),
            (pl.col("score") == 0.5).mean().round(3).alias("draw"),
            (pl.col("score") == 0.0).mean().round(3).alias("black_win"),
        )
        .sort("year")
    )
    by_level = (
        df.with_columns(((pl.col("fide_avg") // 50) * 50).cast(pl.Int32).alias("avg_band"))
        .group_by("avg_band")
        .agg(
            pl.len().alias("games"),
            (pl.col("score") == 0.5).mean().round(3).alias("draw"),
            (pl.col("score") == 1.0).mean().round(3).alias("white_win"),
            (pl.col("score") == 0.0).mean().round(3).alias("black_win"),
        )
        .sort("avg_band")
    )
    return by_year, by_level


def finalist_form(w: float, params: list[float], since_year: int = 2024) -> pl.DataFrame:
    """Each finalist's classical score vs the model's expectation (all opponents rated 2400+)."""
    df = (
        with_blend(dataset(min_rating=2400).filter(pl.col("year") >= since_year), w)
        .with_columns(ordered_logit(params, "blend_diff", "fide_avg"))
        .with_columns((pl.col("p_white") + 0.5 * pl.col("p_draw")).alias("exp_white"))
    )
    rows = []
    for pid, name in ((GUKESH, "Gukesh"), (SINDAROV, "Sindarov")):
        for colour, mine, exp in (
            ("white", pl.col("score"), pl.col("exp_white")),
            ("black", 1 - pl.col("score"), 1 - pl.col("exp_white")),
        ):
            part = df.filter(pl.col(f"{colour}_id") == pid)
            rows.append(
                part.select(
                    pl.lit(name).alias("player"),
                    pl.lit(colour).alias("colour"),
                    pl.len().alias("games"),
                    mine.sum().alias("points"),
                    exp.sum().round(1).alias("expected"),
                    (mine.sum() - exp.sum()).round(1).alias("over_expected"),
                    (pl.col("score") == 0.5).mean().round(3).alias("draw_rate"),
                )
            )
    return pl.concat(rows)


def head_to_head_preview(w: float, params: list[float]) -> pl.DataFrame:
    """Per-game probabilities for Gukesh v Sindarov with each colour, from current ratings."""
    history = pl.read_parquet(OUT_HISTORY)
    latest = history.sort("period").group_by("player_id").agg(pl.col("r").last())
    glicko = dict(latest.filter(pl.col("player_id").is_in([GUKESH, SINDAROV])).iter_rows())
    newest = fide_lists().select(pl.col("month").max()).collect().item()
    fide = dict(
        fide_lists()
        .filter((pl.col("month") == newest) & pl.col("fide_id").is_in([GUKESH, SINDAROV]))
        .select("fide_id", "rating")
        .collect()
        .iter_rows()
    )
    rows = []
    for white, black, label in (
        (GUKESH, SINDAROV, "Gukesh White"),
        (SINDAROV, GUKESH, "Sindarov White"),
    ):
        rows.append(
            {
                "game": label,
                "fide_diff": fide[white] - fide[black],
                "glicko_diff": glicko[white] - glicko[black],
                "fide_avg": (fide[white] + fide[black]) / 2,
            }
        )
    df = with_blend(pl.DataFrame(rows), w).with_columns(
        ordered_logit(params, "blend_diff", "fide_avg")
    )
    return df.select(
        "game",
        pl.col("fide_diff").round(0),
        pl.col("glicko_diff").round(0),
        *[pl.col(c).round(3) for c in ("p_white", "p_draw", "p_black")],
    ), newest


def main() -> None:
    configure_tables()
    df = dataset()
    print("# Step 5: predicting elite classical results\n")
    print(
        f"Elite = both players FIDE ≥ {ELITE} on that month's list. {df.height:,} games, "
        f"{df['year'].min()}–{df['year'].max()}. Train ≤{TRAIN_END}, validate {TRAIN_END + 1}–{VALID_END}, "
        f"refit ≤{VALID_END}, test >{VALID_END}.\n"
    )

    results, blends, best_w, params = compare(df)
    print("## Test-set scores (lower is better)\n")
    print(results)
    print("\n## Choosing the FIDE / Glicko blend (validation years)\n")
    print(blends)
    print("\n## Fitted blend model (2015–2023)\n")
    print(
        pl.DataFrame(
            {"param": ["white_adv", "beta", "k0", "k1"], "value": [round(p, 4) for p in params]}
        )
    )

    by_year, by_level = draw_rates(df)
    print("\n## Elite classical results by year\n")
    print(by_year)
    print("\n## By average FIDE rating\n")
    print(by_level)

    print("\n## Finalists' classical form since 2024 (opponents 2400+)\n")
    print("`expected` uses the blend model and each game's pre-game ratings.\n")
    print(finalist_form(best_w, params))

    preview, as_of = head_to_head_preview(best_w, params)
    print(
        f"\n## Preview: one classical game, Gukesh v Sindarov (FIDE list {as_of:%Y-%m}, latest Glicko)\n"
    )
    print("Not the match model: no form, colour history or match dynamics yet.\n")
    print(preview)


if __name__ == "__main__":
    main()
