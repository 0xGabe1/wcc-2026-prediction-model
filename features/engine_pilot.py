"""
Engine-accuracy pilot: is a player's recent move quality predictive beyond FIDE rating?

Players: Gukesh, Sindarov and the most active elite players (most classical games
with both players >= 2600 since 2024). Games: all their classical games from 2024
on, any opponent. Prior accuracy for a game = the player's mean over games in the
previous 12 calendar months (earlier months only).

Usage:
  uv run python -m features.engine_pilot run      # Stockfish, resumable
  uv run python -m features.engine_pilot report > reports/09_engine_pilot.md
"""

from __future__ import annotations

import math
import sys

import numpy as np
import polars as pl

from features import engine
from features import player_features as pf
from features.feature_tests import improvement
from features.outcome_model import fit_ordered_logit, game_log_loss, ordered_logit
from models.wcc_match.game_model import GUKESH, SINDAROV, classical_games
from pipeline.audit import configure_tables

N_PLAYERS = 40
FROM_YEAR = 2024
MOVES = "data/processed/moves.parquet"
WORKERS = 9
TEST_FROM = 2025
WINDOW = 12  # months
MIN_PRIOR = 8  # games in the window
MEASURES = ["accuracy", "acpl", "blunder_rate"]


def pilot_players(features: pl.DataFrame) -> list[str]:
    elite = features.filter(
        (pl.col("white_standard") >= 2600)
        & (pl.col("black_standard") >= 2600)
        & (pl.col("year") >= FROM_YEAR)
    )
    counts = (
        pl.concat(
            [
                elite.select(pl.col("white_id").alias("id")),
                elite.select(pl.col("black_id").alias("id")),
            ]
        )
        .group_by("id")
        .len()
        .sort(["len", "id"], descending=[True, False])
    )
    top = [i for i in counts["id"].to_list() if i not in (GUKESH, SINDAROV)][: N_PLAYERS - 2]
    return [GUKESH, SINDAROV, *top]


def pilot_games(features: pl.DataFrame) -> pl.DataFrame:
    players = pilot_players(features)
    games = features.filter(
        (pl.col("year") >= FROM_YEAR)
        & (pl.col("white_id").is_in(players) | pl.col("black_id").is_in(players))
    )
    return games.join(pl.read_parquet(MOVES).select("game_id", "movetext"), on="game_id")


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def player_rows(games: pl.DataFrame) -> pl.DataFrame:
    """One row per (game, side): player, opponent, ratings, score, engine measures and FIDE-expected score."""

    def side(me: str, opp: str, score: pl.Expr, expected: pl.Expr) -> pl.DataFrame:
        return games.select(
            "game_id",
            "period",
            "year",
            pl.col(f"{me}_id").alias("player"),
            pl.col(f"{opp}_id").alias("opponent"),
            pl.lit(me == "white").alias("is_white"),
            pl.col(f"{me}_standard").alias("rating"),
            pl.col(f"{opp}_standard").alias("opp_rating"),
            pl.col(f"{me}_age").alias("age"),
            pl.col(f"{me}_form_12m").alias("form_12m"),
            score.alias("score"),
            expected.alias("expected"),
            pl.col(f"{me}_accuracy").alias("accuracy"),
            pl.col(f"{me}_acpl").alias("acpl"),
            (pl.col(f"{me}_blunders") / pl.col(f"{me}_moves")).alias("blunder_rate"),
            pl.col(f"{opp}_accuracy").alias("opp_accuracy"),
        )

    exp_white = pl.col("p_white") + 0.5 * pl.col("p_draw")
    return pl.concat(
        [
            side("white", "black", pl.col("score"), exp_white),
            side("black", "white", 1.0 - pl.col("score"), 1.0 - exp_white),
        ]
    )


def prior_means(rows: pl.DataFrame, players: list[str]) -> pl.DataFrame:
    """For each pilot player's game: mean of their measures over the previous WINDOW months (earlier months only)."""
    mine = rows.filter(pl.col("player").is_in(players))
    hist = mine.select("player", pl.col("period").alias("h_period"), *MEASURES)
    return (
        mine.select("game_id", "player", "period")
        .join(hist, on="player")
        .filter(
            (pl.col("h_period") < pl.col("period"))
            & (pl.col("h_period") >= pl.col("period") - WINDOW)
        )
        .group_by("game_id", "player")
        .agg(
            pl.len().alias("prior_games"), *[pl.col(m).mean().alias(f"prior_{m}") for m in MEASURES]
        )
        .filter(pl.col("prior_games") >= MIN_PRIOR)
    )


def ols_clustered(
    y: np.ndarray, x: np.ndarray, clusters: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and cluster-robust standard errors (a game appears twice when both players are in the pilot)."""
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    resid = y - x @ beta
    meat = np.zeros((x.shape[1], x.shape[1]))
    order = np.argsort(clusters, kind="stable")
    xs, rs, cs = x[order], resid[order], clusters[order]
    bounds = np.flatnonzero(np.diff(cs)) + 1
    for xg, rg in zip(np.split(xs, bounds), np.split(rs, bounds), strict=True):
        u = xg.T @ rg
        meat += np.outer(u, u)
    cov = xtx_inv @ meat @ xtx_inv
    return beta, np.sqrt(np.diag(cov))


def zscore(s: pl.Series) -> pl.Series:
    return (s - s.mean()) / s.std()


def regression_table(df: pl.DataFrame, predictors: list[str]) -> pl.DataFrame:
    """score - FIDE-expected score, regressed on standardised predictors (+ own rating as a control)."""
    cols = ["rating", *predictors]
    x = np.column_stack([np.ones(df.height), *[zscore(df[c]).to_numpy() for c in cols]])
    y = (df["score"] - df["expected"]).to_numpy()
    beta, se = ols_clustered(y, x, df["game_id"].to_numpy())
    return pl.DataFrame(
        {
            "term": ["intercept", *cols],
            "pp_per_sd": np.round(beta * 100, 2),
            "se": np.round(se * 100, 2),
            "t": np.round(beta / se, 2),
        }
    )


def edge_test(prior: pl.DataFrame, games: pl.DataFrame) -> tuple[pl.DataFrame, int, int]:
    """Ordered logit FIDE-only vs + prior-accuracy gap, games with both players' prior accuracy: train 2025, test 2026."""
    w = prior.select(
        "game_id", pl.col("player").alias("white_id"), pl.col("prior_accuracy").alias("w_acc")
    )
    b = prior.select(
        "game_id", pl.col("player").alias("black_id"), pl.col("prior_accuracy").alias("b_acc")
    )
    df = (
        games.join(w, on=["game_id", "white_id"])
        .join(b, on=["game_id", "black_id"])
        .with_columns((pl.col("w_acc") - pl.col("b_acc")).alias("edge_acc"))
    )
    train, test = df.filter(pl.col("year") == TEST_FROM), df.filter(pl.col("year") > TEST_FROM)
    if min(train.height, test.height) < 50:
        return (
            pl.DataFrame({"note": ["too few games with both players' prior accuracy"]}),
            train.height,
            test.height,
        )
    m, s = train["edge_acc"].mean(), train["edge_acc"].std()
    train, test = (
        d.with_columns(((pl.col("edge_acc") - m) / s).alias("edge_acc")) for d in (train, test)
    )
    base = fit_ordered_logit(train, "fide_diff", "fide_avg")
    full = fit_ordered_logit(train, "fide_diff", "fide_avg", ["edge_acc"])
    lb = (
        test.select("score", *ordered_logit(base, "fide_diff", "fide_avg"))
        .select(game_log_loss())
        .to_series()
    )
    lf = (
        test.select("score", *ordered_logit(full, "fide_diff", "fide_avg", ["edge_acc"]))
        .select(game_log_loss())
        .to_series()
    )
    imp = improvement(lb, lf)
    out = pl.DataFrame(
        [
            {
                "model": "FIDE only",
                "log_loss": round(lb.mean(), 4),
                "edge_acc_coef": None,
                "vs_fide_x1000": "—",
            },
            {
                "model": "FIDE + prior-accuracy gap",
                "log_loss": round(lf.mean(), 4),
                "edge_acc_coef": round(full[4], 3),
                "vs_fide_x1000": "{improvement:.1f} ({ci_low:.1f} to {ci_high:.1f})".format(
                    **{k: x * 1000 for k, x in imp.items()}
                ),
            },
        ]
    )
    return out, train.height, test.height


def report(features: pl.DataFrame) -> None:
    configure_tables()
    players = pilot_players(features)
    measures = engine.measures()
    base = fit_ordered_logit(
        classical_games().filter(pl.col("year") < TEST_FROM), "fide_diff", "fide_avg"
    )
    games = features.join(measures, on="game_id").with_columns(
        ordered_logit(base, "fide_diff", "fide_avg")
    )
    rows = player_rows(games).filter(pl.col("accuracy").is_not_null())
    names = dict(
        pl.read_parquet(pf.FIDE_PLAYERS)
        .select(pl.col("fide_id").cast(pl.Utf8), "name")
        .filter(pl.col("fide_id").is_in(players))
        .iter_rows()
    )

    print("# Engine-accuracy pilot\n")
    print(
        f"Stockfish 19, {engine.NODES:,} nodes per position, positions from move {engine.START_PLY // 2 + 1} "
        f"onward. {len(players)} players (Gukesh, Sindarov and the most active elite players since "
        f"{FROM_YEAR}); all their classical games from {FROM_YEAR}: {measures.height:,} games analysed.\n"
    )
    print(
        "Accuracy = Lichess-style mean move accuracy (0–100). ACPL = average centipawn loss. "
        f"Blunder = a move losing ≥ {engine.BLUNDER_WP:g} points of winning chance.\n"
    )

    print("## 1. Sanity check: accuracy by rating (all analysed player-games)\n")
    band = (pl.col("rating") // 100 * 100).clip(2300, 2800)
    print(
        rows.filter(pl.col("rating").is_not_null())
        .group_by(band.alias("rating_band"))
        .agg(
            pl.len().alias("player_games"),
            pl.col("accuracy").mean().round(1),
            pl.col("acpl").mean().round(1),
            (pl.col("blunder_rate") * 100).mean().round(2).alias("blunders_per_100"),
        )
        .sort("rating_band")
    )
    corr = rows.select(
        pl.corr("accuracy", "rating").round(3).alias("accuracy~own_rating"),
        pl.corr("accuracy", "opp_rating").round(3).alias("accuracy~opp_rating"),
        pl.corr("accuracy", "opp_accuracy").round(3).alias("accuracy~opp_accuracy"),
        pl.corr("accuracy", "score").round(3).alias("accuracy~score_same_game"),
    )
    print("\nCorrelations (same game, so the last one is *not* usable for prediction):\n")
    print(corr)

    print("\n## 2. Pilot players: accuracy by year\n")
    per = (
        rows.filter(pl.col("player").is_in(players))
        .group_by("player", "year")
        .agg(
            pl.len().alias("games"),
            pl.col("accuracy").mean().round(1),
            pl.col("acpl").mean().round(1),
            (pl.col("blunder_rate") * 100).mean().round(2).alias("blunders_per_100"),
            ((pl.col("score") - pl.col("expected")) * 100)
            .mean()
            .round(1)
            .alias("score_vs_fide_pp"),
        )
        .with_columns(
            pl.col("player").replace_strict(names, default=pl.col("player")).alias("name")
        )
    )
    print(
        per.filter(pl.col("player").is_in([GUKESH, SINDAROV])).sort("name", "year").drop("player")
    )
    print("\nAll pilot players, 2024–26 pooled, sorted by accuracy:\n")
    pooled = (
        rows.filter(pl.col("player").is_in(players))
        .sort("period")
        .group_by("player")
        .agg(
            pl.len().alias("games"),
            pl.col("rating").drop_nulls().last().alias("latest_rating"),
            pl.col("age").drop_nulls().last(),
            pl.col("accuracy").mean().round(2),
            pl.col("acpl").mean().round(1),
            ((pl.col("score") - pl.col("expected")) * 100)
            .mean()
            .round(1)
            .alias("score_vs_fide_pp"),
        )
        .with_columns(
            pl.col("player").replace_strict(names, default=pl.col("player")).alias("name")
        )
        .sort("accuracy", descending=True)
    )
    print(
        pooled.select(
            "name", "games", "latest_rating", "age", "accuracy", "acpl", "score_vs_fide_pp"
        )
    )

    prior = prior_means(rows, players)
    test = (
        rows.filter(pl.col("year") >= TEST_FROM)
        .join(prior, on=["game_id", "player"])
        .drop_nulls(["rating", "form_12m", "expected"])
    )
    print(f"\n## 3. Does prior accuracy predict results beyond FIDE? ({TEST_FROM}+ games)\n")
    print(
        f"Each pilot player's games from {TEST_FROM}, with ≥ {MIN_PRIOR} analysed games in the previous "
        f"{WINDOW} months: {test.height:,} player-games. Outcome = score minus the FIDE model's expected score "
        "(ordered logit fitted on elite 2021–24). Coefficients in percentage points of score per SD; "
        "standard errors clustered by game. |t| > 2 ≈ significant.\n"
    )
    for title, preds in (
        ("Prior accuracy alone", ["prior_accuracy"]),
        ("Prior result-based form alone (the existing 12-month form feature)", ["form_12m"]),
        ("Both", ["prior_accuracy", "form_12m"]),
        (
            "All engine measures + form",
            ["prior_accuracy", "prior_acpl", "prior_blunder_rate", "form_12m"],
        ),
    ):
        print(f"### {title}\n")
        print(regression_table(test, preds))
        print()

    print("## 4. As a model feature: prior-accuracy gap in the ordered logit\n")
    table, n_train, n_test = edge_test(prior, games)
    print(
        f"Games where both players are pilot players with prior accuracy: train {TEST_FROM} ({n_train}), "
        f"test {TEST_FROM + 1} ({n_test}). Small sample: read the interval, not the point estimate.\n"
    )
    print(table)

    print("\n## 5. The finalists going into the match (last 12 months)\n")
    now = int(features["period"].max()) + 1
    recent = rows.filter(
        pl.col("player").is_in([GUKESH, SINDAROV]) & (pl.col("period") >= now - WINDOW)
    )
    print(
        recent.group_by("player")
        .agg(
            pl.len().alias("games"),
            pl.col("accuracy").mean().round(2),
            pl.col("acpl").mean().round(1),
            (pl.col("blunder_rate") * 100).mean().round(2).alias("blunders_per_100"),
            ((pl.col("score") - pl.col("expected")) * 100)
            .mean()
            .round(1)
            .alias("score_vs_fide_pp"),
        )
        .with_columns(pl.col("player").replace_strict(names))
        .rename({"player": "name"})
    )
    sd = math.sqrt(float(prior["prior_accuracy"].var()))
    print(f"\nSD of 12-month prior accuracy across pilot player-games: {sd:.2f} points.")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    features = pl.read_parquet(pf.OUT)
    if cmd == "run":
        engine.run(pilot_games(features).select("game_id", "movetext"), workers=WORKERS)
    elif cmd == "report":
        report(features)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
