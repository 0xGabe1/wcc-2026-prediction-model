import polars as pl
import pytest

from features.glicko2 import Rating, inflate_rd, update
from features.ratings import run_glicko, run_period


def test_run_period_matches_scalar_reference() -> None:
    """Glickman's example, plus the opponents' own updates, computed both ways."""
    pre = pl.DataFrame(
        {
            "player_id": ["p", "a", "b", "c"],
            "r": [1500.0, 1400.0, 1550.0, 1700.0],
            "rd": [200.0, 30.0, 100.0, 300.0],
            "sigma": [0.06] * 4,
        }
    )
    games = pl.DataFrame(
        {"white_id": ["p", "b", "c"], "black_id": ["a", "p", "p"], "score": [1.0, 1.0, 1.0]}
    )
    post = {row["player_id"]: row for row in run_period(pre, games).iter_rows(named=True)}

    rating = {pid: Rating(r, rd, s) for pid, r, rd, s in pre.iter_rows()}
    expected = {
        "p": update(rating["p"], [(rating["a"], 1.0), (rating["b"], 0.0), (rating["c"], 0.0)]),
        "a": update(rating["a"], [(rating["p"], 0.0)]),
        "b": update(rating["b"], [(rating["p"], 1.0)]),
        "c": update(rating["c"], [(rating["p"], 1.0)]),
    }
    assert post["p"]["r"] == pytest.approx(1464.06, abs=0.01)
    for pid, ref in expected.items():
        assert post[pid]["r"] == pytest.approx(ref.r, abs=1e-6)
        assert post[pid]["rd"] == pytest.approx(ref.rd, abs=1e-6)
        assert post[pid]["sigma"] == pytest.approx(ref.sigma, abs=1e-9)
    assert post["p"]["n"] == 3


def test_pre_game_ratings_use_only_earlier_periods() -> None:
    games = pl.DataFrame(
        {
            "game_id": [1, 2, 3],
            "period": [100, 100, 103],
            "white_id": ["x", "x", "x"],
            "black_id": ["y", "z", "y"],
            "score": [1.0, 1.0, 0.0],
            "white_elo": [2000, 2000, None],
            "black_elo": [1900, None, None],
        },
        schema_overrides={"white_elo": pl.Int32, "black_elo": pl.Int32},
    )
    pre_game, history = run_glicko(games)
    g = {row["game_id"]: row for row in pre_game.iter_rows(named=True)}

    # Period 100: x and y seeded from their Elo tags, z from the default; both games see the same pre-ratings.
    assert (g[1]["white_r"], g[1]["white_rd"]) == (2000.0, 200.0)
    assert (g[1]["black_r"], g[1]["black_rd"]) == (1900.0, 200.0)
    assert (g[2]["black_r"], g[2]["black_rd"]) == (1500.0, 350.0)
    assert g[2]["white_r"] == g[1]["white_r"]

    # Period 103: x's pre-game rating is its period-100 result, with RD inflated for 2 idle months.
    x100 = history.filter((pl.col("player_id") == "x") & (pl.col("period") == 100)).row(
        0, named=True
    )
    assert g[3]["white_r"] == pytest.approx(x100["r"])
    assert g[3]["white_rd"] == pytest.approx(inflate_rd(x100["rd"], x100["sigma"], periods=2))
