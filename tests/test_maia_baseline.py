import numpy as np
import polars as pl

from features.maia_baseline import maia_columns, move_summary


def test_maia_columns_edge_draw_and_mover_sign() -> None:
    c = maia_columns(
        p_white=np.array([0.5, 0.2]),
        p_draw=np.array([0.25, 0.6]),
        p_black=np.array([0.25, 0.2]),
        entropy=np.array([1.0, 2.0]),
        ply=np.array([20, 21]),
    )
    assert np.allclose(c["maia_edge"], [np.log(2.0), 0.0])
    assert np.allclose(c["maia_draw"], [np.log(0.25 / 0.75), np.log(0.6 / 0.4)])
    # White to move after an even ply: a hard position counts against White (negative edge).
    assert np.allclose(c["ent_edge"], [-1.0, 2.0])


def test_maia_columns_survive_zero_probabilities() -> None:
    c = maia_columns(
        np.array([0.0]), np.array([0.0]), np.array([1.0]), np.array([0.5]), np.array([30])
    )
    assert all(np.isfinite(v).all() for v in c.values())


def test_move_summary_counts_only_positions_with_a_next_move() -> None:
    df = pl.DataFrame(
        {
            "p_played": [0.5, 0.25, None],
            "rank_played": [1, 3, None],
            "legal": [4, 4, 4],
            "band": [1, 1, 2],
        }
    )
    s = move_summary(df)
    assert s["positions"][0] == 2
    assert s["top1"][0] == 0.5
    assert s["top3"][0] == 1.0
    assert np.isclose(s["mean_log_p"][0], (np.log(0.5) + np.log(0.25)) / 2, atol=1e-3)
    assert np.isclose(s["uniform_log_p"][0], -np.log(4), atol=1e-3)
    assert move_summary(df, "band").height == 1
