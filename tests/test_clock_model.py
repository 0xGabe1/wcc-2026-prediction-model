import numpy as np
import polars as pl
import pytest

from features import clock_model as cm
from features import position_model as pm


def test_moves_made() -> None:
    ply = np.array([1, 2, 3, 80, 81])
    assert cm.moves_made(ply, True).tolist() == [1, 1, 2, 40, 41]
    assert cm.moves_made(ply, False).tolist() == [0, 1, 1, 40, 40]


def test_per_move_counts_to_the_control_then_uses_the_horizon() -> None:
    made = np.array([30, 30, 45])
    pm_ = cm.per_move(
        np.array([600.0, 600.0, 600.0]), made, np.array([True, False, True]), np.array([30.0] * 3)
    )
    assert pm_.tolist() == pytest.approx(
        [600 / 10 + 30, 600 / cm.HORIZON + 30, 600 / cm.HORIZON + 30]
    )


def test_trouble_is_zero_with_enough_time_and_grows_below() -> None:
    t = cm.trouble(np.array([600.0, cm.TROUBLE, 60.0, 15.0]))
    assert t[0] == 0 and t[1] == 0
    assert t[2] == pytest.approx(np.log(2)) and t[3] > t[2]


def test_clock_columns_who_is_short() -> None:
    # Move 30 (ply 60), move-40 control, no increment: White 5 min for 10 moves, Black 50 min.
    c = cm.clock_columns(
        np.array([60]), np.array([300.0]), np.array([3000.0]), np.array([True]), np.array([0.0])
    )
    assert c["tt_white"][0] == pytest.approx(np.log(120 / 30))
    assert c["tt_black"][0] == 0
    assert c["lt_diff"][0] == pytest.approx(np.log(30 / 300))


def test_positions_take_each_sides_latest_clock() -> None:
    start = cm.engine.START_PLY
    clocks = [
        float(1000 - i) for i in range(start + 3)
    ]  # clocks[i] = mover's clock after ply i + 1
    games = pl.DataFrame(
        {
            "game_id": [1],
            "year": [2025],
            "score": [0.5],
            "white_elo": [2700.0],
            "black_elo": [2650.0],
            "evals": [[10, 20, 30]],
            "clocks": [clocks],
            "control40": [None],
            "increment": [30],
        },
        schema_overrides={"control40": pl.Boolean},
    )
    pos = cm.positions(games)
    assert pos["ply"].to_list() == [start, start + 1, start + 2]
    # After ply 20 (Black just moved): Black's clock = clocks[19], White's = clocks[18].
    assert pos["clock_black"][0] == clocks[start - 1] and pos["clock_white"][0] == clocks[start - 2]
    # After ply 21 (White just moved): White's = clocks[20], Black's still clocks[19].
    assert pos["clock_white"][1] == clocks[start] and pos["clock_black"][1] == clocks[start - 1]
    assert pos["control40"].to_list() == [True] * 3  # unknown -> the common case


def test_clock_specs_fit_and_predict() -> None:
    rng = np.random.default_rng(0)
    n = 3000
    cols = pm.base_columns(
        rng.normal(0, 100, n),
        rng.integers(20, 100, n),
        rng.normal(2650, 50, n),
        rng.normal(2650, 50, n),
    ) | cm.clock_columns(
        rng.integers(20, 100, n),
        rng.uniform(60, 3000, n),
        rng.uniform(60, 3000, n),
        np.ones(n, bool),
        np.full(n, 30.0),
    )
    y = rng.integers(0, 3, n)
    for spec in cm.SPECS.values():
        p = pm.predict(spec, pm.fit(spec, cols, y), cols)
        assert np.allclose(p.sum(axis=1), 1.0)


def test_register_features_refuses_to_overwrite() -> None:
    with pytest.raises(ValueError):
        pm.register_features({"ev": lambda c: c["ev"]})


def test_wcc_increment_only_from_move_41() -> None:
    assert cm.wcc_increment(79) == 0 and cm.wcc_increment(80) == cm.WCC_INCREMENT


CLOCK_PARAMS = {
    "name": "clock_draw",
    "eta": list(cm.SPECS["clock_draw"].eta),
    "log_c": list(cm.SPECS["clock_draw"].log_c),
    "coef": [0.0, 0.0, 1.2, 0.2, 0.7, -0.1, 0.17, 0.21, 0.6, 0.2, -0.4, 0.1, 0.0, -0.11],
}


def test_clock_probs_shorter_clock_hurts_and_trouble_is_capped() -> None:
    args = (CLOCK_PARAMS, 0.0, 60, 2700.0, 2700.0)  # level, move 30, 10 moves to the control
    even = cm.clock_probs(*args, 3000.0, 3000.0)
    short = cm.clock_probs(*args, 300.0, 3000.0)  # White 30 s/move
    assert sum(short) == pytest.approx(1.0) and short[0] < even[0] and short[2] > even[2]
    # With the time-left term switched off, only time trouble acts, and it is frozen below 30 s/move.
    no_lt = {**CLOCK_PARAMS, "coef": list(CLOCK_PARAMS["coef"])}
    no_lt["coef"][no_lt["eta"].index("lt_diff")] = 0.0
    a = (no_lt, 0.0, 60, 2700.0, 2700.0)
    assert cm.clock_probs(*a, 300.0, 3000.0) == pytest.approx(cm.clock_probs(*a, 100.0, 3000.0))
    assert cm.clock_probs(*a, 600.0, 3000.0) != pytest.approx(cm.clock_probs(*a, 300.0, 3000.0))
