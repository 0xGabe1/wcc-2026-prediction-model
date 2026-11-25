import numpy as np
import polars as pl
import pytest

from features import position_model as pm


def _cols(n: int = 400, seed: int = 0) -> pm.Cols:
    rng = np.random.default_rng(seed)
    return pm.base_columns(
        rng.normal(0, 150, n),
        rng.integers(20, 120, n),
        rng.normal(2700, 60, n),
        rng.normal(2700, 60, n),
    )


def test_base_columns_scale_and_clip() -> None:
    c = pm.base_columns(
        np.array([250, 5000, -20000]),
        np.array([20, 60, 10]),
        np.array([2750.0] * 3),
        np.array([2650.0] * 3),
    )
    assert c["ev"].tolist() == [2.5, 10.0, -10.0]
    assert c["m"].tolist() == [0.0, 1.0, 0.0]  # ply before START_PLY counts as phase 0
    assert c["diff"].tolist() == [1.0] * 3 and c["avg"].tolist() == [0.5] * 3


def test_probs_sum_to_one_and_respond_to_eta() -> None:
    p = pm.probs(np.array([-3.0, 0.0, 3.0]), np.array([0.0, 0.0, 0.0]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert p[0, 2] > p[1, 2] > p[2, 2] and p[2, 0] > p[1, 0] > p[0, 0]
    assert p[1, 0] == pytest.approx(p[1, 2])


def test_gradient_matches_finite_differences() -> None:
    cols = _cols()
    spec = pm.SPECS["interaction"]
    x_eta, x_c = pm.design(cols, spec.eta), pm.design(cols, spec.log_c)
    y = np.random.default_rng(1).integers(0, 3, len(cols["ev"]))
    params = np.random.default_rng(2).normal(0, 0.1, len(spec.eta) + len(spec.log_c))
    _, grad = pm.nll_and_grad(params, x_eta, x_c, y)
    h = 1e-6
    for i in range(len(params)):
        up, dn = params.copy(), params.copy()
        up[i] += h
        dn[i] -= h
        numeric = (
            pm.nll_and_grad(up, x_eta, x_c, y)[0] - pm.nll_and_grad(dn, x_eta, x_c, y)[0]
        ) / (2 * h)
        assert grad[i] == pytest.approx(numeric, abs=1e-6)


def test_fit_recovers_simulated_parameters() -> None:
    cols = _cols(n=40_000, seed=3)
    spec = pm.SPECS["additive"]
    true = np.array([0.1, 0.0, 1.2, 0.1, 0.7, 0.5, 0.2, -0.4, 0.0, 0.05])
    p = pm.predict(spec, true, cols)
    rng = np.random.default_rng(4)
    y = (rng.random(len(p))[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    est = pm.fit(spec, cols, y)
    assert np.allclose(est, true, atol=0.12)


def test_positions_maps_evals_to_plies_and_drops_unrated() -> None:
    games = pl.DataFrame(
        {
            "game_id": [1, 2],
            "year": [2025, 2025],
            "score": [1.0, 0.5],
            "white_standard": [2700.0, None],
            "black_standard": [2650.0, 2600.0],
            "evals": [[10, 30, 900], [0, 0]],
        }
    )
    pos = pm.positions(games)
    assert pos["game_id"].to_list() == [1, 1, 1]
    assert pos["ply"].to_list() == [pm.START_PLY, pm.START_PLY + 1, pm.START_PLY + 2]
    assert pos["cp"].to_list() == [10, 30, 900]


def test_position_probs_round_trip(tmp_path) -> None:
    spec = pm.SPECS["fading"]
    coef = np.array([0.0, 0.0, 1.2, 0.1, 0.7, -0.1, 0.5, 0.2, -0.4, 0.0, 0.05])
    path = tmp_path / "m.json"
    pm.save(spec, coef, path)
    w, d, b = pm.position_probs(pm.load(path), cp=150, ply=60, white_elo=2750, black_elo=2700)
    assert w + d + b == pytest.approx(1.0)
    assert w > b
    # Mirror image: same position from Black's side, ratings swapped.
    w2, d2, b2 = pm.position_probs(pm.load(path), cp=-150, ply=60, white_elo=2700, black_elo=2750)
    assert (w2, d2, b2) == pytest.approx((b, d, w))


def test_game_means_and_paired_ci() -> None:
    assert pm.game_means(np.array([1.0, 3.0, 5.0]), np.array([7, 7, 9])).tolist() == [2.0, 5.0]
    mean, lo, hi = pm.paired_ci(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.5, 1.5, 2.5, 3.5]))
    assert mean == pytest.approx(0.5) and lo == pytest.approx(0.5) and hi == pytest.approx(0.5)
