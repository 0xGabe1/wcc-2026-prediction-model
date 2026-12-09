import numpy as np
import polars as pl
import pytest

from models.wcc_match.alternatives import (
    fit_lgb,
    fit_multinomial,
    newton_multinomial,
    softmax_with_reference,
)


def simulate(coef: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    p = softmax_with_reference(x @ coef)
    y = (rng.random(n)[:, None] > p.cumsum(axis=1)).sum(axis=1)
    return x, y


def test_softmax_rows_sum_to_one_and_draw_is_reference() -> None:
    p = softmax_with_reference(np.array([[0.0, 0.0], [1.0, -1.0]]))
    assert p.sum(axis=1) == pytest.approx([1.0, 1.0])
    assert p[0] == pytest.approx([1 / 3] * 3)


def test_newton_recovers_coefficients() -> None:
    true = np.array([[-0.8, -0.3], [-0.6, 0.6], [0.2, 0.4]])  # columns: black-win, white-win scores
    x, y = simulate(true, 40_000, 1)
    fitted = newton_multinomial(x, y, np.ones(len(y)), ridge=0.0)
    assert fitted == pytest.approx(true, abs=0.05)


def test_weights_act_like_repeated_rows() -> None:
    x, y = simulate(np.array([[-0.5, -0.2], [-0.4, 0.4], [0.0, 0.0]]), 2_000, 2)
    w = np.where(np.arange(len(y)) % 2 == 0, 2.0, 1.0)
    reps = w.astype(int)
    a = newton_multinomial(x, y, w)
    b = newton_multinomial(np.repeat(x, reps, axis=0), np.repeat(y, reps), np.ones(reps.sum()))
    assert a == pytest.approx(b, abs=1e-6)


def test_fitted_models_return_probabilities() -> None:
    rng = np.random.default_rng(3)
    n = 600
    df = pl.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "score": rng.choice([0.0, 0.5, 1.0], size=n),
        }
    ).with_columns(
        pl.when(pl.int_range(pl.len()) % 7 == 0).then(None).otherwise(pl.col("b")).alias("b")
    )
    mn = fit_multinomial(df, ["a", "b"]).predict(df)
    gb, _ = fit_lgb(df, ["a", "b"], {"num_leaves": 4, "min_data_in_leaf": 20}, 20)
    for p in (mn, gb.predict(df)):
        assert p.shape == (n, 3)
        assert p.sum(axis=1) == pytest.approx(np.ones(n))
