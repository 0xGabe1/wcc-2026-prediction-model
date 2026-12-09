import math
import random

import polars as pl
import pytest

from features.outcome_model import (
    brier,
    elo_formula,
    fit_ordered_logit,
    log_loss,
    nelder_mead,
    ordered_logit,
)


def test_nelder_mead_finds_quadratic_minimum() -> None:
    best = nelder_mead(lambda p: (p[0] - 3) ** 2 + 2 * (p[1] + 1) ** 2 + 1, [0.0, 0.0])
    assert best == pytest.approx([3.0, -1.0], abs=1e-3)


def test_probabilities_sum_to_one_and_respond_to_diff() -> None:
    df = pl.DataFrame({"diff": [-300.0, 0.0, 300.0], "avg": [2500.0, 2700.0, 2800.0]})
    p = df.select(ordered_logit([0.1, 0.6, -0.5, 0.2], "diff", "avg"))
    assert (p["p_white"] + p["p_draw"] + p["p_black"]).to_list() == pytest.approx([1.0] * 3)
    assert p["p_white"].is_sorted() and p["p_black"].is_sorted(descending=True)


def test_scores() -> None:
    df = pl.DataFrame(
        {"score": [1.0, 0.5], "p_white": [1.0, 0.25], "p_draw": [0.0, 0.5], "p_black": [0.0, 0.25]}
    )
    assert log_loss(df) == pytest.approx(-math.log(0.5) / 2)
    assert brier(df) == pytest.approx((0.0 + (0.25**2 + 0.5**2 + 0.25**2)) / 2)


def test_elo_formula_matches_expected_score() -> None:
    df = pl.DataFrame({"diff": [100.0]}).select(elo_formula(0.5, "diff"))
    expected = 1 / (1 + 10 ** (-100 / 400))
    assert df["p_white"][0] + 0.5 * df["p_draw"][0] == pytest.approx(expected)


def test_fit_recovers_parameters_from_simulated_games() -> None:
    true = [0.15, 0.7, math.log(0.6), 0.3]
    rng = random.Random(7)
    diffs = [rng.uniform(-300, 300) for _ in range(20_000)]
    avgs = [rng.uniform(2450, 2850) for _ in range(20_000)]
    probs = pl.DataFrame({"diff": diffs, "avg": avgs}).select(ordered_logit(true, "diff", "avg"))
    scores = []
    for pw, pd in zip(probs["p_white"], probs["p_draw"], strict=True):
        u = rng.random()
        scores.append(1.0 if u < pw else 0.5 if u < pw + pd else 0.0)
    train = pl.DataFrame({"diff": diffs, "avg": avgs, "score": scores})
    fitted = fit_ordered_logit(train, "diff", "avg")
    assert fitted == pytest.approx(true, abs=0.08)


def test_fit_recovers_edge_and_draw_feature_coefficients() -> None:
    true = [0.1, 0.6, math.log(0.6), 0.0, 0.3, -0.4]  # base + one edge + one draw coefficient
    rng = random.Random(11)
    n = 20_000
    df = pl.DataFrame(
        {
            "diff": [rng.uniform(-200, 200) for _ in range(n)],
            "avg": [2700.0] * n,
            "form": [rng.gauss(0, 1) for _ in range(n)],
            "drawish": [rng.gauss(0, 1) for _ in range(n)],
        }
    )
    probs = df.select(ordered_logit(true, "diff", "avg", ["form"], ["drawish"]))
    scores = []
    for pw, pd in zip(probs["p_white"], probs["p_draw"], strict=True):
        u = rng.random()
        scores.append(1.0 if u < pw else 0.5 if u < pw + pd else 0.0)
    fitted = fit_ordered_logit(
        df.with_columns(score=pl.Series(scores)), "diff", "avg", ["form"], ["drawish"]
    )
    assert fitted[:3] == pytest.approx(
        true[:3], abs=0.08
    )  # k1 is unidentified here (avg is constant)
    assert fitted[4] == pytest.approx(0.3, abs=0.06)
    assert fitted[5] == pytest.approx(-0.4, abs=0.06)


def test_weighted_fit_equals_fit_on_duplicated_rows() -> None:
    rng = random.Random(5)
    n = 3_000
    df = pl.DataFrame(
        {
            "diff": [rng.uniform(-300, 300) for _ in range(n)],
            "avg": [rng.uniform(2500, 2800) for _ in range(n)],
            "score": [rng.choice([1.0, 0.5, 0.5, 0.0]) for _ in range(n)],
            "w": [float(rng.choice([1, 2, 3])) for _ in range(n)],
        }
    )
    weighted = fit_ordered_logit(df, "diff", "avg", weight="w")
    repeated = df.select(pl.all().repeat_by(pl.col("w").cast(pl.UInt32))).explode(pl.all())
    assert weighted == pytest.approx(fit_ordered_logit(repeated, "diff", "avg"), abs=2e-3)
