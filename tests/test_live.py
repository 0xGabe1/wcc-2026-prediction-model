import numpy as np
import pytest

from models.wcc_match.live import (
    Baseline,
    colours,
    estimate_sigma,
    game_from_latent,
    game_logliks,
    parse_results,
    posterior,
    price,
)

EVEN = ((0.3, 0.5, 0.2), (0.2, 0.5, 0.3))
BASE = Baseline(
    eta_white=0.1,
    logc_white=0.45,
    eta_black=-0.5,
    logc_black=0.35,
    rapid=EVEN,
    blitz=EVEN,
    sigma_draw=0.3,
    sigma_strength=0.15,
)
ALT = colours("gukesh")


def test_game_from_latent_is_symmetric() -> None:
    g = game_from_latent(0.0, 0.4)
    assert g.win == pytest.approx(g.loss)
    assert g.win + g.draw + g.loss == pytest.approx(1.0)


def test_parse_and_colours() -> None:
    assert parse_results("d, w l") == ["D", "W", "L"] == parse_results("DWL")
    with pytest.raises(ValueError):
        parse_results("D X")
    assert colours("gukesh")[:3] == [True, False, True]
    assert colours("sindarov", "SGSGSGSGSGSGSG") == [i % 2 == 1 for i in range(14)]


def test_no_games_means_prior() -> None:
    assert posterior(BASE, [], ALT) == posterior(BASE, ["D"], ALT, update=False)


def test_price_is_the_expected_next_price() -> None:
    for results in ([], ["D", "W"], ["L", "D", "D"]):
        res = price(BASE, results, ALT)
        nxt = res["next"]
        expected = sum(
            getattr(nxt["probs"], k) * nxt["price_after"][r]
            for k, r in (("win", "W"), ("draw", "D"), ("loss", "L"))
        )
        assert res["p_gukesh"] == pytest.approx(expected, abs=1e-9)


def test_draws_teach_the_model_the_match_is_drawish() -> None:
    res = price(BASE, ["D"] * 6, ALT)
    assert res["draw_shift"] > 0.05
    before = price(BASE, [], ALT)["next"]["probs"].draw
    assert res["next"]["probs"].draw > before


def test_estimate_sigma_recovers_group_spread() -> None:
    rng = np.random.default_rng(0)
    shifts = np.linspace(-2, 2, 81)
    for true in (0.0, 0.5):
        groups = []
        for _ in range(400):
            d = rng.normal(0, true) if true else 0.0
            eta, lc = rng.normal(0, 0.3, 30), np.full(30, 0.4)
            c = np.exp(lc + d)
            pw, pb = 1 / (1 + np.exp(-(eta - c))), 1 / (1 + np.exp(-(-c - eta)))
            u = rng.random(30)
            score = np.where(u < pw, 1.0, np.where(u < pw + pb, 0.0, 0.5))
            groups.append(game_logliks(eta, lc, score, shifts, np.zeros_like(shifts)).sum(axis=0))
        sigma, _ = estimate_sigma(np.array(groups), shifts)
        assert sigma == pytest.approx(true, abs=0.15)
