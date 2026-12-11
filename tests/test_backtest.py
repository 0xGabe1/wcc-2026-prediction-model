import numpy as np
import polars as pl
import pytest

from models.wcc_match.backtest import (
    asof,
    at_mid_pnl,
    brier,
    cluster_bootstrap,
    fee,
    gukesh_result,
    log_loss,
    markouts,
    shrink,
    slope,
    taker_pnl,
    taker_signals,
    trade_quotes,
    yes_fill,
)


def test_gukesh_result_by_colour() -> None:
    assert gukesh_result("1-0", gukesh_white=True) == "gukesh"
    assert gukesh_result("1-0", gukesh_white=False) == "sindarov"
    assert gukesh_result("0-1", gukesh_white=False) == "gukesh"
    assert gukesh_result("1/2-1/2", gukesh_white=True) == "draw"


def test_yes_fill_mirrors_no_token_fills() -> None:
    assert yes_fill({"price": 0.3, "side": "BUY", "outcome": "Yes"}) == (0.3, 1)
    assert yes_fill({"price": 0.3, "side": "SELL", "outcome": "Yes"}) == (0.3, -1)
    p, taker = yes_fill({"price": 0.7, "side": "BUY", "outcome": "No"})  # buying No = selling Yes
    assert p == pytest.approx(0.3) and taker == -1


def test_asof_never_uses_a_quote_at_or_after_the_decision() -> None:
    dec = pl.DataFrame({"game": [1, 1], "outcome": ["draw", "draw"], "seen": [10.0, 20.0]})
    q = pl.DataFrame(
        {"t": [5.0, 10.0, 25.0], "game": [1, 1, 1], "outcome": ["draw"] * 3, "mid": [0.5, 0.6, 0.9]}
    )
    out = asof(dec, q, "seen", ["game", "outcome"]).sort("seen")
    assert out["mid"].to_list() == [0.5, 0.6]  # the quote at t=10 is not seen at t=10


def test_trade_quotes_use_last_buy_as_ask_and_last_sell_as_bid() -> None:
    trades = pl.DataFrame(
        {
            "game": [1, 1, 1, 1],
            "outcome": ["draw"] * 4,
            "t": [1.0, 2.0, 3.0, 4.0],
            "price": [0.60, 0.55, 0.62, 0.56],
            "taker": [1, -1, 1, -1],
            "size": [1.0] * 4,
        }
    )
    q = trade_quotes(trades)
    assert q["t"].to_list() == [2.0, 3.0, 4.0]  # no quote until both sides have traded
    assert q["bid"].to_list() == [0.55, 0.55, 0.56]
    assert q["ask"].to_list() == [0.60, 0.62, 0.62]
    assert q["mid"][0] == pytest.approx(0.575)
    assert q["older_t"].to_list() == [1.0, 2.0, 3.0]


def test_scores() -> None:
    p = np.array([[0.2, 0.5, 0.3], [0.1, 0.8, 0.1]])
    y = np.array([1, 0])
    assert log_loss(p, y) == pytest.approx([-np.log(0.5), -np.log(0.1)])
    assert brier(p, y) == pytest.approx([0.04 + 0.25 + 0.09, 0.81 + 0.64 + 0.01])


def test_cluster_bootstrap_weights_games_equally() -> None:
    values = np.array([1.0, 1.0, 1.0, 5.0])
    groups = np.array([1, 1, 1, 2])
    mean, lo, hi = cluster_bootstrap(values, groups, n=200)
    assert mean == pytest.approx(3.0)
    assert lo <= mean <= hi


def test_slope_through_origin() -> None:
    assert slope(np.array([1.0, 2.0]), np.array([0.5, 1.0])) == pytest.approx(0.5)


def test_taker_signals_need_edge_after_fee_and_threshold() -> None:
    p = np.array([0.60, 0.40, 0.50])
    bid, ask = np.array([0.45, 0.45, 0.48]), np.array([0.50, 0.50, 0.52])
    side, entry = taker_signals(p, bid, ask, theta=0.02)
    assert side.tolist() == [1, -1, 0]
    assert entry[0] == 0.50 and entry[1] == 0.45 and np.isnan(entry[2])
    pnl = taker_pnl(side[:2], entry[:2], np.array([1.0, 1.0]))
    assert pnl == pytest.approx([0.5 - fee(0.5), -0.55 - fee(0.45)])


def test_markouts_are_positive_when_the_market_moves_toward_the_model() -> None:
    snap = pl.DataFrame(
        {
            "game": [1, 1, 2, 2],
            "model": ["clock"] * 4,
            "p": [0.6, 0.3, 0.6, 0.3],
            "mid": [0.5, 0.4, 0.5, 0.4],
            **{f"mid_{h}": [0.55, 0.35, 0.55, 0.35] for h in (30, 60, 120, 300, 600)},
            "settle": [1.0, 0.0, 1.0, 0.0],
        }
    )
    out = markouts(snap, "mid", "settle")
    five = out.filter(pl.col("horizon") == "300")
    assert five["markout_c"][0] == pytest.approx(5.0)
    assert five["beta"][0] == pytest.approx(0.5)
    assert out.filter(pl.col("horizon") == "settle")["markout_c"][0] == pytest.approx(45.0)


def test_shrink_is_market_at_zero_model_at_one_and_keeps_the_gap_sign() -> None:
    p, q = np.array([0.7, 0.2]), np.array([0.5, 0.3])
    assert shrink(p, q, 0.0) == pytest.approx(q)
    assert shrink(p, q, 1.0) == pytest.approx(p)
    half = shrink(p, q, 0.5)
    assert np.all(np.sign(half - q) == np.sign(p - q))
    assert np.all(np.abs(half - q) < np.abs(p - q))
    # halfway on the log-odds scale: logit 0.5 + 0.5 * logit 0.7
    assert half[0] == pytest.approx(1 / (1 + np.exp(-0.5 * np.log(0.7 / 0.3))))


def test_at_mid_pnl_constant_lot_and_gap_sized_lot() -> None:
    d = pl.DataFrame(
        {
            "game": [1, 1, 2],
            "p": [0.60, 0.51, 0.30],
            "mid": [0.50, 0.50, 0.40],
            "settle": [1.0, 0.0, 1.0],
        }
    )
    out = at_mid_pnl(d, theta=0.02)
    assert out["lots"] == 2  # the 1c gap is below theta
    # game 1: buy at 50, wins 50c; game 2: sell at 40, loses 60c; mean of game means
    assert out["const_lot_c"] == pytest.approx((50 - 60) / 2)
    assert out["const_total_usd"] == pytest.approx(-0.10)
    # gap-sized: game 1 mean of (0.1*0.5, 0.01*-0.5), game 2: -0.1*0.6; in cents
    g1 = (0.1 * 0.5 + 0.01 * -0.5) / 2 * 100
    assert out["gap_sized_c"] == pytest.approx((g1 + -0.1 * 0.6 * 100) / 2)
