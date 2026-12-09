from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from models.wcc_match.lead_lag import cross_corr, ecm, gap_episodes, kalshi_mid


def frame(kalshi: np.ndarray, poly: np.ndarray) -> pl.DataFrame:
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    return pl.DataFrame(
        {
            "time": [t0 + timedelta(minutes=i) for i in range(len(kalshi))],
            "kalshi": kalshi,
            "poly": poly,
        }
    )


def follower(n: int = 20_000, delay: int = 3, seed: int = 0) -> pl.DataFrame:
    """Kalshi is a random walk; Polymarket copies it `delay` steps later, plus its own small noise."""
    rng = np.random.default_rng(seed)
    k = 0.3 + np.cumsum(rng.normal(0, 0.002, n))
    p = np.concatenate([np.full(delay, k[0]), k[:-delay]]) + rng.normal(0, 0.0005, n)
    return frame(k, p)


def test_ecm_credits_the_leader() -> None:
    res = ecm(follower(), every=1)
    assert res["alpha_poly"] < 0
    assert res["kalshi_component_share"] > 0.8
    assert res["kalshi_info_share_low"] > 0.8


def test_cross_corr_peaks_at_the_delay() -> None:
    cc = cross_corr(follower(delay=3), every=1, lags=range(-5, 6))
    assert cc.sort("corr", descending=True)["lag"][0] == 3


def test_gap_episode_initiator_and_closer() -> None:
    # Kalshi jumps 3c at minute 10; Polymarket catches up at minute 40.
    k = np.r_[np.full(10, 0.30), np.full(90, 0.33)]
    p = np.r_[np.full(40, 0.30), np.full(60, 0.33)]
    eps = gap_episodes(frame(k, p), lookback=10)
    row = eps.row(0, named=True)
    assert (row["initiator"], row["closer"], row["hours_open"]) == (
        "kalshi",
        "poly",
        pytest.approx(0.5),
    )
    assert row["kalshi_share_of_close"] == 0.0


def test_kalshi_mid_drops_empty_books_and_duplicate_minutes() -> None:
    def candle(ts: int, bid: str | None, ask: str | None) -> dict:
        return {
            "end_period_ts": ts,
            "yes_bid": {"close_dollars": bid},
            "yes_ask": {"close_dollars": ask},
        }

    df = kalshi_mid(
        [
            candle(60, "0.24", "0.25"),
            candle(60, "0.24", "0.26"),
            candle(120, "0.0000", "0.25"),
            candle(180, None, "0.3"),
        ]
    )
    assert df.to_dicts() == [{"minute": 60, "mid": pytest.approx(0.25)}]
