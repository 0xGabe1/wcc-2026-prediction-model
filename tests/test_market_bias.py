import numpy as np
import pytest

from models.wcc_match.market_bias import (
    Game,
    Series,
    cluster_ci,
    decided_at,
    fade_profit,
    follow_profit,
    group_of,
    jump_events,
    level_samples,
    recalibration,
    taker_sides,
    yes_series,
)


def ser(*pts: tuple[float, float]) -> Series:
    return Series(np.array([t for t, _ in pts], dtype=float), np.array([p for _, p in pts]))


def trade(t: int, p: float, idx: int = 0, size: float = 10.0, side: str = "BUY") -> dict:
    return {"timestamp": t, "price": p, "outcome_index": idx, "size": size, "side": side}


def game(
    series: dict, winner: str = "draw", start: int = 0, end: int = 10_000, bids=None, asks=None
) -> Game:
    empty = {o: ser() for o in ("white", "draw", "black")}
    return Game("g", "Open", start, end, winner, 500, series, bids or empty, asks or empty)


# --------------------------------------------------------------------------- #
def test_yes_series_converts_no_and_weights_by_size() -> None:
    s = yes_series([trade(10, 0.60, size=30), trade(10, 0.30, idx=1, size=10), trade(5, 0.55)])
    assert s.t.tolist() == [5, 10]
    assert s.p[1] == pytest.approx((0.60 * 30 + 0.70 * 10) / 40)
    assert s.last(4) is None
    assert s.last(12) == (pytest.approx(s.p[1]), 2.0)


def test_taker_sides() -> None:
    bid, ask = taker_sides(
        [
            trade(1, 0.60, side="SELL"),  # sell Yes at 0.60: bid
            trade(2, 0.35, idx=1),  # buy No at 0.35: Yes bid 0.65
            trade(3, 0.70),  # buy Yes: ask
            trade(4, 0.25, idx=1, side="SELL"),  # sell No at 0.25: Yes ask 0.75
        ]
    )
    assert bid.p.tolist() == pytest.approx([0.60, 0.65])
    assert ask.p.tolist() == pytest.approx([0.70, 0.75])


def test_decided_at_and_group() -> None:
    s = ser((50, 0.99), (100, 0.6), (200, 0.98), (300, 0.99))
    assert decided_at(s, 60) == 200  # earlier pre-start print ignored
    assert decided_at(ser((100, 0.5), (200, 0.6)), 0) == 200
    assert group_of("A vs. B - FIDE Candidates 2026 Women (Round 5)") == "Women"
    assert group_of("Gukesh vs. Sindarov: Game 4") == "WCC"


def test_level_samples_freshness_coherence_and_normalising() -> None:
    series = {
        "white": ser((0, 0.20)),
        "draw": ser((0, 0.60), (1200, 0.62)),
        "black": ser((0, 0.25), (2400, 0.10)),
    }
    rows = level_samples(game(series, end=3000), step=600, fresh=1800)
    # up to t=1800 white's 0.20 is at most 1800 s old (allowed); at 2400 it is stale, so that moment is dropped
    assert [r["minute"] for r in rows] == [0, 10, 20, 30]
    first = rows[0]
    assert first["raw_sum"] == pytest.approx(1.05)
    assert first["p_draw"] == pytest.approx(0.60 / 1.05)
    assert first["y_draw"] == 1.0 and first["y_white"] == 0.0
    # incoherent sum dropped
    bad = {"white": ser((0, 0.05)), "draw": ser((0, 0.20)), "black": ser((0, 0.10))}
    assert level_samples(game(bad, end=600), step=600) == []


def test_jump_events_entries_and_cooldown() -> None:
    draw = ser((0, 0.50), (400, 0.62), (500, 0.75), (2000, 0.40))
    bids = {"white": ser(), "draw": ser((700, 0.70), (3000, 0.38)), "black": ser()}
    asks = {"white": ser(), "draw": ser((450, 0.64), (800, 0.74)), "black": ser()}
    series = {"white": ser((0, 0.2)), "draw": draw, "black": ser((0, 0.3))}
    g = game(series, winner="white", end=5000, bids=bids, asks=asks)
    ev = jump_events(g, "draw", 0.10, window=300, cooldown=900)
    assert len(ev) == 2  # +0.12 at 400 (vs 0.50 at 100); 500 inside cooldown; -0.35 at 2000
    up = ev[0]
    assert up["move"] == pytest.approx(0.12) and up["y"] == 0.0
    assert up["p_1"] == pytest.approx(0.62)  # naive entry: last trade one minute after the move
    assert up["fade_1"] == pytest.approx(0.70)  # first bid print at or after 460
    assert up["follow_1"] == pytest.approx(0.74)
    down = ev[1]
    assert down["move"] == pytest.approx(-0.35)  # vs 0.75, the last trade 5 min before
    assert down["fade_1"] is None  # no ask print within 10 min of 2060
    assert down["follow_1"] is None  # the next bid print (3000) is too late


def test_profit_signs() -> None:
    # price rose to 0.70 and the outcome did not happen: fading (selling at 0.70) earns 0.70
    assert fade_profit(0.1, 0.70, 0.0, net=False) == pytest.approx(0.70)
    assert fade_profit(0.1, 0.70, 0.0, net=True, spread=0.0) == pytest.approx(0.70 - 0.05 * 0.21)
    # price fell to 0.30 and it happened: fading (buying at 0.30) earns 0.70
    assert fade_profit(-0.1, 0.30, 1.0, net=False) == pytest.approx(0.70)
    assert follow_profit(0.1, 0.70, 1.0) == pytest.approx(0.30 - 0.05 * 0.21)


def test_recalibration_recovers_slope() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20_000)
    true_p = 1 / (1 + np.exp(-1.5 * np.log(p / (1 - p))))  # favourites underpriced
    y = (rng.uniform(size=p.size) < true_p).astype(float)
    a, b = recalibration(p, y, np.ones_like(p))
    assert b == pytest.approx(1.5, abs=0.08) and abs(a) < 0.08
    a, b = recalibration(p, (rng.uniform(size=p.size) < p).astype(float), np.ones_like(p))
    assert b == pytest.approx(1.0, abs=0.08)


def test_cluster_ci_weights_games() -> None:
    vals, games = [1.0, 1.0, 1.0, 0.0], ["a", "a", "a", "b"]
    m_eq, lo, hi, n = cluster_ci(vals, games)
    assert m_eq == pytest.approx(0.5) and n == 2 and lo <= m_eq <= hi
    assert cluster_ci(vals, games, equal_games=False)[0] == pytest.approx(0.75)
    assert np.isnan(cluster_ci([], [])[0])
