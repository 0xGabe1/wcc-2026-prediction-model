import pytest

from pipeline.live_recorder import gukesh_quote, kalshi_book, kalshi_fee, poly_book, status, summary


def book(bid: float, ask: float) -> dict:
    return {"bids": [[bid, 100.0]], "asks": [[ask, 100.0]]}


def test_kalshi_book_turns_no_bids_into_yes_asks() -> None:
    raw = {"orderbook_fp": {"yes_dollars": [["0.2300", "5"], ["0.2500", "24"]],
                            "no_dollars": [["0.7200", "7"], ["0.7300", "29"]]}}
    b = kalshi_book(raw)
    assert b["bids"][0] == [0.25, 24.0]
    assert b["asks"][0] == [0.27, 29.0]


def test_poly_book_is_best_first() -> None:
    raw = {"timestamp": "1794664049647", "last_trade_price": "0.240",
           "bids": [{"price": "0.21", "size": "1"}, {"price": "0.23", "size": "2"}],
           "asks": [{"price": "0.27", "size": "3"}, {"price": "0.25", "size": "4"}]}
    b = poly_book(raw)
    assert b["bids"][0] == [0.23, 2.0] and b["asks"][0] == [0.25, 4.0]
    assert b["book_t"] == pytest.approx(1794664049.647)


def test_gukesh_quote_uses_the_mirrored_sindarov_book() -> None:
    # Sindarov 0.75/0.76 mirrors to Gukesh 0.24/0.25, tighter than his own 0.22/0.27.
    assert gukesh_quote({"gukesh": book(0.22, 0.27), "sindarov": book(0.75, 0.76)}) == (0.24, 0.25)
    assert gukesh_quote({"gukesh": {"bids": [], "asks": []}, "sindarov": {"bids": [], "asks": []}}) == (None, None)


def test_kalshi_fee() -> None:
    assert kalshi_fee(0.25) == pytest.approx(0.0132)  # 0.07 * 0.25 * 0.75 = 1.3125c, rounded up per order
    assert kalshi_fee(0.25, contracts=1) == 0.02


def test_summary_picks_the_cheaper_venue_and_flags_arbitrage() -> None:
    row = {"t": 0.0,
           "kalshi": {"gukesh": book(0.24, 0.25), "sindarov": book(0.75, 0.76)},
           "poly": {"gukesh": book(0.28, 0.29), "sindarov": book(0.71, 0.72)}}
    s = summary(row, fair=0.205)
    assert s["gap"] == pytest.approx(-0.04)
    assert s["best"]["gukesh"][0] == "kalshi"
    assert s["best"]["sindarov"] == ("poly", 0.72)
    assert s["edge"]["sindarov"] == pytest.approx(0.795 - 0.72)
    assert s["arb"] == pytest.approx(1 - (0.25 + kalshi_fee(0.25)) - 0.72)
    assert status(s).startswith("!!")


def test_summary_survives_a_missing_venue() -> None:
    s = summary({"t": 0.0, "poly": {"gukesh": book(0.24, 0.25), "sindarov": book(0.75, 0.76)}})
    assert "gap" not in s and s["best"]["gukesh"] == ("poly", 0.25)
    assert "kalshi --" in status(s)
