import polars as pl
import pytest

from pipeline.live_stream import outcome_quote, subscribed
from pipeline.live_table import (
    MARKET_SCHEMA,
    MODEL_SCHEMA,
    joined,
    market_rows,
    model_row,
)

TOKENS = {"gukesh": "MG", "sindarov": "MS"}
GAME = {o: {"yes": f"{o}-Y", "no": f"{o}-N"} for o in ("gukesh", "draw", "sindarov")}
META = {"t": 0.0, "src": "meta", "tokens": TOKENS, "round": "R", "game_tokens": GAME, "game": 13}


def book(t: float, asset: str, bid: float, ask: float) -> dict:
    msg = {
        "asset_id": asset,
        "timestamp": str(int(t * 1000)),
        "bids": [{"price": str(bid), "size": "10"}],
        "asks": [{"price": str(ask), "size": "10"}],
    }
    return {"t": t, "src": "poly", "msg": msg}


def test_outcome_quote_mirrors_the_no_book() -> None:
    tops = {"Y": (0.20, 0.25), "N": (0.78, 0.79)}
    # sell Yes at max(0.20, 1 - 0.79); buy Yes at min(0.25, 1 - 0.78)
    assert outcome_quote(tops, "Y", "N") == pytest.approx((0.21, 0.22))
    assert subscribed(TOKENS, GAME)[:2] == ["MG", "MS"] and len(subscribed(TOKENS, GAME)) == 8


def test_market_rows_attribute_books_to_market_and_outcome() -> None:
    rows = market_rows(
        [
            META,
            book(1.0, "draw-Y", 0.60, 0.64),
            book(2.0, "MG", 0.011, 0.013),
            book(3.0, "draw-Y", 0.60, 0.64),  # unchanged: no row
            {"t": 4.0, "src": "poly", "msg": {"event_type": "last_trade_price", "asset_id": "gukesh-N",
                                               "price": "0.87", "timestamp": "4000"}},
        ]
    )  # fmt: skip
    keys = [(r["t"], r["market"], r["outcome"]) for r in rows]
    assert (1.0, "game", "draw") in keys and (2.0, "match", "gukesh") in keys
    assert not any(t == 3.0 for t, _, _ in keys)
    draw = next(r for r in rows if r["outcome"] == "draw")
    assert draw["mid"] == pytest.approx(0.62) and draw["exchange_ms"] == 1000
    trade = next(r for r in rows if r["t"] == 4.0)
    assert (trade["market"], trade["outcome"]) == ("game", "gukesh")
    assert trade["last_trade"] == pytest.approx(0.13)  # a No trade at 0.87 is Yes at 0.13


def _engine(t: float, ply: int, models: bool) -> dict:
    g = [0.2, 0.5, 0.3]
    e = {"t": t, "round": "R", "ply": ply, "san": "x", "cp": 10, "clock_white": 1.0,
         "clock_black": 1.0, "g_win": 0.1, "g_draw": 0.6, "g_loss": 0.3, "fair": 0.05,
         "source": "position" if models else "pregame"}  # fmt: skip
    for m in ("clock", "material", "maia"):
        e[f"g_{m}"] = g if models else None
        e[f"fair_{m}"] = 0.07 if models else None
    return e


def test_model_row_uses_pregame_before_move_11() -> None:
    early, late = model_row(_engine(1.0, 5, False)), model_row(_engine(2.0, 25, True))
    assert (
        early["models_from"] == "pregame"
        and early["maia_win"] == 0.1
        and early["clock_fair"] == 0.05
    )
    assert (
        late["models_from"] == "models"
        and late["maia_loss"] == 0.3
        and late["material_fair"] == 0.07
    )


def test_joined_never_uses_a_later_model_row() -> None:
    models = pl.DataFrame(
        [model_row(_engine(10.0, 20, True)), model_row(_engine(20.0, 21, True))],
        schema=MODEL_SCHEMA,
        orient="row",
    )
    market = pl.DataFrame(
        [
            {
                "t": 5.0,
                "exchange_ms": None,
                "market": "game",
                "outcome": "draw",
                "bid": 0.6,
                "ask": 0.64,
                "mid": 0.62,
                "last_trade": None,
            },
            {
                "t": 15.0,
                "exchange_ms": None,
                "market": "game",
                "outcome": "sindarov",
                "bid": 0.2,
                "ask": 0.3,
                "mid": 0.25,
                "last_trade": None,
            },
            {
                "t": 25.0,
                "exchange_ms": None,
                "market": "match",
                "outcome": "gukesh",
                "bid": 0.01,
                "ask": 0.03,
                "mid": 0.02,
                "last_trade": None,
            },
        ],
        schema=MARKET_SCHEMA,
        orient="row",
    )
    j = joined(market, models).sort("t")
    assert j["ply"].to_list() == [None, 20, 21]
    assert j["clock_minus_mid"][1] == pytest.approx(0.3 - 0.25)  # Sindarov = Gukesh loss
    assert j["maia_minus_mid"][2] == pytest.approx(0.07 - 0.02)  # match market vs fair price
