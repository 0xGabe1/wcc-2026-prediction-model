import json

import pytest

from pipeline.live_recorder import poly_fee
from pipeline.live_trader import (
    Ledger,
    Level,
    Limits,
    MarketInfo,
    Order,
    asks_of,
    decide,
    fair_prob,
    game_markets,
    ledger_from_log,
    load_env,
    outcome_of,
    pick_event,
    plan_fill,
    results_before,
)

INFO = MarketInfo(
    yes="Y", no="N", rate=0.05, exponent=1.0, tick="0.01", neg_risk=True, min_shares=5
)
MARKETS = {
    o: MarketInfo(f"{o}-y", f"{o}-n", 0.05, 1.0, "0.01", True, 5)
    for o in ("gukesh", "draw", "sindarov")
}
LIMITS = Limits(budget=100, max_order=20, max_position=40, min_edge=0.05, max_jump_cp=150)


def book(*levels: tuple[float, float]) -> dict:
    return {"asks": [{"price": str(p), "size": str(s)} for p, s in levels], "bids": []}


def empty_books() -> dict:
    return {(o, s): book() for o in MARKETS for s in ("yes", "no")}


def row(
    ply: int = 34, cp: int = 0, g=(0.08, 0.72, 0.20), g_clock=None, source: str = "position"
) -> dict:
    return {"ply": ply, "cp": cp, "g": g, "g_clock": g_clock, "source": source}


# --------------------------------------------------------------------------- #
def test_load_env_strips_quotes_comments_and_export() -> None:
    text = "# c\nPOLY_PRIVATE_KEY='0xabc'\nexport POLY_SIGNATURE_TYPE=1\n\nBAD LINE\nPOLY_FUNDER=\"0xdef\"\n"
    assert load_env(text) == {
        "POLY_PRIVATE_KEY": "0xabc",
        "POLY_SIGNATURE_TYPE": "1",
        "POLY_FUNDER": "0xdef",
    }


def test_pick_event_matches_game_number_exactly() -> None:
    events = [
        {"title": "Gukesh vs. Sindarov: Game 16", "slug": "x"},
        {"title": "Sindarov vs. Gukesh: Game 7", "slug": "g7"},
        {"title": "2026 World Chess Championship: Winner", "slug": "w"},
    ]
    assert pick_event(events, 7)["slug"] == "g7"
    with pytest.raises(ValueError):
        pick_event(events, 6)


def test_outcome_of_questions() -> None:
    assert (
        outcome_of("Will Gukesh Dommaraju win on 2026-11-30 at FIDE World Chess Championship 2026?")
        == "gukesh"
    )
    assert (
        outcome_of("Will Gukesh Dommaraju vs. Javokhir Sindarov end in a draw on 2026-11-30?")
        == "draw"
    )
    assert (
        outcome_of(
            "Will Javokhir Sindarov win on 2026-11-30 at FIDE World Chess Championship 2026?"
        )
        == "sindarov"
    )
    with pytest.raises(ValueError):
        outcome_of("Will it rain?")


def test_game_markets_reads_tokens_and_fees() -> None:
    def m(q: str, y: str, n: str) -> dict:
        return {
            "question": q,
            "clobTokenIds": json.dumps([y, n]),
            "feesEnabled": True,
            "feeSchedule": {"rate": 0.05, "exponent": 1},
            "orderPriceMinTickSize": 0.01,
            "negRisk": True,
            "orderMinSize": 5,
        }

    ev = {
        "markets": [
            m("Will Gukesh Dommaraju win on x?", "1", "2"),
            m("Will Gukesh Dommaraju vs. Javokhir Sindarov end in a draw on x?", "3", "4"),
            m("Will Javokhir Sindarov win on x?", "5", "6"),
        ]
    }
    out = game_markets(ev)
    assert out["draw"].yes == "3" and out["draw"].no == "4"
    assert out["sindarov"].rate == 0.05 and out["sindarov"].neg_risk
    with pytest.raises(ValueError):
        game_markets({"markets": ev["markets"][:2]})


def test_results_before_from_broadcast_pgn() -> None:
    def g(rnd: int, white: str, black: str, res: str) -> str:
        return f'[Round "{rnd}.1"]\n[White "{white}"]\n[Black "{black}"]\n[Result "{res}"]\n\n{res}\n\n'

    s, k = "Sindarov, Javokhir", "Gukesh D"
    pgn = g(1, s, k, "1/2-1/2") + g(2, k, s, "1-0") + g(3, s, k, "1-0") + g(4, k, s, "*")
    assert results_before(pgn, 4) == ("sindarov", ["D", "W", "L"])
    with pytest.raises(ValueError):
        results_before(pgn, 5)  # game 4 not finished


# --------------------------------------------------------------------------- #
def test_fair_prob_takes_the_worse_model_per_side() -> None:
    main, clock = (0.08, 0.72, 0.20), (0.06, 0.70, 0.24)
    assert fair_prob(main, clock, "draw", "yes") == pytest.approx(0.70)
    assert fair_prob(main, clock, "sindarov", "no") == pytest.approx(0.76)
    assert fair_prob(main, None, "gukesh", "no") == pytest.approx(0.92)


def test_asks_sorted_best_first() -> None:
    assert [lv.price for lv in asks_of(book((0.99, 1), (0.59, 10), (0.63, 5)))] == [
        0.59,
        0.63,
        0.99,
    ]


def test_plan_fill_walks_levels_while_edge_clears() -> None:
    asks = [Level(0.59, 10), Level(0.62, 10), Level(0.68, 100)]
    plan = plan_fill(asks, fair=0.72, room=100, info=INFO, limits=LIMITS)
    assert plan is not None
    limit, shares, cost, edge, profit = plan
    assert limit == 0.62 and shares == 20  # 0.68 leaves 0.72 - 0.68 - fee < 0.05
    per59, per62 = 0.59 + poly_fee(0.59, 0.05), 0.62 + poly_fee(0.62, 0.05)
    assert cost == pytest.approx(10 * per59 + 10 * per62)
    assert edge == pytest.approx(0.72 - per62)
    assert profit == pytest.approx(10 * (0.72 - per59) + 10 * (0.72 - per62))


def test_plan_fill_respects_dollar_room_and_minimum_size() -> None:
    _, shares, cost, _, _ = plan_fill([Level(0.40, 1000)], 0.70, room=10, info=INFO, limits=LIMITS)
    assert shares == 24 and cost <= 10  # floor(10 / (0.40 + 0.012))
    assert (
        plan_fill([Level(0.40, 4)], 0.70, room=10, info=INFO, limits=LIMITS) is None
    )  # < 5 shares
    assert (
        plan_fill([Level(0.99, 100)], 1.10, room=10, info=INFO, limits=LIMITS) is None
    )  # outside price band
    assert (
        plan_fill([Level(0.68, 100)], 0.72, room=10, info=INFO, limits=LIMITS) is None
    )  # edge too small


# --------------------------------------------------------------------------- #
def test_decide_picks_largest_expected_profit() -> None:
    books = empty_books()
    books[("draw", "yes")] = book((0.59, 1000))  # edge 0.72 - 0.602 ~ 0.118
    books[("sindarov", "no")] = book((0.68, 1000))  # edge 0.80 - 0.691 ~ 0.109
    order, why = decide(row(), 0, books, MARKETS, Ledger(), LIMITS)
    assert why == "ok" and order is not None
    assert order.key == ("draw", "yes") and order.token == "draw-y"
    assert order.cost <= LIMITS.max_order


def test_decide_guards() -> None:
    books = empty_books()
    books[("draw", "yes")] = book((0.40, 1000))
    assert decide(row(source="pregame"), 0, books, MARKETS, Ledger(), LIMITS)[0] is None
    assert decide(row(ply=10), 0, books, MARKETS, Ledger(), LIMITS)[0] is None
    assert decide(row(cp=-60), 100, books, MARKETS, Ledger(), LIMITS)[0] is None  # 160 cp jump
    assert decide(row(), None, books, MARKETS, Ledger(), LIMITS)[0] is None
    # clock model disagrees: draw 0.50 under the clock model kills a 0.40 + fee buy at min_edge 0.05? no: 0.50-0.412>0.05
    o, _ = decide(row(g_clock=(0.1, 0.44, 0.46)), 0, books, MARKETS, Ledger(), LIMITS)
    assert o is None  # 0.44 - 0.412 < 0.05


def test_decide_respects_ledger() -> None:
    books = empty_books()
    books[("draw", "yes")] = book((0.40, 1000))
    books[("draw", "no")] = book((0.20, 1000))
    led = Ledger()
    first, _ = decide(row(), 0, books, MARKETS, led, LIMITS)
    assert first is not None and first.key == ("draw", "yes")
    led.add(first, 34)
    # same outcome-side, same ply: no second order; opposite side never bought (draw NO is not +EV anyway)
    again, _ = decide(row(), 0, books, MARKETS, led, LIMITS)
    assert again is None
    # next ply: allowed again, but capped at max_position (40) minus what is held
    nxt, _ = decide(row(ply=35), 0, books, MARKETS, led, LIMITS)
    assert nxt is not None and nxt.cost <= 40 - first.cost + 1e-9
    # budget exhausted
    full = Ledger(spent=99.5)
    assert decide(row(ply=36), 0, books, MARKETS, full, LIMITS)[0] is None


def test_decide_never_buys_opposite_of_holding() -> None:
    books = empty_books()
    books[("sindarov", "yes")] = book((0.05, 1000))  # cheap Sindarov YES, model 0.20
    led = Ledger(by_key={("sindarov", "no"): 10.0})
    order, _ = decide(row(), 0, books, MARKETS, led, LIMITS)
    assert order is None


def test_ledger_from_log_counts_only_matching_mode() -> None:
    o = Order("draw", "yes", "t", 0.59, 20, 12.04, 0.72, 0.11, 2.2)
    rec = {"kind": "order", "ply": 34, "order": o.__dict__, "counted": True}
    lines = [
        json.dumps({**rec, "live": True}),
        json.dumps({**rec, "live": False}),
        json.dumps({**rec, "live": True, "counted": False}),
        json.dumps({"kind": "position", "live": True}),
    ]
    led = ledger_from_log(lines, live=True)
    assert led.spent == pytest.approx(12.04)
    assert led.by_key[("draw", "yes")] == pytest.approx(12.04)
    assert ("draw", "yes", 34) in led.traded


def test_edge_table_covers_every_outcome_side() -> None:
    from pipeline.live_trader import edge_table

    books = empty_books()
    books[("draw", "yes")] = book((0.59, 1000), (0.60, 5))
    table = edge_table(row(), books, MARKETS)
    assert len(table) == 6
    draw_yes = next(e for e in table if e["outcome"] == "draw" and e["side"] == "yes")
    assert draw_yes["ask"] == 0.59 and draw_yes["size"] == 1000
    assert draw_yes["edge"] == pytest.approx(0.72 - 0.59 - poly_fee(0.59, 0.05), abs=1e-4)
    assert all(e["edge"] is None for e in table if e is not draw_yes)


def test_order_and_stop_texts() -> None:
    from pipeline.live_trader import order_text, stop_text

    o = Order("draw", "yes", "t", 0.59, 20, 12.04, 0.72, 0.11, 2.2)
    txt = order_text(o, True, 12.04, 100, live=True, san="Qd7")
    assert txt.startswith("[LIVE] FILLED: buy draw YES 20 @ <= 0.59 after Qd7")
    assert "spent $12.04 of $100.00" in txt
    assert "UNKNOWN" in order_text(o, None, 12.04, 100, live=False, san="Qd7")
    led = Ledger()
    led.add(o, 34)
    assert stop_text("game over 1/2-1/2", led, False, 6) == (
        "[DRY] game 6 trader stopped (game over 1/2-1/2). Spent $12.04: draw YES $12.04"
    )
