import pytest

from models.wcc_match.market_report import fills, gukesh_book, positions


def holder(wallet: str, outcome: int, amount: float, cost: float = 0.0) -> dict:
    return {
        "proxy_wallet": wallet,
        "name": wallet,
        "pseudonym": None,
        "outcome_index": outcome,
        "amount": amount,
        "entry_cost_usdc": cost,
    }


def test_positions_combine_both_markets() -> None:
    # A: Gukesh Yes 100 + Sindarov No 50 -> 150 if Gukesh wins. B: Sindarov Yes 80 + Gukesh Yes 30 -> hedged-ish.
    holders = {
        "gukesh": [{"holders": [holder("A", 0, 100, 25), holder("B", 0, 30, 8)]}],
        "sindarov": [{"holders": [holder("A", 1, 50, 12), holder("B", 0, 80, 60)]}],
    }
    pos = {r["wallet"]: r for r in positions(holders).iter_rows(named=True)}
    assert pos["A"]["payoff_if_gukesh"] == 150 and pos["A"]["payoff_if_sindarov"] == 0
    assert pos["A"]["net_gukesh_shares"] == 150 and pos["A"]["cost"] == pytest.approx(37)
    assert pos["B"]["net_gukesh_shares"] == pytest.approx(30 - 80)


def test_fill_direction() -> None:
    t = {
        "proxy_wallet": "w",
        "name": "w",
        "size": 10.0,
        "price": 0.7,
        "timestamp": 0,
        "transaction_hash": "x",
    }
    df = fills(
        {
            "gukesh": [
                {**t, "side": "SELL", "outcome_index": 0}
            ],  # selling Gukesh Yes: less Gukesh exposure
            "sindarov": [
                {**t, "side": "BUY", "outcome_index": 1}
            ],  # buying Sindarov No: more Gukesh exposure
        }
    )
    assert df["gukesh_flow"].to_list() == [-10.0, 10.0]


def test_sindarov_book_maps_to_gukesh_prices() -> None:
    books = {
        "gukesh": {
            "bids": [{"price": "0.24", "size": "10"}],
            "asks": [{"price": "0.26", "size": "5"}],
        },
        "sindarov": {
            "bids": [{"price": "0.75", "size": "20"}],
            "asks": [{"price": "0.77", "size": "7"}],
        },
    }
    rows = {(r["side"], r["price"], r["via"]) for r in gukesh_book(books).iter_rows(named=True)}
    assert ("ask", 0.25, "Sindarov Yes") in rows  # a Sindarov bid at 0.75 = selling Gukesh at 0.25
    assert ("bid", 0.23, "Sindarov Yes") in rows
