import json

import numpy as np

from pipeline import live_stream as ls

PGN = (
    '[White "Gukesh D"]\n[Black "Sindarov, Javokhir"]\n[Result "{res}"]\n\n'
    "1. d4 {{ [%clk 1:59:53] }} 1... d5 {{ [%clk 1:59:34] }}{more} {res}\n\n"
)


def _game(more: str = "", res: str = "*") -> str:
    return PGN.format(more=more, res=res)


def test_splitter_returns_each_game_once_complete() -> None:
    sp = ls.PgnSplitter()
    text = _game() + '[White "A"]\n[Black "B"]\n\n1. e4 *\n\n'
    out = [g for line in text.splitlines(keepends=True) if (g := sp.feed(line))]
    assert len(out) == 2
    assert out[0].startswith('[White "Gukesh D"]') and "1. d4" in out[0]
    assert ls.gukesh_plies(out[1]) is None  # not the Gukesh game


def test_gukesh_plies_and_tracker() -> None:
    plies, res = ls.gukesh_plies(_game())
    assert [(p, s) for p, s, _ in plies] == [(1, "d4"), (2, "d5")] and plies[0][2] == 7193
    tr = ls.MoveTracker()
    first = tr.update(plies, res)
    assert [e["san"] for e in first] == ["d4", "d5"] and all(e["backfill"] for e in first)
    assert tr.update(plies, res) == []  # same PGN pushed again
    plies3, _ = ls.gukesh_plies(_game(" 2. Nf3 { [%clk 1:59:44] }"))
    assert [(e["san"], e.get("backfill")) for e in tr.update(plies3, "*")] == [("Nf3", None)]
    done = tr.update(plies3, "1/2-1/2")
    assert done == [{"ply": 3, "san": None, "clock": None, "result": "1/2-1/2"}]
    assert tr.update(plies3, "1/2-1/2") == []


def test_tops_and_gukesh_quote_use_the_mirror() -> None:
    tokens = {"gukesh": "G", "sindarov": "S"}
    tops: dict = {}
    book = [
        {
            "asset_id": "G",
            "bids": [{"price": "0.24", "size": "10"}],
            "asks": [{"price": "0.26", "size": "5"}],
        },
        {
            "asset_id": "S",
            "bids": [{"price": "0.75", "size": "10"}],
            "asks": [{"price": "0.77", "size": "5"}],
        },
    ]
    ls.tops_from(book, tops)
    assert ls.gukesh_quote(tops, tokens) == (0.24, 0.25)  # ask from 1 - Sindarov bid
    ls.tops_from(
        {"price_changes": [{"asset_id": "S", "best_bid": "0.75", "best_ask": "0.755"}]}, tops
    )
    assert ls.gukesh_quote(tops, tokens) == (0.245, 0.25)


def test_report_measures_delay_after_each_move(tmp_path) -> None:
    tokens = {"gukesh": "G", "sindarov": "S"}

    def pc(t: float, bid: str) -> dict:
        return {
            "t": t,
            "src": "poly",
            "msg": {
                "timestamp": str(int((t - 0.2) * 1000)),
                "price_changes": [{"asset_id": "G", "best_bid": bid, "best_ask": "0.30"}],
            },
        }

    rows = [
        {"t": 0.0, "src": "meta", "tokens": tokens},
        {"t": 0.5, "src": "lichess", "ply": 1, "san": "d4", "clock": 1.0, "backfill": True},
        pc(1.0, "0.20"),
        {"t": 10.0, "src": "lichess", "ply": 2, "san": "d5", "clock": 1.0},
        pc(13.0, "0.21"),
        {"t": 50.0, "src": "lichess", "ply": 3, "san": "Nf3", "clock": 1.0},
        pc(52.0, "0.21"),  # no change in the quote
        pc(90.0, "0.22"),
    ]
    path = tmp_path / "log.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    moves, recv, exch = ls.timelines(ls.read_log([path]))
    assert [m["san"] for m in moves] == ["d5", "Nf3"]  # backfill skipped
    assert recv.tolist() == [13.0, 90.0]  # first quote after connecting is not a change
    assert np.allclose(recv - exch, 0.2)
    assert ls.first_change_after(10.0, recv) == 3.0 and ls.first_change_after(95.0, recv) is None
    out = ls.report([path])
    assert "| 1...d5 |" in out and "| 3.0 |" in out


def test_games_in_splits_a_round_pgn() -> None:
    text = _game() + '[White "A"]\n[Black "B"]\n\n1. e4 *'  # last game without trailing blank line
    games = list(ls.games_in(text))
    assert len(games) == 2 and ls.gukesh_plies(games[0]) is not None
