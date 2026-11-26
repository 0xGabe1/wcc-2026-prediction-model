import pytest

from pipeline.live_engine import (
    LiveGame,
    Ply,
    clocks,
    fair_price,
    fmt_clock,
    game_probs,
    parse_round,
    to_gukesh,
)

PGN = """[Event "Other"]
[White "Carlsen, Magnus"]
[Black "Caruana, Fabiano"]
[WhiteElo "2830"]
[BlackElo "2790"]
[Result "*"]

1. e4 *

[Event "FIDE World Chess Championship Match"]
[White "Gukesh D"]
[Black "Sindarov, Javokhir"]
[WhiteElo "2710"]
[BlackElo "2782"]
[Result "*"]

1. d4 { [%clk 1:59:53] } 1... d5 { [%clk 1:59:34] } 2. Nf3 { [%clk 1:59:44] } *
"""

MODEL = {
    "name": "fading",
    "eta": ["const", "ev", "sev", "ev*m", "diff", "diff*m"],
    "log_c": ["const", "m", "|ev|", "|ev|*m", "avg"],
    "coef": [0.0, 0.0, 1.2, 0.1, 0.7, -0.1, 0.5, 0.2, -0.4, 0.0, 0.05],
}


def _game(result: str = "*", n: int = 30, gukesh_white: bool = True) -> LiveGame:
    white, black = (
        ("Gukesh D", "Sindarov, Javokhir") if gukesh_white else ("Sindarov, Javokhir", "Gukesh D")
    )
    plies = [Ply(i, "x", "fen", 3600.0 - i) for i in range(1, n + 1)]
    return LiveGame(white, black, 2710.0, 2782.0, result, plies)


def test_parse_round_finds_the_gukesh_game_with_clocks() -> None:
    g = parse_round(PGN)
    assert g.gukesh_white and g.white_elo == 2710 and g.black_elo == 2782
    assert [p.san for p in g.plies] == ["d4", "d5", "Nf3"]
    assert [p.ply for p in g.plies] == [1, 2, 3]
    assert g.plies[0].clock == pytest.approx(7193.0)
    with pytest.raises(ValueError):
        parse_round(PGN.split('[Event "FIDE')[0])


def test_to_gukesh_and_fair_price() -> None:
    assert to_gukesh((0.2, 0.5, 0.3), True) == (0.2, 0.5, 0.3)
    assert to_gukesh((0.2, 0.5, 0.3), False) == (0.3, 0.5, 0.2)
    after = {"W": 0.4, "D": 0.2, "L": 0.1}
    assert fair_price((0.2, 0.6, 0.2), after) == pytest.approx(0.08 + 0.12 + 0.02)
    assert fair_price((0.0, 1.0, 0.0), after) == pytest.approx(0.2)


def test_game_probs_sources() -> None:
    pre = (0.19, 0.60, 0.21)  # Gukesh's view
    # Before move 11: pregame, converted to White's view (Gukesh Black -> mirrored).
    p, src = game_probs(MODEL, _game(gukesh_white=False), ply=10, cp=None, pregame=pre)
    assert src == "pregame" and p == (0.21, 0.60, 0.19)
    # After move 11: position model; a big White eval favours White.
    p, src = game_probs(MODEL, _game(), ply=40, cp=400, pregame=pre)
    assert src == "position" and sum(p) == pytest.approx(1.0) and p[0] > 0.6
    # Final position of a finished game: the result.
    p, src = game_probs(MODEL, _game(result="0-1"), ply=30, cp=-900, pregame=pre)
    assert src == "result" and p == (0.0, 0.0, 1.0)


def test_clocks_take_each_sides_latest_move() -> None:
    g = _game(n=5)
    assert clocks(g, 1) == (3599.0, None)
    assert clocks(g, 4) == (3597.0, 3596.0)
    assert fmt_clock(5400.0) == "1:30" and fmt_clock(None) == "--:--"


def test_clock_game_probs_applies_only_in_range() -> None:
    from pipeline.live_engine import clock_game_probs
    from tests.test_clock_model import CLOCK_PARAMS

    assert clock_game_probs(None, _game(), 30, 0) is None
    assert clock_game_probs(CLOCK_PARAMS, _game(), 10, 0) is None  # before the position model
    p = clock_game_probs(CLOCK_PARAMS, _game(), 30, 0)
    assert p is not None and sum(p) == pytest.approx(1.0)
    assert clock_game_probs(CLOCK_PARAMS, _game(result="1-0"), 30, 0) == (1.0, 0.0, 0.0)
