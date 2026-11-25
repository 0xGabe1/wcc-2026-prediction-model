import polars as pl

from pipeline import lichess_broadcast as lb


def _pgn(
    white_elo: str = "2650", fide: str = "123", clk0: str = "1:30:30", result: str = "1-0"
) -> str:
    moves = " ".join(
        f"{i // 2 + 1}. {m} {{ [%clk {clk0}] }}" if i % 2 == 0 else f"{m} {{ [%clk {clk0}] }}"
        for i, m in enumerate(["Nf3", "Nf6", "Ng1", "Ng8"] * 5)
    )
    return (
        f'[Event "Test Open"]\n[White "A"]\n[Black "B"]\n[Result "{result}"]\n[WhiteElo "{white_elo}"]\n'
        f'[BlackElo "2600"]\n[WhiteFideId "{fide}"]\n[BlackFideId "456"]\n[UTCDate "2025.03.01"]\n'
        f'[BroadcastName "Test Open 2025"]\n[GameURL "https://lichess.org/x/1"]\n\n{moves} {result}\n\n'
    )


def test_split_games() -> None:
    assert len(list(lb.split_games(_pgn() + _pgn()))) == 2


def test_filter_game_keeps_elite_classical_with_clocks() -> None:
    row = lb.filter_game(_pgn())
    assert row is not None
    assert row["score"] == 1.0 and row["white_elo"] == 2650 and row["white_fid"] == 123
    assert row["clocks"][0] == 5430.0 and len(row["clocks"]) == 20
    assert row["movetext"].startswith("1. Nf3 Nf6 2. Ng1")
    assert row["event"] == "Test Open 2025" and row["date"] == "2025-03-01"
    assert row["game_id"] == lb.filter_game(_pgn())["game_id"]  # stable


def test_filter_game_drops_the_rest() -> None:
    assert lb.filter_game(_pgn(white_elo="2400")) is None  # below MIN_ELO
    assert lb.filter_game(_pgn(fide="0")) is None  # no FIDE id: engines
    assert lb.filter_game(_pgn(fide="-")) is None
    assert lb.filter_game(_pgn(clk0="0:15:00")) is None  # rapid
    assert lb.filter_game(_pgn(result="*")) is None  # unfinished
    assert (
        lb.filter_game(_pgn().replace('[White "A"]', '[Variant "Chess960"]\n[White "A"]')) is None
    )
    assert (
        lb.filter_game(_pgn().replace("{ [%clk 1:30:30] }", "", 1)) is None
    )  # a ply without a clock


def _clocks(n: int, inc: float, jump: float) -> list[float]:
    """Moves take 60s (every 5th move 2s) with increment inc; jump seconds added after move 40."""
    out, t = [], [5400.0, 5400.0]
    for ply in range(n):
        side, think = ply % 2, 2.0 if (ply // 2) % 5 == 4 else 60.0
        t[side] += inc - think + (jump if ply in (78, 79) else 0.0)
        out.append(t[side])
    return out


def test_time_controls_per_event() -> None:
    games = pl.DataFrame(
        {
            "event": ["A", "A", "B", "C"],
            "clocks": [
                _clocks(90, 30, 1800),
                _clocks(30, 30, 0),
                _clocks(90, 30, 0),
                _clocks(30, 0, 0),
            ],
        }
    )
    tc = {r["event"]: r for r in lb.time_controls(games).iter_rows(named=True)}
    assert tc["A"]["control40"] is True  # one game reached move 41 and gained 30 min
    assert tc["B"]["control40"] is False
    assert tc["C"]["control40"] is None  # no game reached move 41
    assert tc["A"]["increment"] == 30 and tc["C"]["increment"] == 0


def test_round_increment() -> None:
    assert (
        lb.round_increment(27.0) == 30
        and lb.round_increment(-40.0) == 0
        and lb.round_increment(12.0) == 10
    )
