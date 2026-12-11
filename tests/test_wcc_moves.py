import math

import pytest

from pipeline.wcc_moves import bonus, elapsed, first_arrivals, move_table

PGN = """[Event "t"]
[White "A"]
[Black "B"]
[Result "*"]

1. e4 { [%clk 1:59:50] } 1... e5 { [%clk 1:59:00] } 2. Nf3 { [%clk 1:58:50] } *
"""


def test_bonus_adds_half_hour_on_move_40_and_increment_from_move_40() -> None:
    assert bonus(1) == 0.0
    assert bonus(78) == 0.0  # Black's move 39
    assert bonus(79) == 1800.0 + 30.0  # White's move 40: both the bonus and the increment
    assert bonus(80) == 1800.0 + 30.0
    assert bonus(81) == 30.0


def test_elapsed_sums_both_players_time() -> None:
    # White uses 10 s, Black 60 s, White 60 s
    assert elapsed([7190.0, 7140.0, 7130.0]) == [10.0, 70.0, 130.0]


def test_elapsed_counts_the_move_40_bonus_as_no_time_used() -> None:
    clocks = [7200.0] * 78 + [7200.0 - 5 + 1830.0]  # White's move 40 took 5 s
    assert elapsed(clocks)[-1] == pytest.approx(5.0)


def test_elapsed_is_nan_after_a_missing_clock() -> None:
    out = elapsed([7190.0, None, 7180.0])
    assert out[0] == 10.0 and math.isnan(out[1]) and math.isnan(out[2])


def test_first_arrivals_drops_backfill_other_rounds_and_relay_errors() -> None:
    final = {1: "e4", 2: "e5"}
    rows = [
        {"src": "lichess", "round": "r", "ply": 1, "san": "e4", "t": 105.0},
        {"src": "lichess", "round": "r", "ply": 1, "san": "e4", "t": 100.0},
        {"src": "lichess", "round": "r", "ply": 2, "san": "d5", "t": 110.0},  # relay error
        {"src": "lichess", "round": "r", "ply": 2, "san": "e5", "t": 120.0, "backfill": True},
        {"src": "lichess", "round": "x", "ply": 2, "san": "e5", "t": 130.0},
        {"round": "r", "ply": 2, "san": "e5", "t": 140.0},  # engine-log row
    ]
    assert first_arrivals(rows, "r", final) == {1: 100.0, 2: 140.0}


def test_move_table_uses_log_where_live_and_the_rule_elsewhere() -> None:
    # start 1000; White uses 10 s, Black 60 s, White 60 s: played at 1010, 1070, 1130; finished at 1160
    t = move_table(1, PGN, 1000.0, {1: 1040.0, 2: 5000.0}, 1160.0)
    assert t["played_est"].to_list() == [1010.0, 1070.0, 1130.0]
    assert t["finish_gap"][0] == 30.0
    # ply 1 logged live; ply 2's 'arrival' is a catch-up (> LIVE_MAX_DELAY late) and is dropped
    assert t["arrived"].to_list() == [1040.0, None, None]
    assert t["seen_from"].to_list() == ["log", "rebuilt", "rebuilt"]
    assert t["seen"].to_list() == [1040.0, 1070.0 + 30.0 + 60.0, 1130.0 + 30.0 + 60.0]


def test_move_table_never_lets_a_negative_finish_gap_bring_moves_forward() -> None:
    t = move_table(1, PGN, 1000.0, {}, 1100.0)  # 'finished' before the last move's rebuilt time
    assert t["seen"].to_list() == [1070.0, 1130.0, 1190.0]
