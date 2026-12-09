from datetime import date

import polars as pl

from features.player_features import match_context, window_sums


def test_window_sums_cover_only_earlier_months() -> None:
    # Running totals of games: A plays 1 game in period 1, 2 in period 2, 3 in period 5; B 10 in period 3.
    cum = pl.DataFrame(
        {
            "player_id": ["A", "A", "A", "B"],
            "period": [1, 2, 5, 3],
            "n_all": [1.0, 3.0, 6.0, 10.0],
            "last_period": [1, 2, 5, 3],
        }
    )
    keys = pl.DataFrame(
        {"row": [0, 1, 2, 3, 4], "player_id": ["A", "A", "B", "A", "A"], "period": [6, 3, 4, 2, 5]}
    )
    out = window_sums(keys, cum, 3).sort("row")["n_all"].to_list()
    # row0: A, periods 3-5 -> 3 | row1: A, periods 0-2 -> 3 | row2: B, periods 1-3 -> 10
    # row3: A, periods -1..1 -> 1 | row4: A, periods 2-4 -> 2 (period 5 itself excluded)
    assert out == [3.0, 3.0, 10.0, 1.0, 2.0]


def test_match_lead_from_whites_point_of_view() -> None:
    g = pl.DataFrame(
        {
            "game_id": [1, 2, 3, 4],
            "event_key": ["M", "M", "M", "Open"],
            "Event": ["Match", "Match", "Match", "Open"],
            "round_no": [1, 2, 3, 1],
            "game_no": [None, None, None, None],
            "date": [date(2024, 1, d) for d in (1, 2, 3, 1)],
            "white_id": ["A", "B", "A", "C"],
            "black_id": ["B", "A", "B", "D"],
            "score": [1.0, 0.5, 0.5, 1.0],
        },
        schema_overrides={"game_no": pl.Int32},
    )
    out = match_context(g).sort("game_id")
    assert out["is_match"].to_list() == [True, True, True, False]
    # Before game 2 A leads 1-0, B is White -> -1. Before game 3 A leads 1.5-0.5, A is White -> +1.
    assert out["match_lead"].to_list() == [0.0, -1.0, 1.0, 0.0]
    assert out["match_abs_lead"].to_list() == [0.0, 1.0, 1.0, 0.0]
