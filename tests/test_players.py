from datetime import date

import polars as pl

from pipeline.players import add_player_ids, dedupe, name_keys, name_to_fide, resolve_by_rating


def frame(rows: list[dict]) -> pl.LazyFrame:
    base = {
        "White": "A",
        "Black": "B",
        "WhiteFideId": None,
        "BlackFideId": None,
        "year": 2025,
        "Result": "1-0",
        "n_moves": 40,
        "event_key": "E1",
        "Round": "1",
        "tc_source": "tag",
        "date": date(2025, 1, 1),
    }
    return pl.DataFrame(
        [base | r for r in rows],
        schema_overrides={
            "WhiteFideId": pl.Utf8,
            "BlackFideId": pl.Utf8,
            "year": pl.Int16,
            "date": pl.Date,
        },
    ).lazy()


def test_names_inherit_fide_id_and_unknown_names_are_normalised() -> None:
    lf = frame(
        [
            {"White": "Sindarov, Javokhir", "WhiteFideId": "14205483", "Black": "Dürr, Jörg"},
            {"White": "Sindarov, Javokhir", "Black": "DURR,  Jorg"},  # same names, no IDs
        ]
    )
    out = add_player_ids(lf, name_to_fide(lf)).collect()
    assert out["white_id"].to_list() == ["14205483", "14205483"]
    assert out["black_id"].to_list() == ["n:durr, jorg", "n:durr, jorg"]


def test_ambiguous_name_is_not_mapped() -> None:
    lf = frame(
        [
            {"White": "Wang, Yue", "WhiteFideId": "1"},
            {"White": "Wang, Yue", "WhiteFideId": "2"},
            {"White": "Wang, Yue", "Round": "2"},
        ]
    )
    out = add_player_ids(lf, name_to_fide(lf)).collect()
    assert out["white_id"].to_list() == ["1", "2", "n:wang, yue"]


def test_dedupe_keeps_best_event_copy_and_distinct_games() -> None:
    lf = frame(
        [
            {"event_key": "Broadcast", "tc_source": "label", "Round": "1"},
            {"event_key": "Dump", "tc_source": "per_day", "Round": "1"},  # same game, worse source
            {
                "event_key": "Dump",
                "tc_source": "per_day",
                "Round": "2",
                "n_moves": 55,
            },  # a different game
            {"event_key": "Broadcast", "tc_source": "label", "Round": "1"},  # exact repeat
        ]
    )
    lf = lf.with_columns(white_id=pl.col("White"), black_id=pl.col("Black"))
    out = dedupe(lf).sort("n_moves").collect()
    assert out.select("event_key", "n_moves").rows() == [("Broadcast", 40), ("Dump", 55)]


def test_name_keys() -> None:
    df = pl.DataFrame({"name": ["Vachier-Lagrave, Maxime", "Ding Liren", "Anand"]})
    keys = df.select(name_keys("name", with_surname=True)).to_series().to_list()
    assert sorted(keys[0]) == ["vachier lagrave", "vachier lagrave m", "vachier lagrave maxime"]
    assert keys[1] == ["ding liren"]
    assert keys[2] == ["anand"]


def test_resolve_by_rating_uses_elo_tag_to_pick_the_right_player() -> None:
    fide_players = pl.DataFrame(
        {
            "fide_id": ["5000017", "1", "2", "3"],
            "name": ["Anand, Viswanathan", "Anand, Vikram", "So, Wesley", "So, Wilma"],
        }
    ).lazy()
    standard = pl.DataFrame(
        {
            "fide_id": ["5000017", "1", "2", "3"],
            "month": [date(2025, 5, 1)] * 4,
            "rating": [2750, 1800, 2755, 2745],
        }
    ).lazy()
    lf = pl.DataFrame(
        {
            "game_id": [1, 2, 3],
            "White": ["Anand", "So, W", "So, W"],
            "Black": ["Nobody", "Nobody", "Nobody"],
            "WhiteElo": [2753, 2775, 2750],  # game 3: both So W candidates within 25 -> ambiguous
            "BlackElo": [None, None, None],
            "year": [2025, 2025, 2025],
            "month": [6, 6, 6],  # May list counts as "the month before"
            "white_id": ["n:anand", "n:so, w", "n:so, w"],
            "black_id": ["n:nobody"] * 3,
        },
        schema_overrides={"BlackElo": pl.Int32, "year": pl.Int16, "month": pl.Int8},
    ).lazy()
    out = resolve_by_rating(lf, fide_players, standard).sort("game_id").collect()
    assert out["white_id"].to_list() == ["5000017", "2", "n:so, w"]
    assert out["black_id"].to_list() == ["n:nobody"] * 3
