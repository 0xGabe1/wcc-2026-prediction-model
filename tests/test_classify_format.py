from datetime import date

import polars as pl

from pipeline.classify_format import classify

LABELS = pl.DataFrame(
    {
        "event": [
            "Tata Steel Masters",
            "Tata Steel Masters",
            "Mixed Match",
            "World Cup",
            "World Cup",
        ],
        "site": [None, None, None, "Goa IND", "Goa IND"],
        "year": [2024, 2024, None, 2025, 2025],
        "round_from": [1, 14, None, None, None],
        "round_to": [13, 99, None, None, None],
        "game_from": [None, None, None, 1, 3],
        "game_to": [None, None, None, 2, 99],
        "format": ["classical", "blitz", "exclude", "classical", "exclude"],
    },
    schema_overrides={
        "site": pl.Utf8,
        "year": pl.Int16,
        **{c: pl.Int32 for c in ("round_from", "round_to", "game_from", "game_to")},
    },
)

# fide_id, month, standard, rapid, blitz
RATINGS = pl.DataFrame(
    {
        "fide_id": [1, 2],
        "month": [date(2024, 5, 1)] * 2,
        "standard": [2700, 2600],
        "rapid": [2650, 2550],
        "blitz": [2620, 2500],
    },
    schema_overrides={"standard": pl.Int16, "rapid": pl.Int16, "blitz": pl.Int16},
).lazy()


def game(
    event: str, rnd: str, day: date | None, white: str = "A", black: str = "B", **kw: object
) -> dict:
    return {
        "Event": event,
        "Site": kw.get("site", "Somewhere"),
        "Round": rnd,
        "date": day,
        "year": day.year if day else kw.get("year"),
        "White": white,
        "Black": black,
        "WhiteFideId": kw.get("wid"),
        "BlackFideId": kw.get("bid"),
        "WhiteElo": kw.get("welo"),
        "BlackElo": kw.get("belo"),
        "TimeControl": kw.get("tc"),
        "Result": kw.get("result", "1-0"),
        "n_moves": kw.get("moves", 40),
    }


def run(rows: list[dict]) -> list[tuple[str, str]]:
    lf = pl.DataFrame(
        rows,
        schema={
            "Event": pl.Utf8,
            "Site": pl.Utf8,
            "Round": pl.Utf8,
            "date": pl.Date,
            "year": pl.Int16,
            "White": pl.Utf8,
            "Black": pl.Utf8,
            "WhiteFideId": pl.Utf8,
            "BlackFideId": pl.Utf8,
            "WhiteElo": pl.Int32,
            "BlackElo": pl.Int32,
            "TimeControl": pl.Utf8,
            "Result": pl.Utf8,
            "n_moves": pl.Int32,
        },
    ).lazy()
    out = classify(lf, LABELS, RATINGS).sort("game_id").collect()
    return list(zip(out["format"], out["tc_source"], strict=True))


def test_labels_override_everything_and_respect_round_ranges() -> None:
    d = date(2024, 1, 20)
    result = run(
        [
            game("Tata Steel Masters", "5.1", d, tc="3+2"),  # label beats a contradicting tag
            game("Tata Steel Masters", "14.1", d, "C", "D"),
            game(
                "Mixed Match", "1.1", None, "E", "F"
            ),  # blank year in labels matches yearless games...
            game("Mixed Match", "1.1", date(2026, 3, 1), "G", "H"),  # ...but not dated ones
        ]
    )
    assert result[0] == ("classical", "label")
    assert result[1] == ("blitz", "label")
    assert result[2] == ("exclude", "label")
    assert result[3][1] != "label"


def test_labels_match_site_and_game_within_round() -> None:
    result = run(
        [
            game("World Cup", "3.2", None, "A", "B", site="Goa IND", year=2025),  # classical game 2
            game("World Cup", "3.4", None, "C", "D", site="Goa IND", year=2025),  # tiebreak game 4
            game(
                "World Cup", "3.2", date(2025, 11, 8), "E", "F", site="Lichess"
            ),  # other site: no label
        ]
    )
    assert result[0] == ("classical", "label")
    assert result[1] == ("exclude", "label")
    assert result[2][1] != "label"


def test_exclusions_then_tag_then_keywords() -> None:
    d = date(2024, 3, 1)
    result = run(
        [
            game("Kasparov Simul", "1", d),
            game("Titled Tuesday", "1", date(2024, 3, 2), "C", "D"),
            game("Pro League", "1", date(2024, 3, 3), "E", "F", site="chess.com INT"),
            game("City Open", "1", date(2024, 3, 4), "G", "H", tc="90+30"),
            game("City Rapid Open", "1", date(2024, 3, 5), "I", "J"),
            game("Night Blitz", "1", date(2024, 3, 6), "K", "L"),
            game("Club Playoff", "1", date(2024, 3, 7), "M", "N"),
            game("GCT Rapid and Blitz 2026 | Blitz", "1", date(2024, 3, 8), "O", "P"),
            game(
                "Rapid & Blitz Cup", "1", date(2024, 3, 9), "Q", "R"
            ),  # both words, no section: undecided
        ]
    )
    assert [r[0] for r in result][:8] == [
        "exclude",
        "exclude",
        "exclude",
        "classical",
        "rapid",
        "blitz",
        "exclude",
        "blitz",
    ]
    assert [r[1] for r in result][:8] == [
        "exclude",
        "exclude",
        "exclude",
        "tag",
        "keyword",
        "keyword",
        "keyword",
        "keyword",
    ]
    assert result[8][1] != "keyword"


def test_per_day_needs_real_looking_dates() -> None:
    d1, d2 = date(2024, 4, 1), date(2024, 4, 2)
    rows = [
        # Classical open: one round per day.
        game("Spring Open", "1.1", d1, "A", "B"),
        game("Spring Open", "2.1", d2, "A", "C"),
        # Same structure but every round stamped on one date (like Tata Steel 2026).
        *[game("Collapsed Masters", f"{r}.1", d1, f"P{r}", f"Q{r}") for r in range(1, 6)],
    ]
    result = run(rows)
    assert result[:2] == [("classical", "per_day"), ("classical", "per_day")]
    assert all(r == ("unknown", "none") for r in result[2:])


def test_elo_tags_matching_rapid_list_mark_event_rapid() -> None:
    d = date(2024, 5, 10)
    result = run(
        [
            # Three rounds in one day, Elo tags equal the players' rapid ratings.
            game("Club Champs", f"{r}", d, "A", "B", wid="1", bid="2", welo=2650, belo=2550)
            for r in (1, 2, 3)
        ]
    )
    assert result == [("rapid", "elo_tag")] * 3


def test_elo_tags_matching_standard_list_are_not_evidence() -> None:
    d = date(2024, 5, 10)
    result = run(
        [
            game("Club Champs", f"{r}", d, "A", "B", wid="1", bid="2", welo=2700, belo=2600)
            for r in (1, 2, 3)
        ]
    )
    assert result == [("unknown", "none")] * 3


def test_rapid_series_and_chess960_without_format_words() -> None:
    d = date(2024, 3, 1)
    result = run(
        [
            game("TechM GCL 2024", "1", d, "A", "B"),
            game("Triveni - upGrad: Wei, Yi - So, Wesley", "1", date(2024, 3, 2), "C", "D"),
            game("FTX Crypto Cup 2022", "1", date(2024, 3, 3), "E", "F"),
            game("2025 Speed Chess Championship", "1", date(2024, 3, 4), "G", "H"),
            game("Champions Showdown 9LX", "1", date(2024, 3, 5), "I", "J"),
            game(
                "Esipenko-Rapport m cl", "1", date(2024, 3, 6), "K", "L"
            ),  # classical match: untouched
        ]
    )
    assert [r[0] for r in result] == ["rapid", "rapid", "rapid", "blitz", "exclude", "classical"]


def test_per_day_rejects_a_pair_meeting_twice_in_a_day() -> None:
    d1, d2 = date(2024, 4, 1), date(2024, 4, 2)
    result = run(
        [
            # Rapid knockout: game 1 and game 2 of one pairing on the same day (each its own broadcast event).
            game("3rd Place Match | Game 1: A - B", "31.1", d1, "A", "B", result="1-0", moves=48),
            game(
                "3rd Place Match | Game 2: B - A", "32.1", d1, "B", "A", result="1/2-1/2", moves=64
            ),
            # The same classical game recorded by two sources: still one game.
            game("City Open", "1", d2, "C", "D", moves=50),
            game("City Open 2024", "1", d2, "C", "D", moves=47),  # truncated copy
        ]
    )
    assert [r[0] for r in result[:2]] == ["unknown", "unknown"]
    assert result[2:] == [("classical", "per_day")] * 2
