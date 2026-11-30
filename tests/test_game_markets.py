import pytest

from pipeline.game_markets import is_classical_game, outcome_by_colour, players, start_ts, unique


def ev(title: str, slug: str = "chess-a-b-2026-04-03", n: int = 3) -> dict:
    return {"title": title, "slug": slug, "markets": [{}] * n}


def test_is_classical_game() -> None:
    assert is_classical_game(
        ev("Andrey Esipenko vs. Anish Giri - FIDE Candidates 2026 Open (Round 4)")
    )
    assert is_classical_game(ev("Zhongyi Tan vs. Jiner Zhu - FIDE Candidates 2026 Women (Round 8)"))
    assert is_classical_game(ev("Gukesh vs. Sindarov: Game 4"))
    assert is_classical_game(
        ev("Gukesh Dommaraju vs. Javokhir Sindarov - FIDE World Chess Championship 2026 (Game 2)")
    )
    assert not is_classical_game(
        ev("D Gukesh vs. Fabiano Caruana - GCT: Super Rapid & Blitz Poland 2026 | Blitz (Round 23)")
    )
    assert not is_classical_game(
        ev("Chess - FIDE Grand Swiss Winner", slug="chess-fide-grand-swiss-winner", n=42)
    )
    assert not is_classical_game(ev("Gukesh vs. Sindarov: Game 4", slug="other-slug"))


def test_players() -> None:
    assert players("Andrey Esipenko vs. Anish Giri - FIDE Candidates 2026 Open (Round 4)") == (
        "Andrey Esipenko",
        "Anish Giri",
    )
    assert players("Sindarov vs. Gukesh: Game 5") == ("Sindarov", "Gukesh")


def test_outcome_by_colour() -> None:
    w, b = "Sindarov", "Gukesh"
    assert (
        outcome_by_colour(
            "Will Javokhir Sindarov win on 2026-11-29 at FIDE World Chess Championship 2026?", w, b
        )
        == "white"
    )
    assert (
        outcome_by_colour(
            "Will Gukesh Dommaraju win on 2026-11-29 at FIDE World Chess Championship 2026?", w, b
        )
        == "black"
    )
    assert (
        outcome_by_colour(
            "Will Javokhir Sindarov vs. Gukesh Dommaraju end in a draw on 2026-11-29?", w, b
        )
        == "draw"
    )
    w, b = "Praggnanandhaa R", "Yi Wei"
    assert (
        outcome_by_colour("Will Yi Wei win on 2026-04-08 at FIDE Candidates 2026?", w, b) == "black"
    )
    with pytest.raises(ValueError):
        outcome_by_colour("Will someone else win?", w, b)


def test_start_ts_and_unique() -> None:
    assert start_ts({"startTime": "2026-11-29T14:00:00Z"}) == 1795960800
    assert start_ts({"eventDate": "2026-03-31"}) == 1774915200
    assert [
        e["v"]
        for e in unique([{"slug": "a", "v": 1}, {"slug": "a", "v": 2}, {"slug": "b", "v": 3}])
    ] == [2, 3]
