import random

import pytest

from models.wcc_match.simulate import (
    Game,
    Pairing,
    match,
    mini_match,
    score_distribution,
    sudden_death,
    tiebreak,
)

EVEN = Pairing(Game(0.3, 0.5, 0.2), Game(0.2, 0.5, 0.3))  # White edge, otherwise equal players


def test_score_distribution_sums_to_one_and_has_right_mean() -> None:
    games = [Game(0.3, 0.6, 0.1)] * 5
    dist = score_distribution(games)
    assert sum(dist.values()) == pytest.approx(1.0)
    assert sum(h / 2 * p for h, p in dist.items()) == pytest.approx(5 * (0.3 + 0.3))


def test_equal_players_win_half_the_time() -> None:
    assert match(EVEN, EVEN, EVEN)["a_wins"] == pytest.approx(0.5)
    assert tiebreak(EVEN, EVEN) == pytest.approx(0.5)


def test_all_draws_go_to_tiebreak() -> None:
    draws = Pairing(Game(0, 1, 0), Game(0, 1, 0))
    strong_rapid = Pairing(Game(1, 0, 0), Game(1, 0, 0))
    res = match(draws, strong_rapid, EVEN)
    assert res["tied_after_classical"] == pytest.approx(1.0)
    assert res["a_wins"] == pytest.approx(1.0)


def test_sudden_death_closed_form() -> None:
    p = Pairing(Game(0.4, 0.4, 0.2), Game(0.4, 0.4, 0.2))  # colour-free: P = 0.4 / (0.4 + 0.2)
    assert sudden_death(p, a_white_first=True) == pytest.approx(2 / 3)


def test_mini_match_two_games() -> None:
    w, t, loss = mini_match([Game(0.5, 0.5, 0.0), Game(0.5, 0.5, 0.0)])
    assert (w, t, loss) == pytest.approx((0.75, 0.25, 0.0))


def test_match_agrees_with_monte_carlo() -> None:
    classical = Pairing(Game(0.25, 0.65, 0.10), Game(0.15, 0.65, 0.20))
    rapid = Pairing(Game(0.35, 0.45, 0.20), Game(0.25, 0.45, 0.30))
    blitz = Pairing(Game(0.40, 0.25, 0.35), Game(0.35, 0.25, 0.40))
    exact = match(classical, rapid, blitz)["a_wins"]

    rng = random.Random(3)

    def play(g: Game) -> float:
        u = rng.random()
        return 1.0 if u < g.win else 0.5 if u < g.win + g.draw else 0.0

    def stage(p: Pairing, n: int, white_first: bool) -> float:
        return sum(play(p.white if (i % 2 == 0) == white_first else p.black) for i in range(n)) - n / 2

    wins, n = 0, 100_000
    for _ in range(n):
        a = sum(play(classical.white) for _ in range(7)) + sum(play(classical.black) for _ in range(7))
        if a != 7:
            wins += a > 7
            continue
        white_first = rng.random() < 0.5
        for p, k in ((rapid, 4), (rapid, 2), (blitz, 2)):
            margin = stage(p, k, white_first)
            if margin:
                wins += margin > 0
                break
        else:
            i = 0
            while True:
                r = play(blitz.white if (i % 2 == 0) == white_first else blitz.black)
                if r != 0.5:
                    wins += r == 1.0
                    break
                i += 1
    assert wins / n == pytest.approx(exact, abs=0.006)
