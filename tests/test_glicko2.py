import pytest

from features.glicko2 import Rating, inflate_rd, update


def test_glickman_worked_example() -> None:
    """The example in Glickman's 'Example of the Glicko-2 system' (tau = 0.5)."""
    player = Rating(1500, 200, 0.06)
    results = [
        (Rating(1400, 30), 1.0),
        (Rating(1550, 100), 0.0),
        (Rating(1700, 300), 0.0),
    ]
    new = update(player, results, tau=0.5)
    assert new.r == pytest.approx(1464.06, abs=0.01)
    assert new.rd == pytest.approx(151.52, abs=0.01)
    assert new.sigma == pytest.approx(0.05999, abs=1e-5)


def test_no_games_only_inflates_rd() -> None:
    player = Rating(1800, 100, 0.06)
    new = update(player, [])
    assert new.r == 1800
    assert new.sigma == 0.06
    assert new.rd == pytest.approx(inflate_rd(100, 0.06))
    assert new.rd > 100


def test_inflating_k_periods_matches_k_single_steps() -> None:
    rd = 80.0
    for _ in range(5):
        rd = inflate_rd(rd, 0.06)
    assert rd == pytest.approx(inflate_rd(80.0, 0.06, periods=5))


def test_draw_against_equal_opponent_keeps_rating() -> None:
    new = update(Rating(2000, 60, 0.06), [(Rating(2000, 60), 0.5)])
    assert new.r == pytest.approx(2000, abs=1e-9)
    assert new.rd < 60 + 1  # one game barely moves a well-established RD
