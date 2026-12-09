import chess
import numpy as np

from features.tension import form, material, regrets, tension_from_lines, win_pct


def test_tension_counts_moves_that_hold() -> None:
    n_hold, gap = tension_from_lines([0, -5, -300, -400])
    assert n_hold == 2
    assert np.isclose(gap, win_pct(np.array([0.0]))[0] - win_pct(np.array([-5.0]))[0])


def test_only_move_and_capped_gap() -> None:
    n_hold, gap = tension_from_lines([1000, -1000, -1000])  # winning vs losing: ~95 points
    assert n_hold == 1
    assert gap == 50.0  # capped at GAP_CAP


def test_single_legal_move_has_no_gap() -> None:
    assert tension_from_lines([150]) == (1, 0.0)


def test_regret_signs_follow_the_mover() -> None:
    # Positions after plies 20, 21, 22 (White's view). Ply 21 is White's move: eval falls 0 -> -200,
    # so White's regret is positive. Ply 22 is Black's move: eval rises back to 0, Black's regret positive.
    reg = regrets(np.array([0.0, -200.0, 0.0]), start_ply=20)
    assert np.isnan(reg[0])
    assert reg[1] > 0 and reg[2] > 0
    assert np.isclose(reg[1], reg[2])


def test_form_uses_each_sides_last_moves_only() -> None:
    reg = np.array([np.nan, 10.0, 2.0, 20.0, 4.0])  # plies 20..24: 21, 23 White; 22, 24 Black
    fw, fb = form(reg, start_ply=20, n=1)
    assert list(fw) == [0.0, 10.0, 10.0, 20.0, 20.0]
    assert list(fb) == [0.0, 0.0, 2.0, 2.0, 4.0]


def test_material_counts_and_opposite_bishops() -> None:
    npm, pawns, queens, ocb = material(chess.Board())
    assert (npm, pawns, queens, ocb) == (62.0, 16, 1, 0)
    # White bishop on c1 (dark), Black bishop on c8 (light): opposite colours.
    assert material(chess.Board("2b1k3/8/8/8/8/8/8/2B1K3 w - - 0 1"))[3] == 1
    # Same colour: c1 (dark) and f8 (dark).
    assert material(chess.Board("4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1"))[3] == 0
