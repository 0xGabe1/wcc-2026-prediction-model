import shutil

import polars as pl
import pytest

from features.engine import fens_from, game_measures, move_accuracy, run, win_pct

SCHOLAR = "1. e4 e5 2. Bc4 Nc6 3. Qh5 Nf6 4. Qxf7# 1-0"


def test_win_pct_and_accuracy_anchors() -> None:
    assert win_pct(0) == pytest.approx(50.0)
    assert win_pct(400) > 80 and win_pct(-400) < 20
    assert move_accuracy(60.0, 60.0) == pytest.approx(100.0, abs=0.01)
    assert move_accuracy(60.0, 10.0) < 15.0


def test_fens_from_skips_opening_plies() -> None:
    assert len(fens_from(SCHOLAR, start_ply=0)) == 8  # start position + 7 plies
    assert len(fens_from(SCHOLAR, start_ply=4)) == 4  # after plies 4, 5, 6, 7
    assert fens_from("1. e4 e5 2. Ke3 Ke6 3. Qxh8", start_ply=0) == []  # illegal move


def test_game_measures_attributes_moves_to_the_right_side() -> None:
    # start_ply even -> first move White's. White keeps 0; Black then blunders to +500; White holds.
    m = game_measures([0, 0, 500, 500], start_ply=0)
    assert m["white_moves"] == 2 and m["black_moves"] == 1
    assert m["white_acpl"] == 0 and m["white_blunders"] == 0
    assert m["black_acpl"] == 500 and m["black_blunders"] == 1
    assert m["white_accuracy"] > 99 and m["black_accuracy"] < 30
    # odd start ply -> first move is Black's, so White's blunder is the second move
    odd = game_measures([0, 0, -500], start_ply=1)
    assert odd["black_moves"] == 1 and odd["white_blunders"] == 1 and odd["black_blunders"] == 0


@pytest.mark.skipif(shutil.which("stockfish") is None, reason="stockfish not installed")
def test_run_finds_mate(tmp_path) -> None:
    run(
        pl.DataFrame(
            {"game_id": [7], "movetext": [SCHOLAR]},
            schema={"game_id": pl.UInt32, "movetext": pl.Utf8},
        ),
        workers=1,
        nodes=2_000,
        directory=tmp_path,
        start_ply=4,
    )
    evals = pl.read_parquet(tmp_path / "evals-00000.parquet")["evals"][0].to_list()
    assert len(evals) == 4
    assert evals[-2] > 5_000  # after 3...Nf6 White has mate in 1
    run(
        pl.DataFrame(
            {"game_id": [7], "movetext": [SCHOLAR]},
            schema={"game_id": pl.UInt32, "movetext": pl.Utf8},
        ),
        workers=1,
        nodes=2_000,
        directory=tmp_path,
        start_ply=4,
    )  # resume: nothing new
    assert len(list(tmp_path.glob("evals-*.parquet"))) == 1
