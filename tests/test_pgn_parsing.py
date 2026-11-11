from pathlib import Path

import polars as pl

from pipeline import pgn_to_parquet as pgn

SAMPLE_PGN = """\
[Event "Test Open"]
[Site "Wijk aan Zee"]
[Date "2023.01.15"]
[White "Alpha"]
[Black "Beta"]
[Result "1-0"]
[WhiteElo "2750"]
[BlackElo "2700"]

1. e4 e5 2. Nf3 {a comment with 99. in it} Nc6 3. Bb5 1-0

[Event "Test Open"]
[Date "2023.??.??"]
[White "Gamma"]
[Black "Delta"]
[Result "1/2-1/2"]
[WhiteElo "?"]

1. d4 d5 1/2-1/2
"""


def write_sample(tmp_path: Path) -> Path:
    path = tmp_path / "sample.pgn"
    path.write_text(SAMPLE_PGN)
    return path


def test_iter_games_splits_games_and_counts_moves(tmp_path: Path) -> None:
    games = list(pgn.iter_games(write_sample(tmp_path), keep_moves=False))
    assert len(games) == 2
    assert games[0]["White"] == "Alpha"
    assert games[0]["n_moves"] == 3  # move number inside the comment is ignored
    assert games[1]["Result"] == "1/2-1/2"
    assert games[1]["Site"] is None


def test_to_frame_casts_ratings_and_partial_dates(tmp_path: Path) -> None:
    df = pgn.to_frame(list(pgn.iter_games(write_sample(tmp_path), keep_moves=True)))
    assert df["WhiteElo"].to_list() == [2750, None]
    assert df["year"].to_list() == [2023, 2023]
    assert df["month"].to_list() == [1, None]
    assert df["date"].dtype == pl.Date
    assert "movetext" in df.columns
