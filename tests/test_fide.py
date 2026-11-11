from datetime import date
from pathlib import Path

from pipeline.fide_download import file_name, month_range
from pipeline.fide_list import month_from_file, monthly_ratings, players_snapshot

# Real header + rows copied from FIDE files (trailing spaces matter).
OLD_STYLE = """\
ID Number      Name                                                         Fed Sex Tit  WTit OTit           JAN15 Gms K  B-day Flag
46616543       Gukesh D                                                     IND M                            1600  0   40 2006
14205483       Sindarov, Javokhir                                           UZB M                            2111  7   40 2005
"""

NEW_STYLE = """\
ID Number      Name                                                         Fed Sex Tit  WTit OTit           FOA OCT26 Gms K  B-day Flag
46616543       Gukesh D                                                     IND M   GM                           2686  0   10 2006
14205483       Sindarov, Javokhir                                           UZB M   GM                           2747  12  10 2005
1026321        't Hart, Joost                                               NED M                                0     0   0  1963
"""

SNAPSHOT = """\
ID Number      Name                                                         Fed Sex Tit  WTit OTit           FOA SRtng SGm SK RRtng RGm Rk BRtng BGm BK B-day Flag
46616543       Gukesh D                                                     IND M   GM                           2710  0   10 2686  0   10 2659  0   10 2006
14205483       Sindarov, Javokhir                                           UZB M   GM                           2782  0   10 2755  18  10 2725  0   10 2005
"""


def test_month_range_crosses_year_end() -> None:
    months = month_range(date(2015, 11, 1), date(2016, 2, 1))
    assert months == [date(2015, 11, 1), date(2015, 12, 1), date(2016, 1, 1), date(2016, 2, 1)]


def test_file_name_round_trips() -> None:
    assert file_name("standard", date(2015, 1, 1)) == "standard_jan15frl.zip"
    assert file_name("blitz", date(2026, 10, 1)) == "blitz_oct26frl.zip"
    assert month_from_file(Path("rapid_sep19frl.zip")) == ("rapid", date(2019, 9, 1))


def test_old_style_monthly_list() -> None:
    df = monthly_ratings(OLD_STYLE, "standard", date(2015, 1, 1))
    assert df["fide_id"].to_list() == [46616543, 14205483]
    assert df["rating"].to_list() == [1600, 2111]
    assert df["games"].to_list() == [0, 7]
    assert df["k"].to_list() == [40, 40]


def test_new_style_monthly_list_drops_unrated() -> None:
    df = monthly_ratings(NEW_STYLE, "rapid", date(2026, 10, 1))
    assert df["fide_id"].to_list() == [46616543, 14205483]  # unrated 't Hart dropped
    assert df["rating"].to_list() == [2686, 2747]
    assert df["games"].to_list() == [0, 12]
    assert df["list"].cast(str).to_list() == ["rapid", "rapid"]


def test_players_snapshot() -> None:
    df = players_snapshot(SNAPSHOT)
    gukesh, sindarov = df.rows(named=True)
    assert gukesh["name"] == "Gukesh D"
    assert (gukesh["standard"], gukesh["rapid"], gukesh["blitz"]) == (2710, 2686, 2659)
    assert sindarov["fed"] == "UZB" and sindarov["title"] == "GM"
    assert (sindarov["standard"], sindarov["rapid"], sindarov["blitz"]) == (2782, 2755, 2725)
    assert sindarov["birth_year"] == 2005
    assert not gukesh["inactive"]


def test_players_snapshot_inactive_flag() -> None:
    inactive_row = (
        "1074563        't Hart, Johan                                               NED M"
        "                                1829  0   40 0     0   0  0     0   0  1953  i   "
    )
    df = players_snapshot(SNAPSHOT.splitlines()[0] + "\n" + inactive_row)
    assert df["inactive"].to_list() == [True]
    assert df["standard"].to_list() == [1829]
