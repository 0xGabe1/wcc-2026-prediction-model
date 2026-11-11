import pytest

from pipeline.time_control import parse_time_control


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("Classical", "classical"),
        ("Rapid", "rapid"),
        ("Blitz", "blitz"),
        ("90+30", "classical"),
        ("5400+30", "classical"),
        ("60+30", "classical"),
        ("2700+15", "classical"),  # 45 min + 60 x 15 s = 60 min, FIDE's classical threshold
        ("45+10", "rapid"),  # 45 + 10 = 55 min
        ("15+10", "rapid"),
        ("10+5", "rapid"),
        ("3+2", "blitz"),
        ("180+2", "blitz"),
        ("600", "blitz"),
        ("600+5", "rapid"),
        ("300+5", "blitz"),  # 5 + 5 = 10 min
        ("40/5400+30:1800+30", "classical"),
        ("40/9000:16/5400:0", "classical"),
        ("90 min + 30 sec per move", "classical"),
        ("3 mins +2 secs increment", "blitz"),
        ("15 mins + 10 secs increment", "rapid"),
        ("3' + 2''/mv from move 1", "blitz"),
        ("100 minutes/40 moves + 40 minutes/rest with 30 seconds increment", "classical"),
        (None, "unknown"),
        ("?", "unknown"),
        ("-", "unknown"),
    ],
)
def test_parse_time_control(tag: str | None, expected: str) -> None:
    assert parse_time_control(tag) == expected
