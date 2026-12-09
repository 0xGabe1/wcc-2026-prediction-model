"""
Infer a game's time format (classical / rapid / blitz) from the PGN TimeControl tag.

FIDE's definitions use the time for 60 moves: base time + 60 x increment, per player.
  blitz      <= 10 minutes
  rapid      > 10 and < 60 minutes
  classical  >= 60 minutes
"""

from __future__ import annotations

import re
from typing import Literal

Format = Literal["classical", "rapid", "blitz", "unknown"]

LABELS: dict[str, Format] = {
    "classical": "classical",
    "standard": "classical",
    "rapid": "rapid",
    "blitz": "blitz",
    "bullet": "blitz",
}

# "90+30", "5400+30", "3 + 2", "600"
SIMPLE_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:\+\s*(\d+(?:\.\d+)?))?$")
# PGN-standard multi-period: "40/5400+30:1800+30", "40/9000:16/5400:0"
PERIOD_RE = re.compile(r"^(?:(\d+)/)?(\d+)(?:\+(\d+))?$")
# Free text: "90 min + 30 sec", "3 mins +2 secs increment", "3' + 2''/mv"
TEXT_MIN_RE = re.compile(r"(\d+)\s*(?:min|minutes|mins|')")
TEXT_SEC_RE = re.compile(r"(\d+)\s*(?:sec|seconds|secs|s\b|'')")


def format_from_minutes(minutes_for_60_moves: float) -> Format:
    if minutes_for_60_moves <= 10:
        return "blitz"
    if minutes_for_60_moves < 60:
        return "rapid"
    return "classical"


def _simple(base: float, inc: float) -> float:
    """Minutes for 60 moves. Bases above 150 are taken as seconds (180+2 = 3 min), otherwise minutes."""
    base_min = base / 60 if base > 150 else base
    return base_min + inc  # 60 moves x inc seconds = inc minutes


def _periods(tc: str) -> float | None:
    """PGN-standard periods: only the first period's time plus its increment decide the format."""
    m = PERIOD_RE.match(tc.split(":")[0])
    if not m:
        return None
    _, base, inc = m.groups()
    return int(base) / 60 + int(inc or 0)


def parse_time_control(tag: str | None) -> Format:
    if tag is None:
        return "unknown"
    tc = tag.strip().lower()
    if not tc or tc in {"?", "-"}:
        return "unknown"
    if tc in LABELS:
        return LABELS[tc]
    if m := SIMPLE_RE.match(tc):
        return format_from_minutes(_simple(float(m.group(1)), float(m.group(2) or 0)))
    if ("/" in tc or ":" in tc) and (minutes := _periods(tc.replace(" ", ""))) is not None:
        return format_from_minutes(minutes)
    if mins := TEXT_MIN_RE.search(tc):
        sec = TEXT_SEC_RE.search(tc[mins.end() :])
        return format_from_minutes(int(mins.group(1)) + (int(sec.group(1)) if sec else 0))
    for word, fmt in LABELS.items():
        if word in tc:
            return fmt
    return "unknown"
