"""
Lichess broadcast database: elite classical over-the-board games with move-by-move clock times.

Source: database.lichess.org/broadcast, one zstd-compressed PGN per month (CC BY-SA 4.0: attribute Lichess;
anything published from it carries the same licence). Downloaded to data/raw/lichess_broadcast/ (read-only
afterwards); decompressed on the fly with the `zstd` command-line tool.

Kept games (filter_game): standard chess (no FEN / Variant: drops Freestyle), both players have a FIDE id
(drops engine events such as TCEC) and FIDE rating
>= MIN_ELO, the first clock reading is >= CLASSICAL_MIN seconds (classical), at least MIN_PLIES plies, a
result, and a clock on every ply.

Time control per event (time_controls): every game in a broadcast round set (BroadcastName) plays the same,
pre-announced time control, so it is read off the event's clocks rather than the free-text TimeControl
header:
  control40   some game in the event gains >= CONTROL_JUMP seconds on the move-40 clock reading
              (a second time period after move 40); only games that reach move 41 can show it, which is
              why it is pooled per event rather than read per game (a short draw would look control-free)
  increment   the event's median, over games, of each game's largest move-to-move clock gain before
              move 40 (a fast move gains about the increment), rounded to INCREMENTS
These are event-level facts known before any game starts, so using them is not lookahead.

Output: data/processed/broadcast_games.parquet, one row per game:
  game_id (UInt32, stable hash of GameURL/Site), date, year, event, white, black, white_fid, black_fid,
  white_elo, black_elo, score (White: 1 / 0.5 / 0), movetext (SAN, no comments), clocks (seconds after
  each ply, the mover's clock), control40, increment

Usage:
  uv run python -m pipeline.lichess_broadcast download        # resumable; skips files already present
  uv run python -m pipeline.lichess_broadcast build
"""

from __future__ import annotations

import hashlib
import io
import re
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import chess.pgn
import polars as pl

RAW = Path("data/raw/lichess_broadcast")
OUT = Path("data/processed/broadcast_games.parquet")
LIST_URL = "https://database.lichess.org/broadcast/list.txt"
FROM_YEAR = 2021
MIN_ELO = 2500
CLASSICAL_MIN = 60 * 60
MIN_PLIES = 20
CONTROL_JUMP = 10 * 60
INCREMENTS = (0, 5, 10, 15, 30, 60)
RESULT = {"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}
UA = {"User-Agent": "chess-wcc-research"}
HEADER = re.compile(r'^\[(\w+) "(.*)"\]$', re.MULTILINE)


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def month_urls(from_year: int = FROM_YEAR) -> list[str]:
    with urllib.request.urlopen(urllib.request.Request(LIST_URL, headers=UA), timeout=30) as r:
        urls = r.read().decode().split()
    keep = [u for u in urls if int(re.search(r"_(\d{4})-\d{2}\.pgn", u).group(1)) >= from_year]
    return sorted(keep)


def download(from_year: int = FROM_YEAR) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for url in month_urls(from_year):
        dest = RAW / url.rsplit("/", 1)[1]
        if dest.exists():
            continue
        tmp = dest.with_suffix(".part")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(url, headers=UA), timeout=120
                ) as r:
                    tmp.write_bytes(r.read())
                break
            except OSError as exc:
                print(f"  {dest.name}: {exc}, retrying", file=sys.stderr)
                time.sleep(5 * (attempt + 1))
        else:
            raise SystemExit(f"could not download {url}")
        tmp.rename(dest)
        print(f"{dest.name}: {dest.stat().st_size / 1e6:.1f} MB", file=sys.stderr)


# --------------------------------------------------------------------------- #
# Parsing (pure)
# --------------------------------------------------------------------------- #
def split_games(text: str) -> Iterator[str]:
    """Game chunks of a PGN file (each starts with its [Event header)."""
    starts = [m.start() for m in re.finditer(r"^\[Event ", text, re.MULTILINE)]
    for a, b in zip(starts, [*starts[1:], len(text)], strict=True):
        yield text[a:b]


def headers_ok(h: dict[str, str], min_elo: int = MIN_ELO) -> bool:
    """Cheap pre-filter on headers before the full parse."""
    for key in ("WhiteFideId", "BlackFideId"):
        fid = h.get(key, "")
        if not fid.isdigit() or int(fid) == 0:
            return False
    if h.get("Result") not in RESULT:
        return False
    if "FEN" in h or h.get("Variant", "Standard") != "Standard":  # Chess960 / Freestyle events
        return False
    try:
        return min(int(h.get("WhiteElo", "0")), int(h.get("BlackElo", "0"))) >= min_elo
    except ValueError:
        return False


def game_id(h: dict[str, str]) -> int:
    key = h.get("GameURL") or "|".join(
        h.get(k, "") for k in ("Site", "Date", "Round", "White", "Black")
    )
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=4).digest(), "big")


def filter_game(chunk: str, min_elo: int = MIN_ELO) -> dict | None:
    """The row for one PGN game, or None if it isn't an elite classical game with a clock on every ply."""
    h = dict(HEADER.findall(chunk))
    if not headers_ok(h, min_elo):
        return None
    game = chess.pgn.read_game(io.StringIO(chunk))
    if game is None or game.errors:
        return None
    sans, clocks, board = [], [], game.board()
    for node in game.mainline():
        sans.append(board.san(node.move))
        board.push(node.move)
        clocks.append(node.clock())
    if len(sans) < MIN_PLIES or any(c is None for c in clocks) or clocks[0] < CLASSICAL_MIN:
        return None
    movetext = " ".join(f"{i // 2 + 1}. {s}" if i % 2 == 0 else s for i, s in enumerate(sans))
    date = h.get("UTCDate") or h.get("Date", "")
    return {
        "game_id": game_id(h),
        "date": date.replace(".", "-"),
        "event": h.get("BroadcastName") or h.get("Event", ""),
        "white": h.get("White", ""),
        "black": h.get("Black", ""),
        "white_fid": int(h["WhiteFideId"]),
        "black_fid": int(h["BlackFideId"]),
        "white_elo": float(h["WhiteElo"]),
        "black_elo": float(h["BlackElo"]),
        "score": RESULT[h["Result"]],
        "movetext": movetext,
        "clocks": [float(c) for c in clocks],
    }


def max_gain_before_40(clocks: list[float]) -> float:
    """Largest gain of one side's clock between its consecutive moves, moves 2-39 (about the increment)."""
    gains = [clocks[i] - clocks[i - 2] for i in range(2, min(len(clocks), 78))]
    return max(gains, default=0.0)


def control_jump(clocks: list[float]) -> float | None:
    """Biggest clock gain of either side from move 39 to move 41 (None if the game ended before move 41).

    clocks[i] is the mover's clock after ply i + 1, so index 80 / 81 is White's / Black's move 41 and
    index 76 / 77 their move 39. Spanning two moves catches the added time whether the broadcast shows it
    on the move-40 or the move-41 reading.
    """
    jumps = [clocks[i] - clocks[i - 4] for i in (80, 81) if i < len(clocks)]
    return max(jumps) if jumps else None


def round_increment(x: float) -> int:
    return min(INCREMENTS, key=lambda inc: abs(inc - max(x, 0.0)))


def time_controls(games: pl.DataFrame) -> pl.DataFrame:
    """Per event: control40 (a time period added at move 40) and the increment in seconds."""
    per_game = games.select(
        "event",
        pl.col("clocks").map_elements(max_gain_before_40, return_dtype=pl.Float64).alias("gain"),
        pl.col("clocks").map_elements(control_jump, return_dtype=pl.Float64).alias("jump"),
    )
    reached = pl.col("jump").is_not_null()
    return per_game.group_by("event").agg(
        # null when no game in the event reached move 41 (unknown, not "no control")
        pl.when(reached.any()).then(pl.col("jump").max() >= CONTROL_JUMP).alias("control40"),
        pl.col("gain")
        .median()
        .map_elements(round_increment, return_dtype=pl.Int64)
        .alias("increment"),
    )


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def read_month(path: Path) -> str:
    return subprocess.run(
        ["zstd", "-dc", str(path)], check=True, capture_output=True
    ).stdout.decode("utf-8", errors="replace")


def build() -> pl.DataFrame:
    rows: list[dict] = []
    files = sorted(RAW.glob("*.pgn.zst"))
    if not files:
        raise SystemExit("no files: run `download` first")
    for path in files:
        before = len(rows)
        rows.extend(
            r for chunk in split_games(read_month(path)) if (r := filter_game(chunk)) is not None
        )
        print(f"{path.name}: {len(rows) - before:,} games", file=sys.stderr)
    games = pl.DataFrame(rows, schema_overrides={"game_id": pl.UInt32}).unique(
        "game_id", keep="first"
    )
    games = (
        games.with_columns(
            pl.col("date").str.to_date("%Y-%m-%d", strict=False),
        )
        .with_columns(pl.col("date").dt.year().alias("year"))
        .filter(pl.col("year") >= FROM_YEAR)
    )
    games = games.join(time_controls(games), on="event", how="left").sort("date", "game_id")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    games.write_parquet(OUT)
    print(f"{games.height:,} games -> {OUT}", file=sys.stderr)
    return games


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download":
        download()
    elif cmd == "build":
        build()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
