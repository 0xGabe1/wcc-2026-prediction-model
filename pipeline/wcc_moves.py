"""
When was each move of the 2026 World Championship played, and when did it reach us?

No public source gives wall-clock times per move, so they are rebuilt from the broadcast PGN's clocks. In a
classical game one clock is always running, so the time since the start after ply k is the sum of the time
each player has used:

  used on a move = mover's previous clock - clock after the move + bonus
  bonus          = 30 min on move 40, and 30 s per move from move 40 on (TimeControl "120'/40m +
                   30'/end, 30/move from move 41"; the PGN clock after the move already includes it).
                   The increment is already in the clock after move 40: counting it from move 41 put
                   every logged game's delay up by 60 s (30 s per player) from move 41 on.
  played_est     = round start (Lichess startsAt) + elapsed

PGN clocks are whole seconds, so each move's time is good to about a second and errors do not build up.
The unknowns are the real start time and the relay delay; both are in `delay` = our arrival - played_est,
measured on the games we followed live (pipeline.live_stream / live_engine logs: games 2, 3, 6, 13). A
logged arrival more than LIVE_MAX_DELAY after the move is a catch-up (we connected late) and is dropped.

`seen` is when the backtest lets the model see the move: our own first arrival where we logged it, else
  played_est + max(finish_gap, 0) + SEEN_BUFFER,   finish_gap = finishedAt - played_est of the last ply
Within a game the delay is flat (game 3: about 79 s throughout, game 13: about 35 s), so one anchor per
game is enough. finish_gap carries the late start; finishedAt seems not to carry Lichess's broadcast delay
(in game 3 it came 30-40 s before our arrival of the last move), hence the buffer: with 60 s every logged
move of games 2, 3, 6 and 13 had arrived by `seen`. Seeing a move later than we would have live can only
hurt the model, never leak.

Saves:
  data/raw/lichess_wcc/broadcast.json, game_<NN>.pgn          the broadcast as served (new raw source)
  data/processed/backtest/moves.parquet  game, ply, san, clock, elapsed, played_est, arrived (our log's
                                         first receive time, where we have one), delay = arrived - played_est,
                                         finish_gap, seen, seen_from ('log' or 'rebuilt')

Usage:
  uv run python -m pipeline.wcc_moves fetch      # download the broadcast (skips files already saved)
  uv run python -m pipeline.wcc_moves build      # rebuild moves.parquet and print the delays
"""

from __future__ import annotations

import argparse
import io
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import chess.pgn
import polars as pl

from pipeline.live_trader import BROADCAST_JSON, fetch_text

RAW = Path("data/raw/lichess_wcc")
LIVE = Path("data/raw/live")
OUT = Path("data/processed/backtest")
START_CLOCK = 7200.0
BONUS_MOVE, BONUS = 40, 1800.0
INCREMENT_FROM, INCREMENT = 40, 30.0
GAMES = range(1, 14)
LIVE_MAX_DELAY = 600.0  # s; a later 'arrival' was a catch-up after we connected
SEEN_BUFFER = 60.0  # s added to the finish gap for moves we did not log


# --------------------------------------------------------------------------- #
# Pure pieces
# --------------------------------------------------------------------------- #
def bonus(ply: int) -> float:
    """Time added to the mover's clock with this ply (1 = White's first move)."""
    move = (ply + 1) // 2
    return (BONUS if move == BONUS_MOVE else 0.0) + (INCREMENT if move >= INCREMENT_FROM else 0.0)


def elapsed(clocks: Sequence[float | None]) -> list[float]:
    """Seconds since the start after each ply, from the mover's clock after each ply (NaN once a clock
    is missing, since the sum can no longer be trusted)."""
    prev, total, out, broken = [START_CLOCK, START_CLOCK], 0.0, [], False
    for i, c in enumerate(clocks):
        side = i % 2
        if c is None or broken:
            broken = True
            out.append(math.nan)
            continue
        total += prev[side] - c + bonus(i + 1)
        prev[side] = c
        out.append(total)
    return out


def plies(pgn_text: str) -> tuple[dict[str, str], list[tuple[int, str, float | None]]]:
    """Headers and (ply, SAN, clock) of the first game in a PGN."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ValueError("empty PGN")
    board, rows = game.board(), []
    for i, node in enumerate(game.mainline(), start=1):
        rows.append((i, board.san(node.move), node.clock()))
        board.push(node.move)
    return dict(game.headers), rows


def first_arrivals(
    log_rows: Iterable[dict], round_id: str, final: dict[int, str]
) -> dict[int, float]:
    """Our first receive time of each ply, from stream ('lichess' rows) or engine-log rows of one round.
    Backfilled rows (moves we only saw when we connected) and rows whose SAN differs from the final PGN
    (relay errors, later corrected) are dropped."""
    out: dict[int, float] = {}
    for r in log_rows:
        if r.get("round") != round_id or r.get("backfill") or r.get("ply") is None:
            continue
        if r.get("src") not in (None, "lichess"):
            continue
        ply, san = int(r["ply"]), r.get("san")
        if final.get(ply) != san:
            continue
        out[ply] = min(out.get(ply, math.inf), float(r["t"]))
    return out


def move_table(
    game: int, pgn_text: str, starts_at: float, arrivals: dict[int, float], finished_at: float
) -> pl.DataFrame:
    _, rows = plies(pgn_text)
    el = elapsed([c for _, _, c in rows])
    live = {
        p: t
        for p, t in arrivals.items()
        if not math.isnan(el[p - 1]) and t - (starts_at + el[p - 1]) <= LIVE_MAX_DELAY
    }
    last = next((e for e in reversed(el) if not math.isnan(e)), math.nan)
    gap = finished_at - (starts_at + last)
    table = pl.DataFrame(
        {
            "game": [game] * len(rows),
            "ply": [p for p, _, _ in rows],
            "san": [s for _, s, _ in rows],
            "clock": [c for _, _, c in rows],
            "elapsed": el,
            "played_est": [starts_at + e for e in el],
            "arrived": [live.get(p) for p, _, _ in rows],
        },
        schema_overrides={"clock": pl.Float64, "arrived": pl.Float64},
    ).with_columns(pl.col("elapsed").fill_nan(None), pl.col("played_est").fill_nan(None))
    return table.with_columns(
        (pl.col("arrived") - pl.col("played_est")).alias("delay"),
        pl.lit(gap).alias("finish_gap"),
        pl.coalesce("arrived", pl.col("played_est") + max(gap, 0.0) + SEEN_BUFFER).alias("seen"),
        pl.when(pl.col("arrived").is_not_null())
        .then(pl.lit("log"))
        .otherwise(pl.lit("rebuilt"))
        .alias("seen_from"),
    )


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def rounds(raw: Path = RAW) -> dict[int, dict]:
    data = json.loads((raw / "broadcast.json").read_text())
    return {int(r["name"].split()[-1]): r for r in data["rounds"] if r["name"].startswith("Game ")}


def fetch(raw: Path = RAW) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "broadcast.json").write_text(fetch_text(BROADCAST_JSON))
    for game, r in sorted(rounds(raw).items()):
        dest = raw / f"game_{game:02d}.pgn"
        if game not in GAMES or dest.exists() or not r.get("finished"):
            continue
        dest.write_text(fetch_text(f"https://lichess.org/api/broadcast/round/{r['id']}.pgn"))
        print(f"game {game}: saved {dest}")


def log_rows(live: Path = LIVE) -> list[dict]:
    rows = []
    for p in sorted(live.glob("*_stream.jsonl")) + sorted(live.glob("*_engine.jsonl")):
        with p.open() as f:
            for line in f:
                if '"lichess"' in line or "_engine" in p.name:
                    rows.append(json.loads(line))
    return rows


def build(raw: Path = RAW, live: Path = LIVE, out: Path = OUT) -> pl.DataFrame:
    logs = log_rows(live)
    tables = []
    for game, r in sorted(rounds(raw).items()):
        path = raw / f"game_{game:02d}.pgn"
        if not path.exists():
            continue
        text = path.read_text()
        _, rows = plies(text)
        final = {p: s for p, s, _ in rows}
        arrivals = first_arrivals(logs, r["id"], final)
        tables.append(
            move_table(game, text, r["startsAt"] / 1000, arrivals, r["finishedAt"] / 1000)
        )
    moves = pl.concat(tables)
    out.mkdir(parents=True, exist_ok=True)
    moves.write_parquet(out / "moves.parquet")
    return moves


def delay_summary(moves: pl.DataFrame) -> pl.DataFrame:
    return (
        moves.filter(pl.col("delay").is_not_null())
        .group_by("game")
        .agg(
            pl.len().alias("plies_logged"),
            pl.col("delay").quantile(0.1).alias("p10"),
            pl.col("delay").median().alias("median"),
            pl.col("delay").quantile(0.9).alias("p90"),
            pl.col("delay").min().alias("min"),
            pl.col("delay").max().alias("max"),
            pl.col("finish_gap").first().alias("finish_gap"),
            (pl.col("delay") <= pl.col("finish_gap").clip(lower_bound=0) + SEEN_BUFFER)
            .mean()
            .alias("share_by_rule"),
        )
        .sort("game")
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=["fetch", "build"])
    a = ap.parse_args()
    if a.command == "fetch":
        fetch()
        return
    moves = build()
    print(f"{moves.height} plies in {moves['game'].n_unique()} games -> {OUT / 'moves.parquet'}")
    with pl.Config(tbl_rows=20, float_precision=1):
        print(delay_summary(moves))


if __name__ == "__main__":
    main()
