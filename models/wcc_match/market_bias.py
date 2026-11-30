"""
Two hypotheses about how Polymarket prices classical chess games in play, tested on every closed per-game market
(pipeline.game_markets: Candidates 2026 Open and Women, WCC 2026 games 2-5):

  H1 level      the market underprices draws (favourite-longshot bias: decisive results are the longshots)
  H2 reversion  after a sharp price move the price overshoots, so fading the move pays

Prices are built from trades, not from the API's minute history (that is the book midpoint, which sits at
0.50 whenever a thin book is empty). Each outcome market's price at time t is its last traded Yes price
(a No trade at q counts as a Yes trade at 1 - q), used only if it traded within a freshness window.

H1: every 10 minutes from the scheduled start until the game is decided (first trade of the winner at
>= 0.97), take the three last prices, require all fresh (traded in the last 30 min), and normalise them to
sum to 1 (proportional removal of the overround; the raw sum is reported). Moments whose three raw
prices sum outside [0.90, 1.15] are dropped: one of the prices is stale or a stray fill, and normalising
would inflate the others. Compare with the result:
draw gap = mean(1[draw] - p_draw), first averaged within each game, then across games, with a bootstrap over
games for the interval. A logistic recalibration y ~ a + b * logit(p) over all three outcomes (each game
weighted equally) gives the favourite-longshot slope: b > 1 means favourites are underpriced.

H2: an event is a move of at least J in one outcome's price within 5 minutes (both ends real trades, the
later one in the last 2 minutes); after an event that outcome is skipped for 15 minutes. A fader enters k
minutes later and holds to resolution: profit per share = sign(move) * (p - y). Two entry prices:
  executable  the first taker print at or after k minutes (within 10 more) on the side a fader trades: a
              bid print after a rise (taker sold Yes, or bought No), an ask print after a fall. These are
              prices someone actually traded at, so the spread is paid; net subtracts the taker fee.
  naive       the last trade price at k minutes, net of the fee and an assumed 1c half-spread. Shown to
              measure how much of a naive result is the spread: the trade that makes a move is usually at
              the far side of a thin book.
A follower (trading with the move at the executable price on the other side) is reported too.

Usage:
  uv run python -m models.wcc_match.market_bias        # writes reports/15_market_bias.md
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from pipeline.game_markets import OUT as RAW
from pipeline.game_markets import outcome_by_colour, players, start_ts

REPORT = Path("reports/15_market_bias.md")
OUTCOMES = ("white", "draw", "black")
SEED = 0
N_BOOT = 2000
STEP = 600  # seconds between H1 samples
FRESH = 1800  # an outcome's last trade must be this recent for H1
DECIDED = 0.97  # the winner trading at or above this ends the game
WINDOW, NEW, COOLDOWN = (
    300,
    120,
    900,
)  # H2: move window, freshness of the later trade, per-outcome cooldown
JUMPS = (0.05, 0.10, 0.15)
DELAYS = (1, 5, 15)  # minutes
FEE_RATE, HALF_SPREAD = 0.05, 0.01
MIN_TRADES = 100  # "liquid" games
SUM_RANGE = (0.90, 1.15)  # coherent three-way price sums for H1
ENTRY_WAIT = 600  # seconds after k minutes in which an executable print must appear


@dataclass(frozen=True)
class Series:
    t: np.ndarray  # trade times, ascending
    p: np.ndarray  # Yes-equivalent price

    def last(self, ts: float) -> tuple[float, float] | None:
        """(price, age in seconds) of the last trade at or before ts."""
        i = int(np.searchsorted(self.t, ts, side="right")) - 1
        return None if i < 0 else (float(self.p[i]), float(ts - self.t[i]))


@dataclass(frozen=True)
class Game:
    slug: str
    group: str  # Open, Women, WCC
    start: int
    end: int  # first trade of the winner at >= DECIDED (or the last trade)
    winner: str
    n_trades: int
    series: dict[str, Series]
    bids: dict[str, Series]  # taker prints that hit the bid (Yes-equivalent prices)
    asks: dict[str, Series]  # taker prints that lifted the ask

    def first_print(
        self, outcome: str, side: str, ts: float, wait: float = ENTRY_WAIT
    ) -> float | None:
        s = (self.bids if side == "bid" else self.asks)[outcome]
        i = int(np.searchsorted(s.t, ts, side="left"))
        if i >= len(s.t) or s.t[i] > ts + wait or s.t[i] >= self.end:
            return None
        return float(s.p[i])


# --------------------------------------------------------------------------- #
# Pure pieces
# --------------------------------------------------------------------------- #
def yes_series(trades: Iterable[Mapping]) -> Series:
    """Yes-equivalent trade prices, one per timestamp (size-weighted), ascending in time."""
    by_t: dict[int, list[float]] = {}
    for x in trades:
        p = float(x["price"]) if int(x["outcome_index"]) == 0 else 1.0 - float(x["price"])
        s = float(x["size"])
        acc = by_t.setdefault(int(x["timestamp"]), [0.0, 0.0])
        acc[0] += p * s
        acc[1] += s
    ts = sorted(t for t, (_, s) in by_t.items() if s > 0)
    return Series(np.array(ts, dtype=float), np.array([by_t[t][0] / by_t[t][1] for t in ts]))


def taker_sides(trades: Iterable[Mapping]) -> tuple[Series, Series]:
    """(bid prints, ask prints) in Yes-equivalent prices from taker-only fills.
    Selling Yes or buying No hits the Yes bid; buying Yes or selling No lifts the Yes ask."""
    bid, ask = [], []
    for x in trades:
        yes = int(x["outcome_index"]) == 0
        p = float(x["price"]) if yes else 1.0 - float(x["price"])
        hits_bid = (x["side"] == "SELL") == yes
        (bid if hits_bid else ask).append((int(x["timestamp"]), p))

    def mk(rows: list[tuple[int, float]]) -> Series:
        rows.sort()
        return Series(np.array([r[0] for r in rows], dtype=float), np.array([r[1] for r in rows]))

    return mk(bid), mk(ask)


def decided_at(s: Series, start: float) -> int:
    """First trade at or after start with price >= DECIDED, else the last trade."""
    hit = np.nonzero((s.t >= start) & (s.p >= DECIDED))[0]
    return int(s.t[hit[0]] if len(hit) else s.t[-1])


def group_of(title: str) -> str:
    if "Candidates" in title:
        return "Open" if "Open" in title else "Women"
    return "WCC"


def level_samples(g: Game, step: int = STEP, fresh: int = FRESH) -> list[dict]:
    """Normalised three-way prices every `step` seconds from the start until the game is decided."""
    rows = []
    for ts in range(g.start, g.end, step):
        got = {o: g.series[o].last(ts) for o in OUTCOMES}
        if any(v is None or v[1] > fresh for v in got.values()):
            continue
        raw = {o: got[o][0] for o in OUTCOMES}  # type: ignore[index]
        total = sum(raw.values())
        if not SUM_RANGE[0] <= total <= SUM_RANGE[1]:
            continue
        rows.append(
            {
                "slug": g.slug,
                "group": g.group,
                "minute": (ts - g.start) // 60,
                "raw_sum": total,
                **{f"p_{o}": raw[o] / total for o in OUTCOMES},
                **{f"y_{o}": float(g.winner == o) for o in OUTCOMES},
            }
        )
    return rows


def jump_events(
    g: Game,
    outcome: str,
    jump: float,
    window: int = WINDOW,
    new: int = NEW,
    cooldown: int = COOLDOWN,
) -> list[dict]:
    """Moves of at least `jump` within `window` seconds, with a fader's entry k minutes later."""
    s, y = g.series[outcome], float(g.winner == outcome)
    out, next_ok = [], g.start
    for i in np.nonzero((s.t >= g.start) & (s.t < g.end))[0]:
        ts = float(s.t[i])
        if ts < next_ok:
            continue
        before = s.last(ts - window)
        if before is None or ts - window - before[1] < g.start - 3600:
            continue
        move = float(s.p[i]) - before[0]
        if abs(move) < jump:
            continue
        ev = {
            "slug": g.slug,
            "group": g.group,
            "outcome": outcome,
            "jump": jump,
            "move": move,
            "p_after": float(s.p[i]),
            "y": y,
        }
        fade_side, follow_side = ("bid", "ask") if move > 0 else ("ask", "bid")
        for k in DELAYS:
            at = ts + 60 * k
            entry = s.last(at)
            ok = entry is not None and at < g.end
            ev[f"p_{k}"] = entry[0] if ok else None  # type: ignore[index]
            ev[f"fade_{k}"] = g.first_print(outcome, fade_side, at)
            ev[f"follow_{k}"] = g.first_print(outcome, follow_side, at)
        out.append(ev)
        next_ok = ts + cooldown
    return out


def fade_profit(move: float, p: float, y: float, net: bool, spread: float = HALF_SPREAD) -> float:
    """Per-share profit of trading against `move` at price p, held to resolution (y = 1 if it paid out).
    Net subtracts the taker fee and `spread` (0 when p is already an executable bid/ask print)."""
    gross = math.copysign(1.0, move) * (p - y)
    if not net:
        return gross
    return gross - FEE_RATE * p * (1.0 - p) - spread


def follow_profit(move: float, p: float, y: float) -> float:
    """Per-share profit of trading with `move` at an executable price p, net of the taker fee."""
    return math.copysign(1.0, move) * (y - p) - FEE_RATE * p * (1.0 - p)


def cluster_ci(
    values: Sequence[float], games: Sequence[str], equal_games: bool = True, seed: int = SEED
) -> tuple[float, float, float, int]:
    """Mean and 95% bootstrap interval, resampling games (equal weight per game, or per observation)."""
    per: dict[str, list[float]] = {}
    for v, gm in zip(values, games, strict=True):
        per.setdefault(gm, []).append(v)
    keys = sorted(per)
    if not keys:
        return (math.nan, math.nan, math.nan, 0)
    stat = (
        (lambda ks: float(np.mean([np.mean(per[k]) for k in ks])))
        if equal_games
        else (lambda ks: float(np.mean(np.concatenate([per[k] for k in ks]))))
    )
    rng = np.random.default_rng(seed)
    boot = [stat([keys[i] for i in rng.integers(0, len(keys), len(keys))]) for _ in range(N_BOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return stat(keys), float(lo), float(hi), len(keys)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def recalibration(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Weighted logistic fit y ~ a + b * logit(p) by Newton steps; returns (a, b). b = 1, a = 0 if calibrated."""
    x = np.column_stack([np.ones_like(p), logit(p)])
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(x @ beta)))
        grad = x.T @ (w * (y - mu))
        hess = (x * (w * mu * (1 - mu))[:, None]).T @ x + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[0]), float(beta[1])


def stacked(samples: pl.DataFrame) -> pl.DataFrame:
    """One row per (sample, outcome), weighted so every game counts equally."""
    long = pl.concat(
        [
            samples.select("slug", pl.col(f"p_{o}").alias("p"), pl.col(f"y_{o}").alias("y"))
            for o in OUTCOMES
        ]
    )
    return long.with_columns((1.0 / pl.len().over("slug")).alias("w"))


def slope_ci(samples: pl.DataFrame, seed: int = SEED) -> tuple[float, float, float]:
    long = stacked(samples)
    _, b = recalibration(long["p"].to_numpy(), long["y"].to_numpy(), long["w"].to_numpy())
    keys = long["slug"].unique().sort().to_list()
    parts = {k: long.filter(pl.col("slug") == k) for k in keys}
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(N_BOOT // 4):  # Newton fits are slower than means
        pick = pl.concat([parts[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        boot.append(
            recalibration(pick["p"].to_numpy(), pick["y"].to_numpy(), pick["w"].to_numpy())[1]
        )
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return b, float(lo), float(hi)


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def load_game(folder: Path) -> Game:
    event = json.loads((folder / "event.json").read_text())
    white, black = players(event["title"])
    winner = next(
        outcome_by_colour(m["question"], white, black)
        for m in event["markets"]
        if float(json.loads(m["outcomePrices"])[0]) > 0.5
    )
    series, bids, asks, n = {}, {}, {}, 0
    for o in OUTCOMES:
        trades = json.loads((folder / f"trades_{o}.json").read_text())
        n += len(trades)
        series[o] = yes_series(trades)
        bids[o], asks[o] = taker_sides(json.loads((folder / f"taker_{o}.json").read_text()))
    start = start_ts(event)
    return Game(
        folder.name,
        group_of(event["title"]),
        start,
        decided_at(series[winner], start),
        winner,
        n,
        series,
        bids,
        asks,
    )


def load_games(raw: Path = RAW) -> list[Game]:
    return [
        load_game(d)
        for d in sorted(raw.iterdir())
        if d.is_dir() and not d.name.endswith(".partial")
    ]


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def fmt_ci(m: float, lo: float, hi: float, n: int | None = None, pct: bool = True) -> str:
    f = (lambda v: f"{100 * v:+.1f}") if pct else (lambda v: f"{v:+.3f}")
    return f"{f(m)} [{f(lo)}, {f(hi)}]" + ("" if n is None else f" (n={n})")


def h1_section(samples: pl.DataFrame) -> list[str]:
    lines = ["## H1: are draws underpriced?", ""]
    lines += [
        (
            "Draw gap = result minus the market's normalised draw probability, in percentage points; positive means "
            "draws happened more often than priced. Each game counts once (its samples are averaged first); "
            "intervals are 95% bootstrap over games."
        ),
        "",
        "| Games | Phase | Draw gap, pp | Games | Samples | Mean raw price sum |",
        "|---|---|---|---|---|---|",
    ]
    phases = {
        "first hour": pl.col("minute") < 60,
        "1-3 h": (pl.col("minute") >= 60) & (pl.col("minute") < 180),
        "3 h +": pl.col("minute") >= 180,
        "all in-play": pl.lit(True),
    }
    for name, flt in [("liquid", pl.col("liquid")), ("all", pl.lit(True))]:
        for grp in ("Open", "Women", "WCC", "all groups"):
            sub = samples.filter(
                flt & ((pl.col("group") == grp) if grp != "all groups" else pl.lit(True))
            )
            for ph, pf in phases.items():
                if grp != "all groups" and ph != "all in-play":
                    continue
                s = sub.filter(pf)
                if s.height == 0:
                    continue
                gap = (s["y_draw"] - s["p_draw"]).to_list()
                m, lo, hi, n = cluster_ci(gap, s["slug"].to_list())
                lines.append(
                    f"| {name}, {grp} | {ph} | {fmt_ci(m, lo, hi)} | {n} | {s.height} | {s['raw_sum'].mean():.3f} |"
                )
    liquid = samples.filter(pl.col("liquid"))
    b, lo, hi = slope_ci(liquid)
    b_all, lo_all, hi_all = slope_ci(samples)
    lines += [
        "",
        (
            "Favourite-longshot slope b from y ~ a + b * logit(p) over all three outcomes (b > 1: favourites "
            "underpriced, longshots overpriced; b < 1: the reverse):"
        ),
        "",
        f"- liquid games: b = {b:.2f} [{lo:.2f}, {hi:.2f}]",
        f"- all games: b = {b_all:.2f} [{lo_all:.2f}, {hi_all:.2f}]",
        "",
        "Calibration of the draw price (liquid games, pooled samples; 'games' = games contributing):",
        "",
        "| Market draw price | Mean price | Draw rate | Samples | Games |",
        "|---|---|---|---|---|",
    ]
    cal = (
        liquid.with_columns((pl.col("p_draw") * 5).floor().clip(0, 4).alias("bin"))
        .group_by("bin")
        .agg(
            pl.col("p_draw").mean().alias("p"),
            pl.col("y_draw").mean().alias("y"),
            pl.len().alias("n"),
            pl.col("slug").n_unique().alias("g"),
        )
        .sort("bin")
    )
    for r in cal.iter_rows(named=True):
        lo_b = int(r["bin"]) * 20
        lines.append(f"| {lo_b}-{lo_b + 20}% | {r['p']:.3f} | {r['y']:.3f} | {r['n']} | {r['g']} |")
    return lines


def h2_rows(events: pl.DataFrame, col: str, fn) -> tuple[list[float], list[str]]:
    e = events.filter(pl.col(col).is_not_null())
    return [fn(m, p, y) for m, p, y in e.select("move", col, "y").iter_rows()], e["slug"].to_list()


def h2_section(events: pl.DataFrame) -> list[str]:
    lines = [
        "## H2: do sharp moves overshoot?",
        "",
        (
            "Profit per share in cents, held to resolution, entering k minutes after the move. 'Executable' uses "
            "the first real taker print on the side the trade needs (fade a rise = sell at the bid; fade a fall = "
            "buy at the ask), net of the taker fee. 'Naive' uses the last trade price, net of the fee and an "
            "assumed 1c half-spread. Each event counts once; 95% bootstrap intervals over games."
        ),
        "",
        "| Games | Move >= | Entry after | Naive fade, c | Executable fade, c | Executable follow, c | Events (exec.) | Games |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, flt in [("liquid", pl.col("liquid")), ("all", pl.lit(True))]:
        for j in JUMPS:
            for k in DELAYS:
                e = events.filter(flt & (pl.col("jump") == j))
                naive = cluster_ci(
                    *h2_rows(e, f"p_{k}", lambda m, p, y: fade_profit(m, p, y, True)),
                    equal_games=False,
                )
                fade = cluster_ci(
                    *h2_rows(e, f"fade_{k}", lambda m, p, y: fade_profit(m, p, y, True, 0.0)),
                    equal_games=False,
                )
                fol = cluster_ci(*h2_rows(e, f"follow_{k}", follow_profit), equal_games=False)
                n_exec = e.filter(pl.col(f"fade_{k}").is_not_null()).height
                lines.append(
                    f"| {name} | {100 * j:.0f}c | {k} min | {fmt_ci(*naive[:3])} | {fmt_ci(*fade[:3])} | "
                    f"{fmt_ci(*fol[:3])} | {n_exec} | {fade[3]} |"
                )
    big = events.filter(pl.col("liquid") & (pl.col("jump") == 0.10))
    lines += [
        "",
        "Executable fade by outcome and direction (liquid, moves >= 10c, entry after 5 min, net cents):",
        "",
        "| Outcome | Direction | Events | Fade profit, c |",
        "|---|---|---|---|",
    ]
    for o in OUTCOMES:
        for d, df in (("rise", pl.col("move") > 0), ("fall", pl.col("move") < 0)):
            e = big.filter((pl.col("outcome") == o) & df)
            vals, gms = h2_rows(e, "fade_5", lambda m, p, y: fade_profit(m, p, y, True, 0.0))
            if len(vals) < 3:
                continue
            m, lo, hi, _ = cluster_ci(vals, gms, equal_games=False)
            lines.append(f"| {o} | {d} | {len(vals)} | {fmt_ci(m, lo, hi)} |")
    return lines


def findings(samples: pl.DataFrame, events: pl.DataFrame) -> list[str]:
    """Headline numbers (liquid games): the H1 draw gap and slope, and H2 at moves >= 10c, entry after 5 min."""
    liq = samples.filter(pl.col("liquid"))
    gap = cluster_ci((liq["y_draw"] - liq["p_draw"]).to_list(), liq["slug"].to_list())
    b = slope_ci(liq)
    e = events.filter(pl.col("liquid") & (pl.col("jump") == 0.10))
    naive = cluster_ci(
        *h2_rows(e, "p_5", lambda m, p, y: fade_profit(m, p, y, True)), equal_games=False
    )
    fade = cluster_ci(
        *h2_rows(e, "fade_5", lambda m, p, y: fade_profit(m, p, y, True, 0.0)), equal_games=False
    )
    fol = cluster_ci(*h2_rows(e, "follow_5", follow_profit), equal_games=False)
    sig = lambda lo, hi: "excludes 0" if lo > 0 or hi < 0 else "includes 0"
    h1_label = (
        "supported"
        if gap[1] > 0
        else "contradicted"
        if gap[2] < 0
        else "suggestive, not established"
        if gap[0] > 0
        else "no sign of it"
    )
    h2_label = "tradable" if fade[1] > 0 else "no tradable effect"
    return [
        "## Findings",
        "",
        (
            f"- **H1 (draws underpriced): {h1_label}.** In liquid games draws happened "
            f"{100 * gap[0]:+.1f} pp more often than the market priced them (95% interval {100 * gap[1]:+.1f} to "
            f"{100 * gap[2]:+.1f}, {gap[3]} games; the interval {sig(gap[1], gap[2])}). The direction matches the "
            f"hypothesis and the size would matter, but about 40 usable games cannot pin it down. The "
            f"favourite-longshot slope is {b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]: no evidence either way."
        ),
        (
            f"- **H2 (moves overshoot): {h2_label}.** Fading moves of 10c+ looks profitable at the last trade "
            f"price ({100 * naive[0]:+.1f}c a share after fee and 1c spread), but at prices a fader could actually "
            f"get it is {100 * fade[0]:+.1f}c [{100 * fade[1]:+.1f}, {100 * fade[2]:+.1f}], and following the move "
            f"is {100 * fol[0]:+.1f}c [{100 * fol[1]:+.1f}, {100 * fol[2]:+.1f}]. Both sides lose about the spread "
            "plus fee: the naive profit is the bid-ask spread, because the trade that makes a move sits at the far "
            "side of a thin book. Taking liquidity after moves does not pay in these markets."
        ),
        (
            "- **The Women's Candidates markets were too thin to use**: almost no moments with all three outcomes "
            "trading coherently. The Open and WCC games carry the results."
        ),
        (
            "- Implication for the live trader: do not trade price jumps. If anything is there it is the level of "
            "the draw price, which needs more games (and our model's price at the same moments) to confirm."
        ),
    ]


def report(games: list[Game]) -> str:
    liquid = {g.slug for g in games if g.n_trades >= MIN_TRADES}
    samples = pl.DataFrame([r for g in games for r in level_samples(g)]).with_columns(
        pl.col("slug").is_in(list(liquid)).alias("liquid")
    )
    events = pl.DataFrame(
        [e for g in games for o in OUTCOMES for j in JUMPS for e in jump_events(g, o, j)],
        schema_overrides={f"{c}_{k}": pl.Float64 for k in DELAYS for c in ("p", "fade", "follow")},
    ).with_columns(pl.col("slug").is_in(list(liquid)).alias("liquid"))
    res = pl.DataFrame([{"group": g.group, "winner": g.winner} for g in games])
    counts = res.group_by("group", "winner").len().sort("group", "winner")
    lines = [
        "# 15 — Do Polymarket's chess game markets underprice draws, and do they overshoot?",
        "",
        (
            "Generated by `uv run python -m models.wcc_match.market_bias` from `data/raw/polymarket_games/` "
            "(`uv run python -m pipeline.game_markets`). Method, price construction and overround handling are in "
            "the module docstring; in short: prices are last trades (not the API's midpoint history), normalised "
            "to sum to 1 for H1."
        ),
        "",
        f"Data: {len(games)} closed classical per-game markets, {len(liquid)} with at least {MIN_TRADES} trades "
        f"('liquid'). Results: "
        + "; ".join(
            f"{grp} "
            + ", ".join(
                f"{r['winner']} {r['len']}"
                for r in counts.filter(pl.col("group") == grp).iter_rows(named=True)
            )
            for grp in ("Open", "Women", "WCC")
        )
        + ".",
        "",
        *findings(samples, events),
        "",
        *h1_section(samples),
        "",
        *h2_section(events),
        "",
        "## Limitations",
        "",
        (
            "- About 90 games, about 60 draws: intervals are wide, and the games are not independent "
            "(same players, same events, same traders)."
        ),
        (
            "- Prices are last trades: in thin markets a trade can be stale or one side of a wide spread. The freshness "
            "rules limit this but do not remove it; liquid-only results are the main ones."
        ),
        (
            "- No historical order book: executable entries are the next real print on the needed side, which "
            "may come minutes later at a different price, and only shows that *someone* traded that size there."
        ),
        (
            "- 'Decided' is inferred from the market (winner trading at >= 0.97), not from the game record; samples "
            "after a game was effectively over but before that trade are kept."
        ),
        (
            "- This tests the market against results only. Whether *our model* beats the market needs the model's "
            "price at the same moments (moves timed from the broadcast clocks): next step."
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    text = report(load_games())
    REPORT.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
