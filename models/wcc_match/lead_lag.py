"""
Price discovery: does Kalshi or Polymarket lead on the World Championship winner market?

Both venues are put on one scale, Gukesh's implied probability, averaging each
venue's Gukesh contract with 1 - its Sindarov contract:
  Kalshi      mid of yes bid / ask from 1-minute candles (carried forward between updates)
  Polymarket  1-minute price history of the Yes tokens (Polymarket's displayed price)

Three views:
  1. Error-correction model at several sampling frequencies: when the venues
     disagree, which one moves to close the gap? Gonzalo-Granger component share
     and Hasbrouck information-share bounds.
  2. Cross-correlation of price changes at leads and lags.
  3. Event study: for every move of >= MOVE on both venues within WINDOW, which
     venue got halfway first, and by how many minutes.
  4. Gap episodes: each time the venues diverge by >= GAP_OPEN, which venue moved
     to open the gap, which one moved to close it (back within GAP_CLOSE), and how long it took.

Both markets are sticky (prices change a few hundred to a few thousand times in six
months), so the interesting timescales are hours, not minutes.

Usage:
  uv run python -m models.wcc_match.lead_lag > reports/11_lead_lag.md
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from pipeline.audit import configure_tables
from pipeline.price_history import OUT

MOVE, WINDOW, GAP = 0.02, 24 * 60, 24 * 60  # event size, window and minimum spacing (minutes)
FREQS = [15, 60, 240, 1440]  # minutes
LAGS = 3
GAP_OPEN, GAP_CLOSE, LOOKBACK = (
    0.02,
    0.01,
    6 * 60,
)  # cents; minutes before opening used to find the initiator


def latest(folder: Path = OUT) -> Path:
    return max(folder.iterdir())


def read(folder: Path, name: str) -> list | dict:
    return json.loads((folder / f"{name}.json").read_text())


# --------------------------------------------------------------------------- #
# Series
# --------------------------------------------------------------------------- #
def kalshi_mid(candles: list[dict]) -> pl.DataFrame:
    """minute, mid from 1-minute candles (closing bid/ask); one-sided or empty books dropped."""
    rows = []
    for c in candles:
        bid, ask = (
            c.get("yes_bid", {}).get("close_dollars"),
            c.get("yes_ask", {}).get("close_dollars"),
        )
        if bid is None or ask is None:
            continue
        b, a = float(bid), float(ask)
        if b <= 0 or a >= 1 or a < b:
            continue
        rows.append({"minute": c["end_period_ts"] // 60 * 60, "mid": (a + b) / 2})
    # chunk boundaries repeat a candle: keep one per minute
    return pl.DataFrame(rows, schema={"minute": pl.Int64, "mid": pl.Float64}).unique(
        "minute", keep="last"
    )


def poly_price(history: list[dict]) -> pl.DataFrame:
    return (
        pl.DataFrame(history)
        .select(
            (pl.col("t") // 60 * 60).cast(pl.Int64).alias("minute"),
            pl.col("p").cast(pl.Float64).alias("mid"),
        )
        .unique("minute", keep="last")
    )


def gukesh_implied(gukesh: pl.DataFrame, sindarov: pl.DataFrame, grid: pl.DataFrame) -> pl.Series:
    """Average of Gukesh mid and 1 - Sindarov mid, each carried forward on the grid."""
    g = grid.join(gukesh, on="minute", how="left", maintain_order="left").select(
        pl.col("mid").forward_fill()
    )
    s = grid.join(sindarov, on="minute", how="left", maintain_order="left").select(
        (1 - pl.col("mid")).forward_fill()
    )
    return pl.concat([g, s], how="horizontal").select(pl.mean_horizontal(pl.all())).to_series()


def aligned(folder: Path) -> pl.DataFrame:
    k = {w: kalshi_mid(read(folder, f"kalshi_1m_{w}")) for w in ("gukesh", "sindarov")}
    p = {w: poly_price(read(folder, f"poly_1m_{w}")) for w in ("gukesh", "sindarov")}
    start = max(
        min(df["minute"].min() for df in k.values()), min(df["minute"].min() for df in p.values())
    )
    end = min(
        max(df["minute"].max() for df in k.values()), max(df["minute"].max() for df in p.values())
    )
    grid = pl.DataFrame({"minute": np.arange(start, end + 60, 60, dtype=np.int64)})
    return grid.with_columns(
        gukesh_implied(k["gukesh"], k["sindarov"], grid).alias("kalshi"),
        gukesh_implied(p["gukesh"], p["sindarov"], grid).alias("poly"),
        pl.from_epoch("minute", time_unit="s").alias("time"),
    ).drop_nulls(["kalshi", "poly"])


# --------------------------------------------------------------------------- #
# 1. Error-correction model
# --------------------------------------------------------------------------- #
def ols(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    sigma2 = resid @ resid / (len(y) - x.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(x.T @ x)))
    return beta, se, resid


def ecm(df: pl.DataFrame, every: int, lags: int = LAGS) -> dict[str, float]:
    """Delta p and delta k on the lagged gap (p - k) and lagged changes, sampled every `every` minutes."""
    s = df.gather_every(every).select("kalshi", "poly").to_numpy()
    k, p = s[:, 0], s[:, 1]
    dk, dp, gap = np.diff(k), np.diff(p), (p - k)[:-1]
    n = len(dk)
    rows = range(lags, n)
    x = np.column_stack(
        [np.ones(len(rows)), gap[lags:]]
        + [dp[lags - j : n - j] for j in range(1, lags + 1)]
        + [dk[lags - j : n - j] for j in range(1, lags + 1)]
    )
    bp, sp, ep = ols(dp[lags:], x)
    bk, sk, ek = ols(dk[lags:], x)
    a_p, a_k = bp[1], bk[1]  # expected: a_p < 0 (Polymarket closes the gap), a_k > 0 (Kalshi does)
    share_k = abs(a_p) / (
        abs(a_p) + abs(a_k)
    )  # Gonzalo-Granger: the venue that doesn't adjust leads
    psi = np.array([a_k, -a_p]) / (a_k - a_p)  # common-factor weights on (p, k)
    omega = np.cov(np.vstack([ep, ek]))
    bounds = []
    for order in ([0, 1], [1, 0]):  # Hasbrouck: Cholesky ordering matters, so report both
        o = omega[np.ix_(order, order)]
        f = np.linalg.cholesky(o)
        contrib = (psi[order] @ f) ** 2
        share = contrib / contrib.sum()
        bounds.append(share[order.index(1)])  # Kalshi's share
    return {
        "every_min": every,
        "obs": len(rows),
        "alpha_poly": a_p,
        "t_alpha_poly": a_p / sp[1],
        "alpha_kalshi": a_k,
        "t_alpha_kalshi": a_k / sk[1],
        "kalshi_component_share": share_k,
        "kalshi_info_share_low": min(bounds),
        "kalshi_info_share_high": max(bounds),
    }


# --------------------------------------------------------------------------- #
# 2. Cross-correlation
# --------------------------------------------------------------------------- #
def cross_corr(df: pl.DataFrame, every: int, lags: range) -> pl.DataFrame:
    """corr(dKalshi_t, dPoly_{t+lag}): positive lag = Kalshi moves first."""
    s = df.gather_every(every).select("kalshi", "poly").to_numpy()
    dk, dp = np.diff(s[:, 0]), np.diff(s[:, 1])
    rows = []
    for lag in lags:
        a, b = (dk[: len(dk) - lag], dp[lag:]) if lag >= 0 else (dk[-lag:], dp[: len(dp) + lag])
        rows.append({"lag": lag, "corr": float(np.corrcoef(a, b)[0, 1])})
    return pl.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 3. Event study
# --------------------------------------------------------------------------- #
def first_cross(x: np.ndarray, start: float, direction: float, size: float) -> int | None:
    hit = np.flatnonzero(direction * (x - start) >= size - 1e-9)
    return int(hit[0]) if hit.size else None


def events(
    df: pl.DataFrame, move: float = MOVE, window: int = WINDOW, gap: int = GAP
) -> pl.DataFrame:
    """Common moves: both venues move >= move in the same direction within `window` minutes."""
    k, p = df["kalshi"].to_numpy(), df["poly"].to_numpy()
    times = df["time"].to_list()
    rows, t = [], 0
    while t + window < len(k):
        dk, dp = k[t + window] - k[t], p[t + window] - p[t]
        if abs(dk) >= move and abs(dp) >= move and np.sign(dk) == np.sign(dp):
            direction = float(np.sign(dk))
            half = min(abs(dk), abs(dp)) / 2
            tk = first_cross(k[t : t + window + 1], k[t], direction, half)
            tp = first_cross(p[t : t + window + 1], p[t], direction, half)
            rows.append(
                {
                    "start": times[t],
                    "direction": "Gukesh up" if direction > 0 else "Gukesh down",
                    "kalshi_move": round(float(dk), 3),
                    "poly_move": round(float(dp), 3),
                    "kalshi_min": tk,
                    "poly_min": tp,
                    "kalshi_lead_min": None if tk is None or tp is None else tp - tk,
                }
            )
            t += gap
        else:
            t += 1
    return pl.DataFrame(rows)


def gap_episodes(
    df: pl.DataFrame, open_: float = GAP_OPEN, close: float = GAP_CLOSE, lookback: int = LOOKBACK
) -> pl.DataFrame:
    """Episodes where |poly - kalshi| >= open_; initiator = venue that moved more in the lookback before opening,
    closer = venue that moved more (toward the other) between opening and the gap falling back below close."""
    k, p = df["kalshi"].to_numpy(), df["poly"].to_numpy()
    gap = p - k
    times = df["time"].to_list()
    rows, t = [], 1
    while t < len(gap):
        if abs(gap[t]) >= open_ - 1e-9 and abs(gap[t - 1]) < open_ - 1e-9:
            s = max(0, t - lookback)
            init = "kalshi" if abs(k[t] - k[s]) > abs(p[t] - p[s]) else "poly"
            end = t
            while end < len(gap) and abs(gap[end]) > close + 1e-9:
                end += 1
            closed = end < len(gap)
            sign = np.sign(gap[t])  # poly above kalshi: poly falling or kalshi rising closes it
            k_close, p_close = (
                (k[end - 1 if not closed else end] - k[t]) * sign,
                -(p[end - 1 if not closed else end] - p[t]) * sign,
            )
            rows.append(
                {
                    "opened": times[t],
                    "gap": round(float(gap[t]), 3),
                    "initiator": init,
                    "closer": ("kalshi" if k_close > p_close else "poly") if closed else None,
                    # only meaningful when both venues moved toward each other
                    "kalshi_share_of_close": (
                        round(float(k_close / (k_close + p_close)), 2)
                        if closed and k_close >= 0 and p_close >= 0 and k_close + p_close > 0
                        else None
                    ),
                    "hours_open": round((end - t) / 60, 1),
                    "closed": closed,
                }
            )
            t = end + 1
        else:
            t += 1
    return pl.DataFrame(rows)


def lone_moves(df: pl.DataFrame, move: float = MOVE, window: int = 120) -> dict[str, int]:
    """Windows where one venue moved >= move and the other moved < move / 4 (and didn't follow later)."""
    k, p = df["kalshi"].to_numpy(), df["poly"].to_numpy()
    out = {"kalshi_only": 0, "poly_only": 0}
    t = 0
    while t + 2 * window < len(k):
        dk, dp = k[t + window] - k[t], p[t + window] - p[t]
        dk2, dp2 = k[t + 2 * window] - k[t], p[t + 2 * window] - p[t]
        if abs(dk) >= move and abs(dp) < move / 4 and abs(dp2) < move / 4 and abs(dk2) >= move / 2:
            out["kalshi_only"] += 1
            t += GAP
        elif (
            abs(dp) >= move and abs(dk) < move / 4 and abs(dk2) < move / 4 and abs(dp2) >= move / 2
        ):
            out["poly_only"] += 1
            t += GAP
        else:
            t += 1
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def activity(folder: Path) -> pl.DataFrame:
    """Kalshi trades by month (count, contracts) next to the price gap."""
    rows = []
    for who in ("gukesh", "sindarov"):
        for t in read(folder, f"kalshi_trades_{who}"):
            rows.append(
                {
                    "time": datetime.fromisoformat(t["created_time"]),
                    "contracts": float(t["count_fp"]),
                    "price": float(t["yes_price_dollars"]),
                }
            )
    return (
        pl.DataFrame(rows)
        .with_columns(pl.col("time").dt.strftime("%Y-%m").alias("month"))
        .group_by("month")
        .agg(
            pl.len().alias("kalshi_trades"),
            (pl.col("contracts") * pl.col("price")).sum().round(0).alias("kalshi_usd"),
        )
        .sort("month")
    )


def main() -> None:
    configure_tables()
    folder = latest()
    df = aligned(folder)
    gap = df["poly"] - df["kalshi"]
    print("# Price discovery: Kalshi vs Polymarket\n")
    print(
        f"Snapshot {folder.name}. {df.height:,} aligned minutes, {df['time'].min():%Y-%m-%d} to "
        f"{df['time'].max():%Y-%m-%d %H:%M} UTC. Gukesh's implied probability on each venue "
        "(Gukesh contract and 1 − Sindarov contract averaged). Kalshi = bid/ask mid; Polymarket = its displayed "
        "price history (mid unless the spread is wide).\n"
    )

    print("## 0. How close are the venues?\n")
    print(
        pl.DataFrame(
            [
                {
                    "mean_gap_poly_minus_kalshi": round(float(gap.mean()), 4),
                    "mean_abs_gap": round(float(gap.abs().mean()), 4),
                    "share_minutes_gap_ge_1c": round(float((gap.abs() >= 0.01 - 1e-9).mean()), 3),
                    "share_minutes_gap_ge_2c": round(float((gap.abs() >= 0.02 - 1e-9).mean()), 3),
                    "share_minutes_gap_ge_3c": round(float((gap.abs() >= 0.03 - 1e-9).mean()), 3),
                }
            ]
        )
    )
    print("\nMonthly: end-of-month prices and Kalshi trading.\n")
    monthly = (
        df.with_columns(pl.col("time").dt.strftime("%Y-%m").alias("month"))
        .group_by("month")
        .agg(
            pl.col("kalshi").last().round(3),
            pl.col("poly").last().round(3),
            (pl.col("poly") - pl.col("kalshi")).abs().mean().round(4).alias("mean_abs_gap"),
        )
        .join(activity(folder), on="month", how="left")
        .sort("month")
    )
    print(monthly)

    print("\n## 1. Who closes the gap? (error-correction model)\n")
    print(
        "Δprice on the lagged gap (Polymarket − Kalshi) and 3 lags of both venues' changes. alpha_poly < 0 means "
        "Polymarket moves back toward Kalshi; alpha_kalshi > 0 means Kalshi moves toward Polymarket. Kalshi's "
        "component share = |alpha_poly| / (|alpha_poly| + |alpha_kalshi|): 1 = Kalshi leads entirely, 0 = "
        "Polymarket does. Hasbrouck information share is reported as low/high bounds (it depends on ordering).\n"
    )
    print(
        pl.DataFrame([ecm(df, f) for f in FREQS]).with_columns(
            pl.exclude("every_min", "obs").round(3)
        )
    )

    print("\n## 2. Lead-lag correlations of hourly price changes\n")
    print(
        "corr(ΔKalshi this hour, ΔPolymarket `lag` hours later). Positive lags carrying more correlation than "
        "the matching negative lags = Kalshi moves first.\n"
    )
    cc = cross_corr(df, 60, range(-24, 25))
    wide = (
        cc.filter(pl.col("lag") >= 0)
        .join(
            cc.filter(pl.col("lag") <= 0).with_columns((-pl.col("lag")).alias("lag")),
            on="lag",
            suffix="_reverse",
        )
        .rename({"lag": "hours", "corr": "kalshi_then_poly", "corr_reverse": "poly_then_kalshi"})
    )
    print(
        wide.filter(pl.col("hours").is_in([0, 1, 2, 3, 4, 6, 8, 12, 18, 24])).with_columns(
            pl.col("kalshi_then_poly", "poly_then_kalshi").round(3)
        )
    )
    lead_k = wide.filter(pl.col("hours").is_between(1, 24))["kalshi_then_poly"].sum()
    lead_p = wide.filter(pl.col("hours").is_between(1, 24))["poly_then_kalshi"].sum()
    print(
        f"\nSum over lags 1–24 h: Kalshi→Polymarket {lead_k:.3f}, Polymarket→Kalshi {lead_p:.3f}."
    )

    ev = events(df)
    print(f"\n## 3. Event study: common moves of ≥ {MOVE * 100:.0f}¢ within {WINDOW // 60} hours\n")
    if ev.height:
        lead = ev.drop_nulls("kalshi_lead_min")
        print(
            f"{ev.height} events. Kalshi reached the halfway point first in "
            f"{(lead['kalshi_lead_min'] > 0).sum()}, Polymarket first in {(lead['kalshi_lead_min'] < 0).sum()}, "
            f"same minute in {(lead['kalshi_lead_min'] == 0).sum()}. Median Kalshi lead "
            f"{lead['kalshi_lead_min'].median():.0f} min (positive = Kalshi first).\n"
        )
        print(ev.with_columns(pl.col("start").dt.strftime("%Y-%m-%d %H:%M")))
    else:
        print("No common moves of that size.\n")
    lone = lone_moves(df)
    print(
        f"\nShort-lived moves (≥ {MOVE * 100:.0f}¢ within 2 h on one venue, the other flat for 4 h): "
        f"Kalshi only {lone['kalshi_only']}, Polymarket only {lone['poly_only']}."
    )

    eps = gap_episodes(df)
    print(
        f"\n## 4. Gap episodes: venues ≥ {GAP_OPEN * 100:.0f}¢ apart until back within {GAP_CLOSE * 100:.0f}¢\n"
    )
    print(
        f"Initiator = venue that moved more in the {LOOKBACK // 60} h before the gap opened; closer = venue that "
        "moved more toward the other while it closed. Kalshi-initiated and Polymarket-closed = Kalshi led.\n"
    )
    closed = eps.filter(pl.col("closed"))
    print(
        closed.group_by("initiator", "closer")
        .agg(
            pl.len().alias("episodes"),
            pl.col("hours_open").median().alias("median_hours_open"),
            pl.col("hours_open").mean().round(1).alias("mean_hours_open"),
        )
        .sort("episodes", descending=True)
    )
    print(
        f"\n{eps.height} episodes, {closed.height} closed. Median duration {closed['hours_open'].median():.1f} h. "
        f"Where both venues moved toward each other, Kalshi did "
        f"{closed['kalshi_share_of_close'].drop_nulls().mean():.0%} of the closing on average "
        f"({closed['kalshi_share_of_close'].drop_nulls().len()} episodes).\n"
    )
    print("Longest episodes:\n")
    print(
        eps.sort("hours_open", descending=True)
        .head(10)
        .with_columns(pl.col("opened").dt.strftime("%Y-%m-%d %H:%M"))
    )
    print(f"\n_Generated {datetime.now(UTC):%Y-%m-%d %H:%M} UTC._")


if __name__ == "__main__":
    main()
