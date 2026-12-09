"""
Who is in the Polymarket World Championship market?

Reads the latest snapshot from pipeline.polymarket and reports:
  1. price and volume over time, and which way aggressive (taker) money flowed
  2. the order book in Gukesh-price terms (both markets combined)
  3. net positions per wallet (Yes/No on both players combined: "No Sindarov" is a Gukesh bet)
  4. who trades: maker (passive) vs taker (aggressive) volume per wallet
  5. likely market makers, and the Polymarket-wide record of the biggest players

Usage:
  uv run python -m models.wcc_match.market_report > reports/10_market.md
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from pipeline.audit import configure_tables
from pipeline.polymarket import OUT

PLAYERS = ("gukesh", "sindarov")
# Gukesh-equivalent shares per share of each (player, outcome) token: a Gukesh Yes or a Sindarov No pays if Gukesh wins
GUKESH_SIGN = {("gukesh", 0): 1.0, ("gukesh", 1): -1.0, ("sindarov", 0): -1.0, ("sindarov", 1): 1.0}
MM_MAKER_SHARE, MM_MIN_VOLUME = 0.8, 1_000.0


def latest(folder: Path = OUT) -> Path:
    return max(p for p in folder.iterdir() if (p / "users.json").exists())


def read(folder: Path, name: str) -> dict | list:
    return json.loads((folder / name).read_text())


def label(name: str | None, pseudonym: str | None, wallet: str) -> str:
    return name if name and not name.startswith("0x") else (pseudonym or wallet[:10])


# --------------------------------------------------------------------------- #
# Positions
# --------------------------------------------------------------------------- #
def positions(holders: dict[str, list[dict]]) -> pl.DataFrame:
    """One row per wallet: shares of each token, cost, payoff in each result, net Gukesh exposure."""
    rows = []
    for player, tokens in holders.items():
        for token in tokens:
            for h in token["holders"]:
                rows.append(
                    {
                        "wallet": h["proxy_wallet"],
                        "who": label(h.get("name"), h.get("pseudonym"), h["proxy_wallet"]),
                        "token": f"{player}_{'yes' if h['outcome_index'] == 0 else 'no'}",
                        "shares": h["amount"],
                        "cost": h.get("entry_cost_usdc") or 0.0,
                        "gukesh_shares": GUKESH_SIGN[(player, h["outcome_index"])] * h["amount"],
                    }
                )
    df = pl.DataFrame(rows)
    wide = df.pivot(
        on="token", index="wallet", values="shares", aggregate_function="sum"
    ).fill_null(0.0)
    for col in ("gukesh_yes", "gukesh_no", "sindarov_yes", "sindarov_no"):
        if col not in wide.columns:
            wide = wide.with_columns(pl.lit(0.0).alias(col))
    agg = df.group_by("wallet").agg(pl.col("who").first(), pl.col("cost").sum())
    return (
        wide.join(agg, on="wallet")
        .with_columns(
            (pl.col("gukesh_yes") + pl.col("sindarov_no")).alias("payoff_if_gukesh"),
            (pl.col("gukesh_no") + pl.col("sindarov_yes")).alias("payoff_if_sindarov"),
        )
        .with_columns(
            (pl.col("payoff_if_gukesh") - pl.col("payoff_if_sindarov")).alias("net_gukesh_shares")
        )
    )


# --------------------------------------------------------------------------- #
# Trades
# --------------------------------------------------------------------------- #
def fills(trades: dict[str, list[dict]]) -> pl.DataFrame:
    """One row per fill record with notional and Gukesh-direction (+ = more exposed to a Gukesh win)."""
    rows = []
    for player, records in trades.items():
        for t in records:
            sign = GUKESH_SIGN[(player, t["outcome_index"])] * (1.0 if t["side"] == "BUY" else -1.0)
            rows.append(
                {
                    "wallet": t["proxy_wallet"],
                    "who": label(t.get("name"), t.get("pseudonym"), t["proxy_wallet"]),
                    "market": player,
                    "side": t["side"],
                    "outcome_index": t["outcome_index"],
                    "size": t["size"],
                    "price": t["price"],
                    "notional": t["size"] * t["price"],
                    "gukesh_flow": sign * t["size"],
                    "ts": datetime.fromtimestamp(t["timestamp"], UTC),
                    "tx": t["transaction_hash"],
                }
            )
    return pl.DataFrame(rows)


def wallet_flow(all_fills: pl.DataFrame, taker_fills: pl.DataFrame) -> pl.DataFrame:
    """Per wallet: total, taker and maker notional (maker = all fills - taker fills), activity span."""
    total = all_fills.group_by("wallet").agg(
        pl.col("who").first(),
        pl.len().alias("fills"),
        pl.col("notional").sum().alias("volume"),
        pl.col("gukesh_flow").sum().alias("net_gukesh_bought"),
        pl.col("ts").min().alias("first"),
        pl.col("ts").max().alias("last"),
        pl.col("ts").dt.date().n_unique().alias("active_days"),
        (pl.col("market").n_unique() + pl.col("side").n_unique()).alias("variety"),
    )
    taker = taker_fills.group_by("wallet").agg(pl.col("notional").sum().alias("taker_volume"))
    return (
        total.join(taker, on="wallet", how="left")
        .fill_null(0.0)
        .with_columns(
            (pl.col("volume") - pl.col("taker_volume")).clip(lower_bound=0).alias("maker_volume")
        )
        .with_columns((pl.col("maker_volume") / pl.col("volume")).alias("maker_share"))
        .sort("volume", descending=True)
    )


def monthly(history: dict, taker_fills: pl.DataFrame) -> pl.DataFrame:
    """Month-end Gukesh price, taker volume, unique takers and net taker flow toward Gukesh."""
    prices = (
        pl.DataFrame(history["history"])
        .with_columns(pl.from_epoch("t", time_unit="s").dt.strftime("%Y-%m").alias("month"))
        .group_by("month")
        .agg(
            pl.col("p").last().alias("gukesh_price_end"),
            pl.col("p").min().alias("low"),
            pl.col("p").max().alias("high"),
        )
    )
    flow = (
        taker_fills.with_columns(pl.col("ts").dt.strftime("%Y-%m").alias("month"))
        .group_by("month")
        .agg(
            pl.col("notional").sum().round(0).alias("taker_volume_usd"),
            pl.col("wallet").n_unique().alias("takers"),
            (pl.col("gukesh_flow") * pl.col("price"))
            .sum()
            .round(0)
            .alias("net_taker_flow_to_gukesh_usd"),
        )
    )
    return prices.join(flow, on="month", how="left").fill_null(0).sort("month")


# --------------------------------------------------------------------------- #
# Order book
# --------------------------------------------------------------------------- #
def gukesh_book(books: dict[str, dict]) -> pl.DataFrame:
    """Both books in Gukesh-price terms: a Sindarov bid at p is an offer to sell Gukesh exposure at 1 - p."""
    rows = []
    for side in ("bids", "asks"):
        for o in books["gukesh"][side]:
            rows.append(
                {
                    "side": side[:-1],
                    "price": float(o["price"]),
                    "shares": float(o["size"]),
                    "via": "Gukesh Yes",
                }
            )
        for o in books["sindarov"][side]:
            rows.append(
                {
                    "side": "ask" if side == "bids" else "bid",
                    "price": round(1 - float(o["price"]), 2),
                    "shares": float(o["size"]),
                    "via": "Sindarov Yes",
                }
            )
    return pl.DataFrame(rows).with_columns((pl.col("price") * pl.col("shares")).alias("usd"))


def depth(book: pl.DataFrame) -> tuple[float, float, pl.DataFrame]:
    best_bid = book.filter(pl.col("side") == "bid")["price"].max()
    best_ask = book.filter(pl.col("side") == "ask")["price"].min()
    mid = (best_bid + best_ask) / 2
    rows = []
    for cents in (1, 2, 3, 5, 10):
        w = cents / 100 + 1e-9
        near = book.filter((pl.col("price") - mid).abs() <= w)
        rows.append(
            {
                "within_cents_of_mid": cents,
                "bid_usd": round(near.filter(pl.col("side") == "bid")["usd"].sum()),
                "ask_usd": round(near.filter(pl.col("side") == "ask")["usd"].sum()),
            }
        )
    return best_bid, best_ask, pl.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def user_table(users: dict, wallets: list[str]) -> pl.DataFrame:
    rows = []
    for w in wallets:
        u = users.get(w) or {}
        pnl = u.get("all_time_pnl") or {}
        rows.append(
            {
                "wallet": w,
                "pm_trades": pnl.get("trade_count"),
                "pm_volume_usd": pnl.get("volume_usdc"),
                "pm_economic_pnl": pnl.get("economic_pnl"),
                "pm_reward_income": pnl.get("reward_income"),
                "pm_maker_rebate": pnl.get("maker_rebate"),
                "joined": datetime.fromtimestamp(u["join_date"], UTC).strftime("%Y-%m")
                if u.get("join_date")
                else None,
            }
        )
    return pl.DataFrame(
        rows,
        schema_overrides={
            "pm_trades": pl.Float64,
            "pm_volume_usd": pl.Float64,
            "pm_economic_pnl": pl.Float64,
            "pm_reward_income": pl.Float64,
            "pm_maker_rebate": pl.Float64,
        },
    )


def money(cols: list[str]) -> list[pl.Expr]:
    return [pl.col(c).round(0) for c in cols]


def main() -> None:
    configure_tables()
    folder = latest()
    event = read(folder, "event.json")
    holders = {p: read(folder, f"holders_{p}.json") for p in PLAYERS}
    all_fills = fills({p: read(folder, f"trades_{p}.json") for p in PLAYERS})
    taker_fills = fills({p: read(folder, f"taker_{p}.json") for p in PLAYERS})
    users = read(folder, "users.json")

    print("# Polymarket: who is in the World Championship market?\n")
    print(
        f"Snapshot {folder.name}. Event volume ${event['volume']:,.0f} (Polymarket's figure), "
        f"liquidity ${event['liquidity']:,.0f}, created {event['creationDate'][:10]}. Liquidity rewards: "
        "resting orders of ≥ 50 shares within 4.5¢ of the midpoint earn a subsidy. Neg-risk market: "
        "Gukesh Yes ≡ Sindarov No.\n"
    )
    print(
        f"Fill records: {all_fills.height:,} (both sides of each fill), taker fills {taker_fills.height:,}, "
        f"taker notional ${taker_fills['notional'].sum():,.0f}, {all_fills['wallet'].n_unique()} wallets have traded.\n"
    )

    print("## 1. Price and flow by month\n")
    print(
        "Net taker flow > 0 = aggressive buyers of Gukesh exposure (Gukesh Yes or Sindarov No).\n"
    )
    print(monthly(read(folder, "history_gukesh.json"), taker_fills))

    print("\n## 2. Order book (Gukesh price; both markets combined)\n")
    book = gukesh_book({p: read(folder, f"book_{p}.json") for p in PLAYERS})
    bid, ask, dep = depth(book)
    print(f"Best bid {bid:.2f}, best ask {ask:.2f}. Dollar depth near the mid:\n")
    print(dep)
    print("\nLevels within 5¢:\n")
    mid = (bid + ask) / 2
    print(
        book.filter((pl.col("price") - mid).abs() <= 0.05)
        .group_by("side", "price")
        .agg(pl.col("shares").sum().round(0), pl.col("usd").sum().round(0))
        .sort("price", descending=True)
    )

    pos = positions(holders)
    print("\n## 3. Positions\n")
    longs = pos.filter(pl.col("net_gukesh_shares") > 1)
    shorts = pos.filter(pl.col("net_gukesh_shares") < -1)
    print(
        f"{pos.height} wallets hold shares: {longs.height} net on Gukesh "
        f"({longs['net_gukesh_shares'].sum():,.0f} net shares), {shorts.height} net on Sindarov "
        f"({-shorts['net_gukesh_shares'].sum():,.0f} net shares).\n"
    )
    for title, df, desc in (
        ("Biggest net Gukesh positions", longs, True),
        ("Biggest net Sindarov positions", shorts, False),
    ):
        top = df.sort("net_gukesh_shares", descending=desc).head(10)
        total = df["net_gukesh_shares"].abs().sum()
        print(
            f"### {title} (top 10 = {top['net_gukesh_shares'].abs().sum() / total:.0%} of that side)\n"
        )
        print(
            top.select(
                "who",
                *money(["net_gukesh_shares", "payoff_if_gukesh", "payoff_if_sindarov", "cost"]),
            ).with_columns(
                (pl.col("cost") / (pl.col("payoff_if_gukesh") + pl.col("payoff_if_sindarov")))
                .round(3)
                .alias("avg_cost_per_share")
            )
        )
        print()

    flow = wallet_flow(all_fills, taker_fills)
    print("## 4. Who trades (this market)\n")
    vol = flow["volume"].sum()
    print(
        f"Top 5 wallets = {flow.head(5)['volume'].sum() / vol:.0%} of fill notional, top 20 = "
        f"{flow.head(20)['volume'].sum() / vol:.0%}.\n"
    )
    print(
        flow.head(15).select(
            "who",
            "fills",
            *money(["volume", "taker_volume", "maker_volume"]),
            pl.col("maker_share").round(2),
            pl.col("net_gukesh_bought").round(0),
            "active_days",
            pl.col("first").dt.strftime("%Y-%m-%d"),
            pl.col("last").dt.strftime("%Y-%m-%d"),
        )
    )

    print("\n## 5. Likely market makers and the big players' records\n")
    print(
        f"Likely market maker here = ≥ {MM_MAKER_SHARE:.0%} of volume passive and ≥ ${MM_MIN_VOLUME:,.0f} traded. "
        "pm_* columns are the wallet's all-time Polymarket figures (all markets).\n"
    )
    mm = flow.filter(
        (pl.col("maker_share") >= MM_MAKER_SHARE) & (pl.col("volume") >= MM_MIN_VOLUME)
    )
    print(
        f"{mm.height} wallets, {mm['maker_volume'].sum() / flow['maker_volume'].sum():.0%} of all passive volume.\n"
    )
    stats = user_table(users, list(users))
    print(
        mm.join(stats, on="wallet", how="left").select(
            "who",
            *money(["volume", "maker_volume"]),
            pl.col("net_gukesh_bought").round(0),
            *money(["pm_volume_usd", "pm_economic_pnl", "pm_reward_income", "pm_maker_rebate"]),
            "joined",
        )
    )

    print("\n### Biggest position holders' Polymarket records\n")
    big = (
        pos.with_columns(pl.col("net_gukesh_shares").abs().alias("abs"))
        .sort("abs", descending=True)
        .head(15)
    )
    print(
        big.join(stats, on="wallet", how="left")
        .join(flow.select("wallet", "maker_share"), on="wallet", how="left")
        .select(
            "who",
            pl.col("net_gukesh_shares").round(0),
            pl.col("maker_share").round(2),
            *money(["pm_volume_usd", "pm_economic_pnl", "pm_reward_income"]),
            "pm_trades",
            "joined",
        )
    )


if __name__ == "__main__":
    main()
