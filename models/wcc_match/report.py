"""
World Championship 2026 match model: validation, match probabilities, market comparison.

Usage:
  uv run python -m models.wcc_match.report > reports/06_match_model.md
"""

from __future__ import annotations

import json
import random
import sys
import urllib.request
from dataclasses import replace
from datetime import UTC, date, datetime

import polars as pl

from features.feature_tests import improvement, per_game_loss, standardise
from features.outcome_model import brier, fit_ordered_logit, log_loss, ordered_logit
from models.wcc_match.game_model import (
    DRAW,
    EDGE,
    GUKESH,
    HALF_LIFE,
    SINDAROV,
    ClassicalModel,
    classical_games,
    classical_row,
    fast_games,
    fast_row,
    finalist_inputs,
    fit_classical,
    fit_fast,
    recency_weights,
)
from models.wcc_match.simulate import Game, Pairing, match
from pipeline.audit import configure_tables

MATCH_MONTH = date(2026, 11, 1)
FAST_MIN = 2500
BOOTSTRAPS = 40
TEST_FROM = 2025
MARKET_URL = "https://gamma-api.polymarket.com/events?slug=2026-world-chess-championship-winner"
BACKTEST = {
    "WCh 2016 | New York, NY USA | 2016": "Carlsen–Karjakin 2016",
    "WCh 2018 | London ENG | 2018": "Carlsen–Caruana 2018",
    "FIDE World Championship Match 2024 | Singapore SGP | 2024": "Ding–Gukesh 2024",
}


MATCH_START = date(2026, 11, 24)  # game 1; after this the market prices the live score


def to_game(row: dict[str, float]) -> Game:
    """White's view -> Game(win, draw, loss)."""
    w, d = row["p_white"], row["p_draw"]
    return Game(w, d, 1.0 - w - d)


def flip(g: Game) -> Game:
    return Game(g.loss, g.draw, g.win)


def classical_pairing(model: ClassicalModel, a: dict, b: dict) -> Pairing:
    rows = pl.DataFrame([classical_row(a, b), classical_row(b, a)])
    p = model.probs(rows).select("p_white", "p_draw").rows(named=True)
    return Pairing(white=to_game(p[0]), black=flip(to_game(p[1])))


def fast_pairing(params: list[float], a: dict, b: dict, fmt: str) -> Pairing:
    rows = pl.DataFrame([fast_row(a, b, fmt), fast_row(b, a, fmt)])
    p = (
        rows.select(ordered_logit(params, "diff", "avg"))
        .select("p_white", "p_draw")
        .rows(named=True)
    )
    return Pairing(white=to_game(p[0]), black=flip(to_game(p[1])))


def validate() -> tuple[pl.DataFrame, pl.DataFrame]:
    df = classical_games()
    train = recency_weights(df.filter(pl.col("year") < TEST_FROM), HALF_LIFE)
    test = df.filter(pl.col("year") >= TEST_FROM)
    base = fit_ordered_logit(train, "fide_diff", "fide_avg", weight="weight")
    model = fit_classical(train, weight="weight")
    test_p = model.probs(test)
    base_loss = per_game_loss(test, base, [], [])
    _, te = standardise(train, test, EDGE + DRAW)
    compact_loss = per_game_loss(te, model.params, EDGE, DRAW)
    imp = improvement(base_loss, compact_loss)
    base_p = test.select("score", *ordered_logit(base, "fide_diff", "fide_avg"))
    scores = pl.DataFrame(
        [
            {"model": "FIDE baseline", "log_loss": log_loss(base_p), "brier": brier(base_p)},
            {
                "model": "Compact (FIDE + age, blitz, idle, draw tendency)",
                "log_loss": log_loss(test_p),
                "brier": brier(test_p),
            },
        ]
    ).with_columns(pl.col("log_loss", "brier").round(4))
    scores = scores.with_columns(
        pl.when(pl.col("model") != "FIDE baseline")
        .then(
            pl.lit(
                f"{imp['improvement'] * 1000:.1f} (95% {imp['ci_low'] * 1000:.1f} to {imp['ci_high'] * 1000:.1f})"
            )
        )
        .otherwise(pl.lit("—"))
        .alias("improvement_x1000_vs_baseline")
    )
    calib = (
        test_p.with_columns((pl.col("p_draw") * 10).floor().clip(upper_bound=9).alias("bin"))
        .group_by("bin")
        .agg(
            pl.len().alias("games"),
            pl.col("p_draw").mean().round(3).alias("predicted_draw"),
            (pl.col("score") == 0.5).mean().round(3).alias("actual_draw"),
            (pl.col("p_white") + 0.5 * pl.col("p_draw"))
            .mean()
            .round(3)
            .alias("predicted_white_score"),
            pl.col("score").mean().round(3).alias("actual_white_score"),
        )
        .sort("bin")
        .drop("bin")
    )
    return scores, calib


def backtest(model: ClassicalModel) -> pl.DataFrame:
    df = classical_games(min_rating=2700, first_year=2016).filter(
        pl.col("event_key").is_in(list(BACKTEST))
    )
    p = model.probs(df)
    return (
        p.group_by("event_key")
        .agg(
            pl.len().alias("games"),
            pl.col("p_draw").mean().round(3).alias("predicted_draw_rate"),
            (pl.col("score") == 0.5).mean().round(3).alias("actual_draw_rate"),
        )
        .with_columns(pl.col("event_key").replace(BACKTEST).alias("match"))
        .select("match", "games", "predicted_draw_rate", "actual_draw_rate")
        .sort("match")
    )


def market() -> dict[str, dict[str, float]]:
    with urllib.request.urlopen(MARKET_URL, timeout=30) as resp:
        event = json.load(resp)[0]
    out = {}
    for m in event["markets"]:
        for who in ("Gukesh", "Sindarov"):
            if who in m["question"] and m.get("outcomePrices"):
                out[who] = {
                    "bid": float(m["bestBid"]),
                    "ask": float(m["bestAsk"]),
                    "mid": (float(m["bestBid"]) + float(m["bestAsk"])) / 2,
                    "volume": float(m["volume"]),
                }
    return out


def main() -> None:
    configure_tables()
    print("# World Championship 2026: match model\n")
    print(
        "Gukesh v Sindarov, Geneva, from 24 Nov 2026. 14 classical games (first to 7.5); at 7–7: "
        "4 × 15+10, then 2 × 10+5, then 2 × 3+2, then single 3+2 games until one is decisive.\n"
    )

    print(
        f"## 1. Compact classical model on unseen years (elite, train 2021–{TEST_FROM - 1}, "
        f"test {TEST_FROM}+)\n"
    )
    scores, calib = validate()
    print(scores)
    print("\n### Calibration on the test years (binned by predicted draw probability)\n")
    print(calib)

    all_games = recency_weights(classical_games(), HALF_LIFE)
    model = fit_classical(all_games, weight="weight")
    rapid_params = fit_fast(fast_games("rapid", FAST_MIN))
    blitz_params = fit_fast(fast_games("blitz", FAST_MIN))
    print(
        f"\n## 2. Final models (fitted on 2021–2026; classical recency-weighted, {HALF_LIFE:g}-year "
        "half-life)\n"
    )
    print(
        pl.DataFrame(
            {
                "model": ["classical (std features)", "rapid", "blitz"],
                "params": [
                    str([round(p, 3) for p in model.params]),
                    str([round(p, 3) for p in rapid_params]),
                    str([round(p, 3) for p in blitz_params]),
                ],
            }
        )
    )

    inputs = finalist_inputs(MATCH_MONTH)
    g, s = inputs[GUKESH], inputs[SINDAROV]
    print(f"\n## 3. Inputs at the start of the match (FIDE list {MATCH_MONTH:%Y-%m})\n")
    print(
        pl.DataFrame(
            [
                {"player": n, **{k: round(v, 3) for k, v in x.items()}}
                for n, x in (("Gukesh", g), ("Sindarov", s))
            ]
        )
    )

    classical = classical_pairing(model, g, s)
    rapid = fast_pairing(rapid_params, g, s, "rapid")
    blitz = fast_pairing(blitz_params, g, s, "blitz")
    print("\n## 4. Per-game probabilities (Gukesh's point of view)\n")
    print(
        pl.DataFrame(
            [
                {
                    "time control": tc,
                    "Gukesh colour": col,
                    "Gukesh wins": round(x.win, 3),
                    "draw": round(x.draw, 3),
                    "Sindarov wins": round(x.loss, 3),
                }
                for tc, pair in (("classical", classical), ("rapid", rapid), ("blitz", blitz))
                for col, x in (("White", pair.white), ("Black", pair.black))
            ]
        )
    )

    res = match(classical, rapid, blitz)
    print("\n## 5. Match probabilities\n")
    print(
        pl.DataFrame([{k: round(v, 4) for k, v in res.items()}]).rename(
            {
                "a_wins": "gukesh_wins_match",
                "a_wins_classical": "gukesh_wins_in_classical",
                "tied_after_classical": "p_7_7",
                "a_wins_tiebreak_if_tied": "gukesh_wins_tiebreak_if_7_7",
                "b_wins_classical": "sindarov_wins_in_classical",
                "expected_classical_points_a": "gukesh_expected_points",
            }
        )
    )

    # Alternatives and uncertainty
    base_params = fit_ordered_logit(all_games, "fide_diff", "fide_avg", weight="weight")
    base_model = ClassicalModel(
        base_params + [0.0] * (len(EDGE) + len(DRAW)),
        {c: 0.0 for c in EDGE + DRAW},
        {c: 1.0 for c in EDGE + DRAW},
    )
    base_res = match(classical_pairing(base_model, g, s), rapid, blitz)
    rng = random.Random(2026)
    boot = []
    n = all_games.height
    for i in range(BOOTSTRAPS):
        sample = all_games[[rng.randrange(n) for _ in range(n)]]
        m = fit_classical(sample, x0=model.params, weight="weight")
        boot.append(match(classical_pairing(m, g, s), rapid, blitz)["a_wins"])
        print(f"  bootstrap {i + 1}/{BOOTSTRAPS}: {boot[-1]:.4f}", file=sys.stderr)
    boot.sort()
    lo, hi = boot[int(0.05 * BOOTSTRAPS)], boot[int(0.95 * BOOTSTRAPS) - 1]
    print("\n## 6. Sensitivity\n")
    print(
        pl.DataFrame(
            [
                {"variant": "Compact model (main)", "gukesh_wins": round(res["a_wins"], 4)},
                {
                    "variant": "FIDE ratings only (no extra features)",
                    "gukesh_wins": round(base_res["a_wins"], 4),
                },
                {
                    "variant": f"Compact, bootstrap 5th–95th percentile ({BOOTSTRAPS} refits)",
                    "gukesh_wins": f"{lo:.4f} – {hi:.4f}",
                },
            ],
            strict=False,
        )
    )

    print("\n### If the match is more (or less) drawish than the model expects\n")
    print(
        "Shifts the classical draw band (k0) only; the strength edge is unchanged. "
        "World Championship matches in the data drew 81% of games vs ~70% predicted.\n"
    )
    rows = []
    for shift in (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        shifted = replace(
            model, params=[*model.params[:2], model.params[2] + shift, *model.params[3:]]
        )
        pair = classical_pairing(shifted, g, s)
        r = match(pair, rapid, blitz)
        rows.append(
            {
                "k0_shift": shift,
                "classical_draw_rate": round((pair.white.draw + pair.black.draw) / 2, 3),
                "p_7_7": round(r["tied_after_classical"], 3),
                "gukesh_wins": round(r["a_wins"], 4),
            }
        )
    print(pl.DataFrame(rows))

    print("\n## 7. Back-test: World Championship matches in the data\n")
    print(
        "2021 and 2023 matches are missing from LumbrasGigabase. 2016/2018 are before the training window; 2024 is in-sample.\n"
    )
    print(backtest(model))

    now = datetime.now(UTC)
    print(f"\n## 8. Polymarket ({now:%Y-%m-%d %H:%M} UTC)\n")
    if now.date() >= MATCH_START:
        print(
            "**Not a like-for-like comparison.** The model column is the pre-match probability (0–0); "
            "the market has priced in the games played so far. For in-match edges use "
            "`python -m models.wcc_match.live price`, which conditions on the score.\n"
        )
    try:
        mk = market()
        rows = []
        for who, model_p in (("Gukesh", res["a_wins"]), ("Sindarov", 1 - res["a_wins"])):
            q = mk[who]
            rows.append(
                {
                    "player": who,
                    "model": round(model_p, 3),
                    "market_mid": round(q["mid"], 3),
                    "bid": q["bid"],
                    "ask": q["ask"],
                    "edge_vs_ask": round(model_p - q["ask"], 3),
                    "volume_usd": round(q["volume"]),
                }
            )
        print(pl.DataFrame(rows))
        print(f"\nOverround at the asks: {mk['Gukesh']['ask'] + mk['Sindarov']['ask'] - 1:+.3f}")
    except (OSError, KeyError, ValueError) as exc:  # network is optional for the rest of the report
        print(f"Could not fetch market data: {exc}")


if __name__ == "__main__":
    main()
