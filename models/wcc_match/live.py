"""
Live match pricing: re-price Gukesh v Sindarov after every classical game.

Two match-specific unknowns are learned from the games played so far:
  delta  shift in the log draw band (how drawish this match is vs the model)
  eps    shift in Gukesh's edge (his strength in this match vs the model)
with normal priors whose spreads are estimated from elite games (2021+, by maximum
marginal likelihood): how much a player pair's drawishness varies around the
model (a match is one pair; event-level drawishness varies about half as much),
and how much a player's strength within one event varies around the model. The price is averaged over the
posterior, so it is a proper forecast: before any game, today's price equals the
probability-weighted average of the three prices after it.

The tie-break models are not updated (no rapid/blitz games are played before 7-7).

Usage:
  uv run python -m models.wcc_match.live prepare          # fit once (~1 min), saves the baseline
  uv run python -m models.wcc_match.live price --results "D D W" --first-white gukesh
  uv run python -m models.wcc_match.live price --results "" --no-update
Results are from Gukesh's side: W (Gukesh won), D (draw), L (Gukesh lost).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from models.wcc_match.game_model import (
    GUKESH,
    HALF_LIFE,
    SINDAROV,
    ClassicalModel,
    classical_games,
    classical_row,
    fast_games,
    finalist_inputs,
    fit_classical,
    fit_fast,
    recency_weights,
)
from models.wcc_match.report import FAST_MIN, MATCH_MONTH, fast_pairing, market
from models.wcc_match.simulate import Game, Pairing, match_from, tiebreak

BASELINE = Path("data/processed/live_baseline.json")
N_GAMES = 14
SIGMA_GRID = np.linspace(-2.0, 2.0, 81)  # shifts used to estimate the prior spreads
SIGMAS = np.round(np.arange(0.0, 1.0001, 0.025), 3)
POSTERIOR_POINTS = 41  # per dimension
MIN_PAIR_GAMES, MIN_PLAYER_GAMES = 6, 5
SCORE = {"W": 1.0, "D": 0.5, "L": 0.0}


@dataclass(frozen=True)
class Baseline:
    """Gukesh's latent edge and draw band with White and with Black (his point of view), tie-break pairings, priors."""

    eta_white: float
    logc_white: float
    eta_black: float
    logc_black: float
    rapid: tuple[tuple[float, float, float], tuple[float, float, float]]
    blitz: tuple[tuple[float, float, float], tuple[float, float, float]]
    sigma_draw: float
    sigma_strength: float

    def pairing(self, name: str) -> Pairing:
        w, b = getattr(self, name)
        return Pairing(Game(*w), Game(*b))


# --------------------------------------------------------------------------- #
# Per-game probabilities and the posterior
# --------------------------------------------------------------------------- #
def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def game_from_latent(eta: float, log_c: float) -> Game:
    """W/D/L for the side whose edge is eta (same form as the ordered logit)."""
    c = math.exp(log_c)
    win, loss = float(sigmoid(eta - c)), float(sigmoid(-c - eta))
    return Game(win, 1.0 - win - loss, loss)


def classical_pairing(base: Baseline, delta: float, eps: float) -> Pairing:
    return Pairing(
        game_from_latent(base.eta_white + eps, base.logc_white + delta),
        game_from_latent(base.eta_black + eps, base.logc_black + delta),
    )


def grid(sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Points and normalised prior weights for one shift (a single point at 0 when sigma is 0)."""
    if sigma <= 0:
        return np.array([0.0]), np.array([1.0])
    x = np.linspace(-3.5 * sigma, 3.5 * sigma, POSTERIOR_POINTS)
    w = np.exp(-0.5 * (x / sigma) ** 2)
    return x, w / w.sum()


def log_likelihood(
    base: Baseline, results: list[str], gukesh_white: list[bool], delta: float, eps: float
) -> float:
    pair = classical_pairing(base, delta, eps)
    total = 0.0
    for r, white in zip(results, gukesh_white, strict=False):
        g = pair.white if white else pair.black
        total += math.log({"W": g.win, "D": g.draw, "L": g.loss}[r])
    return total


def posterior(
    base: Baseline, results: list[str], gukesh_white: list[bool], update: bool = True
) -> list[tuple[float, float, float]]:
    """(delta, eps, weight) over the grid."""
    dx, dw = grid(base.sigma_draw)
    ex, ew = grid(base.sigma_strength)
    points = [
        (d, e, wd * we) for d, wd in zip(dx, dw, strict=True) for e, we in zip(ex, ew, strict=True)
    ]
    if not update or not results:
        return points
    logs = np.array(
        [math.log(w) + log_likelihood(base, results, gukesh_white, d, e) for d, e, w in points]
    )
    weights = np.exp(logs - logs.max())
    weights /= weights.sum()
    return [(d, e, float(w)) for (d, e, _), w in zip(points, weights, strict=True)]


def match_price(
    base: Baseline,
    points: list[tuple[float, float, float]],
    a_points: float,
    white_left: int,
    black_left: int,
) -> float:
    rapid, blitz = base.pairing("rapid"), base.pairing("blitz")
    tb = tiebreak(rapid, blitz)
    total = 0.0
    for d, e, w in points:
        if w < 1e-12:
            continue
        res = match_from(
            classical_pairing(base, d, e),
            rapid,
            blitz,
            a_points,
            white_left,
            black_left,
            N_GAMES,
            tb,
        )
        total += w * res["a_wins"]
    return total


def next_game(base: Baseline, points: list[tuple[float, float, float]], white: bool) -> Game:
    """Posterior predictive W/D/L for Gukesh in the next game."""
    w = d = 0.0
    for dl, e, wt in points:
        pair = classical_pairing(base, dl, e)
        g = pair.white if white else pair.black
        w, d = w + wt * g.win, d + wt * g.draw
    return Game(w, d, 1.0 - w - d)


def price(
    base: Baseline, results: list[str], gukesh_white: list[bool], update: bool = True
) -> dict:
    """Current match price, posterior summary, and the reaction table for the next game."""
    played = len(results)
    if played > N_GAMES or len(gukesh_white) != N_GAMES:
        raise ValueError("need at most 14 results and a colour for each of the 14 games")
    a_points = sum(SCORE[r] for r in results)
    left = gukesh_white[played:]
    points = posterior(base, results, gukesh_white, update)
    out = {
        "games_played": played,
        "gukesh_points": a_points,
        "sindarov_points": played - a_points,
        "p_gukesh": match_price(base, points, a_points, sum(left), len(left) - sum(left)),
        "draw_shift": sum(d * w for d, _, w in points),
        "strength_shift": sum(e * w for _, e, w in points),
        "next": None,
    }
    finished = a_points > N_GAMES / 2 or played - a_points > N_GAMES / 2 or played == N_GAMES
    if not finished:
        white = left[0]
        g = next_game(base, points, white)
        after = {}
        for r in ("W", "D", "L"):
            nxt = [*results, r]
            pts = posterior(base, nxt, gukesh_white, update)
            rest = gukesh_white[played + 1 :]
            after[r] = match_price(base, pts, a_points + SCORE[r], sum(rest), len(rest) - sum(rest))
        out["next"] = {"game": played + 1, "gukesh_white": white, "probs": g, "price_after": after}
    return out


# --------------------------------------------------------------------------- #
# Prior spreads from elite events
# --------------------------------------------------------------------------- #
def estimate_sigma(
    loglik: np.ndarray, shifts: np.ndarray = SIGMA_GRID, sigmas: np.ndarray = SIGMAS
) -> tuple[float, pl.DataFrame]:
    """Max marginal likelihood spread of a group-level shift. loglik[g, j] = group g's log-likelihood at shifts[j]."""
    zero = int(np.argmin(np.abs(shifts)))
    rows = []
    for s in sigmas:
        if s == 0:
            total = float(loglik[:, zero].sum())
        else:
            logw = -0.5 * (shifts / s) ** 2
            logw -= np.log(np.exp(logw).sum())
            a = loglik + logw
            m = a.max(axis=1, keepdims=True)
            total = float((m[:, 0] + np.log(np.exp(a - m).sum(axis=1))).sum())
        rows.append({"sigma": float(s), "log_marginal": total})
    table = pl.DataFrame(rows)
    return float(table.sort("log_marginal", descending=True)["sigma"][0]), table


def game_logliks(
    eta: np.ndarray, log_c: np.ndarray, score: np.ndarray, d_shift: np.ndarray, e_shift: np.ndarray
) -> np.ndarray:
    """(n_games, n_shifts) log-likelihood with log c + d_shift and eta + e_shift (shifts broadcast per column)."""
    c = np.exp(log_c[:, None] + d_shift[None, :])
    e = eta[:, None] + e_shift
    pw, pb = sigmoid(e - c), sigmoid(-c - e)
    p = np.where(score[:, None] == 1.0, pw, np.where(score[:, None] == 0.0, pb, 1.0 - pw - pb))
    return np.log(np.clip(p, 1e-12, None))


def group_sum(values: np.ndarray, groups: pl.Series) -> np.ndarray:
    codes = groups.cast(pl.Categorical).to_physical().to_numpy()
    out = np.zeros((codes.max() + 1, values.shape[1]))
    np.add.at(out, codes, values)
    return out


def estimate_priors(model: ClassicalModel) -> tuple[float, float, pl.DataFrame]:
    """Spread of a pair's drawishness and of a player's within-event strength, around the model (elite 2021+)."""
    df = model.latent(classical_games()).select(
        "event_key", "white_id", "black_id", "score", "eta", "log_c"
    )
    pair = (
        pl.min_horizontal("white_id", "black_id") + "|" + pl.max_horizontal("white_id", "black_id")
    )
    pairs = df.with_columns(pair.alias("pair")).filter(pl.len().over("pair") >= MIN_PAIR_GAMES)
    eta, lc, sc = (pairs[c].to_numpy() for c in ("eta", "log_c", "score"))
    sigma_draw, draw_table = estimate_sigma(
        group_sum(game_logliks(eta, lc, sc, SIGMA_GRID, np.zeros_like(SIGMA_GRID)), pairs["pair"])
    )

    sides = pl.concat(
        [
            df.select(
                "event_key",
                pl.col("white_id").alias("player"),
                "score",
                "eta",
                "log_c",
                pl.lit(1.0).alias("sign"),
            ),
            df.select(
                "event_key",
                pl.col("black_id").alias("player"),
                "score",
                "eta",
                "log_c",
                pl.lit(-1.0).alias("sign"),
            ),
        ]
    ).with_columns((pl.col("event_key") + "|" + pl.col("player")).alias("group"))
    sides = sides.filter(pl.len().over("group") >= MIN_PLAYER_GAMES)
    eta, lc, sc, sign = (sides[c].to_numpy() for c in ("eta", "log_c", "score", "sign"))
    # the player's shift helps White's edge when they are White and hurts it when they are Black
    ll = game_logliks(eta, lc, sc, np.zeros_like(SIGMA_GRID), sign[:, None] * SIGMA_GRID[None, :])
    sigma_strength, strength_table = estimate_sigma(group_sum(ll, sides["group"]))
    table = draw_table.rename({"log_marginal": "draw_pairs"}).join(
        strength_table.rename({"log_marginal": "player_in_event"}), on="sigma"
    )
    return sigma_draw, sigma_strength, table


def prepare() -> Baseline:
    model = fit_classical(recency_weights(classical_games(), HALF_LIFE), weight="weight")
    inputs = finalist_inputs(MATCH_MONTH)
    g, s = inputs[GUKESH], inputs[SINDAROV]
    lat = (
        model.latent(pl.DataFrame([classical_row(g, s), classical_row(s, g)]))
        .select("eta", "log_c")
        .rows()
    )
    sigma_draw, sigma_strength, table = estimate_priors(model)
    print(
        table.filter(
            pl.col("sigma").is_in(
                [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0] + [sigma_draw, sigma_strength]
            )
        )
    )
    rapid = fast_pairing(fit_fast(fast_games("rapid", FAST_MIN)), g, s, "rapid")
    blitz = fast_pairing(fit_fast(fast_games("blitz", FAST_MIN)), g, s, "blitz")

    def tup(p: Pairing) -> tuple:
        return tuple(astuple3(x) for x in (p.white, p.black))

    base = Baseline(
        eta_white=lat[0][0],
        logc_white=lat[0][1],
        eta_black=-lat[1][0],
        logc_black=lat[1][1],
        rapid=tup(rapid),
        blitz=tup(blitz),
        sigma_draw=sigma_draw,
        sigma_strength=sigma_strength,
    )
    BASELINE.write_text(json.dumps(asdict(base), indent=2))
    print(f"prior spreads: draw {sigma_draw}, strength {sigma_strength}; saved {BASELINE}")
    return base


def astuple3(g: Game) -> tuple[float, float, float]:
    return (g.win, g.draw, g.loss)


def load() -> Baseline:
    raw = json.loads(BASELINE.read_text())
    raw["rapid"] = tuple(tuple(x) for x in raw["rapid"])
    raw["blitz"] = tuple(tuple(x) for x in raw["blitz"])
    return Baseline(**raw)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_results(text: str) -> list[str]:
    out = [c.upper() for c in text.replace(",", " ").split()]
    if len(out) == 1 and len(out[0]) > 1:  # "DDW"
        out = list(out[0])
    bad = [c for c in out if c not in SCORE]
    if bad:
        raise ValueError(f"results must be W, D or L from Gukesh's side, got {bad}")
    return out


def colours(first_white: str, explicit: str | None = None) -> list[bool]:
    """Gukesh has White in game i? Alternating from game 1 unless an explicit G/S string is given."""
    if explicit:
        seq = explicit.replace(" ", "").upper()
        if len(seq) != N_GAMES or set(seq) - {"G", "S"}:
            raise ValueError("--colours needs 14 letters, G or S (who has White in each game)")
        return [c == "G" for c in seq]
    start = first_white == "gukesh"
    return [start if i % 2 == 0 else not start for i in range(N_GAMES)]


def show(res: dict, quotes: dict | None) -> None:
    p = res["p_gukesh"]
    print(
        f"After {res['games_played']} games: Gukesh {res['gukesh_points']:g} – {res['sindarov_points']:g} Sindarov"
    )
    print(f"Model: Gukesh {p:.3f}   Sindarov {1 - p:.3f}")
    print(
        f"Learned shifts (posterior means): draw band {res['draw_shift']:+.3f}, Gukesh strength "
        f"{res['strength_shift']:+.3f}"
    )
    if quotes:
        for who, mp in (("Gukesh", p), ("Sindarov", 1 - p)):
            q = quotes[who]
            print(
                f"  {who:8s} market bid {q['bid']:.3f} ask {q['ask']:.3f}   model − ask {mp - q['ask']:+.3f}   "
                f"bid − model {q['bid'] - mp:+.3f}"
            )
    nxt = res["next"]
    if nxt:
        g = nxt["probs"]
        colour = "White" if nxt["gukesh_white"] else "Black"
        print(
            f"\nGame {nxt['game']} (Gukesh {colour}): Gukesh wins {g.win:.3f}, draw {g.draw:.3f}, "
            f"Sindarov wins {g.loss:.3f}"
        )
        print("Fair Gukesh price after the game:")
        for r, label in (("W", "Gukesh wins"), ("D", "draw"), ("L", "Sindarov wins")):
            print(f"  {label:14s} {nxt['price_after'][r]:.3f}  ({nxt['price_after'][r] - p:+.3f})")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    pr = sub.add_parser("price")
    pr.add_argument("--results", default="", help='Gukesh-side results so far, e.g. "D D W"')
    pr.add_argument("--first-white", choices=["gukesh", "sindarov", "unknown"], default="unknown")
    pr.add_argument(
        "--colours", help="14 letters G/S: who has White in each game (overrides --first-white)"
    )
    pr.add_argument("--no-update", action="store_true", help="don't learn from games played")
    pr.add_argument("--no-market", action="store_true")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare()
        return
    base = load()
    results = parse_results(args.results)
    quotes = None
    if not args.no_market:
        try:
            quotes = market()
        except (OSError, KeyError, ValueError) as exc:
            print(f"(market unavailable: {exc})")
    orders = (
        [colours(args.first_white, args.colours)]
        if args.colours or args.first_white != "unknown"
        else [colours("gukesh"), colours("sindarov")]
    )
    if len(orders) == 2:
        print("Colours not given: averaging over Gukesh / Sindarov having White in game 1.\n")
        a, b = (price(base, results, o, not args.no_update) for o in orders)
        print(
            f"Gukesh White first: {a['p_gukesh']:.3f}   Sindarov White first: {b['p_gukesh']:.3f}"
        )
        avg = {**a, "p_gukesh": (a["p_gukesh"] + b["p_gukesh"]) / 2, "next": None}
        show(avg, quotes)
        return
    show(price(base, results, orders[0], not args.no_update), quotes)


if __name__ == "__main__":
    main()
