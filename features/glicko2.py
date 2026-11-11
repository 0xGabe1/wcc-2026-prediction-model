"""
Glicko-2 rating system (Glickman, "Example of the Glicko-2 system", 2013).

Ratings are on the familiar Elo-like scale (r, RD); internally the algorithm
works on the Glicko-2 scale (mu, phi), with mu = (r - 1500) / 173.7178.

The scalar functions here are the reference implementation. features/ratings.py
runs the same maths over whole rating periods with Polars and calls
`new_volatility` for the one step that needs iteration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SCALE = 173.7178
DEFAULT_RATING = 1500.0
DEFAULT_RD = 350.0
DEFAULT_VOLATILITY = 0.06
TAU = 0.5  # constrains volatility change; Glickman suggests 0.3-1.2
EPSILON = 1e-6


@dataclass(frozen=True)
class Rating:
    r: float = DEFAULT_RATING
    rd: float = DEFAULT_RD
    sigma: float = DEFAULT_VOLATILITY


def to_mu(r: float) -> float:
    return (r - DEFAULT_RATING) / SCALE


def to_phi(rd: float) -> float:
    return rd / SCALE


def g(phi: float) -> float:
    return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / math.pi**2)


def expected(mu: float, mu_j: float, phi_j: float) -> float:
    return 1.0 / (1.0 + math.exp(-g(phi_j) * (mu - mu_j)))


def new_volatility(sigma: float, phi: float, v: float, delta: float, tau: float = TAU) -> float:
    """Step 5: solve for the new volatility with the Illinois algorithm."""
    a = math.log(sigma * sigma)
    phi2, delta2 = phi * phi, delta * delta

    def f(x: float) -> float:
        ex = math.exp(x)
        return ex * (delta2 - phi2 - v - ex) / (2.0 * (phi2 + v + ex) ** 2) - (x - a) / (tau * tau)

    big_a = a
    if delta2 > phi2 + v:
        big_b = math.log(delta2 - phi2 - v)
    else:
        k = 1
        while f(a - k * tau) < 0:
            k += 1
        big_b = a - k * tau
    f_a, f_b = f(big_a), f(big_b)
    while abs(big_b - big_a) > EPSILON:
        big_c = big_a + (big_a - big_b) * f_a / (f_b - f_a)
        f_c = f(big_c)
        if f_c * f_b <= 0:
            big_a, f_a = big_b, f_b
        else:
            f_a /= 2.0
        big_b, f_b = big_c, f_c
    return math.exp(big_a / 2.0)


def inflate_rd(rd: float, sigma: float, periods: int = 1) -> float:
    """RD after `periods` rating periods without games (step 6 applied repeatedly)."""
    phi = to_phi(rd)
    return math.sqrt(phi * phi + periods * sigma * sigma) * SCALE


def update(player: Rating, results: list[tuple[Rating, float]], tau: float = TAU) -> Rating:
    """One rating period for one player. results = [(opponent_rating, score)], score in {0, 0.5, 1}."""
    mu, phi = to_mu(player.r), to_phi(player.rd)
    if not results:
        return Rating(player.r, inflate_rd(player.rd, player.sigma), player.sigma)

    v_inv = 0.0
    delta_sum = 0.0
    for opp, score in results:
        mu_j, phi_j = to_mu(opp.r), to_phi(opp.rd)
        e = expected(mu, mu_j, phi_j)
        g_j = g(phi_j)
        v_inv += g_j * g_j * e * (1.0 - e)
        delta_sum += g_j * (score - e)
    v = 1.0 / v_inv
    delta = v * delta_sum

    sigma_new = new_volatility(player.sigma, phi, v, delta, tau)
    phi_star = math.sqrt(phi * phi + sigma_new * sigma_new)
    phi_new = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
    mu_new = mu + phi_new * phi_new * delta_sum
    return Rating(mu_new * SCALE + DEFAULT_RATING, phi_new * SCALE, sigma_new)
