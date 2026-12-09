"""
Exact match probabilities for the 2026 World Championship format (no Monte Carlo).

Per-game inputs are W/D/L probabilities from player A's point of view, one set
for A with White and one for A with Black:  Game(win, draw, loss).

Format (FIDE, Salesforce World Championship Match 2026):
  classical  14 games, colours alternate (7 White each); 7.5 points wins.
             Stopping early at 7.5 never changes the winner, so we score all 14.
  tie-break  at 7-7: 4 rapid games (15+10), then 2 rapid games (10+5),
             then 2 blitz games (3+2), then single 3+2 games with colours
             reversed until one is decisive.
  Each tie-break stage alternates colours; who starts is drawn by lot, so we
  average over both orders.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Game:
    win: float
    draw: float
    loss: float

    def __post_init__(self) -> None:
        if abs(self.win + self.draw + self.loss - 1.0) > 1e-9:
            raise ValueError(f"probabilities must sum to 1: {self}")


@dataclass(frozen=True)
class Pairing:
    """A's results with White and with Black in one time control."""

    white: Game
    black: Game


def score_distribution(games: list[Game]) -> dict[int, float]:
    """Distribution of A's points, in half-points, after the given games."""
    dist = {0: 1.0}
    for g in games:
        nxt: dict[int, float] = {}
        for half, p in dist.items():
            for add, q in ((2, g.win), (1, g.draw), (0, g.loss)):
                nxt[half + add] = nxt.get(half + add, 0.0) + p * q
        dist = nxt
    return dist


def mini_match(games: list[Game]) -> tuple[float, float, float]:
    """(A wins, tied, A loses) over a fixed set of games."""
    dist = score_distribution(games)
    total = 2 * len(games)  # half-points available
    win = sum(p for h, p in dist.items() if 2 * h > total)
    tie = dist.get(total // 2, 0.0) if total % 2 == 0 else 0.0
    return win, tie, 1.0 - win - tie


def alternating(p: Pairing, n: int, a_white_first: bool) -> list[Game]:
    return [(p.white if (i % 2 == 0) == a_white_first else p.black) for i in range(n)]


def sudden_death(p: Pairing, a_white_first: bool, max_games: int = 200) -> float:
    """P(A wins) when single games are played until one is decisive, colours reversed each game."""
    total, still_level = 0.0, 1.0
    for i in range(max_games):
        g = p.white if (i % 2 == 0) == a_white_first else p.black
        total += still_level * g.win
        still_level *= g.draw
    return (
        total + still_level / 2.0
    )  # never decisive (only if a draw is certain): call it a coin flip


def tiebreak(rapid: Pairing, blitz: Pairing) -> float:
    """P(A wins the tie-break), averaged over the drawing of lots for colours."""
    result = 0.0
    for a_white_first in (True, False):
        win, level = 0.0, 1.0
        for pairing, n in ((rapid, 4), (rapid, 2), (blitz, 2)):
            w, t, _ = mini_match(alternating(pairing, n, a_white_first))
            win += level * w
            level *= t
        win += level * sudden_death(blitz, a_white_first)
        result += win / 2.0
    return result


def match_from(
    classical: Pairing,
    rapid: Pairing,
    blitz: Pairing,
    a_points: float,
    white_left: int,
    black_left: int,
    n_games: int = 14,
    tb: float | None = None,
) -> dict[str, float]:
    """Match probabilities from a live score: A has a_points, with white_left / black_left classical games to play.

    The final classical score only depends on how many Whites and Blacks remain, not their order.
    tb: P(A wins the tie-break), if already computed.
    """
    games = [classical.white] * white_left + [classical.black] * black_left
    dist = score_distribution(games)
    now = round(2 * a_points)  # half-points
    win = sum(p for h, p in dist.items() if now + h > n_games)
    tie = sum(p for h, p in dist.items() if now + h == n_games)
    tb = tiebreak(rapid, blitz) if tb is None else tb
    return {
        "a_wins": win + tie * tb,
        "a_wins_classical": win,
        "tied_after_classical": tie,
        "a_wins_tiebreak_if_tied": tb,
        "b_wins_classical": 1.0 - win - tie,
        "expected_classical_points_a": a_points + sum(h / 2 * p for h, p in dist.items()),
    }


def match(
    classical: Pairing, rapid: Pairing, blitz: Pairing, n_games: int = 14
) -> dict[str, float]:
    """P(A wins the match), split into classical win / tie-break win, plus the 7-7 chance."""
    return match_from(classical, rapid, blitz, 0.0, n_games // 2, n_games // 2, n_games)
