"""Turn a scoreline probability matrix into market probabilities and fair odds.

`matrix[i, j]` is P(home scores i, away scores j). Everything here is pure numpy so the
same functions work for model output and for tests.
"""

from __future__ import annotations

import math

import numpy as np


def over_prob(matrix: np.ndarray, line: float = 2.5) -> float:
    """P(total goals > line). Only meant for half-goal lines (no push)."""
    i, j = np.indices(matrix.shape)
    return float(matrix[(i + j) > line].sum())


def _split_line(line: float) -> list[float]:
    """Quarter lines are two half-stakes on the neighbouring lines: -0.75 -> [-0.5, -1.0]."""
    if math.isclose((line * 4) % 2, 1.0):
        return [line - 0.25, line + 0.25]
    return [line]


def ah_outcomes(matrix: np.ndarray, line: float) -> tuple[float, float, float]:
    """(win, push, loss) probabilities for a bet on the HOME team at Asian handicap `line`.

    For quarter lines each value is averaged over the two half-stakes, so e.g. a
    'half win' contributes 0.5 to win and 0.5 to push.
    """
    i, j = np.indices(matrix.shape)
    diff = i - j
    w = p = lo = 0.0
    parts = _split_line(line)
    for sub in parts:
        adj = diff + sub
        w += matrix[adj > 1e-9].sum()
        p += matrix[np.abs(adj) <= 1e-9].sum()
        lo += matrix[adj < -1e-9].sum()
    n = len(parts)
    return float(w / n), float(p / n), float(lo / n)


def ah_away_outcomes(matrix: np.ndarray, line: float) -> tuple[float, float, float]:
    """(win, push, loss) for the AWAY team when the home handicap is `line`."""
    w, p, lo = ah_outcomes(matrix, line)
    return lo, p, w


def fair_odds(win: float, push: float, loss: float) -> float:
    """Decimal odds at which the bet has zero expected value (pushes return the stake)."""
    if win <= 0:
        return math.inf
    return 1.0 + loss / win


def expected_value(odds: float, win: float, push: float, loss: float) -> float:
    """Expected profit per unit staked at decimal `odds`."""
    return win * (odds - 1.0) - loss


def devig(odds: np.ndarray, method: str = "power") -> np.ndarray:
    """Remove the bookmaker margin from a set of mutually exclusive prices.

    Works on the last axis, so `odds` can be shape (n_outcomes,) or (n_matches, n_outcomes).
    * "multiplicative": scale implied probabilities so they sum to 1.
    * "power": find k with sum(p_i ** k) = 1. Shifts more margin onto longshots, which
      matches how bookmakers actually price, so it is the default.
    """
    implied = 1.0 / np.asarray(odds, dtype=float)
    if method == "multiplicative":
        return implied / implied.sum(axis=-1, keepdims=True)
    if method != "power":
        raise ValueError(f"unknown method {method!r}")
    flat = implied.reshape(-1, implied.shape[-1])
    out = np.empty_like(flat)
    for r, row in enumerate(flat):
        if np.isnan(row).any():
            out[r] = np.nan
            continue
        lo, hi = 0.5, 3.0
        for _ in range(60):  # bisection: sum(row**k) decreases in k
            k = (lo + hi) / 2
            if (row**k).sum() > 1:
                lo = k
            else:
                hi = k
        out[r] = row**k
        out[r] /= out[r].sum()
    return out.reshape(implied.shape)
