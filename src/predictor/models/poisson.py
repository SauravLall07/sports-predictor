"""Scoreline distributions from expected goals."""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

MAX_GOALS = 10


def tau(i: np.ndarray, j: np.ndarray, lam_h, lam_a, rho) -> np.ndarray:
    """Dixon-Coles low-score correction factor for scorelines 0-0, 1-0, 0-1 and 1-1."""
    t = np.ones(np.broadcast(i, j, lam_h, lam_a, rho).shape)
    t = np.where((i == 0) & (j == 0), 1 - lam_h * lam_a * rho, t)
    t = np.where((i == 0) & (j == 1), 1 + lam_h * rho, t)
    t = np.where((i == 1) & (j == 0), 1 + lam_a * rho, t)
    t = np.where((i == 1) & (j == 1), 1 - rho, t)
    return t


def score_matrix(lam_h: float, lam_a: float, rho: float = 0.0, max_goals: int = MAX_GOALS):
    """P(home=i, away=j) for i, j in 0..max_goals, renormalised to sum to 1."""
    g = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(g, lam_h), poisson.pmf(g, lam_a))
    if rho:
        i, j = np.indices(m.shape)
        m = m * tau(i, j, lam_h, lam_a, rho)
    return m / m.sum()
