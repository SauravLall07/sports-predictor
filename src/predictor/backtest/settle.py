"""Bet settlement: profit per unit staked."""

from __future__ import annotations

import numpy as np

from predictor.markets import _split_line


def settle_over(home_goals, away_goals, odds, line: float = 2.5, over: bool = True):
    total = np.asarray(home_goals) + np.asarray(away_goals)
    won = total > line if over else total < line
    return np.where(won, np.asarray(odds) - 1.0, -1.0)


def settle_ah_one(goal_diff: int, line: float, odds: float) -> float:
    """Profit on a 1-unit bet at Asian handicap `line` for the side whose goal difference
    (own goals minus opponent's) is `goal_diff`. Quarter lines split the stake."""
    parts = _split_line(line)
    profit = 0.0
    for sub in parts:
        adj = goal_diff + sub
        if adj > 1e-9:
            profit += odds - 1.0
        elif adj < -1e-9:
            profit -= 1.0
    return profit / len(parts)


def settle_ah(home_goals, away_goals, line, odds, home: bool = True) -> np.ndarray:
    """Vectorised AH settlement. `line` is always the HOME handicap; for an away bet the
    away side gets the opposite handicap."""
    hg = np.asarray(home_goals)
    ag = np.asarray(away_goals)
    line = np.asarray(line, dtype=float)
    odds = np.asarray(odds, dtype=float)
    out = np.empty(len(hg))
    for k in range(len(hg)):
        if home:
            out[k] = settle_ah_one(hg[k] - ag[k], line[k], odds[k])
        else:
            out[k] = settle_ah_one(ag[k] - hg[k], -line[k], odds[k])
    return out
