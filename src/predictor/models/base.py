"""Shared pieces for goal models."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from predictor.models.poisson import score_matrix


def decay_weights(dates: pd.Series, as_of: date, xi: float) -> np.ndarray:
    """exp(-xi * days_ago). xi=0.0019 gives a half-life of about one year."""
    days = (pd.Timestamp(as_of) - pd.to_datetime(dates)).dt.days.to_numpy()
    return np.exp(-xi * days)


class GoalModel:
    """Interface: fit on past matches of ONE league, then predict expected goals."""

    rho: float = 0.0

    def fit(self, history: pd.DataFrame, as_of: date) -> GoalModel:
        raise NotImplementedError

    def predict(self, home, away) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def matrix(self, home: str, away: str) -> np.ndarray:
        lh, la = self.predict([home], [away])
        return score_matrix(lh[0], la[0], self.rho)


class LeagueAverage(GoalModel):
    """Baseline: every match gets the league's recent average home and away goals."""

    def __init__(self, xi: float = 0.0019, window_days: int = 730):
        self.xi = xi
        self.window_days = window_days

    def fit(self, history, as_of):
        h = history[
            pd.to_datetime(history["date"])
            >= pd.Timestamp(as_of) - pd.Timedelta(days=self.window_days)
        ]
        w = decay_weights(h["date"], as_of, self.xi)
        self.lam_h = float(np.average(h["home_goals"], weights=w))
        self.lam_a = float(np.average(h["away_goals"], weights=w))
        return self

    def predict(self, home, away):
        n = len(home)
        return np.full(n, self.lam_h), np.full(n, self.lam_a)
