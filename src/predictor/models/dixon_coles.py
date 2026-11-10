"""Dixon-Coles (1997) model with time-decay weights and a ridge penalty.

    log lam_home = mu + home_adv + attack[home] + defence[away]
    log lam_away = mu            + attack[away] + defence[home]

plus the rho correction for 0-0, 1-0, 0-1 and 1-1. Parameters are fitted by weighted
maximum likelihood with an analytic gradient. The ridge penalty shrinks teams with few
recent matches (e.g. newly promoted ones) towards league average and also pins down the
otherwise unidentified overall level of attack/defence.

Defaults (xi=0.0019, ridge=30) were picked on 2021/22-2022/23 across eight leagues by
over/under 2.5 log loss: ridge 30 beat 2, 10 and 100, and xi 0.0019 edged 0.004.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from predictor.models.base import GoalModel, decay_weights


class DixonColes(GoalModel):
    def __init__(self, xi: float = 0.0019, window_days: int = 1095, ridge: float = 30.0):
        self.xi = xi
        self.window_days = window_days
        self.ridge = ridge
        self._prev: dict | None = None  # last fit, used as a warm start

    # -- fitting -------------------------------------------------------------------
    def fit(self, history: pd.DataFrame, as_of: date) -> DixonColes:
        start = pd.Timestamp(as_of) - pd.Timedelta(days=self.window_days)
        h = history[pd.to_datetime(history["date"]) >= start]
        teams = sorted(set(h["home"]) | set(h["away"]))
        idx = {t: k for k, t in enumerate(teams)}
        hi = h["home"].map(idx).to_numpy()
        ai = h["away"].map(idx).to_numpy()
        yh = h["home_goals"].to_numpy(dtype=float)
        ya = h["away_goals"].to_numpy(dtype=float)
        w = decay_weights(h["date"], as_of, self.xi)
        n = len(teams)

        x0 = np.zeros(2 * n + 3)
        x0[0], x0[1] = np.log(max(ya.mean(), 0.1)), 0.25
        if self._prev is not None:  # warm start from the previous fit where teams overlap
            p = self._prev
            x0[0], x0[1], x0[2] = p["mu"], p["home_adv"], p["rho"]
            for t, k in idx.items():
                if t in p["attack"]:
                    x0[3 + k] = p["attack"][t]
                    x0[3 + n + k] = p["defence"][t]

        ridge = self.ridge
        z00 = (yh == 0) & (ya == 0)
        z01 = (yh == 0) & (ya == 1)
        z10 = (yh == 1) & (ya == 0)
        z11 = (yh == 1) & (ya == 1)

        def nll(x):
            mu, home, rho = x[0], x[1], x[2]
            att, dfn = x[3 : 3 + n], x[3 + n :]
            lh = np.exp(mu + home + att[hi] + dfn[ai])
            la = np.exp(mu + att[ai] + dfn[hi])
            tau = np.ones_like(lh)
            tau[z00] = 1 - lh[z00] * la[z00] * rho
            tau[z01] = 1 + lh[z01] * rho
            tau[z10] = 1 + la[z10] * rho
            tau[z11] = 1 - rho
            tau = np.maximum(tau, 1e-10)
            ll = np.log(tau) + yh * np.log(lh) - lh + ya * np.log(la) - la
            f = -(w * ll).sum() + ridge * ((att**2).sum() + (dfn**2).sum())

            # d log(tau) / d log(lam) and / d rho
            dth = np.zeros_like(lh)
            dta = np.zeros_like(lh)
            dtr = np.zeros_like(lh)
            dth[z00] = -lh[z00] * la[z00] * rho / tau[z00]
            dta[z00] = dth[z00]
            dtr[z00] = -lh[z00] * la[z00] / tau[z00]
            dth[z01] = lh[z01] * rho / tau[z01]
            dtr[z01] = lh[z01] / tau[z01]
            dta[z10] = la[z10] * rho / tau[z10]
            dtr[z10] = la[z10] / tau[z10]
            dtr[z11] = -1 / tau[z11]

            gh = w * (yh - lh + dth)
            ga = w * (ya - la + dta)
            g = np.empty_like(x)
            g[0] = -(gh.sum() + ga.sum())
            g[1] = -gh.sum()
            g[2] = -(w * dtr).sum()
            g[3 : 3 + n] = -(np.bincount(hi, gh, n) + np.bincount(ai, ga, n)) + 2 * ridge * att
            g[3 + n :] = -(np.bincount(ai, gh, n) + np.bincount(hi, ga, n)) + 2 * ridge * dfn
            return f, g

        bounds = [(None, None), (None, None), (-0.3, 0.3)] + [(None, None)] * (2 * n)
        res = minimize(nll, x0, jac=True, method="L-BFGS-B", bounds=bounds)
        x = res.x
        self.mu, self.home_adv, self.rho = float(x[0]), float(x[1]), float(x[2])
        self.attack = dict(zip(teams, x[3 : 3 + n]))
        self.defence = dict(zip(teams, x[3 + n :]))
        self.converged = bool(res.success)
        self._prev = {
            "mu": self.mu,
            "home_adv": self.home_adv,
            "rho": self.rho,
            "attack": self.attack,
            "defence": self.defence,
        }
        return self

    # -- prediction ----------------------------------------------------------------
    def predict(self, home, away):
        """Unknown teams (no matches in the window) get league-average strength (0)."""
        ah = np.array([self.attack.get(t, 0.0) for t in home])
        dh = np.array([self.defence.get(t, 0.0) for t in home])
        aa = np.array([self.attack.get(t, 0.0) for t in away])
        da = np.array([self.defence.get(t, 0.0) for t in away])
        lam_h = np.exp(self.mu + self.home_adv + ah + da)
        lam_a = np.exp(self.mu + aa + dh)
        return lam_h, lam_a

    def ratings(self) -> pd.DataFrame:
        """Team table: attack (higher = scores more), defence (lower = concedes less)."""
        df = pd.DataFrame({"attack": self.attack, "defence": self.defence})
        df["net"] = df["attack"] - df["defence"]
        return df.sort_values("net", ascending=False)
