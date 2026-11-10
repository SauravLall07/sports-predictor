"""Dixon-Coles across a country's divisions, so ratings survive promotion and relegation.

    log lam_home = mu[div] + home_adv[div] + attack[home] + defence[away]
    log lam_away = mu[div]                 + attack[away] + defence[home]

`div` is the division the match is played in; mu sets that division's scoring level.
Team strengths are on one scale for the whole pyramid: a team's attack is shrunk towards
the average attack of the division it currently plays in (`prior_att[div]`, learned, with
the top division anchored at 0), not towards zero. Promoted and relegated teams link the
divisions, so a newly promoted side arrives with the rating it earned below instead of
being reset to league average.

The same class can model shots on target instead of goals (`goal_cols`), with rho fixed
at 0. Shots on target are about three times as frequent as goals, so they give a less
noisy read of attacking and defensive quality.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from predictor.models.base import GoalModel, decay_weights

COUNTRIES: dict[str, list[str]] = {
    "England": ["E0", "E1", "E2", "E3", "EC"],
    "Scotland": ["SC0", "SC1", "SC2", "SC3"],
    "Germany": ["D1", "D2"],
    "Italy": ["I1", "I2"],
    "Spain": ["SP1", "SP2"],
    "France": ["F1", "F2"],
    "Netherlands": ["N1"],
    "Belgium": ["B1"],
    "Portugal": ["P1"],
    "Turkey": ["T1"],
    "Greece": ["G1"],
}
COUNTRY_OF = {lg: c for c, lgs in COUNTRIES.items() for lg in lgs}


class PyramidDixonColes(GoalModel):
    needs_league = True

    def __init__(
        self,
        divisions: list[str],
        xi: float = 0.0019,
        window_days: int = 1095,
        ridge: float = 10.0,
        goal_cols: tuple[str, str] = ("home_goals", "away_goals"),
        use_rho: bool = True,
    ):
        self.divisions = list(divisions)
        self.xi = xi
        self.window_days = window_days
        self.ridge = ridge
        self.goal_cols = goal_cols
        self.use_rho = use_rho
        self._prev: dict | None = None

    def fit(self, history: pd.DataFrame, as_of: date) -> PyramidDixonColes:
        start = pd.Timestamp(as_of) - pd.Timedelta(days=self.window_days)
        hc, ac = self.goal_cols
        h = history[
            (pd.to_datetime(history["date"]) >= start) & history["league"].isin(self.divisions)
        ].dropna(subset=[hc, ac])
        h = h.sort_values("date")
        divs = self.divisions
        D = len(divs)
        dix = {d: k for k, d in enumerate(divs)}
        teams = sorted(set(h["home"]) | set(h["away"]))
        n = len(teams)
        tix = {t: k for k, t in enumerate(teams)}
        hi = h["home"].map(tix).to_numpy()
        ai = h["away"].map(tix).to_numpy()
        mi = h["league"].map(dix).to_numpy()
        yh = h[hc].to_numpy(float)
        ya = h[ac].to_numpy(float)
        w = decay_weights(h["date"], as_of, self.xi)
        # each team's current division = division of its most recent match
        last = (
            pd.concat(
                [
                    h[["date", "home", "league"]].rename(columns={"home": "team"}),
                    h[["date", "away", "league"]].rename(columns={"away": "team"}),
                ]
            )
            .sort_values("date")
            .groupby("team")["league"]
            .last()
        )
        tdiv = np.array([dix[last[t]] for t in teams])

        # parameter layout: mu[D], home[D], rho, att[n], def[n], patt[D-1], pdef[D-1]
        o_mu, o_h, o_rho = 0, D, 2 * D
        o_att = 2 * D + 1
        o_def = o_att + n
        o_pa = o_def + n
        o_pd = o_pa + D - 1
        size = o_pd + D - 1
        x0 = np.zeros(size)
        for d in range(D):
            sel = mi == d
            x0[o_mu + d] = np.log(max(ya[sel].mean() if sel.any() else 1.0, 0.1))
            x0[o_h + d] = 0.25
        if self._prev is not None:
            p = self._prev
            x0[o_mu : o_mu + D] = p["mu"]
            x0[o_h : o_h + D] = p["home"]
            x0[o_rho] = p["rho"]
            x0[o_pa:o_pd], x0[o_pd:size] = p["patt"], p["pdef"]
            for t, k in tix.items():
                if t in p["attack"]:
                    x0[o_att + k] = p["attack"][t]
                    x0[o_def + k] = p["defence"][t]

        r = self.ridge
        z00 = (yh == 0) & (ya == 0)
        z01 = (yh == 0) & (ya == 1)
        z10 = (yh == 1) & (ya == 0)
        z11 = (yh == 1) & (ya == 1)

        def nll(x):
            mu, home, rho = x[o_mu : o_mu + D], x[o_h : o_h + D], x[o_rho]
            att, dfn = x[o_att:o_def], x[o_def:o_pa]
            pa = np.concatenate([[0.0], x[o_pa:o_pd]])
            pdf = np.concatenate([[0.0], x[o_pd:size]])
            lh = np.exp(mu[mi] + home[mi] + att[hi] + dfn[ai])
            la = np.exp(mu[mi] + att[ai] + dfn[hi])
            tau = np.ones_like(lh)
            tau[z00] = 1 - lh[z00] * la[z00] * rho
            tau[z01] = 1 + lh[z01] * rho
            tau[z10] = 1 + la[z10] * rho
            tau[z11] = 1 - rho
            tau = np.maximum(tau, 1e-10)
            ra = att - pa[tdiv]
            rd = dfn - pdf[tdiv]
            ll = np.log(tau) + yh * np.log(lh) - lh + ya * np.log(la) - la
            f = -(w * ll).sum() + r * ((ra**2).sum() + (rd**2).sum())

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
            g = np.zeros_like(x)
            g[o_mu : o_mu + D] = -(np.bincount(mi, gh, D) + np.bincount(mi, ga, D))
            g[o_h : o_h + D] = -np.bincount(mi, gh, D)
            g[o_rho] = -(w * dtr).sum()
            g[o_att:o_def] = -(np.bincount(hi, gh, n) + np.bincount(ai, ga, n)) + 2 * r * ra
            g[o_def:o_pa] = -(np.bincount(ai, gh, n) + np.bincount(hi, ga, n)) + 2 * r * rd
            g[o_pa:o_pd] = (-2 * r * np.bincount(tdiv, ra, D))[1:]
            g[o_pd:size] = (-2 * r * np.bincount(tdiv, rd, D))[1:]
            return f, g

        rho_b = (-0.3, 0.3) if self.use_rho else (0.0, 0.0)
        bounds = [(None, None)] * (2 * D) + [rho_b] + [(None, None)] * (size - 2 * D - 1)
        res = minimize(nll, x0, jac=True, method="L-BFGS-B", bounds=bounds)
        x = res.x
        self.mu = dict(zip(divs, x[o_mu : o_mu + D]))
        self.home_adv = dict(zip(divs, x[o_h : o_h + D]))
        self.rho = float(x[o_rho])
        self.attack = dict(zip(teams, x[o_att:o_def]))
        self.defence = dict(zip(teams, x[o_def:o_pa]))
        self.prior_att = dict(zip(divs, np.concatenate([[0.0], x[o_pa:o_pd]])))
        self.prior_def = dict(zip(divs, np.concatenate([[0.0], x[o_pd:size]])))
        self.converged = bool(res.success)
        self._nll = nll
        self._prev = {
            "mu": x[o_mu : o_mu + D].copy(),
            "home": x[o_h : o_h + D].copy(),
            "rho": self.rho,
            "patt": x[o_pa:o_pd].copy(),
            "pdef": x[o_pd:size].copy(),
            "attack": self.attack,
            "defence": self.defence,
        }
        return self

    def predict(self, home, away, leagues=None):
        """Unknown teams get the average strength of the division they're playing in."""
        if leagues is None:
            leagues = [self.divisions[0]] * len(home)
        mu = np.array([self.mu[d] for d in leagues])
        ha = np.array([self.home_adv[d] for d in leagues])
        pa = np.array([self.prior_att[d] for d in leagues])
        pdf = np.array([self.prior_def[d] for d in leagues])
        ah = np.array([self.attack.get(t, np.nan) for t in home])
        dh = np.array([self.defence.get(t, np.nan) for t in home])
        aa = np.array([self.attack.get(t, np.nan) for t in away])
        da = np.array([self.defence.get(t, np.nan) for t in away])
        ah, dh = np.where(np.isnan(ah), pa, ah), np.where(np.isnan(dh), pdf, dh)
        aa, da = np.where(np.isnan(aa), pa, aa), np.where(np.isnan(da), pdf, da)
        return np.exp(mu + ha + ah + da), np.exp(mu + aa + dh)
