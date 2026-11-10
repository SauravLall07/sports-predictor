"""Run a walk-forward backtest over many leagues and evaluate it against the market.

Pipeline
--------
1. `predict()`  walk-forward model predictions for every league from `start`.
2. `evaluate()` accuracy (log loss, Brier) of model vs margin-free closing prices.
3. `simulate()` flat 1-unit bets at PRE-closing prices whenever the model's expected
   value beats a threshold; profit, ROI and closing line value (CLV).

Closing benchmark: Pinnacle where available, else Betfair Exchange, else market average,
each with the margin removed by the power method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from predictor.backtest.settle import settle_ah, settle_over
from predictor.config import LEAGUES
from predictor.data.db import matches
from predictor.markets import devig
from predictor.models.base import LeagueAverage
from predictor.models.dixon_coles import DixonColes
from predictor.models.walkforward import walk_forward

MODELS = {"dixon_coles": DixonColes, "baseline": LeagueAverage}
BENCH_ORDER = ("pin", "bfe", "avg")


def predict_pyramid(
    sot: bool = False, start: str = "2013-07-01", end: str | None = None, ridge: float = 5.0
) -> pd.DataFrame:
    """Walk-forward predictions from the cross-division model, fitted per country.

    With `sot=True` the model is fitted on shots on target and only expected shots on
    target are returned (columns sot_lam_home / sot_lam_away), for use as features.
    """
    from predictor.models.pyramid import COUNTRIES, PyramidDixonColes

    frames = []
    for lgs in COUNTRIES.values():
        cdf = matches(where="league IN (" + ",".join(f"'{lg}'" for lg in lgs) + ")")
        if sot:
            cdf = cdf.dropna(subset=["home_sot", "away_sot"])

            def make(lgs=lgs):
                return PyramidDixonColes(
                    lgs, ridge=ridge, goal_cols=("home_sot", "away_sot"), use_rho=False
                )
        else:

            def make(lgs=lgs):
                return PyramidDixonColes(lgs, ridge=ridge)

        p = walk_forward(cdf, make, start=start, end=end, min_history=500, markets=not sot)
        if p.empty:
            continue
        if sot:
            frames.append(
                p.rename(columns={"lam_home": "sot_lam_home", "lam_away": "sot_lam_away"})
            )
        else:
            frames.append(cdf.merge(p, on="match_id"))
    return pd.concat(frames, ignore_index=True)


def predict(
    model: str = "dixon_coles",
    leagues: list[str] | None = None,
    start: str = "2019-07-01",
    end: str | None = None,
) -> pd.DataFrame:
    """Walk-forward predictions joined onto the match rows."""
    frames = []
    for lg in leagues or list(LEAGUES):
        df = matches(where=f"league = '{lg}'")
        p = walk_forward(df, MODELS[model], start=start, end=end)
        if not p.empty:
            frames.append(df.merge(p, on="match_id"))
    return pd.concat(frames, ignore_index=True)


def _closing_fair(df: pd.DataFrame, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    """Margin-free probability of side `a` at close, plus which bookmaker supplied it."""
    p = np.full(len(df), np.nan)
    src = np.full(len(df), None, dtype=object)
    for bk in BENCH_ORDER:
        pair = df[[f"{bk}_c_{a}", f"{bk}_c_{b}"]].to_numpy(dtype=float)
        fair = devig(pair)[:, 0]
        take = np.isnan(p) & ~np.isnan(fair)
        p[take] = fair[take]
        src[take] = bk
    return p, src


def add_market(df: pd.DataFrame) -> pd.DataFrame:
    """Add closing fair probabilities, outcomes and model probabilities on the same basis."""
    df = df.copy()
    df["total"] = df["home_goals"] + df["away_goals"]
    df["y_over"] = (df["total"] > 2.5).astype(float)
    df["mkt_over"], df["bench"] = _closing_fair(df, "over", "under")

    # AH at the closing line. Compare like with like: the model's "fair-odds" probability
    # w / (w + l) against the margin-free market price for the home side.
    w, lo = df["ah_close_win"], df["ah_close_loss"]
    df["model_ah"] = w / (w + lo)
    df["mkt_ah"], _ = _closing_fair(df, "ahh", "aha")
    # Score only results where the whole stake is decided (no push, no half win/loss).
    # On half and whole lines P(home covers | decided) is exactly w / (w + l), so the
    # comparison is fair; on quarter lines it isn't, so those are left out of accuracy.
    gd = (df["home_goals"] - df["away_goals"]).to_numpy()
    line = df["ah_c_line"].to_numpy(dtype=float)
    res = np.full(len(df), np.nan)
    ok = ~np.isnan(line) & (((line * 4) % 2) != 1)
    prof = settle_ah(gd[ok], np.zeros(ok.sum(), dtype=int), line[ok], np.full(ok.sum(), 2.0))
    res[ok] = np.where(prof == 1.0, 1.0, np.where(prof == -1.0, 0.0, np.nan))
    df["y_ah"] = res
    return df


def _logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def evaluate(df: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """Log loss and Brier of model vs closing market, on matches where both exist."""

    def one(g: pd.DataFrame) -> pd.Series:
        out = {}
        for mkt, mp, cp, y in (
            ("ou", "p_over", "mkt_over", "y_over"),
            ("ah", "model_ah", "mkt_ah", "y_ah"),
        ):
            s = g[[mp, cp, y]].dropna()
            out[f"{mkt}_n"] = len(s)
            if len(s):
                out[f"{mkt}_ll_model"] = _logloss(s[mp], s[y])
                out[f"{mkt}_ll_market"] = _logloss(s[cp], s[y])
                out[f"{mkt}_brier_model"] = float(((s[mp] - s[y]) ** 2).mean())
                out[f"{mkt}_brier_market"] = float(((s[cp] - s[y]) ** 2).mean())
        return pd.Series(out)

    out = (
        one(df).to_frame("all").T if by is None else df.groupby(by).apply(one, include_groups=False)
    )
    for c in ("ou_n", "ah_n"):
        out[c] = out[c].astype(int)
    return out


def simulate(
    df: pd.DataFrame, book: str = "pin", threshold: float = 0.03, max_odds: float = 5.0
) -> pd.DataFrame:
    """One row per bet placed at `book`'s pre-closing price when EV > threshold.

    Markets: over 2.5, under 2.5, AH home, AH away (at the pre-closing line).
    CLV compares the price taken with the margin-free closing price for the same bet
    (for AH only when the line didn't move): clv = odds_taken * p_close - 1.
    """
    bets = []
    hg, ag = df["home_goals"].to_numpy(), df["away_goals"].to_numpy()

    def add(mask, side, odds, ev, profit, p_close):
        sel = mask & (odds <= max_odds)
        b = df.loc[sel, ["match_id", "league", "season", "date"]].copy()
        b["side"] = side
        b["odds"] = odds[sel]
        b["ev"] = ev[sel]
        b["profit"] = profit[sel]
        b["clv"] = odds[sel] * p_close[sel] - 1
        bets.append(b)

    p_over = df["p_over"].to_numpy()
    mkt_over = df["mkt_over"].to_numpy()
    for side, p, close in (("over", p_over, mkt_over), ("under", 1 - p_over, 1 - mkt_over)):
        odds = df[f"{book}_{side}"].to_numpy(dtype=float)
        ev = p * odds - 1
        prof = settle_over(hg, ag, np.nan_to_num(odds, nan=1.0), over=(side == "over"))
        add(~np.isnan(ev) & (ev > threshold), side, odds, ev, prof, close)

    line = df["ah_line"].to_numpy(dtype=float)
    w, lo = (df[f"ah_pre_{k}"].to_numpy() for k in ("win", "loss"))
    same_line = df["ah_line"].to_numpy(dtype=float) == df["ah_c_line"].to_numpy(dtype=float)
    mkt_ah = df["mkt_ah"].to_numpy()
    for side, win, loss, close in (
        ("ah_home", w, lo, np.where(same_line, mkt_ah, np.nan)),
        ("ah_away", lo, w, np.where(same_line, 1 - mkt_ah, np.nan)),
    ):
        odds = df[f"{book}_{'ahh' if side == 'ah_home' else 'aha'}"].to_numpy(dtype=float)
        ev = win * (odds - 1) - loss
        ok = ~np.isnan(ev) & ~np.isnan(line)
        prof = np.full(len(df), np.nan)
        prof[ok] = settle_ah(hg[ok], ag[ok], line[ok], odds[ok], home=(side == "ah_home"))
        # for AH, CLV uses the fair two-way probability, so pushes are excluded naturally
        add(ok & (ev > threshold), side, odds, ev, prof, close)

    return pd.concat(bets, ignore_index=True)


def summarise_bets(bets: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    def one(g):
        return pd.Series(
            {
                "bets": len(g),
                "profit": g["profit"].sum(),
                "roi": g["profit"].mean(),
                "avg_odds": g["odds"].mean(),
                "clv": g["clv"].mean(),
                "clv_pos_share": (g["clv"].dropna() > 0).mean(),
            }
        )

    out = (
        one(bets).to_frame("all").T
        if by is None
        else bets.groupby(by).apply(one, include_groups=False)
    )
    out["bets"] = out["bets"].astype(int)
    return out
