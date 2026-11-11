"""Price upcoming fixtures: fair odds from the models vs bookmaker odds.

Fixtures and their current odds come from football-data.co.uk's `fixtures.csv`
(updated around Tuesday and Friday). For each fixture we report
* the cross-division Dixon-Coles expected goals,
* the market-anchored blend probability for over 2.5 and for the home side at the
  Asian handicap line, and the fair odds they imply,
* the best and average bookmaker prices, and the expected value at the best price.

Read the "value" flag with the backtest in mind: at Pinnacle prices the blend roughly
broke even, and only the best-available price showed a small profit (reports/blend.md).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import requests

from predictor.backtest.blend import build_frame, fit_final, logit, predict_blend
from predictor.backtest.run import add_market, predict_pyramid
from predictor.config import DATA_DIR, LEAGUES, RAW_DIR, seasons
from predictor.data.clean import clean, read_raw
from predictor.data.db import matches
from predictor.features import match_features
from predictor.markets import ah_outcomes, devig, over_prob
from predictor.models.poisson import score_matrix
from predictor.models.pyramid import COUNTRIES, PyramidDixonColes

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
PREDS_CACHE = DATA_DIR / "backtests" / "pyramid_2013-07-01.parquet"


def load_fixtures(today: date, download: bool = True) -> pd.DataFrame:
    path = RAW_DIR / "fixtures.csv"
    if download:
        resp = requests.get(FIXTURES_URL, timeout=30)
        resp.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(resp.content)
    raw = read_raw(path)
    season = max(seasons())
    frames = [
        clean(raw[raw["Div"] == lg], lg, season, played_only=False)
        for lg in raw["Div"].unique()
        if lg in LEAGUES
    ]
    if not frames:
        return pd.DataFrame()
    fx = pd.concat(frames, ignore_index=True)
    fx = fx[pd.to_datetime(fx["date"]) >= pd.Timestamp(today)]
    fx = fx[fx["home_goals"].isna()]
    return fx.reset_index(drop=True)


def _train_blend():
    if PREDS_CACHE.exists():
        preds = pd.read_parquet(PREDS_CACHE)
    else:
        PREDS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        preds = predict_pyramid()
        preds.to_parquet(PREDS_CACHE)
    hist = build_frame(add_market(preds))
    return fit_final(hist, "ou"), fit_final(hist, "ah")


def price(fx: pd.DataFrame, today: date) -> pd.DataFrame:
    """Model and blend prices for each fixture."""
    if fx.empty:
        return fx
    # only matches before `today`, so a past date gives an honest replay
    hist = matches(where=f"date < DATE '{today.isoformat()}'")
    fx = fx[~fx["match_id"].isin(hist["match_id"])].drop_duplicates("match_id")
    rows = []
    for lgs in COUNTRIES.values():
        f = fx[fx["league"].isin(lgs)]
        if f.empty:
            continue
        h = hist[hist["league"].isin(lgs)]
        model = PyramidDixonColes(lgs, ridge=5.0).fit(h, today)
        lh, la = model.predict(f["home"].tolist(), f["away"].tolist(), f["league"].tolist())
        for (_, m), a, b in zip(f.iterrows(), lh, la):
            mat = score_matrix(a, b, model.rho)
            r = {"match_id": m["match_id"], "lam_home": a, "lam_away": b, "p_over": over_prob(mat)}
            if not pd.isna(m["ah_line"]):
                w, p, lo = ah_outcomes(mat, float(m["ah_line"]))
                r |= {"ah_pre_win": w, "ah_pre_push": p, "ah_pre_loss": lo}
            rows.append(r)
    out = fx.merge(pd.DataFrame(rows), on="match_id", how="inner")
    for c in ("ah_pre_win", "ah_pre_push", "ah_pre_loss"):
        if c not in out:
            out[c] = np.nan

    # features need the fixture appended to each league's history
    feats = []
    for lg in out["league"].unique():
        both = pd.concat([hist[hist["league"] == lg], fx[fx["league"] == lg]], ignore_index=True)
        feats.append(match_features(both))
    out = out.merge(pd.concat(feats), on="match_id", how="left")
    out["ou_mkt_pre"] = devig(out[["avg_over", "avg_under"]].to_numpy(float))[:, 0]
    out["ah_mkt_pre"] = devig(out[["avg_ahh", "avg_aha"]].to_numpy(float))[:, 0]
    out["ah_model_pre"] = out["ah_pre_win"] / (out["ah_pre_win"] + out["ah_pre_loss"])

    (ou_clf, _), (ah_clf, _) = _train_blend()
    out["p_over_blend"] = predict_blend(ou_clf, out, "ou")
    out["p_ah_home_blend"] = predict_blend(ah_clf, out, "ah")
    return out


def table(priced: pd.DataFrame, threshold: float = 0.02) -> pd.DataFrame:
    """Readable summary with fair odds, best prices and value flags."""
    p = priced
    t = pd.DataFrame(
        {
            "match_id": p["match_id"],
            "date": p["date"],
            "kickoff": p["kickoff"],
            "league": p["league"],
            "match": p["home"] + " v " + p["away"],
            "xg_home": p["lam_home"].round(2),
            "xg_away": p["lam_away"].round(2),
            "p_over": p["p_over_blend"].round(3),
            "fair_over": (1 / p["p_over_blend"]).round(2),
            "best_over": p["max_over"],
            "fair_under": (1 / (1 - p["p_over_blend"])).round(2),
            "best_under": p["max_under"],
            "ah_line": p["ah_line"],
            "p_ah_home": p["p_ah_home_blend"].round(3),
            "fair_ah_home": (1 / p["p_ah_home_blend"]).round(2),
            "best_ah_home": p["max_ahh"],
            "fair_ah_away": (1 / (1 - p["p_ah_home_blend"])).round(2),
            "best_ah_away": p["max_aha"],
        }
    )
    ev = {
        "over": p["p_over_blend"] * p["max_over"] - 1,
        "under": (1 - p["p_over_blend"]) * p["max_under"] - 1,
        "AH home": p["p_ah_home_blend"] * p["max_ahh"] - 1,
        "AH away": (1 - p["p_ah_home_blend"]) * p["max_aha"] - 1,
    }
    evs = pd.DataFrame(ev)
    t["best_ev"] = evs.max(axis=1).round(3)
    best = evs.fillna(-np.inf).idxmax(axis=1)
    t["value_bet"] = np.where(t["best_ev"] > threshold, best, "")
    return t.sort_values(["date", "kickoff", "league"]).reset_index(drop=True)


def run(today: date | None = None, download: bool = True) -> pd.DataFrame:
    today = today or date.today()
    fx = load_fixtures(today, download)
    if fx.empty:
        return pd.DataFrame()
    t = table(price(fx, today))
    out = DATA_DIR / "upcoming.csv"
    t.to_csv(out, index=False)
    return t


__all__ = ["load_fixtures", "logit", "price", "run", "table"]
