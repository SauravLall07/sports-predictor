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

import math
from datetime import date

import numpy as np
import pandas as pd
import requests

from predictor.backtest.blend import (
    BOOKS,
    build_frame,
    fit_final,
    logit,
    net_odds,
    predict_blend,
)
from predictor.backtest.run import add_market, predict_pyramid
from predictor.backtest.settle import settle_ah, settle_over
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
    out = out.merge(pd.concat(feats), on="match_id", how="left").copy()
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


# --------------------------------------------------------------------------- bet slip
# Rule chosen from the 2019/20+ backtest (scratch comparison of model-only, market-only
# and combined rules): bet only when the best price beats BOTH the blend's fair odds and
# the margin-free market-average odds by 2%. That gave +8.4% ROI and +4.9% CLV over 1,213
# bets, versus +2.4% for the model alone and +5.3% for the market rule alone, but the
# last two seasons were negative on small samples.
SLIP_RULE = {"model_edge": 0.02, "market_edge": 0.02}

# side, blend prob, market prob, price-column suffix
_SIDES = [
    ("over", lambda r: r["p_over_blend"], lambda r: r["ou_mkt_pre"], "over"),
    ("under", lambda r: 1 - r["p_over_blend"], lambda r: 1 - r["ou_mkt_pre"], "under"),
    ("ah_home", lambda r: r["p_ah_home_blend"], lambda r: r["ah_mkt_pre"], "ahh"),
    ("ah_away", lambda r: 1 - r["p_ah_home_blend"], lambda r: 1 - r["ah_mkt_pre"], "aha"),
]


def _label(side: str, r) -> str:
    if side == "over":
        return "Over 2.5 goals"
    if side == "under":
        return "Under 2.5 goals"
    line = float(r["ah_line"])
    if side == "ah_home":
        return f"{r['home']} {line:+.2f} (Asian handicap)"
    return f"{r['away']} {-line:+.2f} (Asian handicap)"


def kelly_stake(p: float, odds: float, bankroll: float, fraction: float, cap: float) -> float:
    """Fractional Kelly stake, capped at `cap` of the bankroll; 0 if there is no edge."""
    if odds <= 1 or not np.isfinite(p):
        return 0.0
    f = (p * odds - 1) / (odds - 1)
    return round(max(0.0, min(f * fraction, cap)) * bankroll, 2)


def bet_slip(
    priced: pd.DataFrame,
    bankroll: float = 1000.0,
    kelly_fraction: float = 0.25,
    cap: float = 0.02,
    model_edge: float = SLIP_RULE["model_edge"],
    market_edge: float = SLIP_RULE["market_edge"],
    watch_within: float = 0.02,
    books: tuple[str, ...] = tuple(BOOKS),
) -> pd.DataFrame:
    """Concrete bets: what to back, the minimum odds worth taking, which bookmaker has the
    price, and the stake. At most one bet per market (O/U, Asian handicap) per match.

    Prices come only from `books` (Pinnacle, Bet365, Betfair Exchange net of commission),
    never from the market-wide maximum, which includes outliers most people cannot get.
    `status` is "Bet" when the price clears both edges, or "Watch" when the model already
    sees value but the price is up to `watch_within` short: take it only if you can find
    the minimum odds elsewhere."""
    rows = []
    for _, r in priced.iterrows():
        for market in (_SIDES[:2], _SIDES[2:]):
            best = None
            for side, pm, pk, suffix in market:
                p_model, p_mkt = pm(r), pk(r)
                offers = {
                    BOOKS[b]: float(net_odds(r[f"{b}_{suffix}"], b))
                    for b in books
                    if f"{b}_{suffix}" in r and not pd.isna(r[f"{b}_{suffix}"])
                }
                if not offers or pd.isna(p_model) or pd.isna(p_mkt):
                    continue
                if side.startswith("ah") and pd.isna(r["ah_line"]):
                    continue
                where, price = max(offers.items(), key=lambda kv: kv[1])
                price = math.floor(price * 100 + 1e-9) / 100  # as quoted, after commission
                # lowest odds at which both edges clear their thresholds, rounded up
                min_odds = max((1 + model_edge) / p_model, (1 + market_edge) / p_mkt)
                min_odds = math.ceil(min_odds * 100 - 1e-9) / 100
                gap = price / min_odds
                ok = gap >= 1
                watch = gap >= 1 - watch_within and p_model * price - 1 >= model_edge
                if not (ok or watch) or (best is not None and gap <= best["_gap"]):
                    continue
                best = {
                    "_gap": gap,
                    "status": "Bet" if ok else "Watch",
                    "match_id": r["match_id"],
                    "date": r["date"],
                    "kickoff": r.get("kickoff"),
                    "league": r["league"],
                    "match": f"{r['home']} v {r['away']}",
                    "side": side,
                    "ah_line": r["ah_line"],
                    "bet": _label(side, r),
                    "min_odds": min_odds,
                    "best_price": price,
                    "where": where,
                    "model_prob": round(float(p_model), 3),
                    "market_prob": round(float(p_mkt), 3),
                    "model_ev": round(float(p_model * price - 1), 3),
                    "stake": kelly_stake(p_model, price, bankroll, kelly_fraction, cap)
                    if ok
                    else 0.0,
                }
            if best is not None:
                best.pop("_gap")
                rows.append(best)
    out = pd.DataFrame(rows, columns=SLIP_COLUMNS)
    return out.sort_values(["status", "date", "kickoff", "league"]).reset_index(drop=True)


SLIP_COLUMNS = [
    "status",
    "match_id",
    "date",
    "kickoff",
    "league",
    "match",
    "side",
    "ah_line",
    "bet",
    "min_odds",
    "best_price",
    "where",
    "model_prob",
    "market_prob",
    "model_ev",
    "stake",
]
BET_LOG = DATA_DIR / "bet_log.csv"


def log_slip(slip: pd.DataFrame, path=BET_LOG, logged: date | None = None) -> int:
    """Append a slip's bets (not the watch list) to the paper-trading log. Returns how
    many new rows were added. Re-running for the same round adds nothing."""
    new = slip[slip["status"] == "Bet"].assign(logged=(logged or date.today()).isoformat())
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=new.columns)
    key = ["match_id", "side"]
    seen = set(map(tuple, old[key].astype(str).to_numpy()))
    add = new[[tuple(k) not in seen for k in new[key].astype(str).to_numpy()]]
    if add.empty:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([old, add], ignore_index=True).to_csv(path, index=False)
    return len(add)


def settle_log(path=BET_LOG, results: pd.DataFrame | None = None) -> pd.DataFrame:
    """The paper-trading log with results filled in from the matches table: `profit` per
    unit staked at `best_price` (NaN until the match is played) and `pnl` in money."""
    if not path.exists():
        return pd.DataFrame(columns=[*SLIP_COLUMNS, "logged", "score", "profit", "pnl"])
    log = pd.read_csv(path)
    if results is None:
        ids = ", ".join(f"'{m}'" for m in log["match_id"].str.replace("'", "''")) or "''"
        results = matches(where=f"match_id IN ({ids})")
    res = results.set_index("match_id")[["home_goals", "away_goals"]]
    log = log.join(res, on="match_id")
    profit = np.full(len(log), np.nan)
    for i, r in enumerate(log.itertuples()):
        if pd.isna(r.home_goals):
            continue
        hg, ag = [r.home_goals], [r.away_goals]
        if r.side in ("over", "under"):
            profit[i] = settle_over(hg, ag, [r.best_price], over=r.side == "over")[0]
        else:
            profit[i] = settle_ah(hg, ag, [r.ah_line], [r.best_price], home=r.side == "ah_home")[0]
    log["score"] = [
        "" if pd.isna(h) else f"{int(h)}-{int(a)}"
        for h, a in zip(log["home_goals"], log["away_goals"])
    ]
    log["profit"] = profit
    log["pnl"] = np.where(log["status"] == "Bet", profit * log["stake"], np.nan)
    return log.drop(columns=["home_goals", "away_goals"])
