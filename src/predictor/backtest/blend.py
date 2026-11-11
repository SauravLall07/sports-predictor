"""Market-anchored model: start from the pre-closing market price and learn corrections.

For each market (over 2.5 and Asian handicap at the pre-closing line) a logistic
regression predicts the outcome from
    logit(margin-free pre-closing market probability)
    logit(Dixon-Coles probability) - logit(market)       (where the model disagrees)
    team form, rest days and promoted-team flags          (see predictor.features)
It is trained walk-forward by season: season s is predicted by a fit on seasons < s.

The honest test is whether the blend moves TOWARDS the closing price (positive CLV)
and beats it on log loss; beating the pre-closing price alone is not enough.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predictor.backtest.settle import settle_ah, settle_over
from predictor.config import LEAGUES
from predictor.data.db import matches
from predictor.features import match_features
from predictor.markets import devig

EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


OU_FEATURES = [
    "mkt_logit",
    "model_edge",
    "exp_shots_total",
    "exp_sot_total",
    "h_new_to_league",
    "a_new_to_league",
    "h_rest_days",
    "a_rest_days",
]
AH_FEATURES = [
    "mkt_logit",
    "model_edge",
    "sot_diff",
    "goal_diff_form",
    "h_new_to_league",
    "a_new_to_league",
    "rest_diff",
    "ah_line",
]


def build_frame(
    preds: pd.DataFrame, book: str = "avg", sot: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Add features, pre-closing market probabilities and targets to walk-forward preds.

    `sot` (optional): expected shots on target per match from the shots-on-target model,
    columns match_id, sot_lam_home, sot_lam_away.
    """
    if sot is not None:
        preds = preds.merge(sot, on="match_id", how="left")
        preds["sot_total_model"] = preds["sot_lam_home"] + preds["sot_lam_away"]
        preds["sot_diff_model"] = preds["sot_lam_home"] - preds["sot_lam_away"]
    feats = []
    for lg in preds["league"].unique():
        feats.append(match_features(matches(where=f"league = '{lg}'")))
    df = preds.merge(pd.concat(feats), on="match_id", how="left")
    df["y_over"] = ((df["home_goals"] + df["away_goals"]) > 2.5).astype(float)

    df["ou_mkt_pre"] = devig(df[[f"{book}_over", f"{book}_under"]].to_numpy(float))[:, 0]
    df["ah_mkt_pre"] = devig(df[[f"{book}_ahh", f"{book}_aha"]].to_numpy(float))[:, 0]
    w, lo = df["ah_pre_win"], df["ah_pre_loss"]
    df["ah_model_pre"] = w / (w + lo)

    # AH outcome at the PRE-closing line, decided stakes on half/whole lines only
    line = df["ah_line"].to_numpy(float)
    gd = (df["home_goals"] - df["away_goals"]).to_numpy()
    y = np.full(len(df), np.nan)
    ok = ~np.isnan(line) & (((line * 4) % 2) != 1)
    prof = settle_ah(gd[ok], np.zeros(ok.sum(), dtype=int), line[ok], np.full(ok.sum(), 2.0))
    y[ok] = np.where(prof == 1.0, 1.0, np.where(prof == -1.0, 0.0, np.nan))
    df["y_ah_pre"] = y
    return df


def _design(df: pd.DataFrame, market: str) -> tuple[pd.DataFrame, list[str]]:
    d = pd.DataFrame(index=df.index)
    if market == "ou":
        d["mkt_logit"] = logit(df["ou_mkt_pre"])
        d["model_edge"] = logit(df["p_over"]) - d["mkt_logit"]
        cols = OU_FEATURES
    else:
        d["mkt_logit"] = logit(df["ah_mkt_pre"])
        d["model_edge"] = logit(df["ah_model_pre"]) - d["mkt_logit"]
        cols = AH_FEATURES
    extra = {"ou": "sot_total_model", "ah": "sot_diff_model"}[market]
    if extra in df:
        cols = [*cols, extra]
    for c in cols:
        if c not in d:
            d[c] = df[c]
    return d[cols], cols


def walk_forward_blend(
    df: pd.DataFrame, market: str, first_test: int = 2016, C: float = 1.0
) -> pd.Series:
    """Out-of-sample blended probability for every match in seasons >= first_test."""
    X, cols = _design(df, market)
    y = df["y_over"] if market == "ou" else df["y_ah_pre"]
    usable = X.notna().all(axis=1)
    out = pd.Series(np.nan, index=df.index)
    coefs = {}
    for s in sorted(df["season"].unique()):
        if s < first_test:
            continue
        train = usable & y.notna() & (df["season"] < s)
        test = usable & (df["season"] == s)
        if train.sum() < 2000 or test.sum() == 0:
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
        clf.fit(X[train], y[train])
        out[test] = clf.predict_proba(X[test])[:, 1]
        coefs[s] = dict(zip(cols, clf[-1].coef_[0]))
    out.attrs["coefs"] = pd.DataFrame(coefs).T
    return out


def fit_final(df: pd.DataFrame, market: str, C: float = 1.0):
    """Fit the blend on every labelled row (for predicting matches not yet played)."""
    X, cols = _design(df, market)
    y = df["y_over"] if market == "ou" else df["y_ah_pre"]
    ok = X.notna().all(axis=1) & y.notna()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
    clf.fit(X[ok], y[ok])
    return clf, cols


def predict_blend(clf, df: pd.DataFrame, market: str) -> pd.Series:
    X, _ = _design(df, market)
    out = pd.Series(np.nan, index=df.index)
    ok = X.notna().all(axis=1)
    if ok.any():
        out[ok] = clf.predict_proba(X[ok])[:, 1]
    return out


def _logloss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def compare(df: pd.DataFrame, p_col: str, pre_col: str, close_col: str, y_col: str):
    s = df[[p_col, pre_col, close_col, y_col]].dropna()
    return {
        "n": len(s),
        "ll_blend": _logloss(s[p_col], s[y_col]),
        "ll_pre_market": _logloss(s[pre_col], s[y_col]),
        "ll_close_market": _logloss(s[close_col], s[y_col]),
    }


BOOKS = {"pin": "Pinnacle", "b365": "Bet365", "bfe": "Betfair Exchange"}
EXCHANGE_COMMISSION = 0.02
_PRICE_SIDES = ("over", "under", "ahh", "aha")


def net_odds(odds, book: str):
    """Odds after exchange commission on winnings (bookmaker odds unchanged)."""
    return 1 + (odds - 1) * (1 - EXCHANGE_COMMISSION) if book == "bfe" else odds


def add_book_prices(df: pd.DataFrame, books=tuple(BOOKS), prefix: str = "real") -> pd.DataFrame:
    """Add `{prefix}_{side}` columns: the best price among `books` you can actually bet
    with (Betfair net of commission). The market-wide `max_*` columns include outliers
    and errors from bookmakers most people cannot use, so bets are priced on these."""
    out = df.copy()
    for side in _PRICE_SIDES:
        cols = [net_odds(out[f"{b}_{side}"], b) for b in books if f"{b}_{side}" in out]
        out[f"{prefix}_{side}"] = pd.concat(cols, axis=1).max(axis=1) if cols else np.nan
    return out


def bets(
    df: pd.DataFrame, book: str, threshold: float, market_edge: float | None = None
) -> pd.DataFrame:
    """Flat bets at `book` pre-closing prices where blended EV > threshold (odds <= 5).

    With `market_edge`, the price must also beat the de-vigged pre-closing market average
    by that much (the bet-slip rule)."""
    hg, ag = df["home_goals"].to_numpy(), df["away_goals"].to_numpy()
    rows = []

    def add(mask, side, odds, ev, profit, close):
        sel = mask & (odds <= 5.0)
        b = df.loc[sel, ["match_id", "league", "season"]].copy()
        b["side"], b["odds"], b["ev"] = side, odds[sel], ev[sel]
        b["profit"], b["clv"] = profit[sel], odds[sel] * close[sel] - 1
        rows.append(b)

    def market_ok(q_mkt, odds):
        if market_edge is None:
            return np.ones(len(odds), bool)
        with np.errstate(invalid="ignore"):
            return np.nan_to_num(q_mkt * odds - 1, nan=-1.0) > market_edge

    p = df["p_blend_ou"].to_numpy()
    close = df["mkt_over"].to_numpy()
    m = df["ou_mkt_pre"].to_numpy(float)
    for side, q, c, qm in (("over", p, close, m), ("under", 1 - p, 1 - close, 1 - m)):
        odds = df[f"{book}_{side}"].to_numpy(float)
        ev = q * odds - 1
        prof = settle_over(hg, ag, np.nan_to_num(odds, nan=1.0), over=side == "over")
        add(~np.isnan(ev) & (ev > threshold) & market_ok(qm, odds), side, odds, ev, prof, c)

    q = df["p_blend_ah"].to_numpy()
    line = df["ah_line"].to_numpy(float)
    same = line == df["ah_c_line"].to_numpy(float)
    close = np.where(same, df["mkt_ah"].to_numpy(), np.nan)
    m = df["ah_mkt_pre"].to_numpy(float)
    for side, qq, c, col, qm in (
        ("ah_home", q, close, "ahh", m),
        ("ah_away", 1 - q, 1 - close, "aha", 1 - m),
    ):
        odds = df[f"{book}_{col}"].to_numpy(float)
        ev = qq * odds - 1  # fair-odds basis; pushes scale EV but not its sign
        ok = ~np.isnan(ev) & ~np.isnan(line)
        prof = np.full(len(df), np.nan)
        prof[ok] = settle_ah(hg[ok], ag[ok], line[ok], odds[ok], home=side == "ah_home")
        add(ok & (ev > threshold) & market_ok(qm, odds), side, odds, ev, prof, c)
    return pd.concat(rows, ignore_index=True)


def run(preds: pd.DataFrame, sot: pd.DataFrame | None = None) -> dict:
    """Full blend backtest. `preds` = backtest.run.add_market(predict(...)) from 2013."""
    df = build_frame(preds, sot=sot)
    ou = walk_forward_blend(df, "ou")
    ah = walk_forward_blend(df, "ah")
    df["p_blend_ou"], df["p_blend_ah"] = ou, ah
    ou_coefs, ah_coefs = ou.attrs.get("coefs"), ah.attrs.get("coefs")
    return {"frame": df, "ou_coefs": ou_coefs, "ah_coefs": ah_coefs, "leagues": list(LEAGUES)}


def report(start: str = "2013-07-01", eval_from: int = 2019) -> str:
    """Run the blend backtest (predictions cached in data/backtests) and return Markdown."""
    from datetime import date

    from predictor.backtest.report import TIER_OF, _md
    from predictor.backtest.run import add_market, predict, summarise_bets
    from predictor.config import DATA_DIR

    path = DATA_DIR / "backtests" / f"dixon_coles_{start}.parquet"
    if path.exists():
        preds = pd.read_parquet(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        preds = predict("dixon_coles", start=start)
        preds.to_parquet(path)
    r = run(add_market(preds))
    t = r["frame"][r["frame"]["season"] >= eval_from].copy()
    same = t[t["ah_line"] == t["ah_c_line"]]
    acc = pd.DataFrame(
        {
            "O/U 2.5 (blend)": compare(t, "p_blend_ou", "ou_mkt_pre", "mkt_over", "y_over"),
            "O/U 2.5 (Dixon-Coles)": compare(t, "p_over", "ou_mkt_pre", "mkt_over", "y_over"),
            "AH (blend)": compare(same, "p_blend_ah", "ah_mkt_pre", "mkt_ah", "y_ah_pre"),
            "AH (Dixon-Coles)": compare(same, "ah_model_pre", "ah_mkt_pre", "mkt_ah", "y_ah_pre"),
        }
    ).T.astype({"n": int})

    # control: no model at all, the margin-free pre-closing average price is the forecast
    ctrl = t.copy()
    ctrl["p_blend_ou"], ctrl["p_blend_ah"] = ctrl["ou_mkt_pre"], ctrl["ah_mkt_pre"]
    rows = {}
    for book in ("pin", "avg", "max"):
        for thr in (0.0, 0.02, 0.05):
            rows[f"blend @ {book}, EV>{thr:.0%}"] = summarise_bets(bets(t, book, thr)).iloc[0]
    for thr in (0.02, 0.05):
        rows[f"no model @ max, EV>{thr:.0%}"] = summarise_bets(bets(ctrl, "max", thr)).iloc[0]
    betting = pd.DataFrame(rows).T.astype({"bets": int})

    b = bets(t, "max", 0.02)
    b["tier"] = b["league"].map(TIER_OF)
    c = bets(ctrl, "max", 0.02)

    season = f"{eval_from}/{(eval_from + 1) % 100:02d}"
    lines = [
        f"# Market-anchored blend ({date.today()})",
        "",
        "Logistic regression on the margin-free pre-closing average price plus Dixon-Coles and",
        f"form features, trained walk-forward by season from {start[:4]}; scored on {season}",
        "onward. AH rows use matches whose line didn't move.",
        "",
        "## Accuracy (log loss, lower is better)",
        "",
        _md(acc),
        "",
        "## Simulated betting at pre-closing prices",
        "",
        "`no model` is a control: bet whenever the best available price beats the",
        "margin-free average price, with no model at all.",
        "",
        _md(betting, ".3f"),
        "",
        "### Blend @ max, EV>2%: by season, tier and market",
        "",
        _md(summarise_bets(b, "season"), ".3f"),
        "",
        _md(summarise_bets(b, "tier"), ".3f"),
        "",
        _md(summarise_bets(b, "side"), ".3f"),
        "",
        "### Control @ max, EV>2%: by season",
        "",
        _md(summarise_bets(c, "season"), ".3f"),
        "",
        "## Coefficients (standardised, latest season fit)",
        "",
        _md(pd.DataFrame({"O/U": r["ou_coefs"].iloc[-1], "AH": r["ah_coefs"].iloc[-1]}), ".3f"),
        "",
    ]
    return "\n".join(lines)
