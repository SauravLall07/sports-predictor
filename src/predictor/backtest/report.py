"""Run the full backtest and write a Markdown report."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from predictor.backtest.run import add_market, evaluate, predict, simulate, summarise_bets
from predictor.config import DATA_DIR, LEAGUES, ROOT

TIERS = {
    "top": ["E0", "SC0", "D1", "I1", "SP1", "F1", "N1", "B1", "P1", "T1", "G1"],
    "second": ["E1", "SC1", "D2", "I2", "SP2", "F2"],
    "lower": ["E2", "E3", "EC", "SC2", "SC3"],
}
TIER_OF = {lg: t for t, lgs in TIERS.items() for lg in lgs}


def _md(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Markdown table; integer columns stay integers (tabulate would format them as floats)."""
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_integer_dtype(df[c]):
            df[c] = df[c].map("{:,}".format)
    return df.to_markdown(floatfmt=floatfmt)


def run(start: str = "2019-07-01", out: Path | None = None) -> Path:
    cache = DATA_DIR / "backtests"
    cache.mkdir(parents=True, exist_ok=True)
    preds = {}
    for name in ("baseline", "dixon_coles"):
        path = cache / f"{name}_{start}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
        else:
            df = predict(name, start=start)
            df.to_parquet(path)
        df = add_market(df)
        df["tier"] = df["league"].map(TIER_OF)
        preds[name] = df

    dc = preds["dixon_coles"]
    lines = [
        f"# Backtest report ({date.today()})",
        "",
        f"Walk-forward from {start}, {len(LEAGUES)} leagues, weekly refits. Accuracy is scored",
        "against margin-free closing prices (Pinnacle, else Betfair Exchange, else market",
        "average). AH accuracy uses half and whole closing lines only (see `add_market`).",
        "Lower log loss is better.",
        "",
        "## Accuracy: model vs closing market",
        "",
    ]
    acc = pd.concat({n: evaluate(d) for n, d in preds.items()})
    acc.index = acc.index.droplevel(1)
    lines += [_md(acc), "", "### Dixon-Coles by tier", "", _md(evaluate(dc, "tier")), ""]
    lines += ["### Dixon-Coles by season", "", _md(evaluate(dc, "season")), ""]
    lines += ["### Dixon-Coles by league", "", _md(evaluate(dc, "league")), ""]

    lines += [
        "## Simulated betting (Dixon-Coles)",
        "",
        "Flat 1-unit bets at PRE-closing prices when model EV > threshold, odds <= 5.",
        "CLV = price taken x margin-free closing probability - 1 (positive = beat the close).",
        "",
    ]
    for book in ("pin", "avg", "max"):
        rows = {}
        for thr in (0.0, 0.03, 0.05, 0.10):
            b = simulate(dc, book=book, threshold=thr)
            rows[f"EV>{thr:.0%}"] = summarise_bets(b).iloc[0]
        tbl = pd.DataFrame(rows).T.astype({"bets": int})
        lines += [f"### Prices: `{book}`", "", _md(tbl, ".3f"), ""]

    b = simulate(dc, book="avg", threshold=0.05)
    b["tier"] = b["league"].map(TIER_OF)
    lines += [
        "### `avg` prices, EV>5%: by market and tier",
        "",
        _md(summarise_bets(b, ["side"]), ".3f"),
        "",
        _md(summarise_bets(b, ["tier"]), ".3f"),
        "",
        _md(summarise_bets(b, ["season"]), ".3f"),
        "",
    ]
    out = out or ROOT / "reports" / "backtest.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    return out
