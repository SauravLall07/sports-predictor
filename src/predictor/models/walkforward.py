"""Walk-forward prediction: refit on everything before each block, predict the block.

Guarantees no look-ahead: a match is only ever predicted by a model fitted on matches
dated strictly before the first day of its block.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import numpy as np
import pandas as pd

from predictor.markets import ah_outcomes, over_prob
from predictor.models.base import GoalModel
from predictor.models.poisson import score_matrix


def walk_forward(
    league_matches: pd.DataFrame,
    make_model: Callable[[], GoalModel],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp | None = None,
    refit_every: str = "7D",
    min_history: int = 200,
    target_leagues: list[str] | None = None,
    markets: bool = True,
) -> pd.DataFrame:
    """Predict every match of one league dated in [start, end).

    Returns one row per match with lam_home, lam_away, rho, p_over (2.5) and, where the
    match has an Asian handicap line, model win/push/loss for the home side at the
    pre-closing (`ah_line`) and closing (`ah_c_line`) lines.
    """
    df = league_matches.copy()
    df["date"] = pd.to_datetime(df["date"])
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else df["date"].max() + pd.Timedelta(days=1)
    target = df[(df["date"] >= start) & (df["date"] < end)]
    if target_leagues is not None:  # history may span several leagues (e.g. a pyramid)
        target = target[target["league"].isin(target_leagues)]
    if target.empty:
        return pd.DataFrame()

    model = make_model()  # one instance so warm starts carry across refits
    rows = []
    edges = pd.date_range(start, end + pd.Timedelta(refit_every), freq=refit_every)
    for lo, hi in pairwise(edges):
        block = target[(target["date"] >= lo) & (target["date"] < hi)]
        if block.empty:
            continue
        history = df[df["date"] < lo]
        if len(history) < min_history:
            continue
        model.fit(history, lo.date())
        args = [block["home"].tolist(), block["away"].tolist()]
        if getattr(model, "needs_league", False):
            args.append(block["league"].tolist())
        lam_h, lam_a = model.predict(*args)
        if not markets:
            rows += [
                {"match_id": mid, "lam_home": lh, "lam_away": la}
                for mid, lh, la in zip(block["match_id"], lam_h, lam_a)
            ]
            continue
        for (_, m), lh, la in zip(block.iterrows(), lam_h, lam_a):
            mat = score_matrix(lh, la, model.rho)
            row = {
                "match_id": m["match_id"],
                "lam_home": lh,
                "lam_away": la,
                "rho": model.rho,
                "p_over": over_prob(mat, 2.5),
            }
            for name, col in (("pre", "ah_line"), ("close", "ah_c_line")):
                line = m.get(col)
                if line is not None and not pd.isna(line):
                    w, p, lo_ = ah_outcomes(mat, float(line))
                    row |= {f"ah_{name}_win": w, f"ah_{name}_push": p, f"ah_{name}_loss": lo_}
            rows.append(row)
    out = pd.DataFrame(rows)
    if not markets:
        return out
    for c in (
        "ah_pre_win",
        "ah_pre_push",
        "ah_pre_loss",
        "ah_close_win",
        "ah_close_push",
        "ah_close_loss",
    ):
        if c not in out:
            out[c] = np.nan
    return out
