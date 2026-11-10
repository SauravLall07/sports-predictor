"""Pre-match features built only from information available before kick-off.

Every rolling statistic is shifted by one match per team, so a match never sees its own
result. Features are computed per league from the canonical `matches` table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ROLL_STATS = {
    "gf": ("home_goals", "away_goals"),
    "ga": ("away_goals", "home_goals"),
    "sf": ("home_shots", "away_shots"),
    "sa": ("away_shots", "home_shots"),
    "stf": ("home_sot", "away_sot"),
    "sta": ("away_sot", "home_sot"),
}


def team_long(df: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match (two rows per match)."""
    parts = []
    for side, other in (("home", "away"), ("away", "home")):
        p = pd.DataFrame(
            {
                "match_id": df["match_id"],
                "league": df["league"],
                "season": df["season"],
                "date": pd.to_datetime(df["date"]),
                "team": df[side],
                "is_home": side == "home",
            }
        )
        for name, (h, a) in ROLL_STATS.items():
            p[name] = df[h if side == "home" else a].astype(float)
        parts.append(p)
    return pd.concat(parts, ignore_index=True).sort_values(["team", "date", "match_id"])


def team_features(df: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    """Per (match_id, team): rolling form over the previous `window` league matches,
    days of rest, and whether the team is new to the league this season."""
    long = team_long(df)
    g = long.groupby(["league", "team"], sort=False)
    out = long[["match_id", "team", "is_home"]].copy()
    for name in ROLL_STATS:
        out[f"{name}_{window}"] = g[name].transform(
            lambda s: s.shift(1).rolling(window, min_periods=3).mean()
        )
    out["rest_days"] = g["date"].diff().dt.days.clip(upper=21)
    seasons = long.groupby(["league", "team"])["season"].apply(set)
    prev = [
        (s - 1) not in seasons.get((lg, t), set())
        for lg, t, s in zip(long["league"], long["team"], long["season"])
    ]
    out["new_to_league"] = np.array(prev, dtype=float)
    first = long.groupby("league")["season"].transform("min")
    out.loc[(long["season"] == first).to_numpy(), "new_to_league"] = np.nan
    return out


def match_features(df: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    """Join home and away team features onto each match (one row per match_id)."""
    tf = team_features(df, window)
    cols = [c for c in tf.columns if c not in ("match_id", "team", "is_home")]
    h = tf[tf["is_home"]].set_index("match_id")[cols].add_prefix("h_")
    a = tf[~tf["is_home"]].set_index("match_id")[cols].add_prefix("a_")
    f = h.join(a, how="inner")
    w = window
    # combined attacking signals for totals and for handicap
    f["exp_shots_total"] = f[f"h_sf_{w}"] + f[f"h_sa_{w}"] + f[f"a_sf_{w}"] + f[f"a_sa_{w}"]
    f["exp_sot_total"] = f[f"h_stf_{w}"] + f[f"h_sta_{w}"] + f[f"a_stf_{w}"] + f[f"a_sta_{w}"]
    f["sot_diff"] = (f[f"h_stf_{w}"] - f[f"h_sta_{w}"]) - (f[f"a_stf_{w}"] - f[f"a_sta_{w}"])
    f["goal_diff_form"] = (f[f"h_gf_{w}"] - f[f"h_ga_{w}"]) - (f[f"a_gf_{w}"] - f[f"a_ga_{w}"])
    f["rest_diff"] = f["h_rest_days"] - f["a_rest_days"]
    return f.reset_index()
