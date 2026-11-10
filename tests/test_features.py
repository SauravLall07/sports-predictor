import numpy as np
import pandas as pd
import pytest

from predictor.features import match_features, team_features


def league(n_rounds=8):
    """Three teams playing each other repeatedly; home always scores `round` goals."""
    rows = []
    day = pd.Timestamp("2020-08-01")
    k = 0
    for r in range(n_rounds):
        for h, a in (("A", "B"), ("B", "C"), ("C", "A")):
            rows.append(
                {
                    "match_id": f"m{k}",
                    "league": "E0",
                    "season": 2020 if r < 5 else 2021,
                    "date": day,
                    "home": h,
                    "away": a,
                    "home_goals": r,
                    "away_goals": 0,
                    "home_shots": 10 + r,
                    "away_shots": 5,
                    "home_sot": 4,
                    "away_sot": 2,
                }
            )
            k += 1
            day += pd.Timedelta(days=3)
    return pd.DataFrame(rows)


def test_rolling_form_excludes_current_match():
    df = league()
    tf = team_features(df, window=3).set_index(["match_id", "team"])
    # A's matches: m0 (home, 0 gf), m2 (away, 0 gf), m3 (home, 1 gf), m5 (away, 0), m6 (home, 2)
    # at m6, A's previous three matches are m2, m3, m5 -> gf = (0 + 1 + 0) / 3
    assert tf.loc[("m6", "A"), "gf_3"] == pytest.approx(1 / 3)
    # fewer than 3 previous matches -> missing
    assert np.isnan(tf.loc[("m2", "A"), "gf_3"])


def test_rest_days_and_new_to_league():
    df = league()
    # D appears only in 2021
    extra = df.iloc[[-1]].copy()
    extra["match_id"], extra["home"], extra["season"] = "x", "D", 2021
    extra["date"] = extra["date"] + pd.Timedelta(days=4)
    df = pd.concat([df, extra], ignore_index=True)
    tf = team_features(df, window=3).set_index(["match_id", "team"])
    assert tf.loc[("m3", "A"), "rest_days"] == 3  # m2 -> m3 is 3 days
    assert tf.loc[("x", "D"), "new_to_league"] == 1.0
    assert tf.loc[("m20", "A"), "new_to_league"] == 0.0
    assert np.isnan(tf.loc[("m0", "A"), "new_to_league"])  # first season: unknown


def test_match_features_one_row_per_match():
    df = league()
    f = match_features(df, window=3)
    assert len(f) == len(df) and f["match_id"].is_unique
    assert {"exp_shots_total", "sot_diff", "rest_diff", "h_gf_3", "a_ga_3"} <= set(f.columns)
