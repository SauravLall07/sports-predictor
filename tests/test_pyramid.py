import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from predictor.models.pyramid import PyramidDixonColes


def two_divisions(seed=0, seasons=4):
    """Top division (T*) is stronger than the second (S*); each season the best S team
    swaps with the worst T team. 'S0' is very strong and gets promoted in the last season."""
    rng = np.random.default_rng(seed)
    strength = {f"T{k}": 0.3 - 0.05 * k for k in range(6)} | {
        f"S{k}": -0.1 - 0.05 * k for k in range(6)
    }
    strength["S0"] = 0.35
    top = [f"T{k}" for k in range(6)]
    sec = [f"S{k}" for k in range(6)]
    rows, day, k = [], pd.Timestamp("2018-08-01"), 0
    for s in range(seasons):
        if s == seasons - 1:  # S0 promoted, T5 relegated
            top = [t for t in top if t != "T5"] + ["S0"]
            sec = [t for t in sec if t != "S0"] + ["T5"]
        for div, teams in (("D1", top), ("D2", sec)):
            for h in teams:
                for a in teams:
                    if h == a:
                        continue
                    lh = np.exp(0.15 + 0.25 + strength[h] - strength[a] * 0.8)
                    la = np.exp(0.15 + strength[a] - strength[h] * 0.8)
                    rows.append(
                        {
                            "match_id": f"m{k}",
                            "league": div,
                            "season": 2018 + s,
                            "date": day,
                            "home": h,
                            "away": a,
                            "home_goals": rng.poisson(lh),
                            "away_goals": rng.poisson(la),
                        }
                    )
                    k += 1
                    day += pd.Timedelta(hours=6)
    return pd.DataFrame(rows)


def test_gradient_matches_numeric():
    df = two_divisions(seasons=2)
    m = PyramidDixonColes(["D1", "D2"], xi=0.001, window_days=10_000, ridge=2.0)
    m.fit(df, df["date"].max())
    f = m._nll
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, len(m._prev["attack"]) * 2 + 2 * 2 + 1 + 2)
    x[4] = 0.05  # rho
    err = check_grad(lambda v: f(v)[0], lambda v: f(v)[1], x)
    assert err < 1e-3 * np.linalg.norm(f(x)[1]) + 1e-4


def test_promoted_team_keeps_its_rating():
    df = two_divisions(seasons=4)
    cutoff = df[df["season"] == 2021]["date"].min()  # start of S0's first top-flight season
    hist = df[df["date"] < cutoff]
    m = PyramidDixonColes(["D1", "D2"], ridge=2.0, window_days=10_000).fit(hist, cutoff.date())
    assert m.converged
    # second division is weaker on the shared scale
    assert m.prior_att["D2"] < 0
    # S0 (strong, never played in D1 yet) is rated above an average top-flight side
    lh, la = m.predict(["S0"], ["T2"], ["D1"])
    lh2, la2 = m.predict(["T2"], ["S0"], ["D1"])
    assert lh[0] - la[0] > 0 and la2[0] > lh2[0] - 0.4


def test_unknown_team_gets_division_average():
    df = two_divisions(seasons=2)
    m = PyramidDixonColes(["D1", "D2"]).fit(df, df["date"].max())
    lh, _ = m.predict(["Newcomer"], ["Newcomer"], ["D2"])
    expect = np.exp(m.mu["D2"] + m.home_adv["D2"] + m.prior_att["D2"] + m.prior_def["D2"])
    assert lh[0] == pytest.approx(expect)
