import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from predictor.models.base import LeagueAverage
from predictor.models.dixon_coles import DixonColes
from predictor.models.walkforward import walk_forward


def simulate_league(n_teams=12, seasons=3, seed=0, home_adv=0.3, mu=0.1):
    """Double round robin each season with known attack/defence strengths."""
    rng = np.random.default_rng(seed)
    teams = [f"T{k:02d}" for k in range(n_teams)]
    att = rng.normal(0, 0.3, n_teams)
    dfn = rng.normal(0, 0.3, n_teams)
    att -= att.mean()
    dfn -= dfn.mean()
    rows = []
    day = pd.Timestamp("2020-08-01")
    for _ in range(seasons):
        for h in range(n_teams):
            for a in range(n_teams):
                if h == a:
                    continue
                lh = np.exp(mu + home_adv + att[h] + dfn[a])
                la = np.exp(mu + att[a] + dfn[h])
                rows.append(
                    {
                        "match_id": f"{day.date()}_{h}_{a}",
                        "date": day,
                        "home": teams[h],
                        "away": teams[a],
                        "home_goals": rng.poisson(lh),
                        "away_goals": rng.poisson(la),
                        "ah_line": -0.5,
                        "ah_c_line": np.nan,
                    }
                )
                day += pd.Timedelta(hours=8)
    return pd.DataFrame(rows), dict(zip(teams, att)), dict(zip(teams, dfn))


def test_dixon_coles_recovers_known_strengths():
    df, att, dfn = simulate_league(n_teams=12, seasons=6)
    model = DixonColes(xi=0.0, window_days=10_000, ridge=0.1).fit(df, df["date"].max())
    assert model.converged
    assert model.home_adv == pytest.approx(0.3, abs=0.08)
    est = pd.Series(model.attack)
    truth = pd.Series(att)
    assert np.corrcoef(est[truth.index], truth)[0, 1] > 0.9
    est_d = pd.Series(model.defence)
    assert np.corrcoef(est_d[truth.index], pd.Series(dfn))[0, 1] > 0.9


def test_dixon_coles_gradient_matches_numeric():
    df, _, _ = simulate_league(n_teams=6, seasons=1, seed=3)
    model = DixonColes(xi=0.001, window_days=10_000)
    captured = {}

    import scipy.optimize as so

    real = so.minimize

    def spy(fun, x0, **kw):
        captured["fun"] = fun
        captured["x0"] = x0
        return real(fun, x0, **kw)

    import predictor.models.dixon_coles as dc

    dc.minimize = spy
    try:
        model.fit(df, df["date"].max())
    finally:
        dc.minimize = real
    fun = captured["fun"]
    rng = np.random.default_rng(1)
    x = captured["x0"] + rng.normal(0, 0.1, len(captured["x0"]))
    x[2] = 0.05
    err = check_grad(lambda v: fun(v)[0], lambda v: fun(v)[1], x)
    assert err < 1e-3 * np.linalg.norm(fun(x)[1]) + 1e-4


def test_unknown_team_gets_average():
    df, _, _ = simulate_league(n_teams=6, seasons=1)
    model = DixonColes().fit(df, df["date"].max())
    lh, la = model.predict(["Newcomer"], ["Newcomer"])
    assert lh[0] == pytest.approx(np.exp(model.mu + model.home_adv))
    assert la[0] == pytest.approx(np.exp(model.mu))


def test_league_average_baseline():
    df, _, _ = simulate_league(n_teams=6, seasons=2)
    m = LeagueAverage(xi=0.0, window_days=10_000).fit(df, df["date"].max())
    assert m.lam_h == pytest.approx(df["home_goals"].mean())
    lh, _ = m.predict(["a", "b"], ["c", "d"])
    assert len(lh) == 2 and (lh == m.lam_h).all()


def test_walk_forward_has_no_lookahead():
    df, _, _ = simulate_league(n_teams=8, seasons=3)
    fitted_on = []

    class Spy(LeagueAverage):
        def fit(self, history, as_of):
            fitted_on.append((pd.to_datetime(history["date"]).max(), pd.Timestamp(as_of)))
            return super().fit(history, as_of)

    start = df["date"].iloc[len(df) // 2]
    preds = walk_forward(df, Spy, start=start, min_history=50)
    assert len(preds) == (df["date"] >= start.normalize()).sum()
    assert all(last < as_of for last, as_of in fitted_on)
    assert preds["p_over"].between(0, 1).all()
    assert preds["ah_pre_win"].notna().all() and preds["ah_close_win"].isna().all()
