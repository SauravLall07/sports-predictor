import numpy as np
import pandas as pd

from predictor.backtest.blend import logit, walk_forward_blend


def test_logit_is_clipped():
    assert np.isfinite(logit([0.0, 1.0])).all()


def test_blend_learns_signal_out_of_sample():
    """y depends on the market price and on one extra feature; the blend should beat the
    market on later seasons, and only ever train on earlier seasons."""
    rng = np.random.default_rng(0)
    n = 24_000
    season = np.repeat(np.arange(2014, 2026), n // 12)
    mkt = rng.uniform(0.35, 0.65, n)
    shots = rng.normal(50, 8, n)
    true = 1 / (1 + np.exp(-(logit(mkt) + 0.04 * (shots - 50))))
    y = (rng.uniform(size=n) < true).astype(float)
    df = pd.DataFrame(
        {
            "season": season,
            "y_over": y,
            "ou_mkt_pre": mkt,
            "p_over": mkt,  # model adds nothing here
            "exp_shots_total": shots,
            "exp_sot_total": rng.normal(17, 3, n),
            "h_new_to_league": 0.0,
            "a_new_to_league": 0.0,
            "h_rest_days": 7.0,
            "a_rest_days": 7.0,
        }
    )
    p = walk_forward_blend(df, "ou", first_test=2016)
    assert p[df["season"] < 2016].isna().all()
    test = df["season"] >= 2016

    def ll(q):
        q = np.clip(q, 1e-6, 1 - 1e-6)
        yy = y[test]
        return -np.mean(yy * np.log(q) + (1 - yy) * np.log(1 - q))

    assert ll(p[test].to_numpy()) < ll(mkt[test]) - 0.01
    coefs = p.attrs["coefs"]
    assert (coefs["exp_shots_total"] > 0).all()
