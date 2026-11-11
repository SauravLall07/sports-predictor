import numpy as np
import pandas as pd
import pytest

from predictor.upcoming import bet_slip, kelly_stake, log_slip, settle_log, table


def test_table_fair_odds_and_value_flags():
    p = pd.DataFrame(
        {
            "match_id": ["m1", "m2"],
            "date": ["2026-11-14", "2026-11-14"],
            "kickoff": ["15:00", "17:30"],
            "league": ["E0", "E1"],
            "home": ["A", "C"],
            "away": ["B", "D"],
            "lam_home": [1.5, 1.2],
            "lam_away": [1.0, 1.1],
            "p_over_blend": [0.60, 0.50],
            "max_over": [1.60, 1.95],  # EV -0.04 / -0.025
            "max_under": [2.60, 1.95],  # EV +0.04 / -0.025
            "ah_line": [-0.5, np.nan],
            "p_ah_home_blend": [0.50, np.nan],
            "max_ahh": [1.95, np.nan],
            "max_aha": [1.95, np.nan],
        }
    )
    t = table(p)
    assert t.loc[0, "fair_over"] == round(1 / 0.6, 2)
    assert t.loc[0, "value_bet"] == "under" and t.loc[0, "best_ev"] == 0.04
    assert t.loc[1, "value_bet"] == ""
    assert t.loc[0, "match"] == "A v B"


def _slip_frame():
    return pd.DataFrame(
        {
            "match_id": ["m1", "m2", "m3"],
            "date": ["2026-11-14"] * 3,
            "kickoff": ["15:00", "15:00", "17:30"],
            "league": ["E0", "E1", "E2"],
            "home": ["A", "C", "E"],
            "away": ["B", "D", "F"],
            # m1: over clears both edges at Bet365; m2: model likes over at 1.68 but the
            # market edge needs 1.70; m3: nothing. max_* is an outlier and must be ignored.
            "p_over_blend": [0.60, 0.62, 0.50],
            "ou_mkt_pre": [0.58, 0.60, 0.50],
            "max_over": [2.50, 2.50, 2.50],
            "max_under": [2.50, 2.50, 2.50],
            "pin_over": [np.nan] * 3,
            "pin_under": [np.nan] * 3,
            "b365_over": [1.80, 1.68, 1.85],
            "b365_under": [1.95, 2.10, 1.85],
            "bfe_over": [1.81, 1.70, 1.88],  # net of 2% commission: 1.79, 1.68
            "bfe_under": [2.00, 2.10, 1.88],
            "ah_line": [np.nan] * 3,
            "p_ah_home_blend": [np.nan] * 3,
            "ah_mkt_pre": [np.nan] * 3,
        }
    )


def test_bet_slip_uses_real_bookmakers_and_watch():
    s = bet_slip(_slip_frame(), bankroll=1000, kelly_fraction=0.25, cap=0.02)
    assert list(s["status"]) == ["Bet", "Watch"]
    bet, watch = s.iloc[0], s.iloc[1]
    assert bet["match"] == "A v B" and bet["bet"] == "Over 2.5 goals"
    # min odds = max(1.02 / 0.60, 1.02 / 0.58) = 1.7586 -> rounded up
    assert bet["min_odds"] == 1.76 and bet["best_price"] == 1.80
    assert bet["where"] == "Bet365"
    assert bet["stake"] == kelly_stake(0.60, 1.80, 1000, 0.25, 0.02) == 20.0
    assert watch["match"] == "C v D" and watch["stake"] == 0.0
    assert watch["best_price"] == 1.68 and watch["min_odds"] == 1.70


def test_kelly_stake():
    assert kelly_stake(0.5, 2.0, 1000, 0.25, 0.05) == 0.0  # no edge
    assert kelly_stake(0.55, 2.0, 1000, 0.25, 0.05) == 25.0  # f = 0.1 -> 0.025
    assert kelly_stake(0.70, 2.0, 1000, 0.25, 0.02) == 20.0  # capped


def test_log_and_settle(tmp_path):
    f = _slip_frame()
    f.loc[1, "b365_over"] = 1.72  # m2 becomes a bet too
    s = bet_slip(f)
    path = tmp_path / "log.csv"
    assert log_slip(s, path) == 2
    assert log_slip(s, path) == 0  # same round again adds nothing
    results = pd.DataFrame({"match_id": ["m1", "m2"], "home_goals": [2, 1], "away_goals": [1, 0]})
    log = settle_log(path, results)
    assert list(log["score"]) == ["2-1", "1-0"]
    assert log["profit"].round(2).tolist() == [0.80, -1.0]
    assert log.loc[0, "pnl"] == pytest.approx(0.80 * log.loc[0, "stake"])
