import numpy as np
import pandas as pd

from predictor.upcoming import table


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
