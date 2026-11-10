import numpy as np
import pandas as pd
import pytest

from predictor.backtest.run import add_market, evaluate, simulate, summarise_bets
from predictor.backtest.settle import settle_ah, settle_ah_one, settle_over


def test_settle_over_under():
    assert settle_over([2, 1], [1, 1], [1.9, 1.9]).tolist() == pytest.approx([0.9, -1.0])
    assert settle_over([2, 1], [1, 1], [2.0, 2.0], over=False).tolist() == pytest.approx([-1, 1])


@pytest.mark.parametrize(
    "gd, line, expected",
    [
        (1, -0.5, 1.0),
        (0, -0.5, -1.0),
        (1, -1.0, 0.0),  # push
        (1, -0.75, 0.5),  # half win, half push at odds 2.0
        (0, -0.25, -0.5),  # half push, half loss
        (0, 0.25, 0.5),  # half win, half push
        (-1, 0.75, -0.5),  # half loss, half push
    ],
)
def test_settle_ah_one(gd, line, expected):
    assert settle_ah_one(gd, line, 2.0) == pytest.approx(expected)


def test_settle_ah_away_takes_opposite_line():
    # home -0.5, result 1-1: away (+0.5) wins
    assert settle_ah([1], [1], [-0.5], [1.9], home=False)[0] == pytest.approx(0.9)
    assert settle_ah([1], [1], [-0.5], [1.9], home=True)[0] == pytest.approx(-1.0)


def frame():
    """Two matches with hand-picked model output and prices."""
    base = {
        "match_id": ["a", "b"],
        "league": ["E0", "E0"],
        "season": [2023, 2023],
        "date": pd.to_datetime(["2023-08-01", "2023-08-02"]),
        "home_goals": [3, 0],
        "away_goals": [1, 0],
        "p_over": [0.60, 0.40],
        "ah_line": [-0.5, -0.5],
        "ah_c_line": [-0.5, -0.25],
        "ah_pre_win": [0.55, 0.40],
        "ah_pre_push": [0.0, 0.0],
        "ah_pre_loss": [0.45, 0.60],
        "ah_close_win": [0.55, 0.40],
        "ah_close_push": [0.0, 0.1],
        "ah_close_loss": [0.45, 0.50],
    }
    for bk in ("pin", "bfe", "avg", "max"):
        for c in ("", "c_"):
            base[f"{bk}_{c}over"] = [2.0, 2.0]
            base[f"{bk}_{c}under"] = [2.0, 2.0]
            base[f"{bk}_{c}ahh"] = [2.0, 2.0]
            base[f"{bk}_{c}aha"] = [2.0, 2.0]
    base["pin_c_over"] = [np.nan, 2.0]  # match a falls back to Betfair
    return pd.DataFrame(base)


def test_add_market_and_evaluate():
    d = add_market(frame())
    assert d["bench"].tolist() == ["bfe", "pin"]
    assert d["mkt_over"].tolist() == pytest.approx([0.5, 0.5])
    assert d["y_over"].tolist() == [1.0, 0.0]
    # match b closes on a quarter line, so it's excluded from AH accuracy
    assert d["y_ah"].tolist()[0] == 1.0 and np.isnan(d["y_ah"].tolist()[1])
    e = evaluate(d).iloc[0]
    assert e["ou_n"] == 2 and e["ah_n"] == 1
    assert e["ou_ll_market"] == pytest.approx(np.log(2))
    assert e["ou_ll_model"] < e["ou_ll_market"]  # model was right both times


def test_simulate_bets_and_clv():
    bets = simulate(add_market(frame()), book="pin", threshold=0.05)
    got = {(r.match_id, r.side): r for r in bets.itertuples()}
    # a: over at 2.0 with p=0.6 -> EV 0.2, wins 1.0; CLV = 2.0 * 0.5 - 1 = 0
    assert got[("a", "over")].profit == pytest.approx(1.0)
    assert got[("a", "over")].clv == pytest.approx(0.0)
    # a: AH home -0.5 with win 0.55 -> EV 0.10, home won by 2 -> +1
    assert got[("a", "ah_home")].profit == pytest.approx(1.0)
    # b: under at 2.0 with p=0.6 -> bet, 0-0 -> wins
    assert got[("b", "under")].profit == pytest.approx(1.0)
    # b: AH away (+0.5) EV = 0.6 - 0.4 = 0.2 -> bet; line moved, so no CLV
    assert np.isnan(got[("b", "ah_away")].clv)
    assert ("a", "under") not in got
    s = summarise_bets(bets).iloc[0]
    assert s["bets"] == len(bets)
