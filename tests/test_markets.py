import numpy as np
import pytest

from predictor.markets import (
    ah_away_outcomes,
    ah_outcomes,
    devig,
    expected_value,
    fair_odds,
    over_prob,
)
from predictor.models.poisson import score_matrix


def m_from(scores: dict[tuple[int, int], float]) -> np.ndarray:
    m = np.zeros((6, 6))
    for (i, j), p in scores.items():
        m[i, j] = p
    return m


def test_score_matrix_sums_to_one_and_rho_shifts_draws():
    m0 = score_matrix(1.4, 1.1)
    m1 = score_matrix(1.4, 1.1, rho=-0.1)
    assert m0.sum() == pytest.approx(1)
    assert m1.sum() == pytest.approx(1)
    assert m1[0, 0] > m0[0, 0] and m1[1, 1] > m0[1, 1]  # negative rho -> more low draws


def test_over_prob():
    m = m_from({(1, 1): 0.5, (2, 1): 0.3, (0, 0): 0.2})
    assert over_prob(m, 2.5) == pytest.approx(0.3)
    assert over_prob(m, 1.5) == pytest.approx(0.8)


@pytest.mark.parametrize(
    "line, expected",
    [
        (-0.5, (0.3, 0.0, 0.7)),  # home must win
        (0.0, (0.3, 0.5, 0.2)),  # draw no bet
        (-1.0, (0.0, 0.3, 0.7)),  # 1-goal win pushes
        (+0.5, (0.8, 0.0, 0.2)),  # home win or draw
        # -0.25 = half on 0 and half on -0.5: draw -> half push / half loss
        (-0.25, (0.3, 0.25, 0.45)),
        # -0.75 = half on -0.5 and half on -1: 1-goal win -> half win / half push
        (-0.75, (0.15, 0.15, 0.7)),
    ],
)
def test_ah_outcomes(line, expected):
    m = m_from({(2, 1): 0.3, (1, 1): 0.5, (0, 1): 0.2})
    assert ah_outcomes(m, line) == pytest.approx(expected)


def test_ah_away_is_mirror():
    m = score_matrix(1.6, 1.0)
    w, p, lo = ah_outcomes(m, -0.75)
    assert ah_away_outcomes(m, -0.75) == pytest.approx((lo, p, w))


def test_fair_odds_have_zero_ev():
    w, p, lo = 0.45, 0.2, 0.35
    o = fair_odds(w, p, lo)
    assert expected_value(o, w, p, lo) == pytest.approx(0)
    assert fair_odds(0.5, 0, 0.5) == pytest.approx(2.0)


def test_devig():
    odds = np.array([1.90, 1.90])
    assert devig(odds) == pytest.approx([0.5, 0.5])
    for method in ("power", "multiplicative"):
        p = devig(np.array([[1.5, 2.8], [3.0, 3.4]]), method)
        assert p.sum(axis=1) == pytest.approx([1, 1])
    # power method gives the favourite a larger share than multiplicative does
    assert (
        devig(np.array([1.3, 3.6]), "power")[0] > devig(np.array([1.3, 3.6]), "multiplicative")[0]
    )
    assert np.isnan(devig(np.array([[np.nan, 2.0]]))).all()
