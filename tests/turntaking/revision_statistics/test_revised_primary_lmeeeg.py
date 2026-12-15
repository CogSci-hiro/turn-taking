import numpy as np
import pytest

from turntaking.revision_statistics.revised_primary_lmeeeg import (
    _best_possible_p,
    _final_p,
    _wald_statistic,
    should_stop_for_futility,
)


def test_exact_fixed_horizon_futility_boundary_and_ties():
    assert _best_possible_p(7) == pytest.approx(24 / 501)
    assert _best_possible_p(8) == pytest.approx(27 / 501)
    assert not should_stop_for_futility(7, completed=50)
    assert should_stop_for_futility(8, completed=50)
    assert not should_stop_for_futility(8, completed=500)
    observed = 2.0
    nulls = np.array([1.9, 2.0, 2.1])
    assert int((nulls >= observed).sum()) == 2


def test_final_p_uses_plus_one_and_fixed_factor_three():
    observed = np.array([2.0, 4.0])
    nulls = np.array([1.0, 2.0, 3.0, 4.0])
    expected = np.minimum(1.0, 3 * (1 + np.array([3, 1])) / 5)
    np.testing.assert_allclose(_final_p(observed, nulls), expected)


def test_rank_four_wald_is_nonnegative_and_rejects_rank_loss():
    rng = np.random.default_rng(91)
    beta = rng.normal(size=(4, 10))
    projected = rng.normal(size=(17, 4, 10))
    statistic, numerical = _wald_statistic(beta, projected, 1.1, relative_tolerance=1e-12)
    assert numerical["restriction_df"] == 4
    assert (statistic >= 0).all()
    with pytest.raises(RuntimeError, match="rank-deficient"):
        _wald_statistic(beta, np.ones((17, 4, 10)), 1.1, relative_tolerance=1e-12)
