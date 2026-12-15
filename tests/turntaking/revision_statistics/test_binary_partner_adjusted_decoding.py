import numpy as np

from turntaking.revision_statistics.binary_partner_adjusted_decoding import (
    _balanced_scores,
    _corrected_p,
    _shift_labels,
    best_possible_p,
    should_stop,
)


def test_fixed_horizon_futility_boundary_and_ties():
    assert not should_stop(24, completed=450)
    assert should_stop(25, completed=450)
    assert not should_stop(25, completed=500)
    assert best_possible_p(24) == 25 / 501
    assert best_possible_p(25) == 26 / 501


def test_corrected_p_uses_plus_one_and_ties():
    observed = np.array([[0.1, 0.2]])
    maxima = np.array([0.05, 0.1, 0.2, 0.3])
    np.testing.assert_allclose(_corrected_p(observed, maxima), [[4 / 5, 3 / 5]])


def test_circular_shift_preserves_counts_and_order():
    labels = np.array([0, 0, 1, 0, 1], dtype=np.int8)
    shifted = _shift_labels(labels, 2)
    np.testing.assert_array_equal(shifted, np.roll(labels, 2))
    np.testing.assert_array_equal(np.bincount(shifted, minlength=2), [3, 2])


def test_balanced_scores_pool_events_before_scoring():
    truth = np.array([0, 0, 0, 1])
    pred = np.zeros((4, 2, 2), dtype=np.int8)
    pred[3, 0, 0] = 1
    balanced, recall0, recall1 = _balanced_scores(truth, pred)
    assert balanced[0, 0] == 1.0
    assert recall0[0, 0] == 1.0
    assert recall1[0, 0] == 1.0
    assert balanced[1, 1] == 0.5

