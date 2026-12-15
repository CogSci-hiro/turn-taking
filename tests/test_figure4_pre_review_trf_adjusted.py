from __future__ import annotations

import numpy as np
import scipy.stats

from turntaking.revision.figure4_pre_review_trf_adjusted import participant_t_intervals


def test_participant_t_intervals_equal_participant_weighting() -> None:
    values = np.asarray([1.0, 2.0, 4.0, 7.0], dtype=float).reshape(1, 1, 4, 1, 1)
    mean, lower, upper, counts = participant_t_intervals(values)

    expected_mean = np.mean(values, axis=2)
    expected_height = (
        scipy.stats.sem(values, axis=2)
        * scipy.stats.t.ppf(0.975, values.shape[2] - 1)
    )
    np.testing.assert_allclose(mean, expected_mean, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(lower, expected_mean - expected_height, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(upper, expected_mean + expected_height, rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(counts, np.full_like(counts, 4))


def test_participant_t_intervals_respect_missing_samples() -> None:
    values = np.asarray([1.0, 2.0, np.nan, 7.0], dtype=float).reshape(1, 1, 4, 1, 1)
    mean, lower, upper, counts = participant_t_intervals(values)

    finite = np.asarray([1.0, 2.0, 7.0])
    expected_mean = finite.mean()
    expected_height = scipy.stats.sem(finite) * scipy.stats.t.ppf(0.975, len(finite) - 1)
    assert mean.item() == expected_mean
    assert lower.item() == expected_mean - expected_height
    assert upper.item() == expected_mean + expected_height
    assert counts.item() == 3
