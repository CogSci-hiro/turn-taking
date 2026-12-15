from __future__ import annotations

import numpy as np

from turntaking.revision.step2_figure4_descriptive_erp import (
    dyad_cluster_bootstrap,
    make_dyad_bootstrap_schedule,
    masked_mean,
    median_split,
)


def test_median_split_retains_ties_in_lower_group() -> None:
    threshold, group = median_split(np.asarray([1.0, 2.0, 2.0, 2.0, 3.0]))
    assert threshold == 2.0
    assert group.tolist() == [0, 0, 0, 0, 1]


def test_masked_mean_does_not_zero_fill_missing_values() -> None:
    values = np.asarray([[1.0, np.nan], [3.0, 5.0]])
    np.testing.assert_array_equal(masked_mean(values, axis=0), np.asarray([2.0, 5.0]))


def test_dyad_schedule_is_reproducible() -> None:
    first = make_dyad_bootstrap_schedule(["d1", "d2"], repetitions=10, seed=7)
    second = make_dyad_bootstrap_schedule(["d1", "d2"], repetitions=10, seed=7)
    np.testing.assert_array_equal(first, second)


def test_dyad_bootstrap_retains_participants_together() -> None:
    # target, group, participant, electrode, time
    waveforms = np.asarray([[[[[1.0]], [[3.0]], [[9.0]]]]])
    # d1 has two participants; drawing d1 twice must duplicate both equally.
    lower, upper = dyad_cluster_bootstrap(
        waveforms,
        ["d1", "d1", "d2"],
        np.asarray([[0, 0], [1, 1]], dtype=int),
    )
    assert lower.shape == (1, 1, 1, 1)
    assert lower.item() < upper.item()
