import numpy as np

from turntaking.revision.trf_stream_a_emg_qc import (
    classify_scale_flag,
    contiguous_regions,
    propagate_corruption_mask,
    robust_spread,
)


def test_local_extreme_changes_sd_but_not_robust_spread() -> None:
    ordinary = np.tile(np.array([-1.0, 0.0, 1.0]), 100)
    contaminated = ordinary.copy()
    contaminated[150] = 10_000.0

    assert contaminated.std() > 100 * ordinary.std()
    assert np.isclose(robust_spread(contaminated), robust_spread(ordinary))


def test_corruption_mask_preserves_clock_and_expands_forward_over_lags() -> None:
    raw = np.zeros(20, dtype=bool)
    raw[10] = True

    feature, response = propagate_corruption_mask(
        raw,
        filter_buffer_samples=2,
        lag_samples=range(4),
    )

    assert feature.shape == raw.shape
    assert response.shape == raw.shape
    assert np.array_equal(np.flatnonzero(feature), np.arange(8, 13))
    assert np.array_equal(np.flatnonzero(response), np.arange(8, 16))


def test_contiguous_regions_merge_only_the_configured_gap() -> None:
    mask = np.zeros(15, dtype=bool)
    mask[[1, 2, 4, 8, 10]] = True

    assert contiguous_regions(mask, maximum_gap_samples=1) == [(1, 4), (8, 10)]
    assert contiguous_regions(mask, maximum_gap_samples=0) == [(1, 2), (4, 4), (8, 8), (10, 10)]


def test_scale_flags_are_warnings_not_sparse_or_automatic_dispositions() -> None:
    assert (
        classify_scale_flag(sd_ratio=1.0, robust_ratio=1.0, maximum_abs_outer_z=20.0)
        == "none"
    )
    assert (
        classify_scale_flag(sd_ratio=2.0, robust_ratio=1.0, maximum_abs_outer_z=150.0)
        == "warning"
    )
    assert (
        classify_scale_flag(sd_ratio=174.5, robust_ratio=0.8, maximum_abs_outer_z=12_438.0)
        == "severe_review"
    )
