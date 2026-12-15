import numpy as np

from turntaking.revision import trf_pilot
from turntaking.revision.trf_stream_a_emg_mask_rerun import (
    apply_local_mask,
    build_local_masks,
    fold_partitions,
)


def test_frozen_raw_interval_maps_and_propagates_exactly() -> None:
    masks = build_local_masks(
        n_times=15_360,
        native_sfreq_hz=2_048.0,
        target_sfreq_hz=64.0,
        start_native_sample_inclusive=405_799,
        stop_native_sample_inclusive=408_710,
        processing_buffer_seconds=1.0,
        lag_samples=np.arange(52),
    )

    assert np.array_equal(np.flatnonzero(masks["raw_transient"]), np.arange(12_681, 12_774))
    assert np.array_equal(np.flatnonzero(masks["feature_invalid"]), np.arange(12_617, 12_838))
    assert np.array_equal(np.flatnonzero(masks["response_invalid"]), np.arange(12_617, 12_889))
    assert masks["raw_transient"].sum() == 93
    assert masks["processing_buffer_only"].sum() == 128
    assert masks["lag_propagation_only"].sum() == 51
    assert masks["response_invalid"].sum() == 272


def test_mask_changes_only_validity_and_preserves_continuous_clock() -> None:
    n_times = 20
    predictors = np.arange(n_times * 2, dtype=np.float32).reshape(n_times, 2)
    signals = {
        outcome: np.arange(n_times, dtype=np.float32)[:, np.newaxis]
        for outcome in trf_pilot.OUTCOMES
    }
    lags = np.arange(3)
    valid_raw = np.ones(n_times, dtype=bool)
    valid_raw[2] = False
    missing = np.zeros(n_times, dtype=bool)
    valid_lag = trf_pilot._valid_lag_mask(valid_raw, lags, missing)
    data = trf_pilot.RunData(
        run=8,
        time_seconds=np.arange(n_times) / 64.0,
        predictors=predictors,
        predictor_available=np.ones(n_times, dtype=bool),
        valid_raw=valid_raw,
        valid_lag=valid_lag,
        support_raw=np.ones(n_times, dtype=bool),
        missing_lm_response=missing,
        signals=signals,
        channel_names=("Cz",),
        details={},
    )
    feature = np.zeros(n_times, dtype=bool)
    feature[5] = True
    response = np.zeros(n_times, dtype=bool)
    response[5:8] = True
    masks = {
        "feature_invalid": feature,
        "response_invalid": response,
        "raw_transient": feature.copy(),
        "processing_buffer_only": np.zeros(n_times, dtype=bool),
        "lag_propagation_only": response & ~feature,
    }

    masked = apply_local_mask(data, mask_arrays=masks, lags=lags)

    assert np.array_equal(masked.time_seconds, data.time_seconds)
    assert np.array_equal(masked.predictors, data.predictors)
    assert all(np.array_equal(masked.signals[key], data.signals[key]) for key in signals)
    assert not masked.valid_raw[2]
    assert not masked.valid_lag[2:5].any()
    assert not masked.valid_raw[5]
    assert np.array_equal(np.flatnonzero(valid_lag & ~masked.valid_lag), np.arange(5, 8))


def test_outer_inner_partitions_never_leak_heldout_runs() -> None:
    runs = list(range(1, 9))
    for heldout in runs:
        outer, inner = fold_partitions(runs, heldout)
        assert set(outer) == set(runs) - {heldout}
        assert heldout not in outer
        assert len(inner) == 7
        for validation, training in inner:
            assert validation in outer
            assert set(training) == set(runs) - {heldout, validation}
            assert heldout not in training
            assert validation not in training
            if heldout != 8:
                assert (validation == 8) ^ (8 in training)
            else:
                assert validation != 8 and 8 not in training
