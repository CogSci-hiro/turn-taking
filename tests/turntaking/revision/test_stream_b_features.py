from pathlib import Path

import numpy as np

from turntaking.revision.acoustics import extract_cochleogram
from turntaking.revision.stream_b_features import (
    _cochleogram_memory_bounded,
    _deduplicate_event_records,
    _validate_saved_run,
)


def test_memory_bounded_cochleogram_matches_corrected_pilot() -> None:
    rng = np.random.default_rng(42)
    waveform = rng.normal(size=48_000).astype(np.float32)
    expected, expected_centres = extract_cochleogram(waveform, 48_000, target_sfreq=64.0, n_bands=32)
    actual, actual_centres = _cochleogram_memory_bounded(waveform, 48_000, target_sfreq=64.0, n_bands=32)
    np.testing.assert_array_equal(actual_centres, expected_centres)
    np.testing.assert_array_equal(actual, expected)


def test_missing_lm_rows_deduplicate_across_features_without_hiding_class() -> None:
    common = {
        "event_key": "source_interval_id:abc",
        "sample_64": 64,
        "onset_seconds": 1.0,
        "source_interval_id": "abc",
        "word": "hello",
        "normalized_word": "hello",
        "classification": "genuine_lexical_missing",
        "in_bounds": True,
        "masks_response": True,
    }
    records = _deduplicate_event_records(
        [{**common, "feature": "surprisal"}, {**common, "feature": "entropy"}]
    )
    assert len(records) == 1
    assert records[0].feature_sources == ("entropy", "surprisal")
    assert records[0].masks_response


def test_documented_nonlexical_record_remains_visible_but_does_not_mask() -> None:
    record = {
        "event_key": "source_interval_id:silence",
        "sample_64": 0,
        "onset_seconds": 0.0,
        "source_interval_id": "silence",
        "word": "#",
        "normalized_word": None,
        "classification": "no_lexical_event_silence",
        "feature": "surprisal",
        "in_bounds": True,
        "masks_response": False,
    }
    deduplicated = _deduplicate_event_records([record])
    assert len(deduplicated) == 1
    assert not deduplicated[0].masks_response


def test_stream_b_configuration_records_exact_base_commit() -> None:
    config = Path(__file__).parents[3] / "configs" / "revision" / "stream_b_features_v1.yaml"
    text = config.read_text(encoding="utf-8")
    assert "328cc47bce2a2ee4ecbb1d1f913195b7eaa9a574" in text
    assert "revision/stream-b-features" in text


def test_finite_validation_respects_explicit_unsupported_edge(tmp_path: Path) -> None:
    feature_path = tmp_path / "features.npz"
    features = np.ones((15360, 39), dtype=np.float32)
    features[-1, :2] = np.nan  # Corrected Oganian frame support ends one sample early.
    base_valid = np.ones(15360, dtype=bool)
    base_valid[-1] = False
    np.savez_compressed(
        feature_path,
        features=features,
        time_seconds=np.arange(15360) / 64.0,
        column_names=np.asarray([f"feature_{index}" for index in range(39)]),
        column_available=np.ones(39, dtype=bool),
        base_feature_valid_mask=base_valid,
        lag_samples=np.arange(52),
        lag_valid_mask=np.zeros(15360, dtype=bool),
    )
    row = {"status": "complete", "feature_path": str(feature_path)}
    assert _validate_saved_run(row) == []
