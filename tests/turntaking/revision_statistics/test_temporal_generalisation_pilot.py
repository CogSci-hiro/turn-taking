from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from turntaking.revision_statistics import temporal_generalisation_pilot as pilot
from turntaking.revision_statistics.temporal_generalisation_pilot import (
    _audit_partition,
    _control_residualize,
    _fit_temporal_cube,
    _score_prediction_cube,
    _select_decoder_alpha,
)


def _metadata(n: int, start_run: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "latency": np.linspace(-0.9, 0.9, n),
            "log_other_duration": np.sin(np.arange(n)),
            "run": start_run + np.arange(n) % 5,
            "time_within_run": np.mod(np.arange(n) * 37, 227) + 3,
        }
    )


def test_preflight_accepts_empty_workflow_directory(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "pilot.yaml"
    config_path.write_text("{}\n")
    output_root = tmp_path / "pilot"
    frozen = output_root / "frozen"
    frozen.mkdir(parents=True)
    metadata = _metadata(50).assign(
        event_id=[f"event-{index}" for index in range(50)],
        subject_id="sub-004",
        partner_subject_id="sub-003",
        dyad_id="dyad-001",
        interface_event_sample_index=np.arange(50),
        log_self_duration=np.linspace(-2, 0, 50),
        eligibility_status="legacy_event_candidate",
    )
    expected_hashes = {"paired_epochs_h5": "epochs", "paired_event_metadata_csv": "metadata"}
    core = SimpleNamespace(
        output_root=output_root,
        config_path=config_path,
        config={"paths": dict.fromkeys((
            "cohort_manifest", "stream_a_config", "stream_a_execution_manifest",
            "stream_a_fold_manifest", "stream_a_source_module",
        ), config_path)},
        cohort_manifest={"expected_sha256": expected_hashes},
        repository=tmp_path,
        times=np.asarray([-1 / 64]),
        channels=("Cz",),
        metadata=metadata,
    )
    selection = pd.DataFrame([{
        "subject_id": "sub-004", "dyad_id": "dyad-001", "decision": "selected",
    }])
    monkeypatch.setattr(pilot, "load_inputs", lambda _: core)
    monkeypatch.setattr(pilot, "_selection_rows", lambda _: selection)
    monkeypatch.setattr(pilot, "_git", lambda *_: "test revision")

    assert pilot.preflight(config_path) == output_root
    summary_path = frozen / "preflight_summary.json"
    original = summary_path.read_bytes()
    assert json.loads(original)["selected_events"] == 50
    with pytest.raises(FileExistsError, match="New versioned output already exists"):
        pilot.preflight(config_path)
    assert summary_path.read_bytes() == original


def test_control_adjustment_is_training_only_and_time_specific() -> None:
    rng = np.random.default_rng(5)
    train_metadata = _metadata(60)
    test_metadata = _metadata(20, 7)
    train_target = rng.normal(size=60)
    test_target = rng.normal(size=20)
    train_eeg = rng.normal(size=(60, 3, 4))
    test_eeg = rng.normal(size=(20, 3, 4))
    first = _control_residualize(
        train_metadata, test_metadata, train_target, test_target, train_eeg, test_eeg
    )
    modified = test_eeg.copy()
    modified[:, :, 2] += 100_000
    second = _control_residualize(
        train_metadata, test_metadata, train_target, test_target, train_eeg, modified
    )
    np.testing.assert_array_equal(first[4]["target"], second[4]["target"])
    np.testing.assert_array_equal(first[4]["eeg"], second[4]["eeg"])
    np.testing.assert_array_equal(first[2], second[2])
    assert not np.array_equal(first[4]["eeg"][:, :, 0], first[4]["eeg"][:, :, 1])


def test_temporal_orientation_is_train_rows_test_columns() -> None:
    rng = np.random.default_rng(9)
    y_train = rng.normal(size=100)
    y_test = rng.normal(size=70)
    train = rng.normal(scale=0.1, size=(100, 4, 5))
    test = rng.normal(scale=0.1, size=(70, 4, 5))
    train[:, 0, 1] += y_train
    test[:, 0, 4] += y_test
    predictions, _, _ = _fit_temporal_cube(train, y_train, test, 0.1)
    scores = _score_prediction_cube(y_test, predictions)["pearson_r"]
    assert isinstance(scores, np.ndarray)
    assert scores[1, 4] > 0.95
    assert scores[4, 1] < 0.35
    assert abs(scores[1, 4] - scores.T[1, 4]) > 0.5


def test_partition_audit_excludes_all_forbidden_runs() -> None:
    audit = _audit_partition([1, 2, 3, 4, 5, 6], 1, 2, 3)
    assert audit["excluded"] == [1, 2, 3]
    assert audit["permitted"] == [4, 5, 6]
    assert all(not set(item["training"]) & {1, 2, 3} for item in audit["tuning"])


def test_penalty_ties_choose_larger_value() -> None:
    assert _select_decoder_alpha(
        np.array([0.2, 0.5, 0.5]), np.array([1e-4, 1.0, 1e6])
    ) == 1e6


def test_undefined_correlations_remain_nan_and_negative_r2_is_retained() -> None:
    target = np.array([-1.0, 0.0, 1.0])
    predictions = np.zeros((3, 2, 2))
    predictions[:, 1, 1] = -target
    scores = _score_prediction_cube(target, predictions)
    assert np.isnan(scores["pearson_r"][0, 0])
    assert scores["r2"][1, 1] < 0
