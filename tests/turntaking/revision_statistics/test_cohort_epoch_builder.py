from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

from turntaking.revision_statistics.cohort_epoch_builder import (
    ARTIFACT_COVERAGE_REASON,
    ApprovedEpochPolicy,
    ArtifactRun,
    build_cohort,
    CohortInputsPending,
    ContinuousRun,
    PairedH5Writer,
    detect_artifact,
    extract_event_window,
    load_yaml,
    policy_from_config,
    statistical_coverage_reasons,
    validate_input_manifest,
)
from turntaking.revision_statistics.lmeeeg_exploratory import load_input_bundle


def approved_policy() -> ApprovedEpochPolicy:
    policy = ApprovedEpochPolicy()
    policy.validate()
    return policy


def continuous_run(*, invalid_offset: int | None = None) -> ContinuousRun:
    n_samples = 3000
    n_channels = 2
    original = np.ones((3, n_samples, n_channels), dtype=np.float32)
    adjusted = original - 0.25
    valid_lag = np.ones((3, n_samples), dtype=bool)
    valid_raw = np.ones_like(valid_lag)
    missing = np.zeros_like(valid_lag)
    if invalid_offset is not None:
        sample = 1500 + invalid_offset
        adjusted[:, sample] = np.nan
        valid_lag[:, sample] = False
        valid_raw[:, sample] = False
        missing[:, sample] = True
    return ContinuousRun(
        subject_id="sub-001",
        run=1,
        time_seconds=np.arange(n_samples) / 64,
        channel_names=("Cz", "Pz"),
        original=original,
        adjusted=adjusted,
        valid_lag_mask=valid_lag,
        valid_raw_mask=valid_raw,
        missing_lm_response_mask=missing,
        source_paths=(),
    )


def test_frozen_grid_and_half_open_endpoints_are_exact():
    policy = approved_policy()
    assert policy.stored_offsets[[0, -1]].tolist() == [-141, 32]
    assert policy.stored_offsets.size == 174
    np.testing.assert_array_equal(policy.stored_time_seconds[[0, -1]], [-2.203125, 0.5])
    assert policy.stored_offsets[policy.statistical_mask].tolist() == list(
        range(-128, 0)
    )
    assert policy.statistical_mask.sum() == 128
    assert policy.artifact_offsets.tolist() == list(range(-1024, 0))
    assert policy.artifact_offsets.size == 1024


def test_versioned_configuration_freezes_no_detrend_policy():
    path = Path("configs/revision/stream_d_section1_epoch_policy_31p_v1.yaml")
    config = load_yaml(path)
    policy = policy_from_config(config)
    assert policy == approved_policy()
    assert config["artifact_rejection"]["detection_detrend"] is None
    assert config["artifact_rejection"]["detection_baseline"] is None
    assert config["baseline_correction"] is False
    assert config["epoch_detrending"] is False


def test_invalid_stored_flank_is_preserved_but_does_not_exclude():
    policy = approved_policy()
    window = extract_event_window(
        continuous_run(invalid_offset=-140), center_sample=1500, policy=policy
    )
    assert statistical_coverage_reasons(window, policy) == []
    flank_index = int(np.flatnonzero(policy.stored_offsets == -140)[0])
    assert np.isnan(window.original[:, :, flank_index]).all()
    assert np.isnan(window.adjusted[:, :, flank_index]).all()
    assert not window.valid_raw_mask[:, flank_index].any()
    assert not window.valid_lag_mask[:, flank_index].any()


def test_invalid_sample_inside_statistical_mask_excludes_without_substitution():
    policy = approved_policy()
    window = extract_event_window(
        continuous_run(invalid_offset=-128), center_sample=1500, policy=policy
    )
    reasons = statistical_coverage_reasons(window, policy)
    assert "invalid_trf_lag_sample_in_statistical_window" in reasons
    assert "nonfinite_original_sample_in_statistical_window" in reasons
    assert "missing_adjusted_sample_in_statistical_window" in reasons
    index = int(np.flatnonzero(policy.stored_offsets == -128)[0])
    assert np.isnan(window.original[:, :, index]).all()
    assert np.isnan(window.adjusted[:, :, index]).all()


def test_unavailable_adjusted_sample_never_uses_finite_original_as_substitute():
    policy = approved_policy()
    run = continuous_run()
    source_sample = 1500 - 64
    run.valid_lag_mask[:, source_sample] = False
    window = extract_event_window(run, center_sample=1500, policy=policy)
    index = int(np.flatnonzero(policy.stored_offsets == -64)[0])
    assert np.isfinite(window.original[:, :, index]).all()
    assert np.isnan(window.adjusted[:, :, index]).all()
    assert (
        "invalid_trf_lag_sample_in_statistical_window"
        in statistical_coverage_reasons(window, policy)
    )


def artifact_run(policy: ApprovedEpochPolicy, *, peak_to_peak: float) -> ArtifactRun:
    data = np.zeros((2, 4000), dtype=float)
    indices = 2500 + policy.artifact_offsets
    # A linear ramp also makes the absence of legacy detection-only detrending observable.
    data[0, indices] = np.linspace(0.0, peak_to_peak, len(indices))
    return ArtifactRun(data, ("Cz", "Pz"), 512.0, Path("synthetic.fif"))


def test_artifact_threshold_is_strict_and_detection_is_not_detrended():
    policy = approved_policy()
    equal = detect_artifact(
        artifact_run(policy, peak_to_peak=policy.artifact_threshold_volts),
        center_sample=2500,
        policy=policy,
    )
    assert equal["maximum_channel_peak_to_peak_volts"] == pytest.approx(
        policy.artifact_threshold_volts
    )
    assert not equal["artifact_rejected"]

    above = detect_artifact(
        artifact_run(
            policy,
            peak_to_peak=np.nextafter(policy.artifact_threshold_volts, np.inf),
        ),
        center_sample=2500,
        policy=policy,
    )
    assert above["artifact_rejected"]

    ramp = detect_artifact(
        artifact_run(policy, peak_to_peak=2 * policy.artifact_threshold_volts),
        center_sample=2500,
        policy=policy,
    )
    assert ramp["artifact_rejected"]  # Linear legacy detrending would remove this ramp.


def test_missing_artifact_coverage_is_flagged_and_excluded():
    result = detect_artifact(None, center_sample=0, policy=approved_policy())
    assert not result["artifact_coverage_available"]
    assert result["artifact_coverage_reason"] == ARTIFACT_COVERAGE_REASON
    assert not result["artifact_rejected"]


def test_hdf5_writer_keeps_one_aligned_event_axis_and_masks(tmp_path: Path):
    policy = approved_policy()
    window = extract_event_window(continuous_run(), center_sample=1500, policy=policy)
    path = tmp_path / "paired.h5"
    writer = PairedH5Writer(path, channel_names=("Cz", "Pz"), policy=policy)
    writer.append(window, event_id="event-1")
    writer.close()
    with h5py.File(path, "r") as stored:
        assert stored["original"].shape == stored["adjusted"].shape == (3, 1, 2, 174)
        assert stored["valid_lag_mask"].shape == (3, 1, 174)
        np.testing.assert_array_equal(
            stored["statistical_time_mask"][:], policy.statistical_mask
        )
        np.testing.assert_array_equal(
            stored["original"][:] - stored["adjusted"][:], 0.25
        )
        assert stored["event_ids"].asstr()[:].tolist() == ["event-1"]


def test_input_manifest_refuses_feature_trf_version_mixing(tmp_path: Path):
    paths = {}
    for name in (
        "master_event_table",
        "trf_run_manifest_csv",
        "artifact_run_manifest_csv",
    ):
        path = tmp_path / f"{name}.csv"
        path.write_text("placeholder\n")
        paths[name] = str(path)
    manifest = {
        "status": "ready",
        "versions": {
            "feature_version": "regenerated-v1",
            "trf_feature_version": "historical-v0",
            "trf_output_version": "refit-v1",
        },
        "paths": paths,
    }
    with pytest.raises(CohortInputsPending, match="versions differ"):
        validate_input_manifest(manifest)


@pytest.mark.parametrize("precreated_output", [False, True])
def test_end_to_end_builder_applies_one_exclusion_to_all_paired_arrays(
    tmp_path: Path, precreated_output: bool
):
    import mne

    events = pd.DataFrame(
        {
            "event_id": ["event-good", "event-artifact"],
            "subject_id": ["sub-001", "sub-001"],
            "dyad_id": ["dyad-001", "dyad-001"],
            "run": [1, 1],
            "time_within_run": [4.0, 6.0],
            "latency": [0.2, 0.2],
            "self_duration": [0.5, 0.5],
            "log_self_duration": [np.log(0.5), np.log(0.5)],
            "log_other_duration": [np.log(0.4), np.log(0.4)],
            "eligibility_status": ["legacy_event_candidate", "legacy_event_candidate"],
        }
    )
    events_path = tmp_path / "events.csv"
    events.to_csv(events_path, index=False)

    trf_rows = []
    n_samples_64 = 640
    for signal_index, signal in enumerate(
        ("erp_voltage", "log_alpha_power", "log_beta_power")
    ):
        fold = tmp_path / f"{signal}.npz"
        original = np.full((n_samples_64, 2), signal_index + 1.0, dtype=np.float32)
        np.savez(
            fold,
            original=original,
            adjusted=original - 0.25,
            valid_lag_mask=np.ones(n_samples_64, dtype=bool),
            valid_raw_mask=np.ones(n_samples_64, dtype=bool),
            missing_lm_response_mask=np.zeros(n_samples_64, dtype=bool),
            time_seconds=np.arange(n_samples_64) / 64,
            channel_names=np.asarray(["Cz", "Pz"]),
        )
        trf_rows.append(
            {
                "subject_id": "sub-001",
                "run": 1,
                "signal": signal,
                "heldout_path": str(fold),
                "feature_version": "regenerated-v1",
                "trf_output_version": "refit-v1",
            }
        )
    trf_manifest_path = tmp_path / "trf_manifest.csv"
    pd.DataFrame(trf_rows).to_csv(trf_manifest_path, index=False)

    data = np.zeros((2, 5120), dtype=float)
    data[0, 5 * 512] = 200e-6  # Only the second event's [-2, 0) window.
    info = mne.create_info(["Cz", "Pz"], sfreq=512, ch_types="eeg")
    raw_path = tmp_path / "sub-001_run-1_raw_filt.fif"
    mne.io.RawArray(data, info, verbose="ERROR").save(
        raw_path, overwrite=True, verbose="ERROR"
    )
    artifact_manifest_path = tmp_path / "artifact_manifest.csv"
    pd.DataFrame(
        {"subject_id": ["sub-001"], "run": [1], "filtered_path": [str(raw_path)]}
    ).to_csv(artifact_manifest_path, index=False)

    input_manifest = {
        "role": "version_locked_regenerated_feature_refitted_trf_inputs",
        "status": "ready",
        "versions": {
            "feature_version": "regenerated-v1",
            "trf_feature_version": "regenerated-v1",
            "trf_output_version": "refit-v1",
        },
        "paths": {
            "master_event_table": str(events_path),
            "trf_run_manifest_csv": str(trf_manifest_path),
            "artifact_run_manifest_csv": str(artifact_manifest_path),
        },
        "expected_sha256": {},
    }
    input_manifest_path = tmp_path / "input.yaml"
    input_manifest_path.write_text(yaml.safe_dump(input_manifest))

    config = load_yaml(Path("configs/revision/stream_d_section1_epoch_policy_31p_v1.yaml"))
    output_root = tmp_path / "output"
    if precreated_output:
        output_root.mkdir()
    config["paths"] = {
        "input_manifest": str(input_manifest_path),
        "output_root": str(output_root),
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    assert build_cohort(config_path) == output_root
    metadata = pd.read_csv(output_root / "paired_event_metadata.csv")
    retention = pd.read_csv(output_root / "trial_retention.csv")
    assert metadata["event_id"].tolist() == ["event-good"]
    rejected = retention.set_index("event_id").loc["event-artifact"]
    assert rejected["artifact_exclusion_reasons"] == (
        "original_512hz_voltage_ptp_strictly_gt_100uv_minus2_to_0"
    )
    with h5py.File(output_root / "paired_epochs.h5", "r") as stored:
        assert stored["original"].shape == stored["adjusted"].shape == (3, 1, 2, 174)
        assert stored["statistical_time_mask"][:].sum() == 128
        assert stored["event_ids"].asstr()[:].tolist() == ["event-good"]
    handoff = load_yaml(output_root / "stream_d_lmeeeg_input_manifest.yaml")
    assert handoff["status"] == "analysis_ready"
    assert handoff["versions"]["feature_version"] == "regenerated-v1"
    bundle = load_input_bundle(
        output_root / "stream_d_lmeeeg_input_manifest.yaml",
        require_analysis_ready=True,
    )
    assert bundle.adjusted.shape == (3, 1, 2, 174)
    assert bundle.event_ids == ("event-good",)
    run_counts = pd.read_csv(output_root / "retention_counts_by_participant_run.csv")
    assert run_counts.iloc[0].to_dict() == {
        "subject_id": "sub-001",
        "dyad_id": "dyad-001",
        "run": 1,
        "master_events": 2,
        "selection_candidates": 2,
        "statistical_coverage_exclusions": 0,
        "artifact_coverage_exclusions": 0,
        "artifact_threshold_exclusions": 1,
        "retained_events": 1,
    }
    reason_counts = pd.read_csv(output_root / "retention_exclusion_reason_counts.csv")
    assert reason_counts[["stage", "reason", "count"]].values.tolist() == [[
        "artifact_threshold",
        "original_512hz_voltage_ptp_strictly_gt_100uv_minus2_to_0",
        1,
    ]]
    zero = pd.read_csv(output_root / "participants_zero_retained_events.csv")
    assert zero.empty
    with pytest.raises(FileExistsError, match="Output path is not an empty directory"):
        build_cohort(config_path)
    assert load_input_bundle(
        output_root / "stream_d_lmeeeg_input_manifest.yaml",
        require_analysis_ready=True,
    ).event_ids == ("event-good",)
