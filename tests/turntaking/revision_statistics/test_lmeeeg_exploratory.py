from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from turntaking.revision_statistics.lmeeeg_exploratory import (
    FIXED_TERMS,
    _prepare_tfce_adjacency,
    _time_indices,
    build_spatial_adjacency,
    mne_two_sided_tfce,
    scale_continuous_predictors,
    shared_within_subject_schedules,
    validate_approved_settings,
    validate_input_manifest,
)


def compatible_manifest() -> dict:
    return {
        "role": "cohort_analysis",
        "status": "analysis_ready",
        "versions": {
            "feature_version": "regenerated-v1",
            "trf_feature_version": "regenerated-v1",
            "trf_output_version": "refit-v1",
        },
        "paths": {
            "paired_epochs_npz": "/input/epochs.npz",
            "paired_event_metadata_csv": "/input/metadata.csv",
            "schema_json": "/input/schema.json",
            "provenance_json": "/input/provenance.json",
            "trial_retention_csv": "/input/retention.csv",
        },
        "arrays": {
            "signal_array": "adjusted",
            "outcome_names": [
                "erp_voltage",
                "log_alpha_power",
                "log_beta_power",
            ],
        },
        "transform_policy": {
            "baseline_correction": False,
            "detrending": False,
            "additional_power_transform": False,
            "median_split": False,
        },
        "approvals": {
            "final_epoch_extent_approved": True,
            "statistical_time_masks_approved": True,
            "artifact_policy_approved": True,
            "cohort_inputs_complete": True,
            "regenerated_features_and_refitted_trfs_complete": True,
        },
    }


def test_manifest_rejects_mixed_feature_versions():
    manifest = compatible_manifest()
    manifest["versions"]["trf_feature_version"] = "historical"
    problems = validate_input_manifest(manifest, require_analysis_ready=True)
    assert any("must not be mixed" in problem for problem in problems)


def test_manifest_readiness_gate_lists_every_unapproved_stream_c_setting():
    manifest = compatible_manifest()
    manifest["status"] = "pending"
    for key in manifest["approvals"]:
        manifest["approvals"][key] = False
    problems = validate_input_manifest(manifest, require_analysis_ready=True)
    assert "manifest status is not analysis_ready" in problems
    assert sum(problem.startswith("approvals.") for problem in problems) == 5


def test_approved_stream_c_domain_must_equal_configured_domain():
    approved = {
        signal: {"start_s": -0.1, "stop_s": 0.2}
        for signal in (
            "erp_voltage",
            "log_alpha_power",
            "log_beta_power",
        )
    }
    bundle = SimpleNamespace(
        epoch_time_seconds=np.asarray([-0.2, -0.1, 0.0, 0.1, 0.2]),
        manifest={
            "approved_settings": {
                "epoch_sampled_extent_seconds": [-0.2, 0.2],
                "statistical_time_masks": approved,
                "artifact_policy": {"name": "approved-policy-v1"},
            }
        },
    )
    configured = {
        "statistical_time_masks": {key: dict(value) for key, value in approved.items()}
    }
    validate_approved_settings(bundle, configured)
    configured["statistical_time_masks"]["erp_voltage"]["stop_s"] = 0.1
    with pytest.raises(ValueError, match="differs from approved"):
        validate_approved_settings(bundle, configured)


def test_approved_half_open_mask_excludes_time_zero_exactly():
    times = np.arange(-141, 33, dtype=float) / 64
    indices = _time_indices(
        times,
        {
            "start_s": -2.0,
            "stop_s": 0.0,
            "interval": "left_closed_right_open",
        },
    )
    np.testing.assert_array_equal(times[indices], np.arange(-128, 0) / 64)
    assert indices.size == 128


def test_scaling_is_one_global_fixed_transform():
    metadata = pd.DataFrame(
        {
            "latency": [0.0, 1.0, 2.0, 3.0],
            "log_self_duration": [2.0, 2.5, 4.0, 7.0],
            "log_other_duration": [-1.0, 0.0, 2.0, 8.0],
            "run": [1, 2, 7, 8],
            "time_within_run": [10.0, 20.0, 40.0, 90.0],
        }
    )
    scaled, constants = scale_continuous_predictors(metadata)
    for term in FIXED_TERMS:
        assert scaled[term].mean() == pytest.approx(0.0, abs=1e-14)
        assert scaled[term].std(ddof=0) == pytest.approx(1.0)
    second, second_constants = scale_continuous_predictors(
        metadata, constants={key: asdict(value) for key, value in constants.items()}
    )
    pd.testing.assert_frame_equal(scaled, second)
    assert constants == second_constants


def test_shared_schedule_exactly_matches_installed_lmeeeg_rng_order():
    from lmeeeg.backends.correction._regression import permute_within_groups

    subjects = np.asarray(["s1", "s1", "s1", "s2", "s2", "s3", "s3"])
    schedules = shared_within_subject_schedules(subjects, n_resamples=5, seed=81)
    codes, _ = pd.factorize(subjects, sort=True)
    values = np.arange(len(subjects), dtype=float)[:, None]
    rng = np.random.default_rng(81)
    for schedule in schedules:
        native = permute_within_groups(values, codes, rng)[:, 0]
        np.testing.assert_array_equal(values[schedule, 0], native)
        assert np.all(subjects[schedule] == subjects)


def test_tfce_call_matches_installed_lmeeeg_native_observed_path():
    from lmeeeg.backends.correction.mne_tfce_backend import MNETFCorrectionBackend

    channels = ("Cz", "Pz")
    spatial, _ = build_spatial_adjacency(
        channels, {"kind": "explicit_edges", "edges": [["Cz", "Pz"]]}
    )
    prepared = _prepare_tfce_adjacency(spatial, n_channels=2, n_times=3)
    statistic = np.asarray([[0.0, 1.1, 2.0], [-0.4, -1.5, -2.2]])
    ours = mne_two_sided_tfce(
        statistic,
        prepared_adjacency=prepared,
        threshold={"start": 0.0, "step": 0.2},
    )

    # The installed backend calls the same MNE operation on a time-major flat map.
    from mne.stats.cluster_level import _find_clusters

    _, native = _find_clusters(
        statistic.T.ravel(),
        threshold={"start": 0.0, "step": 0.2},
        tail=0,
        adjacency=prepared,
    )
    native = np.asarray(native).reshape(3, 2).T
    np.testing.assert_allclose(ours, native, rtol=0, atol=0)
    assert MNETFCorrectionBackend.__module__.startswith("lmeeeg.")


def test_joint_primitives_reproduce_native_lmeeeg_effect_null_distribution():
    from lmeeeg import permute_fixed_effect
    from lmeeeg.backends.correction._regression import (
        compute_effect_t_statistics,
        prepare_effect_regression,
    )
    from lmeeeg.core.design import build_design_spec

    rng = np.random.default_rng(19)
    metadata = pd.DataFrame(
        {
            "subject_id": np.repeat(["s3", "s1", "s2"], 4),
            "latency": rng.normal(size=12),
            "nuisance": rng.normal(size=12),
        }
    )
    design = build_design_spec(
        metadata,
        "y ~ latency + nuisance + (1|subject_id)",
        {"latency": "numeric", "nuisance": "numeric", "subject_id": "group"},
    )
    marginal_eeg = rng.normal(size=(12, 2, 2))
    fit = SimpleNamespace(design_spec=design, marginal_eeg=marginal_eeg)
    spatial, _ = build_spatial_adjacency(
        ("Cz", "Pz"), {"kind": "explicit_edges", "edges": [["Cz", "Pz"]]}
    )
    native = permute_fixed_effect(
        fit,
        effect="latency",
        correction="tfce",
        n_permutations=5,
        seed=220,
        tail=0,
        threshold={"start": 0.0, "step": 0.2},
        adjacency=spatial,
        verbose=False,
    )

    prepared = prepare_effect_regression(fit, "latency")
    tfce_adjacency = _prepare_tfce_adjacency(spatial, n_channels=2, n_times=2)
    observed_t = compute_effect_t_statistics(
        prepared["y_residualized"],
        prepared["effect_residualized"],
        prepared["effect_sum_squares"],
        prepared["degrees_of_freedom"],
    ).reshape(2, 2)
    ours_observed = mne_two_sided_tfce(
        observed_t,
        prepared_adjacency=tfce_adjacency,
        threshold={"start": 0.0, "step": 0.2},
    )
    schedules = shared_within_subject_schedules(
        metadata["subject_id"], n_resamples=5, seed=220
    )
    ours_null = []
    for schedule in schedules:
        statistic = compute_effect_t_statistics(
            prepared["y_residualized"][schedule],
            prepared["effect_residualized"],
            prepared["effect_sum_squares"],
            prepared["degrees_of_freedom"],
        ).reshape(2, 2)
        scores = mne_two_sided_tfce(
            statistic,
            prepared_adjacency=tfce_adjacency,
            threshold={"start": 0.0, "step": 0.2},
        )
        ours_null.append(np.max(np.abs(scores)))

    np.testing.assert_allclose(ours_observed, native.observed_statistic, rtol=0, atol=0)
    np.testing.assert_allclose(ours_null, native.null_distribution, rtol=0, atol=0)
