"""Source-route checks using synthetic data and freshly written stage receipts."""

import hashlib
import json
from pathlib import Path

import h5py
import mne
import numpy as np
import pandas as pd
import pytest
import yaml

from turntaking.release.acquisition_cohort import validate_acquisition_cohort
from turntaking.release.contract import (
    _assert_source_config_paths,
    load_release_config,
    materialize_frozen_configs,
    run_stage,
    sha256_file,
    source_handoffs,
    source_products,
)
from turntaking.release.predictive_inputs import load_power_comparison, read_adjusted_power
from turntaking.revision import figure5_self_speech_act_voltage_followup as figure5
from turntaking.revision import supplementary_figure_s4_primary_joint_grid as s4


ROOT = Path(__file__).resolve().parents[1]


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _receipt(root, stage, paths):
    _json(root / f"workflow/sources/{stage}.json", {
        "route": "sources", "stage": stage, "status": "passed", "products": [],
        "handoffs": [
            {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}
            for path in paths
        ],
    })


def _resolved(root, config):
    config.parent.mkdir(parents=True, exist_ok=True)
    manifest = root / "resolved_configs/MANIFEST.json"
    value = json.loads(manifest.read_text()) if manifest.is_file() else {"files": []}
    value["files"].append({"path": str(config), "sha256": sha256_file(config)})
    _json(manifest, value)


def test_source_config_resolution_keeps_all_manuscript_products(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    for key in ("SOURCE_ROOT", "PRETRAINED_ICA_ROOT", "MODEL_ROOT", "CACHE_ROOT"):
        monkeypatch.setenv(f"TURNTAKING_{key}", str(tmp_path / key))
    config = yaml.safe_load((ROOT / "configs/release_v1.yaml").read_text())
    config["release"]["paths"]["output_root"] = str(tmp_path / "build")
    selection = tmp_path / "site" / "turn_v1_site_bindings.json"
    _json(selection, {"schema_version": 1, "selection": {}, "config_overrides": {}})
    config["release"]["site_bindings"] = {"path": str(selection), "sha256": sha256_file(selection)}
    path = tmp_path / "release.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    release = load_release_config(path, route="sources")["release"]
    materialized = materialize_frozen_configs(path, route="sources")
    _assert_source_config_paths(release, list(map(str, materialized)))
    products = source_products(release)
    assert sum(map(len, products.values())) == 130
    assert products["acquisition"] == ["tables/acquisition_cohort.json"]
    assert products["release"] == ["MANUSCRIPT_PRODUCTS.json"]
    assert all(
        artifact.get("schema") != "turn_acquisition_cohort_v1"
        for artifact in release["artifacts"]["sources"]["preflight"]
    )
    assert "observed_checkpoint_index.json" in {
        Path(name).name for name in source_handoffs(release)["primary_statistics"]
    }

    indirect = next(p for p in materialized if p.name == "stream_d_separate_candidate_prediction_v1.yaml")
    payload = yaml.safe_load(indirect.read_text())
    payload["paths"]["feature_table"] = "results/other_run/feature_table.csv"
    indirect.write_text(yaml.safe_dump(payload))
    with pytest.raises(RuntimeError, match="other_run"):
        _assert_source_config_paths(release, list(map(str, materialized)))


def test_acquisition_validation_rejects_pending_and_tampered_records(tmp_path):
    path = tmp_path / "acquisition_cohort.json"
    _json(path, {"schema_version": 1, "approval": {"status": "pending"}})
    with pytest.raises(ValueError, match="custodian approval"):
        validate_acquisition_cohort(path)

    evidence = tmp_path / "test-approval.txt"
    evidence.write_text("Synthetic validator fixture")
    payload = {
        "recruitment": {
            "participants_enrolled": 4, "dyads_enrolled": 2, "demographics_n": 4,
            "male_n": 2, "left_handed_n": 1, "age_mean_years": 21.5, "age_sd_years": 2.0,
            "compensation_amount": 35, "compensation_currency": "EUR",
            "eligibility_consent_and_ethics": "Fixture only",
        },
        "acquisition": {
            "eeg_participants": 3, "eeg_dyads": 2, "audio_participants": 4, "audio_dyads": 2,
            "recording_exclusions": [{"modality": "eeg", "participants": 1, "reason": "Fixture"}],
            "scope_and_missing_recordings": "Fixture only",
        },
        "protocol": {
            "eeg_channels": 64, "emg_channels": 2, "eeg_sampling_hz": 2048,
            "audio_sampling_hz": 48000, "audio_bit_depth": 16, "conversation_blocks": 8,
            "conversation_block_seconds": 240, "rest_block_seconds": 60,
            "equipment_task_and_recording": "Fixture only",
        },
        "sources": {key: "synthetic" for key in ("recruitment", "acquisition", "protocol")},
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    value = {
        "schema_version": 1, **payload,
        "approval": {
            "status": "approved", "custodian": "Test custodian", "approved_on": "2026-01-01",
            "evidence_file": evidence.name, "evidence_sha256": sha256_file(evidence),
            "approved_payload_sha256": digest,
        },
    }
    _json(path, value)
    assert validate_acquisition_cohort(path)["actual_sha256"] == sha256_file(path)
    value["recruitment"]["age_mean_years"] = 20.0
    _json(path, value)
    with pytest.raises(ValueError, match="payload SHA-256"):
        validate_acquisition_cohort(path)
    evidence.write_text("Replaced evidence")
    with pytest.raises(ValueError, match="evidence does not match"):
        validate_acquisition_cohort(path)


def test_source_acquisition_is_independent_and_packaging_revalidates_approval(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "build"
    config = tmp_path / "release.yaml"
    record = tmp_path / "site" / "acquisition_cohort.json"
    (tmp_path / "products.yaml").write_text(
        "acquisition: [tables/acquisition_cohort.json]\nrelease: [MANUSCRIPT_PRODUCTS.json]\n"
    )
    config.write_text(yaml.safe_dump({"release": {
        "schema_version": 1,
        "paths": {"output_root": str(output), "source_root": str(record.parent)},
        "products_manifest": "products.yaml",
        "artifacts": {"sources": {"acquisition": [{
            "path": str(record), "schema": "turn_acquisition_cohort_v1",
        }]}},
    }}))
    markers = output / "workflow/sources"
    assert run_stage(config, "sources", "preflight", markers / "preflight.json")["status"] == "passed"
    for stage in ("acquisition", "release"):
        with pytest.raises(RuntimeError, match="sources/acquisition"):
            run_stage(config, "sources", stage, markers / f"{stage}.json")
    _json(record, {"schema_version": 1, "approval": {"status": "pending"}})
    for stage in ("acquisition", "release"):
        with pytest.raises(ValueError, match="custodian approval"):
            run_stage(config, "sources", stage, markers / f"{stage}.json")
    assert not (output / "tables/acquisition_cohort.json").exists()
    assert not (output / "MANUSCRIPT_PRODUCTS.json").exists()


def test_adjusted_power_uses_exact_signal_and_preonset_values(tmp_path):
    import types

    path = tmp_path / "epochs.h5"
    adjusted = np.arange(3 * 4 * 2 * 6).reshape(3, 4, 2, 6).astype(np.float64) + 0.125
    with h5py.File(path, "w") as file:
        file["adjusted"] = adjusted
        file["original"] = adjusted + 500
    core = types.SimpleNamespace(
        h5_path=path, metadata=list(range(4)), channels=("one", "two"),
        times=(-3 / 64, -2 / 64, -1 / 64), stat_indices=np.array([2, 3, 4]),
    )
    for index in (1, 2):
        np.testing.assert_array_equal(
            read_adjusted_power(core, index),
            adjusted[index:index + 1, :, :, 2:5].astype(np.float32),
        )


def test_power_comparison_uses_same_build_epoch_and_fold_identities(tmp_path):
    root = tmp_path / "upstream"
    epochs = root / "epochs/v1"
    trf = root / "trf/main/v1"
    features = root / "linguistic"
    for path in (epochs, trf, features):
        path.mkdir(parents=True)
    keys = [(f"person{p}", run) for p in range(31) for run in range(1, 8 + (p < 26))]
    assert len(keys) == 243
    metadata = pd.DataFrame.from_records(
        [keys[i % len(keys)] for i in range(12017)], columns=["subject_id", "run"],
    ).assign(
        event_id=[f"event{i}" for i in range(12017)],
        latency=-0.1, log_other_duration=0.1, time_within_run=0.5,
    )
    metadata_csv = epochs / "paired_event_metadata.csv"
    metadata.to_csv(metadata_csv, index=False)
    h5_path = epochs / "paired_epochs.h5"
    with h5py.File(h5_path, "w") as file:
        string = h5py.string_dtype("utf-8")
        file.create_dataset("event_ids", data=metadata.event_id.to_numpy(object), dtype=string)
        file.create_dataset("channel_names", data=np.arange(64).astype(str).astype(object), dtype=string)
        signals = ("erp_voltage", "log_alpha_power", "log_beta_power")
        file.create_dataset("outcome_names", data=np.asarray(signals, dtype=object), dtype=string)
        times = np.arange(-141, 33) / 64
        file["epoch_time_seconds"] = times
        file["statistical_time_mask"] = (times >= -2) & (times < 0)
        file.create_dataset("valid_lag_mask", shape=(3, 12017, 174), dtype=bool, fillvalue=True)
        file.create_dataset("adjusted", shape=(3, 12017, 64, 174), dtype="f4")
    cohort_path = epochs / "stream_d_lmeeeg_input_manifest.yaml"
    cohort_csv = {"paired_epochs_h5": h5_path, "paired_event_metadata_csv": metadata_csv}
    cohort_path.write_text(yaml.safe_dump({
        "status": "analysis_ready",
        "paths": {name: str(path) for name, path in cohort_csv.items()},
        "expected_sha256": {name: sha256_file(path) for name, path in cohort_csv.items()},
    }))
    _receipt(tmp_path, "epochs", [cohort_path, *cohort_csv.values()])
    feature_table = features / "event_linguistic_features_12017.csv"
    speech = metadata[["event_id"]].assign(self_act_group="FPP")
    speech.assign(
        content_word_count=4, total_surprisal=6, mean_surprisal=1.5,
        first_lexical_word_surprisal=1, mean_dependency_length=2,
    ).to_csv(feature_table, index=False)
    feature_checksums = features / "output_checksums.csv"
    pd.DataFrame([{
        "relative_path": "features/event_linguistic_features_12017.csv", "sha256": sha256_file(feature_table),
    }]).to_csv(feature_checksums, index=False)
    feature_provenance = features / "provenance.json"
    _json(feature_provenance, {"version": "stream_b_linguistic_predictors_v2"})
    mapping = features / "mapping.csv"
    speech.to_csv(mapping, index=False)
    step1 = tmp_path / "step1.json"
    _json(step1, {"synthetic": True})
    _receipt(tmp_path, "step1", [step1])
    partner = features / "partner.csv"
    metadata.assign(partner_speech_act="SPP", partner_speech_fraction=0.2).to_csv(partner, index=False)
    partner_handoff = features / "handoff.json"
    _json(partner_handoff, {
        "event_metadata": str(partner), "event_metadata_sha256": sha256_file(partner),
        "step1_manifest_sha256": sha256_file(step1),
    })
    _receipt(tmp_path, "epochs_and_freeze", [feature_table, feature_checksums, feature_provenance, mapping, partner, partner_handoff])

    execution = trf / "execution_manifest.tsv"
    pd.DataFrame(keys, columns=["subject_id", "run"]).assign(
        participant_execution_status="ready",
    ).to_csv(execution, index=False, sep="\t")
    fold_manifest = trf / "fold_manifest.csv"
    pd.DataFrame([
        {
            "subject_id": subject, "run": run, "signal": signal, "status": "complete",
            "feature_version": "stream_b_lm_regeneration_v1",
            "trf_output_version": "stream_a_cohort_lm_regenerated_v1",
            "heldout_path": str(trf / subject / f"{signal}-run-{run}.npz"),
            "heldout_sha256": "a" * 64,
        }
        for subject, run in keys for signal in signals
    ]).to_csv(fold_manifest, index=False)
    _receipt(tmp_path, "main_trf", [execution, fold_manifest])
    trf_config = tmp_path / "resolved_configs/trf.yaml"
    trf_config.parent.mkdir(exist_ok=True)
    trf_config.write_text("cohort_refit: {}\n")
    _resolved(tmp_path, trf_config)
    comparison = tmp_path / "resolved_configs/separate_candidates.yaml"
    comparison.write_text(yaml.safe_dump({
        "role": "exploratory_separate_candidate_predictive_comparison",
        "paths": {
            "cohort_manifest": str(cohort_path), "feature_table": str(feature_table),
            "feature_checksums": str(feature_checksums), "feature_provenance": str(feature_provenance),
            "speech_act_mapping": str(mapping), "stream_a_config": str(trf_config),
            "stream_a_execution_manifest": str(execution), "stream_a_fold_manifest": str(fold_manifest),
            "output_root": str(tmp_path / "unused"),
        },
        "versions": {
            "feature_package": "stream_b_linguistic_predictors_v2",
            "trf_feature_version": "stream_b_lm_regeneration_v1",
            "trf_output_version": "stream_a_cohort_lm_regenerated_v1",
        },
    }))
    _resolved(tmp_path, comparison)
    config = {"paths": {
        "source_release_root": str(tmp_path), "source_comparison_config": str(comparison),
        "step1_manifest": str(step1), "partner_handoff": str(partner_handoff),
        "partner_metadata": str(partner), "output_root": str(tmp_path / "comparison"),
        "recovery_target_store": str(tmp_path / "missing-historical-targets.h5"),
    }}
    for signal in signals[1:]:
        core, _, hashes = load_power_comparison(comparison, config, signal)
        assert core.metadata.event_id.tolist() == metadata.event_id.tolist()
        assert core.metadata.partner_speech_act.eq("SPP").all()
        assert core.h5_path == h5_path
        assert core.stream_a_manifest.saved_target_path.str.contains(signal).all()
        assert len(core.stream_a_manifest) == 243
        assert hashes["paired_epochs_h5"] == sha256_file(h5_path)
    metadata.iloc[::-1].to_csv(partner, index=False)
    with pytest.raises(ValueError, match="verified source product"):
        load_power_comparison(comparison, config, signals[1])


def test_figure5_checks_same_build_two_df_map(tmp_path):
    config = yaml.safe_load((ROOT / "configs/revision/figure5_self_speech_act_voltage_followup_v4_requested_times.yaml").read_text())
    config_path = tmp_path / "resolved_configs/figure5.yaml"
    root = tmp_path / "analyses/self_act_linguistic_voltage_followup/v2/part_a"
    root.mkdir(parents=True)
    analysis_config = tmp_path / "resolved_configs/followup.yaml"
    analysis_config.parent.mkdir()
    analysis_config.write_text((ROOT / "configs/revision/self_act_linguistic_voltage_followup_v1.yaml").read_text())
    _resolved(tmp_path, analysis_config)
    config["paths"].update(
        source_release_root=str(tmp_path), input_root=str(root),
        output_root=str(tmp_path / "figure5"),
        analysis_config=str(analysis_config), earlier_joint_plotter=str(ROOT / config["paths"]["earlier_joint_plotter"]),
        earlier_joint_reference=None, recovered_input_root=None, recovery_path_mapping=None,
    )
    config["inputs"]["post_fit_note"] = None
    identity = config["analysis_identity"]
    tested = identity["tested_columns"]
    columns = [
        "Intercept", "log_other_duration", "partner_speech_act[T.SPP]",
        "partner_speech_act[T.MISC/other]", "partner_speech_act[T.Mixed]",
        "partner_speech_act[T.Unknown/unresolved]", "partner_speech_fraction", "run",
        "time_within_run", *tested, *identity["unrestricted_self_columns"],
    ]
    restriction = np.eye(13)[[9, 10]]
    frozen = {
        "counts": {"events": 12017, "participants": 31, "dyads": 17},
        "design_shape": [12017, 13], "design_rank": 13, "design_columns": columns,
        "tested_indices": [9, 10], "restriction_rank": 2,
        "tested_columns": tested, "unrestricted_columns": identity["unrestricted_self_columns"],
        "restriction": restriction.tolist(),
    }
    _json(root / "frozen_analysis.json", frozen)
    _json(root / "verification.json", {"passed": True})
    _json(root.parent / "verification_summary.json", {"part_a": {"passed": True}})
    (root.parent / "FINAL_REPORT.md").write_text("minimum corrected p=0.00399202; 834 nodes at p≤.05")
    pd.DataFrame(restriction, columns=columns).assign(
        restriction=["SPP_vs_FPP", "MISC_other_vs_FPP"]
    ).set_index("restriction").to_csv(root / "restriction_matrix.csv")
    pd.DataFrame([{
        "test": "self_SPP_and_MISC_other_versus_self_FPP_joint_omnibus",
        "restriction_df": 2, "significant_nodes": 834, "minimum_corrected_p": 2 / 501,
    }]).to_csv(root / "omnibus_result.csv", index=False)
    np.savez(
        root / "dyad_rademacher_schedule_500.npz", signs=np.ones((500, 17), np.int8),
        dyad_labels=np.arange(17).astype(str), seed=202610078,
    )
    tfce = np.zeros((64, 128))
    tfce.flat[:834] = 2.0
    np.savez(
        root / "final_maps.npz", channel_names=np.asarray(mne.channels.make_standard_montage("biosemi64").ch_names),
        time_seconds=np.arange(-128, 0) / 64, tested_columns=np.asarray(tested),
        coefficients_microvolts=np.ones((2, 64, 128)), observed_wald_over_2=tfce,
        observed_upper_tail_tfce=tfce, corrected_p=np.where(tfce > 0, 2 / 501, 1),
        null_maxima=np.r_[np.ones(499), 3], completed_resamples=500, planned_resamples=500,
    )
    inputs = [p for k, p in figure5._input_paths(config, config_path).items() if k not in {"analysis_config", "earlier_joint_plotter"}]
    _receipt(tmp_path, "speech_act_followup", inputs)
    bundle, verification = figure5.load_verified_bundle(config, config_path)
    assert verification["analysis_identity"]["restriction_df"] == 2
    assert int(bundle["significant"].sum()) == 834
    config["plot"]["dpi"] = 72
    config_path.write_text(yaml.safe_dump(config))
    figure5.run(config_path)
    assert figure5.verify_saved_outputs(config_path)["status"] == "passed"

    frozen["restriction_rank"] = 4
    _json(root / "frozen_analysis.json", frozen)
    with pytest.raises(ValueError, match="verified source product"):
        figure5.load_verified_bundle(config, config_path)
    _receipt(tmp_path, "speech_act_followup", inputs)
    with pytest.raises(ValueError, match="restriction_rank_two"):
        figure5.load_verified_bundle(config, config_path)


def test_s4_checks_same_build_four_contrast_maps(tmp_path):
    config = yaml.safe_load((ROOT / "configs/revision/supplementary_figure_s4_primary_joint_grid_v1.yaml").read_text())
    config_path = tmp_path / "resolved_configs/s4.yaml"
    plots = []
    for figure in ("figure5", "figure6"):
        path = tmp_path / f"resolved_configs/{figure}.yaml"
        path.parent.mkdir(exist_ok=True)
        path.write_text("plot: {}\n")
        _resolved(tmp_path, path)
        plots.append(str(path))
    root = tmp_path / "analyses/revised_primary_lmeeeg/v1"
    root.mkdir(parents=True)
    config["paths"].update(
        source_release_root=str(tmp_path), source_root=str(root), shared_renderer=str(ROOT / config["paths"]["shared_renderer"]),
        output_root=str(tmp_path / "s4"),
        figure5_config=plots[0], figure6_config=plots[1],
        figure5_reference_root=None, figure6_reference_root=None,
    )
    tested = {
        "MD": ["log_self_duration"], "ML": ["latency"],
        "MA": [f"self_speech_act[T.{category}]" for category in ("SPP", "MISC/other", "Mixed", "Unknown/unresolved")],
    }
    frozen = {
        "counts": {"events": 12017, "participants": 31, "dyads": 17, "participant_runs": 243},
        "designs": {name: {"restriction_rank": len(terms), "tested_names": terms} for name, terms in tested.items()},
        "signature": "synthetic", "event_order_sha256": "synthetic",
    }
    _json(root / "frozen_analysis.json", frozen)
    _json(root / "provenance.json", {"synthetic": True})
    _json(root / "verification.json", {"passed": True})
    channels = np.asarray(mne.channels.make_standard_montage("biosemi64").ch_names)
    times = np.arange(-128, 0) / 64
    _json(root / "channel_names.json", channels.tolist())
    np.save(root / "statistical_times_s.npy", times)
    rows = []
    for target, signals in config["expected_corrected_nodes"].items():
        for signal, count in signals.items():
            p_values = np.ones((64, 128))
            p_values.flat[:count] = 0.02
            np.savez(
                root / f"final_maps__{target}__{signal}.npz",
                observed_statistic=np.repeat(np.linspace(0.1, 1, 64)[:, None], 128, axis=1),
                final_corrected_p=p_values,
                channel_names=channels, time_seconds=times, tested_names=tested[target],
                inference_status="completed_500", completed_resamples=500,
            )
            rows.append({"target": target, "signal": signal, "significant_nodes": count})
    pd.DataFrame(rows).to_csv(root / "target_signal_results.csv", index=False)
    _receipt(tmp_path, "primary_statistics", list(root.iterdir()))
    panels, _, _, _ = s4.load_verified_maps(config, config_path)
    assert list(panels) == list("ABCDEFGHI")
    assert int(panels["G"]["significant"].sum()) == 332
    config["status"] = "source_build_pending_visual"
    config["plot"]["dpi"] = 72
    config_path.write_text(yaml.safe_dump(config))
    s4.render(config_path)
    assert s4.verify_saved(config_path)["saved_output_verification"]["status"] == "passed"

    frozen["designs"]["MA"]["restriction_rank"] = 2
    _json(root / "frozen_analysis.json", frozen)
    _receipt(tmp_path, "primary_statistics", list(root.iterdir()))
    with pytest.raises(ValueError, match="Unexpected MA restriction rank"):
        s4.load_verified_maps(config, config_path)
