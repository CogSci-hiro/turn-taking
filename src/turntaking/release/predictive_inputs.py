"""Bind the frozen predictive recipes to a clean source build's inputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np
import pandas as pd

from turntaking.release.contract import (
    sha256_file,
    verify_resolved_config,
    verify_source_product,
)
from turntaking.revision_statistics.separate_candidate_prediction import (
    ACT_LEVELS,
    SIGNALS,
    CoreInputs,
    load_yaml,
)


def load_prediction_core(path: Path, release_root: Path) -> CoreInputs:
    config_hash = verify_resolved_config(release_root, path)
    config = load_yaml(path)
    if config["role"] != "exploratory_separate_candidate_predictive_comparison":
        raise ValueError(f"Incorrect predictive recipe: {path}")
    paths = {name: Path(value) for name, value in config["paths"].items() if value is not None}
    hashes = {
        key: verify_source_product(release_root, stage, paths[key])
        for key, stage in {
            "cohort_manifest": "epochs",
            "feature_table": "epochs_and_freeze",
            "feature_checksums": "epochs_and_freeze",
            "feature_provenance": "epochs_and_freeze",
            "speech_act_mapping": "epochs_and_freeze",
            "stream_a_execution_manifest": "main_trf",
            "stream_a_fold_manifest": "main_trf",
        }.items()
    }
    hashes["source_comparison_config"] = config_hash
    hashes["stream_a_config"] = verify_resolved_config(release_root, paths["stream_a_config"])

    cohort = load_yaml(paths["cohort_manifest"])
    if cohort["status"] != "analysis_ready":
        raise ValueError("Same-build epoch handoff is not analysis_ready")
    for key in ("paired_epochs_h5", "paired_event_metadata_csv"):
        member = Path(cohort["paths"][key])
        hashes[key] = verify_source_product(release_root, "epochs", member)
        if hashes[key] != cohort["expected_sha256"][key]:
            raise ValueError(f"Epoch handoff hash mismatch for {member}")
    metadata = pd.read_csv(cohort["paths"]["paired_event_metadata_csv"], low_memory=False)
    ids = metadata.event_id.astype(str).tolist()
    features = pd.read_csv(paths["feature_table"], low_memory=False)
    speech = pd.read_csv(paths["speech_act_mapping"], low_memory=False)
    if len(ids) != 12017 or len(set(ids)) != 12017:
        raise ValueError("Same-build epochs do not contain the 12,017 unique events")
    if any(table.event_id.astype(str).tolist() != ids for table in (features, speech)):
        raise ValueError("Same-build linguistic features and speech acts must match epoch event order")
    if not features.self_act_group.equals(speech.self_act_group) or not speech.self_act_group.isin(ACT_LEVELS).all():
        raise ValueError("Linguistic features disagree with the frozen speech-act mapping")
    checksums = pd.read_csv(paths["feature_checksums"])
    row = checksums.loc[checksums.relative_path.eq("features/event_linguistic_features_12017.csv")]
    feature_provenance = json.loads(paths["feature_provenance"].read_text())
    if len(row) != 1 or row.iloc[0].sha256 != hashes["feature_table"]:
        raise ValueError("Same-build feature table disagrees with its checksum ledger")
    if feature_provenance["version"] != config["versions"]["feature_package"]:
        raise ValueError("Same-build linguistic feature version differs")
    for column in (
        "content_word_count", "total_surprisal", "mean_surprisal",
        "first_lexical_word_surprisal", "mean_dependency_length",
    ):
        metadata[column] = features[column].to_numpy()
    metadata["self_act_group"] = speech.self_act_group.astype(str).to_numpy()

    execution = pd.read_csv(paths["stream_a_execution_manifest"], sep="\t", dtype=str).fillna("")
    execution = execution.loc[execution.participant_execution_status.eq("ready")].copy()
    execution["run"] = pd.to_numeric(execution.run, errors="raise").astype(int)
    keys = ["subject_id", "run"]
    cohort_runs = set(metadata[keys].itertuples(index=False, name=None))
    runs = set(execution[keys].itertuples(index=False, name=None))
    if len(execution) != 243 or len(runs) != 243 or runs != cohort_runs or execution.subject_id.nunique() != 31:
        raise ValueError("Same-build TRF run keys differ from the frozen epoch cohort")
    folds = pd.read_csv(paths["stream_a_fold_manifest"])
    folds = folds.loc[folds.status.eq("complete")]
    if len(folds) != 729 or set(folds[[*keys, "signal"]].itertuples(index=False, name=None)) != {
        (subject, run, signal) for subject, run in runs for signal in SIGNALS
    }:
        raise ValueError("Same-build TRF handoff must cover every run and signal exactly once")
    for key in ("feature_version", "trf_output_version"):
        expected = config["versions"]["trf_feature_version" if key == "feature_version" else key]
        if set(folds[key]) != {expected}:
            raise ValueError(f"Same-build TRF {key} mismatch")

    h5_path = Path(cohort["paths"]["paired_epochs_h5"])
    with h5py.File(h5_path, "r") as handle:
        channels = tuple(handle["channel_names"].asstr()[:])
        times = np.asarray(handle["epoch_time_seconds"], float)
        indices = np.flatnonzero(handle["statistical_time_mask"][:])
        if handle["adjusted"].shape != (3, 12017, 64, 174):
            raise ValueError("Unexpected adjusted epoch array dimensions")
        if tuple(handle["outcome_names"].asstr()[:]) != SIGNALS:
            raise ValueError("Same-build adjusted epoch signal order differs")
        if handle["event_ids"].asstr()[:].tolist() != ids:
            raise ValueError("Same-build epoch event order differs")
        if len(channels) != 64 or len(set(channels)) != 64:
            raise ValueError("Same-build epoch channels must be unique")
        if not np.array_equal(times[indices], np.arange(-128, 0) / 64):
            raise ValueError("Expected the native [-2, 0) statistical time grid")
        if not np.asarray(handle["valid_lag_mask"][:, :, indices], bool).all():
            raise ValueError("The statistical time grid is not valid for all adjusted epochs")

    config["release_source_hashes"] = hashes
    return CoreInputs(
        path, config, paths["output_root"], cohort, metadata, h5_path, features,
        load_yaml(paths["stream_a_config"]), execution, channels, times[indices], indices,
    )


def load_power_comparison(
    config_path: Path, config: Mapping[str, Any], signal: str,
) -> tuple[CoreInputs, Mapping[str, Any], dict[str, str]]:
    paths = config["paths"]
    root = Path(paths["source_release_root"])
    core = load_prediction_core(Path(paths["source_comparison_config"]), root)
    hashes = core.config["release_source_hashes"]
    hashes.update({
        key: verify_source_product(root, stage, Path(paths[key]))
        for key, stage in {
            "step1_manifest": "step1",
            "partner_handoff": "epochs_and_freeze",
            "partner_metadata": "epochs_and_freeze",
        }.items()
    })
    handoff = json.loads(Path(paths["partner_handoff"]).read_text())
    if (
        handoff["step1_manifest_sha256"] != hashes["step1_manifest"]
        or handoff["event_metadata_sha256"] != hashes["partner_metadata"]
        or Path(handoff["event_metadata"]).resolve() != Path(paths["partner_metadata"]).resolve()
    ):
        raise ValueError("Same-build partner metadata disagrees with its handoff")
    partner = pd.read_csv(paths["partner_metadata"], low_memory=False)
    metadata = core.metadata
    if partner.event_id.astype(str).tolist() != metadata.event_id.astype(str).tolist():
        raise ValueError("Same-build partner metadata is not aligned to epoch events")
    if not partner.partner_speech_act.isin(ACT_LEVELS).all():
        raise ValueError("Partner speech-act category outside the frozen levels")
    for column in ("latency", "log_other_duration", "run", "time_within_run"):
        if not np.allclose(metadata[column], partner[column], rtol=0, atol=1e-12):
            raise ValueError(f"Same-build partner metadata differs on {column}")
    metadata["partner_speech_act"] = partner.partner_speech_act.astype(str).to_numpy()
    metadata["partner_speech_fraction"] = pd.to_numeric(partner.partner_speech_fraction, errors="raise")

    folds = pd.read_csv(core.config["paths"]["stream_a_fold_manifest"])
    targets = folds.loc[folds.status.eq("complete") & folds.signal.eq(signal), [
        "subject_id", "run", "heldout_path", "heldout_sha256",
    ]].rename(columns={"heldout_path": "saved_target_path", "heldout_sha256": "saved_target_sha256"})
    trf_root = (root / "upstream/trf/main/v1").resolve()
    for path in targets.saved_target_path:
        if not Path(path).resolve().is_relative_to(trf_root):
            raise ValueError(f"TRF target is outside the same-build run: {path}")
    core.stream_a_manifest = core.stream_a_manifest.merge(
        targets, on=["subject_id", "run"], validate="one_to_one",
    )
    hashes["source_input_adapter"] = sha256_file(Path(__file__))
    core.config_path = config_path
    core.output_root = Path(paths["output_root"])
    return core, config, hashes


def read_adjusted_power(core: CoreInputs, signal_index: int) -> np.ndarray:
    """Apply the historical recovery store's float32 extraction to this build's epochs."""
    with h5py.File(core.h5_path, "r") as handle:
        values = np.asarray(
            handle["adjusted"][signal_index:signal_index + 1, :, :, core.stat_indices],
            dtype=np.float32,
        )
    if values.shape != (1, len(core.metadata), len(core.channels), len(core.times)) or not np.isfinite(values).all():
        raise ValueError("Same-build adjusted power targets are incomplete")
    return values


def run_power_comparison(config_path: str, analysis: Any, aggregate: Any) -> dict[str, Any]:
    path = Path(config_path)
    config = load_yaml(path)
    if not config["paths"].get("source_release_root"):
        raise ValueError("source-build requires a resolved source configuration")
    frozen = Path(config["paths"]["output_root"]) / "frozen"
    if not (frozen / "comparison_manifest.json").is_file():
        if not (frozen / "preflight_summary.json").is_file():
            analysis.preflight(path)
        if not (frozen / "runtime_benchmark.json").is_file():
            analysis.benchmark(path)
        analysis.freeze_protocol(path)
    analysis.run(path)
    analysis.run(path)
    aggregate(str(path))
    return analysis.verify(path)
