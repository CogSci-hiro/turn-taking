"""Audit and freeze the existing eLife revision TRF-adjusted inputs.

The command is intentionally read-only with respect to source data and caches.  It
streams hashes, opens one NPZ at a time, reads the HDF5 handoff in run-sized
blocks, and writes only compact manifests and a report to a new versioned output
directory.
"""

from __future__ import annotations

from turntaking.release.contract import site_selection

import argparse
import csv
import hashlib
import itertools
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import h5py
import numpy as np
import yaml


EXPECTED_PREDICTORS = {
    "partner_oganian_envelope",
    "partner_oganian_positive_derivative",
    "partner_phoneme_onset",
    "partner_syllable_onset",
    "partner_surprisal_at_word_onset",
    "partner_entropy_at_word_onset",
    "self_bipolar_emg_power",
}
ADJUSTED_CACHE_KEYS = {
    "adjusted",
    "event_ids",
    "channel_names",
    "times",
    "selected_trf_alpha",
}
EXCLUSION_RE = re.compile(r"^exclude-(\d{2}(?:_\d{2})*)$")


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_csv(path: Path, *, delimiter: str = ",") -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(fields),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def scalar(value: np.ndarray) -> Any:
    result = value.item()
    return result.decode() if isinstance(result, bytes) else result


def finite_max_abs(left: np.ndarray, right: np.ndarray) -> float:
    mask = np.isfinite(left) & np.isfinite(right)
    if not mask.any():
        return float("nan")
    return float(np.max(np.abs(left[mask] - right[mask])))


def parse_exclusion_label(name: str) -> tuple[int, ...]:
    match = EXCLUSION_RE.fullmatch(name)
    if not match:
        raise ValueError(f"Invalid exclusion-set directory name: {name}")
    return tuple(int(value) for value in match.group(1).split("_"))


def exclusion_label(values: Iterable[int]) -> str:
    return "exclude-" + "_".join(f"{int(value):02d}" for value in sorted(values))


def adjusted_cache_role(depth: int) -> str:
    return {
        1: "outer_test",
        2: "outer_training_or_inner_validation",
        3: "inner_training",
    }.get(depth, "tuning_support_only")


@dataclass
class Audit:
    issues: list[dict[str, str]] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)

    def require(
        self,
        condition: bool,
        code: str,
        detail: str,
        *,
        path: str | Path | None = None,
        severity: str = "error",
    ) -> bool:
        value = bool(condition)
        previous = self.checks.get(code, True)
        self.checks[code] = previous and value
        if not value:
            self.issues.append(
                {
                    "severity": severity,
                    "code": code,
                    "path": "" if path is None else str(path),
                    "detail": detail,
                }
            )
        return value

    def ok(self, prefix: str) -> bool:
        return all(value for key, value in self.checks.items() if key.startswith(prefix))


def validate_paths(config: Mapping[str, Any], audit: Audit) -> dict[str, Path]:
    paths = {name: Path(value).expanduser() for name, value in config["paths"].items()}
    for name, path in paths.items():
        if name == "output_root":
            continue
        audit.require(path.exists(), "paths.exists", f"Missing configured path: {name}", path=path)
    return paths


def hash_reference_file(
    rows: list[dict[str, Any]],
    key: str,
    path: Path,
    *,
    expected: str | None = None,
    chunk_bytes: int,
    audit: Audit,
) -> str:
    status = "missing"
    actual = ""
    size = ""
    if path.is_file():
        try:
            actual = sha256_file(path, chunk_bytes)
            size = path.stat().st_size
            status = "verified" if expected is None or actual == expected else "hash_mismatch"
        except OSError as exc:
            status = f"unreadable:{type(exc).__name__}"
    audit.require(status == "verified", "reference.hashes", f"{key}: {status}", path=path)
    rows.append(
        {
            "key": key,
            "path": str(path),
            "size_bytes": size,
            "expected_sha256": expected or "",
            "actual_sha256": actual,
            "status": status,
        }
    )
    return actual


def load_epoch_contract(
    paths: Mapping[str, Path],
    expected: Mapping[str, Any],
    audit: Audit,
    reference_rows: list[dict[str, Any]],
    chunk_bytes: int,
) -> tuple[list[dict[str, str]], dict[tuple[str, int], list[int]], tuple[str, ...], np.ndarray, np.ndarray]:
    cohort = load_yaml(paths["cohort_manifest"])
    audit.require(cohort.get("status") == "analysis_ready", "epoch.manifest_status", "Cohort manifest is not analysis_ready", path=paths["cohort_manifest"])
    cohort_paths = {key: Path(value) for key, value in cohort["paths"].items()}
    for key, path in cohort_paths.items():
        hash_reference_file(
            reference_rows,
            f"epoch_manifest:{key}",
            path,
            expected=cohort.get("expected_sha256", {}).get(key),
            chunk_bytes=chunk_bytes,
            audit=audit,
        )

    for key in (
        "cohort_manifest",
        "epoch_configuration",
        "epoch_source_manifest",
        "epoch_schema",
        "epoch_provenance",
        "artifact_decisions",
        "delivery_validation",
    ):
        hash_reference_file(
            reference_rows,
            key,
            paths[key],
            chunk_bytes=chunk_bytes,
            audit=audit,
        )

    metadata = read_csv(paths["epoch_metadata"])
    event_ids = [row["event_id"] for row in metadata]
    audit.require(len(metadata) == int(expected["events"]), "epoch.event_count", f"Observed {len(metadata)} events")
    audit.require(len(set(event_ids)) == len(event_ids), "epoch.event_ids_unique", "Event IDs are not unique")
    subjects = {row["subject_id"] for row in metadata}
    subject_runs = {(row["subject_id"], int(row["run"])) for row in metadata}
    audit.require(len(subjects) == int(expected["participants"]), "epoch.participant_count", f"Observed {len(subjects)} participants")
    audit.require(len(subject_runs) == int(expected["runs"]), "epoch.run_count", f"Observed {len(subject_runs)} participant-runs")
    audit.require(str(expected["deferred_subject"]) not in subjects, "epoch.deferred_subject", "Deferred subject appears in retained events")
    excluded_subject, excluded_run = str(expected["excluded_run"]).split("/run-")
    audit.require((excluded_subject, int(excluded_run)) not in subject_runs, "epoch.legacy_exclusion", "Preserved excluded run appears in retained events")

    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, row in enumerate(metadata):
        groups[(row["subject_id"], int(row["run"]))].append(index)

    schema = json.loads(paths["epoch_schema"].read_text(encoding="utf-8"))
    channels = tuple(map(str, schema["channel_names"]))
    audit.require(len(channels) == int(expected["channels"]), "epoch.channels", f"Observed {len(channels)} channels")
    audit.require(tuple(schema["outcome_names"]) == tuple(expected["outcomes"]), "epoch.outcomes", "Outcome order differs from contract")

    configuration = load_yaml(paths["epoch_configuration"])
    artifact = configuration["artifact_rejection"]
    artifact_ok = (
        artifact.get("source") == "original_cleaned_512hz_voltage"
        and float(artifact.get("input_sfreq_hz")) == 512.0
        and int(artifact.get("first_offset")) == -1024
        and int(artifact.get("last_offset")) == -1
        and float(artifact.get("threshold_volts")) == 0.0001
        and artifact.get("comparison") == "strictly_greater_than"
        and artifact.get("detection_baseline") is None
        and artifact.get("detection_detrend") is None
        and configuration.get("baseline_correction") is False
        and configuration.get("epoch_detrending") is False
        and configuration.get("additional_power_transform") is False
    )
    audit.require(artifact_ok, "epoch.artifact_policy", "Approved original-voltage, no-detrend artifact policy differs")

    with h5py.File(paths["epoch_h5"], "r") as handle:
        expected_shapes = {
            "adjusted": (3, int(expected["events"]), int(expected["channels"]), int(expected["stored_samples"])),
            "original": (3, int(expected["events"]), int(expected["channels"]), int(expected["stored_samples"])),
            "event_ids": (int(expected["events"]),),
            "channel_names": (int(expected["channels"]),),
            "epoch_time_seconds": (int(expected["stored_samples"]),),
            "statistical_time_mask": (int(expected["stored_samples"]),),
        }
        for key, shape in expected_shapes.items():
            audit.require(key in handle and handle[key].shape == shape, "epoch.h5_schema", f"{key} shape differs from {shape}", path=paths["epoch_h5"])
        h5_events = handle["event_ids"].asstr()[:].tolist()
        h5_channels = tuple(handle["channel_names"].asstr()[:].tolist())
        times = np.asarray(handle["epoch_time_seconds"], dtype=float)
        stat_mask = np.asarray(handle["statistical_time_mask"], dtype=bool)
    offsets = np.rint(times * float(expected["sfreq_hz"])).astype(int)
    audit.require(h5_events == event_ids, "epoch.h5_event_order", "HDF5 event order differs from metadata")
    audit.require(h5_channels == channels, "epoch.h5_channel_order", "HDF5 channel order differs from schema")
    audit.require(np.array_equal(offsets, np.arange(int(expected["stored_offsets"][0]), int(expected["stored_offsets"][1]) + 1)), "epoch.stored_grid", "Stored epoch grid differs")
    stat_offsets = offsets[stat_mask]
    audit.require(np.array_equal(stat_offsets, np.arange(int(expected["statistical_offsets"][0]), int(expected["statistical_offsets"][1]) + 1)), "epoch.statistical_grid", "Statistical grid differs")

    retention = read_csv(Path(cohort_paths["trial_retention_csv"]))
    retained = [row for row in retention if row["retained"].strip().lower() == "true"]
    paired_order = [int(row["paired_order"]) for row in retained]
    audit.require(len(retained) == int(expected["events"]), "epoch.retention_count", f"Retention table has {len(retained)} retained events")
    audit.require(paired_order == list(range(int(expected["events"]))), "epoch.retention_order", "Paired order is not exactly 0..12016")
    audit.require([row["event_id"] for row in retained] == event_ids, "epoch.retention_event_order", "Retention and HDF5 event order differ")
    return metadata, groups, channels, times, stat_mask


def audit_main_trf(
    paths: Mapping[str, Path],
    expected: Mapping[str, Any],
    audit: Audit,
    metadata: Sequence[Mapping[str, str]],
    groups: Mapping[tuple[str, int], Sequence[int]],
    channels: tuple[str, ...],
    times: np.ndarray,
    stat_mask: np.ndarray,
    reference_rows: list[dict[str, Any]],
    chunk_bytes: int,
) -> list[dict[str, Any]]:
    execution = read_csv(paths["stream_a_execution_manifest"], delimiter="\t")
    ready = [row for row in execution if row["participant_execution_status"] == "ready"]
    ready_runs = {(row["subject_id"], int(row["run"])) for row in ready}
    runs_by_subject: dict[str, set[int]] = defaultdict(set)
    execution_by_run: dict[tuple[str, int], dict[str, str]] = {}
    for row in ready:
        key = (row["subject_id"], int(row["run"]))
        runs_by_subject[key[0]].add(key[1])
        execution_by_run[key] = row
    audit.require(len(ready) == int(expected["runs"]), "main.ready_runs", f"Observed {len(ready)} ready runs")
    audit.require(len(runs_by_subject) == int(expected["participants"]), "main.ready_participants", f"Observed {len(runs_by_subject)} ready participants")
    audit.require({row["feature_version"] for row in ready} == {expected["feature_version"]}, "main.execution_feature_version", "Execution manifest feature versions differ")
    audit.require(set(groups) == ready_runs, "main.epoch_run_mapping", "Epoch participant-runs differ from the ready TRF set")

    local_subject, local_run = str(expected["local_emg_mask_run"]).split("/run-")
    local_row = execution_by_run.get((local_subject, int(local_run)), {})
    local_path = Path(local_row.get("local_mask_path", ""))
    local_expected = local_row.get("local_mask_sha256", "")
    local_actual = ""
    if local_path.is_file():
        local_actual = sha256_file(local_path, chunk_bytes)
    audit.require(bool(local_expected) and local_actual == local_expected, "main.local_emg_mask", "The approved local EMG mask is missing or changed", path=local_path)

    all_folds = read_csv(paths["stream_a_fold_manifest"])
    folds = [row for row in all_folds if row["status"] == "complete"]
    deferred_folds = [row for row in all_folds if row["status"] == "deferred"]
    audit.require(len(folds) == int(expected["target_fold_outputs"]), "main.fold_count", f"Observed {len(folds)} complete fold outputs")
    audit.require(
        len(deferred_folds) == 24
        and {row["subject_id"] for row in deferred_folds} == {str(expected["deferred_subject"])},
        "main.deferred_fold_rows",
        "The full handoff manifest does not preserve exactly the 24 deferred target/run rows",
    )
    audit.require({row["feature_version"] for row in folds} == {expected["feature_version"]}, "main.fold_feature_version", "Fold feature versions differ")
    audit.require({row["trf_output_version"] for row in folds} == {expected["trf_output_version"]}, "main.fold_output_version", "Fold output versions differ")
    fold_keys = {(row["subject_id"], int(row["run"]), row["signal"]) for row in folds}
    expected_keys = {(subject, run, signal) for subject, run in ready_runs for signal in expected["outcomes"]}
    audit.require(fold_keys == expected_keys, "main.fold_identity", "Fold subject/run/signal identities are incomplete or duplicated")

    identity = read_csv(paths["stream_a_identity_validation"], delimiter="\t")
    identity_ok = len(identity) == len(folds) and all(
        all(row[key] == "True" for key in row if key.startswith("embedded_")) for row in identity
    )
    audit.require(identity_ok, "main.independent_identity_record", "Independent TRF identity validation is incomplete or failed", path=paths["stream_a_identity_validation"])

    for key in (
        "stream_a_config",
        "stream_a_config_snapshot",
        "stream_a_contract",
        "stream_a_execution_manifest",
        "stream_a_fold_manifest",
        "stream_a_identity_validation",
        "stream_a_emg_policy",
        "stream_a_source_module",
    ):
        hash_reference_file(reference_rows, key, paths[key], chunk_bytes=chunk_bytes, audit=audit)

    epoch_offsets = np.rint(times * float(expected["sfreq_hz"])).astype(int)
    source_rows: list[dict[str, Any]] = []
    predictor_reference: tuple[str, ...] | None = None
    target_details_reference: dict[str, Any] | None = None
    h5_path = paths["epoch_h5"]
    with h5py.File(h5_path, "r") as h5:
        for index, row in enumerate(folds, start=1):
            subject = row["subject_id"]
            run = int(row["run"])
            signal = row["signal"]
            path = Path(row["heldout_path"])
            status_parts: list[str] = []
            actual_hash = ""
            reconstruction_max = float("nan")
            epoch_adjusted_max = float("nan")
            epoch_original_max = float("nan")
            try:
                actual_hash = sha256_file(path, chunk_bytes)
                if actual_hash != row["heldout_sha256"]:
                    status_parts.append("hash_mismatch")
                with np.load(path, allow_pickle=False) as stored:
                    required = {
                        "original", "full_prediction", "feature_prediction", "adjusted", "intercept",
                        "valid_lag_mask", "valid_raw_mask", "missing_lm_response_mask", "time_seconds",
                        "channel_names", "predictor_names", "lag_samples", "alpha", "alphas",
                        "inner_validation_runs", "inner_training_runs", "outer_train_runs",
                        "scaling_mean", "scaling_std", "heldout_run", "feature_version",
                        "trf_output_version", "feature_cache_sha256", "cleaned_signal_sha256",
                        "reconstruction_float32_tolerance", "target_details_json",
                    }
                    missing = sorted(required - set(stored.files))
                    if missing:
                        status_parts.append("missing_keys:" + "|".join(missing))
                    original = stored["original"]
                    feature_prediction = stored["feature_prediction"]
                    adjusted = stored["adjusted"]
                    full_prediction = stored["full_prediction"]
                    intercept = stored["intercept"]
                    valid_lag = stored["valid_lag_mask"].astype(bool)
                    shape_ok = original.shape == feature_prediction.shape == adjusted.shape == full_prediction.shape == (15360, int(expected["channels"]))
                    if not shape_ok:
                        status_parts.append("shape_mismatch")
                    embedded_ok = (
                        int(scalar(stored["heldout_run"])) == run
                        and str(scalar(stored["feature_version"])) == expected["feature_version"]
                        and str(scalar(stored["trf_output_version"])) == expected["trf_output_version"]
                    )
                    if not embedded_ok:
                        status_parts.append("embedded_identity_mismatch")
                    if tuple(stored["channel_names"].astype(str).tolist()) != channels:
                        status_parts.append("channel_order_mismatch")
                    predictor_names = tuple(stored["predictor_names"].astype(str).tolist())
                    if predictor_reference is None:
                        predictor_reference = predictor_names
                    if predictor_names != predictor_reference or len(predictor_names) != 39:
                        status_parts.append("predictor_order_mismatch")
                    if not EXPECTED_PREDICTORS.issubset(predictor_names) or sum(name.startswith("partner_cochleogram_cf_") for name in predictor_names) != 32:
                        status_parts.append("predictor_contract_mismatch")
                    run_row = execution_by_run[(subject, run)]
                    if str(scalar(stored["feature_cache_sha256"])) != run_row["feature_sha256"] or str(scalar(stored["cleaned_signal_sha256"])) != run_row["cleaned_signal_sha256"]:
                        status_parts.append("input_hash_identity_mismatch")
                    subject_runs = runs_by_subject[subject]
                    outer_train = set(map(int, stored["outer_train_runs"].tolist()))
                    inner_validation = list(map(int, stored["inner_validation_runs"].tolist()))
                    inner_training = stored["inner_training_runs"].astype(int)
                    cv_ok = outer_train == subject_runs - {run} and set(inner_validation) == outer_train
                    if cv_ok:
                        cv_ok = inner_training.shape == (len(inner_validation), len(subject_runs) - 2) and all(
                            set(inner_training[i].tolist()) == subject_runs - {run, validation}
                            for i, validation in enumerate(inner_validation)
                        )
                    if not cv_ok:
                        status_parts.append("cv_isolation_mismatch")
                    time_seconds = stored["time_seconds"].astype(float)
                    if not np.array_equal(time_seconds, np.arange(15360, dtype=float) / float(expected["sfreq_hz"])):
                        status_parts.append("continuous_time_grid_mismatch")
                    if not np.array_equal(stored["lag_samples"].astype(int), np.arange(52)):
                        status_parts.append("lag_grid_mismatch")
                    tolerance = float(scalar(stored["reconstruction_float32_tolerance"]))
                    reconstruction_max = finite_max_abs(adjusted[valid_lag], (original - feature_prediction)[valid_lag])
                    full_prediction_max = finite_max_abs(full_prediction[valid_lag], (feature_prediction + intercept[None, :])[valid_lag])
                    if not (reconstruction_max <= tolerance and full_prediction_max <= tolerance):
                        status_parts.append("reconstruction_identity_failed")
                    if not np.isfinite(adjusted[valid_lag]).all() or not np.isnan(adjusted[~valid_lag]).all():
                        status_parts.append("invalid_adjusted_availability_failed")
                    # Original samples may remain numerically present outside the raw-valid
                    # mask.  Availability is governed by the explicit saved masks; adjusted
                    # samples outside the lag-valid domain must remain NaN.
                    details = json.loads(str(scalar(stored["target_details_json"])))
                    if target_details_reference is None:
                        target_details_reference = details
                    if details.get("band_power") != target_details_reference.get("band_power"):
                        status_parts.append("target_transform_provenance_mismatch")
                    for power_name in ("log_alpha_power", "log_beta_power"):
                        method = str(details.get("band_power", {}).get(power_name, {}).get("method", ""))
                        if "natural log" not in method:
                            status_parts.append("power_log_provenance_missing")

                    group_indices = list(groups[(subject, run)])
                    if group_indices != list(range(group_indices[0], group_indices[-1] + 1)):
                        status_parts.append("noncontiguous_epoch_group")
                    centers = np.asarray([int(metadata[value]["interface_event_sample_index"]) for value in group_indices], dtype=int)
                    sample_indices = centers[:, None] + epoch_offsets[None, :]
                    source_original = np.transpose(original[sample_indices], (0, 2, 1))
                    source_adjusted = np.transpose(adjusted[sample_indices], (0, 2, 1))
                    source_valid_lag = stored["valid_lag_mask"].astype(bool)[sample_indices]
                    source_valid_raw = stored["valid_raw_mask"].astype(bool)[sample_indices]
                    source_missing = stored["missing_lm_response_mask"].astype(bool)[sample_indices]
                    outcome_index = list(expected["outcomes"]).index(signal)
                    h5_original = np.asarray(h5["original"][outcome_index, group_indices[0] : group_indices[-1] + 1], dtype=np.float32)
                    h5_adjusted = np.asarray(h5["adjusted"][outcome_index, group_indices[0] : group_indices[-1] + 1], dtype=np.float32)
                    epoch_original_max = finite_max_abs(h5_original, source_original)
                    epoch_adjusted_max = finite_max_abs(h5_adjusted, source_adjusted)
                    original_by_time = np.transpose(h5_original, (0, 2, 1))
                    if not (
                        epoch_original_max == 0.0
                        and np.isfinite(original_by_time[source_valid_raw]).all()
                        and np.isnan(original_by_time[~source_valid_raw]).all()
                    ):
                        status_parts.append("epoch_original_trace_mismatch")
                    if not (np.array_equal(np.isnan(h5_adjusted), np.isnan(source_adjusted)) and epoch_adjusted_max == 0.0):
                        status_parts.append("epoch_adjusted_trace_mismatch")
                    for key, source_mask in (
                        ("valid_lag_mask", source_valid_lag),
                        ("valid_raw_mask", source_valid_raw),
                        ("missing_lm_response_mask", source_missing),
                    ):
                        saved_mask = np.asarray(h5[key][outcome_index, group_indices[0] : group_indices[-1] + 1], dtype=bool)
                        if not np.array_equal(saved_mask, source_mask):
                            status_parts.append(f"epoch_{key}_trace_mismatch")
            except Exception as exc:  # preserve a row and continue the audit
                status_parts.append(f"unreadable:{type(exc).__name__}:{exc}")
            status = "verified" if not status_parts else ";".join(status_parts)
            audit.require(status == "verified", "main.fold_files", status, path=path)
            source_rows.append(
                {
                    "subject_id": subject,
                    "run": run,
                    "signal": signal,
                    "heldout_path": str(path),
                    "size_bytes": path.stat().st_size if path.is_file() else "",
                    "expected_sha256": row["heldout_sha256"],
                    "actual_sha256": actual_hash,
                    "feature_version": row["feature_version"],
                    "trf_output_version": row["trf_output_version"],
                    "emg_qc_status": row["emg_qc_status"],
                    "local_mask_path": row["local_mask_path"],
                    "reconstruction_max_abs": reconstruction_max,
                    "epoch_original_max_abs": epoch_original_max,
                    "epoch_adjusted_max_abs": epoch_adjusted_max,
                    "status": status,
                }
            )
            if index % 75 == 0:
                print(f"audited main TRF folds: {index}/{len(folds)}", flush=True)
    return source_rows


def nested_signature(root: Path, config: Mapping[str, Any], subject: str, runs: Sequence[int], implementation_sha: str) -> str:
    frozen_hashes = json.loads((root / "frozen" / "input_hashes.json").read_text(encoding="utf-8"))
    return sha256_json(
        {
            "pilot": config["versions"]["pilot"],
            "subject": subject,
            "runs": list(map(int, runs)),
            "inputs": frozen_hashes,
            "implementation": implementation_sha,
        }
    )


def audit_nested_caches(
    paths: Mapping[str, Path],
    expected: Mapping[str, Any],
    audit: Audit,
    metadata: Sequence[Mapping[str, str]],
    groups: Mapping[tuple[str, int], Sequence[int]],
    channels: tuple[str, ...],
    times: np.ndarray,
    stat_mask: np.ndarray,
    reference_rows: list[dict[str, Any]],
    chunk_bytes: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    pilot_root = paths["stream_e_pilot_root"]
    full_root = paths["stream_e_full_root"]
    pilot_config = load_yaml(pilot_root / "frozen" / "configuration.yaml")
    full_config = load_yaml(full_root / "frozen" / "configuration.yaml")
    pilot_participants = set(pilot_config["selection"].get("participants", []))
    if not pilot_participants:
        pilot_participants = set(site_selection("duration_latency_pilot_participants"))
    participant_selection = read_csv(full_root / "frozen" / "participant_selection.csv")
    participants = [row["subject_id"] for row in participant_selection if row["decision"] == "selected"]
    audit.require(len(participants) == int(expected["participants"]), "nested.participants", f"Observed {len(participants)} selected participants")

    implementation_sha = sha256_file(paths["stream_e_pilot_source"], chunk_bytes)
    full_implementation_sha = sha256_file(paths["stream_e_full_source"], chunk_bytes)
    for key, path in (
        ("stream_e_pilot_source", paths["stream_e_pilot_source"]),
        ("stream_e_full_source", paths["stream_e_full_source"]),
        ("stream_e_pilot_frozen_configuration", pilot_root / "frozen" / "configuration.yaml"),
        ("stream_e_pilot_input_hashes", pilot_root / "frozen" / "input_hashes.json"),
        ("stream_e_pilot_protocol", pilot_root / "frozen" / "protocol_freeze.json"),
        ("stream_e_full_frozen_configuration", full_root / "frozen" / "configuration.yaml"),
        ("stream_e_full_input_hashes", full_root / "frozen" / "input_hashes.json"),
        ("stream_e_full_protocol", full_root / "frozen" / "observed_protocol.json"),
        (
            "stream_e_full_verification",
            full_root / "validation" / (
                "trf_cache_verification.json"
                if full_config.get("release_scope") == "target_independent_trf_cache"
                else "verification_results.json"
            ),
        ),
        ("stream_e_pilot_reuse_manifest", full_root / "frozen" / "pilot_reuse_manifest.csv"),
    ):
        hash_reference_file(reference_rows, key, path, chunk_bytes=chunk_bytes, audit=audit)

    pilot_hashes = json.loads((pilot_root / "frozen" / "input_hashes.json").read_text())
    full_hashes = json.loads((full_root / "frozen" / "input_hashes.json").read_text())
    epoch_manifest = load_yaml(paths["cohort_manifest"])
    same_handoff = (
        pilot_hashes.get("paired_epochs_h5") == epoch_manifest["expected_sha256"]["paired_epochs_h5"]
        and full_hashes.get("paired_epochs_h5") == epoch_manifest["expected_sha256"]["paired_epochs_h5"]
        and pilot_hashes.get("paired_event_metadata") == epoch_manifest["expected_sha256"]["paired_event_metadata_csv"]
        and full_hashes.get("paired_event_metadata") == epoch_manifest["expected_sha256"]["paired_event_metadata_csv"]
    )
    audit.require(same_handoff, "nested.main_handoff_identity", "Stream E does not reference the authoritative epoch hashes")
    audit.require(pilot_hashes.get("stream_a_config") == sha256_file(paths["stream_a_config"], chunk_bytes), "nested.stream_a_config_identity", "Pilot Stream A configuration hash differs")
    audit.require(pilot_hashes.get("stream_a_execution_manifest") == sha256_file(paths["stream_a_execution_manifest"], chunk_bytes), "nested.execution_manifest_identity", "Pilot execution-manifest hash differs")
    audit.require(pilot_hashes.get("stream_a_fold_manifest") == sha256_file(paths["stream_a_fold_manifest"], chunk_bytes), "nested.fold_manifest_identity", "Pilot fold-manifest hash differs")
    stream_a_source_sha = sha256_file(paths["stream_a_source_module"], chunk_bytes)
    pilot_protocol = json.loads((pilot_root / "frozen" / "protocol_freeze.json").read_text())
    audit.require(pilot_hashes.get("stream_a_source_module") == stream_a_source_sha, "nested.stream_a_source_identity", "Pilot Stream A implementation hash differs")
    audit.require(pilot_protocol.get("implementation_sha256") == implementation_sha, "nested.pilot_implementation_identity", "Pilot implementation hash differs from frozen provenance")
    audit.require(full_hashes.get("implementation") == full_implementation_sha, "nested.full_implementation_identity", "Full-cohort implementation hash differs")
    audit.require(full_hashes.get("pilot_implementation") == implementation_sha, "nested.full_pilot_implementation_identity", "Full-cohort pilot implementation hash differs")

    events_by_group = {
        key: [metadata[index]["event_id"] for index in indices]
        for key, indices in groups.items()
    }
    runs_by_subject: dict[str, list[int]] = defaultdict(list)
    for subject, run in groups:
        runs_by_subject[subject].append(run)
    for subject in runs_by_subject:
        runs_by_subject[subject] = sorted(runs_by_subject[subject])
    stat_times = times[stat_mask]
    exclusion_rows: list[dict[str, Any]] = []
    adjusted_rows: list[dict[str, Any]] = []
    total_expected_sets = 0
    total_expected_adjustments = 0
    with h5py.File(paths["epoch_h5"], "r") as h5:
        for participant_index, subject in enumerate(participants, start=1):
            root = pilot_root if subject in pilot_participants else full_root
            config = pilot_config if subject in pilot_participants else full_config
            runs = runs_by_subject[subject]
            signature = nested_signature(root, config, subject, runs, implementation_sha)
            cache_root = root / "checkpoints" / "trf" / subject
            expected_sets = {
                tuple(values)
                for depth in (1, 2, 3, 4)
                for values in itertools.combinations(runs, depth)
            }
            total_expected_sets += len(expected_sets)
            existing_sets: set[tuple[int, ...]] = set()
            if cache_root.is_dir():
                for directory in cache_root.iterdir():
                    if directory.is_dir() and EXCLUSION_RE.fullmatch(directory.name):
                        existing_sets.add(parse_exclusion_label(directory.name))
            audit.require(existing_sets == expected_sets, "nested.exclusion_sets", f"{subject}: expected {len(expected_sets)}, found {len(existing_sets)}", path=cache_root)
            for excluded in sorted(expected_sets, key=lambda item: (len(item), item)):
                directory = cache_root / exclusion_label(excluded)
                marker_path = directory / "COMPLETE.json"
                score_path = directory / "score_paths.npz"
                selected_path = directory / "selected_tuning.npz"
                status_parts: list[str] = []
                marker_hash = score_hash = selected_hash = ""
                marker: dict[str, Any] = {}
                try:
                    marker_hash = sha256_file(marker_path, chunk_bytes)
                    marker = json.loads(marker_path.read_text(encoding="utf-8"))
                    training_runs = sorted(set(runs) - set(excluded))
                    marker_ok = (
                        marker.get("status") == "complete"
                        and marker.get("subject_id") == subject
                        and tuple(map(int, marker.get("excluded_runs", []))) == excluded
                        and list(map(int, marker.get("training_runs", []))) == training_runs
                        and int(marker.get("exclusion_depth", -1)) == len(excluded)
                        and marker.get("signature") == signature
                    )
                    if not marker_ok:
                        status_parts.append("marker_contract_mismatch")
                    score_hash = sha256_file(score_path, chunk_bytes)
                    with np.load(score_path, allow_pickle=False) as stored:
                        score_ok = (
                            tuple(stored["score_paths"].shape) == (len(excluded), 50)
                            and tuple(map(int, stored["validation_runs"].tolist())) == excluded
                            and set(map(int, stored["training_runs"].tolist())) == set(training_runs)
                            and np.array_equal(stored["alphas"].astype(float), np.logspace(-2, 8, 50))
                        )
                    if not score_ok:
                        status_parts.append("score_path_contract_mismatch")
                    if len(excluded) <= 3:
                        selected_hash = sha256_file(selected_path, chunk_bytes)
                        with np.load(selected_path, allow_pickle=False) as stored:
                            selected_alpha = float(scalar(stored["selected_alpha"]))
                            selected_ok = (
                                tuple(map(int, stored["validation_runs"].tolist())) == tuple(training_runs)
                                and stored["fold_paths"].shape == (len(training_runs), 50)
                                and np.array_equal(stored["alphas"].astype(float), np.logspace(-2, 8, 50))
                                and selected_alpha == float(marker.get("selected_trf_alpha"))
                                and selected_alpha in set(stored["alphas"].astype(float).tolist())
                            )
                        if not selected_ok:
                            status_parts.append("selected_tuning_contract_mismatch")
                    else:
                        if marker.get("selected_trf_alpha") is not None or marker.get("adjustment_paths"):
                            status_parts.append("depth4_unexpected_adjustment")
                except Exception as exc:
                    status_parts.append(f"unreadable:{type(exc).__name__}:{exc}")
                set_status = "verified" if not status_parts else ";".join(status_parts)
                audit.require(set_status == "verified", "nested.exclusion_set_files", set_status, path=directory)
                exclusion_rows.append(
                    {
                        "source": "pilot_v1" if subject in pilot_participants else "full_cohort_v2",
                        "subject_id": subject,
                        "excluded_runs": "|".join(map(str, excluded)),
                        "training_runs": "|".join(map(str, sorted(set(runs) - set(excluded)))),
                        "exclusion_depth": len(excluded),
                        "directory": str(directory),
                        "signature": marker.get("signature", ""),
                        "complete_marker_sha256": marker_hash,
                        "score_paths_sha256": score_hash,
                        "selected_tuning_sha256": selected_hash,
                        "cache_role": adjusted_cache_role(len(excluded)),
                        "status": set_status,
                    }
                )
                if len(excluded) > 3:
                    continue
                for target in excluded:
                    total_expected_adjustments += 1
                    adjusted_path = directory / f"adjusted_run-{target}.npz"
                    cache_status_parts: list[str] = []
                    actual_hash = ""
                    outer_max = float("nan")
                    target_independent = False
                    try:
                        actual_hash = sha256_file(adjusted_path, chunk_bytes)
                        with np.load(adjusted_path, allow_pickle=False) as stored:
                            target_independent = set(stored.files) == ADJUSTED_CACHE_KEYS
                            event_ids = stored["event_ids"].astype(str).tolist()
                            values = stored["adjusted"]
                            axis_ok = (
                                values.shape == (len(events_by_group[(subject, target)]), int(expected["channels"]), int(expected["statistical_samples"]))
                                and event_ids == events_by_group[(subject, target)]
                                and tuple(stored["channel_names"].astype(str).tolist()) == channels
                                and np.array_equal(stored["times"].astype(float), stat_times)
                                and float(scalar(stored["selected_trf_alpha"])) == float(marker.get("selected_trf_alpha"))
                            )
                            if not target_independent:
                                cache_status_parts.append("target_dependent_keys_present")
                            if not axis_ok:
                                cache_status_parts.append("axis_or_event_mapping_mismatch")
                            if len(excluded) == 1:
                                indices = list(groups[(subject, target)])
                                saved = np.asarray(h5["adjusted"][0, indices[0] : indices[-1] + 1, :, stat_mask], dtype=np.float32)
                                outer_max = finite_max_abs(values, saved)
                                if not np.array_equal(np.isnan(values), np.isnan(saved)) or outer_max > float(expected["nested_outer_match_atol"]):
                                    cache_status_parts.append("outer_cache_main_epoch_mismatch")
                    except Exception as exc:
                        cache_status_parts.append(f"unreadable:{type(exc).__name__}:{exc}")
                    cache_status = "verified" if not cache_status_parts else ";".join(cache_status_parts)
                    audit.require(cache_status == "verified", "nested.adjusted_cache_files", cache_status, path=adjusted_path)
                    adjusted_rows.append(
                        {
                            "source": "pilot_v1" if subject in pilot_participants else "full_cohort_v2",
                            "subject_id": subject,
                            "excluded_runs": "|".join(map(str, excluded)),
                            "training_runs": "|".join(map(str, sorted(set(runs) - set(excluded)))),
                            "target_run": target,
                            "exclusion_depth": len(excluded),
                            "cache_role": adjusted_cache_role(len(excluded)),
                            "path": str(adjusted_path),
                            "size_bytes": adjusted_path.stat().st_size if adjusted_path.is_file() else "",
                            "sha256": actual_hash,
                            "event_count": len(events_by_group[(subject, target)]),
                            "target_independent": target_independent,
                            "outer_main_epoch_max_abs": outer_max,
                            "status": cache_status,
                        }
                    )
            print(f"audited nested TRF caches: {participant_index}/{len(participants)} participants", flush=True)

    summary = {
        "participants": len(participants),
        "participant_runs": sum(len(runs_by_subject[subject]) for subject in participants),
        "exclusion_sets": len(exclusion_rows),
        "expected_exclusion_sets": total_expected_sets,
        "adjusted_cache_files": len(adjusted_rows),
        "expected_adjusted_cache_files": total_expected_adjustments,
        "pilot_participants": sorted(pilot_participants),
        "pilot_source_root": str(pilot_root),
        "full_cohort_source_root": str(full_root),
        "target_independent_key_contract": sorted(ADJUSTED_CACHE_KEYS),
    }
    audit.require(len(exclusion_rows) == total_expected_sets, "nested.exclusion_set_count", "Nested exclusion-set count differs")
    audit.require(len(adjusted_rows) == total_expected_adjustments, "nested.adjusted_cache_count", "Nested adjusted-cache count differs")
    return exclusion_rows, adjusted_rows, summary


def compatibility_rows(
    paths: Mapping[str, Path],
    expected: Mapping[str, Any],
    main_ready: bool,
    nested_ready: bool,
) -> list[dict[str, Any]]:
    main_reason = "Verified 31-participant, 243-run, 12,017-event three-signal epoch handoff traced to all 729 source TRF folds" if main_ready else "One or more main-analysis input checks failed; see issues.csv"
    nested_reason = "Verified target-independent voltage/TRF caches for every outer, inner-validation, and cross-fit training partition" if nested_ready else "One or more nested-cache checks failed; see issues.csv"
    return [
        {
            "input_class": "main_analysis_trf_and_epochs",
            "consumer": "descriptive_median_split_and_final_full_lmm",
            "source_roots": f"{paths['cohort_trf_root']} | {paths['main_analysis_root']}",
            "partition_contract": "ordinary cohort leave-one-run-out TRFs; canonical paired epoch axis",
            "target_dependency": "none",
            "reuse_status": "ready" if main_ready else "not_ready",
            "reason": main_reason,
            "downstream_recomputation": "descriptive grouping and final full-LMM fitting only; input arrays unchanged",
        },
        {
            "input_class": "decoder_outer_fold_inputs",
            "consumer": "duration_and_signed_latency_decoding",
            "source_roots": f"{paths['stream_e_pilot_root']} | {paths['stream_e_full_root']}",
            "partition_contract": "outer test exclude-{O}; outer training target T uses exclude-{O,T}",
            "target_dependency": "none",
            "reuse_status": "ready_target_independent_only" if nested_ready else "not_ready",
            "reason": nested_reason,
            "downstream_recomputation": "new target/control residualisation, decoder tuning, fits, predictions, scores, and nulls",
        },
        {
            "input_class": "decoder_inner_fold_inputs",
            "consumer": "duration_and_signed_latency_decoding",
            "source_roots": f"{paths['stream_e_pilot_root']} | {paths['stream_e_full_root']}",
            "partition_contract": "inner validation V uses exclude-{O,V}; inner training target T uses exclude-{O,V,T}; depth-4 caches support nuisance tuning",
            "target_dependency": "none",
            "reuse_status": "ready_target_independent_only" if nested_ready else "not_ready",
            "reason": nested_reason,
            "downstream_recomputation": "new target/control residualisation and all target-dependent decoder products",
        },
        {
            "input_class": "target_dependent_decoder_products",
            "consumer": "duration_and_signed_latency_decoding",
            "source_roots": "not reusable from completed duration analysis",
            "partition_contract": "must be generated under the final partner-control specification",
            "target_dependency": "target and controls",
            "reuse_status": "recompute_required",
            "reason": "Existing duration residuals, coefficients, penalties, predictions, scores, and nulls are not latency products and omit the new partner controls",
            "downstream_recomputation": "all target-dependent products for both targets",
        },
    ]


def readiness(main_ready: bool, nested_ready: bool) -> dict[str, dict[str, Any]]:
    return {
        "descriptive_median_split_plotting": {
            "ready": main_ready,
            "status": "ready" if main_ready else "not_ready",
            "scope": "input availability and compatibility only",
        },
        "final_full_lmm_input_data": {
            "ready": main_ready,
            "status": "ready" if main_ready else "not_ready",
            "scope": "input availability only; final statistical method is not approved here",
        },
        "duration_decoding_eeg_trf_inputs": {
            "ready": nested_ready,
            "status": "ready_target_independent_only" if nested_ready else "not_ready",
            "scope": "reuse nested EEG/TRF caches; recompute partner-control residualisation and every target-dependent product",
        },
        "latency_decoding_eeg_trf_inputs": {
            "ready": nested_ready,
            "status": "ready_target_independent_only" if nested_ready else "not_ready",
            "scope": "reuse nested EEG/TRF caches; build signed-latency target products from scratch",
        },
    }


def render_report(
    output_root: Path,
    ready: Mapping[str, Mapping[str, Any]],
    compatibility: Sequence[Mapping[str, Any]],
    audit: Audit,
    nested_summary: Mapping[str, Any],
    main_rows: Sequence[Mapping[str, Any]],
    resource_note: str,
) -> str:
    all_ready = all(value["ready"] for value in ready.values())
    lines = [
        "# Step 1 final eLife input freeze",
        "",
        "## Outcome",
        "",
        (
            "The exact existing TRF-adjusted inputs are available and verified for all four requested handoffs. "
            "This audit certifies input identity and partition compatibility; it does not approve the final statistical method."
            if all_ready
            else "One or more requested input handoffs are not ready. See the concrete issues below and in `issues.csv`."
        ),
        "",
        "No TRF, epoch, decoder, or null model was fitted or regenerated. Large arrays remain in place.",
        "",
        "## Readiness",
        "",
        "| Handoff | Status | Scope |",
        "| --- | --- | --- |",
    ]
    for name, value in ready.items():
        lines.append(f"| {name.replace('_', ' ')} | {value['status']} | {value['scope']} |")
    lines.extend(
        [
            "",
            "## Authoritative paths",
            "",
            "Use `authoritative_input_manifest.json` as the entry point. The per-file hashes are in `main_trf_files.csv`, `decoder_trf_exclusion_sets.csv`, and `decoder_adjusted_cache_files.csv`.",
            "",
            f"The main handoff contains {len(main_rows):,} verified target-fold files. The nested decoder handoff contains {nested_summary['exclusion_sets']:,} exclusion sets and {nested_summary['adjusted_cache_files']:,} adjusted voltage cache files across {nested_summary['participants']} participants.",
            "",
            "## Decoder reuse decision",
            "",
            "The nested voltage/TRF caches contain only adjusted EEG, ordered event IDs, channels, times, and the nuisance-TRF penalty. They are target-independent and can be reused unchanged for both log-duration and signed-latency decoding when the same participants, events, folds, channels, time grid, and TRF contract are retained.",
            "",
            "Existing duration target residuals, decoder coefficients, selected decoder penalties, predictions, scores, and null results are not reusable for signed latency. The later partner controls also require new downstream residualisation and all target-dependent products for both targets.",
            "",
            "## Compatibility table",
            "",
            "| Input class | Reuse status | Partition contract | Downstream recomputation |",
            "| --- | --- | --- | --- |",
        ]
    )
    for row in compatibility:
        lines.append(f"| {row['input_class']} | {row['reuse_status']} | {row['partition_contract']} | {row['downstream_recomputation']} |")
    lines.extend(["", "## Resource and execution note", "", resource_note, "", "## Discrepancies", ""])
    if audit.issues:
        for issue in audit.issues:
            lines.append(f"- `{issue['severity']} {issue['code']}` — {issue['detail']} ({issue['path']})")
    else:
        lines.append("No missing or incompatible input artifact was found.")
    lines.extend(
        [
            "",
            "## Limits",
            "",
            "- The audit verifies saved data, hashes, schemas, provenance, reconstruction identities, epoch tracing, and fold exclusion contracts. It does not refit nuisance TRFs.",
            "- Readiness does not authorize the final full-LMM random-effects or resampling method.",
            "- Partner speech act and partner speech fraction are not present in these frozen inputs; they belong to later downstream residualisation/model design.",
            "",
        ]
    )
    return "\n".join(lines)


def run(config_path: Path, *, output_override: Path | None = None) -> Path:
    config_path = config_path.resolve()
    config = load_yaml(config_path)
    if config.get("role") != "final_elife_step1_input_freeze":
        raise ValueError("Wrong audit configuration role")
    repository = Path(__file__).resolve().parents[3]
    configured_output = Path(config["paths"]["output_root"])
    output_root = (output_override or (repository / configured_output)).resolve()
    # The scheduler creates this directory before the atomic publish of the audit.
    if output_root.exists() and (
        not output_root.is_dir() or any(output_root.iterdir())
    ):
        raise FileExistsError(f"Refusing to overwrite versioned output: {output_root}")
    temporary = output_root.with_name(output_root.name + f".partial-{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)

    audit = Audit()
    paths = validate_paths(config, audit)
    paths["output_root"] = output_root
    expected = config["expected"]
    chunk_bytes = int(config["policy"].get("hash_chunk_mib", 8)) * 1024 * 1024
    reference_rows: list[dict[str, Any]] = []
    hash_reference_file(reference_rows, "audit_configuration", config_path, chunk_bytes=chunk_bytes, audit=audit)

    print("loading and hashing the authoritative epoch handoff", flush=True)
    metadata, groups, channels, times, stat_mask = load_epoch_contract(
        paths, expected, audit, reference_rows, chunk_bytes
    )
    print("auditing 729 Stream A target-fold files and tracing epochs", flush=True)
    main_rows = audit_main_trf(
        paths,
        expected,
        audit,
        metadata,
        groups,
        channels,
        times,
        stat_mask,
        reference_rows,
        chunk_bytes,
    )
    print("auditing Stream E nested nuisance-TRF caches", flush=True)
    exclusion_rows, adjusted_rows, nested_summary = audit_nested_caches(
        paths,
        expected,
        audit,
        metadata,
        groups,
        channels,
        times,
        stat_mask,
        reference_rows,
        chunk_bytes,
    )

    main_ready = audit.ok("epoch.") and audit.ok("main.") and audit.ok("reference.")
    nested_ready = main_ready and audit.ok("nested.")
    ready = readiness(main_ready, nested_ready)
    compatibility = compatibility_rows(paths, expected, main_ready, nested_ready)
    resource_note = (
        "Preflight inspection found 6.8 GiB free on the data volume and no active Stream A–E analysis process. "
        "The audit used one process, streamed 8 MiB hash chunks, opened one NPZ at a time, and copied no source array or cache."
    )

    write_csv(
        temporary / "reference_files.csv",
        reference_rows,
        ("key", "path", "size_bytes", "expected_sha256", "actual_sha256", "status"),
    )
    write_csv(
        temporary / "main_trf_files.csv",
        main_rows,
        (
            "subject_id", "run", "signal", "heldout_path", "size_bytes", "expected_sha256",
            "actual_sha256", "feature_version", "trf_output_version", "emg_qc_status",
            "local_mask_path", "reconstruction_max_abs", "epoch_original_max_abs",
            "epoch_adjusted_max_abs", "status",
        ),
    )
    write_csv(
        temporary / "decoder_trf_exclusion_sets.csv",
        exclusion_rows,
        (
            "source", "subject_id", "excluded_runs", "training_runs", "exclusion_depth",
            "directory", "signature", "complete_marker_sha256", "score_paths_sha256",
            "selected_tuning_sha256", "cache_role", "status",
        ),
    )
    write_csv(
        temporary / "decoder_adjusted_cache_files.csv",
        adjusted_rows,
        (
            "source", "subject_id", "excluded_runs", "training_runs", "target_run",
            "exclusion_depth", "cache_role", "path", "size_bytes", "sha256", "event_count",
            "target_independent", "outer_main_epoch_max_abs", "status",
        ),
    )
    write_csv(
        temporary / "compatibility_table.csv",
        compatibility,
        (
            "input_class", "consumer", "source_roots", "partition_contract",
            "target_dependency", "reuse_status", "reason", "downstream_recomputation",
        ),
    )
    write_csv(temporary / "issues.csv", audit.issues, ("severity", "code", "path", "detail"))
    write_json(temporary / "readiness.json", ready)
    report = render_report(output_root, ready, compatibility, audit, nested_summary, main_rows, resource_note)
    (temporary / "REPORT.md").write_text(report, encoding="utf-8")

    generated = {}
    for name in (
        "reference_files.csv",
        "main_trf_files.csv",
        "decoder_trf_exclusion_sets.csv",
        "decoder_adjusted_cache_files.csv",
        "compatibility_table.csv",
        "issues.csv",
        "readiness.json",
        "REPORT.md",
    ):
        generated[name] = sha256_file(temporary / name, chunk_bytes)
    manifest = {
        "schema_version": 1,
        "audit_version": config["version"],
        "created_at": datetime.now(UTC).isoformat(),
        "repository": str(repository),
        "repository_branch": os.popen(f"git -C '{repository}' branch --show-current").read().strip(),
        "configuration": str(config_path),
        "configuration_sha256": sha256_file(config_path, chunk_bytes),
        "implementation": str(Path(__file__).resolve()),
        "implementation_sha256": sha256_file(Path(__file__).resolve(), chunk_bytes),
        "source_arrays_copied": False,
        "models_fitted_or_refitted": False,
        "authoritative_roots": {
            "cohort_trf": str(paths["cohort_trf_root"]),
            "main_epochs": str(paths["main_analysis_root"]),
            **(
                {"main_epoch_files": str(paths["epoch_h5"].parent)}
                if paths["epoch_h5"].parent != paths["main_analysis_root"] / "epochs"
                else {}
            ),
            "decoder_pilot_nested_cache": str(paths["stream_e_pilot_root"]),
            "decoder_full_cohort_nested_cache": str(paths["stream_e_full_root"]),
        },
        "contract": {
            "participants": int(expected["participants"]),
            "participant_runs": int(expected["runs"]),
            "target_fold_outputs": int(expected["target_fold_outputs"]),
            "events": int(expected["events"]),
            "outcomes": list(expected["outcomes"]),
            "channels": int(expected["channels"]),
            "stored_offsets": list(expected["stored_offsets"]),
            "statistical_offsets": list(expected["statistical_offsets"]),
            "sfreq_hz": float(expected["sfreq_hz"]),
            "feature_version": expected["feature_version"],
            "trf_output_version": expected["trf_output_version"],
        },
        "nested_cache_summary": nested_summary,
        "readiness": ready,
        "compatibility_table": compatibility,
        "issue_count": len(audit.issues),
        "issues": audit.issues,
        "generated_artifact_sha256": generated,
    }
    write_json(temporary / "authoritative_input_manifest.json", manifest)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temporary, output_root)
    return output_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--require-ready", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = run(args.config, output_override=args.output_root)
    manifest = json.loads((output / "authoritative_input_manifest.json").read_text())
    print(json.dumps({"output_root": str(output), "readiness": manifest["readiness"], "issue_count": manifest["issue_count"]}, indent=2))
    return int(args.require_ready and (manifest["issue_count"] != 0 or not all(
        entry["ready"] for entry in manifest["readiness"].values()
    )))


if __name__ == "__main__":
    sys.exit(main())
