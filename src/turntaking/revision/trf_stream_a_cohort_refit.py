"""Version-locked cohort TRF refit using regenerated Stream B LM features."""

from __future__ import annotations
from tempfile import gettempdir

from turntaking.release.contract import site_selection

import argparse
import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

# These must be set before numpy/scipy are imported in participant subprocesses.
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", f"{gettempdir()}/turn-taking-revision-numba")
os.environ.setdefault("MPLCONFIGDIR", f"{gettempdir()}/turn-taking-revision-mpl")

import numpy as np
import pandas as pd
import yaml

from turntaking.revision import trf_pilot
from turntaking.revision.trf_duet_comparison import _channel_metrics, _select_alpha


OUTCOMES = trf_pilot.OUTCOMES
FEATURE_VERSION = "stream_b_lm_regeneration_v1"
OUTPUT_VERSION = "stream_a_cohort_lm_regenerated_v1"


class SystemicContractError(RuntimeError):
    """A frozen input or checkpoint contract changed; broad execution must stop."""


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(type(value).__name__)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _atomic_table(path: Path, rows: Iterable[Mapping[str, Any]], *, sep: str = "\t") -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, sep=sep, index=False, na_rep="")
    temporary.replace(path)
    return frame


def _atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default).encode()
    return hashlib.sha256(encoded).hexdigest()


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *arguments], text=True).strip()


def _validate_config(config: Mapping[str, Any]) -> None:
    settings = config["cohort_refit"]
    if settings["version"] != OUTPUT_VERSION or settings["feature_version"] != FEATURE_VERSION:
        raise ValueError("Unexpected cohort output or feature version")
    if tuple(settings["outcomes"]) != OUTCOMES:
        raise ValueError("Only the three frozen primary outcomes are allowed")
    if int(settings["predictor_count"]) != 39:
        raise ValueError("The cohort design must contain exactly 39 predictors")
    if float(settings["target_sfreq_hz"]) != 64.0 or list(settings["lags_samples"]) != [0, 51]:
        raise ValueError("The frozen design requires 64 Hz and lag samples 0--51")
    alpha = settings["alpha_grid"]
    if (float(alpha["minimum"]), float(alpha["maximum"]), int(alpha["count"])) != (1e-2, 1e8, 50):
        raise ValueError("The frozen 50-point 1e-2--1e8 ridge grid is required")
    resources = config["resources"]
    if int(resources["participant_workers"]) != 1 or int(resources["blas_threads"]) != 1:
        raise ValueError("This execution is fixed to one participant worker and one BLAS thread")
    if float(resources["worker_memory_budget_gib"]) < 7.16:
        raise ValueError("The participant memory reservation may not be below 7.16 GiB")


def _root(config: Mapping[str, Any]) -> Path:
    return Path(config["paths"]["output_root"]).resolve()


def _resource_snapshot(config: Mapping[str, Any]) -> dict[str, Any]:
    usage = shutil.disk_usage(_root(config).parent)
    physical = None
    if sys.platform == "darwin":
        try:
            physical = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        except Exception:
            physical = None
    ps = subprocess.run(
        ["ps", "-axo", "pid,pcpu,pmem,rss,etime,command", "-r"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.splitlines()[:31]
    return {
        "timestamp": datetime.now(UTC).isoformat(),
        "platform": platform.platform(),
        "physical_memory_bytes": physical,
        "disk_total_bytes": usage.total,
        "disk_used_bytes": usage.used,
        "disk_free_bytes": usage.free,
        "projected_output_bytes": int(float(config["resources"]["projected_output_gib"]) * 1024**3),
        "required_free_after_projection_bytes": int(
            float(config["resources"]["required_free_after_projection_gib"]) * 1024**3
        ),
        "top_processes": ps,
    }


def _check_disk(config: Mapping[str, Any], *, remaining_fraction: float = 1.0) -> dict[str, Any]:
    usage = shutil.disk_usage(_root(config).parent)
    projected = int(float(config["resources"]["projected_output_gib"]) * remaining_fraction * 1024**3)
    reserve = int(float(config["resources"]["required_free_after_projection_gib"]) * 1024**3)
    if usage.free - projected < reserve:
        raise SystemicContractError(
            f"Insufficient disk: {usage.free / 1024**3:.2f} GiB free, "
            f"{projected / 1024**3:.2f} GiB projected, {reserve / 1024**3:.2f} GiB reserve"
        )
    return {"free_bytes": usage.free, "projected_remaining_bytes": projected, "reserve_bytes": reserve}


def _readiness(config: Mapping[str, Any]) -> pd.DataFrame:
    frame = pd.read_csv(config["paths"]["stream_b_readiness"], sep="\t", dtype=str).fillna("")
    required = {
        "run_key", "subject_id", "partner_subject_id", "dyad_id", "run", "status",
        "feature_complete", "feature_path", "metadata_path", "missing_event_path",
    }
    if not required.issubset(frame.columns):
        raise SystemicContractError(f"Stream B readiness lacks {sorted(required - set(frame.columns))}")
    frame["run"] = pd.to_numeric(frame["run"], errors="raise").astype(int)
    if frame.duplicated(["subject_id", "run"]).any():
        raise SystemicContractError("Stream B readiness duplicates a subject/run")
    return frame


def _source_manifest(config: Mapping[str, Any], keys: set[tuple[str, int]]) -> pd.DataFrame:
    source = pd.read_csv(config["paths"]["source_manifest"], dtype=str).fillna("")
    source["run"] = pd.to_numeric(source["run"], errors="raise").astype(int)
    source = source.loc[
        source.apply(lambda row: (str(row["subject_id"]), int(row["run"])) in keys, axis=1)
    ].copy()
    if source.shape[0] != len(keys) or source.duplicated(["subject_id", "run"]).any():
        raise SystemicContractError("The source manifest does not map one-to-one to Stream B readiness")
    return source


def _emg_status(policy: Mapping[str, Any], subject: str, run: int) -> tuple[str, str]:
    key = [subject, run]
    if key in policy.get("additional_unresolved_comparison_runs", []):
        return "unresolved_raw_review", "additional raw review was not resolved"
    for entry in policy.get("reviewed_warning_dispositions", []):
        if entry.get("subject_id") == subject and int(entry.get("run")) == run:
            return str(entry.get("machine_status")), str(entry.get("disposition"))
    for entry in policy.get("mask_registry", []):
        if entry.get("subject_id") == subject and int(entry.get("run")) == run:
            return "localised_corruption_mask_validated", str(entry.get("status", "validated local mask"))
    return "screen_clear_no_flag", "no cohort scale-screen or reviewed raw-input warning"


def _validate_feature_cache(row: Mapping[str, Any], settings: Mapping[str, Any]) -> dict[str, Any]:
    feature_path = Path(str(row["feature_path"]))
    metadata_path = Path(str(row["metadata_path"]))
    missing_path = Path(str(row["missing_event_path"]))
    for path in (feature_path, metadata_path, missing_path):
        if not path.is_file():
            raise SystemicContractError(f"Missing canonical Stream B artifact: {path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("version") != FEATURE_VERSION:
        raise SystemicContractError(f"Wrong feature version in {metadata_path}")
    validation = metadata.get("validation", {})
    required_validation = (
        "all_columns_available", "base_feature_valid_mask_exact", "finite_on_base_valid",
        "non_lm_columns_exact", "time_exact",
    )
    if not all(validation.get(key) is True for key in required_validation):
        raise SystemicContractError(f"Failed Stream B validation flags in {metadata_path}")
    with np.load(feature_path, allow_pickle=False) as stored:
        required = {
            "time_seconds", "features", "column_names", "column_available",
            "base_feature_valid_mask", "lag_expanded_missing_lm_mask", "lag_valid_mask",
            "feature_support_mask", "lag_samples",
        }
        if not required.issubset(stored.files):
            raise SystemicContractError(f"{feature_path} lacks {sorted(required - set(stored.files))}")
        features = stored["features"]
        times = stored["time_seconds"]
        base = stored["base_feature_valid_mask"].astype(bool)
        missing = stored["lag_expanded_missing_lm_mask"].astype(bool)
        cached_lag = stored["lag_valid_mask"].astype(bool)
        lags = stored["lag_samples"].astype(int)
        if features.shape != (15_360, int(settings["predictor_count"])):
            raise SystemicContractError(f"Unexpected feature shape in {feature_path}: {features.shape}")
        if not np.array_equal(times, np.arange(15_360, dtype=float) / 64.0):
            raise SystemicContractError(f"Noncanonical time grid in {feature_path}")
        if not np.array_equal(lags, np.arange(52)) or not stored["column_available"].all():
            raise SystemicContractError(f"Wrong lag/availability contract in {feature_path}")
        if not np.isfinite(features[base]).all():
            raise SystemicContractError(f"Nonfinite feature value on base-valid samples in {feature_path}")
        recomputed = trf_pilot._valid_lag_mask(base, lags, missing)
        if not np.array_equal(recomputed, cached_lag):
            raise SystemicContractError(f"Stream B lag-validity does not reproduce in {feature_path}")
        support = np.zeros(base.size, dtype=bool)
        endpoints = np.flatnonzero(cached_lag)
        for lag in lags:
            support[endpoints - lag] = True
        if not np.array_equal(support, stored["feature_support_mask"].astype(bool)):
            raise SystemicContractError(f"Stream B support mask does not reproduce in {feature_path}")
    return {
        "feature_path": str(feature_path),
        "feature_sha256": _sha256_file(feature_path),
        "feature_size_bytes": feature_path.stat().st_size,
        "feature_metadata_path": str(metadata_path),
        "feature_metadata_sha256": _sha256_file(metadata_path),
        "missing_event_path": str(missing_path),
        "missing_event_sha256": _sha256_file(missing_path),
        "stream_b_signature": str(metadata.get("signature", "")),
    }


def freeze(config_path: Path, config: Mapping[str, Any]) -> Path:
    """Validate and hash-bind all 251 run inputs before any fitting."""
    _validate_config(config)
    root = _root(config)
    root.mkdir(parents=True, exist_ok=True)
    snapshot = _resource_snapshot(config)
    _check_disk(config)
    readiness = _readiness(config)
    settings = config["cohort_refit"]
    expected_rows = int(settings["expected_manifest_rows"])
    if readiness.shape[0] != expected_rows:
        raise SystemicContractError(f"Expected {expected_rows} Stream B rows, got {readiness.shape[0]}")
    if set(readiness["status"]) != {"complete"} or set(readiness["feature_complete"].str.lower()) != {"true"}:
        raise SystemicContractError("Not all canonical Stream B rows are feature-complete")
    keys = set(zip(readiness["subject_id"], readiness["run"], strict=True))
    if tuple(site_selection("excluded_incomplete_run")) in keys:
        raise SystemicContractError("The frozen run exclusion is absent")
    source = _source_manifest(config, keys).set_index(["subject_id", "run"])
    policy_path = Path(config["paths"]["stream_a_emg_policy"])
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if policy.get("status") != "proposed_for_human_review_before_cohort_launch":
        raise SystemicContractError("Unexpected latest Stream A EMG policy status")
    mask_registry = {
        (str(item["subject_id"]), int(item["run"])): item
        for item in settings.get("local_masks", [])
    }
    rows: list[dict[str, Any]] = []
    for record in readiness.sort_values(["subject_id", "run"]).to_dict("records"):
        subject = str(record["subject_id"])
        run = int(record["run"])
        source_row = source.loc[(subject, run)]
        if source_row["legacy_cohort_status"] != "included":
            raise SystemicContractError(f"Canonical key is not scientifically included: {subject}/run-{run}")
        filtered = Path(str(source_row["filtered_path"]))
        if not filtered.is_file():
            raise SystemicContractError(f"Missing cleaned signal: {filtered}")
        feature = _validate_feature_cache(record, settings)
        emg_status, emg_reason = _emg_status(policy, subject, run)
        local = mask_registry.get((subject, run))
        mask_path = Path(str(local["path"])) if local else None
        mask_hash = ""
        if mask_path:
            if not mask_path.is_file():
                raise SystemicContractError(f"Missing approved local mask: {mask_path}")
            mask_hash = _sha256_file(mask_path)
            if mask_hash != local["sha256"]:
                raise SystemicContractError(f"Approved local-mask hash changed: {mask_path}")
        deferred_reason = str(settings.get("deferred_participants", {}).get(subject, ""))
        execution_status = "deferred" if deferred_reason else "ready"
        rows.append(
            {
                "run_key": record["run_key"],
                "subject_id": subject,
                "partner_subject_id": record["partner_subject_id"],
                "dyad_id": record["dyad_id"],
                "run": run,
                "scientific_eligibility": "included",
                "feature_version": FEATURE_VERSION,
                **feature,
                "cleaned_signal_path": str(filtered),
                "cleaned_signal_sha256": _sha256_file(filtered),
                "cleaned_signal_size_bytes": filtered.stat().st_size,
                "emg_qc_status": emg_status,
                "emg_qc_reason": emg_reason,
                "local_mask_path": str(mask_path) if mask_path else "",
                "local_mask_sha256": mask_hash,
                "participant_execution_status": execution_status,
                "deferred_reason": deferred_reason,
            }
        )
    frame = _atomic_table(root / "manifests" / "execution_manifest.tsv", rows)
    participants: list[dict[str, Any]] = []
    for subject, group in frame.groupby("subject_id", sort=True):
        statuses = set(group["participant_execution_status"])
        if len(statuses) != 1:
            raise SystemicContractError(f"Mixed participant readiness for {subject}")
        participants.append(
            {
                "subject_id": subject,
                "partner_subject_id": " | ".join(sorted(set(group["partner_subject_id"]))),
                "dyad_id": " | ".join(sorted(set(group["dyad_id"]))),
                "eligible_runs": " | ".join(str(value) for value in sorted(group["run"].astype(int))),
                "n_runs": group.shape[0],
                "execution_status": next(iter(statuses)),
                "reason": " | ".join(value for value in sorted(set(group["deferred_reason"])) if value),
            }
        )
    participant_frame = _atomic_table(root / "manifests" / "participant_execution_manifest.tsv", participants)
    ready = participant_frame.loc[participant_frame["execution_status"] == "ready"]
    if participant_frame.shape[0] != int(settings["expected_participants"]):
        raise SystemicContractError("Unexpected participant count")
    if ready.shape[0] != int(settings["expected_ready_participants"]):
        raise SystemicContractError("Unexpected ready-participant count")
    ready_runs = frame.loc[frame["participant_execution_status"] == "ready"].shape[0]
    if ready_runs != int(settings["expected_ready_runs"]):
        raise SystemicContractError("Unexpected ready-run count")
    repo = Path(__file__).resolve().parents[3]
    contract = {
        "version": OUTPUT_VERSION,
        "feature_version": FEATURE_VERSION,
        "frozen_at": datetime.now(UTC).isoformat(),
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha256_file(config_path),
        "module_sha256": _sha256_file(Path(__file__)),
        "trf_pilot_sha256": _sha256_file(Path(trf_pilot.__file__)),
        "repository": str(repo),
        "branch": _git(repo, "branch", "--show-current"),
        "commit_at_freeze": _git(repo, "rev-parse", "HEAD"),
        "working_tree_dirty_at_freeze": bool(_git(repo, "status", "--short")),
        "stream_b_completion_commit": settings["stream_b_completion_commit"],
        "stream_b_integration_note_sha256": _sha256_file(Path(config["paths"]["stream_b_integration_note"])),
        "stream_b_readiness_sha256": _sha256_file(Path(config["paths"]["stream_b_readiness"])),
        "stream_b_frozen_specification_sha256": _sha256_file(
            Path(config["paths"]["stream_b_frozen_specification"])
        ),
        "stream_a_emg_policy_sha256": _sha256_file(policy_path),
        "execution_manifest_sha256": _sha256_file(root / "manifests" / "execution_manifest.tsv"),
        "participant_manifest_sha256": _sha256_file(
            root / "manifests" / "participant_execution_manifest.tsv"
        ),
        "manifest_rows": int(frame.shape[0]),
        "ready_participants": int(ready.shape[0]),
        "ready_runs": int(ready_runs),
        "deferred_participants": sorted(
            participant_frame.loc[participant_frame["execution_status"] != "ready", "subject_id"]
        ),
        "resource_snapshot": snapshot,
        "model_contract": (
            "39 regenerated-version predictors; continuous 64-Hz run clock; lags 0--51; outer LORO; "
            "inner leave-one-remaining-run-out; 50 absolute ridge penalties 1e-2--1e8; mean channel-wise "
            "prediction R2 with equal fold/channel weighting and larger-penalty tie; shared channel penalty; "
            "training-only unlagged-feature scaling; unpenalised intercept"
        ),
        "subtraction_contract": "adjusted = original - (full_prediction - intercept); intercept retained",
    }
    contract["contract_signature"] = _sha256_json(contract)
    _atomic_json(root / "manifests" / "frozen_execution_contract.json", contract)
    _atomic_text(root / "config_snapshot.yaml", yaml.safe_dump(dict(config), sort_keys=False))
    print(
        f"Frozen {frame.shape[0]} runs: {ready.shape[0]} ready participants / {ready_runs} runs; "
        f"deferred {', '.join(contract['deferred_participants']) or 'none'}",
        flush=True,
    )
    return root


def _load_frozen(config: Mapping[str, Any]) -> tuple[Path, dict[str, Any], pd.DataFrame]:
    root = _root(config)
    contract_path = root / "manifests" / "frozen_execution_contract.json"
    manifest_path = root / "manifests" / "execution_manifest.tsv"
    if not contract_path.is_file() or not manifest_path.is_file():
        raise SystemicContractError("Run the freeze stage before fitting")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("version") != OUTPUT_VERSION or contract.get("feature_version") != FEATURE_VERSION:
        raise SystemicContractError("Frozen execution contract has the wrong version")
    if _sha256_file(manifest_path) != contract["execution_manifest_sha256"]:
        raise SystemicContractError("Frozen execution manifest hash changed")
    if _sha256_file(Path(config["paths"]["stream_b_readiness"])) != contract["stream_b_readiness_sha256"]:
        raise SystemicContractError("Canonical Stream B readiness changed after freeze")
    if _sha256_file(Path(config["paths"]["stream_a_emg_policy"])) != contract["stream_a_emg_policy_sha256"]:
        raise SystemicContractError("Stream A EMG policy changed after freeze")
    manifest = pd.read_csv(manifest_path, sep="\t", dtype=str).fillna("")
    manifest["run"] = pd.to_numeric(manifest["run"], errors="raise").astype(int)
    return root, contract, manifest


def _fold_dir(root: Path, subject: str, heldout: int) -> Path:
    return root / "participants" / subject / "folds" / f"heldout_run-{heldout}"


def _fold_path(root: Path, subject: str, heldout: int, outcome: str) -> Path:
    return _fold_dir(root, subject, heldout) / f"{outcome}.npz"


def _subject_signature(
    config_path: Path, contract: Mapping[str, Any], subject_rows: pd.DataFrame
) -> str:
    inputs = []
    for row in subject_rows.sort_values("run").to_dict("records"):
        inputs.append(
            {
                "run": int(row["run"]),
                "feature_sha256": row["feature_sha256"],
                "metadata_sha256": row["feature_metadata_sha256"],
                "missing_event_sha256": row["missing_event_sha256"],
                "cleaned_signal_sha256": row["cleaned_signal_sha256"],
                "local_mask_sha256": row["local_mask_sha256"],
            }
        )
    return _sha256_json(
        {
            "version": OUTPUT_VERSION,
            "feature_version": FEATURE_VERSION,
            "contract_signature": contract["contract_signature"],
            "config_sha256": _sha256_file(config_path),
            "module_sha256": _sha256_file(Path(__file__)),
            "trf_pilot_sha256": _sha256_file(Path(trf_pilot.__file__)),
            "subject": str(subject_rows.iloc[0]["subject_id"]),
            "inputs": inputs,
            "outcomes": OUTCOMES,
        }
    )


def _target_config(config: Mapping[str, Any]) -> dict[str, Any]:
    settings = config["cohort_refit"]
    return {
        "pilot": {
            "target_sfreq_hz": settings["target_sfreq_hz"],
            "conversation_duration_s": settings["conversation_duration_s"],
            "eeg": settings["eeg"],
        }
    }


def _combine_validity(
    base: np.ndarray,
    target_valid: np.ndarray,
    missing_lm_response: np.ndarray,
    feature_invalid: np.ndarray,
    response_invalid: np.ndarray,
    lags: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Union one local predictor mask with existing masks on the unchanged clock."""
    arrays = [
        np.asarray(value, dtype=bool)
        for value in (base, target_valid, missing_lm_response, feature_invalid, response_invalid)
    ]
    if len({value.shape for value in arrays}) != 1:
        raise ValueError("Validity masks must share one run clock")
    base_mask, target_mask, missing, local_feature, local_response = arrays
    prelocal = base_mask & target_mask
    prelocal_lag = trf_pilot._valid_lag_mask(prelocal, lags, missing)
    valid_raw = prelocal & ~local_feature
    valid_lag = trf_pilot._valid_lag_mask(valid_raw, lags, missing)
    incremental = prelocal_lag & ~valid_lag
    if not np.array_equal(incremental, local_response & prelocal_lag):
        raise ValueError("Local feature invalidity and approved response propagation disagree")
    support = np.zeros(valid_raw.size, dtype=bool)
    endpoints = np.flatnonzero(valid_lag)
    for lag in lags:
        support[endpoints - int(lag)] = True
    return valid_raw, valid_lag, support, incremental


def _fold_partitions(runs: Sequence[int], heldout: int) -> tuple[list[int], list[tuple[int, list[int]]]]:
    ordered = [int(value) for value in runs]
    if heldout not in ordered:
        raise ValueError("Held-out run is absent")
    outer = [run for run in ordered if run != heldout]
    return outer, [(validation, [run for run in outer if run != validation]) for validation in outer]


def _load_run(config: Mapping[str, Any], row: Mapping[str, Any]) -> trf_pilot.RunData:
    for key, hash_key in (
        ("feature_path", "feature_sha256"),
        ("feature_metadata_path", "feature_metadata_sha256"),
        ("missing_event_path", "missing_event_sha256"),
        ("cleaned_signal_path", "cleaned_signal_sha256"),
    ):
        path = Path(str(row[key]))
        if not path.is_file() or _sha256_file(path) != row[hash_key]:
            raise SystemicContractError(f"Frozen input changed or vanished: {path}")
    feature_path = Path(str(row["feature_path"]))
    with np.load(feature_path, allow_pickle=False) as stored:
        time_seconds = stored["time_seconds"].copy()
        predictors = stored["features"].copy()
        predictor_names = tuple(stored["column_names"].astype(str))
        base = stored["base_feature_valid_mask"].astype(bool)
        missing = stored["lag_expanded_missing_lm_mask"].astype(bool)
        b_lag = stored["lag_valid_mask"].astype(bool)
        lags = stored["lag_samples"].astype(int)
    paths = SimpleNamespace(run=int(row["run"]), filtered_fif=Path(str(row["cleaned_signal_path"])))
    signals, channels, eeg_details, eeg_support = trf_pilot._read_eeg_outcomes(
        paths, _target_config(config)
    )
    settings = config["cohort_refit"]
    target_sfreq = float(settings["target_sfreq_hz"])
    target_edge = max(
        int(np.ceil(float(settings["validity"]["non_fir_edge_seconds"]) * target_sfreq)),
        int(np.ceil(eeg_support * target_sfreq / float(settings["eeg"]["source_sfreq_hz"]))),
    )
    target_valid = np.isfinite(np.stack([signals[name] for name in OUTCOMES])).all(axis=(0, 2))
    target_valid[:target_edge] = False
    target_valid[-target_edge:] = False
    prelocal_raw = base & target_valid
    local_arrays: dict[str, np.ndarray] = {}
    local_path_text = str(row.get("local_mask_path", ""))
    if local_path_text:
        local_path = Path(local_path_text)
        if _sha256_file(local_path) != row["local_mask_sha256"]:
            raise SystemicContractError(f"Frozen local mask changed: {local_path}")
        with np.load(local_path, allow_pickle=False) as stored:
            local_arrays = {key: stored[key].astype(bool) for key in stored.files}
    zeros = np.zeros(base.size, dtype=bool)
    feature_invalid = local_arrays.get("feature_invalid", zeros)
    response_invalid = local_arrays.get("response_invalid", zeros)
    if not local_path_text:
        # The no-mask case has no incremental response exclusion by definition.
        response_invalid = zeros
    try:
        valid_raw, valid_lag, support, incremental = _combine_validity(
            base, target_valid, missing, feature_invalid, response_invalid, lags
        )
    except ValueError as error:
        raise SystemicContractError(str(error)) from error
    if not np.all(valid_lag <= b_lag):
        raise SystemicContractError("Target/local validity unexpectedly restores a Stream B-invalid endpoint")
    details = {
        "feature_version": FEATURE_VERSION,
        "predictor_names": predictor_names,
        "eeg": eeg_details,
        "target_edge_samples": target_edge,
        "base_feature_valid_samples": int(base.sum()),
        "target_valid_samples": int(target_valid.sum()),
        "valid_raw_samples": int(valid_raw.sum()),
        "valid_lag_samples": int(valid_lag.sum()),
        "local_mask_path": local_path_text,
        "local_feature_invalid_samples": int(feature_invalid.sum()),
        "local_incremental_lag_exclusions": int(incremental.sum()),
        "masks": {key: int(value.sum()) for key, value in local_arrays.items()},
    }
    data = trf_pilot.RunData(
        run=int(row["run"]),
        time_seconds=time_seconds,
        predictors=predictors,
        predictor_available=np.isfinite(predictors).all(axis=1),
        valid_raw=valid_raw,
        valid_lag=valid_lag,
        support_raw=support,
        missing_lm_response=missing,
        signals=signals,
        channel_names=tuple(channels),
        details=details,
    )
    # Retain every input and final mask for the held-out artifact.
    data.details["mask_arrays"] = {
        "stream_b_base_feature_valid_mask": base,
        "target_valid_mask": target_valid,
        "prelocal_valid_raw_mask": prelocal_raw,
        "local_raw_corruption_mask": local_arrays.get("raw_transient", zeros),
        "local_processing_buffer_only_mask": local_arrays.get("processing_buffer_only", zeros),
        "local_feature_invalid_mask": feature_invalid,
        "local_lag_propagation_only_mask": local_arrays.get("lag_propagation_only", zeros),
        "local_response_invalid_mask": response_invalid,
        "local_incremental_lag_exclusion_mask": incremental,
    }
    return data


def _assembled(
    runs: Sequence[trf_pilot.RunData], means: np.ndarray, stds: np.ndarray, lags: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x_parts: list[np.ndarray] = []
    y_parts: dict[str, list[np.ndarray]] = {name: [] for name in OUTCOMES}
    for run in runs:
        endpoints = np.flatnonzero(run.valid_lag)
        x = np.concatenate([run.predictors[endpoints - lag] for lag in lags], axis=1)
        x = x.reshape(x.shape[0], len(lags), means.size).astype(np.float64, copy=False)
        x -= means[np.newaxis, np.newaxis, :]
        x /= stds[np.newaxis, np.newaxis, :]
        x_parts.append(x.reshape(x.shape[0], -1))
        for outcome in OUTCOMES:
            y_parts[outcome].append(run.signals[outcome][endpoints].astype(np.float64, copy=False))
    return np.concatenate(x_parts), {
        outcome: np.concatenate(values) for outcome, values in y_parts.items()
    }


def _selection_paths(
    x_train: np.ndarray,
    y_train: Mapping[str, np.ndarray],
    x_valid: np.ndarray,
    y_valid: Mapping[str, np.ndarray],
    alphas: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Exact, equally channel-weighted prediction-R2 path for all three targets."""
    x_mean, eigenvalues, vectors = trf_pilot._ridge_eigensystem(x_train)
    train_x = x_train - x_mean
    valid_x = x_valid - x_mean
    valid_gram_eigen = vectors.T @ (valid_x.T @ valid_x) @ vectors
    inverse = 1.0 / (eigenvalues[:, None] + alphas[None, :])
    scores: dict[str, np.ndarray] = {}
    undefined: dict[str, int] = {}
    for outcome in OUTCOMES:
        y_mean = y_train[outcome].mean(axis=0)
        train_y = y_train[outcome] - y_mean
        valid_y = y_valid[outcome] - y_mean
        cross = vectors.T @ (train_x.T @ train_y)
        valid_cross = vectors.T @ (valid_x.T @ valid_y)
        sst = np.sum((y_valid[outcome] - y_valid[outcome].mean(axis=0)) ** 2, axis=0)
        keep = sst > 0.0
        undefined[outcome] = int((~keep).sum())
        if not keep.any():
            scores[outcome] = np.full(alphas.size, np.nan)
            continue
        u = cross[:, keep]
        v = valid_cross[:, keep]
        weights = 1.0 / sst[keep]
        linear = np.sum(u * v * weights[None, :], axis=1)
        weighted_u = u * np.sqrt(weights)[None, :]
        quadratic = weighted_u @ weighted_u.T
        quadratic *= valid_gram_eigen.T
        squared_error = (
            np.sum(valid_y[:, keep] ** 2, axis=0).dot(weights)
            - 2.0 * (linear[:, None] * inverse).sum(axis=0)
            + (inverse * (quadratic @ inverse)).sum(axis=0)
        )
        scores[outcome] = 1.0 - squared_error / int(keep.sum())
    return scores, undefined


def _outer_fits(
    x_train: np.ndarray,
    y_train: Mapping[str, np.ndarray],
    x_test: np.ndarray,
    selected: Mapping[str, float],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    x_mean, eigenvalues, vectors = trf_pilot._ridge_eigensystem(x_train)
    train_x = x_train - x_mean
    output: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for outcome in OUTCOMES:
        y_mean = y_train[outcome].mean(axis=0)
        cross = vectors.T @ (train_x.T @ (y_train[outcome] - y_mean))
        coefficients = vectors @ (cross / (eigenvalues[:, None] + selected[outcome]))
        intercept = y_mean - x_mean @ coefficients
        prediction = intercept[None, :] + x_test @ coefficients
        output[outcome] = coefficients, intercept, prediction
    return output


def _checkpoint_valid(
    root: Path, subject: str, heldout: int, signature: str
) -> tuple[bool, str]:
    checkpoint_path = _fold_dir(root, subject, heldout) / "checkpoint.json"
    if not checkpoint_path.is_file():
        return False, "checkpoint absent"
    try:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("subject_signature") != signature:
            return False, "signature mismatch"
        for outcome in OUTCOMES:
            path = _fold_path(root, subject, heldout, outcome)
            if not path.is_file() or _sha256_file(path) != checkpoint["outputs"][outcome]["sha256"]:
                return False, f"{outcome} hash mismatch"
            with np.load(path, allow_pickle=False) as stored:
                if str(stored["input_signature"]) != signature:
                    return False, f"{outcome} embedded signature mismatch"
        return True, "valid"
    except Exception as error:
        return False, f"invalid checkpoint: {error}"


def _score_rows(subject: str, heldout: int, outcome: str, stored: Mapping[str, Any]) -> list[dict[str, Any]]:
    valid = np.asarray(stored["valid_lag_mask"], dtype=bool)
    original = np.asarray(stored["original"], dtype=np.float64)[valid]
    prediction = np.asarray(stored["full_prediction"], dtype=np.float64)[valid]
    feature = np.asarray(stored["feature_prediction"], dtype=np.float64)[valid]
    adjusted = np.asarray(stored["adjusted"], dtype=np.float64)[valid]
    metrics = _channel_metrics(original, prediction)

    def variance_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        num = np.sum((numerator - numerator.mean(axis=0)) ** 2, axis=0)
        den = np.sum((denominator - denominator.mean(axis=0)) ** 2, axis=0)
        return np.divide(num, den, out=np.full(den.shape, np.nan), where=den > 0.0)

    feature_ratio = variance_ratio(feature, original)
    adjusted_ratio = variance_ratio(adjusted, original)
    rows: list[dict[str, Any]] = []
    for index, channel in enumerate(np.asarray(stored["channel_names"]).astype(str)):
        rows.append(
            {
                "subject_id": subject,
                "heldout_run": heldout,
                "target": outcome,
                "channel": channel,
                "n_heldout_samples": int(valid.sum()),
                "heldout_seconds": float(valid.sum() / 64.0),
                "training_samples": int(stored["retained_training_samples"]),
                "training_seconds": float(stored["retained_training_samples"] / 64.0),
                "selected_alpha": float(stored["alpha"]),
                "pearson_r": metrics["pearson_r"][index],
                "prediction_r2": metrics["prediction_r2"][index],
                "prediction_target_variance_ratio": metrics["prediction_variance_ratio"][index],
                "feature_prediction_target_variance_ratio": feature_ratio[index],
                "subtraction_mean_abs": float(np.mean(np.abs(feature[:, index]))),
                "subtraction_rms": float(np.sqrt(np.mean(feature[:, index] ** 2))),
                "adjusted_original_variance_ratio": adjusted_ratio[index],
                "constant_observed": bool(metrics["constant_observed"][index]),
                "constant_prediction": bool(metrics["constant_prediction"][index]),
            }
        )
    return rows


def fit_participant(config_path: Path, config: Mapping[str, Any], subject: str) -> None:
    started = time.perf_counter()
    root, contract, manifest = _load_frozen(config)
    rows = manifest.loc[manifest["subject_id"] == subject].sort_values("run").copy()
    if rows.empty or set(rows["participant_execution_status"]) != {"ready"}:
        raise ValueError(f"{subject} is not a ready participant in the frozen manifest")
    signature = _subject_signature(config_path, contract, rows)
    runs_by_id = {int(row["run"]): _load_run(config, row) for row in rows.to_dict("records")}
    run_ids = sorted(runs_by_id)
    reference = runs_by_id[run_ids[0]]
    if any(run.channel_names != reference.channel_names for run in runs_by_id.values()):
        raise ValueError(f"EEG channel order changes across {subject} runs")
    predictor_names = tuple(reference.details["predictor_names"])
    if any(tuple(run.details["predictor_names"]) != predictor_names for run in runs_by_id.values()):
        raise SystemicContractError(f"Predictor order changes across {subject} runs")
    settings = config["cohort_refit"]
    lags = np.arange(int(settings["lags_samples"][0]), int(settings["lags_samples"][1]) + 1)
    alpha_config = settings["alpha_grid"]
    alphas = np.logspace(
        np.log10(float(alpha_config["minimum"])),
        np.log10(float(alpha_config["maximum"])),
        int(alpha_config["count"]),
    )
    reused = 0
    fitted_count = 0
    for heldout in run_ids:
        complete, reason = _checkpoint_valid(root, subject, heldout, signature)
        if complete:
            reused += 1
            print(f"{subject}: heldout run-{heldout} checkpoint valid; reusing", flush=True)
            continue
        print(f"{subject}: fitting heldout run-{heldout} ({reason})", flush=True)
        outer_train_ids, inner_partitions = _fold_partitions(run_ids, heldout)
        inner_scores: dict[str, list[np.ndarray]] = {name: [] for name in OUTCOMES}
        inner_undefined: dict[str, list[int]] = {name: [] for name in OUTCOMES}
        inner_means: list[np.ndarray] = []
        inner_stds: list[np.ndarray] = []
        inner_constants: list[np.ndarray] = []
        inner_training_runs: list[list[int]] = []
        for validation, training_ids in inner_partitions:
            means, stds, constants = trf_pilot._scaling([runs_by_id[run] for run in training_ids])
            x_train, y_train = _assembled([runs_by_id[run] for run in training_ids], means, stds, lags)
            x_valid, y_valid = _assembled([runs_by_id[validation]], means, stds, lags)
            paths, undefined = _selection_paths(x_train, y_train, x_valid, y_valid, alphas)
            for outcome in OUTCOMES:
                inner_scores[outcome].append(paths[outcome])
                inner_undefined[outcome].append(undefined[outcome])
            inner_means.append(means)
            inner_stds.append(stds)
            inner_constants.append(constants)
            inner_training_runs.append(training_ids)
            del x_train, y_train, x_valid, y_valid
        selected: dict[str, float] = {}
        mean_scores: dict[str, np.ndarray] = {}
        for outcome in OUTCOMES:
            mean = np.nanmean(np.vstack(inner_scores[outcome]), axis=0)
            if not np.isfinite(mean).any():
                raise ValueError(f"All inner validation R2 values undefined: {subject}/{heldout}/{outcome}")
            selected[outcome] = _select_alpha(mean, alphas, larger_tie=True)
            mean_scores[outcome] = mean
        means, stds, constants = trf_pilot._scaling([runs_by_id[run] for run in outer_train_ids])
        x_train, y_train = _assembled([runs_by_id[run] for run in outer_train_ids], means, stds, lags)
        x_test, y_test = _assembled([runs_by_id[heldout]], means, stds, lags)
        fitted = _outer_fits(x_train, y_train, x_test, selected)
        heldout_data = runs_by_id[heldout]
        endpoints = np.flatnonzero(heldout_data.valid_lag)
        train_samples = sum(int(runs_by_id[run].valid_lag.sum()) for run in outer_train_ids)
        mask_arrays = heldout_data.details["mask_arrays"]
        outputs: dict[str, dict[str, Any]] = {}
        for outcome in OUTCOMES:
            coefficients, intercept, prediction = fitted[outcome]
            feature_prediction = prediction - intercept[None, :]
            original = heldout_data.signals[outcome].astype(np.float32)
            full_prediction = np.full_like(original, np.nan)
            full_feature = np.full_like(original, np.nan)
            adjusted = np.full_like(original, np.nan)
            adjusted_values = y_test[outcome] - feature_prediction
            exact_reconstruction = float(
                np.max(np.abs(adjusted_values + feature_prediction - y_test[outcome]))
            )
            if exact_reconstruction > 1e-10:
                raise SystemicContractError(
                    f"Float64 subtraction reconstruction failed: {exact_reconstruction}"
                )
            full_prediction[endpoints] = prediction.astype(np.float32)
            full_feature[endpoints] = feature_prediction.astype(np.float32)
            adjusted[endpoints] = adjusted_values.astype(np.float32)
            stored_reconstruction = float(
                np.max(np.abs(adjusted[endpoints].astype(np.float64) + full_feature[endpoints] - original[endpoints]))
            )
            stored_scale = float(
                max(
                    1.0,
                    np.max(np.abs(original[endpoints])),
                    np.max(np.abs(full_feature[endpoints])),
                    np.max(np.abs(adjusted[endpoints])),
                )
            )
            stored_tolerance = float(8.0 * np.finfo(np.float32).eps * stored_scale)
            if stored_reconstruction > stored_tolerance:
                raise SystemicContractError(
                    "Float32 subtraction round-trip failed: "
                    f"{stored_reconstruction} > {stored_tolerance}"
                )
            metrics = _channel_metrics(y_test[outcome], prediction)
            path = _fold_path(root, subject, heldout, outcome)
            _atomic_npz(
                path,
                original=original,
                full_prediction=full_prediction,
                feature_prediction=full_feature,
                adjusted=adjusted,
                intercept=intercept,
                coefficients=coefficients.reshape(len(lags), len(predictor_names), len(heldout_data.channel_names)),
                valid_lag_mask=heldout_data.valid_lag,
                valid_raw_mask=heldout_data.valid_raw,
                support_raw_mask=heldout_data.support_raw,
                missing_lm_response_mask=heldout_data.missing_lm_response,
                time_seconds=heldout_data.time_seconds,
                channel_names=np.asarray(heldout_data.channel_names),
                predictor_names=np.asarray(predictor_names),
                lag_samples=lags,
                lag_seconds=lags.astype(float) / 64.0,
                alpha=np.asarray(selected[outcome]),
                alphas=alphas,
                inner_fold_r2=np.vstack(inner_scores[outcome]),
                inner_mean_r2=mean_scores[outcome],
                inner_undefined_channels=np.asarray(inner_undefined[outcome]),
                inner_validation_runs=np.asarray(outer_train_ids),
                inner_training_runs=np.asarray(inner_training_runs),
                inner_scaling_mean=np.vstack(inner_means),
                inner_scaling_std=np.vstack(inner_stds),
                inner_scaling_constant=np.vstack(inner_constants),
                outer_train_runs=np.asarray(outer_train_ids),
                scaling_mean=means,
                scaling_std=stds,
                scaling_constant=constants,
                heldout_run=np.asarray(heldout),
                retained_training_samples=np.asarray(train_samples),
                retained_heldout_samples=np.asarray(endpoints.size),
                r2_by_channel=metrics["prediction_r2"],
                pearson_r_by_channel=metrics["pearson_r"],
                prediction_target_variance_ratio_by_channel=metrics["prediction_variance_ratio"],
                input_signature=np.asarray(signature),
                feature_version=np.asarray(FEATURE_VERSION),
                trf_output_version=np.asarray(OUTPUT_VERSION),
                feature_cache_sha256=np.asarray(rows.loc[rows["run"] == heldout, "feature_sha256"].iloc[0]),
                cleaned_signal_sha256=np.asarray(
                    rows.loc[rows["run"] == heldout, "cleaned_signal_sha256"].iloc[0]
                ),
                reconstruction_float64_max_abs=np.asarray(exact_reconstruction),
                reconstruction_float32_max_abs=np.asarray(stored_reconstruction),
                reconstruction_float32_tolerance=np.asarray(stored_tolerance),
                target_details_json=np.asarray(json.dumps(heldout_data.details["eeg"], sort_keys=True)),
                **mask_arrays,
            )
            outputs[outcome] = {"path": str(path), "sha256": _sha256_file(path), "size_bytes": path.stat().st_size}
        checkpoint = {
            "subject_id": subject,
            "heldout_run": heldout,
            "subject_signature": signature,
            "feature_version": FEATURE_VERSION,
            "trf_output_version": OUTPUT_VERSION,
            "outputs": outputs,
            "outer_train_runs": outer_train_ids,
            "inner_validation_runs": outer_train_ids,
            "selected_penalties": selected,
            "retained_training_samples": train_samples,
            "retained_heldout_samples": int(endpoints.size),
            "channel_order_sha256": _sha256_json(list(heldout_data.channel_names)),
            "time_grid_sha256": _sha256_json(heldout_data.time_seconds.tolist()),
            "reconstruction_verified": True,
            "no_cross_run_lags": True,
            "heldout_isolation_verified": heldout not in outer_train_ids and all(
                heldout not in item for item in inner_training_runs
            ),
            "completed_at": datetime.now(UTC).isoformat(),
        }
        _atomic_json(_fold_dir(root, subject, heldout) / "checkpoint.json", checkpoint)
        fitted_count += 1
        del x_train, y_train, x_test, y_test, fitted
    score_rows: list[dict[str, Any]] = []
    checkpoint_hashes: dict[str, str] = {}
    for heldout in run_ids:
        valid, reason = _checkpoint_valid(root, subject, heldout, signature)
        if not valid:
            raise SystemicContractError(f"Post-fit checkpoint validation failed for {subject}/run-{heldout}: {reason}")
        checkpoint_path = _fold_dir(root, subject, heldout) / "checkpoint.json"
        checkpoint_hashes[str(heldout)] = _sha256_file(checkpoint_path)
        for outcome in OUTCOMES:
            with np.load(_fold_path(root, subject, heldout, outcome), allow_pickle=False) as stored:
                score_rows.extend(_score_rows(subject, heldout, outcome, stored))
    score_path = root / "participants" / subject / "scores" / "channel_fold_scores.tsv"
    scores = _atomic_table(score_path, score_rows)
    fold_summary = (
        scores.groupby(["subject_id", "target", "heldout_run"], sort=True)
        .agg(
            mean_channel_pearson_r=("pearson_r", "mean"),
            median_channel_pearson_r=("pearson_r", "median"),
            mean_channel_prediction_r2=("prediction_r2", "mean"),
            median_channel_prediction_r2=("prediction_r2", "median"),
            mean_channel_prediction_target_variance_ratio=("prediction_target_variance_ratio", "mean"),
            mean_channel_feature_prediction_target_variance_ratio=(
                "feature_prediction_target_variance_ratio", "mean"
            ),
            mean_channel_adjusted_original_variance_ratio=("adjusted_original_variance_ratio", "mean"),
            selected_alpha=("selected_alpha", "first"),
            heldout_seconds=("heldout_seconds", "first"),
            training_seconds=("training_seconds", "first"),
        )
        .reset_index()
    )
    fold_path = root / "participants" / subject / "scores" / "fold_summary.tsv"
    _atomic_table(fold_path, fold_summary.to_dict("records"))
    elapsed = time.perf_counter() - started
    peak_raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_bytes = peak_raw if sys.platform == "darwin" else peak_raw * 1024
    subject_root = root / "participants" / subject
    runtime = {
        "subject_id": subject,
        "elapsed_seconds": elapsed,
        "peak_memory_bytes": peak_bytes,
        "peak_memory_gib": peak_bytes / 1024**3,
        "participant_workers": 1,
        "blas_threads": 1,
        "new_folds_fitted": fitted_count,
        "validated_folds_reused": reused,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(subject_root / "runtime.json", runtime)
    provenance = {
        "subject_id": subject,
        "subject_signature": signature,
        "feature_version": FEATURE_VERSION,
        "trf_output_version": OUTPUT_VERSION,
        "eligible_runs": run_ids,
        "config_sha256": _sha256_file(config_path),
        "frozen_contract_sha256": _sha256_file(root / "manifests" / "frozen_execution_contract.json"),
        "execution_manifest_sha256": contract["execution_manifest_sha256"],
        "historical_fits_coefficients_or_penalties_reused": False,
        "target_preprocessing": "existing broadband voltage; alpha/beta MNE zero-phase FIR, squared Hilbert amplitude, natural log before regression",
        "scaling": "unlagged predictors scaled using only lag-supported samples in each training partition",
        "selection": "mean channel-wise prediction R2; equal valid-channel and inner-fold weighting; larger-alpha exact tie",
        "subtraction": "feature prediction only; fitted intercept retained",
        "no_baseline_correction_or_detrending": True,
    }
    _atomic_json(subject_root / "provenance.json", provenance)
    completion = {
        "subject_id": subject,
        "status": "complete",
        "subject_signature": signature,
        "runs": run_ids,
        "folds": len(run_ids),
        "targets": list(OUTCOMES),
        "checkpoint_sha256": checkpoint_hashes,
        "channel_scores_path": str(score_path),
        "channel_scores_sha256": _sha256_file(score_path),
        "fold_summary_path": str(fold_path),
        "fold_summary_sha256": _sha256_file(fold_path),
        "runtime_path": str(subject_root / "runtime.json"),
        "runtime_sha256": _sha256_file(subject_root / "runtime.json"),
        "provenance_path": str(subject_root / "provenance.json"),
        "provenance_sha256": _sha256_file(subject_root / "provenance.json"),
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(subject_root / "COMPLETE.json", completion)
    print(
        f"{subject}: complete ({len(run_ids)} folds x {len(OUTCOMES)} targets; "
        f"{elapsed / 60:.1f} min; peak {peak_bytes / 1024**3:.2f} GiB)",
        flush=True,
    )


def _subject_complete(root: Path, subject: str, expected_runs: Sequence[int]) -> tuple[bool, str]:
    path = root / "participants" / subject / "COMPLETE.json"
    if not path.is_file():
        return False, "completion marker absent"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("status") != "complete" or value.get("runs") != list(expected_runs):
            return False, "completion marker mismatch"
        for run in expected_runs:
            checkpoint = _fold_dir(root, subject, run) / "checkpoint.json"
            if _sha256_file(checkpoint) != value["checkpoint_sha256"][str(run)]:
                return False, f"run-{run} checkpoint changed"
        return True, "complete"
    except Exception as error:
        return False, str(error)


def run_cohort(config_path: Path, config: Mapping[str, Any]) -> None:
    root, _, manifest = _load_frozen(config)
    subjects = sorted(
        manifest.loc[manifest["participant_execution_status"] == "ready", "subject_id"].unique()
    )
    run_record_path = root / "execution" / "controller_status.json"
    started = time.perf_counter()
    status: dict[str, Any] = {
        "started_at": datetime.now(UTC).isoformat(),
        "subjects": {},
        "participant_workers": 1,
        "blas_threads": 1,
    }
    for index, subject in enumerate(subjects):
        expected_runs = sorted(
            manifest.loc[manifest["subject_id"] == subject, "run"].astype(int).tolist()
        )
        complete, reason = _subject_complete(root, subject, expected_runs)
        if complete:
            print(f"controller: {subject} already complete and hash-validated", flush=True)
            status["subjects"][subject] = {"status": "reused_complete", "reason": reason}
            _atomic_json(run_record_path, status)
            continue
        disk = _check_disk(config, remaining_fraction=(len(subjects) - index) / len(subjects))
        print(
            f"controller: starting {subject} ({index + 1}/{len(subjects)}); "
            f"disk free {disk['free_bytes'] / 1024**3:.1f} GiB",
            flush=True,
        )
        environment = os.environ.copy()
        for name in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
        ):
            environment[name] = "1"
        command = [
            sys.executable,
            "-m",
            "turntaking.revision.trf_stream_a_cohort_refit",
            "--config",
            str(config_path.resolve()),
            "participant",
            "--subject",
            subject,
        ]
        participant_started = time.perf_counter()
        result = subprocess.run(command, cwd=Path(__file__).resolve().parents[3], env=environment)
        elapsed = time.perf_counter() - participant_started
        if result.returncode == 20:
            status["subjects"][subject] = {"status": "systemic_failure", "returncode": 20, "elapsed_seconds": elapsed}
            _atomic_json(run_record_path, status)
            raise SystemicContractError(f"Systemic contract failure while fitting {subject}")
        if result.returncode != 0:
            status["subjects"][subject] = {
                "status": "isolated_failure", "returncode": result.returncode, "elapsed_seconds": elapsed
            }
            _atomic_json(run_record_path, status)
            print(f"controller: isolated failure for {subject}; continuing ready participants", flush=True)
            continue
        complete, reason = _subject_complete(root, subject, expected_runs)
        if not complete:
            status["subjects"][subject] = {"status": "isolated_failure", "reason": reason, "elapsed_seconds": elapsed}
        else:
            status["subjects"][subject] = {"status": "complete", "elapsed_seconds": elapsed}
        _atomic_json(run_record_path, status)
    status["elapsed_seconds"] = time.perf_counter() - started
    status["finished_at"] = datetime.now(UTC).isoformat()
    _atomic_json(run_record_path, status)
    finalize(config_path, config)


def finalize(config_path: Path, config: Mapping[str, Any]) -> Path:
    root, contract, manifest = _load_frozen(config)
    participant_rows: list[dict[str, Any]] = []
    score_frames: list[pd.DataFrame] = []
    runtime_rows: list[dict[str, Any]] = []
    completion_by_subject: dict[str, bool] = {}
    for subject, group in manifest.groupby("subject_id", sort=True):
        runs = sorted(group["run"].astype(int).tolist())
        frozen_status = str(group["participant_execution_status"].iloc[0])
        if frozen_status == "ready":
            complete, reason = _subject_complete(root, subject, runs)
        else:
            complete, reason = False, str(group["deferred_reason"].iloc[0])
        completion_by_subject[subject] = complete
        status = "complete" if complete else ("deferred" if frozen_status != "ready" else "failed_or_incomplete")
        participant_rows.append(
            {
                "subject_id": subject,
                "dyad_id": group["dyad_id"].iloc[0],
                "n_runs": len(runs),
                "eligible_runs": " | ".join(map(str, runs)),
                "status": status,
                "reason": reason,
                "completed_folds": len(runs) if complete else 0,
                "completed_targets": len(runs) * len(OUTCOMES) if complete else 0,
            }
        )
        if complete:
            score_path = root / "participants" / subject / "scores" / "channel_fold_scores.tsv"
            score_frames.append(pd.read_csv(score_path, sep="\t"))
            runtime_rows.append(json.loads((root / "participants" / subject / "runtime.json").read_text()))
    participant_frame = _atomic_table(root / "manifests" / "participant_completion_manifest.tsv", participant_rows)
    trf_rows: list[dict[str, Any]] = []
    for row in manifest.sort_values(["subject_id", "run"]).to_dict("records"):
        subject = str(row["subject_id"])
        run = int(row["run"])
        if completion_by_subject[subject]:
            status = "complete"
            reason = ""
        elif row["participant_execution_status"] == "deferred":
            status = "deferred"
            reason = row["deferred_reason"]
        else:
            status = "failed_or_incomplete"
            reason = "participant did not produce a hash-validated complete checkpoint set"
        for outcome in OUTCOMES:
            path = _fold_path(root, subject, run, outcome)
            trf_rows.append(
                {
                    "subject_id": subject,
                    "run": run,
                    "signal": outcome,
                    "heldout_path": str(path) if status == "complete" else "",
                    "feature_version": FEATURE_VERSION,
                    "trf_output_version": OUTPUT_VERSION,
                    "status": status,
                    "reason": reason,
                    "heldout_sha256": _sha256_file(path) if status == "complete" else "",
                    "dyad_id": row["dyad_id"],
                    "emg_qc_status": row["emg_qc_status"],
                    "local_mask_path": row["local_mask_path"],
                }
            )
    all_manifest_path = root / "handoff" / "stream_d_trf_run_manifest.csv"
    trf_frame = _atomic_table(all_manifest_path, trf_rows, sep=",")
    completed_manifest_path = root / "handoff" / "stream_d_trf_run_manifest_completed_only.csv"
    _atomic_table(
        completed_manifest_path,
        trf_frame.loc[trf_frame["status"] == "complete"].to_dict("records"),
        sep=",",
    )
    if score_frames:
        scores = pd.concat(score_frames, ignore_index=True)
        _atomic_table(root / "summaries" / "channel_fold_scores.tsv", scores.to_dict("records"))
        fold_summary = (
            scores.groupby(["subject_id", "target", "heldout_run"], sort=True)
            .agg(
                mean_channel_pearson_r=("pearson_r", "mean"),
                median_channel_pearson_r=("pearson_r", "median"),
                mean_channel_prediction_r2=("prediction_r2", "mean"),
                median_channel_prediction_r2=("prediction_r2", "median"),
                mean_prediction_target_variance_ratio=("prediction_target_variance_ratio", "mean"),
                mean_feature_prediction_target_variance_ratio=(
                    "feature_prediction_target_variance_ratio", "mean"
                ),
                mean_adjusted_original_variance_ratio=("adjusted_original_variance_ratio", "mean"),
                selected_alpha=("selected_alpha", "first"),
                heldout_seconds=("heldout_seconds", "first"),
                training_seconds=("training_seconds", "first"),
            )
            .reset_index()
        )
        _atomic_table(root / "summaries" / "fold_summary.tsv", fold_summary.to_dict("records"))
        target_summary = (
            fold_summary.groupby("target", sort=True)
            .agg(
                participants=("subject_id", "nunique"),
                folds=("heldout_run", "count"),
                median_fold_mean_pearson_r=("mean_channel_pearson_r", "median"),
                mean_fold_mean_pearson_r=("mean_channel_pearson_r", "mean"),
                median_fold_mean_prediction_r2=("mean_channel_prediction_r2", "median"),
                mean_fold_mean_prediction_r2=("mean_channel_prediction_r2", "mean"),
                median_prediction_target_variance_ratio=(
                    "mean_prediction_target_variance_ratio", "median"
                ),
                median_feature_prediction_target_variance_ratio=(
                    "mean_feature_prediction_target_variance_ratio", "median"
                ),
                median_adjusted_original_variance_ratio=(
                    "mean_adjusted_original_variance_ratio", "median"
                ),
                total_heldout_seconds=("heldout_seconds", "sum"),
            )
            .reset_index()
        )
        _atomic_table(root / "summaries" / "target_summary.tsv", target_summary.to_dict("records"))
    else:
        scores = pd.DataFrame()
        fold_summary = pd.DataFrame()
        target_summary = pd.DataFrame()
    runtime_frame = _atomic_table(root / "summaries" / "participant_runtime.tsv", runtime_rows)
    completed_subjects = participant_frame.loc[participant_frame["status"] == "complete", "subject_id"].tolist()
    deferred_subjects = participant_frame.loc[participant_frame["status"] == "deferred", "subject_id"].tolist()
    failed_subjects = participant_frame.loc[
        participant_frame["status"] == "failed_or_incomplete", "subject_id"
    ].tolist()
    complete_rows = int((trf_frame["status"] == "complete").sum())
    handoff_status = "ready" if complete_rows == trf_frame.shape[0] else "partial_not_ready"
    handoff = {
        "role": "version_locked_regenerated_feature_refitted_trf_inputs",
        "status": handoff_status,
        "versions": {
            "feature_version": FEATURE_VERSION,
            "trf_feature_version": FEATURE_VERSION,
            "trf_output_version": OUTPUT_VERSION,
        },
        "paths": {
            "trf_run_manifest_csv": str(all_manifest_path),
            "completed_only_manifest_csv": str(completed_manifest_path),
            "artifact_run_manifest_csv": str(Path(config["paths"]["source_manifest"])),
        },
        "expected_sha256": {"trf_run_manifest_csv": _sha256_file(all_manifest_path)},
        "cohort_complete": handoff_status == "ready",
        "completed_subjects": completed_subjects,
        "deferred_subjects": deferred_subjects,
        "failed_or_incomplete_subjects": failed_subjects,
        "note": (
            "Do not set a Stream D input manifest to ready while this status is partial_not_ready. "
            "Deferred rows are retained explicitly and have blank heldout paths so the builder fails closed."
        ),
    }
    _atomic_text(root / "handoff" / "stream_d_handoff_status.yaml", yaml.safe_dump(handoff, sort_keys=False))
    storage = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    summary = {
        "version": OUTPUT_VERSION,
        "feature_version": FEATURE_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "frozen_contract_signature": contract["contract_signature"],
        "completed_participants": completed_subjects,
        "completed_participant_count": len(completed_subjects),
        "completed_run_count": int(
            manifest.loc[manifest["subject_id"].isin(completed_subjects), ["subject_id", "run"]]
            .drop_duplicates().shape[0]
        ),
        "completed_fold_count": int(
            manifest.loc[manifest["subject_id"].isin(completed_subjects), ["subject_id", "run"]]
            .drop_duplicates().shape[0]
        ),
        "completed_target_fold_count": complete_rows,
        "deferred_participants": deferred_subjects,
        "failed_or_incomplete_participants": failed_subjects,
        "runtime_seconds_sum": float(runtime_frame["elapsed_seconds"].sum()) if not runtime_frame.empty else 0.0,
        "peak_memory_gib_max": float(runtime_frame["peak_memory_gib"].max()) if not runtime_frame.empty else None,
        "output_storage_bytes": storage,
        "handoff_status": handoff_status,
        "manifest_path_for_stream_d": str(all_manifest_path),
    }
    _atomic_json(root / "completion_summary.json", summary)
    report = [
        "# Regenerated-LM cohort TRF refit",
        "",
        f"Feature version: `{FEATURE_VERSION}`. TRF output version: `{OUTPUT_VERSION}`.",
        "",
        f"Completed {len(completed_subjects)} participants and {summary['completed_fold_count']} outer folds "
        f"({complete_rows} target/folds). Deferred: {', '.join(deferred_subjects) or 'none'}. "
        f"Failed/incomplete: {', '.join(failed_subjects) or 'none'}.",
        "",
        "## Prediction summary",
        "",
        target_summary.to_markdown(index=False) if not target_summary.empty else "No complete prediction scores are available.",
        "",
        "## Coverage and resources",
        "",
        f"Participant runtime sum: {summary['runtime_seconds_sum'] / 3600:.2f} h. "
        f"Maximum isolated worker peak: {summary['peak_memory_gib_max']} GiB. "
        f"Output storage: {storage / 1024**3:.2f} GiB.",
        "",
        "## Stream D handoff",
        "",
        f"Status: `{handoff_status}`. Manifest: `{all_manifest_path}`. Deferred and incomplete rows are retained "
        "explicitly; a partial manifest is not labelled ready.",
        "",
        "No 1--10 Hz diagnostic target, epoch extraction, downstream statistics, or EEG inference was run.",
        "",
    ]
    _atomic_text(root / "report.md", "\n".join(report))
    print(
        f"Finalized: {len(completed_subjects)} participants, {summary['completed_fold_count']} folds, "
        f"handoff {handoff_status}",
        flush=True,
    )
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("freeze")
    subparsers.add_parser("run")
    participant = subparsers.add_parser("participant")
    participant.add_argument("--subject", required=True)
    subparsers.add_parser("finalize")
    arguments = parser.parse_args(argv)
    config_path = arguments.config.resolve()
    config = _load_yaml(config_path)
    try:
        if arguments.command == "freeze":
            freeze(config_path, config)
        elif arguments.command == "run":
            run_cohort(config_path, config)
        elif arguments.command == "participant":
            fit_participant(config_path, config, arguments.subject)
        elif arguments.command == "finalize":
            finalize(config_path, config)
        else:  # pragma: no cover
            raise AssertionError(arguments.command)
        return 0
    except SystemicContractError as error:
        print(f"SYSTEMIC CONTRACT ERROR: {error}", file=sys.stderr, flush=True)
        return 20
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
