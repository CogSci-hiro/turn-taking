"""Freeze the approved 31-participant Stream D exploratory cohort inputs."""

from __future__ import annotations

from turntaking.release.contract import site_selection

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import yaml


SIGNALS = ("erp_voltage", "log_alpha_power", "log_beta_power")
FROZEN_OUTPUTS = (
    "stream_a_ready_trf_manifest_31p.csv",
    "section1_master_event_table_31p.csv",
    "section1_artifact_run_manifest_31p.csv",
    "trf_identity_validation.tsv",
    "deferred_runs.tsv",
    "stream_d_section1_cohort_inputs_31p_v1.yaml",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_table(path: Path, frame: pd.DataFrame, *, sep: str = ",") -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, sep=sep, index=False)
    os.replace(temporary, path)


def _atomic_yaml(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(dict(value), sort_keys=False), encoding="utf-8")
    os.replace(temporary, path)


def _validate_frozen_package(
    output_root: Path, config: Mapping[str, Any], source_hashes: Mapping[str, str]
) -> None:
    contract_path = output_root / "frozen_input_contract.json"
    if not contract_path.is_file():
        raise FileExistsError(f"Incomplete frozen package at {output_root}")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if _load_yaml(output_root / "configuration.yaml") != config:
        raise ValueError(f"Frozen cohort configuration changed at {output_root}")
    if (
        contract["version"] != config["versions"]["freeze_version"]
        or contract["stream_a_commit"] != config["versions"]["stream_a_commit"]
        or contract["all_heldout_hashes_and_embedded_identities_verified"] is not True
        or contract["source_paths_sha256"] != source_hashes
    ):
        raise ValueError(f"Frozen cohort source provenance mismatch at {output_root}")
    recorded = contract["output_paths_sha256"]
    expected_paths = {str(output_root / name) for name in FROZEN_OUTPUTS}
    if set(recorded) != expected_paths:
        raise ValueError(f"Frozen cohort output inventory mismatch at {output_root}")
    for path, digest in recorded.items():
        if not Path(path).is_file() or _sha256(Path(path)) != digest:
            raise ValueError(f"Missing or changed frozen cohort output: {path}")


def freeze_exploratory_cohort(config_path: Path) -> Path:
    config_path = Path(config_path).resolve()
    config = _load_yaml(config_path)
    if config.get("role") != "approved_exploratory_31_participant_stream_d_freeze":
        raise ValueError("Unexpected freeze role")
    paths = {name: Path(value) for name, value in config["paths"].items()}
    output_root = paths.pop("output_root").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    source_hashes = {str(path): _sha256(path) for path in paths.values()}
    reuse = any(output_root.iterdir())
    if reuse:
        _validate_frozen_package(output_root, config, source_hashes)

    expected = config["expected"]
    versions = config["versions"]
    completion = json.loads(paths["stream_a_completion_summary"].read_text(encoding="utf-8"))
    if completion.get("feature_version") != versions["feature_version"]:
        raise ValueError("Stream A completion feature version mismatch")
    if completion.get("version") != versions["trf_output_version"]:
        raise ValueError("Stream A completion TRF version mismatch")
    if completion.get("completed_participant_count") != int(expected["participants"]):
        raise ValueError("Unexpected Stream A completed participant count")
    if completion.get("completed_run_count") != int(expected["runs"]):
        raise ValueError("Unexpected Stream A completed run count")
    if completion.get("failed_or_incomplete_participants"):
        raise ValueError("Stream A reports failed/incomplete participants")

    trf = pd.read_csv(paths["stream_a_trf_manifest"], dtype=str, keep_default_na=False)
    execution = pd.read_csv(paths["stream_a_execution_manifest"], sep="\t", dtype=str).fillna("")
    execution["run"] = pd.to_numeric(execution["run"], errors="raise").astype(int)
    trf["run"] = pd.to_numeric(trf["run"], errors="raise").astype(int)
    required = {
        "subject_id", "run", "signal", "heldout_path", "heldout_sha256", "status",
        "feature_version", "trf_output_version",
    }
    if not required.issubset(trf.columns):
        raise ValueError(f"Stream A manifest lacks {sorted(required - set(trf.columns))}")
    complete = trf.loc[trf["status"] == "complete"].copy()
    deferred = trf.loc[trf["status"] == "deferred"].copy()
    ready_keys = complete[["subject_id", "run"]].drop_duplicates()
    if complete.shape[0] != int(expected["target_fold_rows"]):
        raise ValueError("Unexpected complete target-fold row count")
    if ready_keys.shape[0] != int(expected["runs"]):
        raise ValueError("Unexpected complete run count")
    if ready_keys["subject_id"].nunique() != int(expected["participants"]):
        raise ValueError("Unexpected completed participant count")
    if set(complete["signal"]) != set(expected["signals"]):
        raise ValueError("Unexpected signal set")
    if set(complete["feature_version"]) != {versions["feature_version"]}:
        raise ValueError("Feature version mismatch")
    if set(complete["trf_output_version"]) != {versions["trf_output_version"]}:
        raise ValueError("TRF output version mismatch")
    if deferred.shape[0] != int(expected["deferred_runs"]) * len(SIGNALS):
        raise ValueError("Unexpected deferred target-fold row count")
    if set(deferred["subject_id"]) != {expected["deferred_subject"]}:
        raise ValueError("Only the approved participant may be deferred")
    excluded_subject, excluded_run = site_selection("excluded_incomplete_run")
    if ((ready_keys["subject_id"] == excluded_subject) & (ready_keys["run"] == excluded_run)).any():
        raise ValueError("The frozen run exclusion was not preserved")

    execution_ready = execution.loc[execution["participant_execution_status"] == "ready"].copy()
    joined_keys = ready_keys.merge(
        execution_ready[["subject_id", "run"]], on=["subject_id", "run"], how="outer", indicator=True
    )
    if set(joined_keys["_merge"]) != {"both"}:
        raise ValueError("Stream A TRF and execution manifests disagree on ready run identities")
    execution_index = execution.set_index(["subject_id", "run"])
    validation_rows: list[dict[str, Any]] = []
    for row in complete.sort_values(["subject_id", "run", "signal"]).itertuples(index=False):
        path = Path(row.heldout_path)
        digest = _sha256(path)
        if digest != row.heldout_sha256:
            raise ValueError(f"Held-out TRF hash mismatch: {path}")
        source = execution_index.loc[(row.subject_id, int(row.run))]
        with np.load(path, allow_pickle=False) as stored:
            checks = {
                "feature_version": str(stored["feature_version"]) == versions["feature_version"],
                "trf_output_version": str(stored["trf_output_version"]) == versions["trf_output_version"],
                "feature_cache_sha256": str(stored["feature_cache_sha256"]) == source["feature_sha256"],
                "cleaned_signal_sha256": str(stored["cleaned_signal_sha256"]) == source["cleaned_signal_sha256"],
                "heldout_run": int(stored["heldout_run"]) == int(row.run),
            }
        if not all(checks.values()):
            raise ValueError(f"Embedded TRF identity mismatch in {path}: {checks}")
        validation_rows.append(
            {
                "subject_id": row.subject_id,
                "run": int(row.run),
                "signal": row.signal,
                "heldout_path": str(path),
                "heldout_sha256": digest,
                **{f"embedded_{name}_matches": value for name, value in checks.items()},
            }
        )

    master = pd.read_csv(paths["full_master_event_table"])
    master["run"] = pd.to_numeric(master["run"], errors="raise").astype(int)
    ready_master = master.merge(ready_keys, on=["subject_id", "run"], how="inner", validate="many_to_one")
    if ready_master["subject_id"].nunique() != int(expected["participants"]):
        raise ValueError("Subset master event table lost a ready participant")
    artifacts = pd.read_csv(paths["full_artifact_run_manifest"], dtype=str).fillna("")
    artifacts["run"] = pd.to_numeric(artifacts["run"], errors="raise").astype(int)
    ready_artifacts = artifacts.merge(
        ready_keys, on=["subject_id", "run"], how="inner", validate="one_to_one"
    )
    if ready_artifacts.shape[0] != int(expected["runs"]):
        raise ValueError("Subset artifact manifest does not contain exactly 243 runs")

    if reuse:
        return output_root

    ready_trf_path = output_root / "stream_a_ready_trf_manifest_31p.csv"
    master_path = output_root / "section1_master_event_table_31p.csv"
    artifact_path = output_root / "section1_artifact_run_manifest_31p.csv"
    validation_path = output_root / "trf_identity_validation.tsv"
    deferred_path = output_root / "deferred_runs.tsv"
    _atomic_table(ready_trf_path, complete)
    _atomic_table(master_path, ready_master)
    _atomic_table(artifact_path, ready_artifacts)
    _atomic_table(validation_path, pd.DataFrame(validation_rows), sep="\t")
    deferred_runs = execution.loc[execution["subject_id"] == expected["deferred_subject"]].copy()
    _atomic_table(
        deferred_path,
        deferred_runs[
            ["subject_id", "run", "emg_qc_status", "emg_qc_reason", "deferred_reason"]
        ].sort_values("run"),
        sep="\t",
    )

    input_manifest_path = output_root / "stream_d_section1_cohort_inputs_31p_v1.yaml"
    input_manifest = {
        "role": "version_locked_regenerated_feature_refitted_trf_inputs",
        "status": "ready",
        "versions": {
            "feature_version": versions["feature_version"],
            "trf_feature_version": versions["trf_feature_version"],
            "trf_output_version": versions["trf_output_version"],
        },
        "paths": {
            "master_event_table": str(master_path),
            "trf_run_manifest_csv": str(ready_trf_path),
            "artifact_run_manifest_csv": str(artifact_path),
        },
        "expected_sha256": {
            "master_event_table": _sha256(master_path),
            "trf_run_manifest_csv": _sha256(ready_trf_path),
            "artifact_run_manifest_csv": _sha256(artifact_path),
        },
        "approved_exploratory_cohort": {
            "participants": int(expected["participants"]),
            "runs": int(expected["runs"]),
            "target_fold_rows": int(expected["target_fold_rows"]),
            "deferred_subjects": [expected["deferred_subject"]],
            "sub015_run3_excluded": True,
            "source_full_manifest_preserved_incomplete": True,
        },
    }
    _atomic_yaml(input_manifest_path, input_manifest)
    contract = {
        "version": versions["freeze_version"],
        "frozen_at": datetime.now(UTC).isoformat(),
        "stream_a_commit": versions["stream_a_commit"],
        "source_paths_sha256": source_hashes,
        "output_paths_sha256": {
            str(output_root / name): _sha256(output_root / name)
            for name in FROZEN_OUTPUTS
        },
        "counts": {
            "participants": int(ready_keys["subject_id"].nunique()),
            "runs": int(ready_keys.shape[0]),
            "target_fold_rows": int(complete.shape[0]),
            "master_event_rows": int(ready_master.shape[0]),
            "deferred_runs": int(deferred_runs.shape[0]),
        },
        "all_heldout_hashes_and_embedded_identities_verified": True,
        "source_full_cohort_manifest_modified": False,
    }
    _atomic_yaml(output_root / "configuration.yaml", config)
    _atomic_json(output_root / "frozen_input_contract.json", contract)
    return output_root
