"""Alpha-only held-out comparisons of duration with four alternatives."""

from __future__ import annotations
from tempfile import gettempdir

from turntaking.release.contract import site_selection

import hashlib
import itertools
import json
import os
import platform
import resource
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MPLCONFIGDIR", f"{gettempdir()}/alpha-only-alternative-comparison-mpl")

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from turntaking.release.predictive_inputs import load_power_comparison, read_adjusted_power

from .random_intercept_batch import fit_predict_random_intercept_batch
from . import separate_candidate_prediction as _prediction_source
from .separate_candidate_prediction import CoreInputs


ROLE = "alpha_only_alternative_model_comparison"
SIGNALS = ("log_alpha_power",)
SOURCE_SIGNAL_INDICES = (1,)
COMPARISONS = (
    "self_speech_act",
    "content_word_count",
    "total_surprisal",
    "mean_dependency_length",
)
TERM_BY_COMPARISON = {
    "self_speech_act": "self_act_group",
    "content_word_count": "content_word_count",
    "total_surprisal": "total_surprisal",
    "mean_dependency_length": "mean_dependency_length",
}
ACT_LEVELS = ("FPP", "SPP", "MISC/other", "Mixed", "Unknown/unresolved")
BASE_CONTINUOUS = (
    "latency",
    "log_other_duration",
    "partner_speech_fraction",
    "run",
    "time_within_run",
)
EXPECTED = {"events": 12017, "participants": 31, "participant_runs": 243, "folds": 133}


def _load_yaml(path: str | Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _hash_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)


def _atomic_csv(path: Path, value: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    compression = "gzip" if path.suffix == ".gz" else None
    value.to_csv(temporary, index=False, compression=compression)
    os.replace(temporary, path)


def _atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *arguments], text=True).strip()


def _compression(config: Mapping[str, Any]) -> dict[str, Any]:
    persistence = config["persistence"]
    return {
        "compression": str(persistence["compression"]),
        "compression_opts": int(persistence["compression_level"]),
        "shuffle": True,
    }


def _validate_declared_hashes(config: Mapping[str, Any]) -> dict[str, str]:
    paths = config["paths"]
    declared = config["expected_sha256"]
    direct = (
        "step1_manifest",
        "partner_handoff",
        "partner_metadata",
        "source_comparison_config",
        "recovery_target_store",
        "recovery_verification",
        "alpha_original_recovery_manifest",
        "alpha_original_recovery_audit",
    )
    actual: dict[str, str] = {}
    for name in direct:
        value = _sha256_file(paths[name])
        if value != declared[name]:
            raise ValueError(f"{name} hash mismatch: {value}")
        actual[name] = value
    module = Path(__file__).with_name("separate_candidate_prediction.py")
    backend = Path(__file__).with_name("random_intercept_batch.py")
    for name, path in (
        ("source_comparison_implementation", module),
        ("random_intercept_backend", backend),
    ):
        value = _sha256_file(path)
        if value != declared[name]:
            raise ValueError(f"{name} hash mismatch: {value}")
        actual[name] = value
    return actual


def _load_core(config_path: str | Path) -> tuple[CoreInputs, dict[str, Any], dict[str, str]]:
    config_path = Path(config_path).resolve()
    config = _load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError(f"Configuration role must be {ROLE}")
    if tuple(config["model"]["candidates"]) != COMPARISONS:
        raise ValueError("Configured alternatives do not match the frozen four-comparison scope")
    if tuple(config["signals"]["names"]) != SIGNALS or tuple(config["signals"]["source_indices"]) != SOURCE_SIGNAL_INDICES:
        raise ValueError("Only the frozen log-alpha outcome is permitted")
    if config["paths"].get("source_release_root"):
        return load_power_comparison(config_path, config, SIGNALS[0])
    declared_hashes = _validate_declared_hashes(config)
    source_path = Path(config["paths"]["source_comparison_config"])
    source = _load_yaml(source_path)
    source_paths = {name: Path(value) for name, value in source["paths"].items()}
    for name, path in source_paths.items():
        if name != "output_root" and not path.exists():
            raise FileNotFoundError(f"Missing source {name}: {path}")

    stream_b_repo = Path(os.environ["TURNTAKING_LEGACY_FEATURES_REPOSITORY"])
    authoritative = config["versions"]["stream_b_authoritative_commit"]
    subprocess.check_call(
        ["git", "-C", str(stream_b_repo), "cat-file", "-e", f"{authoritative}^{{commit}}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    cohort = _load_yaml(source_paths["cohort_manifest"])
    if cohort.get("status") != "analysis_ready":
        raise ValueError("Cohort manifest is not analysis_ready")
    for name, expected in cohort["expected_sha256"].items():
        actual = _sha256_file(cohort["paths"][name])
        if actual != expected:
            raise ValueError(f"Cohort {name} hash mismatch")
    metadata = pd.read_csv(cohort["paths"]["paired_event_metadata_csv"], low_memory=False)
    features = pd.read_csv(source_paths["feature_table"], low_memory=False)
    self_act = pd.read_csv(source_paths["speech_act_mapping"], low_memory=False)
    partner = pd.read_csv(config["paths"]["partner_metadata"], low_memory=False)
    ids = metadata.event_id.astype(str).tolist()
    if len(ids) != EXPECTED["events"] or len(set(ids)) != EXPECTED["events"]:
        raise ValueError("Cohort does not contain 12,017 ordered unique events")
    for label, frame in (("features", features), ("self act", self_act), ("partner", partner)):
        if frame.event_id.astype(str).tolist() != ids:
            raise ValueError(f"{label} event order differs from the cohort")

    checksums = pd.read_csv(source_paths["feature_checksums"])
    feature_row = checksums.loc[
        checksums.relative_path.eq("features/event_linguistic_features_12017.csv")
    ]
    if len(feature_row) != 1 or _sha256_file(source_paths["feature_table"]) != str(feature_row.iloc[0].sha256):
        raise ValueError("Canonical linguistic feature checksum mismatch")
    feature_provenance = json.loads(source_paths["feature_provenance"].read_text())
    if feature_provenance.get("version") != source["versions"]["feature_package"]:
        raise ValueError("Canonical linguistic feature version mismatch")

    merged = metadata.copy()
    for column in (
        "content_word_count",
        "total_surprisal",
        "mean_dependency_length",
    ):
        merged[column] = features[column].to_numpy()
    if not np.array_equal(features.self_act_group.astype(str), self_act.self_act_group.astype(str)):
        raise ValueError("Feature and canonical self speech-act mappings disagree")
    merged["self_act_group"] = self_act.self_act_group.astype(str).to_numpy()
    merged["partner_speech_act"] = partner.partner_speech_act.astype(str).to_numpy()
    merged["partner_speech_fraction"] = pd.to_numeric(
        partner.partner_speech_fraction, errors="raise"
    ).to_numpy(float)
    for column in ("latency", "log_other_duration", "run", "time_within_run"):
        left = pd.to_numeric(merged[column], errors="raise").to_numpy(float)
        right = pd.to_numeric(partner[column], errors="raise").to_numpy(float)
        if not np.allclose(left, right, rtol=0, atol=1e-12):
            raise ValueError(f"Partner metadata changed authoritative {column}")
    if not merged.partner_speech_act.isin(ACT_LEVELS).all():
        raise ValueError("Partner speech act contains a non-frozen category")
    if not merged.self_act_group.isin(ACT_LEVELS).all():
        raise ValueError("Self speech act contains a non-frozen category")

    stream_a = _load_yaml(source_paths["stream_a_config"])
    execution = pd.read_csv(source_paths["stream_a_execution_manifest"], sep="\t", dtype=str).fillna("")
    execution["run"] = pd.to_numeric(execution.run, errors="raise").astype(int)
    execution = execution.loc[execution.participant_execution_status.eq("ready")].copy()
    if execution.shape[0] != EXPECTED["participant_runs"] or execution.subject_id.nunique() != EXPECTED["participants"]:
        raise ValueError("Stream A execution manifest differs from the frozen cohort")
    fold_manifest = pd.read_csv(source_paths["stream_a_fold_manifest"])
    complete_folds = fold_manifest.loc[fold_manifest.status.eq("complete")]
    if len(complete_folds) != 729:
        raise ValueError("Stream A fold manifest is incomplete")

    alpha_recovery = pd.read_csv(config["paths"]["alpha_original_recovery_manifest"])
    required_recovery_columns = {
        "subject_id",
        "run",
        "saved_target_path",
        "saved_target_sha256",
        "feature_sha256",
        "source_filtered_sha256",
    }
    if not required_recovery_columns.issubset(alpha_recovery.columns):
        raise ValueError("Alpha-original recovery manifest lacks required columns")
    alpha_recovery["run"] = pd.to_numeric(alpha_recovery.run, errors="raise").astype(int)
    if (
        alpha_recovery.shape[0] != EXPECTED["participant_runs"]
        or alpha_recovery[["subject_id", "run"]].duplicated().any()
    ):
        raise ValueError("Alpha-original recovery manifest has the wrong run keys")
    recovery_audit = json.loads(Path(config["paths"]["alpha_original_recovery_audit"]).read_text())
    if (
        recovery_audit.get("status") != "verified_complete_saved_original_target_route"
        or recovery_audit.get("verified_alpha_original_targets") != EXPECTED["participant_runs"]
    ):
        raise ValueError("Alpha-original saved-target route is not verified complete")
    execution = execution.merge(
        alpha_recovery[
            [
                "subject_id",
                "run",
                "saved_target_path",
                "saved_target_sha256",
                "feature_sha256",
                "source_filtered_sha256",
            ]
        ],
        on=["subject_id", "run"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_recovery"),
    )
    if execution.saved_target_path.isna().any():
        raise ValueError("A ready run lacks a saved original alpha target")
    if not execution.feature_sha256.eq(execution.feature_sha256_recovery).all():
        raise ValueError("Recovery and frozen execution feature hashes differ")
    if not execution.cleaned_signal_sha256.eq(execution.source_filtered_sha256).all():
        raise ValueError("Recovery and frozen execution filtered-signal hashes differ")
    for row in execution[["saved_target_path", "saved_target_sha256"]].to_dict("records"):
        saved_target = Path(str(row["saved_target_path"]))
        if not saved_target.is_file() or _sha256_file(saved_target) != row["saved_target_sha256"]:
            raise ValueError(f"Saved original alpha target changed: {saved_target}")

    h5_path = Path(cohort["paths"]["paired_epochs_h5"])
    with h5py.File(h5_path, "r") as handle:
        channels = tuple(handle["channel_names"].asstr()[:])
        times_all = np.asarray(handle["epoch_time_seconds"], float)
        mask = np.asarray(handle["statistical_time_mask"], bool)
        if handle["event_ids"].asstr()[:].tolist() != ids:
            raise ValueError("Epoch event order differs")
        if handle["adjusted"].shape != (3, 12017, 64, 174):
            raise ValueError("Epoch array shape differs")
    stat_indices = np.flatnonzero(mask)
    times = times_all[stat_indices]
    if len(channels) != 64 or not np.array_equal(times, np.arange(-128, 0) / 64):
        raise ValueError("Channel/time domain differs from the frozen domain")

    target_path = Path(config["paths"]["recovery_target_store"])
    with h5py.File(target_path, "r") as target:
        if target["targets"].shape != (3, 12017, 64, 128):
            raise ValueError("Recovery target store shape differs")
        if target["event_ids"].asstr()[:].tolist() != ids:
            raise ValueError("Recovery target event order differs")
        if tuple(target["channel_names"].asstr()[:]) != channels:
            raise ValueError("Recovery target channel order differs")
        if tuple(target["signals"].asstr()[:]) != (
            "erp_voltage", "log_alpha_power", "log_beta_power"
        ):
            raise ValueError("Recovery target signal order differs")
        if not np.array_equal(np.asarray(target["time_seconds"], float), times):
            raise ValueError("Recovery target time grid differs")
        if target.attrs.get("source_h5_sha256", "") != _sha256_file(h5_path):
            raise ValueError("Recovery targets do not point to the authoritative epochs")
    recovery = json.loads(Path(config["paths"]["recovery_verification"]).read_text())
    if recovery.get("status") != "verified_complete" or recovery.get("completed_folds") != 133:
        raise ValueError("Separate-candidate recovery is not verified complete")

    core = CoreInputs(
        config_path,
        source,
        Path(config["paths"]["output_root"]),
        cohort,
        merged,
        h5_path,
        features,
        stream_a,
        execution,
        channels,
        times,
        stat_indices,
    )
    return core, config, declared_hashes


def _eligible(metadata: pd.DataFrame, comparison: str) -> np.ndarray:
    term = TERM_BY_COMPARISON[comparison]
    if comparison == "self_speech_act":
        return metadata[term].isin(ACT_LEVELS).to_numpy()
    return np.isfinite(pd.to_numeric(metadata[term], errors="coerce").to_numpy(float))


def _scaled_column(
    train: pd.DataFrame, test: pd.DataFrame, column: str
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    train_values = pd.to_numeric(train[column], errors="raise").to_numpy(float)
    test_values = pd.to_numeric(test[column], errors="raise").to_numpy(float)
    mean = float(train_values.mean())
    standard_deviation = float(train_values.std(ddof=0))
    if not np.isfinite(standard_deviation) or standard_deviation <= 0:
        raise ValueError(f"Training predictor {column} is constant")
    return (
        (train_values - mean) / standard_deviation,
        (test_values - mean) / standard_deviation,
        {"mean": mean, "standard_deviation": standard_deviation, "ddof": 0},
    )


def _category_columns(
    train: pd.DataFrame,
    test: pd.DataFrame,
    column: str,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], dict[str, Any]]:
    train_values = train[column].astype(str).to_numpy()
    test_values = test[column].astype(str).to_numpy()
    invalid = sorted((set(train_values) | set(test_values)).difference(ACT_LEVELS))
    if invalid:
        raise ValueError(f"Invalid {column} categories: {invalid}")
    present = tuple(level for level in ACT_LEVELS if level in set(train_values))
    unseen = tuple(level for level in ACT_LEVELS if level in set(test_values) and level not in present)
    if unseen:
        raise ValueError(f"{column} unseen evaluation categories: {unseen}")
    if not present:
        raise ValueError(f"No training support for {column}")
    reference = "FPP" if "FPP" in present else present[0]
    contrasts = tuple(level for level in present if level != reference)
    train_matrix = np.column_stack([(train_values == level).astype(float) for level in contrasts]) if contrasts else np.empty((len(train), 0))
    test_matrix = np.column_stack([(test_values == level).astype(float) for level in contrasts]) if contrasts else np.empty((len(test), 0))
    names = tuple(f"{column}[T.{level}]" for level in contrasts)
    details = {
        "column": column,
        "frozen_levels": list(ACT_LEVELS),
        "training_present_levels": list(present),
        "reference": reference,
        "contrasts": list(contrasts),
        "unseen_evaluation_levels": list(unseen),
        "omitted_absent_levels": [level for level in ACT_LEVELS if level not in present],
    }
    return train_matrix, test_matrix, names, details


def _build_design(
    metadata: pd.DataFrame,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    role: str,
    comparison: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if role not in {"M0", "MD", "MC"} or comparison not in COMPARISONS:
        raise ValueError("Unknown model role or comparison")
    train = metadata.iloc[train_indices]
    test = metadata.iloc[test_indices]
    train_parts: list[np.ndarray] = [np.ones(len(train))]
    test_parts: list[np.ndarray] = [np.ones(len(test))]
    names: list[str] = ["Intercept"]
    scaling: dict[str, dict[str, float]] = {}

    for column in ("latency", "log_other_duration"):
        tr, te, constants = _scaled_column(train, test, column)
        train_parts.append(tr)
        test_parts.append(te)
        names.append(column)
        scaling[column] = constants
    tr_cat, te_cat, cat_names, partner_coding = _category_columns(
        train, test, "partner_speech_act"
    )
    train_parts.extend(tr_cat.T)
    test_parts.extend(te_cat.T)
    names.extend(cat_names)
    for column in ("partner_speech_fraction", "run", "time_within_run"):
        tr, te, constants = _scaled_column(train, test, column)
        train_parts.append(tr)
        test_parts.append(te)
        names.append(column)
        scaling[column] = constants

    self_coding: dict[str, Any] | None = None
    if role == "MD":
        tr, te, constants = _scaled_column(train, test, "log_self_duration")
        train_parts.append(tr)
        test_parts.append(te)
        names.append("log_self_duration")
        scaling["log_self_duration"] = constants
    elif role == "MC" and comparison == "self_speech_act":
        tr_cat, te_cat, cat_names, self_coding = _category_columns(
            train, test, "self_act_group"
        )
        train_parts.extend(tr_cat.T)
        test_parts.extend(te_cat.T)
        names.extend(cat_names)
    elif role == "MC":
        term = TERM_BY_COMPARISON[comparison]
        tr, te, constants = _scaled_column(train, test, term)
        train_parts.append(tr)
        test_parts.append(te)
        names.append(term)
        scaling[term] = constants

    x_train = np.column_stack(train_parts)
    x_test = np.column_stack(test_parts)
    rank = int(np.linalg.matrix_rank(x_train))
    if rank != x_train.shape[1]:
        raise ValueError(f"Rank-deficient {role}/{comparison} design: {rank}/{x_train.shape[1]}")
    return x_train, x_test, {
        "role": role,
        "comparison": comparison,
        "column_names": tuple(names),
        "rank": rank,
        "shape": tuple(x_train.shape),
        "scaling": scaling,
        "partner_speech_act_coding": partner_coding,
        "self_speech_act_coding": self_coding,
    }


def _folds(metadata: pd.DataFrame) -> pd.DataFrame:
    return (
        metadata[["dyad_id", "run"]]
        .drop_duplicates()
        .sort_values(["dyad_id", "run"])
        .reset_index(drop=True)
    )


def preflight(config_path: str | Path) -> dict[str, Any]:
    core, config, hashes = _load_core(config_path)
    output = core.output_root
    if output.exists():
        completed = output / "frozen" / "preflight_summary.json"
        if completed.is_file():
            raise FileExistsError(f"Preflight is already complete: {output}")
        existing = [
            item
            for item in output.rglob("*")
            if item.is_file() and not item.name.startswith("._")
        ]
        allowed = {output / "frozen" / "configuration.yaml"}
        if any(item not in allowed for item in existing):
            raise FileExistsError(f"Partial output contains unexpected files: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(output.parent)
    if disk.free / 2**30 < float(config["resources"]["minimum_output_free_disk_gib"]):
        raise RuntimeError("Insufficient free space on the configured output volume")
    import psutil

    available = psutil.virtual_memory().available / 2**30
    if available < float(config["resources"]["minimum_available_memory_gib"]):
        raise RuntimeError("Insufficient available memory for preflight")
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "frozen"
    frozen.mkdir(exist_ok=True)
    shutil.copy2(Path(config_path), frozen / "configuration.yaml")

    sample_rows: list[dict[str, Any]] = []
    design_rows: list[dict[str, Any]] = []
    support_rows: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    folds = _folds(core.metadata)
    if len(folds) != EXPECTED["folds"]:
        raise ValueError("Outer fold count differs from 133")
    for comparison in COMPARISONS:
        eligible = _eligible(core.metadata, comparison)
        sample_rows.append(
            {
                "candidate": comparison,
                "events": int(eligible.sum()),
                "missing_events": int((~eligible).sum()),
                "participants": int(core.metadata.loc[eligible, "subject_id"].nunique()),
                "participant_runs": int(core.metadata.loc[eligible, ["subject_id", "run"]].drop_duplicates().shape[0]),
            }
        )
        for fold in folds.itertuples(index=False):
            fold_mask = core.metadata.dyad_id.eq(fold.dyad_id).to_numpy() & core.metadata.run.eq(fold.run).to_numpy()
            train_indices = np.flatnonzero(eligible & ~fold_mask)
            test_indices = np.flatnonzero(eligible & fold_mask)
            assignment_rows.extend(
                {
                    "candidate": comparison,
                    "dyad_id": str(fold.dyad_id),
                    "heldout_run": int(fold.run),
                    "event_id": str(core.metadata.iloc[index].event_id),
                    "subject_id": str(core.metadata.iloc[index].subject_id),
                    "ordered_test_position": position,
                }
                for position, index in enumerate(test_indices)
            )
            for column in ("partner_speech_act", "self_act_group"):
                if column == "self_act_group" and comparison != "self_speech_act":
                    continue
                train_values = core.metadata.iloc[train_indices][column].astype(str)
                test_values = core.metadata.iloc[test_indices][column].astype(str)
                for level in ACT_LEVELS:
                    train_count = int(train_values.eq(level).sum())
                    test_count = int(test_values.eq(level).sum())
                    status = "supported"
                    if test_count and not train_count:
                        status = "unseen_evaluation_non_estimable"
                    elif not train_count and not test_count:
                        status = "absent_both_omit_contrast"
                    support_rows.append(
                        {
                            "candidate": comparison,
                            "dyad_id": str(fold.dyad_id),
                            "heldout_run": int(fold.run),
                            "categorical_predictor": column,
                            "level": level,
                            "training_events": train_count,
                            "evaluation_events": test_count,
                            "status": status,
                        }
                    )
            for role in ("M0", "MD", "MC"):
                x_train, _, details = _build_design(
                    core.metadata, train_indices, test_indices, role, comparison
                )
                design_rows.append(
                    {
                        "candidate": comparison,
                        "dyad_id": str(fold.dyad_id),
                        "heldout_run": int(fold.run),
                        "model": role,
                        "training_events": len(train_indices),
                        "evaluation_events": len(test_indices),
                        "columns": x_train.shape[1],
                        "rank": details["rank"],
                        "column_names": " | ".join(details["column_names"]),
                    }
                )
    samples = pd.DataFrame(sample_rows)
    designs = pd.DataFrame(design_rows)
    supports = pd.DataFrame(support_rows)
    assignments = pd.DataFrame(assignment_rows)
    if supports.status.eq("unseen_evaluation_non_estimable").any():
        raise ValueError("At least one fold contains an unseen evaluation category")
    if not designs["rank"].eq(designs["columns"]).all():
        raise ValueError("At least one outer training design is rank deficient")
    _atomic_csv(frozen / "candidate_samples.csv", samples)
    _atomic_csv(frozen / "model_matrix_preflight.csv.gz", designs)
    _atomic_csv(frozen / "categorical_support.csv.gz", supports)
    _atomic_csv(frozen / "ordered_fold_assignments.csv.gz", assignments)
    prior_root = config["paths"].get("compatible_prior_output_root")
    prior_state = {}
    if prior_root:
        prior_state_path = Path(prior_root) / "RUN_STATE.json"
        if prior_state_path.is_file():
            prior_state = json.loads(prior_state_path.read_text())
    prior_completed_folds = len(prior_state.get("completed_folds", []))
    if prior_completed_folds:
        raise RuntimeError("Prior alpha/beta output unexpectedly contains completed folds; explicit compatibility review is required")
    reusable_nested_subjects = [
        subject
        for subject in sorted(core.metadata.subject_id.astype(str).unique())
        if _valid_prior_nested(core, config, subject)
    ]
    compatibility = {
        "source_hashes": hashes,
        "events_aligned": True,
        "feature_definitions_from_stream_b_commit": config["versions"]["stream_b_authoritative_commit"],
        "outer_target_source": str(core.h5_path if not prior_root else config["paths"]["recovery_target_store"]),
        "nested_training_responses_must_be_regenerated_except_verified_prior_subjects": True,
        "previous_downstream_predictions_reusable": False,
        "verified_prior_nested_alpha_cache_root": prior_root,
        "verified_reusable_nested_alpha_subjects": reusable_nested_subjects,
        "prior_completed_folds": prior_completed_folds,
        "reason": (
            "same-build adjusted epochs and continuous TRF targets"
            if not prior_root else "only independently verified prior nested alpha slices are reusable"
        ),
        "voltage_excluded": True,
        "beta_excluded": True,
        "difference_from_earlier_comparison": "alpha only; four prespecified alternatives; latency remains in every shared base; no mean or first-word surprisal",
    }
    _atomic_json(frozen / "cache_compatibility.json", compatibility)
    snapshot = {
        "status": "preflight_passed",
        **EXPECTED,
        "signals": list(SIGNALS),
        "channels": 64,
        "samples": 128,
        "free_output_disk_gib": disk.free / 2**30,
        "available_memory_gib": available,
        "candidate_samples": sample_rows,
        "rank_checks": len(designs),
        "unseen_evaluation_categories": 0,
        "output_root": str(output),
        "created_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(frozen / "preflight_summary.json", snapshot)
    _atomic_json(output / "RUN_STATE.json", {"status": "preflight_complete", "completed_folds": []})
    return snapshot


def _nested_signature(core: CoreInputs, config: Mapping[str, Any], subject: str) -> str:
    if source_hashes := core.config.get("release_source_hashes"):
        return _sha256_json({
            "subject": subject,
            "sources": source_hashes,
            "implementation": _sha256_file(Path(__file__)),
            "policy": "frozen_pair_exclusion_nested_trf_log_alpha_from_saved_original_v2",
        })
    return _sha256_json(
        {
            "subject": subject,
            "source_config": config["expected_sha256"]["source_comparison_config"],
            "source_implementation": config["expected_sha256"]["source_comparison_implementation"],
            "epochs": core.cohort_manifest["expected_sha256"]["paired_epochs_h5"],
            "alpha_original_recovery_manifest": config["expected_sha256"]["alpha_original_recovery_manifest"],
            "policy": "frozen_pair_exclusion_nested_trf_log_alpha_from_saved_original_v2",
        }
    )


def _prior_nested_signature(core: CoreInputs, config: Mapping[str, Any], subject: str) -> str:
    return _sha256_json(
        {
            "subject": subject,
            "source_config": config["expected_sha256"]["source_comparison_config"],
            "source_implementation": config["expected_sha256"]["source_comparison_implementation"],
            "epochs": core.cohort_manifest["expected_sha256"]["paired_epochs_h5"],
            "policy": "frozen_pair_exclusion_nested_trf_all_three_source_signals_v1",
        }
    )


def _nested_paths(output: Path, subject: str) -> tuple[Path, Path, Path]:
    root = output / "checkpoints" / "nested_trf"
    return root / f"{subject}.npy", root / f"{subject}.json", root / f"{subject}.diagnostics.csv.gz"


def _valid_nested(core: CoreInputs, config: Mapping[str, Any], subject: str) -> bool:
    array_path, metadata_path, diagnostics_path = _nested_paths(core.output_root, subject)
    if not array_path.is_file() or not metadata_path.is_file() or not diagnostics_path.is_file():
        return False
    try:
        saved = json.loads(metadata_path.read_text())
        expected_runs = int(core.stream_a_manifest.loc[core.stream_a_manifest.subject_id.eq(subject), "run"].nunique())
        expected_events = int(core.metadata.subject_id.eq(subject).sum())
        array = np.load(array_path, mmap_mode="r")
        return (
            saved["signature"] == _nested_signature(core, config, subject)
            and saved["array_sha256"] == _sha256_file(array_path)
            and saved["diagnostics_sha256"] == _sha256_file(diagnostics_path)
            and array.shape == (expected_runs, expected_events, 64, 128)
            and bool(saved["required_training_alpha_all_finite"])
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _valid_prior_nested(core: CoreInputs, config: Mapping[str, Any], subject: str) -> bool:
    if config["paths"].get("source_release_root"):
        return False
    prior = Path(config["paths"]["compatible_prior_output_root"])
    array_path, metadata_path, diagnostics_path = _nested_paths(prior, subject)
    if not array_path.is_file() or not metadata_path.is_file() or not diagnostics_path.is_file():
        return False
    try:
        saved = json.loads(metadata_path.read_text())
        expected_runs = int(core.stream_a_manifest.loc[core.stream_a_manifest.subject_id.eq(subject), "run"].nunique())
        expected_events = int(core.metadata.subject_id.eq(subject).sum())
        array = np.load(array_path, mmap_mode="r")
        return (
            saved["signature"] == _prior_nested_signature(core, config, subject)
            and saved["array_sha256"] == _sha256_file(array_path)
            and saved["diagnostics_sha256"] == _sha256_file(diagnostics_path)
            and array.shape == (expected_runs, 3, expected_events, 64, 128)
            and bool(saved["required_training_alpha_beta_all_finite"])
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _alpha_eigensystem(x_train: np.ndarray, y_train: Mapping[str, np.ndarray]) -> dict[str, Any]:
    x_mean, eigenvalues, vectors = _prediction_source.trf_pilot._ridge_eigensystem(x_train)
    centered = x_train - x_mean
    y = y_train["log_alpha_power"]
    y_mean = y.mean(axis=0)
    cross = vectors.T @ (centered.T @ (y - y_mean))
    return {"x_mean": x_mean, "eigenvalues": eigenvalues, "vectors": vectors, "y_mean": y_mean, "cross": cross}


def _alpha_score_path(prepared: Mapping[str, Any], x_valid: np.ndarray, y_valid: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    vectors = prepared["vectors"]
    valid_x = x_valid - prepared["x_mean"]
    valid_gram = vectors.T @ (valid_x.T @ valid_x) @ vectors
    inverse = 1.0 / (prepared["eigenvalues"][:, None] + alphas[None, :])
    valid_y = y_valid - prepared["y_mean"]
    valid_cross = vectors.T @ (valid_x.T @ valid_y)
    sst = np.sum((y_valid - y_valid.mean(axis=0)) ** 2, axis=0)
    keep = sst > 0
    if not keep.any():
        return np.full(alphas.size, np.nan)
    u = prepared["cross"][:, keep]
    v = valid_cross[:, keep]
    weights = 1.0 / sst[keep]
    linear = np.sum(u * v * weights[None, :], axis=1)
    weighted = u * np.sqrt(weights)[None, :]
    quadratic = (weighted @ weighted.T) * valid_gram.T
    error = (
        np.sum(valid_y[:, keep] ** 2, axis=0).dot(weights)
        - 2 * (linear[:, None] * inverse).sum(axis=0)
        + (inverse * (quadratic @ inverse)).sum(axis=0)
    )
    return 1.0 - error / int(keep.sum())


def _alpha_predict(prepared: Mapping[str, Any], x_test: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    coefficients = prepared["vectors"] @ (
        prepared["cross"] / (prepared["eigenvalues"][:, None] + alpha)
    )
    intercept = prepared["y_mean"] - prepared["x_mean"] @ coefficients
    return intercept, intercept[None, :] + x_test @ coefficients


def _load_alpha_trf_run_from_saved_original(
    core: CoreInputs, row: Mapping[str, Any]
) -> Any:
    """Load the frozen pre-TRF alpha target and masks from one authoritative fold."""
    for path_key, hash_key in (
        ("feature_path", "feature_sha256"),
        ("local_mask_path", "local_mask_sha256"),
    ):
        raw = str(row.get(path_key, ""))
        if not raw:
            continue
        path = Path(raw)
        if not path.is_file() or _sha256_file(path) != str(row[hash_key]):
            raise ValueError(f"Frozen Stream A input changed: {path}")
    saved_path = Path(str(row["saved_target_path"]))
    if not saved_path.is_file() or _sha256_file(saved_path) != str(row["saved_target_sha256"]):
        raise ValueError(f"Saved original alpha target changed: {saved_path}")
    with np.load(str(row["feature_path"]), allow_pickle=False) as stored:
        time_seconds = stored["time_seconds"].copy()
        predictors = stored["features"].copy()
        predictor_names = tuple(stored["column_names"].astype(str))
    with np.load(saved_path, allow_pickle=False) as stored:
        if str(stored["feature_cache_sha256"].item()) != str(row["feature_sha256"]):
            raise ValueError(f"Saved target feature hash mismatch: {saved_path}")
        if str(stored["cleaned_signal_sha256"].item()) != str(row["cleaned_signal_sha256"]):
            raise ValueError(f"Saved target source-signal hash mismatch: {saved_path}")
        if str(stored["feature_version"].item()) != "stream_b_lm_regeneration_v1":
            raise ValueError(f"Saved target feature version mismatch: {saved_path}")
        if str(stored["trf_output_version"].item()) != "stream_a_cohort_lm_regenerated_v1":
            raise ValueError(f"Saved target TRF version mismatch: {saved_path}")
        if int(stored["heldout_run"].item()) != int(row["run"]):
            raise ValueError(f"Saved target run mismatch: {saved_path}")
        channels = tuple(stored["channel_names"].astype(str))
        saved_times = np.asarray(stored["time_seconds"], dtype=float)
        saved_predictors = tuple(stored["predictor_names"].astype(str))
        signal = stored["original"].copy()
        valid_raw = stored["valid_raw_mask"].astype(bool)
        valid_lag = stored["valid_lag_mask"].astype(bool)
        support_raw = stored["support_raw_mask"].astype(bool)
        missing = stored["missing_lm_response_mask"].astype(bool)
        eeg_details = json.loads(str(stored["target_details_json"].item()))
    if channels != core.channels or not np.array_equal(saved_times, time_seconds):
        raise ValueError(f"Saved target channel/time alignment differs: {saved_path}")
    if saved_predictors != predictor_names:
        raise ValueError(f"Saved target predictor order differs: {saved_path}")
    if signal.shape != (15_360, 64) or signal.dtype != np.float32 or not np.isfinite(signal).all():
        raise ValueError(f"Saved original alpha target is incomplete: {saved_path}")
    return _prediction_source.trf_pilot.RunData(
        run=int(row["run"]),
        time_seconds=time_seconds,
        predictors=predictors,
        predictor_available=np.isfinite(predictors).all(axis=1),
        valid_raw=valid_raw,
        valid_lag=valid_lag,
        support_raw=support_raw,
        missing_lm_response=missing,
        signals={"log_alpha_power": signal},
        channel_names=channels,
        details={
            "predictor_names": predictor_names,
            "eeg": eeg_details,
            "recovery_source": str(saved_path),
            "recovery_field": "original",
        },
    )


def _assembled_alpha_trf(
    runs: Sequence[Any], means: np.ndarray, stds: np.ndarray, lags: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    for run in runs:
        endpoints = np.flatnonzero(run.valid_lag)
        x = np.concatenate([run.predictors[endpoints - lag] for lag in lags], axis=1)
        x = x.reshape(x.shape[0], len(lags), means.size).astype(np.float64, copy=False)
        x -= means[None, None, :]
        x /= stds[None, None, :]
        x_parts.append(x.reshape(x.shape[0], -1))
        y_parts.append(run.signals["log_alpha_power"][endpoints].astype(np.float64))
    return np.concatenate(x_parts), {"log_alpha_power": np.concatenate(y_parts)}


def _build_alpha_nested_subject_cache(core: CoreInputs, subject: str, temporary_directory: Path) -> tuple[np.memmap, np.ndarray, list[dict[str, Any]]]:
    rows = core.stream_a_manifest.loc[core.stream_a_manifest.subject_id.eq(subject)].sort_values("run")
    runs = {
        int(row["run"]): _load_alpha_trf_run_from_saved_original(core, row)
        for row in rows.to_dict("records")
    }
    run_ids = sorted(runs)
    if len(run_ids) < 3:
        raise ValueError(f"{subject} has fewer than three nuisance-training runs")
    subject_indices = np.flatnonzero(core.metadata.subject_id.eq(subject).to_numpy())
    subject_events = core.metadata.iloc[subject_indices]
    cache_path = temporary_directory / f"{subject}_nested.npy"
    cache = np.lib.format.open_memmap(cache_path, mode="w+", dtype=np.float32, shape=(len(run_ids), len(subject_indices), 64, 128))
    cache[:] = np.nan
    run_position = {run: index for index, run in enumerate(run_ids)}
    settings = core.stream_a_config["cohort_refit"]
    lags = np.arange(settings["lags_samples"][0], settings["lags_samples"][1] + 1)
    alpha_cfg = settings["alpha_grid"]
    alphas = np.logspace(np.log10(float(alpha_cfg["minimum"])), np.log10(float(alpha_cfg["maximum"])), int(alpha_cfg["count"]))
    triple_paths: dict[tuple[frozenset[int], int], np.ndarray] = {}
    for excluded in itertools.combinations(run_ids, 3):
        excluded_set = frozenset(excluded)
        training = [run for run in run_ids if run not in excluded_set]
        means, stds, _ = _prediction_source.trf_pilot._scaling([runs[run] for run in training])
        x_train, y_train = _assembled_alpha_trf([runs[run] for run in training], means, stds, lags)
        prepared = _alpha_eigensystem(x_train, y_train)
        del x_train, y_train
        for validation in excluded:
            x_valid, y_valid = _assembled_alpha_trf([runs[validation]], means, stds, lags)
            triple_paths[(excluded_set, validation)] = _alpha_score_path(prepared, x_valid, y_valid["log_alpha_power"], alphas)
            del x_valid, y_valid
        del prepared
    diagnostics: list[dict[str, Any]] = []
    offsets = np.arange(-128, 0, dtype=int)
    for left, right in itertools.combinations(run_ids, 2):
        training = [run for run in run_ids if run not in {left, right}]
        paths = np.vstack([triple_paths[(frozenset((left, right, validation)), validation)] for validation in training])
        selected = _prediction_source._select_alpha(np.nanmean(paths, axis=0), alphas)
        means, stds, _ = _prediction_source.trf_pilot._scaling([runs[run] for run in training])
        x_train, y_train = _assembled_alpha_trf([runs[run] for run in training], means, stds, lags)
        prepared = _alpha_eigensystem(x_train, y_train)
        del x_train, y_train
        for target, outer in ((left, right), (right, left)):
            x_test, _ = _assembled_alpha_trf([runs[target]], means, stds, lags)
            intercept, fitted = _alpha_predict(prepared, x_test, selected)
            endpoints = np.flatnonzero(runs[target].valid_lag)
            endpoint_lookup = np.full(runs[target].valid_lag.size, -1, dtype=int)
            endpoint_lookup[endpoints] = np.arange(len(endpoints))
            local_events = np.flatnonzero(subject_events.run.eq(target).to_numpy())
            centers = subject_events.iloc[local_events].interface_event_sample_index.to_numpy(int)
            positions = endpoint_lookup[centers[:, None] + offsets[None, :]]
            if np.any(positions < 0):
                raise ValueError(f"Nested TRF lacks approved event coverage: {subject}/run-{target}")
            feature_prediction = fitted - intercept[None, :]
            adjusted = runs[target].signals["log_alpha_power"][endpoints] - feature_prediction
            cache[run_position[outer], local_events] = np.transpose(adjusted[positions], (0, 2, 1)).astype(np.float32)
            diagnostics.append({"subject_id": subject, "outer_test_run": outer, "crossfit_target_run": target, "signal": "log_alpha_power", "training_runs": " | ".join(map(str, training)), "tuning_validation_runs": " | ".join(map(str, training)), "selected_alpha": selected, "events_reconstructed": int(len(local_events)), "outer_test_excluded_from_fit_tuning_scaling": True, "target_run_excluded_from_fit_tuning_scaling": True})
            del x_test, fitted
        del prepared
    cache.flush()
    return cache, subject_indices, diagnostics


def _ensure_nested(core: CoreInputs, config: Mapping[str, Any], subject: str) -> tuple[np.memmap, np.ndarray, list[int], dict[str, Any]]:
    array_path, metadata_path, diagnostics_path = _nested_paths(core.output_root, subject)
    if not _valid_nested(core, config, subject) and _valid_prior_nested(core, config, subject):
        prior_array, prior_metadata, prior_diagnostics = _nested_paths(Path(config["paths"]["compatible_prior_output_root"]), subject)
        saved = json.loads(prior_metadata.read_text())
        reuse = {
            "subject_id": subject,
            "status": "verified_prior_alpha_slice_reused",
            "source_array": str(prior_array),
            "source_array_sha256": saved["array_sha256"],
            "source_diagnostics": str(prior_diagnostics),
            "source_diagnostics_sha256": saved["diagnostics_sha256"],
            "source_signature": saved["signature"],
            "alpha_source_index": 1,
            "elapsed_seconds": float(saved.get("elapsed_seconds", 0.0)),
        }
        _atomic_json(core.output_root / "checkpoints" / "nested_trf" / f"{subject}.reuse.json", reuse)
        indices = np.flatnonzero(core.metadata.subject_id.eq(subject).to_numpy())
        runs = sorted(core.stream_a_manifest.loc[core.stream_a_manifest.subject_id.eq(subject), "run"].astype(int))
        return np.load(prior_array, mmap_mode="r"), indices, runs, reuse
    if not _valid_nested(core, config, subject):
        array_path.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix=f".{subject}-", dir=array_path.parent) as raw:
            temporary = Path(raw)
            cache, indices, diagnostics = _build_alpha_nested_subject_cache(core, subject, temporary)
            cache.flush()
            subject_runs = core.metadata.iloc[indices].run.to_numpy(int)
            run_axis = sorted(
                core.stream_a_manifest.loc[
                    core.stream_a_manifest.subject_id.eq(subject), "run"
                ].astype(int)
            )
            required_training_finite = all(
                np.isfinite(cache[position, subject_runs != outer_run]).all()
                for position, outer_run in enumerate(run_axis)
            )
            heldout_cells_unset = all(
                np.isnan(cache[position, subject_runs == outer_run]).all()
                for position, outer_run in enumerate(run_axis)
            )
            if not required_training_finite or not heldout_cells_unset:
                raise ValueError(
                    f"Nested cache required/held-out coverage is invalid: {subject}"
                )
            source = temporary / f"{subject}_nested.npy"
            del cache
            os.replace(source, array_path)
        diagnostic_frame = pd.DataFrame(diagnostics)
        temporary_diagnostics = diagnostics_path.with_suffix(".csv.gz.tmp")
        diagnostic_frame.to_csv(temporary_diagnostics, index=False, compression="gzip")
        os.replace(temporary_diagnostics, diagnostics_path)
        _atomic_json(
            metadata_path,
            {
                "subject_id": subject,
                "signature": _nested_signature(core, config, subject),
                "array_sha256": _sha256_file(array_path),
                "diagnostics_sha256": _sha256_file(diagnostics_path),
                "subject_event_indices_sha256": _hash_array(np.asarray(indices, np.int64)),
                "required_training_alpha_all_finite": required_training_finite,
                "heldout_alpha_cells_intentionally_unset": heldout_cells_unset,
                "elapsed_seconds": time.perf_counter() - started,
                "size_bytes": array_path.stat().st_size,
                "created_at": datetime.now(UTC).isoformat(),
            },
        )
    saved = json.loads(metadata_path.read_text())
    cache = np.load(array_path, mmap_mode="r")
    indices = np.flatnonzero(core.metadata.subject_id.eq(subject).to_numpy())
    runs = sorted(core.stream_a_manifest.loc[core.stream_a_manifest.subject_id.eq(subject), "run"].astype(int))
    return cache, indices, runs, saved


def verify_recovery_parity(
    config_path: str | Path, subject: str | None = None
) -> dict[str, Any]:
    subject = subject or site_selection("legacy_power_verification_participant")
    """Rebuild one preserved nested cache from saved originals and compare it."""
    core, config, _ = _load_core(config_path)
    if not _valid_prior_nested(core, config, subject):
        raise RuntimeError(f"Compatible preserved nested cache is unavailable: {subject}")
    prior_array_path, prior_metadata_path, prior_diagnostics_path = _nested_paths(
        Path(config["paths"]["compatible_prior_output_root"]), subject
    )
    prior_metadata = json.loads(prior_metadata_path.read_text())
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f".{subject}-recovery-parity-") as raw:
        rebuilt, indices, diagnostics = _build_alpha_nested_subject_cache(
            core, subject, Path(raw)
        )
        prior = np.load(prior_array_path, mmap_mode="r")
        if rebuilt.shape != (prior.shape[0], prior.shape[2], prior.shape[3], prior.shape[4]):
            raise ValueError("Rebuilt and preserved cache shapes differ")
        identical_nan_mask = True
        bitwise_equal = True
        maximum_absolute_error = 0.0
        compared_finite_values = 0
        for outer in range(rebuilt.shape[0]):
            for start in range(0, rebuilt.shape[1], 16):
                stop = min(start + 16, rebuilt.shape[1])
                left = np.asarray(rebuilt[outer, start:stop])
                right = np.asarray(prior[outer, 1, start:stop])
                left_finite = np.isfinite(left)
                right_finite = np.isfinite(right)
                identical_nan_mask &= bool(np.array_equal(left_finite, right_finite))
                if not np.array_equal(left, right, equal_nan=True):
                    bitwise_equal = False
                common = left_finite & right_finite
                if common.any():
                    maximum_absolute_error = max(
                        maximum_absolute_error,
                        float(np.max(np.abs(left[common].astype(np.float64) - right[common]))),
                    )
                    compared_finite_values += int(common.sum())
        rebuilt_diagnostics = pd.DataFrame(diagnostics).sort_values(
            ["outer_test_run", "crossfit_target_run"]
        ).reset_index(drop=True)
        prior_diagnostics = pd.read_csv(prior_diagnostics_path, compression="gzip")
        prior_diagnostics = prior_diagnostics.loc[
            prior_diagnostics.signal.eq("log_alpha_power")
        ].sort_values(["outer_test_run", "crossfit_target_run"]).reset_index(drop=True)
        diagnostic_columns = [
            "outer_test_run",
            "crossfit_target_run",
            "training_runs",
            "tuning_validation_runs",
            "selected_alpha",
            "events_reconstructed",
            "outer_test_excluded_from_fit_tuning_scaling",
            "target_run_excluded_from_fit_tuning_scaling",
        ]
        nonfloat_diagnostic_columns = [
            column for column in diagnostic_columns if column != "selected_alpha"
        ]
        diagnostics_equal = bool(
            rebuilt_diagnostics.shape == prior_diagnostics.shape
            and all(
                np.array_equal(
                    rebuilt_diagnostics[column].astype(str).to_numpy(),
                    prior_diagnostics[column].astype(str).to_numpy(),
                )
                for column in nonfloat_diagnostic_columns
            )
            and np.allclose(
                rebuilt_diagnostics.selected_alpha.to_numpy(float),
                prior_diagnostics.selected_alpha.to_numpy(float),
                rtol=2 * np.finfo(np.float64).eps,
                atol=0,
            )
        )
        result = {
            "status": "verified_numerically_identical" if maximum_absolute_error == 0 else "verified_numerically_equivalent",
            "subject_id": subject,
            "created_at": datetime.now(UTC).isoformat(),
            "recovery_source": "authoritative Stream A fold field original",
            "recovery_signal": "log_alpha_power",
            "preserved_reference_array": str(prior_array_path),
            "preserved_reference_array_sha256": prior_metadata["array_sha256"],
            "preserved_alpha_source_index": 1,
            "shape": list(rebuilt.shape),
            "subject_event_indices_sha256": _hash_array(np.asarray(indices, np.int64)),
            "identical_finite_and_nan_mask": identical_nan_mask,
            "bitwise_equal_float32_values": bitwise_equal,
            "maximum_absolute_error": maximum_absolute_error,
            "compared_finite_values": compared_finite_values,
            "selected_alphas_and_fold_diagnostics_equal": diagnostics_equal,
            "elapsed_seconds": time.perf_counter() - started,
            "passed": bool(
                identical_nan_mask
                and maximum_absolute_error <= 5e-6
                and diagnostics_equal
            ),
        }
    if not result["passed"]:
        result["status"] = "failed"
    _atomic_json(Path(config["paths"]["alpha_original_recovery_parity"]), result)
    if not result["passed"]:
        raise RuntimeError(f"Saved-target recovery parity failed: {result}")
    return result


def _stats_by_subject(
    truth: np.ndarray,
    prediction: np.ndarray,
    subject_codes: np.ndarray,
    subject_axis: Sequence[str],
) -> dict[str, np.ndarray]:
    shape = (len(subject_axis),) + truth.shape[1:]
    result = {
        "event_count": np.zeros(len(subject_axis), np.int32),
        "target_sum": np.zeros(shape, np.float64),
        "target_sum_squares": np.zeros(shape, np.float64),
        "sse": np.zeros(shape, np.float64),
    }
    truth64 = np.asarray(truth, np.float64)
    prediction64 = np.asarray(prediction, np.float64)
    for index, subject in enumerate(subject_axis):
        rows = subject_codes == subject
        observed = truth64[rows]
        fitted = prediction64[rows]
        result["event_count"][index] = int(rows.sum())
        result["target_sum"][index] = observed.sum(axis=0)
        result["target_sum_squares"][index] = np.square(observed).sum(axis=0)
        result["sse"][index] = np.square(observed - fitted).sum(axis=0)
    return result


def _fit_model(
    core: CoreInputs,
    config: Mapping[str, Any],
    adjusted_signal: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    role: str,
    comparison: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    x_train, x_test, design = _build_design(
        core.metadata, train_indices, test_indices, role, comparison
    )
    response = adjusted_signal[train_indices].reshape(len(train_indices), -1)
    if not np.isfinite(response).all():
        raise ValueError("Nonfinite nested training response")
    model = config["model"]
    fit = fit_predict_random_intercept_batch(
        x_train,
        core.metadata.iloc[train_indices].subject_id.to_numpy(),
        response,
        x_test,
        core.metadata.iloc[test_indices].subject_id.to_numpy(),
        log_ratio_bounds=tuple(model["log_variance_ratio_bounds"]),
        coarse_grid_points=int(model["coarse_grid_points"]),
        golden_iterations=int(model["golden_iterations"]),
        boundary_ratio=float(model["boundary_ratio"]),
    )
    if not fit.converged.all():
        raise RuntimeError(f"Failed nodes in {comparison}/{role}: {int((~fit.converged).sum())}")
    prediction = fit.predictions.astype(np.float32).reshape(len(test_indices), 64, 128)
    diagnostics = {
        "model": role,
        "candidate": comparison,
        "training_events": len(train_indices),
        "evaluation_events": len(test_indices),
        "column_names": list(design["column_names"]),
        "design_rank": design["rank"],
        "scaling": design["scaling"],
        "partner_speech_act_coding": design["partner_speech_act_coding"],
        "self_speech_act_coding": design["self_speech_act_coding"],
        "nodes": int(fit.converged.size),
        "converged_nodes": int(fit.converged.sum()),
        "failed_nodes": int((~fit.converged).sum()),
        "variance_boundary_nodes": int(fit.boundary.sum()),
        "high_bound_nodes": int(fit.high_bound.sum()),
        "minimum_residual_variance": float(np.min(fit.residual_variance)),
        "maximum_random_intercept_variance": float(np.max(fit.random_intercept_variance)),
    }
    return prediction, diagnostics


def _analysis_signature(config_path: Path, core: CoreInputs) -> str:
    inputs = {
        "config": _sha256_file(config_path),
        "implementation": _sha256_file(Path(__file__)),
        "backend": _sha256_file(Path(__file__).with_name("random_intercept_batch.py")),
    }
    if source_hashes := core.config.get("release_source_hashes"):
        inputs["same_build_sources"] = _sha256_json(source_hashes)
    return _sha256_json(inputs)


def _fold_path(output: Path, dyad: str, run_id: int) -> Path:
    return output / "folds" / dyad / f"run-{run_id}" / "predictions.h5"


def _valid_fold(output: Path, dyad: str, run_id: int, signature: str) -> bool:
    path = _fold_path(output, dyad, run_id)
    marker = path.with_name("COMPLETE.json")
    if not path.is_file() or not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text())
        return value["analysis_signature"] == signature and value["predictions_sha256"] == _sha256_file(path)
    except (OSError, KeyError, json.JSONDecodeError):
        return False


def _link(group: h5py.Group, name: str, source: h5py.Dataset | h5py.Group) -> None:
    group[name] = source


def _run_fold(
    core: CoreInputs,
    config: Mapping[str, Any],
    base_adjusted: np.ndarray,
    nested: Mapping[str, tuple[np.memmap, np.ndarray, Sequence[int]]],
    dyad: str,
    run_id: int,
    signature: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    fold_mask = core.metadata.dyad_id.eq(dyad).to_numpy() & core.metadata.run.eq(run_id).to_numpy()
    subjects = tuple(sorted(core.metadata.loc[fold_mask, "subject_id"].astype(str).unique()))
    adjusted = base_adjusted.copy()
    for subject in subjects:
        cache, subject_indices, runs = nested[subject]
        outer_position = list(runs).index(run_id)
        local_training = core.metadata.iloc[subject_indices].run.ne(run_id).to_numpy()
        replacement = (
            np.asarray(cache[outer_position, 1])[None, local_training]
            if cache.ndim == 5
            else np.asarray(cache[outer_position])[None, local_training]
        )
        if not np.isfinite(replacement).all():
            raise ValueError(f"Incomplete nested alpha cache for {subject}/run-{run_id}")
        adjusted[:, subject_indices[local_training]] = replacement

    path = _fold_path(core.output_root, dyad, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".h5.tmp")
    compression = _compression(config)
    diagnostics: list[dict[str, Any]] = []
    with h5py.File(temporary, "w") as output:
        string = h5py.string_dtype("utf-8")
        output.create_dataset("signals", data=np.asarray(SIGNALS, object), dtype=string)
        output.create_dataset("channel_names", data=np.asarray(core.channels, object), dtype=string)
        output.create_dataset("time_seconds", data=core.times)
        output.create_dataset("subject_axis", data=np.asarray(subjects, object), dtype=string)
        output.attrs["dyad_id"] = dyad
        output.attrs["heldout_run"] = run_id
        output.attrs["analysis_signature"] = signature
        sample_root = output.create_group("sample_cache")
        comparison_root = output.create_group("comparisons")
        cache: dict[str, dict[str, Any]] = {}
        for comparison in COMPARISONS:
            eligible = _eligible(core.metadata, comparison)
            test_indices = np.flatnonzero(eligible & fold_mask)
            train_indices = np.flatnonzero(eligible & ~fold_mask)
            sample_key = _sha256_json(np.flatnonzero(eligible).tolist())
            subject_codes = core.metadata.iloc[test_indices].subject_id.astype(str).to_numpy()
            observed = adjusted[:, test_indices]
            if sample_key not in cache:
                sample = sample_root.create_group(sample_key)
                sample.create_dataset("test_event_indices", data=test_indices.astype(np.int64))
                sample.create_dataset(
                    "test_event_ids",
                    data=core.metadata.iloc[test_indices].event_id.astype(str).to_numpy(object),
                    dtype=string,
                )
                sample.create_dataset("test_subject_ids", data=subject_codes.astype(object), dtype=string)
                sample.create_dataset("targets", data=observed.astype(np.float32), chunks=(1, 1, 64, 128), **compression)
                target_stats = [
                    _stats_by_subject(observed[index], np.zeros_like(observed[index]), subject_codes, subjects)
                    for index in range(len(SIGNALS))
                ]
                sample.create_dataset("event_count", data=target_stats[0]["event_count"])
                sample.create_dataset("target_sum", data=np.stack([item["target_sum"] for item in target_stats]), **compression)
                sample.create_dataset("target_sum_squares", data=np.stack([item["target_sum_squares"] for item in target_stats]), **compression)
                models = sample.create_group("models")
                cached_models: dict[str, np.ndarray] = {}
                for role in ("M0", "MD"):
                    predictions = []
                    role_diagnostics = []
                    for signal_index, signal in enumerate(SIGNALS):
                        prediction, details = _fit_model(
                            core, config, adjusted[signal_index], train_indices, test_indices, role, comparison
                        )
                        predictions.append(prediction)
                        role_diagnostics.append({"signal": signal, **details})
                    values = np.stack(predictions).astype(np.float32)
                    model_group = models.create_group(role)
                    model_group.create_dataset("predictions", data=values, chunks=(1, 1, 64, 128), **compression)
                    stats = [
                        _stats_by_subject(observed[index], values[index], subject_codes, subjects)
                        for index in range(len(SIGNALS))
                    ]
                    model_group.create_dataset("sse", data=np.stack([item["sse"] for item in stats]), **compression)
                    model_group.attrs["fit_details_json"] = json.dumps(role_diagnostics, sort_keys=True)
                    diagnostics.extend(role_diagnostics)
                    cached_models[role] = values
                sample.attrs["event_indices_sha256"] = _hash_array(test_indices.astype(np.int64))
                sample.attrs["targets_sha256"] = _hash_array(observed.astype(np.float32))
                cache[sample_key] = {
                    "group": sample,
                    "test_indices": test_indices,
                    "observed": observed,
                    "subject_codes": subject_codes,
                    "models": cached_models,
                }
            saved = cache[sample_key]
            if not np.array_equal(saved["test_indices"], test_indices):
                raise AssertionError("Sample cache event mismatch")
            predictions = []
            candidate_diagnostics = []
            for signal_index, signal in enumerate(SIGNALS):
                prediction, details = _fit_model(
                    core, config, adjusted[signal_index], train_indices, test_indices, "MC", comparison
                )
                predictions.append(prediction)
                candidate_diagnostics.append({"signal": signal, **details})
            candidate_values = np.stack(predictions).astype(np.float32)
            group = comparison_root.create_group(comparison)
            sample = saved["group"]
            for name in ("test_event_indices", "test_event_ids", "test_subject_ids", "targets", "event_count", "target_sum", "target_sum_squares"):
                _link(group, name, sample[name])
            _link(group, "M0", sample["models"]["M0"])
            _link(group, "MD", sample["models"]["MD"])
            mc = group.create_group("MC")
            mc.create_dataset("predictions", data=candidate_values, chunks=(1, 1, 64, 128), **compression)
            stats = [
                _stats_by_subject(saved["observed"][index], candidate_values[index], saved["subject_codes"], subjects)
                for index in range(len(SIGNALS))
            ]
            mc.create_dataset("sse", data=np.stack([item["sse"] for item in stats]), **compression)
            mc.attrs["fit_details_json"] = json.dumps(candidate_diagnostics, sort_keys=True)
            group.attrs["sample_key"] = sample_key
            group.attrs["targets_identical_for_all_models"] = True
            diagnostics.extend(candidate_diagnostics)
    os.replace(temporary, path)
    _atomic_json(path.with_name("fit_diagnostics.json"), diagnostics)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = int(peak if platform.system() == "Darwin" else peak * 1024)
    marker = {
        "status": "complete",
        "dyad_id": dyad,
        "heldout_run": run_id,
        "analysis_signature": signature,
        "predictions_sha256": _sha256_file(path),
        "fit_diagnostics_sha256": _sha256_file(path.with_name("fit_diagnostics.json")),
        "elapsed_seconds": time.perf_counter() - started,
        "size_bytes": path.stat().st_size,
        "peak_process_memory_bytes": peak_bytes,
        "created_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(path.with_name("COMPLETE.json"), marker)
    return marker


def _load_base_targets(core: CoreInputs, config: Mapping[str, Any]) -> np.ndarray:
    if config["paths"].get("source_release_root"):
        return read_adjusted_power(core, 1)
    with h5py.File(config["paths"]["recovery_target_store"], "r") as handle:
        values = np.asarray(handle["targets"][1:2], np.float32)
    if values.shape != (1, 12017, 64, 128) or not np.isfinite(values).all():
        raise ValueError("Approved log-alpha target store is invalid")
    return values


def benchmark(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    core, config, _ = _load_core(config_path)
    if not (core.output_root / "frozen" / "preflight_summary.json").is_file():
        raise RuntimeError("Preflight is required before benchmarking")
    folds = _folds(core.metadata)
    event_counts = []
    for row in folds.itertuples(index=False):
        mask = core.metadata.dyad_id.eq(row.dyad_id) & core.metadata.run.eq(row.run)
        event_counts.append(int(mask.sum()))
    selected = int(np.argsort(event_counts)[len(event_counts) // 2])
    fold = folds.iloc[selected]
    dyad, run_id = str(fold.dyad_id), int(fold.run)
    subjects = tuple(sorted(core.metadata.loc[core.metadata.dyad_id.eq(dyad), "subject_id"].astype(str).unique()))
    nested: dict[str, tuple[np.memmap, np.ndarray, Sequence[int]]] = {}
    nested_seconds = 0.0
    for subject in subjects:
        cache, indices, runs, saved = _ensure_nested(core, config, subject)
        nested[subject] = (cache, indices, runs)
        nested_seconds += float(saved["elapsed_seconds"])
    base = _load_base_targets(core, config)
    signature = _analysis_signature(config_path, core)
    marker = _run_fold(core, config, base, nested, dyad, run_id, signature)
    projected_nested = nested_seconds * EXPECTED["participants"] / len(subjects)
    projected_fit = float(marker["elapsed_seconds"]) * EXPECTED["folds"]
    result = {
        "status": "representative_fold_complete_results_uninspected",
        "analysis_signature": signature,
        "dyad_id": dyad,
        "heldout_run": run_id,
        "heldout_events": event_counts[selected],
        "subjects": list(subjects),
        "nested_seconds_for_representative_dyad": nested_seconds,
        "fold_seconds": marker["elapsed_seconds"],
        "fold_size_bytes": marker["size_bytes"],
        "projected_nested_hours": projected_nested / 3600,
        "projected_fold_fit_hours": projected_fit / 3600,
        "projected_total_hours": (projected_nested + projected_fit) / 3600,
        "projected_storage_gib": marker["size_bytes"] * EXPECTED["folds"] / 2**30,
        "peak_process_memory_gib": marker["peak_process_memory_bytes"] / 2**30,
        "comparative_results_inspected": False,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(core.output_root / "frozen" / "runtime_benchmark.json", result)
    return result


def freeze_protocol(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    core, config, hashes = _load_core(config_path)
    frozen_config = core.output_root / "frozen" / "configuration.yaml"
    benchmark_path = core.output_root / "frozen" / "runtime_benchmark.json"
    if not frozen_config.is_file() or not benchmark_path.is_file():
        raise RuntimeError("Preflight and benchmark are required")
    if _sha256_file(frozen_config) != _sha256_file(config_path):
        raise RuntimeError("Configuration changed after preflight")
    benchmark_result = json.loads(benchmark_path.read_text())
    if benchmark_result.get("comparative_results_inspected") is not False:
        raise RuntimeError("Benchmark was not result-blind")
    signature = _analysis_signature(config_path, core)
    if config["paths"].get("source_release_root") and benchmark_result.get("analysis_signature") != signature:
        raise RuntimeError("Benchmark does not match the same-build input set")
    subject_dyads = core.metadata[["subject_id", "dyad_id"]].drop_duplicates()
    if subject_dyads.subject_id.duplicated().any():
        raise RuntimeError("A participant maps to more than one dyad")
    dyads = np.asarray(sorted(subject_dyads.dyad_id.astype(str).unique()))
    bootstrap_seed = int(config["scoring"]["bootstrap_seed"])
    bootstrap_replicates = int(config["scoring"]["bootstrap_replicates"])
    bootstrap_schedule = np.random.default_rng(bootstrap_seed).integers(
        0, len(dyads), size=(bootstrap_replicates, len(dyads)), endpoint=False
    )
    bootstrap_path = core.output_root / "frozen" / "dyad_bootstrap_schedule.npz"
    _atomic_npz(
        bootstrap_path,
        dyad_indices=bootstrap_schedule,
        dyad_labels=dyads,
        seed=np.asarray(bootstrap_seed, np.uint64),
    )
    repository = Path(__file__).resolve().parents[3]
    manifest = {
        "status": "frozen_before_comparative_results",
        "frozen_at": datetime.now(UTC).isoformat(),
        "base_commit": _git(repository, "rev-parse", "HEAD"),
        "branch": _git(repository, "branch", "--show-current"),
        "configuration_sha256": _sha256_file(config_path),
        "implementation_sha256": _sha256_file(Path(__file__)),
        "backend_sha256": _sha256_file(Path(__file__).with_name("random_intercept_batch.py")),
        "analysis_signature": signature,
        "source_hashes": hashes,
        "models": {"M0": "base", "MD": "base + log_self_duration", "MC": "base + one candidate"},
        "base_terms": config["model"]["base_terms"],
        "candidates": list(COMPARISONS),
        "signals": list(SIGNALS),
        "bootstrap": {
            "seed": bootstrap_seed,
            "replicates": bootstrap_replicates,
            "clusters": len(dyads),
            "schedule_sha256": _sha256_file(bootstrap_path),
            "estimand": "equal participant mean with sampled dyads retaining available participants",
        },
        "domain": {"channels": 64, "samples": 128, "start_s": -2.0, "stop_s": 0.0},
        "planned_folds": 133,
        "benchmark": benchmark_result,
        "results_inspected_before_freeze": False,
    }
    _atomic_json(core.output_root / "frozen" / "comparison_manifest.json", manifest)
    state = json.loads((core.output_root / "RUN_STATE.json").read_text())
    state["status"] = "protocol_frozen_production_pending"
    _atomic_json(core.output_root / "RUN_STATE.json", state)
    return manifest


def run(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    core, config, _ = _load_core(config_path)
    manifest_path = core.output_root / "frozen" / "comparison_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError("Protocol must be frozen before production")
    manifest = json.loads(manifest_path.read_text())
    signature = _analysis_signature(config_path, core)
    if manifest["analysis_signature"] != signature:
        raise RuntimeError("Analysis implementation or configuration changed after freeze")
    folds = _folds(core.metadata)
    complete_at_start = sum(
        _valid_fold(core.output_root, str(row.dyad_id), int(row.run), signature)
        for row in folds.itertuples(index=False)
    )
    started = time.perf_counter()
    base = _load_base_targets(core, config)
    for dyad in folds.dyad_id.unique():
        rows = folds.loc[folds.dyad_id.eq(dyad)]
        pending = [
            int(row.run)
            for row in rows.itertuples(index=False)
            if not _valid_fold(core.output_root, str(dyad), int(row.run), signature)
        ]
        if not pending:
            continue
        if shutil.disk_usage(core.output_root).free / 2**30 < 10:
            raise RuntimeError("Output volume has less than 10 GiB free")
        subjects = tuple(sorted(core.metadata.loc[core.metadata.dyad_id.eq(dyad), "subject_id"].astype(str).unique()))
        nested: dict[str, tuple[np.memmap, np.ndarray, Sequence[int]]] = {}
        for subject in subjects:
            cache, indices, runs, _ = _ensure_nested(core, config, subject)
            nested[subject] = (cache, indices, runs)
        print(json.dumps({"dyad": str(dyad), "pending_folds": len(pending)}), flush=True)
        for run_id in pending:
            marker = _run_fold(core, config, base, nested, str(dyad), run_id, signature)
            state = json.loads((core.output_root / "RUN_STATE.json").read_text())
            key = f"{dyad}/run-{run_id}"
            state["completed_folds"] = sorted(set(state.get("completed_folds", [])) | {key})
            state["last_checkpoint_at"] = datetime.now(UTC).isoformat()
            _atomic_json(core.output_root / "RUN_STATE.json", state)
            print(json.dumps({"fold": key, "seconds": marker["elapsed_seconds"]}), flush=True)
    complete = sum(
        _valid_fold(core.output_root, str(row.dyad_id), int(row.run), signature)
        for row in folds.itertuples(index=False)
    )
    payload = {
        "status": "production_complete" if complete == len(folds) else "partial",
        "completed_folds": complete,
        "completed_at_start": complete_at_start,
        "skipped_completed_folds": complete_at_start,
        "newly_completed_folds": complete - complete_at_start,
        "elapsed_seconds": time.perf_counter() - started,
        "checkpoint_storage_gib": _directory_size(core.output_root) / 2**30,
        "restart_without_refitting_passed": bool(complete_at_start == len(folds) and complete == len(folds)),
    }
    _atomic_json(core.output_root / "resume_verification.json", payload)
    state = json.loads((core.output_root / "RUN_STATE.json").read_text())
    state.update(payload)
    _atomic_json(core.output_root / "RUN_STATE.json", state)
    if complete != len(folds):
        raise RuntimeError("Production did not complete all 133 folds")
    return payload


def _pooled_scores(
    sse: np.ndarray,
    target_sum: np.ndarray,
    target_sum_squares: np.ndarray,
    event_count: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    expand = event_count.shape + (1,) * (sse.ndim - event_count.ndim)
    count = event_count.reshape(expand)
    sst = target_sum_squares - np.square(target_sum) / count
    tolerance = np.finfo(np.float64).eps * np.maximum(target_sum_squares, 1.0) * 32
    sst[np.abs(sst) <= tolerance] = 0.0
    score = np.divide(sst - sse, sst, out=np.full(sst.shape, np.nan), where=sst > 0)
    return score, sst


def _collect_sufficient(
    core: CoreInputs, config: Mapping[str, Any]
) -> tuple[dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    subjects = tuple(sorted(core.metadata.subject_id.astype(str).unique()))
    lookup = {subject: index for index, subject in enumerate(subjects)}
    shape = (len(COMPARISONS), len(subjects), len(SIGNALS), 64, 128)
    values = {
        "target_sum": np.zeros(shape, np.float64),
        "target_sum_squares": np.zeros(shape, np.float64),
        "sse_M0": np.zeros(shape, np.float64),
        "sse_MD": np.zeros(shape, np.float64),
        "sse_MC": np.zeros(shape, np.float64),
        "event_count": np.zeros((len(COMPARISONS), len(subjects)), np.int64),
    }
    run_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    for fold in _folds(core.metadata).itertuples(index=False):
        path = _fold_path(core.output_root, str(fold.dyad_id), int(fold.run))
        diagnostic_rows.extend(json.loads(path.with_name("fit_diagnostics.json").read_text()))
        with h5py.File(path, "r") as handle:
            fold_subjects = tuple(handle["subject_axis"].asstr()[:])
            for comparison_index, comparison in enumerate(COMPARISONS):
                group = handle["comparisons"][comparison]
                counts = np.asarray(group["event_count"], np.int64)
                tsum = np.asarray(group["target_sum"], np.float64)
                tsq = np.asarray(group["target_sum_squares"], np.float64)
                sse = {role: np.asarray(group[role]["sse"], np.float64) for role in ("M0", "MD", "MC")}
                for local, subject in enumerate(fold_subjects):
                    target = lookup[subject]
                    values["event_count"][comparison_index, target] += counts[local]
                    values["target_sum"][comparison_index, target] += tsum[:, local]
                    values["target_sum_squares"][comparison_index, target] += tsq[:, local]
                    for role in ("M0", "MD", "MC"):
                        values[f"sse_{role}"][comparison_index, target] += sse[role][:, local]
                    for signal_index, signal in enumerate(SIGNALS):
                        run_rows.append(
                            {
                                "candidate": comparison,
                                "subject_id": subject,
                                "dyad_id": str(fold.dyad_id),
                                "heldout_run": int(fold.run),
                                "signal": signal,
                                "events": int(counts[local]),
                                **{
                                    f"{role}_sse_sum_nodes": float(sse[role][signal_index, local].sum())
                                    for role in ("M0", "MD", "MC")
                                },
                                "primary_delta_sse_numerator_sum_nodes": float(
                                    (sse["MD"][signal_index, local] - sse["MC"][signal_index, local]).sum()
                                ),
                            }
                        )
    return values, pd.DataFrame(run_rows), pd.DataFrame(diagnostic_rows)


def _write_figures(
    output: Path,
    participants: pd.DataFrame,
    mean_maps: Mapping[str, np.ndarray],
    channels: Sequence[str],
    times: np.ndarray,
) -> None:
    root = output / "aggregate" / "figures"
    root.mkdir(parents=True, exist_ok=True)
    labels = {
        "R2_M0": "BASE R²",
        "R2_MD": "duration R²",
        "R2_MC": "alternative R²",
        "MD_minus_M0": "duration − BASE",
        "MC_minus_M0": "alternative − BASE",
        "MC_minus_MD": "alternative − duration",
    }
    for signal in SIGNALS:
        figure, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)
        for axis, candidate in zip(axes.flat, COMPARISONS, strict=True):
            subset = participants.loc[
                participants.candidate.eq(candidate) & participants.signal.eq(signal)
            ]
            positions = np.arange(3)
            for participant_index, (_, row) in enumerate(subset.iterrows()):
                points = [row[name] for name in labels]
                axis.plot(positions, points, color="0.75", linewidth=0.5, alpha=0.7)
                axis.scatter(positions, points, s=8, color="#2f6690", alpha=0.75)
            axis.axhline(0, color="black", linewidth=0.8)
            axis.set_xticks(positions, [labels[name] for name in labels], rotation=25)
            axis.set_title(candidate.replace("_", " "))
        axes[0, 0].set_ylabel("Participant full-domain paired ΔR²")
        axes[1, 0].set_ylabel("Participant full-domain paired ΔR²")
        figure.suptitle("Alpha-only held-out paired differences")
        figure.tight_layout()
        for extension in ("png", "pdf", "svg"):
            figure.savefig(root / f"participant_paired_differences__{signal}.{extension}", dpi=300)
        plt.close(figure)

    for map_name, maps in mean_maps.items():
        figure, axes = plt.subplots(1, 4, figsize=(18, 4.5), sharex=True, sharey=True)
        limit = max(float(np.max(np.abs(maps[:, 0]))), np.finfo(float).eps)
        for comparison_index, comparison in enumerate(COMPARISONS):
            axis = axes[comparison_index]
            values = maps[comparison_index, 0]
            image = axis.imshow(
                values,
                aspect="auto",
                origin="upper",
                extent=(times[0], times[-1], len(channels) - 0.5, -0.5),
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            axis.set_title(comparison.replace("_", " "))
            axis.set_xlabel("Time (s)")
            if comparison_index == 0:
                axis.set_ylabel("Channel index")
            figure.colorbar(image, ax=axis, fraction=0.035, pad=0.02)
        figure.suptitle(f"Equal-participant mean log-alpha {labels[map_name]} map; shared scale")
        figure.tight_layout()
        for extension in ("png", "pdf", "svg"):
            figure.savefig(root / f"full_domain_maps__{map_name}.{extension}", dpi=300)
        plt.close(figure)


def aggregate(config_path: str | Path) -> dict[str, Any]:
    core, config, _ = _load_core(config_path)
    signature = _analysis_signature(Path(config_path).resolve(), core)
    if not all(
        _valid_fold(core.output_root, str(row.dyad_id), int(row.run), signature)
        for row in _folds(core.metadata).itertuples(index=False)
    ):
        raise RuntimeError("All 133 folds must complete before aggregation")
    sufficient, run_frame, diagnostics = _collect_sufficient(core, config)
    scores: dict[str, np.ndarray] = {}
    sst: np.ndarray | None = None
    for role in ("M0", "MD", "MC"):
        scores[role], candidate_sst = _pooled_scores(
            sufficient[f"sse_{role}"],
            sufficient["target_sum"],
            sufficient["target_sum_squares"],
            sufficient["event_count"],
        )
        if sst is None:
            sst = candidate_sst
        elif not np.array_equal(sst, candidate_sst):
            raise AssertionError("Matched model target denominators differ")
    deltas = {
        "MD_minus_M0": scores["MD"] - scores["M0"],
        "MC_minus_M0": scores["MC"] - scores["M0"],
        "MC_minus_MD": scores["MC"] - scores["MD"],
    }
    for values in (*scores.values(), *deltas.values()):
        if not np.isfinite(values).all():
            raise RuntimeError("Undefined participant-pooled score in the full domain")
    subjects = tuple(sorted(core.metadata.subject_id.astype(str).unique()))
    subject_to_dyad = (
        core.metadata[["subject_id", "dyad_id"]]
        .drop_duplicates()
        .set_index("subject_id")
        .dyad_id.astype(str)
        .to_dict()
    )
    participant_rows: list[dict[str, Any]] = []
    for comparison_index, comparison in enumerate(COMPARISONS):
        for subject_index, subject in enumerate(subjects):
            for signal_index, signal in enumerate(SIGNALS):
                participant_rows.append(
                    {
                        "candidate": comparison,
                        "subject_id": subject,
                        "dyad_id": subject_to_dyad[subject],
                        "signal": signal,
                        "events": int(sufficient["event_count"][comparison_index, subject_index]),
                        **{
                            role: float(scores[role][comparison_index, subject_index, signal_index].mean())
                            for role in ("M0", "MD", "MC")
                        },
                        **{
                            name: float(values[comparison_index, subject_index, signal_index].mean())
                            for name, values in deltas.items()
                        },
                    }
                )
    participants = pd.DataFrame(participant_rows)
    bootstrap_path = core.output_root / "frozen" / "dyad_bootstrap_schedule.npz"
    manifest = json.loads((core.output_root / "frozen" / "comparison_manifest.json").read_text())
    if _sha256_file(bootstrap_path) != manifest["bootstrap"]["schedule_sha256"]:
        raise RuntimeError("Frozen dyad bootstrap schedule hash changed")
    with np.load(bootstrap_path, allow_pickle=False) as saved_bootstrap:
        bootstrap_schedule = np.asarray(saved_bootstrap["dyad_indices"], np.int64)
        bootstrap_dyads = tuple(saved_bootstrap["dyad_labels"].astype(str))
    summary_rows: list[dict[str, Any]] = []
    for (comparison, signal), group in participants.groupby(["candidate", "signal"], sort=False):
        row: dict[str, Any] = {
            "candidate": comparison,
            "signal": signal,
            "events": int(core.metadata.loc[_eligible(core.metadata, comparison)].shape[0]),
            "participants": group.subject_id.nunique(),
            "mean_M0_R2": group.M0.mean(),
            "median_M0_R2": group.M0.median(),
            "mean_MD_R2": group.MD.mean(),
            "median_MD_R2": group.MD.median(),
            "mean_MC_R2": group.MC.mean(),
            "median_MC_R2": group.MC.median(),
        }
        for name in deltas:
            values = group[name]
            row[f"mean_{name}"] = values.mean()
            row[f"median_{name}"] = values.median()
            row[f"positive_{name}"] = int((values > 0).sum())
            row[f"negative_{name}"] = int((values < 0).sum())
            row[f"zero_{name}"] = int((values == 0).sum())
            bootstrap = np.empty(len(bootstrap_schedule), np.float64)
            for replicate, sampled in enumerate(bootstrap_schedule):
                sampled_values = np.concatenate(
                    [
                        group.loc[group.dyad_id.eq(bootstrap_dyads[index]), name].to_numpy(float)
                        for index in sampled
                    ]
                )
                bootstrap[replicate] = sampled_values.mean()
            row[f"bootstrap_95_low_{name}"] = float(np.quantile(bootstrap, 0.025))
            row[f"bootstrap_95_high_{name}"] = float(np.quantile(bootstrap, 0.975))
        primary = group.MC_minus_MD.abs()
        row["largest_participant_absolute_primary_share"] = float(primary.max() / primary.sum()) if primary.sum() else 0.0
        row["largest_absolute_primary_participant"] = str(group.loc[primary.idxmax(), "subject_id"])
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)

    concentration_rows = []
    for (comparison, signal), group in run_frame.groupby(["candidate", "signal"], sort=False):
        absolute = group.primary_delta_sse_numerator_sum_nodes.abs()
        sparse = group.events.le(2)
        concentration_rows.append(
            {
                "candidate": comparison,
                "signal": signal,
                "fold_rows": len(group),
                "sparse_fold_rows_le_2_events": int(sparse.sum()),
                "largest_fold_absolute_primary_numerator_share": float(absolute.max() / absolute.sum()) if absolute.sum() else 0.0,
                "sparse_fold_absolute_primary_numerator_share": float(absolute[sparse].sum() / absolute.sum()) if absolute.sum() else 0.0,
            }
        )
    concentration = pd.DataFrame(concentration_rows)

    aggregate_root = core.output_root / "aggregate"
    aggregate_root.mkdir(exist_ok=True)
    pooled_path = aggregate_root / "pooled_scores.h5"
    temporary = pooled_path.with_suffix(".h5.tmp")
    compression = _compression(config)
    with h5py.File(temporary, "w") as handle:
        for name, values in sufficient.items():
            chunks = (1, 1, 1, 64, 128) if values.ndim == 5 else None
            handle.create_dataset(name, data=values, chunks=chunks, **(compression if chunks else {}))
        assert sst is not None
        handle.create_dataset("pooled_sst", data=sst, chunks=(1, 1, 1, 64, 128), **compression)
        for name, values in scores.items():
            handle.create_dataset(f"R2_{name}", data=values, chunks=(1, 1, 1, 64, 128), **compression)
        for name, values in deltas.items():
            handle.create_dataset(name, data=values, chunks=(1, 1, 1, 64, 128), **compression)
        string = h5py.string_dtype("utf-8")
        handle.create_dataset("candidates", data=np.asarray(COMPARISONS, object), dtype=string)
        handle.create_dataset("subject_ids", data=np.asarray(subjects, object), dtype=string)
        handle.create_dataset("signals", data=np.asarray(SIGNALS, object), dtype=string)
        handle.create_dataset("channel_names", data=np.asarray(core.channels, object), dtype=string)
        handle.create_dataset("time_seconds", data=core.times)
    os.replace(temporary, pooled_path)

    mean_maps = {
        **{f"R2_{name}": values.mean(axis=1).astype(np.float32) for name, values in scores.items()},
        **{name: values.mean(axis=1).astype(np.float32) for name, values in deltas.items()},
    }
    _atomic_npz(
        aggregate_root / "mean_full_domain_score_and_difference_maps.npz",
        **mean_maps,
        candidates=np.asarray(COMPARISONS),
        signals=np.asarray(SIGNALS),
        channel_names=np.asarray(core.channels),
        time_seconds=core.times,
    )
    _atomic_csv(aggregate_root / "candidate_signal_summary.csv", summary)
    _atomic_csv(
        aggregate_root / "four_row_alternative_vs_duration_summary.csv",
        summary.drop(columns=["signal"]),
    )
    _atomic_csv(aggregate_root / "participant_pooled_scores.csv", participants)
    _atomic_csv(aggregate_root / "fold_sse_contributions.csv.gz", run_frame)
    _atomic_csv(aggregate_root / "concentration_diagnostics.csv", concentration)
    _atomic_csv(aggregate_root / "fit_diagnostics.csv.gz", diagnostics)
    diagnostic_summary = (
        diagnostics.groupby(["model", "signal"], sort=False)
        .agg(
            fits=("nodes", "size"),
            nodes=("nodes", "sum"),
            converged_nodes=("converged_nodes", "sum"),
            failed_nodes=("failed_nodes", "sum"),
            variance_boundary_nodes=("variance_boundary_nodes", "sum"),
            high_bound_nodes=("high_bound_nodes", "sum"),
        )
        .reset_index()
    )
    _atomic_csv(aggregate_root / "fit_diagnostic_summary.csv", diagnostic_summary)
    coverage = pd.read_csv(core.output_root / "frozen" / "candidate_samples.csv")
    _atomic_csv(aggregate_root / "coverage_and_missingness.csv", coverage)
    _write_figures(core.output_root, participants, mean_maps, core.channels, core.times)
    payload = {
        "status": "aggregated",
        "summary_rows": len(summary),
        "participant_rows": len(participants),
        "pooled_scores_sha256": _sha256_file(pooled_path),
        "all_scores_finite": True,
        "participant_pooled_scoring": True,
        "equal_participant_weights": True,
        "storage_gib": _directory_size(core.output_root) / 2**30,
    }
    _atomic_json(aggregate_root / "AGGREGATION.json", payload)
    _write_methods_and_report(core, summary, concentration, diagnostic_summary)
    frozen_manifest = json.loads((core.output_root / "frozen" / "comparison_manifest.json").read_text())
    _atomic_json(
        core.output_root / "PROVENANCE.json",
        {
            "analysis": ROLE,
            "configuration": str(core.config_path),
            "configuration_sha256": _sha256_file(core.config_path),
            "analysis_signature": frozen_manifest["analysis_signature"],
            "source_hashes": frozen_manifest["source_hashes"],
            "bootstrap": frozen_manifest["bootstrap"],
            "compatible_prior_output_inspected": config["paths"].get("compatible_prior_output_root"),
            "completed_prior_folds_reused": 0,
            "signal": "log_alpha_power",
            "voltage_excluded": True,
            "beta_excluded": True,
        },
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = int(peak if platform.system() == "Darwin" else peak * 1024)
    _atomic_json(
        core.output_root / "RESOURCE_USAGE.json",
        {
            "workers": int(config["resources"]["workers"]),
            "numerical_threads": int(config["resources"]["numerical_threads"]),
            "peak_aggregate_process_memory_bytes": peak_bytes,
            "output_storage_bytes": _directory_size(core.output_root),
            "production_state": json.loads((core.output_root / "RUN_STATE.json").read_text()),
            "benchmark": frozen_manifest["benchmark"],
        },
    )
    return payload


def _write_methods_and_report(
    core: CoreInputs,
    summary: pd.DataFrame,
    concentration: pd.DataFrame,
    diagnostics: pd.DataFrame,
) -> None:
    methods = """# Methods\n\nTRF-adjusted log-alpha power was evaluated over all 64 channels and 128 samples from -2 s inclusive to self-speech onset exclusive, preserving the existing power transformation without additional logging, baseline correction, or detrending. Dyad-conversation folds held both participants together. The shared BASE model contained signed latency, log partner duration, five-category partner speech act, partner speech fraction, numeric run, time within run, and a participant random intercept. Each comparison used its own eligible events, with identical training and evaluation targets for M0 (BASE), MD (BASE plus log self-duration), and MC (BASE plus one alternative). Self speech act used the frozen five-category coding and was an alternative, not a shared control.\n\nContinuous scaling and categorical coding were learned from outer-training data only. The pair-exclusion nested TRF procedure regenerated held-out participants' training responses without the outer conversation; verified compatible alpha slices were reused only when their array, diagnostics, exclusion policy, event alignment, and source hashes matched. Known-participant random intercepts were estimated only from outer-training outcomes. No voltage or beta model was fit or scored.\n\nR² pooled held-out SSE and target first/second moments across runs within participant before division, retained finite one-event-fold errors, averaged all 8,192 nodes, and then weighted participants equally. Descriptive 95% intervals use 500 frozen dyad-cluster bootstrap replicates, retaining available dyad members together and recomputing the equal-participant mean. They are not simultaneous superiority tests. No significance-selected channel/time domain or permutation programme was used.\n"""
    (core.output_root / "METHODS.md").write_text(methods)
    table = summary[
        [
            "candidate", "events", "participants",
            "mean_M0_R2", "median_M0_R2", "mean_MD_R2", "median_MD_R2", "mean_MC_R2", "median_MC_R2",
            "mean_MD_minus_M0", "mean_MC_minus_M0", "mean_MC_minus_MD",
            "median_MD_minus_M0", "positive_MD_minus_M0", "negative_MD_minus_M0",
            "bootstrap_95_low_MD_minus_M0", "bootstrap_95_high_MD_minus_M0",
            "median_MC_minus_M0", "positive_MC_minus_M0", "negative_MC_minus_M0",
            "bootstrap_95_low_MC_minus_M0", "bootstrap_95_high_MC_minus_M0",
            "median_MC_minus_MD", "positive_MC_minus_MD", "negative_MC_minus_MD",
            "bootstrap_95_low_MC_minus_MD", "bootstrap_95_high_MC_minus_MD",
        ]
    ]
    report = f"""# Alpha-only alternative-model comparison\n\nThis report separates previously established alpha associations from descriptive held-out predictive performance. Latency is present in every shared BASE model and is not treated as a competing explanation. Candidate-specific samples differ where linguistic values are missing and are not ranked across unmatched samples.\n\nM0 = BASE, MD = BASE + log self-duration, and MC = BASE + the named alternative.\n\n## Four matched comparisons\n\n{table.to_markdown(index=False)}\n\nThe table directly answers the three prespecified questions through MD−M0 (duration beyond controls), MC−M0 (alternative beyond controls), and MC−MD (alternative versus duration on the same events). Bootstrap intervals are descriptive uncertainty summaries of the saved cross-validated scores, not simultaneous tests.\n\n## Concentration diagnostics\n\n{concentration.to_markdown(index=False)}\n\n## Fit diagnostics\n\n{diagnostics.to_markdown(index=False)}\n\nWeak, negative, or interval-spanning predictive differences are reported as such. These comparisons do not establish superiority, equivalence, mediation, causality, or a unique planning representation.\n"""
    (core.output_root / "REPORT.md").write_text(report)
    commands = f"""# Launch and resume commands\n\nAll commands run from `{Path(__file__).resolve().parents[3]}` with one numerical thread.\n\n```bash\nPYTHONPATH=src python scripts/stream_d/run_alpha_only_alternative_model_comparison.py preflight --config {core.config_path}\nPYTHONPATH=src python scripts/stream_d/run_alpha_only_alternative_model_comparison.py benchmark --config {core.config_path}\nPYTHONPATH=src python scripts/stream_d/run_alpha_only_alternative_model_comparison.py freeze --config {core.config_path}\nPYTHONPATH=src python scripts/stream_d/run_alpha_only_alternative_model_comparison.py run --config {core.config_path}\nPYTHONPATH=src python scripts/stream_d/run_alpha_only_alternative_model_comparison.py aggregate --config {core.config_path}\nPYTHONPATH=src python scripts/stream_d/run_alpha_only_alternative_model_comparison.py verify --config {core.config_path}\n```\n\nThe `run` command validates atomic completion markers and resumes only missing folds.\n"""
    (core.output_root / "COMMANDS.md").write_text(commands)


def verify(config_path: str | Path) -> dict[str, Any]:
    core, config, hashes = _load_core(config_path)
    aggregate_path = core.output_root / "aggregate" / "pooled_scores.h5"
    if not aggregate_path.is_file():
        raise RuntimeError("Aggregation is required before verification")
    independent, _, _ = _collect_sufficient(core, config)
    maximum_stat_error = 0.0
    maximum_prediction_error = 0.0
    target_identity = True
    ordered_events = True
    same_build_targets = (
        _load_base_targets(core, config) if config["paths"].get("source_release_root") else None
    )
    prediction_arrays = 0
    for fold in _folds(core.metadata).itertuples(index=False):
        path = _fold_path(core.output_root, str(fold.dyad_id), int(fold.run))
        with h5py.File(path, "r") as handle:
            subjects = tuple(handle["subject_axis"].asstr()[:])
            for comparison in COMPARISONS:
                group = handle["comparisons"][comparison]
                eligible = _eligible(core.metadata, comparison)
                mask = core.metadata.dyad_id.eq(fold.dyad_id).to_numpy() & core.metadata.run.eq(fold.run).to_numpy()
                indices = np.flatnonzero(eligible & mask)
                if not np.array_equal(np.asarray(group["test_event_indices"], int), indices):
                    ordered_events = False
                ids = group["test_event_ids"].asstr()[:].tolist()
                if ids != core.metadata.iloc[indices].event_id.astype(str).tolist():
                    ordered_events = False
                targets = np.asarray(group["targets"], np.float32)
                if same_build_targets is not None:
                    target_identity &= np.array_equal(targets, same_build_targets[:, indices])
                codes = group["test_subject_ids"].asstr()[:]
                target_identity &= bool(group.attrs["targets_identical_for_all_models"])
                for role in ("M0", "MD", "MC"):
                    prediction = np.asarray(group[role]["predictions"], np.float32)
                    if prediction.shape != targets.shape or not np.isfinite(prediction).all():
                        maximum_prediction_error = np.inf
                    stats = [
                        _stats_by_subject(targets[index], prediction[index], codes, subjects)
                        for index in range(len(SIGNALS))
                    ]
                    reconstructed = np.stack([item["sse"] for item in stats])
                    stored = np.asarray(group[role]["sse"], np.float64)
                    maximum_stat_error = max(maximum_stat_error, float(np.max(np.abs(reconstructed - stored))))
                    prediction_arrays += 1
    with h5py.File(aggregate_path, "r") as handle:
        aggregate_stat_error = max(
            float(np.max(np.abs(independent[name] - np.asarray(handle[name]))))
            for name in independent
        )
        scores = {}
        for role in ("M0", "MD", "MC"):
            reconstructed, _ = _pooled_scores(
                independent[f"sse_{role}"], independent["target_sum"], independent["target_sum_squares"], independent["event_count"]
            )
            scores[role] = reconstructed
        score_error = max(
            float(np.max(np.abs(scores[role] - np.asarray(handle[f"R2_{role}"]))))
            for role in scores
        )
        delta_error = max(
            float(np.max(np.abs((scores[left] - scores[right]) - np.asarray(handle[name]))))
            for name, left, right in (
                ("MD_minus_M0", "MD", "M0"),
                ("MC_minus_M0", "MC", "M0"),
                ("MC_minus_MD", "MC", "MD"),
            )
        )
    categorical = pd.read_csv(core.output_root / "frozen" / "categorical_support.csv.gz")
    resume = json.loads((core.output_root / "resume_verification.json").read_text())
    manifest = json.loads((core.output_root / "frozen" / "comparison_manifest.json").read_text())
    bootstrap_path = core.output_root / "frozen" / "dyad_bootstrap_schedule.npz"
    bootstrap_schedule_matches = _sha256_file(bootstrap_path) == manifest["bootstrap"]["schedule_sha256"]
    result = {
        "status": "verified_complete",
        "source_hashes_match": hashes == manifest["source_hashes"],
        "completed_folds": 133,
        "ordered_event_ids_and_assignments_exact": ordered_events,
        "identical_targets_for_M0_MD_MC": target_identity,
        "saved_prediction_arrays_checked": prediction_arrays,
        "all_predictions_finite": np.isfinite(maximum_prediction_error),
        "maximum_saved_sse_reconstruction_error": maximum_stat_error,
        "maximum_aggregate_sufficient_statistic_error": aggregate_stat_error,
        "maximum_pooled_score_reconstruction_error": score_error,
        "maximum_paired_difference_reconstruction_error": delta_error,
        "unseen_evaluation_categories": int(categorical.status.eq("unseen_evaluation_non_estimable").sum()),
        "restart_without_refitting_passed": bool(resume["restart_without_refitting_passed"]),
        "participant_pooled_denominator": True,
        "one_event_fold_errors_retained": True,
        "frozen_dyad_bootstrap_schedule_matches": bootstrap_schedule_matches,
        "voltage_excluded": True,
        "beta_excluded": True,
        "passed": bool(
            hashes == manifest["source_hashes"]
            and ordered_events
            and target_identity
            and np.isfinite(maximum_prediction_error)
            and maximum_stat_error == 0
            and aggregate_stat_error == 0
            and score_error == 0
            and delta_error == 0
            and categorical.status.ne("unseen_evaluation_non_estimable").all()
            and resume["restart_without_refitting_passed"]
            and bootstrap_schedule_matches
        ),
    }
    if not result["passed"]:
        result["status"] = "failed"
    _atomic_json(core.output_root / "VERIFICATION.json", result)
    if not result["passed"]:
        raise RuntimeError(f"Verification failed: {result}")
    summary = pd.read_csv(core.output_root / "aggregate" / "candidate_signal_summary.csv")
    conclusion_rows = []
    for row in summary.itertuples(index=False):
        conclusion_rows.append(
            {
                "candidate": row.candidate,
                "signal": row.signal,
                "MC_minus_MD": row.mean_MC_minus_MD,
                "MC_minus_M0": row.mean_MC_minus_M0,
                "MD_minus_M0": row.mean_MD_minus_M0,
            }
        )
    verification_report = f"""# Verification report\n\nStatus: **passed**. All 133 dyad-conversation folds, ordered events, log-alpha targets, predictions, sufficient statistics, participant-pooled R² maps, and paired differences reconstructed exactly from saved fold artifacts. M0, MD, and MC used identical held-out targets within every matched comparison. No unseen evaluation category occurred. The frozen 500-replicate dyad-bootstrap schedule matched, and a complete restart skipped all completed folds without refitting. No voltage or beta model was fit or scored.\n\nThe analysis is descriptive. Its results do not establish superiority, equivalence, mediation, or that duration uniquely measures planned linguistic content.\n\n## Compact result ledger\n\n{pd.DataFrame(conclusion_rows).to_markdown(index=False)}\n"""
    (core.output_root / "VERIFICATION_REPORT.md").write_text(verification_report)
    return result
