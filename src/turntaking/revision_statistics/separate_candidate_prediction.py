"""Leakage-safe separate-candidate predictive comparison for Stream D."""

from __future__ import annotations
from tempfile import gettempdir

from turntaking.release.contract import site_selection

import hashlib
import itertools
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("MPLCONFIGDIR", f"{gettempdir()}/stream-d-separate-candidate-mpl")

import h5py
import numpy as np
import pandas as pd
import yaml

from turntaking.revision import trf_pilot

from .random_intercept_batch import fit_predict_random_intercept_batch


SIGNALS = ("erp_voltage", "log_alpha_power", "log_beta_power")
COMMON_TERMS = ("latency", "log_other_duration", "run", "time_within_run")
COMPARISONS = (
    "content_word_count",
    "total_surprisal",
    "mean_surprisal",
    "first_word_surprisal",
    "mean_dependency_length",
    "speech_act",
)
TERM_BY_COMPARISON = {
    "content_word_count": "content_word_count",
    "total_surprisal": "total_surprisal",
    "mean_surprisal": "mean_surprisal",
    "first_word_surprisal": "first_lexical_word_surprisal",
    "mean_dependency_length": "mean_dependency_length",
    "speech_act": "self_act_group",
}
ACT_LEVELS = ("FPP", "SPP", "MISC/other", "Mixed", "Unknown/unresolved")


@dataclass
class CoreInputs:
    config_path: Path
    config: dict[str, Any]
    output_root: Path
    cohort_manifest: dict[str, Any]
    metadata: pd.DataFrame
    h5_path: Path
    feature_table: pd.DataFrame
    stream_a_config: dict[str, Any]
    stream_a_manifest: pd.DataFrame
    channels: tuple[str, ...]
    times: np.ndarray
    stat_indices: np.ndarray


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=str) + "\n"
    )
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".npz", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _directory_size_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *arguments], text=True
    ).strip()


def _available_memory_bytes() -> int | None:
    if sys_platform := platform.system() == "Darwin":
        del sys_platform
        try:
            text = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
            page_size = 16384
            values: dict[str, int] = {}
            for line in text.splitlines():
                if ":" in line:
                    key, raw = line.split(":", 1)
                    cleaned = raw.strip().rstrip(".")
                    if cleaned.isdigit():
                        values[key] = int(cleaned)
            return page_size * sum(
                values.get(key, 0)
                for key in (
                    "Pages free",
                    "Pages inactive",
                    "Pages speculative",
                    "Pages purgeable",
                )
            )
        except Exception:
            return None
    return None


def _validate_hash(path: Path, expected: str, label: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"{label} hash mismatch: expected {expected}, got {actual}")


def load_core(config_path: Path) -> CoreInputs:
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    if config.get("role") != "exploratory_separate_candidate_predictive_comparison":
        raise ValueError("Wrong configuration role")
    paths = {name: Path(value) for name, value in config["paths"].items()}
    for name, path in paths.items():
        if name != "output_root" and not path.exists():
            raise FileNotFoundError(f"Missing {name}: {path}")
    stream_b_repo = Path(os.environ["TURNTAKING_LEGACY_FEATURES_REPOSITORY"])
    authoritative = config["versions"]["stream_b_authoritative_commit"]
    if _git(stream_b_repo, "rev-parse", "HEAD") != authoritative:
        raise ValueError("Stream B HEAD differs from the authoritative delivery commit")
    reported = subprocess.run(
        [
            "git",
            "-C",
            str(stream_b_repo),
            "cat-file",
            "-e",
            config["versions"]["stream_b_reported_nonexistent_hash"],
        ],
        capture_output=True,
        check=False,
    )
    if reported.returncode == 0:
        raise ValueError(
            "The reported non-authoritative Stream B hash unexpectedly resolves"
        )

    cohort = load_yaml(paths["cohort_manifest"])
    if cohort.get("status") != "analysis_ready":
        raise ValueError("Approved cohort manifest is not analysis_ready")
    for name, expected in cohort["expected_sha256"].items():
        _validate_hash(Path(cohort["paths"][name]), expected, f"cohort {name}")
    metadata = pd.read_csv(
        cohort["paths"]["paired_event_metadata_csv"], low_memory=False
    )
    features = pd.read_csv(paths["feature_table"], low_memory=False)
    speech = pd.read_csv(paths["speech_act_mapping"], low_memory=False)
    if len(metadata) != 12017 or metadata.event_id.nunique() != 12017:
        raise ValueError("Approved cohort is not exactly 12,017 unique events")
    ids = metadata.event_id.astype(str).tolist()
    if (
        features.event_id.astype(str).tolist() != ids
        or speech.event_id.astype(str).tolist() != ids
    ):
        raise ValueError(
            "Cohort, linguistic features, and speech-act event order differ"
        )
    checksums = pd.read_csv(paths["feature_checksums"])
    relative = "features/event_linguistic_features_12017.csv"
    row = checksums.loc[checksums.relative_path.eq(relative)]
    if len(row) != 1:
        raise ValueError(
            "Stream B checksum ledger does not identify the feature table once"
        )
    _validate_hash(
        paths["feature_table"], str(row.iloc[0].sha256), "Stream B feature table"
    )
    feature_provenance = json.loads(paths["feature_provenance"].read_text())
    if feature_provenance.get("version") != config["versions"]["feature_package"]:
        raise ValueError("Stream B feature package version mismatch")
    merged = metadata.copy()
    for column in (
        "content_word_count",
        "total_surprisal",
        "mean_surprisal",
        "first_lexical_word_surprisal",
        "mean_dependency_length",
    ):
        merged[column] = features[column].to_numpy()
    if not np.array_equal(
        features.self_act_group.astype(str), speech.self_act_group.astype(str)
    ):
        raise ValueError("Stream B and frozen speech-act mappings disagree")
    merged["self_act_group"] = speech.self_act_group.astype(str).to_numpy()

    stream_a = load_yaml(paths["stream_a_config"])
    execution = pd.read_csv(
        paths["stream_a_execution_manifest"], sep="\t", dtype=str
    ).fillna("")
    execution["run"] = pd.to_numeric(execution.run, errors="raise").astype(int)
    execution = execution.loc[execution.participant_execution_status.eq("ready")].copy()
    if execution.shape[0] != 243 or execution.subject_id.nunique() != 31:
        raise ValueError(
            "Stream A ready execution manifest is not the approved 31p/243-run set"
        )
    fold_manifest = pd.read_csv(paths["stream_a_fold_manifest"])
    complete_folds = fold_manifest.loc[fold_manifest.status.eq("complete")]
    if len(complete_folds) != 729:
        raise ValueError("Stream A fold manifest is incomplete")
    if set(complete_folds.feature_version) != {
        config["versions"]["trf_feature_version"]
    }:
        raise ValueError("TRF feature version mismatch")
    if set(complete_folds.trf_output_version) != {
        config["versions"]["trf_output_version"]
    }:
        raise ValueError("TRF output version mismatch")

    h5_path = Path(cohort["paths"]["paired_epochs_h5"])
    with h5py.File(h5_path, "r") as handle:
        channels = tuple(handle["channel_names"].asstr()[:])
        times = np.asarray(handle["epoch_time_seconds"], dtype=float)
        mask = np.asarray(handle["statistical_time_mask"], dtype=bool)
        event_ids = handle["event_ids"].asstr()[:].tolist()
        if handle["adjusted"].shape != (3, 12017, 64, 174):
            raise ValueError("Approved adjusted array has an unexpected shape")
    if event_ids != ids or len(channels) != 64:
        raise ValueError("Approved HDF event or channel axes differ")
    stat_indices = np.flatnonzero(mask)
    if not np.array_equal(times[stat_indices], np.arange(-128, 0) / 64):
        raise ValueError("Approved statistical mask is not exact [-2, 0) at 64 Hz")
    return CoreInputs(
        config_path,
        config,
        paths["output_root"],
        cohort,
        merged,
        h5_path,
        features,
        stream_a,
        execution,
        channels,
        times[stat_indices],
        stat_indices,
    )


def _eligible(metadata: pd.DataFrame, comparison: str) -> np.ndarray:
    term = TERM_BY_COMPARISON[comparison]
    if comparison == "speech_act":
        return metadata[term].isin(ACT_LEVELS).to_numpy()
    return np.isfinite(pd.to_numeric(metadata[term], errors="coerce").to_numpy(float))


def _scaled_columns(
    train: pd.DataFrame, test: pd.DataFrame, columns: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
    train_parts, test_parts = [], []
    constants: dict[str, dict[str, float]] = {}
    for column in columns:
        train_values = pd.to_numeric(train[column], errors="raise").to_numpy(float)
        test_values = pd.to_numeric(test[column], errors="raise").to_numpy(float)
        mean = float(train_values.mean())
        standard_deviation = float(train_values.std(ddof=0))
        if not np.isfinite(standard_deviation) or standard_deviation <= 0:
            raise ValueError(f"Training predictor {column} is constant")
        train_parts.append((train_values - mean) / standard_deviation)
        test_parts.append((test_values - mean) / standard_deviation)
        constants[column] = {"mean": mean, "standard_deviation": standard_deviation}
    return np.column_stack(train_parts), np.column_stack(test_parts), constants


def build_design(
    metadata: pd.DataFrame,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    alternative: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train = metadata.iloc[train_indices]
    test = metadata.iloc[test_indices]
    if alternative == "speech_act":
        x_train, x_test, scaling = _scaled_columns(train, test, COMMON_TERMS)
        train_act = pd.Categorical(train.self_act_group, categories=ACT_LEVELS)
        test_act = pd.Categorical(test.self_act_group, categories=ACT_LEVELS)
        train_dummies = pd.get_dummies(
            train_act, drop_first=True, dtype=float
        ).to_numpy()
        test_dummies = pd.get_dummies(test_act, drop_first=True, dtype=float).to_numpy()
        if np.any(train_dummies.sum(axis=0) == 0):
            raise ValueError(
                "A speech-act contrast level is absent from outer training"
            )
        x_train = np.column_stack((np.ones(len(train)), x_train, train_dummies))
        x_test = np.column_stack((np.ones(len(test)), x_test, test_dummies))
        names = ("Intercept", *COMMON_TERMS, *ACT_LEVELS[1:])
    else:
        term = (
            "log_self_duration"
            if alternative == "duration"
            else TERM_BY_COMPARISON[alternative]
        )
        x_train, x_test, scaling = _scaled_columns(train, test, (*COMMON_TERMS, term))
        x_train = np.column_stack((np.ones(len(train)), x_train))
        x_test = np.column_stack((np.ones(len(test)), x_test))
        names = ("Intercept", *COMMON_TERMS, term)
    if np.linalg.matrix_rank(x_train) != x_train.shape[1]:
        raise ValueError(f"Rank-deficient outer training design for {alternative}")
    return x_train, x_test, {"column_names": names, "scaling": scaling}


def preflight(config_path: Path) -> Path:
    core = load_core(config_path)
    if core.output_root.exists():
        raise FileExistsError(
            f"New versioned output already exists: {core.output_root}"
        )
    core.output_root.mkdir(parents=True)
    frozen = core.output_root / "frozen"
    frozen.mkdir()
    sample_rows = []
    fold_rows = []
    rank_failures: list[str] = []
    for comparison in COMPARISONS:
        eligible = _eligible(core.metadata, comparison)
        sample_rows.append(
            {
                "comparison": comparison,
                "events": int(eligible.sum()),
                "missing_events": int((~eligible).sum()),
                "participants": int(
                    core.metadata.loc[eligible, "subject_id"].nunique()
                ),
                "participant_runs": int(
                    core.metadata.loc[eligible, ["subject_id", "run"]]
                    .drop_duplicates()
                    .shape[0]
                ),
            }
        )
        for (dyad, run), group in core.metadata.loc[eligible].groupby(
            ["dyad_id", "run"]
        ):
            test = group.index.to_numpy(int)
            train = np.flatnonzero(
                eligible
                & ~(
                    core.metadata.dyad_id.eq(dyad).to_numpy()
                    & core.metadata.run.eq(run).to_numpy()
                )
            )
            try:
                build_design(core.metadata, train, test, "duration")
                build_design(core.metadata, train, test, comparison)
                rank_ok = True
            except ValueError as error:
                rank_ok = False
                rank_failures.append(f"{comparison}/{dyad}/run-{run}: {error}")
            for subject, subject_group in group.groupby("subject_id"):
                fold_rows.append(
                    {
                        "comparison": comparison,
                        "dyad_id": dyad,
                        "heldout_run": int(run),
                        "subject_id": subject,
                        "test_events": int(len(subject_group)),
                        "training_events": int(len(train)),
                        "rank_ok": rank_ok,
                        "subject_present_in_training": bool(
                            core.metadata.iloc[train].subject_id.eq(subject).any()
                        ),
                    }
                )
    if rank_failures:
        raise ValueError("Preflight design failures:\n- " + "\n- ".join(rank_failures))
    fold_frame = pd.DataFrame(fold_rows)
    if not fold_frame.subject_present_in_training.all():
        raise ValueError("At least one test participant has no outer-training events")
    samples = pd.DataFrame(sample_rows)
    atomic_csv(frozen / "candidate_samples.csv", samples)
    atomic_csv(frozen / "outer_fold_manifest.csv", fold_frame)
    numeric = [name for name in COMPARISONS if name != "speech_act"]
    correlations = []
    for comparison in numeric:
        term = TERM_BY_COMPARISON[comparison]
        mask = _eligible(core.metadata, comparison)
        correlations.append(
            {
                "comparison": comparison,
                "term": term,
                "events": int(mask.sum()),
                "pearson_with_log_self_duration": float(
                    np.corrcoef(
                        core.metadata.loc[mask, "log_self_duration"],
                        core.metadata.loc[mask, term],
                    )[0, 1]
                ),
                "spearman_with_log_self_duration": float(
                    core.metadata.loc[mask, ["log_self_duration", term]]
                    .corr(method="spearman")
                    .iloc[0, 1]
                ),
            }
        )
    atomic_csv(
        frozen / "duration_candidate_correlations.csv", pd.DataFrame(correlations)
    )
    duration_by_act = (
        core.metadata.groupby("self_act_group", observed=False)
        .log_self_duration.agg(["count", "mean", "std", "median", "min", "max"])
        .reindex(ACT_LEVELS)
        .reset_index()
    )
    atomic_csv(frozen / "duration_by_speech_act.csv", duration_by_act)
    dependency = {
        "nodes": [
            "regenerated Stream B continuous nuisance features",
            "original cleaned 512-Hz EEG",
            "approved Stream A signal transforms and validity masks",
            "nested subject/run TRF nuisance adjustment",
            "approved event/artifact retention and [-2,0) epoch extraction",
            "candidate-specific outer dyad-conversation folds",
            "training-only fixed-effect scaling and random-intercept REML",
            "held-out prediction and matched R2",
        ],
        "saved_trf_safety": {
            "outer_test_run": "safe: saved fold excludes that run from fitting, tuning, and scaling",
            "other_participants": "safe: subject-specific TRFs never use the held-out dyad conversation",
            "heldout_participant_training_runs": "unsafe as saved; replaced by pair-exclusion nested cross-fit",
        },
    }
    atomic_json(frozen / "preprocessing_dependency_graph.json", dependency)
    hashes = {
        "configuration": sha256_file(core.config_path),
        "cohort_manifest": sha256_file(Path(core.config["paths"]["cohort_manifest"])),
        "feature_table": sha256_file(Path(core.config["paths"]["feature_table"])),
        "speech_act_mapping": sha256_file(
            Path(core.config["paths"]["speech_act_mapping"])
        ),
        "stream_a_execution_manifest": sha256_file(
            Path(core.config["paths"]["stream_a_execution_manifest"])
        ),
        "stream_a_source_module": sha256_file(
            Path(core.config["paths"]["stream_a_source_module"])
        ),
    }
    resource_snapshot = {
        "physical_cores": 10,
        "logical_cores": 10,
        "physical_memory_gib": 24.0,
        "available_memory_bytes": _available_memory_bytes(),
        "disk": dict(
            zip(
                ("total_bytes", "used_bytes", "free_bytes"),
                shutil.disk_usage(core.output_root.parent),
                strict=True,
            )
        ),
        "workers": 1,
        "blas_threads": 1,
    }
    preflight_summary = {
        "status": "passed",
        "created_at": datetime.now(UTC).isoformat(),
        "authoritative_stream_b_commit": core.config["versions"][
            "stream_b_authoritative_commit"
        ],
        "reported_alternate_hash_resolves": False,
        "events": len(core.metadata),
        "participants": int(core.metadata.subject_id.nunique()),
        "dyads": int(core.metadata.dyad_id.nunique()),
        "participant_runs": int(
            core.metadata[["subject_id", "run"]].drop_duplicates().shape[0]
        ),
        "outer_dyad_run_folds": int(
            core.metadata[["dyad_id", "run"]].drop_duplicates().shape[0]
        ),
        "signals": list(SIGNALS),
        "channels": len(core.channels),
        "times": len(core.times),
        "candidate_samples": sample_rows,
        "all_designs_full_rank": True,
        "all_test_subjects_known": True,
        "hashes": hashes,
        "resources": resource_snapshot,
        "comparative_results_inspected": False,
    }
    atomic_json(frozen / "preflight_summary.json", preflight_summary)
    shutil.copy2(core.config_path, frozen / "configuration.yaml")
    atomic_json(
        core.output_root / "RUN_STATE.json",
        {"status": "preflight_complete_production_not_started", "completed_folds": []},
    )
    return core.output_root


def _combine_validity(
    base: np.ndarray,
    target_valid: np.ndarray,
    missing: np.ndarray,
    feature_invalid: np.ndarray,
    response_invalid: np.ndarray,
    lags: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prelocal = base & target_valid
    prelocal_lag = trf_pilot._valid_lag_mask(prelocal, lags, missing)
    valid_raw = prelocal & ~feature_invalid
    valid_lag = trf_pilot._valid_lag_mask(valid_raw, lags, missing)
    incremental = prelocal_lag & ~valid_lag
    if not np.array_equal(incremental, response_invalid & prelocal_lag):
        raise ValueError("Approved local predictor and response masks disagree")
    support = np.zeros(valid_raw.size, dtype=bool)
    endpoints = np.flatnonzero(valid_lag)
    for lag in lags:
        support[endpoints - int(lag)] = True
    return valid_raw, valid_lag, support


def _load_trf_run(core: CoreInputs, row: Mapping[str, Any]) -> trf_pilot.RunData:
    for path_key, hash_key in (
        ("feature_path", "feature_sha256"),
        ("cleaned_signal_path", "cleaned_signal_sha256"),
        ("local_mask_path", "local_mask_sha256"),
    ):
        raw = str(row.get(path_key, ""))
        if not raw:
            continue
        path = Path(raw)
        if not path.is_file() or sha256_file(path) != str(row[hash_key]):
            raise ValueError(f"Frozen Stream A input changed: {path}")
    with np.load(str(row["feature_path"]), allow_pickle=False) as stored:
        time_seconds = stored["time_seconds"].copy()
        predictors = stored["features"].copy()
        predictor_names = tuple(stored["column_names"].astype(str))
        base = stored["base_feature_valid_mask"].astype(bool)
        missing = stored["lag_expanded_missing_lm_mask"].astype(bool)
        lags = stored["lag_samples"].astype(int)
    settings = core.stream_a_config["cohort_refit"]
    target_config = {
        "pilot": {
            "target_sfreq_hz": settings["target_sfreq_hz"],
            "conversation_duration_s": settings["conversation_duration_s"],
            "eeg": settings["eeg"],
        }
    }
    paths = SimpleNamespace(
        run=int(row["run"]), filtered_fif=Path(row["cleaned_signal_path"])
    )
    signals, channels, eeg_details, eeg_support = trf_pilot._read_eeg_outcomes(
        paths, target_config
    )
    target_sfreq = float(settings["target_sfreq_hz"])
    target_edge = max(
        int(
            np.ceil(float(settings["validity"]["non_fir_edge_seconds"]) * target_sfreq)
        ),
        int(
            np.ceil(
                eeg_support * target_sfreq / float(settings["eeg"]["source_sfreq_hz"])
            )
        ),
    )
    target_valid = np.isfinite(np.stack([signals[name] for name in SIGNALS])).all(
        axis=(0, 2)
    )
    target_valid[:target_edge] = False
    target_valid[-target_edge:] = False
    zeros = np.zeros(base.size, dtype=bool)
    feature_invalid = zeros
    response_invalid = zeros
    if str(row.get("local_mask_path", "")):
        with np.load(str(row["local_mask_path"]), allow_pickle=False) as stored:
            feature_invalid = stored["feature_invalid"].astype(bool)
            response_invalid = stored["response_invalid"].astype(bool)
    valid_raw, valid_lag, support = _combine_validity(
        base, target_valid, missing, feature_invalid, response_invalid, lags
    )
    return trf_pilot.RunData(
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
        details={"predictor_names": predictor_names, "eeg": eeg_details},
    )


def _assembled_trf(
    runs: Sequence[trf_pilot.RunData],
    means: np.ndarray,
    stds: np.ndarray,
    lags: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x_parts: list[np.ndarray] = []
    y_parts: dict[str, list[np.ndarray]] = {name: [] for name in SIGNALS}
    for run in runs:
        endpoints = np.flatnonzero(run.valid_lag)
        x = np.concatenate([run.predictors[endpoints - lag] for lag in lags], axis=1)
        x = x.reshape(x.shape[0], len(lags), means.size).astype(np.float64, copy=False)
        x -= means[None, None, :]
        x /= stds[None, None, :]
        x_parts.append(x.reshape(x.shape[0], -1))
        for signal in SIGNALS:
            y_parts[signal].append(run.signals[signal][endpoints].astype(np.float64))
    return np.concatenate(x_parts), {
        signal: np.concatenate(parts) for signal, parts in y_parts.items()
    }


def _trf_eigensystem(
    x_train: np.ndarray, y_train: Mapping[str, np.ndarray]
) -> dict[str, Any]:
    x_mean, eigenvalues, vectors = trf_pilot._ridge_eigensystem(x_train)
    centered = x_train - x_mean
    payload: dict[str, Any] = {
        "x_mean": x_mean,
        "eigenvalues": eigenvalues,
        "vectors": vectors,
        "outcomes": {},
    }
    for signal in SIGNALS:
        y_mean = y_train[signal].mean(axis=0)
        cross = vectors.T @ (centered.T @ (y_train[signal] - y_mean))
        payload["outcomes"][signal] = {"mean": y_mean, "cross": cross}
    return payload


def _trf_score_paths(
    prepared: Mapping[str, Any],
    x_valid: np.ndarray,
    y_valid: Mapping[str, np.ndarray],
    alphas: np.ndarray,
) -> dict[str, np.ndarray]:
    vectors = prepared["vectors"]
    valid_x = x_valid - prepared["x_mean"]
    valid_gram = vectors.T @ (valid_x.T @ valid_x) @ vectors
    inverse = 1.0 / (prepared["eigenvalues"][:, None] + alphas[None, :])
    scores: dict[str, np.ndarray] = {}
    for signal in SIGNALS:
        details = prepared["outcomes"][signal]
        valid_y = y_valid[signal] - details["mean"]
        valid_cross = vectors.T @ (valid_x.T @ valid_y)
        sst = np.sum((y_valid[signal] - y_valid[signal].mean(axis=0)) ** 2, axis=0)
        keep = sst > 0
        if not keep.any():
            scores[signal] = np.full(alphas.size, np.nan)
            continue
        u = details["cross"][:, keep]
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
        scores[signal] = 1.0 - error / int(keep.sum())
    return scores


def _select_alpha(path: np.ndarray, alphas: np.ndarray) -> float:
    finite = np.isfinite(path)
    if not finite.any():
        raise ValueError("All nested TRF tuning scores are undefined")
    best = np.nanmax(path)
    return float(alphas[np.flatnonzero(np.isclose(path, best, rtol=0, atol=1e-12))[-1]])


def _trf_predict(
    prepared: Mapping[str, Any], x_test: np.ndarray, selected: Mapping[str, float]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    output = {}
    vectors = prepared["vectors"]
    for signal in SIGNALS:
        details = prepared["outcomes"][signal]
        coefficients = vectors @ (
            details["cross"] / (prepared["eigenvalues"][:, None] + selected[signal])
        )
        intercept = details["mean"] - prepared["x_mean"] @ coefficients
        prediction = intercept[None, :] + x_test @ coefficients
        output[signal] = (intercept, prediction)
    return output


def build_nested_subject_cache(
    core: CoreInputs, subject: str, temporary_directory: Path
) -> tuple[np.memmap, np.ndarray, list[dict[str, Any]]]:
    """Build pair-exclusion nested TRF event responses for one participant."""

    rows = core.stream_a_manifest.loc[
        core.stream_a_manifest.subject_id.eq(subject)
    ].sort_values("run")
    runs = {
        int(row["run"]): _load_trf_run(core, row) for row in rows.to_dict("records")
    }
    run_ids = sorted(runs)
    if len(run_ids) < 3:
        raise ValueError(f"{subject} has fewer than three nuisance-training runs")
    subject_indices = np.flatnonzero(core.metadata.subject_id.eq(subject).to_numpy())
    subject_events = core.metadata.iloc[subject_indices]
    cache_path = temporary_directory / f"{subject}_nested.npy"
    cache = np.lib.format.open_memmap(
        cache_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(run_ids), len(SIGNALS), len(subject_indices), 64, 128),
    )
    cache[:] = np.nan
    run_position = {run: index for index, run in enumerate(run_ids)}
    settings = core.stream_a_config["cohort_refit"]
    lags = np.arange(settings["lags_samples"][0], settings["lags_samples"][1] + 1)
    alpha_cfg = settings["alpha_grid"]
    alphas = np.logspace(
        np.log10(float(alpha_cfg["minimum"])),
        np.log10(float(alpha_cfg["maximum"])),
        int(alpha_cfg["count"]),
    )
    triple_paths: dict[tuple[frozenset[int], int, str], np.ndarray] = {}
    for excluded in itertools.combinations(run_ids, 3):
        excluded_set = frozenset(excluded)
        training = [run for run in run_ids if run not in excluded_set]
        means, stds, _ = trf_pilot._scaling([runs[run] for run in training])
        x_train, y_train = _assembled_trf(
            [runs[run] for run in training], means, stds, lags
        )
        prepared = _trf_eigensystem(x_train, y_train)
        del x_train, y_train
        for validation in excluded:
            x_valid, y_valid = _assembled_trf([runs[validation]], means, stds, lags)
            paths = _trf_score_paths(prepared, x_valid, y_valid, alphas)
            for signal in SIGNALS:
                triple_paths[(excluded_set, validation, signal)] = paths[signal]
            del x_valid, y_valid
        del prepared
    diagnostics: list[dict[str, Any]] = []
    offsets = np.arange(-128, 0, dtype=int)
    for left, right in itertools.combinations(run_ids, 2):
        excluded_pair = {left, right}
        training = [run for run in run_ids if run not in excluded_pair]
        selected: dict[str, float] = {}
        for signal in SIGNALS:
            paths = np.vstack(
                [
                    triple_paths[
                        (frozenset((left, right, validation)), validation, signal)
                    ]
                    for validation in training
                ]
            )
            selected[signal] = _select_alpha(np.nanmean(paths, axis=0), alphas)
        means, stds, _ = trf_pilot._scaling([runs[run] for run in training])
        x_train, y_train = _assembled_trf(
            [runs[run] for run in training], means, stds, lags
        )
        prepared = _trf_eigensystem(x_train, y_train)
        del x_train, y_train
        for target, outer in ((left, right), (right, left)):
            x_test, _ = _assembled_trf([runs[target]], means, stds, lags)
            fitted = _trf_predict(prepared, x_test, selected)
            endpoints = np.flatnonzero(runs[target].valid_lag)
            endpoint_lookup = np.full(runs[target].valid_lag.size, -1, dtype=int)
            endpoint_lookup[endpoints] = np.arange(len(endpoints))
            local_events = np.flatnonzero(subject_events.run.eq(target).to_numpy())
            centers = subject_events.iloc[
                local_events
            ].interface_event_sample_index.to_numpy(int)
            sample_indices = centers[:, None] + offsets[None, :]
            positions = endpoint_lookup[sample_indices]
            if np.any(positions < 0):
                raise ValueError(
                    f"Nested TRF lacks approved event coverage: {subject}/run-{target}"
                )
            for signal_index, signal in enumerate(SIGNALS):
                intercept, prediction = fitted[signal]
                feature_prediction = prediction - intercept[None, :]
                adjusted = runs[target].signals[signal][endpoints] - feature_prediction
                epochs = np.transpose(adjusted[positions], (0, 2, 1))
                cache[run_position[outer], signal_index, local_events] = epochs.astype(
                    np.float32
                )
                diagnostics.append(
                    {
                        "subject_id": subject,
                        "outer_test_run": outer,
                        "crossfit_target_run": target,
                        "signal": signal,
                        "training_runs": " | ".join(map(str, training)),
                        "tuning_validation_runs": " | ".join(map(str, training)),
                        "selected_alpha": selected[signal],
                        "events_reconstructed": int(len(local_events)),
                        "outer_test_excluded_from_fit_tuning_scaling": True,
                        "target_run_excluded_from_fit_tuning_scaling": True,
                    }
                )
            del x_test, fitted
        del prepared
    cache.flush()
    return cache, subject_indices, diagnostics


def benchmark(config_path: Path, *, subject: str | None = None) -> dict[str, Any]:
    subject = subject or site_selection("benchmark_participant")
    """Time one complete nested subject and one full-domain LMM fit, without scores."""

    core = load_core(config_path)
    if not (core.output_root / "frozen" / "preflight_summary.json").is_file():
        raise RuntimeError("Preflight is required before benchmarking")
    _resource_guard(core)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(
        prefix="stream-d-benchmark-", dir=gettempdir()
    ) as raw:
        temporary = Path(raw)
        cache, _, diagnostics = build_nested_subject_cache(core, subject, temporary)
        cache.flush()
        temporary_bytes = sum(
            path.stat().st_size for path in temporary.rglob("*") if path.is_file()
        )
        nested_seconds = time.perf_counter() - started
        del cache

    first = (
        core.metadata[["dyad_id", "run"]]
        .drop_duplicates()
        .sort_values(["dyad_id", "run"])
        .iloc[0]
    )
    fold_mask = (
        core.metadata.dyad_id.eq(first.dyad_id).to_numpy()
        & core.metadata.run.eq(first.run).to_numpy()
    )
    eligible = _eligible(core.metadata, "speech_act")
    train = np.flatnonzero(eligible & ~fold_mask)
    test = np.flatnonzero(eligible & fold_mask)
    x_train, x_test, _ = build_design(core.metadata, train, test, "duration")
    with h5py.File(core.h5_path, "r") as handle:
        response = np.asarray(
            handle["adjusted"][
                0, train, :, core.stat_indices[0] : core.stat_indices[-1] + 1
            ]
        ).reshape(len(train), -1)
    lmm_started = time.perf_counter()
    fit = fit_predict_random_intercept_batch(
        x_train,
        core.metadata.iloc[train].subject_id.to_numpy(),
        response,
        x_test,
        core.metadata.iloc[test].subject_id.to_numpy(),
        log_ratio_bounds=tuple(core.config["batched_lmm"]["log_variance_ratio_bounds"]),
        coarse_grid_points=int(core.config["batched_lmm"]["coarse_grid_points"]),
        golden_iterations=int(core.config["batched_lmm"]["golden_iterations"]),
        boundary_ratio=float(core.config["batched_lmm"]["boundary_ratio"]),
    )
    lmm_seconds = time.perf_counter() - lmm_started
    if not fit.converged.all():
        raise RuntimeError("Representative full-domain LMM benchmark had failed nodes")
    run_counts = (
        core.stream_a_manifest.groupby("subject_id").run.nunique().to_numpy(int)
    )
    work_units = int(
        sum(math.comb(int(count), 3) + math.comb(int(count), 2) for count in run_counts)
    )
    benchmark_runs = int(
        core.stream_a_manifest.loc[
            core.stream_a_manifest.subject_id.eq(subject), "run"
        ].nunique()
    )
    benchmark_units = int(math.comb(benchmark_runs, 3) + math.comb(benchmark_runs, 2))
    nested_projection = nested_seconds * work_units / benchmark_units
    lmm_fit_count = 133 * len(SIGNALS) * 10
    lmm_projection = lmm_seconds * lmm_fit_count
    measured_projection = nested_projection + lmm_projection
    result = {
        "status": "complete_no_comparative_scores_saved",
        "subject": subject,
        "subject_runs": benchmark_runs,
        "nested_trf_eigensystem_units": benchmark_units,
        "nested_trf_seconds": nested_seconds,
        "nested_temporary_bytes": temporary_bytes,
        "nested_diagnostic_rows": len(diagnostics),
        "lmm_training_events": len(train),
        "lmm_test_events": len(test),
        "lmm_nodes": 8192,
        "lmm_seconds": lmm_seconds,
        "lmm_boundary_nodes": int(fit.boundary.sum()),
        "projected_nested_work_units": work_units,
        "projected_nested_seconds": nested_projection,
        "projected_lmm_fits": lmm_fit_count,
        "projected_lmm_seconds": lmm_projection,
        "projected_measured_wall_hours": measured_projection / 3600,
        "projected_wall_hours_with_25_percent_contingency": measured_projection
        * 1.25
        / 3600,
        "comparative_results_inspected": False,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    atomic_json(core.output_root / "frozen" / "runtime_benchmark.json", result)
    return result


def freeze_protocol(config_path: Path) -> dict[str, Any]:
    core = load_core(config_path)
    frozen_config = core.output_root / "frozen" / "configuration.yaml"
    benchmark_path = core.output_root / "frozen" / "runtime_benchmark.json"
    if not frozen_config.is_file() or not benchmark_path.is_file():
        raise RuntimeError(
            "Preflight and benchmark must complete before protocol freeze"
        )
    if sha256_file(frozen_config) != sha256_file(core.config_path):
        raise RuntimeError("Configuration changed after preflight")
    benchmark_result = json.loads(benchmark_path.read_text())
    if benchmark_result.get("comparative_results_inspected") is not False:
        raise RuntimeError("Benchmark is not certified result-blind")
    repository = Path(__file__).resolve().parents[3]
    protocol = {
        "status": "frozen_before_comparative_results",
        "frozen_at": datetime.now(UTC).isoformat(),
        "base_commit": _git(repository, "rev-parse", "HEAD"),
        "branch": _git(repository, "branch", "--show-current"),
        "working_tree_status_at_freeze": _git(repository, "status", "--short"),
        "configuration_sha256": sha256_file(core.config_path),
        "implementation_sha256": sha256_file(Path(__file__)),
        "random_intercept_backend_sha256": sha256_file(
            Path(__file__).with_name("random_intercept_batch.py")
        ),
        "stream_a_source_sha256": sha256_file(
            Path(core.config["paths"]["stream_a_source_module"])
        ),
        "runtime_benchmark_sha256": sha256_file(benchmark_path),
        "measured_projection_hours": benchmark_result["projected_measured_wall_hours"],
        "contingency_projection_hours": benchmark_result[
            "projected_wall_hours_with_25_percent_contingency"
        ],
        "production_wall_budget_hours": core.config["resources"][
            "production_wall_budget_hours"
        ],
        "planned_outer_folds": 133,
        "planned_participant_run_scores": 243,
        "planned_model_signal_fits": benchmark_result["projected_lmm_fits"],
        "results_inspected_before_freeze": False,
    }
    atomic_json(core.output_root / "frozen" / "protocol_freeze.json", protocol)
    atomic_json(
        core.output_root / "RUN_STATE.json",
        {"status": "protocol_frozen_production_pending", "completed_folds": []},
    )
    return protocol


def _score_r2(
    observed: np.ndarray, predicted: np.ndarray, participant_codes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    participants = np.unique(participant_codes)
    scores = np.full((len(participants), observed.shape[1]), np.nan, dtype=np.float32)
    counts = np.zeros(len(participants), dtype=np.int32)
    for index, participant in enumerate(participants):
        rows = participant_codes == participant
        counts[index] = int(rows.sum())
        truth = observed[rows]
        fitted = predicted[rows]
        denominator = np.sum((truth - truth.mean(axis=0)) ** 2, axis=0)
        numerator = np.sum((truth - fitted) ** 2, axis=0)
        scores[index] = np.divide(
            1.0 - numerator / denominator,
            1.0,
            out=np.full(denominator.shape, np.nan),
            where=denominator > 0,
        ).astype(np.float32)
    return scores, counts


def _fit_predict_model(
    core: CoreInputs,
    adjusted_signal: np.ndarray,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    alternative: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    x_train, x_test, design_details = build_design(
        core.metadata, train_indices, test_indices, alternative
    )
    response_train = adjusted_signal[train_indices].reshape(len(train_indices), -1)
    if not np.isfinite(response_train).all():
        raise ValueError("Nonfinite nested adjusted training response")
    settings = core.config["batched_lmm"]
    result = fit_predict_random_intercept_batch(
        x_train,
        core.metadata.iloc[train_indices].subject_id.to_numpy(),
        response_train,
        x_test,
        core.metadata.iloc[test_indices].subject_id.to_numpy(),
        log_ratio_bounds=tuple(settings["log_variance_ratio_bounds"]),
        coarse_grid_points=int(settings["coarse_grid_points"]),
        golden_iterations=int(settings["golden_iterations"]),
        boundary_ratio=float(settings["boundary_ratio"]),
    )
    diagnostics = {
        "model": alternative,
        "training_events": int(len(train_indices)),
        "test_events": int(len(test_indices)),
        "fixed_terms": list(design_details["column_names"]),
        "scaling": design_details["scaling"],
        "nodes": int(result.converged.size),
        "converged_nodes": int(result.converged.sum()),
        "failed_nodes": int((~result.converged).sum()),
        "variance_boundary_nodes": int(result.boundary.sum()),
        "high_bound_nodes": int(result.high_bound.sum()),
        "minimum_residual_variance": float(np.nanmin(result.residual_variance)),
        "maximum_random_intercept_variance": float(
            np.nanmax(result.random_intercept_variance)
        ),
    }
    prediction = result.predictions.astype(np.float32).reshape(
        len(test_indices), 64, 128
    )
    return prediction, diagnostics


def _fold_path(root: Path, dyad: str, run: int) -> Path:
    return root / "folds" / dyad / f"run-{run}" / "scores.npz"


def _fold_complete(root: Path, dyad: str, run: int, config_hash: str) -> bool:
    path = _fold_path(root, dyad, run)
    marker = path.with_name("COMPLETE.json")
    if not path.is_file() or not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text())
        return value.get("config_sha256") == config_hash and value.get(
            "scores_sha256"
        ) == sha256_file(path)
    except Exception:
        return False


def _resource_guard(core: CoreInputs) -> dict[str, Any]:
    usage = shutil.disk_usage(core.output_root.parent)
    required = float(core.config["resources"]["minimum_free_disk_gib"]) * 1024**3
    if usage.free < required:
        raise RuntimeError(
            f"Only {usage.free / 1024**3:.2f} GiB free; "
            f"{required / 1024**3:.2f} GiB required"
        )
    available = _available_memory_bytes()
    minimum_memory = (
        float(core.config["resources"]["minimum_available_memory_gib"]) * 1024**3
    )
    if available is not None and available < minimum_memory:
        raise RuntimeError(
            f"Only {available / 1024**3:.2f} GiB available memory; "
            f"{minimum_memory / 1024**3:.2f} GiB required"
        )
    return {"free_disk_bytes": usage.free, "available_memory_bytes": available}


def _nested_training_replacement(
    cache: np.ndarray, outer_position: int, local_training: np.ndarray
) -> np.ndarray:
    """Select signal-by-event cache data without advanced-index axis reordering."""

    return np.asarray(cache[outer_position])[:, local_training]


def _run_fold(
    core: CoreInputs,
    dyad: str,
    run: int,
    base_adjusted: np.ndarray,
    nested: Mapping[str, tuple[np.memmap, np.ndarray, Sequence[int]]],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    fold_mask = (
        core.metadata.dyad_id.eq(dyad).to_numpy() & core.metadata.run.eq(run).to_numpy()
    )
    test_subjects = tuple(sorted(core.metadata.loc[fold_mask, "subject_id"].unique()))
    adjusted = base_adjusted.copy()
    for subject in test_subjects:
        cache, subject_indices, run_ids = nested[subject]
        outer_position = list(run_ids).index(run)
        local_training = core.metadata.iloc[subject_indices].run.ne(run).to_numpy()
        replacement = _nested_training_replacement(
            cache, outer_position, local_training
        )
        if not np.isfinite(replacement).all():
            raise ValueError(
                f"Incomplete nested response cache: {subject}/outer-run-{run}"
            )
        adjusted[:, subject_indices[local_training]] = replacement

    duration_scores = np.full(
        (len(COMPARISONS), len(test_subjects), len(SIGNALS), 64, 128),
        np.nan,
        dtype=np.float32,
    )
    candidate_scores = np.full_like(duration_scores, np.nan)
    test_counts = np.zeros((len(COMPARISONS), len(test_subjects)), dtype=np.int32)
    diagnostics: list[dict[str, Any]] = []
    for signal_index, signal in enumerate(SIGNALS):
        duration_prediction_cache: dict[
            str, tuple[np.ndarray, dict[str, Any], np.ndarray]
        ] = {}
        for comparison_index, comparison in enumerate(COMPARISONS):
            eligible = _eligible(core.metadata, comparison)
            test_indices = np.flatnonzero(eligible & fold_mask)
            train_indices = np.flatnonzero(eligible & ~fold_mask)
            sample_key = sha256_json(np.flatnonzero(eligible).tolist())
            if sample_key not in duration_prediction_cache:
                duration_prediction, duration_diagnostics = _fit_predict_model(
                    core,
                    adjusted[signal_index],
                    train_indices,
                    test_indices,
                    "duration",
                )
                duration_prediction_cache[sample_key] = (
                    duration_prediction,
                    duration_diagnostics,
                    test_indices,
                )
            duration_prediction, duration_diagnostics, cached_test = (
                duration_prediction_cache[sample_key]
            )
            if not np.array_equal(cached_test, test_indices):
                raise AssertionError("Duration prediction cache sample mismatch")
            candidate_prediction, candidate_diagnostics = _fit_predict_model(
                core,
                adjusted[signal_index],
                train_indices,
                test_indices,
                comparison,
            )
            observed = adjusted[signal_index, test_indices].reshape(
                len(test_indices), -1
            )
            codes = core.metadata.iloc[test_indices].subject_id.to_numpy()
            duration_r2, counts = _score_r2(
                observed, duration_prediction.reshape(len(test_indices), -1), codes
            )
            candidate_r2, candidate_counts = _score_r2(
                observed, candidate_prediction.reshape(len(test_indices), -1), codes
            )
            score_subjects = tuple(np.unique(codes))
            if score_subjects != test_subjects or not np.array_equal(
                counts, candidate_counts
            ):
                raise ValueError(
                    "Participant score axis changed within paired comparison"
                )
            duration_scores[comparison_index, :, signal_index] = duration_r2.reshape(
                len(test_subjects), 64, 128
            )
            candidate_scores[comparison_index, :, signal_index] = candidate_r2.reshape(
                len(test_subjects), 64, 128
            )
            test_counts[comparison_index] = counts
            for role, values in (
                ("duration", duration_diagnostics),
                ("candidate", candidate_diagnostics),
            ):
                diagnostics.append(
                    {
                        "dyad_id": dyad,
                        "heldout_run": run,
                        "signal": signal,
                        "comparison": comparison,
                        "model_role": role,
                        **values,
                    }
                )
    return {
        "duration_r2": duration_scores,
        "candidate_r2": candidate_scores,
        "delta_r2": candidate_scores - duration_scores,
        "test_event_counts": test_counts,
        "test_subject_ids": np.asarray(test_subjects),
    }, diagnostics


def run(config_path: Path, *, max_dyads: int | None = None) -> Path:
    core = load_core(config_path)
    if not (core.output_root / "frozen" / "preflight_summary.json").is_file():
        raise RuntimeError(
            "Run preflight and freeze its configuration before production"
        )
    frozen_config = core.output_root / "frozen" / "configuration.yaml"
    if sha256_file(frozen_config) != sha256_file(core.config_path):
        raise RuntimeError("Configuration changed after preflight freeze")
    protocol_path = core.output_root / "frozen" / "protocol_freeze.json"
    if not protocol_path.is_file():
        raise RuntimeError("A result-blind protocol freeze is required before production")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "frozen_before_comparative_results":
        raise RuntimeError("Protocol freeze has an unexpected status")
    if protocol.get("configuration_sha256") != sha256_file(core.config_path):
        raise RuntimeError("Protocol and current configuration differ")
    if protocol.get("implementation_sha256") != sha256_file(Path(__file__)):
        raise RuntimeError("Production implementation changed after protocol freeze")
    backend_path = Path(__file__).with_name("random_intercept_batch.py")
    if protocol.get("random_intercept_backend_sha256") != sha256_file(backend_path):
        raise RuntimeError("Random-intercept backend changed after protocol freeze")
    resources = _resource_guard(core)
    config_hash = sha256_file(core.config_path)
    folds = (
        core.metadata[["dyad_id", "run"]]
        .drop_duplicates()
        .sort_values(["dyad_id", "run"])
    )
    dyads = list(folds.dyad_id.unique())
    if max_dyads is not None:
        dyads = dyads[: int(max_dyads)]
    state_path = core.output_root / "RUN_STATE.json"
    state = json.loads(state_path.read_text())
    state.update(
        {
            "status": "running",
            "started_or_resumed_at": datetime.now(UTC).isoformat(),
            "resource_snapshot": resources,
        }
    )
    atomic_json(state_path, state)
    total_started = time.perf_counter()
    wall_budget_seconds = (
        float(core.config["resources"]["production_wall_budget_hours"]) * 3600
    )
    storage_budget_bytes = int(
        float(core.config["resources"]["output_storage_budget_gib"]) * 1024**3
    )
    for dyad in dyads:
        if time.perf_counter() - total_started > wall_budget_seconds:
            print(
                "Production wall budget reached before next dyad; "
                "checkpointing partial run",
                flush=True,
            )
            break
        dyad_runs = folds.loc[folds.dyad_id.eq(dyad), "run"].astype(int).tolist()
        pending = [
            run_id
            for run_id in dyad_runs
            if not _fold_complete(core.output_root, dyad, run_id, config_hash)
        ]
        if not pending:
            continue
        print(
            f"Starting {dyad}: {len(pending)} pending outer folds",
            flush=True,
        )
        _resource_guard(core)
        subjects = tuple(
            sorted(
                core.metadata.loc[core.metadata.dyad_id.eq(dyad), "subject_id"].unique()
            )
        )
        with tempfile.TemporaryDirectory(
            prefix=f"stream-d-{dyad}-", dir=gettempdir()
        ) as temporary_text:
            temporary = Path(temporary_text)
            nested: dict[str, tuple[np.memmap, np.ndarray, Sequence[int]]] = {}
            nested_diagnostics: list[dict[str, Any]] = []
            for subject in subjects:
                nested_started = time.perf_counter()
                print(f"  Building nested TRF cache for {subject}", flush=True)
                cache, indices, subject_diagnostics = build_nested_subject_cache(
                    core, subject, temporary
                )
                run_ids = sorted(
                    core.stream_a_manifest.loc[
                        core.stream_a_manifest.subject_id.eq(subject), "run"
                    ].astype(int)
                )
                nested[subject] = (cache, indices, run_ids)
                nested_diagnostics.extend(subject_diagnostics)
                print(
                    f"  Completed {subject} nested cache in "
                    f"{time.perf_counter() - nested_started:.1f}s",
                    flush=True,
                )
            atomic_csv(
                core.output_root / "nested_trf" / f"{dyad}_diagnostics.csv",
                pd.DataFrame(nested_diagnostics),
            )
            with h5py.File(core.h5_path, "r") as handle:
                start, stop = int(core.stat_indices[0]), int(core.stat_indices[-1] + 1)
                base_adjusted = np.asarray(handle["adjusted"][:, :, :, start:stop])
            if not np.isfinite(base_adjusted).all():
                raise ValueError("Approved base adjusted responses are nonfinite")
            for run_id in pending:
                if time.perf_counter() - total_started > wall_budget_seconds:
                    print(
                        "Production wall budget reached before next fold; "
                        "checkpointing partial run",
                        flush=True,
                    )
                    break
                started = time.perf_counter()
                print(f"  Fitting {dyad}/run-{run_id}", flush=True)
                scores, diagnostics = _run_fold(
                    core, dyad, run_id, base_adjusted, nested
                )
                path = _fold_path(core.output_root, dyad, run_id)
                atomic_npz(
                    path,
                    **scores,
                    comparisons=np.asarray(COMPARISONS),
                    signals=np.asarray(SIGNALS),
                    channel_names=np.asarray(core.channels),
                    time_seconds=core.times,
                )
                atomic_json(path.with_name("fit_diagnostics.json"), diagnostics)
                elapsed = time.perf_counter() - started
                peak_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                peak_bytes = int(
                    peak_raw if platform.system() == "Darwin" else peak_raw * 1024
                )
                atomic_json(
                    path.with_name("COMPLETE.json"),
                    {
                        "status": "complete",
                        "dyad_id": dyad,
                        "heldout_run": run_id,
                        "scores_sha256": sha256_file(path),
                        "config_sha256": config_hash,
                        "elapsed_seconds": elapsed,
                        "peak_process_memory_bytes": peak_bytes,
                        "completed_at": datetime.now(UTC).isoformat(),
                    },
                )
                state = json.loads(state_path.read_text())
                state["completed_folds"] = sorted(
                    set(state.get("completed_folds", [])) | {f"{dyad}/run-{run_id}"}
                )
                state["last_checkpoint_at"] = datetime.now(UTC).isoformat()
                atomic_json(state_path, state)
                stored_bytes = _directory_size_bytes(core.output_root)
                if stored_bytes > storage_budget_bytes:
                    raise RuntimeError(
                        "Output storage budget exceeded after an atomic fold checkpoint: "
                        f"{stored_bytes} > {storage_budget_bytes} bytes"
                    )
                print(
                    f"  Checkpointed {dyad}/run-{run_id} in {elapsed:.1f}s; "
                    f"output {stored_bytes / 1024**3:.2f} GiB",
                    flush=True,
                )
        _resource_guard(core)
    all_folds = [(row.dyad_id, int(row.run)) for row in folds.itertuples(index=False)]
    complete = sum(
        _fold_complete(core.output_root, d, r, config_hash) for d, r in all_folds
    )
    state = json.loads(state_path.read_text())
    state.update(
        {
            "status": "complete" if complete == len(all_folds) else "partial",
            "completed_fold_count": complete,
            "planned_fold_count": len(all_folds),
            "elapsed_this_invocation_seconds": time.perf_counter() - total_started,
        }
    )
    atomic_json(state_path, state)
    return core.output_root


def aggregate(config_path: Path) -> Path:
    core = load_core(config_path)
    config_hash = sha256_file(core.config_path)
    fold_keys = (
        core.metadata[["subject_id", "dyad_id", "run"]]
        .drop_duplicates()
        .sort_values(["subject_id", "run"])
        .reset_index(drop=True)
    )
    lookup = {
        (str(row.subject_id), str(row.dyad_id), int(row.run)): index
        for index, row in fold_keys.iterrows()
    }
    dyad_folds = core.metadata[["dyad_id", "run"]].drop_duplicates()
    missing = [
        f"{row.dyad_id}/run-{int(row.run)}"
        for row in dyad_folds.itertuples(index=False)
        if not _fold_complete(
            core.output_root, str(row.dyad_id), int(row.run), config_hash
        )
    ]
    if missing:
        raise RuntimeError(f"Cannot aggregate {len(missing)} incomplete folds")
    aggregate_root = core.output_root / "aggregate"
    aggregate_root.mkdir(exist_ok=True)
    temporary = aggregate_root / "scores.h5.tmp"
    final_h5 = aggregate_root / "scores.h5"
    if temporary.exists():
        temporary.unlink()
    diagnostics_rows: list[dict[str, Any]] = []
    with h5py.File(temporary, "w") as output:
        shape = (len(COMPARISONS), len(fold_keys), len(SIGNALS), 64, 128)
        datasets = {
            name: output.create_dataset(
                name,
                shape=shape,
                dtype="f4",
                chunks=(1, 1, 1, 64, 128),
                compression="lzf",
                fillvalue=np.nan,
            )
            for name in ("duration_r2", "candidate_r2", "delta_r2")
        }
        counts = output.create_dataset(
            "test_event_counts",
            shape=(len(COMPARISONS), len(fold_keys)),
            dtype="i4",
            fillvalue=0,
        )
        for fold in dyad_folds.itertuples(index=False):
            dyad, run_id = str(fold.dyad_id), int(fold.run)
            path = _fold_path(core.output_root, dyad, run_id)
            with np.load(path, allow_pickle=False) as stored:
                subjects = tuple(stored["test_subject_ids"].astype(str))
                for local, subject in enumerate(subjects):
                    target = lookup[(subject, dyad, run_id)]
                    for name, dataset in datasets.items():
                        dataset[:, target] = stored[name][:, local]
                    counts[:, target] = stored["test_event_counts"][:, local]
            diagnostics_rows.extend(
                json.loads(path.with_name("fit_diagnostics.json").read_text())
            )
        string = h5py.string_dtype("utf-8")
        output.create_dataset(
            "comparisons", data=np.asarray(COMPARISONS, dtype=object), dtype=string
        )
        output.create_dataset(
            "signals", data=np.asarray(SIGNALS, dtype=object), dtype=string
        )
        output.create_dataset(
            "channel_names", data=np.asarray(core.channels, dtype=object), dtype=string
        )
        output.create_dataset("time_seconds", data=core.times)
        output.create_dataset(
            "subject_ids", data=fold_keys.subject_id.to_numpy(object), dtype=string
        )
        output.create_dataset(
            "dyad_ids", data=fold_keys.dyad_id.to_numpy(object), dtype=string
        )
        output.create_dataset("runs", data=fold_keys.run.to_numpy(int))
        output.attrs["config_sha256"] = config_hash
        output.attrs["aggregation"] = json.dumps(
            core.config["aggregation"], sort_keys=True
        )
    os.replace(temporary, final_h5)
    atomic_csv(aggregate_root / "participant_run_index.csv", fold_keys)
    diagnostics = pd.DataFrame(diagnostics_rows)
    atomic_csv(aggregate_root / "fit_diagnostics.csv", diagnostics)

    participant_rows: list[dict[str, Any]] = []
    signal_rows: list[dict[str, Any]] = []
    map_root = aggregate_root / "maps"
    map_root.mkdir(exist_ok=True)
    with h5py.File(final_h5, "r") as handle:
        duration = np.asarray(handle["duration_r2"])
        candidate = np.asarray(handle["candidate_r2"])
        delta = np.asarray(handle["delta_r2"])
    subjects = sorted(fold_keys.subject_id.unique())
    for comparison_index, comparison in enumerate(COMPARISONS):
        participant_maps = {name: [] for name in ("duration", "candidate", "delta")}
        for subject in subjects:
            positions = np.flatnonzero(fold_keys.subject_id.eq(subject).to_numpy())
            values = {
                "duration": np.nanmean(duration[comparison_index, positions], axis=0),
                "candidate": np.nanmean(candidate[comparison_index, positions], axis=0),
                "delta": np.nanmean(delta[comparison_index, positions], axis=0),
            }
            for name, array in values.items():
                participant_maps[name].append(array)
            participant_rows.append(
                {
                    "comparison": comparison,
                    "subject_id": subject,
                    "participant_runs": int(len(positions)),
                    "duration_r2": float(np.nanmean(values["duration"])),
                    "candidate_r2": float(np.nanmean(values["candidate"])),
                    "delta_r2": float(np.nanmean(values["delta"])),
                }
            )
            for signal_index, signal in enumerate(SIGNALS):
                signal_rows.append(
                    {
                        "comparison": comparison,
                        "subject_id": subject,
                        "signal": signal,
                        "duration_r2": float(
                            np.nanmean(values["duration"][signal_index])
                        ),
                        "candidate_r2": float(
                            np.nanmean(values["candidate"][signal_index])
                        ),
                        "delta_r2": float(np.nanmean(values["delta"][signal_index])),
                    }
                )
        maps = {
            name: np.nanmean(np.stack(values), axis=0).astype(np.float32)
            for name, values in participant_maps.items()
        }
        atomic_npz(
            map_root / f"{comparison}.npz",
            **maps,
            signals=np.asarray(SIGNALS),
            channel_names=np.asarray(core.channels),
            time_seconds=core.times,
        )
    participants = pd.DataFrame(participant_rows)
    participant_signals = pd.DataFrame(signal_rows)
    atomic_csv(aggregate_root / "participant_full_domain_scores.csv", participants)
    atomic_csv(aggregate_root / "participant_signal_scores.csv", participant_signals)
    summary = (
        participants.groupby("comparison", sort=False)
        .agg(
            participants=("subject_id", "nunique"),
            mean_duration_r2=("duration_r2", "mean"),
            mean_candidate_r2=("candidate_r2", "mean"),
            mean_delta_r2=("delta_r2", "mean"),
            median_delta_r2=("delta_r2", "median"),
            sd_participant_delta_r2=("delta_r2", "std"),
            participants_positive_delta=(
                "delta_r2",
                lambda value: int((value > 0).sum()),
            ),
            participants_negative_delta=(
                "delta_r2",
                lambda value: int((value < 0).sum()),
            ),
        )
        .reset_index()
    )
    signal_summary = (
        participant_signals.groupby(["comparison", "signal"], sort=False)
        .agg(
            participants=("subject_id", "nunique"),
            mean_duration_r2=("duration_r2", "mean"),
            mean_candidate_r2=("candidate_r2", "mean"),
            mean_delta_r2=("delta_r2", "mean"),
            median_delta_r2=("delta_r2", "median"),
        )
        .reset_index()
    )
    atomic_csv(aggregate_root / "full_domain_summary.csv", summary)
    atomic_csv(aggregate_root / "signal_summary.csv", signal_summary)
    failure_summary = (
        diagnostics.groupby(["comparison", "model_role", "signal"], sort=False)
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
    atomic_csv(aggregate_root / "fit_diagnostic_summary.csv", failure_summary)
    _write_figures(core, participants, summary, map_root)
    _write_report(core, summary, signal_summary, failure_summary, fold_keys)
    completion = {
        "status": "complete",
        "created_at": datetime.now(UTC).isoformat(),
        "config_sha256": config_hash,
        "scores_h5_sha256": sha256_file(final_h5),
        "participant_run_score_rows": int(len(fold_keys)),
        "comparisons": len(COMPARISONS),
        "signals": len(SIGNALS),
        "channels": 64,
        "times": 128,
        "no_significance_testing": True,
    }
    atomic_json(aggregate_root / "COMPLETION.json", completion)
    protocol = json.loads(
        (core.output_root / "frozen" / "protocol_freeze.json").read_text()
    )
    provenance = {
        "status": "complete",
        "created_at": datetime.now(UTC).isoformat(),
        "protocol_freeze": protocol,
        "configuration_sha256": config_hash,
        "cohort_manifest_sha256": sha256_file(
            Path(core.config["paths"]["cohort_manifest"])
        ),
        "feature_table_sha256": sha256_file(
            Path(core.config["paths"]["feature_table"])
        ),
        "speech_act_mapping_sha256": sha256_file(
            Path(core.config["paths"]["speech_act_mapping"])
        ),
        "aggregate_scores_sha256": sha256_file(final_h5),
        "fit_diagnostics_sha256": sha256_file(
            aggregate_root / "fit_diagnostics.csv"
        ),
        "completed_outer_folds": 133,
        "participant_run_score_rows": int(len(fold_keys)),
        "no_significance_testing": True,
    }
    atomic_json(aggregate_root / "PROVENANCE.json", provenance)
    return aggregate_root


def _write_figures(
    core: CoreInputs, participants: pd.DataFrame, summary: pd.DataFrame, map_root: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_root = core.output_root / "figures"
    figure_root.mkdir(exist_ok=True)
    order = list(COMPARISONS)
    labels = [core.config["alternatives"][name]["label"] for name in order]
    ordered = summary.set_index("comparison").loc[order]
    figure, axis = plt.subplots(figsize=(10, 5))
    x = np.arange(len(order))
    axis.bar(x - 0.18, ordered.mean_duration_r2, width=0.36, label="Matched duration")
    axis.bar(x + 0.18, ordered.mean_candidate_r2, width=0.36, label="Candidate")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x, labels, rotation=25, ha="right")
    axis.set_ylabel("Participant-equal full-domain predictive R²")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(figure_root / "absolute_r2_by_comparison.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5))
    values = [
        participants.loc[participants.comparison.eq(name), "delta_r2"] for name in order
    ]
    axis.boxplot(values, tick_labels=labels, showfliers=False)
    for index, series in enumerate(values, start=1):
        jitter = np.random.default_rng(1000 + index).normal(0, 0.035, len(series))
        axis.scatter(np.full(len(series), index) + jitter, series, s=12, alpha=0.55)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.tick_params(axis="x", rotation=25)
    axis.set_ylabel("Participant full-domain ΔR² (candidate − duration)")
    figure.tight_layout()
    figure.savefig(figure_root / "participant_delta_consistency.png", dpi=180)
    plt.close(figure)

    for comparison in order:
        with np.load(map_root / f"{comparison}.npz", allow_pickle=False) as stored:
            delta = stored["delta"]
        figure, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
        limit = float(np.nanpercentile(np.abs(delta), 99))
        for signal_index, signal in enumerate(SIGNALS):
            image = axes[signal_index].imshow(
                delta[signal_index],
                aspect="auto",
                origin="lower",
                extent=(core.times[0], core.times[-1], 0, 64),
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            axes[signal_index].set_title(signal)
            axes[signal_index].set_ylabel("Channel index")
        axes[-1].set_xlabel("Time before turn onset (s)")
        figure.colorbar(image, ax=axes, label="Participant-equal ΔR²", shrink=0.8)
        figure.suptitle(core.config["alternatives"][comparison]["label"])
        figure.savefig(figure_root / f"delta_map__{comparison}.png", dpi=160)
        plt.close(figure)


def _write_report(
    core: CoreInputs,
    summary: pd.DataFrame,
    signal_summary: pd.DataFrame,
    failure_summary: pd.DataFrame,
    fold_keys: pd.DataFrame,
) -> None:
    sample = pd.read_csv(core.output_root / "frozen" / "candidate_samples.csv")
    runtime_rows = []
    for path in core.output_root.glob("folds/*/run-*/COMPLETE.json"):
        runtime_rows.append(json.loads(path.read_text()))
    elapsed = sum(row["elapsed_seconds"] for row in runtime_rows)
    peak = max(row["peak_process_memory_bytes"] for row in runtime_rows)
    storage = sum(
        path.stat().st_size for path in core.output_root.rglob("*") if path.is_file()
    )
    report = [
        "# Stream D separate-candidate predictive comparison",
        "",
        "This is an exploratory out-of-sample prediction analysis. It contains no node-wise significance tests, permutation programme, ROI selection, or equivalence claim.",
        "",
        "## Frozen comparison",
        "",
        "Each model contains latency, log other-duration, numeric run, time within run, and a subject random intercept, plus exactly one of seven alternatives. Speech act occurs only in its own five-level model. Every candidate is compared with duration on that candidate's identical eligible events and folds.",
        "",
        "Outer folds hold out one dyad/conversation run, including both recorded members when present. Predictions are for known participants and use only their training-estimated random intercept. Continuous scaling is training-only.",
        "",
        "## Samples",
        "",
        sample.to_markdown(index=False),
        "",
        "## Full-domain matched results",
        "",
        summary.to_markdown(index=False),
        "",
        "## Signal summaries",
        "",
        signal_summary.to_markdown(index=False),
        "",
        "Aggregation first averages held-out-run score maps equally within participant, then averages all 64 channels and 128 approved samples equally within signal, all three signals equally for the combined summary, and finally participants equally. Negative R² values are retained.",
        "",
        "## Leakage control",
        "",
        "Saved Stream A adjustment is retained for the outer test run and for participants outside the test dyad. For each held-out participant's training runs, nuisance predictions are rebuilt from models excluding both the outer test run and the target training run; penalty tuning uses leave-one-remaining-run-out fits that exclude both runs from fitting, tuning, and scaling. The approved 39 features, 0–51 lags, 50 penalties, masks, transforms, and feature-only subtraction are unchanged.",
        "",
        "## Numerical diagnostics",
        "",
        failure_summary.to_markdown(index=False),
        "",
        f"Completed participant-run scores: {len(fold_keys)}. Summed fold computation: {elapsed / 3600:.2f} hours; peak process RSS: {peak / 1024**3:.2f} GiB; stored package: {storage / 1024**3:.2f} GiB.",
        "",
        "Small or uncertain ΔR² values are not evidence of equivalence. Comparisons with different complete-case samples are not ranked as though they shared one sample.",
        "",
    ]
    (core.output_root / "REPORT.md").write_text("\n".join(report))


def verify(config_path: Path) -> dict[str, Any]:
    core = load_core(config_path)
    completion = json.loads(
        (core.output_root / "aggregate" / "COMPLETION.json").read_text()
    )
    h5_path = core.output_root / "aggregate" / "scores.h5"
    _validate_hash(h5_path, completion["scores_h5_sha256"], "aggregate score file")
    with h5py.File(h5_path, "r") as handle:
        expected = (6, 243, 3, 64, 128)
        for name in ("duration_r2", "candidate_r2", "delta_r2"):
            if handle[name].shape != expected:
                raise ValueError(f"Wrong {name} shape")
        if not np.allclose(
            handle["candidate_r2"][:] - handle["duration_r2"][:],
            handle["delta_r2"][:],
            equal_nan=True,
            rtol=0,
            atol=2e-7,
        ):
            raise ValueError("Saved delta scores do not equal candidate minus duration")
    diagnostics = pd.read_csv(core.output_root / "aggregate" / "fit_diagnostics.csv")
    result = {
        "status": "passed",
        "scores_shape": list(expected),
        "fit_failures": int(diagnostics.failed_nodes.sum()),
        "variance_boundary_nodes": int(diagnostics.variance_boundary_nodes.sum()),
        "full_lmm_calibration_paused": True,
        "no_significance_testing": True,
        "verified_at": datetime.now(UTC).isoformat(),
    }
    atomic_json(core.output_root / "aggregate" / "verification.json", result)
    return result
