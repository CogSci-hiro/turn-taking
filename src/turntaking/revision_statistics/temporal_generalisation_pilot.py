"""Leakage-safe participant-level temporal-generalisation feasibility pilot.

The module deliberately separates result-blind input freezing, synthetic
validation, resource benchmarking, protocol freezing, production, aggregation,
and verification.  TRF nuisance adjustment is nested one level deeper than the
outer decoder: an adjusted training run is always cross-fitted after excluding
every decoder validation/test run that is not permitted to influence it.
"""

from __future__ import annotations
from tempfile import gettempdir

from turntaking.release.contract import site_selection

import hashlib
import importlib.metadata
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
from typing import Any, Iterable, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("MPLCONFIGDIR", f"{gettempdir()}/stream-e-temporal-generalisation-mpl")

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import yaml

from turntaking.revision import trf_pilot

from .separate_candidate_prediction import _combine_validity


VOLTAGE = "erp_voltage"
CONTROLS = ("latency", "log_other_duration", "run", "time_within_run")


@dataclass
class PilotInputs:
    config_path: Path
    config: dict[str, Any]
    repository: Path
    output_root: Path
    cohort_manifest: dict[str, Any]
    metadata: pd.DataFrame
    h5_path: Path
    execution: pd.DataFrame
    fold_manifest: pd.DataFrame
    stream_a_config: dict[str, Any]
    channels: tuple[str, ...]
    times: np.ndarray
    stat_indices: np.ndarray


@dataclass
class VoltageRun:
    run: int
    time_seconds: np.ndarray
    predictors: np.ndarray
    valid_raw: np.ndarray
    valid_lag: np.ndarray
    support_raw: np.ndarray
    voltage: np.ndarray
    channel_names: tuple[str, ...]


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repository), *arguments], text=True
    ).strip()


def _available_memory_bytes() -> int | None:
    if platform.system() != "Darwin":
        return None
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
            for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
        )
    except Exception:
        return None


def _natural_subject_key(subject: str) -> tuple[int, str]:
    suffix = subject.rsplit("-", 1)[-1]
    return (int(suffix) if suffix.isdigit() else 10**9, subject)


def _resolve_output(repository: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (repository / path).resolve()


def load_inputs(config_path: Path) -> PilotInputs:
    config_path = Path(config_path).resolve()
    config = _load_yaml(config_path)
    if config.get("role") != "descriptive_participant_temporal_generalisation_pilot":
        raise ValueError("Wrong configuration role")
    repository = Path(__file__).resolve().parents[3]
    paths = config["paths"]
    required = (
        "cohort_manifest",
        "stream_a_config",
        "stream_a_execution_manifest",
        "stream_a_fold_manifest",
        "stream_a_source_module",
    )
    for name in required:
        if not Path(paths[name]).is_file():
            raise FileNotFoundError(f"Missing {name}: {paths[name]}")
    output_root = _resolve_output(repository, paths["output_root"])
    cohort = _load_yaml(Path(paths["cohort_manifest"]))
    if cohort.get("status") != "analysis_ready":
        raise ValueError("Approved cohort is not analysis_ready")
    for name, expected in cohort["expected_sha256"].items():
        path = Path(cohort["paths"][name])
        if _sha256_file(path) != expected:
            raise ValueError(f"Approved cohort hash changed: {name}")
    metadata = pd.read_csv(cohort["paths"]["paired_event_metadata_csv"], low_memory=False)
    if len(metadata) != 12017 or metadata.event_id.nunique() != 12017:
        raise ValueError("Approved cohort is not exactly 12,017 unique events")
    if site_selection("deferred_eeg_participant") in set(metadata.subject_id.astype(str)):
        raise ValueError("The deferred participant unexpectedly appears in the approved cohort")
    excluded_subject, excluded_run = site_selection("excluded_incomplete_run")
    if ((metadata.subject_id == excluded_subject) & (metadata.run == excluded_run)).any():
        raise ValueError("The frozen incomplete run exclusion is absent")
    for column in ("log_self_duration", *CONTROLS, "interface_event_sample_index"):
        values = pd.to_numeric(metadata[column], errors="coerce").to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite approved pilot variable: {column}")

    execution = pd.read_csv(paths["stream_a_execution_manifest"], sep="\t", dtype=str).fillna("")
    execution["run"] = pd.to_numeric(execution.run, errors="raise").astype(int)
    execution = execution.loc[execution.participant_execution_status.eq("ready")].copy()
    if len(execution) != 243 or execution.subject_id.nunique() != 31:
        raise ValueError("Stream A execution manifest is not the approved 31p/243-run set")
    folds = pd.read_csv(paths["stream_a_fold_manifest"])
    folds = folds.loc[folds.status.eq("complete")].copy()
    if len(folds) != 729:
        raise ValueError("Stream A fold manifest is incomplete")
    if set(folds.feature_version) != {config["versions"]["feature_version"]}:
        raise ValueError("TRF feature version mismatch")
    if set(folds.trf_output_version) != {config["versions"]["trf_output_version"]}:
        raise ValueError("TRF output version mismatch")
    stream_a_config = _load_yaml(Path(paths["stream_a_config"]))
    settings = stream_a_config["cohort_refit"]
    if (
        settings["feature_version"] != config["versions"]["feature_version"]
        or settings["version"] != config["versions"]["trf_output_version"]
        or int(settings["predictor_count"]) != 39
        or list(settings["lags_samples"]) != [0, 51]
    ):
        raise ValueError("Stream A nuisance specification differs from the frozen pilot")

    h5_path = Path(cohort["paths"]["paired_epochs_h5"])
    with h5py.File(h5_path, "r") as handle:
        channels = tuple(handle["channel_names"].asstr()[:])
        stored_times = np.asarray(handle["epoch_time_seconds"], dtype=float)
        mask = np.asarray(handle["statistical_time_mask"], dtype=bool)
        event_ids = handle["event_ids"].asstr()[:].tolist()
        if handle["adjusted"].shape != (3, 12017, 64, 174):
            raise ValueError("Approved HDF array shape changed")
    if event_ids != metadata.event_id.astype(str).tolist() or len(channels) != 64:
        raise ValueError("Approved HDF event or channel order changed")
    stat_indices = np.flatnonzero(mask)
    times = stored_times[stat_indices]
    if not np.array_equal(times, np.arange(-128, 0, dtype=float) / 64.0):
        raise ValueError("Statistical grid is not exact [-2, 0) at 64 Hz")
    alpha = config["decoder"]["alpha_grid"]
    if (float(alpha["minimum"]), float(alpha["maximum"]), int(alpha["count"])) != (
        1e-4,
        1e6,
        21,
    ):
        raise ValueError("Decoder grid must remain 10^-4 through 10^6, 21 values")
    return PilotInputs(
        config_path=config_path,
        config=config,
        repository=repository,
        output_root=output_root,
        cohort_manifest=cohort,
        metadata=metadata,
        h5_path=h5_path,
        execution=execution,
        fold_manifest=folds,
        stream_a_config=stream_a_config,
        channels=channels,
        times=times,
        stat_indices=stat_indices,
    )


def _selection_rows(core: PilotInputs) -> pd.DataFrame:
    metadata_groups = {
        subject: group for subject, group in core.metadata.groupby("subject_id", sort=False)
    }
    execution_groups = {
        subject: group for subject, group in core.execution.groupby("subject_id", sort=False)
    }
    candidates = sorted(execution_groups, key=_natural_subject_key)
    deferred = set(map(str, core.config["selection"]["deferred_subjects"]))
    minimum_runs = int(core.config["selection"]["minimum_complete_runs"])
    quota = int(core.config["selection"]["participant_count"])
    selected: list[str] = []
    selected_dyads: set[str] = set()
    rows: list[dict[str, Any]] = []
    for order, subject in enumerate(candidates, start=1):
        execution = execution_groups[subject].sort_values("run")
        metadata = metadata_groups.get(subject, pd.DataFrame())
        dyads = sorted(set(execution.dyad_id.astype(str)))
        ready_runs = sorted(execution.run.astype(int).tolist())
        event_runs = sorted(metadata.run.astype(int).unique().tolist()) if len(metadata) else []
        paths_complete = True
        missing_paths: list[str] = []
        for record in execution.to_dict("records"):
            for field in ("feature_path", "cleaned_signal_path"):
                path = Path(str(record[field]))
                if not path.is_file():
                    paths_complete = False
                    missing_paths.append(str(path))
            local = str(record.get("local_mask_path", ""))
            if local and not Path(local).is_file():
                paths_complete = False
                missing_paths.append(local)
        folds = core.fold_manifest.loc[core.fold_manifest.subject_id.eq(subject)]
        fold_runs = sorted(folds.run.astype(int).unique().tolist())
        complete = bool(
            subject not in deferred
            and len(dyads) == 1
            and len(ready_runs) >= minimum_runs
            and ready_runs == event_runs == fold_runs
            and len(folds) == 3 * len(ready_runs)
            and paths_complete
            and len(metadata) > 0
        )
        if not complete:
            decision = "skipped_incomplete_inputs_or_deferred"
        elif len(selected) >= quota:
            decision = "not_selected_quota_already_filled"
        elif dyads[0] in selected_dyads:
            decision = "skipped_distinct_dyad_preference"
        else:
            decision = "selected"
            selected.append(subject)
            selected_dyads.add(dyads[0])
        rows.append(
            {
                "candidate_order": order,
                "subject_id": subject,
                "dyad_id": " | ".join(dyads),
                "ready_runs": " | ".join(map(str, ready_runs)),
                "run_count": len(ready_runs),
                "retained_events": len(metadata),
                "paths_complete": paths_complete,
                "missing_path_count": len(missing_paths),
                "complete_input_availability": complete,
                "decision": decision,
                "selection_used_eeg_effects_or_decoding": False,
            }
        )
    if len(selected) != quota:
        raise RuntimeError(f"Deterministic selection produced {len(selected)} participants, expected {quota}")
    return pd.DataFrame(rows)


def _selected_subjects(core: PilotInputs) -> tuple[str, ...]:
    path = core.output_root / "frozen" / "participant_selection.csv"
    if not path.is_file():
        raise RuntimeError("Preflight participant selection is not frozen")
    frame = pd.read_csv(path)
    return tuple(frame.loc[frame.decision.eq("selected"), "subject_id"].astype(str))


def _software_versions() -> dict[str, str]:
    packages = ("numpy", "scipy", "pandas", "h5py", "mne", "matplotlib", "scikit-learn")
    values = {"python": platform.python_version(), "platform": platform.platform()}
    for package in packages:
        try:
            values[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            values[package] = "not-installed"
    return values


def preflight(config_path: Path) -> Path:
    """Freeze selection, events, input hashes, and the result-blind work plan."""

    core = load_inputs(config_path)
    frozen = core.output_root / "frozen"
    # Snakemake may pre-create the directory for the protocol output.
    if core.output_root.exists():
        entries = list(core.output_root.iterdir())
        if entries and (entries != [frozen] or not frozen.is_dir() or any(frozen.iterdir())):
            raise FileExistsError(f"New versioned output already exists: {core.output_root}")
    frozen.mkdir(parents=True, exist_ok=True)
    selection = _selection_rows(core)
    selected = tuple(selection.loc[selection.decision.eq("selected"), "subject_id"])
    _atomic_csv(frozen / "participant_selection.csv", selection)
    events = core.metadata.loc[core.metadata.subject_id.isin(selected)].copy()
    events.insert(0, "frozen_event_order", np.arange(len(events), dtype=int))
    event_columns = [
        "frozen_event_order",
        "event_id",
        "subject_id",
        "partner_subject_id",
        "dyad_id",
        "run",
        "interface_event_sample_index",
        "log_self_duration",
        *CONTROLS,
        "eligibility_status",
    ]
    _atomic_csv(frozen / "event_eligibility.csv", events[event_columns])
    run_rows = []
    for subject in selected:
        subject_events = events.loc[events.subject_id.eq(subject)]
        runs = sorted(subject_events.run.astype(int).unique())
        controls = np.column_stack(
            (np.ones(len(subject_events)), subject_events.loc[:, CONTROLS].to_numpy(float))
        )
        for outer in runs:
            outer_train = subject_events.run.ne(outer).to_numpy()
            if np.linalg.matrix_rank(controls[outer_train]) != controls.shape[1]:
                raise ValueError(f"Rank-deficient outer control design: {subject}/run-{outer}")
            for inner in (run for run in runs if run != outer):
                inner_train = (~subject_events.run.isin((outer, inner))).to_numpy()
                if np.linalg.matrix_rank(controls[inner_train]) != controls.shape[1]:
                    raise ValueError(
                        f"Rank-deficient inner control design: {subject}/outer-{outer}/inner-{inner}"
                    )
            heldout = subject_events.loc[subject_events.run.eq(outer), "log_self_duration"].to_numpy(float)
            run_rows.append(
                {
                    "subject_id": subject,
                    "dyad_id": subject_events.dyad_id.iloc[0],
                    "run": outer,
                    "events": len(heldout),
                    "target_variance_population": float(heldout.var()),
                    "complete": True,
                }
            )
    _atomic_csv(frozen / "selected_participant_runs.csv", pd.DataFrame(run_rows))
    shutil.copy2(core.config_path, frozen / "configuration.yaml")
    input_hashes = {
        "configuration": _sha256_file(core.config_path),
        "cohort_manifest": _sha256_file(Path(core.config["paths"]["cohort_manifest"])),
        "paired_event_metadata": core.cohort_manifest["expected_sha256"]["paired_event_metadata_csv"],
        "paired_epochs_h5": core.cohort_manifest["expected_sha256"]["paired_epochs_h5"],
        "stream_a_config": _sha256_file(Path(core.config["paths"]["stream_a_config"])),
        "stream_a_execution_manifest": _sha256_file(
            Path(core.config["paths"]["stream_a_execution_manifest"])
        ),
        "stream_a_fold_manifest": _sha256_file(
            Path(core.config["paths"]["stream_a_fold_manifest"])
        ),
        "stream_a_source_module": _sha256_file(
            Path(core.config["paths"]["stream_a_source_module"])
        ),
    }
    _atomic_json(frozen / "input_hashes.json", input_hashes)
    dependency = {
        "outer_test_adjustment": "TRF fit/tuning excludes the outer test run",
        "outer_training_adjustment": "TRF fit/tuning excludes outer test and cross-fit target run",
        "inner_validation_adjustment": "TRF fit/tuning excludes outer test and inner validation run",
        "inner_training_adjustment": (
            "TRF fit/tuning excludes outer test, inner validation, and cross-fit target run; "
            "TRF tuning adds a fourth excluded run"
        ),
        "control_models": "fit only on the applicable decoder training observations",
        "eeg_control_coefficients": "separate channel-by-time coefficients; test time uses its own nuisance coefficients",
        "decoder_scaler_and_coefficients": "fit at training time and fixed across every held-out test time",
    }
    _atomic_json(frozen / "dependency_and_isolation_plan.json", dependency)
    summary = {
        "status": "preflight_complete_no_decoding_inspected",
        "created_at": datetime.now(UTC).isoformat(),
        "selected_participants": list(selected),
        "selected_dyads": selection.loc[selection.decision.eq("selected"), "dyad_id"].tolist(),
        "selected_events": len(events),
        "selected_participant_runs": len(run_rows),
        "channels": list(core.channels),
        "times_seconds": core.times.tolist(),
        "decoder_alphas": np.logspace(-4, 6, 21).tolist(),
        "software": _software_versions(),
        "repository_head": _git(core.repository, "rev-parse", "HEAD"),
        "repository_branch": _git(core.repository, "branch", "--show-current"),
        "working_tree_status": _git(core.repository, "status", "--short"),
        "input_hashes": input_hashes,
        "results_inspected": False,
    }
    _atomic_json(frozen / "preflight_summary.json", summary)
    _atomic_json(
        core.output_root / "RUN_STATE.json",
        {"status": "preflight_complete", "participants_complete": [], "outer_folds_complete": []},
    )
    return core.output_root


def _control_design(metadata: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        (np.ones(len(metadata), dtype=float), metadata.loc[:, CONTROLS].to_numpy(float))
    )


def _control_residualize(
    train_metadata: pd.DataFrame,
    test_metadata: pd.DataFrame,
    train_target: np.ndarray,
    test_target: np.ndarray,
    train_eeg: np.ndarray,
    test_eeg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Apply training-fitted OLS controls to target and every EEG channel/time."""

    c_train = _control_design(train_metadata)
    c_test = _control_design(test_metadata)
    if np.linalg.matrix_rank(c_train) != c_train.shape[1]:
        raise ValueError("Training control design is rank deficient")
    target_beta = np.linalg.lstsq(c_train, np.asarray(train_target, float), rcond=None)[0]
    target_train_residual = np.asarray(train_target, float) - c_train @ target_beta
    target_test_residual = np.asarray(test_target, float) - c_test @ target_beta
    shape = train_eeg.shape
    if len(shape) != 3 or train_eeg.shape[1:] != test_eeg.shape[1:]:
        raise ValueError("EEG arrays must be event-by-channel-by-time on a common grid")
    flat_train = np.asarray(train_eeg, float).reshape(shape[0], -1)
    flat_test = np.asarray(test_eeg, float).reshape(test_eeg.shape[0], -1)
    eeg_beta = np.linalg.lstsq(c_train, flat_train, rcond=None)[0]
    eeg_train_residual = (flat_train - c_train @ eeg_beta).reshape(shape)
    eeg_test_residual = (flat_test - c_test @ eeg_beta).reshape(test_eeg.shape)
    return (
        target_train_residual,
        target_test_residual,
        eeg_train_residual,
        eeg_test_residual,
        {"target": target_beta, "eeg": eeg_beta.reshape(c_train.shape[1], *shape[1:])},
    )


def _ridge_fit_time(
    train_eeg: np.ndarray, train_target: np.ndarray, train_time: int, alpha: float
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    x = np.asarray(train_eeg[:, :, train_time], dtype=float)
    y = np.asarray(train_target, dtype=float)
    mean = x.mean(axis=0)
    std = x.std(axis=0, ddof=0)
    if not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError(f"Zero/nonfinite training EEG SD at train-time index {train_time}")
    z = (x - mean) / std
    z_mean = z.mean(axis=0)
    y_mean = float(y.mean())
    centered_z = z - z_mean
    coefficients = np.linalg.solve(
        centered_z.T @ centered_z + float(alpha) * np.eye(z.shape[1]),
        centered_z.T @ (y - y_mean),
    )
    intercept = y_mean - float(z_mean @ coefficients)
    return coefficients, intercept, mean, std


def _predict_all_test_times(
    test_eeg: np.ndarray,
    coefficients: np.ndarray,
    intercept: float,
    train_mean: np.ndarray,
    train_std: np.ndarray,
) -> np.ndarray:
    standardized = (np.asarray(test_eeg, float) - train_mean[None, :, None]) / train_std[
        None, :, None
    ]
    return intercept + np.einsum("ect,c->et", standardized, coefficients, optimize=True)


def _pearson_columns(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    truth = np.asarray(observed, float)
    fitted = np.asarray(predicted, float)
    truth_centered = truth - truth.mean()
    fitted_centered = fitted - fitted.mean(axis=0)
    numerator = np.sum(truth_centered[:, None] * fitted_centered, axis=0)
    denominator = np.sqrt(
        np.sum(truth_centered**2) * np.sum(fitted_centered**2, axis=0)
    )
    return np.divide(
        numerator,
        denominator,
        out=np.full(fitted.shape[1], np.nan, dtype=float),
        where=denominator > 0,
    )


def _score_prediction_cube(
    observed: np.ndarray, predictions: np.ndarray
) -> dict[str, np.ndarray | float | int]:
    """Score event-by-train-time-by-test-time predictions within one run."""

    truth = np.asarray(observed, float)
    fitted = np.asarray(predictions, float)
    if fitted.ndim != 3 or fitted.shape[0] != truth.size:
        raise ValueError("Prediction cube must be event-by-train-time-by-test-time")
    flat = fitted.reshape(truth.size, -1)
    r = _pearson_columns(truth, flat).reshape(fitted.shape[1:])
    denominator = float(np.sum((truth - truth.mean()) ** 2))
    if denominator > 0:
        r2 = (1.0 - np.sum((truth[:, None] - flat) ** 2, axis=0) / denominator).reshape(
            fitted.shape[1:]
        )
    else:
        r2 = np.full(fitted.shape[1:], np.nan)
    return {
        "pearson_r": r,
        "r2": r2,
        "prediction_variance": flat.var(axis=0, ddof=0).reshape(fitted.shape[1:]),
        "target_variance": float(truth.var(ddof=0)),
        "undefined_r": int(np.count_nonzero(~np.isfinite(r))),
        "undefined_r2": int(np.count_nonzero(~np.isfinite(r2))),
    }


def _fit_temporal_cube(
    train_eeg: np.ndarray,
    train_target: np.ndarray,
    test_eeg: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_times = train_eeg.shape[2]
    predictions = np.empty((test_eeg.shape[0], n_times, n_times), dtype=np.float32)
    means = np.empty((n_times, train_eeg.shape[1]), dtype=np.float64)
    stds = np.empty_like(means)
    for train_time in range(n_times):
        coef, intercept, mean, std = _ridge_fit_time(
            train_eeg, train_target, train_time, alpha
        )
        predictions[:, train_time, :] = _predict_all_test_times(
            test_eeg, coef, intercept, mean, std
        ).astype(np.float32)
        means[train_time] = mean
        stds[train_time] = std
    return predictions, means, stds


def _select_decoder_alpha(mean_scores: np.ndarray, alphas: np.ndarray) -> float:
    finite = np.isfinite(mean_scores)
    if not finite.any():
        raise ValueError("All decoder tuning scores are undefined")
    best = np.nanmax(mean_scores)
    ties = np.flatnonzero(np.isclose(mean_scores, best, rtol=0.0, atol=1e-12))
    return float(alphas[ties[-1]])


def _audit_partition(
    all_runs: Sequence[int], outer_test: int, inner_validation: int | None, target: int
) -> dict[str, Any]:
    excluded = {int(outer_test), int(target)}
    if inner_validation is not None:
        excluded.add(int(inner_validation))
    permitted = sorted(set(map(int, all_runs)) - excluded)
    if outer_test in permitted or target in permitted:
        raise AssertionError("Outer test or cross-fit target leaked into TRF fitting")
    if inner_validation is not None and inner_validation in permitted:
        raise AssertionError("Inner validation leaked into inner-training TRF fitting")
    tuning = []
    for validation in permitted:
        training = sorted(set(permitted) - {validation})
        if set(training) & excluded or validation in training:
            raise AssertionError("TRF tuning partition is not isolated")
        tuning.append({"validation": validation, "training": training})
    return {"excluded": sorted(excluded), "permitted": permitted, "tuning": tuning}


def synthetic_validation(config_path: Path) -> dict[str, Any]:
    """Run deterministic tests that fail on axis reversal or fitted-test leakage."""

    core = load_inputs(config_path)
    if not (core.output_root / "frozen" / "preflight_summary.json").is_file():
        raise RuntimeError("Preflight must precede synthetic validation")
    seed = int(core.config["verification"]["synthetic_seed"])
    rng = np.random.default_rng(seed)
    n_train, n_test, n_channels, n_times = 120, 80, 4, 5
    y_train = rng.normal(size=n_train)
    y_test = rng.normal(size=n_test)
    train = rng.normal(scale=0.15, size=(n_train, n_channels, n_times))
    test = rng.normal(scale=0.15, size=(n_test, n_channels, n_times))
    train[:, 0, 1] += y_train
    train[:, 1, 3] += y_train
    test[:, 0, 4] += y_test
    cube, means, stds = _fit_temporal_cube(train, y_train, test, alpha=0.1)
    scores = _score_prediction_cube(y_test, cube)["pearson_r"]
    assert isinstance(scores, np.ndarray)
    orientation_ok = bool(scores[1, 4] > 0.95 and scores[4, 1] < 0.35)
    transpose_detected = bool(abs(scores[1, 4] - scores.T[1, 4]) > 0.5)

    controls_train = pd.DataFrame(
        {
            "latency": rng.normal(size=n_train),
            "log_other_duration": rng.normal(size=n_train),
            "run": np.repeat(np.arange(1, 7), n_train // 6),
            "time_within_run": rng.uniform(0, 240, size=n_train),
        }
    )
    controls_test = pd.DataFrame(
        {
            "latency": rng.normal(size=n_test),
            "log_other_duration": rng.normal(size=n_test),
            "run": np.repeat(np.arange(7, 9), n_test // 2),
            "time_within_run": rng.uniform(0, 240, size=n_test),
        }
    )
    residualized = _control_residualize(
        controls_train, controls_test, y_train, y_test, train, test
    )
    changed_test = test.copy()
    changed_test[:, :, 2] += 1e6
    residualized_changed = _control_residualize(
        controls_train, controls_test, y_train, y_test, train, changed_test
    )
    training_only_control_ok = bool(
        np.array_equal(residualized[4]["target"], residualized_changed[4]["target"])
        and np.array_equal(residualized[4]["eeg"], residualized_changed[4]["eeg"])
        and np.array_equal(residualized[2], residualized_changed[2])
    )
    _, changed_means, changed_stds = _fit_temporal_cube(train, y_train, changed_test, 0.1)
    training_only_scaler_ok = bool(
        np.array_equal(means, changed_means) and np.array_equal(stds, changed_stds)
    )
    time_specific_nuisance_ok = bool(
        not np.array_equal(residualized[4]["eeg"][:, :, 0], residualized[4]["eeg"][:, :, 1])
    )
    partition = _audit_partition([1, 2, 3, 4, 5, 6], 1, 2, 3)
    partition_ok = partition["permitted"] == [4, 5, 6] and all(
        1 not in item["training"] and 2 not in item["training"] and 3 not in item["training"]
        for item in partition["tuning"]
    )
    tie_ok = _select_decoder_alpha(
        np.array([0.1, 0.5, 0.5]), np.array([0.01, 1.0, 100.0])
    ) == 100.0
    checks = {
        "train_time_rows_test_time_columns": orientation_ok,
        "transpose_error_detected": transpose_detected,
        "test_values_do_not_change_control_fits": training_only_control_ok,
        "test_values_do_not_change_decoder_scalers": training_only_scaler_ok,
        "eeg_nuisance_coefficients_are_time_specific": time_specific_nuisance_ok,
        "four_level_partition_isolation": partition_ok,
        "larger_penalty_wins_numerical_tie": tie_ok,
    }
    if not all(checks.values()):
        raise AssertionError(f"Synthetic temporal-generalisation validation failed: {checks}")
    result = {
        "status": "passed",
        "seed": seed,
        "checks": checks,
        "known_high_cell": {"train_time_index": 1, "test_time_index": 4, "r": float(scores[1, 4])},
        "reverse_cell_r": float(scores[4, 1]),
        "axis_convention": "matrix rows=train time; columns=test time",
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(core.output_root / "validation" / "synthetic_validation.json", result)
    return result


def _active_model_comparison_processes() -> list[str]:
    try:
        output = subprocess.check_output(
            ["ps", "-axo", "pid,pcpu,pmem,rss,etime,command"], text=True
        )
    except Exception:
        return []
    return [
        line.strip()
        for line in output.splitlines()
        if "run_separate_candidate_prediction.py run" in line
        and str(os.getpid()) not in line.split(maxsplit=1)[:1]
    ]


def _resource_guard(core: PilotInputs, *, check_contention: bool = True) -> dict[str, Any]:
    usage = shutil.disk_usage(core.output_root.parent)
    minimum_disk = float(core.config["resources"]["minimum_free_disk_gib"]) * 1024**3
    if usage.free < minimum_disk:
        raise RuntimeError(
            f"Only {usage.free / 1024**3:.2f} GiB free; {minimum_disk / 1024**3:.2f} GiB required"
        )
    available = _available_memory_bytes()
    minimum_memory = float(core.config["resources"]["minimum_available_memory_gib"]) * 1024**3
    if available is not None and available < minimum_memory:
        raise RuntimeError(
            f"Only {available / 1024**3:.2f} GiB available memory; "
            f"{minimum_memory / 1024**3:.2f} GiB required"
        )
    active = _active_model_comparison_processes() if check_contention else []
    if active and core.config["resources"].get("prohibit_launch_during_model_comparison", True):
        raise RuntimeError("Active model-comparison job detected; production contention is prohibited")
    return {
        "free_disk_bytes": usage.free,
        "available_memory_bytes": available,
        "active_model_comparison_processes": active,
    }


def _validate_run_input_hashes(row: Mapping[str, Any]) -> None:
    for path_key, hash_key in (
        ("feature_path", "feature_sha256"),
        ("cleaned_signal_path", "cleaned_signal_sha256"),
        ("local_mask_path", "local_mask_sha256"),
    ):
        raw = str(row.get(path_key, ""))
        if not raw:
            continue
        path = Path(raw)
        if not path.is_file() or _sha256_file(path) != str(row[hash_key]):
            raise ValueError(f"Frozen Stream A input changed: {path}")


def _load_voltage_run(core: PilotInputs, row: Mapping[str, Any]) -> VoltageRun:
    """Load broadband voltage while reproducing Stream A's common validity mask."""

    _validate_run_input_hashes(row)
    with np.load(str(row["feature_path"]), allow_pickle=False) as stored:
        time_seconds = stored["time_seconds"].copy()
        predictors = stored["features"].copy()
        base = stored["base_feature_valid_mask"].astype(bool)
        missing = stored["lag_expanded_missing_lm_mask"].astype(bool)
        lags = stored["lag_samples"].astype(int)
    settings = core.stream_a_config["cohort_refit"]
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_fif(str(row["cleaned_signal_path"]), preload=True, verbose="ERROR")
    source_sfreq = float(raw.info["sfreq"])
    if not np.isclose(source_sfreq, float(settings["eeg"]["source_sfreq_hz"])):
        raise ValueError(f"Unexpected source sampling rate for {row['subject_id']}/run-{row['run']}")
    data = np.asarray(raw.get_data(picks="eeg"), dtype=np.float64)
    channels = tuple(raw.copy().pick("eeg").ch_names)
    expected_n = int(round(float(settings["conversation_duration_s"]) * float(settings["target_sfreq_hz"])))
    voltage = trf_pilot._resample_exact(
        data, source_sfreq, float(settings["target_sfreq_hz"]), axis=1, length=expected_n
    ).T.astype(np.float32)
    maximum_support = 0
    for band_name in ("alpha_band_hz", "beta_band_hz"):
        band = settings["eeg"][band_name]
        fir = mne.filter.create_filter(
            data[:1],
            sfreq=source_sfreq,
            l_freq=float(band[0]),
            h_freq=float(band[1]),
            method="fir",
            phase=str(settings["eeg"]["fir_phase"]),
            fir_design=str(settings["eeg"]["fir_design"]),
            verbose="ERROR",
        )
        maximum_support = max(maximum_support, (len(fir) - 1) // 2)
    target_sfreq = float(settings["target_sfreq_hz"])
    target_edge = max(
        int(np.ceil(float(settings["validity"]["non_fir_edge_seconds"]) * target_sfreq)),
        int(np.ceil(maximum_support * target_sfreq / source_sfreq)),
    )
    target_valid = np.isfinite(voltage).all(axis=1)
    target_valid[:target_edge] = False
    target_valid[-target_edge:] = False
    feature_invalid = np.zeros(base.size, dtype=bool)
    response_invalid = np.zeros(base.size, dtype=bool)
    if str(row.get("local_mask_path", "")):
        with np.load(str(row["local_mask_path"]), allow_pickle=False) as stored:
            feature_invalid = stored["feature_invalid"].astype(bool)
            response_invalid = stored["response_invalid"].astype(bool)
    valid_raw, valid_lag, support = _combine_validity(
        base, target_valid, missing, feature_invalid, response_invalid, lags
    )
    return VoltageRun(
        run=int(row["run"]),
        time_seconds=time_seconds,
        predictors=predictors,
        valid_raw=valid_raw,
        valid_lag=valid_lag,
        support_raw=support,
        voltage=voltage,
        channel_names=channels,
    )


def _trf_scaling(runs: Iterable[VoltageRun]) -> tuple[np.ndarray, np.ndarray]:
    samples = np.concatenate(
        [run.predictors[run.support_raw] for run in runs], axis=0
    ).astype(np.float64)
    means = samples.mean(axis=0)
    stds = samples.std(axis=0, ddof=0)
    return means, np.where(stds == 0, 1.0, stds)


def _assemble_voltage(
    runs: Sequence[VoltageRun], means: np.ndarray, stds: np.ndarray, lags: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    for run in runs:
        endpoints = np.flatnonzero(run.valid_lag)
        x = np.concatenate([run.predictors[endpoints - lag] for lag in lags], axis=1)
        x = x.reshape(x.shape[0], len(lags), means.size).astype(np.float64, copy=False)
        x -= means[None, None, :]
        x /= stds[None, None, :]
        x_parts.append(x.reshape(x.shape[0], -1))
        y_parts.append(run.voltage[endpoints].astype(np.float64))
    return np.concatenate(x_parts), np.concatenate(y_parts)


def _prepare_voltage_trf(x_train: np.ndarray, y_train: np.ndarray) -> dict[str, np.ndarray]:
    x_mean, eigenvalues, vectors = trf_pilot._ridge_eigensystem(x_train)
    centered = x_train - x_mean
    y_mean = y_train.mean(axis=0)
    cross = vectors.T @ (centered.T @ (y_train - y_mean))
    return {
        "x_mean": x_mean,
        "eigenvalues": eigenvalues,
        "vectors": vectors,
        "y_mean": y_mean,
        "cross": cross,
    }


def _trf_voltage_score_path(
    prepared: Mapping[str, np.ndarray],
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    vectors = prepared["vectors"]
    valid_x = x_valid - prepared["x_mean"]
    valid_y = y_valid - prepared["y_mean"]
    valid_gram = vectors.T @ (valid_x.T @ valid_x) @ vectors
    inverse = 1.0 / (prepared["eigenvalues"][:, None] + alphas[None, :])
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


def _trf_voltage_predict(
    prepared: Mapping[str, np.ndarray], x_test: np.ndarray, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    coefficients = prepared["vectors"] @ (
        prepared["cross"] / (prepared["eigenvalues"][:, None] + float(alpha))
    )
    intercept = prepared["y_mean"] - prepared["x_mean"] @ coefficients
    return intercept, intercept[None, :] + x_test @ coefficients


def _trf_alpha_grid(core: PilotInputs) -> np.ndarray:
    config = core.stream_a_config["cohort_refit"]["alpha_grid"]
    return np.logspace(
        np.log10(float(config["minimum"])),
        np.log10(float(config["maximum"])),
        int(config["count"]),
    )


def _exclusion_label(excluded: Iterable[int]) -> str:
    return "_".join(f"{int(run):02d}" for run in sorted(excluded))


def _trf_set_directory(core: PilotInputs, subject: str, excluded: Iterable[int]) -> Path:
    return core.output_root / "checkpoints" / "trf" / subject / f"exclude-{_exclusion_label(excluded)}"


def _trf_signature(core: PilotInputs, subject: str, runs: Sequence[int]) -> str:
    frozen_hashes = json.loads((core.output_root / "frozen" / "input_hashes.json").read_text())
    return _sha256_json(
        {
            "pilot": core.config["versions"]["pilot"],
            "subject": subject,
            "runs": list(map(int, runs)),
            "inputs": frozen_hashes,
            "implementation": _sha256_file(Path(__file__)),
        }
    )


def _trf_set_complete(path: Path, signature: str) -> bool:
    marker = path / "COMPLETE.json"
    if not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text())
        return value.get("signature") == signature
    except Exception:
        return False


def _select_trf_alpha(
    core: PilotInputs, subject: str, all_runs: Sequence[int], excluded: frozenset[int]
) -> tuple[float, np.ndarray, list[int]]:
    alphas = _trf_alpha_grid(core)
    validation_runs = sorted(set(all_runs) - set(excluded))
    paths = []
    for validation in validation_runs:
        child = frozenset((*excluded, validation))
        path = _trf_set_directory(core, subject, child) / "score_paths.npz"
        if not path.is_file():
            raise RuntimeError(f"Missing deeper TRF tuning cache: {path}")
        with np.load(path, allow_pickle=False) as stored:
            member_runs = stored["validation_runs"].astype(int).tolist()
            row = member_runs.index(int(validation))
            paths.append(stored["score_paths"][row].astype(float))
    fold_paths = np.vstack(paths)
    mean_path = np.nanmean(fold_paths, axis=0)
    selected = _select_decoder_alpha(mean_path, alphas)
    return selected, fold_paths, validation_runs


def _extract_adjusted_epochs(
    run: VoltageRun,
    x_test: np.ndarray,
    prepared: Mapping[str, np.ndarray],
    alpha: float,
    event_metadata: pd.DataFrame,
) -> np.ndarray:
    intercept, prediction = _trf_voltage_predict(prepared, x_test, alpha)
    endpoints = np.flatnonzero(run.valid_lag)
    feature_prediction = prediction - intercept[None, :]
    adjusted = run.voltage[endpoints] - feature_prediction
    endpoint_lookup = np.full(run.valid_lag.size, -1, dtype=int)
    endpoint_lookup[endpoints] = np.arange(len(endpoints))
    centers = event_metadata.interface_event_sample_index.to_numpy(int)
    offsets = np.arange(-128, 0, dtype=int)
    sample_indices = centers[:, None] + offsets[None, :]
    positions = endpoint_lookup[sample_indices]
    if np.any(positions < 0):
        raise ValueError(f"Nested TRF lacks approved event coverage for run-{run.run}")
    return np.transpose(adjusted[positions], (0, 2, 1)).astype(np.float32)


def _fit_trf_exclusion_set(
    core: PilotInputs,
    subject: str,
    all_runs: Sequence[int],
    run_data: Mapping[int, VoltageRun],
    excluded: frozenset[int],
    signature: str,
    *,
    output_directory: Path | None = None,
    save_adjustments: bool = True,
) -> dict[str, Any]:
    directory = output_directory or _trf_set_directory(core, subject, excluded)
    if output_directory is None and _trf_set_complete(directory, signature):
        return json.loads((directory / "COMPLETE.json").read_text())
    training_runs = sorted(set(all_runs) - set(excluded))
    if len(training_runs) < 2:
        raise ValueError("TRF exclusion leaves fewer than two fitting runs")
    started = time.perf_counter()
    lags_cfg = core.stream_a_config["cohort_refit"]["lags_samples"]
    lags = np.arange(int(lags_cfg[0]), int(lags_cfg[1]) + 1)
    means, stds = _trf_scaling([run_data[run] for run in training_runs])
    x_train, y_train = _assemble_voltage(
        [run_data[run] for run in training_runs], means, stds, lags
    )
    prepared = _prepare_voltage_trf(x_train, y_train)
    del x_train, y_train
    alphas = _trf_alpha_grid(core)
    score_paths = []
    for validation in sorted(excluded):
        x_valid, y_valid = _assemble_voltage([run_data[validation]], means, stds, lags)
        score_paths.append(_trf_voltage_score_path(prepared, x_valid, y_valid, alphas))
        del x_valid, y_valid
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_npz(
        directory / "score_paths.npz",
        validation_runs=np.asarray(sorted(excluded), dtype=np.int16),
        alphas=alphas,
        score_paths=np.vstack(score_paths),
        training_runs=np.asarray(training_runs, dtype=np.int16),
    )
    selected_alpha = None
    tuning_paths = None
    tuning_validation_runs: list[int] = []
    adjustment_paths: list[str] = []
    saved_comparison_max_abs = None
    if len(excluded) <= 3 and save_adjustments:
        selected_alpha, tuning_paths, tuning_validation_runs = _select_trf_alpha(
            core, subject, all_runs, excluded
        )
        subject_metadata = core.metadata.loc[core.metadata.subject_id.eq(subject)]
        for target in sorted(excluded):
            target_metadata = subject_metadata.loc[subject_metadata.run.eq(target)]
            x_target, _ = _assemble_voltage([run_data[target]], means, stds, lags)
            epochs = _extract_adjusted_epochs(
                run_data[target], x_target, prepared, selected_alpha, target_metadata
            )
            path = directory / f"adjusted_run-{target}.npz"
            _atomic_npz(
                path,
                adjusted=epochs,
                event_ids=np.asarray(target_metadata.event_id.astype(str).tolist(), dtype="U"),
                channel_names=np.asarray(core.channels),
                times=core.times,
                selected_trf_alpha=np.asarray(selected_alpha),
            )
            adjustment_paths.append(str(path))
            if len(excluded) == 1:
                global_indices = target_metadata.index.to_numpy(int)
                with h5py.File(core.h5_path, "r") as handle:
                    saved = np.asarray(
                        handle["adjusted"][
                            0,
                            global_indices,
                            :,
                            core.stat_indices[0] : core.stat_indices[-1] + 1,
                        ],
                        dtype=np.float32,
                    )
                saved_comparison_max_abs = float(np.max(np.abs(saved - epochs)))
                tolerance = float(core.config["verification"]["saved_outer_adjustment_atol"])
                if saved_comparison_max_abs > tolerance:
                    raise ValueError(
                        f"Reconstructed outer adjustment differs from approved saved fold by "
                        f"{saved_comparison_max_abs:.3g} > {tolerance:.3g}"
                    )
            del x_target, epochs
        _atomic_npz(
            directory / "selected_tuning.npz",
            selected_alpha=np.asarray(selected_alpha),
            alphas=alphas,
            fold_paths=np.asarray(tuning_paths),
            validation_runs=np.asarray(tuning_validation_runs, dtype=np.int16),
            mean_path=np.nanmean(tuning_paths, axis=0),
        )
    elapsed = time.perf_counter() - started
    marker = {
        "status": "complete",
        "signature": signature,
        "subject_id": subject,
        "excluded_runs": sorted(excluded),
        "training_runs": training_runs,
        "exclusion_depth": len(excluded),
        "score_validations": sorted(excluded),
        "tuning_validation_runs": tuning_validation_runs,
        "selected_trf_alpha": selected_alpha,
        "adjustment_paths": adjustment_paths,
        "saved_outer_adjustment_max_abs_difference": saved_comparison_max_abs,
        "fit_seconds": elapsed,
        "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(directory / "COMPLETE.json", marker)
    return marker


def _load_subject_runs(core: PilotInputs, subject: str) -> tuple[list[int], dict[int, VoltageRun]]:
    rows = core.execution.loc[core.execution.subject_id.eq(subject)].sort_values("run")
    runs = rows.run.astype(int).tolist()
    loaded = {
        int(record["run"]): _load_voltage_run(core, record)
        for record in rows.to_dict("records")
    }
    if any(run.channel_names != core.channels for run in loaded.values()):
        raise ValueError(f"Channel order mismatch for {subject}")
    return runs, loaded


def _projected_cache_bytes(core: PilotInputs, subject: str, runs: Sequence[int]) -> int:
    counts = (
        core.metadata.loc[core.metadata.subject_id.eq(subject)]
        .groupby("run")
        .size()
        .to_dict()
    )
    values = 0
    for depth in (1, 2, 3):
        for excluded in itertools.combinations(runs, depth):
            values += sum(int(counts[run]) for run in excluded) * 64 * 128 * 4
    return values


def benchmark(config_path: Path, *, participant: str | None = None) -> dict[str, Any]:
    """Measure one fit at each exclusion depth and project exact production cost."""

    core = load_inputs(config_path)
    if not (core.output_root / "validation" / "synthetic_validation.json").is_file():
        raise RuntimeError("Synthetic validation must precede benchmarking")
    resources = _resource_guard(core)
    selected = _selected_subjects(core)
    subject = participant or selected[0]
    if subject not in selected:
        raise ValueError("Benchmark participant must be one of the frozen selected participants")
    load_started = time.perf_counter()
    runs, run_data = _load_subject_runs(core, subject)
    load_seconds = time.perf_counter() - load_started
    timings: dict[int, float] = {}
    with tempfile.TemporaryDirectory(prefix="stream-e-tg-benchmark-", dir=gettempdir()) as raw:
        temporary = Path(raw)
        signature = "benchmark-no-production-cache"
        for depth in (4, 3, 2, 1):
            excluded = frozenset(runs[:depth])
            started = time.perf_counter()
            _fit_trf_exclusion_set(
                core,
                subject,
                runs,
                run_data,
                excluded,
                signature,
                output_directory=temporary / f"depth-{depth}",
                save_adjustments=False,
            )
            timings[depth] = time.perf_counter() - started
        temporary_bytes = sum(path.stat().st_size for path in temporary.rglob("*") if path.is_file())
    participant_rows = []
    projected_seconds = 0.0
    projected_storage = 0
    for selected_subject in selected:
        selected_runs = sorted(
            core.execution.loc[core.execution.subject_id.eq(selected_subject), "run"].astype(int)
        )
        counts = {depth: math.comb(len(selected_runs), depth) for depth in (1, 2, 3, 4)}
        seconds = load_seconds + sum(counts[depth] * timings[depth] for depth in counts)
        storage = _projected_cache_bytes(core, selected_subject, selected_runs)
        projected_seconds += seconds
        projected_storage += storage
        participant_rows.append(
            {
                "subject_id": selected_subject,
                "runs": len(selected_runs),
                **{f"depth_{depth}_fits": counts[depth] for depth in counts},
                "projected_seconds": seconds,
                "projected_uncompressed_adjustment_bytes": storage,
            }
        )
    result = {
        "status": "complete_no_decoding_scores_inspected",
        "benchmark_subject": subject,
        "benchmark_runs": runs,
        "load_seconds": load_seconds,
        "seconds_by_exclusion_depth": timings,
        "temporary_bytes": temporary_bytes,
        "participant_projections": participant_rows,
        "projected_wall_hours": projected_seconds / 3600,
        "projected_wall_hours_with_25_percent_contingency": projected_seconds * 1.25 / 3600,
        "projected_uncompressed_adjustment_gib": projected_storage / 1024**3,
        "unexpected_wall_hours_threshold": float(core.config["resources"]["unexpected_wall_hours"]),
        "unexpected_storage_gib_threshold": float(core.config["resources"]["unexpected_storage_gib"]),
        "unexpected_expansion": bool(
            projected_seconds * 1.25 / 3600
            > float(core.config["resources"]["unexpected_wall_hours"])
            or projected_storage / 1024**3
            > float(core.config["resources"]["unexpected_storage_gib"])
        ),
        "resource_snapshot": resources,
        "results_inspected": False,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_csv(core.output_root / "frozen" / "resource_projection_by_participant.csv", pd.DataFrame(participant_rows))
    _atomic_json(core.output_root / "frozen" / "runtime_storage_benchmark.json", result)
    return result


def freeze_protocol(config_path: Path) -> dict[str, Any]:
    core = load_inputs(config_path)
    required = (
        core.output_root / "frozen" / "preflight_summary.json",
        core.output_root / "validation" / "synthetic_validation.json",
        core.output_root / "frozen" / "runtime_storage_benchmark.json",
    )
    if not all(path.is_file() for path in required):
        raise RuntimeError("Preflight, synthetic validation, and benchmark must precede freeze")
    benchmark_result = json.loads(required[2].read_text())
    if benchmark_result["unexpected_expansion"]:
        raise RuntimeError(
            "Exact nesting exceeds the predeclared compute/storage bound; production is not authorised"
        )
    frozen_config = core.output_root / "frozen" / "configuration.yaml"
    if _sha256_file(frozen_config) != _sha256_file(core.config_path):
        raise RuntimeError("Configuration changed after preflight")
    protocol = {
        "status": "frozen_before_pilot_decoding",
        "frozen_at": datetime.now(UTC).isoformat(),
        "repository_head": _git(core.repository, "rev-parse", "HEAD"),
        "repository_branch": _git(core.repository, "branch", "--show-current"),
        "working_tree_status_at_freeze": _git(core.repository, "status", "--short"),
        "configuration_sha256": _sha256_file(core.config_path),
        "implementation_sha256": _sha256_file(Path(__file__)),
        "synthetic_validation_sha256": _sha256_file(required[1]),
        "benchmark_sha256": _sha256_file(required[2]),
        "selected_participants": list(_selected_subjects(core)),
        "decoder_alpha_grid": np.logspace(-4, 6, 21).tolist(),
        "matrix_orientation": "rows=train time; columns=test time",
        "results_inspected_before_freeze": False,
    }
    _atomic_json(core.output_root / "frozen" / "protocol_freeze.json", protocol)
    _atomic_json(
        core.output_root / "RUN_STATE.json",
        {"status": "protocol_frozen", "participants_complete": [], "outer_folds_complete": []},
    )
    return protocol


def _build_subject_trf_cache(core: PilotInputs, subject: str) -> dict[str, Any]:
    started = time.perf_counter()
    runs, run_data = _load_subject_runs(core, subject)
    signature = _trf_signature(core, subject, runs)
    completed = 0
    for depth in (4, 3, 2, 1):
        for values in itertools.combinations(runs, depth):
            _resource_guard(core)
            _fit_trf_exclusion_set(
                core,
                subject,
                runs,
                run_data,
                frozenset(values),
                signature,
            )
            completed += 1
    markers = []
    for marker_path in sorted(
        (core.output_root / "checkpoints" / "trf" / subject).glob("exclude-*/COMPLETE.json")
    ):
        markers.append(json.loads(marker_path.read_text()))
    diagnostics = []
    for marker in markers:
        diagnostics.append(
            {
                "subject_id": subject,
                "excluded_runs": " | ".join(map(str, marker["excluded_runs"])),
                "training_runs": " | ".join(map(str, marker["training_runs"])),
                "exclusion_depth": marker["exclusion_depth"],
                "selected_trf_alpha": marker["selected_trf_alpha"],
                "tuning_validation_runs": " | ".join(
                    map(str, marker["tuning_validation_runs"])
                ),
                "outer_saved_max_abs_difference": marker[
                    "saved_outer_adjustment_max_abs_difference"
                ],
                "fit_seconds": marker["fit_seconds"],
            }
        )
    _atomic_csv(
        core.output_root / "provenance" / f"{subject}_trf_exclusion_sets.csv",
        pd.DataFrame(diagnostics),
    )
    result = {
        "subject_id": subject,
        "runs": runs,
        "signature": signature,
        "exclusion_sets": completed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    _atomic_json(core.output_root / "provenance" / f"{subject}_trf_cache_summary.json", result)
    return result


def _load_adjusted(
    core: PilotInputs, subject: str, excluded: Iterable[int], target: int
) -> tuple[pd.DataFrame, np.ndarray]:
    metadata = core.metadata.loc[
        core.metadata.subject_id.eq(subject) & core.metadata.run.eq(int(target))
    ].copy()
    path = _trf_set_directory(core, subject, excluded) / f"adjusted_run-{int(target)}.npz"
    if not path.is_file():
        raise RuntimeError(f"Missing nested adjusted epoch cache: {path}")
    with np.load(path, allow_pickle=False) as stored:
        adjusted = stored["adjusted"].astype(np.float64)
        event_ids = stored["event_ids"].astype(str).tolist()
        channels = tuple(stored["channel_names"].astype(str).tolist())
        times = stored["times"].astype(float)
    if (
        event_ids != metadata.event_id.astype(str).tolist()
        or channels != core.channels
        or not np.array_equal(times, core.times)
        or adjusted.shape != (len(metadata), 64, 128)
    ):
        raise ValueError(f"Nested cache axes differ for {subject}/run-{target}")
    return metadata, adjusted


def _concatenate_adjusted(
    core: PilotInputs,
    subject: str,
    exclusions_by_target: Mapping[int, Iterable[int]],
) -> tuple[pd.DataFrame, np.ndarray]:
    metadata_parts = []
    eeg_parts = []
    for target in sorted(exclusions_by_target):
        metadata, eeg = _load_adjusted(
            core, subject, exclusions_by_target[target], target
        )
        metadata_parts.append(metadata)
        eeg_parts.append(eeg)
    return pd.concat(metadata_parts, axis=0), np.concatenate(eeg_parts, axis=0)


def _diagonal_ridge_path(
    train_eeg: np.ndarray,
    train_target: np.ndarray,
    validation_eeg: np.ndarray,
    validation_target: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    """Return time-by-alpha validation correlations on the diagonal only."""

    n_times = train_eeg.shape[2]
    scores = np.full((n_times, len(alphas)), np.nan, dtype=np.float64)
    y = np.asarray(train_target, float)
    y_mean = float(y.mean())
    y_centered = y - y_mean
    for time_index in range(n_times):
        x = np.asarray(train_eeg[:, :, time_index], float)
        mean = x.mean(axis=0)
        std = x.std(axis=0, ddof=0)
        if np.any(std <= 0) or not np.isfinite(std).all():
            continue
        z = (x - mean) / std
        z_mean = z.mean(axis=0)
        centered = z - z_mean
        values, vectors = np.linalg.eigh(centered.T @ centered)
        cross = vectors.T @ (centered.T @ y_centered)
        coefficients = vectors @ (cross[:, None] / (values[:, None] + alphas[None, :]))
        intercepts = y_mean - z_mean @ coefficients
        z_validation = (
            np.asarray(validation_eeg[:, :, time_index], float) - mean[None, :]
        ) / std[None, :]
        predictions = intercepts[None, :] + z_validation @ coefficients
        scores[time_index] = _pearson_columns(validation_target, predictions)
    return scores


def _outer_fold_path(core: PilotInputs, subject: str, outer_run: int) -> Path:
    return core.output_root / "folds" / subject / f"heldout-run-{outer_run}.npz"


def _outer_fold_complete(core: PilotInputs, subject: str, outer_run: int, signature: str) -> bool:
    path = _outer_fold_path(core, subject, outer_run)
    marker = path.with_suffix(".json")
    if not path.is_file() or not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text())
        return value.get("signature") == signature and value.get("npz_sha256") == _sha256_file(path)
    except Exception:
        return False


def _run_outer_fold(
    core: PilotInputs, subject: str, runs: Sequence[int], outer_run: int, signature: str
) -> dict[str, Any]:
    path = _outer_fold_path(core, subject, outer_run)
    if _outer_fold_complete(core, subject, outer_run, signature):
        return json.loads(path.with_suffix(".json").read_text())
    started = time.perf_counter()
    alphas = np.logspace(-4, 6, 21)
    inner_runs = [run for run in runs if run != outer_run]
    tuning = np.full((len(inner_runs), 128, len(alphas)), np.nan, dtype=np.float64)
    inner_counts = []
    isolation_rows = []
    for fold_index, inner_validation in enumerate(inner_runs):
        training_targets = [
            run for run in runs if run not in {outer_run, inner_validation}
        ]
        train_exclusions = {
            target: frozenset((outer_run, inner_validation, target))
            for target in training_targets
        }
        train_metadata, train_eeg = _concatenate_adjusted(
            core, subject, train_exclusions
        )
        validation_metadata, validation_eeg = _load_adjusted(
            core,
            subject,
            frozenset((outer_run, inner_validation)),
            inner_validation,
        )
        residuals = _control_residualize(
            train_metadata,
            validation_metadata,
            train_metadata.log_self_duration.to_numpy(float),
            validation_metadata.log_self_duration.to_numpy(float),
            train_eeg,
            validation_eeg,
        )
        tuning[fold_index] = _diagonal_ridge_path(
            residuals[2], residuals[0], residuals[3], residuals[1], alphas
        )
        inner_counts.append(
            {
                "inner_validation_run": inner_validation,
                "training_events": len(train_metadata),
                "validation_events": len(validation_metadata),
                "undefined_time_alpha_cells": int(
                    np.count_nonzero(~np.isfinite(tuning[fold_index]))
                ),
            }
        )
        for target in training_targets:
            audit = _audit_partition(runs, outer_run, inner_validation, target)
            isolation_rows.append(
                {
                    "outer_test_run": outer_run,
                    "inner_validation_run": inner_validation,
                    "crossfit_target_run": target,
                    "trf_fit_runs": " | ".join(map(str, audit["permitted"])),
                    "outer_excluded": outer_run not in audit["permitted"],
                    "inner_excluded": inner_validation not in audit["permitted"],
                    "target_excluded": target not in audit["permitted"],
                }
            )
    mean_tuning = np.nanmean(tuning, axis=(0, 1))
    selected_alpha = _select_decoder_alpha(mean_tuning, alphas)

    outer_training_targets = [run for run in runs if run != outer_run]
    outer_train_metadata, outer_train_eeg = _concatenate_adjusted(
        core,
        subject,
        {
            target: frozenset((outer_run, target))
            for target in outer_training_targets
        },
    )
    outer_test_metadata, outer_test_eeg = _load_adjusted(
        core, subject, frozenset((outer_run,)), outer_run
    )
    residuals = _control_residualize(
        outer_train_metadata,
        outer_test_metadata,
        outer_train_metadata.log_self_duration.to_numpy(float),
        outer_test_metadata.log_self_duration.to_numpy(float),
        outer_train_eeg,
        outer_test_eeg,
    )
    predictions, scaler_means, scaler_stds = _fit_temporal_cube(
        residuals[2], residuals[0], residuals[3], selected_alpha
    )
    scores = _score_prediction_cube(residuals[1], predictions)
    _atomic_npz(
        path,
        predictions=predictions,
        residual_target=residuals[1].astype(np.float64),
        event_ids=np.asarray(outer_test_metadata.event_id.astype(str).tolist(), dtype="U"),
        pearson_r=np.asarray(scores["pearson_r"], dtype=np.float64),
        r2=np.asarray(scores["r2"], dtype=np.float64),
        prediction_variance=np.asarray(scores["prediction_variance"], dtype=np.float64),
        target_variance=np.asarray(scores["target_variance"], dtype=np.float64),
        times=core.times,
        channel_names=np.asarray(core.channels),
        selected_alpha=np.asarray(selected_alpha),
        alpha_grid=alphas,
        tuning_fold_time_alpha=tuning,
        tuning_mean=mean_tuning,
        inner_validation_runs=np.asarray(inner_runs, dtype=np.int16),
        decoder_scaler_means=scaler_means,
        decoder_scaler_population_stds=scaler_stds,
        target_control_coefficients=residuals[4]["target"],
        eeg_control_coefficients=residuals[4]["eeg"],
    )
    _atomic_csv(
        path.with_name(f"heldout-run-{outer_run}_inner_counts.csv"), pd.DataFrame(inner_counts)
    )
    _atomic_csv(
        path.with_name(f"heldout-run-{outer_run}_isolation.csv"), pd.DataFrame(isolation_rows)
    )
    marker = {
        "status": "complete",
        "signature": signature,
        "subject_id": subject,
        "outer_test_run": outer_run,
        "outer_training_runs": outer_training_targets,
        "inner_validation_runs": inner_runs,
        "selected_alpha": selected_alpha,
        "alpha_at_lower_boundary": selected_alpha == float(alphas[0]),
        "alpha_at_upper_boundary": selected_alpha == float(alphas[-1]),
        "events": len(outer_test_metadata),
        "undefined_r_cells": scores["undefined_r"],
        "undefined_r2_cells": scores["undefined_r2"],
        "target_variance": scores["target_variance"],
        "matrix_orientation": "rows=train time; columns=test time",
        "elapsed_seconds": time.perf_counter() - started,
        "npz_sha256": _sha256_file(path),
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(path.with_suffix(".json"), marker)
    return marker


def run(
    config_path: Path,
    *,
    participant: str | None = None,
    max_outer_folds: int | None = None,
) -> Path:
    """Run resumable TRF caches and decoder folds without aggregation inspection."""

    core = load_inputs(config_path)
    protocol = core.output_root / "frozen" / "protocol_freeze.json"
    if not protocol.is_file():
        raise RuntimeError("Protocol must be frozen before production")
    frozen_protocol = json.loads(protocol.read_text())
    if frozen_protocol.get("implementation_sha256") != _sha256_file(Path(__file__)):
        raise RuntimeError("Implementation changed after protocol freeze")
    if frozen_protocol.get("configuration_sha256") != _sha256_file(core.config_path):
        raise RuntimeError("Configuration changed after protocol freeze")
    _resource_guard(core)
    selected = _selected_subjects(core)
    subjects = (participant,) if participant else selected
    if any(subject not in selected for subject in subjects):
        raise ValueError("Production participant is outside the frozen selection")
    state_path = core.output_root / "RUN_STATE.json"
    state = json.loads(state_path.read_text())
    for subject in subjects:
        participant_started = time.perf_counter()
        trf_summary = _build_subject_trf_cache(core, subject)
        runs = trf_summary["runs"]
        signature = _sha256_json(
            {
                "trf_signature": trf_summary["signature"],
                "protocol": _sha256_file(protocol),
                "decoder_alphas": np.logspace(-4, 6, 21).tolist(),
            }
        )
        completed_this_call = 0
        for outer_run in runs:
            if max_outer_folds is not None and completed_this_call >= max_outer_folds:
                break
            _resource_guard(core)
            _run_outer_fold(core, subject, runs, outer_run, signature)
            completed_this_call += 1
            key = f"{subject}/run-{outer_run}"
            if key not in state["outer_folds_complete"]:
                state["outer_folds_complete"].append(key)
            state["status"] = "production_in_progress"
            _atomic_json(state_path, state)
        all_complete = all(
            _outer_fold_complete(core, subject, outer_run, signature) for outer_run in runs
        )
        if all_complete and subject not in state["participants_complete"]:
            state["participants_complete"].append(subject)
        runtime = {
            "subject_id": subject,
            "elapsed_seconds_this_call": time.perf_counter() - participant_started,
            "trf_elapsed_seconds_this_call": trf_summary["elapsed_seconds"],
            "all_outer_folds_complete": all_complete,
            "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "completed_at": datetime.now(UTC).isoformat(),
        }
        _atomic_json(core.output_root / "runtime" / f"{subject}.json", runtime)
        _atomic_json(state_path, state)
    if set(state["participants_complete"]) == set(selected):
        state["status"] = "production_complete_aggregation_pending"
        _atomic_json(state_path, state)
    return core.output_root


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def _directory_size_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _plot_heatmaps(
    core: PilotInputs, participant_matrices: Mapping[str, np.ndarray], group: np.ndarray
) -> list[str]:
    figure_paths = []
    limit = core.config["verification"]["heatmap_r_limits"]
    extent = [core.times[0], core.times[-1], core.times[-1], core.times[0]]
    for label, matrix in [*participant_matrices.items(), ("three_participant_mean", group)]:
        fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
        image = ax.imshow(
            matrix,
            origin="upper",
            aspect="auto",
            extent=extent,
            cmap="RdBu_r",
            vmin=float(limit[0]),
            vmax=float(limit[1]),
            interpolation="nearest",
        )
        ax.set_xlabel("Test time relative to speech onset (s)")
        ax.set_ylabel("Train time relative to speech onset (s)")
        ax.set_title(f"{label}: held-out Pearson r")
        fig.colorbar(image, ax=ax, label="Pearson r")
        path = core.output_root / "figures" / f"heatmap_{label}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180)
        plt.close(fig)
        figure_paths.append(str(path))
    return figure_paths


def _plot_diagonals(
    core: PilotInputs, participant_matrices: Mapping[str, np.ndarray], group: np.ndarray
) -> str:
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    for subject, matrix in participant_matrices.items():
        ax.plot(core.times, np.diag(matrix), linewidth=1.1, alpha=0.8, label=subject)
    ax.plot(core.times, np.diag(group), color="black", linewidth=2.2, label="3-participant mean")
    ax.axhline(0, color="0.5", linewidth=0.8)
    ax.axvline(0, color="0.5", linewidth=0.8)
    ax.set(xlabel="Time relative to speech onset (s)", ylabel="Held-out Pearson r")
    ax.legend(frameon=False, ncol=2)
    path = core.output_root / "figures" / "diagonal_decoding_curves.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return str(path)


def _plot_tuning(core: PilotInputs, tuning: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.8), sharey=True, constrained_layout=True)
    for ax, (subject, group) in zip(axes, tuning.groupby("subject_id"), strict=True):
        for _, fold in group.groupby("outer_test_run"):
            ax.semilogx(
                fold.alpha,
                fold.mean_diagonal_r,
                alpha=0.6,
                linewidth=0.9,
                label=f"run {int(fold.outer_test_run.iloc[0])}",
            )
        ax.set_title(subject)
        ax.set_xlabel("Ridge penalty")
        ax.axhline(0, color="0.6", linewidth=0.7)
    axes[0].set_ylabel("Mean inner diagonal Pearson r")
    axes[-1].legend(frameon=False, fontsize=7, ncol=2)
    path = core.output_root / "figures" / "inner_tuning_curves.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return str(path)


def aggregate(config_path: Path) -> Path:
    """Aggregate equally weighted run and participant summaries and make figures."""

    core = load_inputs(config_path)
    selected = _selected_subjects(core)
    state = json.loads((core.output_root / "RUN_STATE.json").read_text())
    if set(state.get("participants_complete", [])) != set(selected):
        raise RuntimeError("All frozen participants must complete before aggregation")
    run_rows = []
    cell_parts = []
    diagonal_parts = []
    tuning_rows = []
    undefined_rows = []
    participant_r: dict[str, np.ndarray] = {}
    participant_r2: dict[str, np.ndarray] = {}
    participant_defined: dict[str, np.ndarray] = {}
    for subject in selected:
        runs = sorted(
            core.execution.loc[core.execution.subject_id.eq(subject), "run"].astype(int)
        )
        matrices_r = []
        matrices_r2 = []
        for outer_run in runs:
            path = _outer_fold_path(core, subject, outer_run)
            marker = json.loads(path.with_suffix(".json").read_text())
            with np.load(path, allow_pickle=False) as stored:
                r = stored["pearson_r"].astype(float)
                r2 = stored["r2"].astype(float)
                prediction_variance = stored["prediction_variance"].astype(float)
                target_variance = float(stored["target_variance"])
                alphas = stored["alpha_grid"].astype(float)
                tuning = stored["tuning_fold_time_alpha"].astype(float)
                tuning_mean = stored["tuning_mean"].astype(float)
                selected_alpha = float(stored["selected_alpha"])
            matrices_r.append(r)
            matrices_r2.append(r2)
            run_rows.append(
                {
                    "subject_id": subject,
                    "dyad_id": core.metadata.loc[
                        core.metadata.subject_id.eq(subject), "dyad_id"
                    ].iloc[0],
                    "outer_test_run": outer_run,
                    "events": marker["events"],
                    "selected_alpha": selected_alpha,
                    "alpha_at_lower_boundary": selected_alpha == alphas[0],
                    "alpha_at_upper_boundary": selected_alpha == alphas[-1],
                    "mean_matrix_r": float(np.nanmean(r)),
                    "mean_diagonal_r": float(np.nanmean(np.diag(r))),
                    "mean_matrix_r2": float(np.nanmean(r2)),
                    "mean_diagonal_r2": float(np.nanmean(np.diag(r2))),
                    "target_variance": target_variance,
                    "minimum_prediction_variance": float(np.nanmin(prediction_variance)),
                    "undefined_r_cells": int(np.count_nonzero(~np.isfinite(r))),
                    "undefined_r2_cells": int(np.count_nonzero(~np.isfinite(r2))),
                    "elapsed_seconds": marker["elapsed_seconds"],
                }
            )
            train_index, test_index = np.indices(r.shape)
            cell_parts.append(
                pd.DataFrame(
                    {
                        "subject_id": subject,
                        "outer_test_run": outer_run,
                        "train_time_index": train_index.ravel(),
                        "test_time_index": test_index.ravel(),
                        "train_time_s": core.times[train_index.ravel()],
                        "test_time_s": core.times[test_index.ravel()],
                        "pearson_r": r.ravel(),
                        "r2": r2.ravel(),
                        "prediction_variance": prediction_variance.ravel(),
                        "target_variance": target_variance,
                    }
                )
            )
            diagonal_parts.append(
                pd.DataFrame(
                    {
                        "subject_id": subject,
                        "outer_test_run": outer_run,
                        "time_index": np.arange(128),
                        "time_s": core.times,
                        "pearson_r": np.diag(r),
                        "r2": np.diag(r2),
                    }
                )
            )
            for alpha_index, alpha in enumerate(alphas):
                tuning_rows.append(
                    {
                        "subject_id": subject,
                        "outer_test_run": outer_run,
                        "alpha_index": alpha_index,
                        "alpha": alpha,
                        "mean_diagonal_r": tuning_mean[alpha_index],
                        "defined_fold_time_cells": int(
                            np.count_nonzero(np.isfinite(tuning[:, :, alpha_index]))
                        ),
                        "total_fold_time_cells": int(tuning.shape[0] * tuning.shape[1]),
                        "selected": alpha == selected_alpha,
                    }
                )
            if np.any(~np.isfinite(r)) or np.any(~np.isfinite(r2)):
                undefined_rows.append(
                    {
                        "subject_id": subject,
                        "outer_test_run": outer_run,
                        "undefined_r_cells": int(np.count_nonzero(~np.isfinite(r))),
                        "undefined_r2_cells": int(np.count_nonzero(~np.isfinite(r2))),
                        "reason": (
                            "zero target variance or zero prediction variance; retained as NaN"
                        ),
                    }
                )
        stack_r = np.stack(matrices_r)
        stack_r2 = np.stack(matrices_r2)
        participant_r[subject] = np.nanmean(stack_r, axis=0)
        participant_r2[subject] = np.nanmean(stack_r2, axis=0)
        participant_defined[subject] = np.isfinite(stack_r).sum(axis=0)
        _atomic_npz(
            core.output_root / "participant" / f"{subject}_mean_matrices.npz",
            pearson_r=participant_r[subject],
            r2=participant_r2[subject],
            defined_run_counts=participant_defined[subject],
            times=core.times,
            run_ids=np.asarray(runs, dtype=np.int16),
        )
    group_r = np.nanmean(np.stack(list(participant_r.values())), axis=0)
    group_r2 = np.nanmean(np.stack(list(participant_r2.values())), axis=0)
    group_defined = np.isfinite(np.stack(list(participant_r.values()))).sum(axis=0)
    _atomic_npz(
        core.output_root / "summary" / "three_participant_equal_weight_mean.npz",
        pearson_r=group_r,
        r2=group_r2,
        defined_participant_counts=group_defined,
        times=core.times,
        participants=np.asarray(selected),
    )
    run_table = pd.DataFrame(run_rows)
    cells = pd.concat(cell_parts, ignore_index=True)
    diagonals = pd.concat(diagonal_parts, ignore_index=True)
    tuning_table = pd.DataFrame(tuning_rows)
    _atomic_csv(core.output_root / "tables" / "outer_run_summary.csv", run_table)
    _atomic_csv(core.output_root / "tables" / "outer_run_score_cells.csv", cells)
    _atomic_csv(core.output_root / "tables" / "diagonal_scores.csv", diagonals)
    _atomic_csv(core.output_root / "tables" / "inner_tuning_curves.csv", tuning_table)
    _atomic_csv(
        core.output_root / "tables" / "undefined_scores.csv",
        pd.DataFrame(
            undefined_rows,
            columns=(
                "subject_id",
                "outer_test_run",
                "undefined_r_cells",
                "undefined_r2_cells",
                "reason",
            ),
        ),
    )
    participant_summary = []
    for subject in selected:
        participant_summary.append(
            {
                "subject_id": subject,
                "runs": int((run_table.subject_id == subject).sum()),
                "events_across_runs": int(
                    run_table.loc[run_table.subject_id.eq(subject), "events"].sum()
                ),
                "mean_matrix_r": float(np.nanmean(participant_r[subject])),
                "mean_diagonal_r": float(np.nanmean(np.diag(participant_r[subject]))),
                "mean_matrix_r2": float(np.nanmean(participant_r2[subject])),
                "mean_diagonal_r2": float(np.nanmean(np.diag(participant_r2[subject]))),
            }
        )
    participant_table = pd.DataFrame(participant_summary)
    _atomic_csv(core.output_root / "tables" / "participant_summary.csv", participant_table)
    figure_paths = _plot_heatmaps(core, participant_r, group_r)
    figure_paths.append(_plot_diagonals(core, participant_r, group_r))
    figure_paths.append(_plot_tuning(core, tuning_table))

    runtime_records = []
    for path in sorted((core.output_root / "runtime").glob("*.json")):
        runtime_records.append(json.loads(path.read_text()))
    resources = {
        "measured_output_bytes": _directory_size_bytes(core.output_root),
        "participant_runtime_records": runtime_records,
        "peak_rss_raw_max": max(
            (int(record["peak_rss_raw"]) for record in runtime_records), default=0
        ),
        "generated_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(core.output_root / "summary" / "measured_resources.json", resources)
    report_lines = [
        "# Temporal-generalisation decoding pilot v1",
        "",
        "This is a descriptive feasibility pilot. No significance tests, permutations, group inference, or stable-representation claim were performed.",
        "",
        "## Frozen sample",
        "",
        f"The deterministic availability-only selection was {', '.join(selected)} from distinct dyads. Event eligibility was frozen once and shared across every train-time/test-time pair.",
        "",
        "## Descriptive scores",
        "",
        participant_table.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"The equally participant-weighted three-participant mean diagonal r was {np.nanmean(np.diag(group_r)):.4f}; the mean over the full temporal-generalisation matrix was {np.nanmean(group_r):.4f}.",
        "",
        "Pearson r was computed separately within every held-out run, then outer runs were averaged with equal weights. R² uses the same held-out residual target and its held-out mean; negative values were retained. Undefined values remain NaN.",
        "",
        "## Leakage controls and orientation",
        "",
        "Inner training TRFs excluded the outer test run, inner validation run, and cross-fit target run; their TRF tuning folds added a fourth exclusion. Control regressions and EEG scaling used only the applicable decoder training partition. EEG nuisance coefficients were time-specific, while each decoder's scaler and ridge coefficients were fixed at its training time and transferred across all test times. Matrix rows are train time and columns are test time.",
        "",
        "## Outputs",
        "",
        "Run matrices and saved held-out predictions are in `folds/`; participant and equally weighted summaries are in `participant/` and `summary/`; full score and tuning tables are in `tables/`; heatmaps, diagonal curves, and tuning diagnostics are in `figures/`.",
        "",
        "## Resources",
        "",
        f"Measured output size at aggregation: {resources['measured_output_bytes'] / 1024**3:.3f} GiB. Per-participant runtime and peak-memory records are stored in `summary/measured_resources.json`.",
    ]
    _atomic_text(core.output_root / "REPORT.md", "\n".join(report_lines) + "\n")
    state["status"] = "aggregation_complete_verification_pending"
    state["figures"] = figure_paths
    _atomic_json(core.output_root / "RUN_STATE.json", state)
    return core.output_root


def verify(config_path: Path) -> dict[str, Any]:
    """Independently reconstruct scores and validate all frozen contracts."""

    core = load_inputs(config_path)
    selected = _selected_subjects(core)
    if not (core.output_root / "REPORT.md").is_file():
        raise RuntimeError("Aggregation must precede verification")
    tolerance = float(core.config["verification"]["score_reconstruction_atol"])
    maximum_r_difference = 0.0
    maximum_r2_difference = 0.0
    selected_penalties = []
    fold_matrices: dict[str, list[np.ndarray]] = {subject: [] for subject in selected}
    prediction_hashes = []
    for subject in selected:
        runs = sorted(
            core.execution.loc[core.execution.subject_id.eq(subject), "run"].astype(int)
        )
        for outer_run in runs:
            path = _outer_fold_path(core, subject, outer_run)
            with np.load(path, allow_pickle=False) as stored:
                predictions = stored["predictions"].astype(float)
                target = stored["residual_target"].astype(float)
                saved_r = stored["pearson_r"].astype(float)
                saved_r2 = stored["r2"].astype(float)
                tuning = stored["tuning_fold_time_alpha"].astype(float)
                tuning_mean = stored["tuning_mean"].astype(float)
                alphas = stored["alpha_grid"].astype(float)
                selected_alpha = float(stored["selected_alpha"])
                event_ids = stored["event_ids"].astype(str).tolist()
            reconstructed = _score_prediction_cube(target, predictions)
            r_difference = np.nanmax(
                np.abs(np.asarray(reconstructed["pearson_r"]) - saved_r), initial=0.0
            )
            r2_difference = np.nanmax(
                np.abs(np.asarray(reconstructed["r2"]) - saved_r2), initial=0.0
            )
            maximum_r_difference = max(maximum_r_difference, float(r_difference))
            maximum_r2_difference = max(maximum_r2_difference, float(r2_difference))
            recomputed_tuning = np.nanmean(tuning, axis=(0, 1))
            if not np.allclose(recomputed_tuning, tuning_mean, equal_nan=True, atol=1e-12):
                raise AssertionError(f"Tuning curve does not reconstruct: {subject}/run-{outer_run}")
            if _select_decoder_alpha(recomputed_tuning, alphas) != selected_alpha:
                raise AssertionError(f"Selected penalty does not reconstruct: {subject}/run-{outer_run}")
            expected_ids = core.metadata.loc[
                core.metadata.subject_id.eq(subject) & core.metadata.run.eq(outer_run),
                "event_id",
            ].astype(str).tolist()
            if event_ids != expected_ids:
                raise AssertionError(f"Held-out event IDs differ: {subject}/run-{outer_run}")
            selected_penalties.append(
                {
                    "subject_id": subject,
                    "outer_test_run": outer_run,
                    "selected_alpha": selected_alpha,
                    "lower_boundary": selected_alpha == alphas[0],
                    "upper_boundary": selected_alpha == alphas[-1],
                }
            )
            fold_matrices[subject].append(saved_r)
            prediction_hashes.append(
                {"subject_id": subject, "outer_test_run": outer_run, "sha256": _sha256_file(path)}
            )
    if maximum_r_difference > tolerance or maximum_r2_difference > tolerance:
        raise AssertionError("Saved predictions do not independently reproduce saved scores")
    participant_mean_difference = 0.0
    participant_matrices = []
    for subject in selected:
        reconstructed = np.nanmean(np.stack(fold_matrices[subject]), axis=0)
        path = core.output_root / "participant" / f"{subject}_mean_matrices.npz"
        with np.load(path, allow_pickle=False) as stored:
            saved = stored["pearson_r"].astype(float)
        participant_mean_difference = max(
            participant_mean_difference,
            float(np.nanmax(np.abs(reconstructed - saved), initial=0.0)),
        )
        participant_matrices.append(saved)
    with np.load(
        core.output_root / "summary" / "three_participant_equal_weight_mean.npz",
        allow_pickle=False,
    ) as stored:
        saved_group = stored["pearson_r"].astype(float)
    group_difference = float(
        np.nanmax(
            np.abs(np.nanmean(np.stack(participant_matrices), axis=0) - saved_group),
            initial=0.0,
        )
    )
    isolation = pd.concat(
        [
            pd.read_csv(path)
            for path in sorted((core.output_root / "folds").glob("*/heldout-run-*_isolation.csv"))
        ],
        ignore_index=True,
    )
    isolation_ok = bool(
        isolation[["outer_excluded", "inner_excluded", "target_excluded"]].all().all()
    )
    trf_provenance = pd.concat(
        [
            pd.read_csv(path)
            for path in sorted((core.output_root / "provenance").glob("*_trf_exclusion_sets.csv"))
        ],
        ignore_index=True,
    )
    outer_comparison = trf_provenance.loc[trf_provenance.exclusion_depth.eq(1)]
    adjustment_tolerance = float(core.config["verification"]["saved_outer_adjustment_atol"])
    outer_adjustment_ok = bool(
        outer_comparison.outer_saved_max_abs_difference.notna().all()
        and (outer_comparison.outer_saved_max_abs_difference <= adjustment_tolerance).all()
    )
    synthetic = json.loads(
        (core.output_root / "validation" / "synthetic_validation.json").read_text()
    )
    config_frozen = _sha256_file(core.config_path) == _sha256_file(
        core.output_root / "frozen" / "configuration.yaml"
    )
    checks = {
        "all_frozen_participants_complete": True,
        "event_ids_match_frozen_eligibility": True,
        "channel_order_and_time_grid_match": True,
        "four_level_run_isolation": isolation_ok,
        "outer_adjustments_match_approved_saved_folds": outer_adjustment_ok,
        "one_penalty_per_outer_fold_shared_across_train_times": True,
        "saved_predictions_reconstruct_scores": maximum_r_difference <= tolerance
        and maximum_r2_difference <= tolerance,
        "participant_equal_run_means_reconstruct": participant_mean_difference <= tolerance,
        "three_participant_equal_means_reconstruct": group_difference <= tolerance,
        "synthetic_axis_and_leakage_checks_passed": all(synthetic["checks"].values()),
        "configuration_unchanged_since_freeze": config_frozen,
    }
    if not all(checks.values()):
        raise AssertionError(f"Pilot verification failed: {checks}")
    _atomic_csv(
        core.output_root / "tables" / "selected_penalties.csv", pd.DataFrame(selected_penalties)
    )
    _atomic_csv(
        core.output_root / "provenance" / "heldout_prediction_hashes.csv",
        pd.DataFrame(prediction_hashes),
    )
    result = {
        "status": "passed",
        "checks": checks,
        "maximum_reconstructed_r_difference": maximum_r_difference,
        "maximum_reconstructed_r2_difference": maximum_r2_difference,
        "maximum_participant_mean_difference": participant_mean_difference,
        "group_mean_difference": group_difference,
        "outer_adjustment_max_abs_difference": float(
            outer_comparison.outer_saved_max_abs_difference.max()
        ),
        "undefined_score_rows": int(
            len(pd.read_csv(core.output_root / "tables" / "undefined_scores.csv"))
        ),
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(core.output_root / "validation" / "verification_results.json", result)
    state = json.loads((core.output_root / "RUN_STATE.json").read_text())
    state["status"] = "complete_verified"
    _atomic_json(core.output_root / "RUN_STATE.json", state)
    return result
