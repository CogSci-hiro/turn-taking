"""Run-held-out binary duration/latency decoding on nested TRF-adjusted voltage.

The binary targets and decoder are inherited verbatim from the controlled
historical replication.  Only the decoder folds and the group null change.
Nested run-exclusion TRF tuning products are immutable inputs; this module
reconstructs their omitted full-epoch coefficients, proves parity on the saved
128-sample window, and then applies the historical epoch transform.
"""

from __future__ import annotations

from turntaking.release.contract import site_selection

import hashlib
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC

from . import original_decoding_trf_replication as historical
from .decoding_svm_convergence import (
    SOURCE_SOLVER_ENV, SolverPolicy, empty_diagnostics, solver_identity, verify_new_fits,
)


TARGETS = ("duration", "latency")
N_TIMES = 128
ALGORITHM = "run_heldout_historical_svm_joint_dyad_shift_v1"


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in {path}")
    return value


def _repository() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (_repository() / path).resolve()


def _root(config: Mapping[str, Any]) -> Path:
    return _resolve(config["paths"]["output_root"])


def _activate_source_solver(config: dict[str, Any]) -> None:
    root = _root(config)
    marker = root / "SVM_POLICY.json"
    if os.environ.get(SOURCE_SOLVER_ENV) != "1" and not marker.is_file():
        return
    solver = SolverPolicy()
    identity = solver_identity(solver) | {"software": _software()}
    if marker.is_file():
        if _json_hash(json.loads(marker.read_text(encoding="utf-8"))) != _json_hash(identity):
            raise ValueError(f"Different source solver policy is already recorded at {marker}")
    elif any((root / "checkpoints").glob("observed/sub-*/*/*.npz")) or any((root / "checkpoints").glob("null/sub-*/*/*.npz")):
        raise ValueError(f"Historical checkpoints at {root} require the convergence audit and separate recovery target")
    else:
        _atomic_json(marker, identity)
    config["_solver_policy"] = solver


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(_repository()), *args], text=True).strip()


def _software() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
    }


def _source_files(config: Mapping[str, Any]) -> tuple[Path, Path, Path]:
    manifest_path = Path(config["paths"]["cohort_manifest"])
    if _sha256(manifest_path) != config["paths"]["expected_sha256"]["cohort_manifest"]:
        raise ValueError("Cohort manifest hash mismatch")
    manifest = _load_yaml(manifest_path)
    epochs = Path(manifest["paths"]["paired_epochs_h5"])
    metadata = Path(manifest["paths"]["paired_event_metadata_csv"])
    for key, path in (("paired_epochs_h5", epochs), ("paired_event_metadata_csv", metadata)):
        expected = config["paths"]["expected_sha256"][key]
        if _sha256(path) != expected:
            raise ValueError(f"Input hash mismatch for {path}")
    return manifest_path, epochs, metadata


@lru_cache(maxsize=2)
def _read_metadata_cached(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _replication_root(config: Mapping[str, Any]) -> Path:
    return _resolve(config["paths"]["replication_output"])


def _nested_root(config: Mapping[str, Any], subject: str) -> Path:
    key = "nested_pilot_root" if subject in site_selection("duration_latency_pilot_participants") else "nested_full_root"
    return Path(config["paths"][key])


def _exclusion_label(excluded: Iterable[int]) -> str:
    return "_".join(f"{int(run):02d}" for run in sorted(excluded))


def _nested_directory(config: Mapping[str, Any], subject: str, excluded: Iterable[int]) -> Path:
    return _nested_root(config, subject) / "checkpoints" / "trf" / subject / f"exclude-{_exclusion_label(excluded)}"


def _admissible_offsets(n: int) -> np.ndarray:
    if n < 2:
        raise ValueError("A circular-shift sequence needs at least two events")
    minimum = max(1, int(math.ceil(0.05 * n)))
    offsets = np.arange(1, n, dtype=np.int16)
    distance = np.minimum(offsets, n - offsets)
    keep = offsets[distance >= minimum]
    if not len(keep):
        raise ValueError(f"No admissible circular offsets for n={n}")
    return keep


def freeze(config_path: Path, config: Mapping[str, Any]) -> Path:
    root = _root(config)
    frozen = root / "frozen"
    summary_path = frozen / "specification.json"
    if summary_path.is_file():
        return summary_path
    _, _, authoritative_metadata = _source_files(config)
    source = _replication_root(config) / "frozen"
    assignments_path = source / "target_assignments.csv"
    matched_path = source / "matched_event_metadata.csv"
    replication_audit = source / "audit_and_freeze.json"
    for path in (assignments_path, matched_path, replication_audit):
        if not path.is_file():
            raise FileNotFoundError(path)
    assignments = pd.read_csv(assignments_path)
    metadata = pd.read_csv(matched_path)
    authoritative = pd.read_csv(authoritative_metadata)
    if metadata.event_id.astype(str).duplicated().any():
        raise ValueError("Matched metadata event IDs are not unique")
    if set(metadata.event_id.astype(str)) - set(authoritative.event_id.astype(str)):
        raise ValueError("Replication metadata contains non-authoritative event IDs")
    events = assignments.merge(
        metadata[["event_id", "subject_id", "partner_subject_id", "dyad_id", "run", "self_onset_s", "interface_event_sample_index"]],
        on=["event_id", "subject_id"], how="left", validate="many_to_one",
    )
    if events[["run", "dyad_id", "interface_event_sample_index"]].isna().any().any():
        raise ValueError("Assignment/metadata alignment is incomplete")
    events["run"] = events.run.astype(int)
    events = events.sort_values(["target", "subject_id", "run", "self_onset_s", "event_id"]).reset_index(drop=True)
    fold_rows: list[dict[str, Any]] = []
    eligibility_rows: list[dict[str, Any]] = []
    eligible_subjects: dict[str, list[str]] = {}
    for target in TARGETS:
        local_target = events.loc[events.target.eq(target)]
        target_eligible = []
        for subject, subject_events in local_target.groupby("subject_id", sort=True):
            valid_runs = 0
            training_ok = True
            for run, test in subject_events.groupby("run", sort=True):
                train = subject_events.loc[subject_events.run.ne(run)]
                test_classes = int(test.label.nunique())
                train_classes = int(train.label.nunique())
                scorable = test_classes == 2
                valid_runs += int(scorable)
                training_ok &= train_classes == 2
                eligibility_rows.append({
                    "subject_id": subject, "target": target, "run": int(run),
                    "test_events": len(test), "test_label_0": int(test.label.eq(0).sum()),
                    "test_label_1": int(test.label.eq(1).sum()), "test_classes": test_classes,
                    "training_events": len(train), "training_classes": train_classes,
                    "scorable_auc": scorable,
                    "unscorable_reason": "" if scorable else "heldout_run_has_one_class",
                })
                for row in subject_events.itertuples(index=False):
                    fold_rows.append({
                        "subject_id": subject, "target": target, "outer_run": int(run),
                        "event_id": str(row.event_id), "event_run": int(row.run),
                        "partition": "test" if int(row.run) == int(run) else "train",
                        "label": int(row.label), "scorable_outer_run": scorable,
                    })
            if valid_runs >= 2 and training_ok:
                target_eligible.append(subject)
        eligible_subjects[target] = target_eligible
    common = sorted(set(eligible_subjects["duration"]) & set(eligible_subjects["latency"]))
    if len(common) != 31:
        raise ValueError(f"Frozen eligibility unexpectedly retains {len(common)} participants")
    eligibility = pd.DataFrame(eligibility_rows)
    folds = pd.DataFrame(fold_rows)
    cache_rows = []
    for subject in common:
        runs = sorted(metadata.loc[metadata.subject_id.eq(subject), "run"].astype(int).unique())
        required = [frozenset([run]) for run in runs]
        required.extend(frozenset(pair) for i, run in enumerate(runs) for pair in [(run, other) for other in runs[i + 1 :]])
        for excluded in required:
            directory = _nested_directory(config, subject, excluded)
            marker = directory / "COMPLETE.json"
            tuning = directory / "selected_tuning.npz"
            if not marker.is_file() or not tuning.is_file():
                raise FileNotFoundError(f"Missing nested exclusion cache: {directory}")
            value = json.loads(marker.read_text())
            if value.get("status") != "complete" or sorted(value.get("excluded_runs", [])) != sorted(excluded):
                raise ValueError(f"Invalid nested cache marker: {marker}")
            cache_rows.append({
                "subject_id": subject, "excluded_runs": "|".join(map(str, sorted(excluded))),
                "exclusion_depth": len(excluded), "directory": str(directory),
                "marker_sha256": _sha256(marker), "tuning_sha256": _sha256(tuning),
                "selected_alpha": float(np.load(tuning, allow_pickle=False)["selected_alpha"]),
            })
    frozen.mkdir(parents=True, exist_ok=True)
    shutil.copy2(assignments_path, frozen / "target_assignments.csv")
    shutil.copy2(matched_path, frozen / "matched_event_metadata.csv")
    shutil.copy2(config_path, frozen / "configuration.yaml")
    _atomic_csv(frozen / "fold_eligibility.csv", eligibility)
    _atomic_csv(frozen / "fold_event_manifest.csv", folds)
    _atomic_csv(frozen / "nested_cache_manifest.csv", pd.DataFrame(cache_rows))
    # One uniform fraction per dyad/run/resample is mapped to each target/member's
    # own prospectively enumerated admissible support.
    schedule_rows = []
    row_offsets = []
    rng = np.random.Generator(np.random.PCG64(int(config["null"]["seed"])))
    keys = events[["dyad_id", "run"]].drop_duplicates().sort_values(["dyad_id", "run"]).reset_index(drop=True)
    fractions = rng.random((int(config["null"]["maximum_resamples"]), len(keys)))
    key_index = {(str(row.dyad_id), int(row.run)): i for i, row in keys.iterrows()}
    for (target, subject, dyad, run), local in events.groupby(["target", "subject_id", "dyad_id", "run"], sort=True):
        local = local.sort_values(["self_onset_s", "event_id"])
        support = _admissible_offsets(len(local))
        fraction = fractions[:, key_index[(str(dyad), int(run))]]
        chosen = support[np.minimum((fraction * len(support)).astype(int), len(support) - 1)]
        row_offsets.append(chosen.astype(np.int16))
        schedule_rows.append({
            "target": target, "subject_id": subject, "dyad_id": dyad, "run": int(run),
            "event_count": len(local), "minimum_circular_distance": max(1, int(math.ceil(0.05 * len(local)))),
            "admissible_offset_count": len(support), "admissible_offsets": "|".join(map(str, support.tolist())),
            "ordered_event_ids": "|".join(local.event_id.astype(str)),
        })
    schedule = pd.DataFrame(schedule_rows)
    offsets = np.stack(row_offsets, axis=1)
    _atomic_csv(frozen / "null_schedule_rows.csv", schedule)
    _atomic_npz(
        frozen / "null_schedule.npz", fractions=fractions, offsets=offsets,
        targets=schedule.target.astype(str).to_numpy(dtype="U"),
        subjects=schedule.subject_id.astype(str).to_numpy(dtype="U"),
        dyads=schedule.dyad_id.astype(str).to_numpy(dtype="U"),
        runs=schedule.run.to_numpy(np.int16), event_counts=schedule.event_count.to_numpy(np.int16),
    )
    audit = json.loads(replication_audit.read_text())
    specification = {
        "status": "frozen_before_neural_scores", "version": config["version"],
        "source_commit": "1b712ed5d8f666fd4a4b384babb4299ba9e79128",
        "repository_branch": _git("branch", "--show-current"),
        "configuration_sha256": _sha256(config_path), "software": _software(),
        "authoritative_input_hashes": config["paths"]["expected_sha256"],
        "replication_assignment_sha256": _sha256(assignments_path),
        "replication_metadata_sha256": _sha256(matched_path),
        "replication_freeze_signature": audit["freeze_signature"],
        "participants": len(common), "participant_runs": int(metadata[["subject_id", "run"]].drop_duplicates().shape[0]),
        "duration_events": int(events.target.eq("duration").sum()), "latency_events": int(events.target.eq("latency").sum()),
        "duration_scorable_runs": int(eligibility.query("target == 'duration'").scorable_auc.sum()),
        "latency_scorable_runs": int(eligibility.query("target == 'latency'").scorable_auc.sum()),
        "unscorable_runs": eligibility.loc[~eligibility.scorable_auc].to_dict("records"),
        "eligible_participants": common, "required_nested_caches": len(cache_rows),
        "null_family": "joint one-sided maximum over duration, latency, 128 training times, and 128 testing times",
        "null_offsets": "identity excluded; circular distance is at least max(1, ceil(5% of run events))",
        "frozen_at": datetime.now(UTC).isoformat(),
    }
    specification["freeze_signature"] = _json_hash(specification)
    _atomic_json(summary_path, specification)
    _atomic_json(root / "RUN_STATE.json", {"status": "frozen", "completed_observed_folds": 0, "completed_null_resamples": 0})
    return summary_path


def _coefficient_path(root: Path, subject: str, excluded: Iterable[int]) -> Path:
    return root / "checkpoints" / "preprocessing" / "coefficients" / subject / f"exclude-{_exclusion_label(excluded)}.npz"


def _preprocessing_path(root: Path, subject: str, outer_run: int) -> Path:
    return root / "checkpoints" / "preprocessing" / "folds" / subject / f"outer-run-{outer_run:02d}.npz"


def _observed_path(root: Path, subject: str, target: str, outer_run: int) -> Path:
    return root / "checkpoints" / "observed" / subject / target / f"outer-run-{outer_run:02d}.npz"


def _null_path(root: Path, subject: str, target: str, start: int, stop: int) -> Path:
    return root / "checkpoints" / "null" / subject / target / f"resamples-{start:03d}-{stop - 1:03d}.npz"


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        return {name: stored[name] for name in stored.files}


def _coefficient_signature(config_path: Path, root: Path, subject: str, excluded: frozenset[int], source: Path) -> str:
    frozen = json.loads((root / "frozen" / "specification.json").read_text())
    return _json_hash({
        "algorithm": ALGORITHM, "config": _sha256(config_path), "freeze": frozen["freeze_signature"],
        "subject": subject, "excluded": sorted(excluded),
        "nested_marker": _sha256(source / "COMPLETE.json"), "nested_tuning": _sha256(source / "selected_tuning.npz"),
    })


def _analysis_adjustment(
    run: historical.RunData,
    event_metadata: pd.DataFrame,
    coefficient: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    lags: np.ndarray,
) -> np.ndarray:
    centers = event_metadata.interface_event_sample_index.to_numpy(int)
    endpoints = centers[:, None] + np.arange(-128, 0, dtype=int)[None, :]
    if not run.valid_lag[endpoints].all():
        raise ValueError(f"Analysis samples are not TRF-valid for {run.subject}/run-{run.run}")
    flat = endpoints.reshape(-1)
    cube = np.stack([run.predictors[flat - lag] for lag in lags], axis=1)
    cube = (cube - means[None, None, :]) / stds[None, None, :]
    feature = cube.reshape(len(flat), -1) @ coefficient
    adjusted = run.signal[flat] - feature
    return adjusted.reshape(len(centers), 128, 64).transpose(0, 2, 1)


def _reconstruct_coefficient(
    config_path: Path,
    config: Mapping[str, Any],
    subject: str,
    runs: Sequence[historical.RunData],
    metadata: pd.DataFrame,
    excluded: frozenset[int],
) -> Path:
    root = _root(config)
    source = _nested_directory(config, subject, excluded)
    path = _coefficient_path(root, subject, excluded)
    signature = _coefficient_signature(config_path, root, subject, excluded, source)
    if path.is_file():
        try:
            stored = _load_npz(path)
            if str(stored["signature"]) == signature:
                return path
        except Exception:
            pass
    started = time.perf_counter()
    training = [run for run in runs if run.run not in excluded]
    if len(training) < 2:
        raise ValueError("Nested exclusion leaves fewer than two training runs")
    lags = np.arange(52, dtype=int)
    masks = {run.run: run.valid_lag.copy() for run in training}
    means, stds, constants = historical._scaling(training, masks, lags)
    x_train, y_train = historical._assembled(training, masks, means, stds, lags)
    with np.load(source / "selected_tuning.npz", allow_pickle=False) as selected:
        alpha = float(selected["selected_alpha"])
    coefficient, intercept, x_center, eigenvalues = historical._fit_ridge(x_train, y_train, alpha)
    del x_train, y_train
    maximum_difference = 0.0
    comparisons = 0
    by_run = {run.run: run for run in runs}
    _, _, authoritative_metadata_path = _source_files(config)
    authoritative_metadata = _read_metadata_cached(str(authoritative_metadata_path))
    subject_metadata = authoritative_metadata.loc[authoritative_metadata.subject_id.eq(subject)]
    for target_run in sorted(excluded):
        saved_path = source / f"adjusted_run-{target_run}.npz"
        if not saved_path.is_file():
            raise FileNotFoundError(saved_path)
        saved = _load_npz(saved_path)
        ids = saved["event_ids"].astype(str)
        lookup = subject_metadata.set_index(subject_metadata.event_id.astype(str), drop=False)
        selected_rows = lookup.loc[ids].reset_index(drop=True)
        reconstructed = _analysis_adjustment(by_run[target_run], selected_rows, coefficient, means, stds, lags)
        difference = float(np.max(np.abs(reconstructed - saved["adjusted"].astype(float))))
        maximum_difference = max(maximum_difference, difference)
        comparisons += len(ids)
    tolerance = float(config["verification"]["nested_adjustment_atol"])
    if maximum_difference > tolerance:
        raise ValueError(
            f"Full-epoch coefficient reconstruction failed nested-cache parity: {maximum_difference:.3g} > {tolerance:.3g}"
        )
    _atomic_npz(
        path, signature=np.asarray(signature), subject=np.asarray(subject),
        excluded_runs=np.asarray(sorted(excluded), dtype=np.int16),
        training_runs=np.asarray(sorted(run.run for run in training), dtype=np.int16),
        coefficient=coefficient.astype(np.float64), intercept=intercept.astype(np.float64),
        scaling_mean=means.astype(np.float64), scaling_std=stds.astype(np.float64),
        scaling_constant=constants, lags=lags, alpha=np.asarray(alpha),
        x_center=x_center, eigenvalues=eigenvalues,
        nested_source=np.asarray(str(source)), nested_marker_sha256=np.asarray(_sha256(source / "COMPLETE.json")),
        nested_tuning_sha256=np.asarray(_sha256(source / "selected_tuning.npz")),
        parity_max_abs_difference=np.asarray(maximum_difference), parity_events=np.asarray(comparisons),
        elapsed_seconds=np.asarray(time.perf_counter() - started),
        peak_rss_raw=np.asarray(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
    )
    return path


def _fold_preprocessing_signature(config_path: Path, root: Path, subject: str, outer_run: int) -> str:
    return _json_hash({
        "algorithm": ALGORITHM, "config": _sha256(config_path),
        "freeze": _sha256(root / "frozen" / "specification.json"),
        "subject": subject, "outer_run": int(outer_run), "epoch_transform": "historical_full_174_detrend_baseline_v1",
    })


def _prepare_outer_fold(
    config_path: Path,
    config: Mapping[str, Any],
    subject: str,
    outer_run: int,
    *,
    runs: Sequence[historical.RunData] | None = None,
    metadata: pd.DataFrame | None = None,
    assignments: pd.DataFrame | None = None,
) -> Path:
    root = _root(config)
    path = _preprocessing_path(root, subject, outer_run)
    signature = _fold_preprocessing_signature(config_path, root, subject, outer_run)
    if path.is_file():
        try:
            stored = _load_npz(path)
            if str(stored["signature"]) == signature:
                return path
        except Exception:
            pass
    if metadata is None:
        metadata = pd.read_csv(root / "frozen" / "matched_event_metadata.csv")
    if assignments is None:
        assignments = pd.read_csv(root / "frozen" / "target_assignments.csv")
    subject_metadata = metadata.loc[metadata.subject_id.eq(subject)].copy()
    subject_assignments = assignments.loc[assignments.subject_id.eq(subject)]
    union_ids = sorted(set(subject_assignments.event_id.astype(str)))
    lookup = subject_metadata.set_index(subject_metadata.event_id.astype(str), drop=False)
    selected_metadata = lookup.loc[union_ids].copy()
    run_ids = sorted(subject_metadata.run.astype(int).unique())
    if runs is None:
        runs = [historical._load_run(config, subject, run) for run in run_ids]
    runs = list(runs)
    run_lookup = {run.run: run for run in runs}
    if any(run.channel_names != runs[0].channel_names for run in runs[1:]):
        raise ValueError("Channel order differs across runs")
    transformed = np.empty((len(union_ids), 64, 128), dtype=np.float32)
    exclusion_rows = []
    epoch_times = np.arange(-141, 33, dtype=float) / 64.0
    for event_run in run_ids:
        ids = selected_metadata.loc[selected_metadata.run.eq(event_run), "event_id"].astype(str).tolist()
        if not ids:
            continue
        excluded = frozenset([outer_run]) if event_run == outer_run else frozenset([outer_run, event_run])
        coefficient_path = _reconstruct_coefficient(config_path, config, subject, runs, metadata, excluded)
        trf = _load_npz(coefficient_path)
        full = historical._adjusted_epochs(runs, subject_metadata, ids, trf)
        values = historical._historical_epoch_transform(full, epoch_times).astype(np.float32)
        positions = np.asarray([union_ids.index(event_id) for event_id in ids], dtype=int)
        transformed[positions] = values
        exclusion_rows.append(f"run-{event_run}:exclude-{_exclusion_label(excluded)}")
    if not np.isfinite(transformed).all():
        raise ValueError("Nonfinite fold preprocessing")
    _atomic_npz(
        path, signature=np.asarray(signature), subject=np.asarray(subject), outer_run=np.asarray(outer_run),
        event_ids=np.asarray(union_ids, dtype="U"), adjusted_epochs=transformed,
        channel_names=np.asarray(runs[0].channel_names, dtype="U"),
        times=np.arange(-128, 0, dtype=float) / 64.0,
        representation_exclusions=np.asarray(exclusion_rows, dtype="U"),
    )
    return path


def _decode(
    train_x: np.ndarray,
    train_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    *,
    save_details: bool,
    solver: SolverPolicy | None = None,
) -> dict[str, np.ndarray]:
    if np.unique(train_y).size != 2 or np.unique(test_y).size != 2:
        raise ValueError("AUC decoding requires two classes in train and test")
    scores = np.empty((128, 128), dtype=np.float64)
    decisions = np.empty((len(test_y), 128, 128), dtype=np.float32) if save_details else None
    means = np.empty((128, 64), dtype=np.float64) if save_details else None
    scales = np.empty((128, 64), dtype=np.float64) if save_details else None
    coefficients = np.empty((128, 64), dtype=np.float64) if save_details else None
    intercepts = np.empty(128, dtype=np.float64) if save_details else None
    diagnostics = {
        "fit_iterations": np.empty(N_TIMES, dtype=np.int32),
        "fit_iteration_limits": np.empty(N_TIMES, dtype=np.int32),
        "fit_attempts": np.empty(N_TIMES, dtype=np.uint8),
    } if solver is not None else {}
    for train_time in range(128):
        mean = train_x[:, :, train_time].mean(axis=0)
        scale = train_x[:, :, train_time].std(axis=0)
        scale[scale == 0] = 1.0
        training = (train_x[:, :, train_time] - mean) / scale
        if solver is None:
            model = LinearSVC()
            model.fit(training, train_y)
        else:
            model, limit, attempts = solver.fit(training, train_y)
            diagnostics["fit_iterations"][train_time] = model.n_iter_
            diagnostics["fit_iteration_limits"][train_time] = limit
            diagnostics["fit_attempts"][train_time] = attempts
        cube = (test_x - mean[None, :, None]) / scale[None, :, None]
        decision = np.einsum("ect,c->et", cube, model.coef_[0]) + model.intercept_[0]
        ranks = stats.rankdata(decision, axis=0, method="average")
        positive = test_y == 1
        n_positive = int(positive.sum())
        n_negative = int((~positive).sum())
        scores[train_time] = (
            ranks[positive].sum(axis=0) - n_positive * (n_positive + 1) / 2.0
        ) / (n_positive * n_negative)
        if save_details:
            decisions[:, train_time] = decision.astype(np.float32)
            means[train_time], scales[train_time] = mean, scale
            coefficients[train_time], intercepts[train_time] = model.coef_[0], model.intercept_[0]
    result = {"scores": scores, **diagnostics}
    if save_details:
        result.update(decisions=decisions, scaler_mean=means, scaler_scale=scales, coefficients=coefficients, intercepts=intercepts)
    return result


def _subject_target_rows(root: Path, subject: str, target: str) -> pd.DataFrame:
    assignments = pd.read_csv(root / "frozen" / "target_assignments.csv")
    metadata = pd.read_csv(root / "frozen" / "matched_event_metadata.csv")
    rows = assignments.loc[(assignments.subject_id.eq(subject)) & (assignments.target.eq(target))].copy()
    rows = rows.merge(metadata[["event_id", "subject_id", "run", "self_onset_s"]], on=["event_id", "subject_id"], validate="one_to_one")
    return rows.sort_values(["run", "self_onset_s", "event_id"]).reset_index(drop=True)


def _observed_fold(
    config_path: Path,
    config: Mapping[str, Any],
    subject: str,
    target: str,
    outer_run: int,
    rows: pd.DataFrame,
) -> Path | None:
    root = _root(config)
    eligibility = pd.read_csv(root / "frozen" / "fold_eligibility.csv")
    record = eligibility.loc[
        eligibility.subject_id.eq(subject) & eligibility.target.eq(target) & eligibility.run.eq(outer_run)
    ].iloc[0]
    if not bool(record.scorable_auc):
        return None
    preproc_path = _prepare_outer_fold(config_path, config, subject, outer_run)
    solver = config.get("_solver_policy")
    signature = _json_hash({
        "algorithm": ALGORITHM, "preprocessing": _sha256(preproc_path),
        "target_assignments": _sha256(root / "frozen" / "target_assignments.csv"),
        "target": target,
        **solver_identity(solver),
    })
    path = _observed_path(root, subject, target, outer_run)
    if path.is_file():
        try:
            stored = _load_npz(path)
            if str(stored["signature"]) == signature:
                return path
        except Exception:
            pass
        if solver:
            raise ValueError(f"Deterministic observed checkpoint identity or content differs at {path}")
    preproc = _load_npz(preproc_path)
    lookup = {event_id: index for index, event_id in enumerate(preproc["event_ids"].astype(str))}
    indices = np.asarray([lookup[event_id] for event_id in rows.event_id.astype(str)], dtype=int)
    epochs = preproc["adjusted_epochs"][indices].astype(np.float64)
    labels = rows.label.to_numpy(np.int8)
    test = rows.run.to_numpy(int) == int(outer_run)
    decoded = _decode(epochs[~test], labels[~test], epochs[test], labels[test], save_details=True, solver=solver)
    _atomic_npz(
        path, signature=np.asarray(signature), subject=np.asarray(subject), target=np.asarray(target),
        outer_run=np.asarray(outer_run), train_event_ids=rows.loc[~test, "event_id"].astype(str).to_numpy(dtype="U"),
        train_labels=labels[~test], test_event_ids=rows.loc[test, "event_id"].astype(str).to_numpy(dtype="U"),
        test_labels=labels[test], **decoded,
    )
    return path


def _compile_observed(config: Mapping[str, Any]) -> Path:
    root = _root(config)
    specification = json.loads((root / "frozen" / "specification.json").read_text())
    subjects = specification["eligible_participants"]
    eligibility = pd.read_csv(root / "frozen" / "fold_eligibility.csv")
    arrays: dict[str, Any] = {
        "subjects": np.asarray(subjects, dtype="U"),
        "times": np.arange(-128, 0, dtype=float) / 64.0,
    }
    table_rows = []
    for target in TARGETS:
        participant = []
        for subject in subjects:
            valid_runs = eligibility.loc[
                eligibility.subject_id.eq(subject) & eligibility.target.eq(target) & eligibility.scorable_auc,
                "run",
            ].astype(int).tolist()
            matrices = []
            for run in valid_runs:
                path = _observed_path(root, subject, target, run)
                if not path.is_file():
                    raise FileNotFoundError(path)
                matrices.append(_load_npz(path)["scores"].astype(float))
            subject_matrix = np.mean(matrices, axis=0)
            participant.append(subject_matrix)
            table_rows.append({
                "subject_id": subject, "target": target, "valid_run_count": len(valid_runs),
                "mean_diagonal_auc": float(np.diag(subject_matrix).mean()),
                "mean_full_matrix_auc": float(subject_matrix.mean()),
            })
        participant_array = np.stack(participant)
        arrays[f"{target}_participant_auc"] = participant_array.astype(np.float32)
        arrays[f"{target}_group_auc"] = participant_array.mean(axis=0).astype(np.float32)
    path = root / "observed" / "observed_matrices.npz"
    _atomic_npz(path, **arrays)
    _atomic_csv(root / "tables" / "participant_summaries.csv", pd.DataFrame(table_rows))
    return path


def observed(
    config_path: Path,
    config: Mapping[str, Any],
    *,
    subject_only: str | None = None,
    target_only: str | None = None,
) -> Path:
    root = _root(config)
    if not (root / "frozen" / "specification.json").is_file():
        freeze(config_path, config)
    specification = json.loads((root / "frozen" / "specification.json").read_text())
    subjects = [subject_only] if subject_only else specification["eligible_participants"]
    targets = [target_only] if target_only else list(TARGETS)
    eligibility = pd.read_csv(root / "frozen" / "fold_eligibility.csv")
    completed = 0
    for subject in subjects:
        for target in targets:
            rows = _subject_target_rows(root, subject, target)
            runs = eligibility.loc[
                eligibility.subject_id.eq(subject) & eligibility.target.eq(target), "run"
            ].astype(int).tolist()
            for outer_run in runs:
                if _observed_fold(config_path, config, subject, target, outer_run, rows) is not None:
                    completed += 1
                    print(json.dumps({"observed": f"{subject}/{target}/run-{outer_run}", "completed_this_call": completed}), flush=True)
    planned = int(eligibility.scorable_auc.sum())
    completed_total = len(list((root / "checkpoints" / "observed").glob("sub-*/*/outer-run-*.npz")))
    _atomic_json(root / "RUN_STATE.json", {
        "status": "observed_complete" if completed_total == planned else "observed_running",
        "completed_observed_folds": completed_total, "planned_observed_folds": planned,
        "completed_null_resamples": 0,
    })
    if completed_total == planned:
        return _compile_observed(config)
    return root / "RUN_STATE.json"


def benchmark(config_path: Path, config: Mapping[str, Any]) -> Path:
    root = _root(config)
    if not (root / "frozen" / "specification.json").is_file():
        freeze(config_path, config)
    subject = str(config["resources"]["benchmark_subject"])
    outer_run = int(config["resources"]["benchmark_outer_run"])
    metadata = pd.read_csv(root / "frozen" / "matched_event_metadata.csv")
    assignments = pd.read_csv(root / "frozen" / "target_assignments.csv")
    run_ids = sorted(metadata.loc[metadata.subject_id.eq(subject), "run"].astype(int).unique())
    if outer_run not in run_ids:
        outer_run = run_ids[0]
    runs = [historical._load_run(config, subject, run) for run in run_ids]
    started = time.perf_counter()
    preproc = _prepare_outer_fold(
        config_path, config, subject, outer_run, runs=runs, metadata=metadata, assignments=assignments
    )
    preprocessing_seconds = time.perf_counter() - started
    decoding_seconds = 0.0
    null_seconds = 0.0
    scored_targets = 0
    for target in TARGETS:
        rows = _subject_target_rows(root, subject, target)
        if rows.loc[rows.run.eq(outer_run), "label"].nunique() != 2:
            continue
        before = time.perf_counter()
        _observed_fold(config_path, config, subject, target, outer_run, rows)
        decoding_seconds += time.perf_counter() - before
        # Benchmark two complete classifier refits with deterministic nonidentity
        # run-wise shifts.  No benchmark result contributes to production nulls.
        data = _load_npz(preproc)
        lookup = {event_id: i for i, event_id in enumerate(data["event_ids"].astype(str))}
        indices = np.asarray([lookup[x] for x in rows.event_id.astype(str)], int)
        epochs = data["adjusted_epochs"][indices].astype(float)
        test = rows.run.to_numpy(int) == outer_run
        before = time.perf_counter()
        for shift in (2, 3):
            labels = rows.label.to_numpy(np.int8).copy()
            for _, local_index in rows.groupby("run", sort=True).groups.items():
                index = np.asarray(list(local_index), int)
                labels[index] = np.roll(labels[index], shift % len(index))
            _decode(epochs[~test], labels[~test], epochs[test], labels[test], save_details=False, solver=config.get("_solver_policy"))
        null_seconds += time.perf_counter() - before
        scored_targets += 1
    per_fit = null_seconds / max(1, 2 * scored_targets)
    eligibility = pd.read_csv(root / "frozen" / "fold_eligibility.csv")
    planned_folds = int(eligibility.scorable_auc.sum())
    coefficient_files = len(pd.read_csv(root / "frozen" / "nested_cache_manifest.csv"))
    projected_preproc = preprocessing_seconds / len(run_ids) * coefficient_files
    projected_observed = per_fit * planned_folds
    projected_null = per_fit * planned_folds * int(config["null"]["maximum_resamples"])
    result = {
        "subject": subject, "outer_run": outer_run, "run_count": len(run_ids),
        "preprocessing_seconds_for_outer_fold": preprocessing_seconds,
        "observed_seconds_for_targets": decoding_seconds,
        "null_seconds_for_two_resamples_per_scorable_target": null_seconds,
        "estimated_seconds_per_classifier_fold": per_fit,
        "planned_preprocessing_exclusion_sets": coefficient_files,
        "planned_observed_scorable_folds": planned_folds,
        "planned_null_classifier_folds": planned_folds * int(config["null"]["maximum_resamples"]),
        "projected_preprocessing_hours": projected_preproc / 3600,
        "projected_observed_hours": projected_observed / 3600,
        "projected_null_hours": projected_null / 3600,
        "projected_total_hours": (projected_preproc + projected_observed + projected_null) / 3600,
        "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "free_disk_gib": shutil.disk_usage(root).free / 1024**3,
        "preprocessing_checkpoint": str(preproc), "preprocessing_checkpoint_bytes": preproc.stat().st_size,
        "measured_at": datetime.now(UTC).isoformat(),
    }
    path = root / "benchmark" / "benchmark.json"
    _atomic_json(path, result)
    return path


def _shifted_label_batch(root: Path, subject: str, target: str, start: int, stop: int, rows: pd.DataFrame) -> np.ndarray:
    schedule_rows = pd.read_csv(root / "frozen" / "null_schedule_rows.csv")
    schedule = _load_npz(root / "frozen" / "null_schedule.npz")
    output = np.empty((stop - start, len(rows)), dtype=np.int8)
    event_lookup = {event_id: index for index, event_id in enumerate(rows.event_id.astype(str))}
    for local_resample, resample in enumerate(range(start, stop)):
        labels = rows.label.to_numpy(np.int8).copy()
        selected = schedule_rows.loc[schedule_rows.subject_id.eq(subject) & schedule_rows.target.eq(target)]
        for schedule_index, record in selected.iterrows():
            event_ids = str(record.ordered_event_ids).split("|")
            indices = np.asarray([event_lookup[event_id] for event_id in event_ids], dtype=int)
            offset = int(schedule["offsets"][resample, schedule_index])
            labels[indices] = np.roll(labels[indices], offset)
        output[local_resample] = labels
    return output


def _participant_null_batch(
    config_path: Path,
    config: Mapping[str, Any],
    subject: str,
    target: str,
    start: int,
    stop: int,
) -> Path:
    root = _root(config)
    path = _null_path(root, subject, target, start, stop)
    solver = config.get("_solver_policy")
    signature = _json_hash({
        "algorithm": ALGORITHM, "freeze": _sha256(root / "frozen" / "specification.json"),
        "schedule": _sha256(root / "frozen" / "null_schedule.npz"),
        "subject": subject, "target": target, "start": start, "stop": stop,
        **solver_identity(solver),
    })
    if path.is_file():
        try:
            stored = _load_npz(path)
            if str(stored["signature"]) == signature:
                return path
        except Exception:
            pass
        if solver:
            raise ValueError(f"Deterministic null checkpoint identity or content differs at {path}")
    rows = _subject_target_rows(root, subject, target)
    labels = _shifted_label_batch(root, subject, target, start, stop, rows)
    eligibility = pd.read_csv(root / "frozen" / "fold_eligibility.csv")
    valid_runs = eligibility.loc[
        eligibility.subject_id.eq(subject) & eligibility.target.eq(target) & eligibility.scorable_auc, "run"
    ].astype(int).tolist()
    sums = np.zeros((stop - start, 128, 128), dtype=np.float64)
    started = time.perf_counter()
    diagnostics = empty_diagnostics((len(valid_runs), stop - start, N_TIMES), solver)
    for run_index, outer_run in enumerate(valid_runs):
        preproc = _load_npz(_prepare_outer_fold(config_path, config, subject, outer_run))
        lookup = {event_id: i for i, event_id in enumerate(preproc["event_ids"].astype(str))}
        indices = np.asarray([lookup[event_id] for event_id in rows.event_id.astype(str)], dtype=int)
        epochs = preproc["adjusted_epochs"][indices].astype(np.float64)
        test = rows.run.to_numpy(int) == outer_run
        for local_resample in range(stop - start):
            decoded = _decode(
                epochs[~test], labels[local_resample, ~test], epochs[test], labels[local_resample, test],
                save_details=False, solver=solver,
            )
            sums[local_resample] += decoded["scores"]
            for name in diagnostics:
                diagnostics[name][run_index, local_resample] = decoded[name]
        del epochs, preproc
    matrices = sums / len(valid_runs)
    _atomic_npz(
        path, signature=np.asarray(signature), subject=np.asarray(subject), target=np.asarray(target),
        resample_indices=np.arange(start, stop, dtype=np.int16), participant_auc=matrices.astype(np.float32),
        valid_runs=np.asarray(valid_runs, dtype=np.int16), elapsed_seconds=np.asarray(time.perf_counter() - started),
        **diagnostics,
    )
    return path


def _group_null_batch(config: Mapping[str, Any], start: int, stop: int) -> Path:
    root = _root(config)
    path = root / "null" / "group_batches" / f"resamples-{start:03d}-{stop - 1:03d}.npz"
    subjects = json.loads((root / "frozen" / "specification.json").read_text())["eligible_participants"]
    groups = {}
    for target in TARGETS:
        values = [_load_npz(_null_path(root, subject, target, start, stop))["participant_auc"].astype(float) for subject in subjects]
        groups[target] = np.mean(values, axis=0)
    maxima = np.maximum(
        np.max(groups["duration"] - 0.5, axis=(1, 2)),
        np.max(groups["latency"] - 0.5, axis=(1, 2)),
    )
    _atomic_npz(
        path, resample_indices=np.arange(start, stop, dtype=np.int16),
        duration_group_auc=groups["duration"].astype(np.float32),
        latency_group_auc=groups["latency"].astype(np.float32),
        joint_maximum_above_chance=maxima.astype(np.float64),
    )
    return path


def _compile_inference(config: Mapping[str, Any]) -> Path:
    root = _root(config)
    maximum = int(config["null"]["maximum_resamples"])
    batch = int(config["null"]["batch_size"])
    maxima = []
    for start in range(0, maximum, batch):
        path = root / "null" / "group_batches" / f"resamples-{start:03d}-{start + batch - 1:03d}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        maxima.append(_load_npz(path)["joint_maximum_above_chance"].astype(float))
    maxima_array = np.concatenate(maxima)
    observed_arrays = _load_npz(root / "observed" / "observed_matrices.npz")
    payload: dict[str, Any] = {
        "null_joint_maximum_above_chance": maxima_array,
        "times": observed_arrays["times"],
    }
    rows = []
    for target in TARGETS:
        observed_auc = observed_arrays[f"{target}_group_auc"].astype(float)
        statistic = observed_auc - 0.5
        corrected = (1 + np.sum(maxima_array[:, None, None] >= statistic[None, :, :], axis=0)) / (len(maxima_array) + 1)
        significant = corrected < 0.05
        payload[f"{target}_group_auc"] = observed_auc.astype(np.float32)
        payload[f"{target}_statistic_above_chance"] = statistic.astype(np.float32)
        payload[f"{target}_corrected_p"] = corrected.astype(np.float32)
        payload[f"{target}_significant"] = significant
        coordinates = np.argwhere(significant)
        rows.append({
            "target": target, "participants": len(observed_arrays["subjects"]),
            "valid_runs": int(pd.read_csv(root / "frozen" / "fold_eligibility.csv").query("target == @target and scorable_auc").shape[0]),
            "mean_diagonal_auc": float(np.diag(observed_auc).mean()),
            "mean_full_matrix_auc": float(observed_auc.mean()),
            "minimum_corrected_p": float(corrected.min()),
            "significant_cells": int(significant.sum()),
            "significant_train_time_min_s": float(observed_arrays["times"][coordinates[:, 0]].min()) if len(coordinates) else np.nan,
            "significant_train_time_max_s": float(observed_arrays["times"][coordinates[:, 0]].max()) if len(coordinates) else np.nan,
            "significant_test_time_min_s": float(observed_arrays["times"][coordinates[:, 1]].min()) if len(coordinates) else np.nan,
            "significant_test_time_max_s": float(observed_arrays["times"][coordinates[:, 1]].max()) if len(coordinates) else np.nan,
        })
    path = root / "inference" / "joint_max_inference.npz"
    _atomic_npz(path, **payload)
    _atomic_csv(root / "tables" / "omnibus_results.csv", pd.DataFrame(rows))
    _atomic_npz(root / "null" / "null_maxima.npz", maxima=maxima_array)
    return path


def null(
    config_path: Path,
    config: Mapping[str, Any],
    *,
    subject_only: str | None = None,
    target_only: str | None = None,
    batch_start: int | None = None,
) -> Path:
    root = _root(config)
    if not (root / "observed" / "observed_matrices.npz").is_file():
        observed(config_path, config)
    maximum = int(config["null"]["maximum_resamples"])
    batch = int(config["null"]["batch_size"])
    starts = [batch_start] if batch_start is not None else list(range(0, maximum, batch))
    subjects_all = json.loads((root / "frozen" / "specification.json").read_text())["eligible_participants"]
    subjects = [subject_only] if subject_only else subjects_all
    targets = [target_only] if target_only else list(TARGETS)
    for start in starts:
        if start is None or start < 0 or start >= maximum or start % batch:
            raise ValueError("batch-start must be a valid multiple of the batch size")
        stop = min(start + batch, maximum)
        for subject in subjects:
            for target in targets:
                _participant_null_batch(config_path, config, subject, target, start, stop)
                print(json.dumps({"null": f"{subject}/{target}/{start}-{stop - 1}"}), flush=True)
        complete = all(_null_path(root, subject, target, start, stop).is_file() for subject in subjects_all for target in TARGETS)
        if complete:
            group_path = _group_null_batch(config, start, stop)
            print(json.dumps({"group_null": str(group_path)}), flush=True)
    completed_group = len(list((root / "null" / "group_batches").glob("resamples-*.npz")))
    completed_resamples = completed_group * batch
    _atomic_json(root / "RUN_STATE.json", {
        "status": "null_complete" if completed_resamples == maximum else "null_running",
        "completed_observed_folds": int(pd.read_csv(root / "frozen" / "fold_eligibility.csv").scorable_auc.sum()),
        "completed_null_resamples": completed_resamples, "planned_null_resamples": maximum,
    })
    if completed_resamples == maximum:
        return _compile_inference(config)
    return root / "RUN_STATE.json"


def _plot_results(config: Mapping[str, Any]) -> list[Path]:
    root = _root(config)
    observed_arrays = _load_npz(root / "observed" / "observed_matrices.npz")
    inference = _load_npz(root / "inference" / "joint_max_inference.npz")
    times_ms = observed_arrays["times"].astype(float) * 1000
    colours = {"duration": "#4C72B0", "latency": "#C44E52"}
    fig, axes = plt.subplots(
        2, 2, figsize=(7.4, 5.3),
        gridspec_kw={"height_ratios": [1, 4], "wspace": 0.12, "hspace": 0.08},
    )
    all_group = [observed_arrays[f"{target}_group_auc"].astype(float) for target in TARGETS]
    limit = max(0.04, max(float(np.max(np.abs(value - 0.5))) for value in all_group))
    limit = math.ceil(limit * 100) / 100
    diagonal_values = []
    for column, target in enumerate(TARGETS):
        participant = observed_arrays[f"{target}_participant_auc"].astype(float)
        diagonal = np.diagonal(participant, axis1=1, axis2=2)
        mean = diagonal.mean(axis=0)
        sem = stats.sem(diagonal, axis=0)
        height = sem * stats.t.ppf(0.975, len(diagonal) - 1)
        diagonal_values.extend([mean - height, mean + height])
        axis = axes[0, column]
        axis.plot(times_ms, mean, color=colours[target], lw=1.4)
        axis.fill_between(times_ms, mean - height, mean + height, color=colours[target], alpha=0.16, linewidth=0)
        axis.axhline(0.5, color="0.45", lw=0.8)
        axis.axvline(0, color="k", lw=0.8)
        axis.set_title(f"{target.capitalize()} decoding")
        axis.tick_params(axis="x", labelbottom=False)
        if column == 0:
            axis.set_ylabel("AUC")
        else:
            axis.set_yticklabels([])
        matrix = observed_arrays[f"{target}_group_auc"].astype(float)
        bottom = axes[1, column]
        image = bottom.imshow(
            matrix, origin="lower", cmap="coolwarm", vmin=0.5 - limit, vmax=0.5 + limit,
            extent=(times_ms[0], times_ms[-1], times_ms[0], times_ms[-1]), aspect="auto", interpolation="nearest",
        )
        bottom.axvline(0, color="k", lw=0.8)
        bottom.axhline(0, color="k", lw=0.8)
        mask = inference[f"{target}_significant"].astype(bool)
        if mask.any():
            bottom.contour(
                times_ms, times_ms, mask.astype(float), levels=[0.5], colors="k",
                linewidths=2.0, corner_mask=False, antialiased=True,
            )
        bottom.set_xlabel("Testing time relative to self onset (ms)")
        if column == 0:
            bottom.set_ylabel("Training time relative to self onset (ms)")
        else:
            bottom.set_yticklabels([])
    low = min(float(np.min(value)) for value in diagonal_values)
    high = max(float(np.max(value)) for value in diagonal_values)
    pad = 0.01
    for axis in axes[0]:
        axis.set_ylim(min(0.45, low - pad), max(0.56, high + pad))
        axis.set_xlim(times_ms[0], 0)
    colorbar = fig.colorbar(image, ax=axes[1, :], fraction=0.035, pad=0.035)
    colorbar.set_label("AUC")
    fig.subplots_adjust(left=0.11, right=0.88, bottom=0.12, top=0.93)
    outputs = []
    for suffix, kwargs in (("svg", {}), ("pdf", {}), ("png", {"dpi": 300})):
        path = root / "figures" / f"run_heldout_duration_latency_temporal_generalisation.{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(path)
    plt.close(fig)
    return outputs


def _auc_from_decisions(labels: np.ndarray, decisions: np.ndarray) -> np.ndarray:
    ranks = stats.rankdata(decisions, axis=0, method="average")
    positive = labels == 1
    n_positive = int(positive.sum())
    n_negative = int((~positive).sum())
    return (ranks[positive].sum(axis=0) - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative)


def _tree_signature(path: Path) -> str:
    rows = [(str(item.relative_to(path)), item.stat().st_size, _sha256(item)) for item in sorted(path.rglob("*")) if item.is_file()]
    return _json_hash(rows)


def _verify(config_path: Path, config: Mapping[str, Any], *, checkpoint_restart=None) -> dict[str, Any]:
    root = _root(config)
    specification = json.loads((root / "frozen" / "specification.json").read_text())
    eligibility = pd.read_csv(root / "frozen" / "fold_eligibility.csv")
    observed_arrays = _load_npz(root / "observed" / "observed_matrices.npz")
    inference = _load_npz(root / "inference" / "joint_max_inference.npz")
    maximum_auc_error = 0.0
    maximum_sklearn_auc_error = 0.0
    decisions_exact = True
    maximum_participant_error = 0.0
    event_alignment = True
    isolation = True
    channel_time_alignment = True
    subjects = specification["eligible_participants"]
    matched_metadata = pd.read_csv(root / "frozen" / "matched_event_metadata.csv")
    for target in TARGETS:
        reconstructed_subjects = []
        for subject in subjects:
            rows = _subject_target_rows(root, subject, target)
            valid_runs = eligibility.loc[
                eligibility.subject_id.eq(subject) & eligibility.target.eq(target) & eligibility.scorable_auc, "run"
            ].astype(int).tolist()
            run_scores = []
            for outer_run in valid_runs:
                stored = _load_npz(_observed_path(root, subject, target, outer_run))
                expected = rows.loc[rows.run.eq(outer_run)]
                training = rows.loc[~rows.run.eq(outer_run)]
                event_alignment &= np.array_equal(stored["train_event_ids"].astype(str), training.event_id.astype(str).to_numpy())
                event_alignment &= np.array_equal(stored["train_labels"], training.label.to_numpy(np.int8))
                event_alignment &= np.array_equal(stored["test_event_ids"].astype(str), expected.event_id.astype(str).to_numpy())
                event_alignment &= np.array_equal(stored["test_labels"], expected.label.to_numpy(np.int8))
                preproc = _load_npz(_preprocessing_path(root, subject, outer_run))
                lookup = {event_id: index for index, event_id in enumerate(preproc["event_ids"].astype(str))}
                test_indices = np.asarray([lookup[event_id] for event_id in stored["test_event_ids"].astype(str)], dtype=int)
                test_epochs = preproc["adjusted_epochs"][test_indices].astype(np.float64)
                reconstructed = np.empty((128, 128), dtype=float)
                decisions = np.empty((len(test_indices), 128, 128), dtype=float)
                for train_time in range(128):
                    cube = (
                        test_epochs - stored["scaler_mean"][train_time][None, :, None]
                    ) / stored["scaler_scale"][train_time][None, :, None]
                    decisions[:, train_time] = (
                        np.einsum("ect,c->et", cube, stored["coefficients"][train_time])
                        + stored["intercepts"][train_time]
                    )
                    reconstructed[train_time] = _auc_from_decisions(stored["test_labels"], decisions[:, train_time, :])
                decisions_exact &= np.array_equal(decisions.astype(np.float32), stored["decisions"])
                maximum_auc_error = max(maximum_auc_error, float(np.max(np.abs(reconstructed - stored["scores"]))))
                sample = roc_auc_score(stored["test_labels"], decisions[:, 0, 0])
                maximum_sklearn_auc_error = max(maximum_sklearn_auc_error, abs(sample - reconstructed[0, 0]))
                run_scores.append(reconstructed)
                channel_time_alignment &= len(preproc["channel_names"]) == 64 and np.array_equal(preproc["times"], np.arange(-128, 0) / 64)
                subject_runs = sorted(
                    matched_metadata.loc[matched_metadata.subject_id.eq(subject), "run"].astype(int).unique()
                )
                expected_exclusions = {
                    f"run-{event_run}:exclude-{_exclusion_label(frozenset([outer_run]) if event_run == outer_run else frozenset([outer_run, event_run]))}"
                    for event_run in subject_runs
                }
                isolation &= set(preproc["representation_exclusions"].astype(str)) == expected_exclusions
            subject_matrix = np.mean(run_scores, axis=0)
            reconstructed_subjects.append(subject_matrix)
        reconstructed_array = np.stack(reconstructed_subjects)
        maximum_participant_error = max(
            maximum_participant_error,
            float(np.max(np.abs(reconstructed_array - observed_arrays[f"{target}_participant_auc"]))),
            float(np.max(np.abs(reconstructed_array.mean(axis=0) - observed_arrays[f"{target}_group_auc"]))),
        )
    coefficient_paths = sorted((root / "checkpoints" / "preprocessing" / "coefficients").glob("sub-*/*.npz"))
    parity_values = [float(_load_npz(path)["parity_max_abs_difference"]) for path in coefficient_paths]
    schedule = _load_npz(root / "frozen" / "null_schedule.npz")
    schedule_rows = pd.read_csv(root / "frozen" / "null_schedule_rows.csv")
    admissible = True
    shared_fractions = True
    key_rows = schedule_rows[["dyad_id", "run"]].drop_duplicates().sort_values(["dyad_id", "run"]).reset_index(drop=True)
    key_index = {(str(row.dyad_id), int(row.run)): index for index, row in key_rows.iterrows()}
    for index, row in schedule_rows.iterrows():
        support_array = np.asarray([int(value) for value in str(row.admissible_offsets).split("|")], dtype=int)
        support = set(support_array)
        actual_offsets = schedule["offsets"][:, index].astype(int)
        admissible &= set(actual_offsets).issubset(support)
        admissible &= 0 not in support
        fraction = schedule["fractions"][:, key_index[(str(row.dyad_id), int(row.run))]]
        expected_offsets = support_array[np.minimum((fraction * len(support_array)).astype(int), len(support_array) - 1)]
        shared_fractions &= np.array_equal(actual_offsets, expected_offsets)
    maximum_null_group_error = 0.0
    maximum_null_maximum_error = 0.0
    reconstructed_maxima = []
    maximum_resamples = int(config["null"]["maximum_resamples"])
    batch_size = int(config["null"]["batch_size"])
    for start in range(0, maximum_resamples, batch_size):
        stop = min(start + batch_size, maximum_resamples)
        group_path = root / "null" / "group_batches" / f"resamples-{start:03d}-{stop - 1:03d}.npz"
        group_stored = _load_npz(group_path)
        reconstructed_groups = {}
        for target in TARGETS:
            participant_values = [
                _load_npz(_null_path(root, subject, target, start, stop))["participant_auc"].astype(float)
                for subject in subjects
            ]
            reconstructed_groups[target] = np.mean(participant_values, axis=0)
            maximum_null_group_error = max(
                maximum_null_group_error,
                float(np.max(np.abs(reconstructed_groups[target] - group_stored[f"{target}_group_auc"]))),
            )
        batch_maxima = np.maximum(
            np.max(reconstructed_groups["duration"] - 0.5, axis=(1, 2)),
            np.max(reconstructed_groups["latency"] - 0.5, axis=(1, 2)),
        )
        maximum_null_maximum_error = max(
            maximum_null_maximum_error,
            float(np.max(np.abs(batch_maxima - group_stored["joint_maximum_above_chance"]))),
        )
        reconstructed_maxima.append(batch_maxima)
    reconstructed_maxima_array = np.concatenate(reconstructed_maxima)
    maximum_null_maximum_error = max(
        maximum_null_maximum_error,
        float(np.max(np.abs(reconstructed_maxima_array - inference["null_joint_maximum_above_chance"]))),
    )
    maxima = inference["null_joint_maximum_above_chance"].astype(float)
    maximum_p_error = 0.0
    for target in TARGETS:
        statistic = observed_arrays[f"{target}_group_auc"].astype(float) - 0.5
        reconstructed_p = (1 + np.sum(maxima[:, None, None] >= statistic[None], axis=0)) / 501
        maximum_p_error = max(maximum_p_error, float(np.max(np.abs(reconstructed_p - inference[f"{target}_corrected_p"]))))
    # Exercise one completed observed and null checkpoint and require byte stability.
    example_subject = subjects[0]
    example_target = "duration"
    example_run = int(eligibility.query("subject_id == @example_subject and target == @example_target and scorable_auc").run.iloc[0])
    observed_file = _observed_path(root, example_subject, example_target, example_run)
    before_observed = _sha256(observed_file)
    null_file = _null_path(root, example_subject, example_target, 0, int(config["null"]["batch_size"]))
    before_null = _sha256(null_file)
    if checkpoint_restart is None:
        _observed_fold(config_path, config, example_subject, example_target, example_run, _subject_target_rows(root, example_subject, example_target))
        _participant_null_batch(config_path, config, example_subject, example_target, 0, int(config["null"]["batch_size"]))
    else:
        checkpoint_restart(observed_file)
        checkpoint_restart(null_file)
    after_observed = _sha256(observed_file)
    after_null = _sha256(null_file)
    checks = {
        "event_and_label_alignment": bool(event_alignment),
        "heldout_run_absent_from_every_training_representation_trf": bool(isolation),
        "channel_and_time_alignment": bool(channel_time_alignment),
        "all_training_folds_two_class": bool((eligibility.training_classes == 2).all()),
        "unscorable_folds_explicit": eligibility.loc[~eligibility.scorable_auc, ["subject_id", "target", "run", "unscorable_reason"]].to_dict("records"),
        "participants": len(subjects), "duration_scorable_runs": int(eligibility.query("target == 'duration' and scorable_auc").shape[0]),
        "latency_scorable_runs": int(eligibility.query("target == 'latency' and scorable_auc").shape[0]),
        "reconstructed_coefficient_count": len(coefficient_paths),
        "maximum_nested_cache_parity_error": max(parity_values),
        "maximum_auc_reconstruction_error": maximum_auc_error,
        "decisions_match_saved_float32": bool(decisions_exact),
        "maximum_sklearn_auc_convention_error": maximum_sklearn_auc_error,
        "maximum_participant_or_group_aggregation_error": maximum_participant_error,
        "null_offsets_all_admissible": bool(admissible),
        "null_schedule_resamples": int(schedule["offsets"].shape[0]),
        "dyad_run_shared_fractions": bool(shared_fractions),
        "joint_family_targets": list(TARGETS),
        "maximum_null_group_aggregation_error": maximum_null_group_error,
        "maximum_null_maximum_reconstruction_error": maximum_null_maximum_error,
        "maximum_corrected_p_reconstruction_error": maximum_p_error,
        "observed_checkpoint_byte_stable_restart": before_observed == after_observed,
        "null_checkpoint_byte_stable_restart": before_null == after_null,
    }
    checks["passed"] = bool(
        event_alignment and decisions_exact and isolation and channel_time_alignment and admissible and shared_fractions
        and checks["all_training_folds_two_class"]
        and max(parity_values) <= float(config["verification"]["nested_adjustment_atol"])
        and maximum_auc_error <= float(config["verification"]["auc_atol"])
        and maximum_sklearn_auc_error <= 1e-12
        and maximum_participant_error <= float(config["verification"]["aggregation_atol"])
        and maximum_null_group_error <= float(config["verification"]["aggregation_atol"])
        and maximum_null_maximum_error <= 1e-12
        and maximum_p_error <= 1e-7
        and before_observed == after_observed and before_null == after_null
    )
    return checks


def report(config_path: Path, config: Mapping[str, Any]) -> Path:
    root = _root(config)
    if not (root / "inference" / "joint_max_inference.npz").is_file():
        null(config_path, config)
    figures = _plot_results(config)
    verification = _verify(config_path, config)
    if solver := config.get("_solver_policy"):
        eligibility = pd.read_csv(root / "frozen/fold_eligibility.csv").query("scorable_auc")
        n_batches = len(range(0, int(config["null"]["maximum_resamples"]), int(config["null"]["batch_size"])))
        verification["deterministic_svm"] = verify_new_fits(
            root, solver, N_TIMES, len(eligibility), eligibility.groupby(["subject_id", "target"]).ngroups * n_batches
        )
    _atomic_json(root / "VERIFICATION.json", verification)
    if not verification["passed"]:
        raise RuntimeError("Independent verification failed; see VERIFICATION.json")
    results = pd.read_csv(root / "tables" / "omnibus_results.csv")
    participants = pd.read_csv(root / "tables" / "participant_summaries.csv")
    comparison_rows = []
    for row in results.itertuples(index=False):
        historical_value = float(config["historical_reference"][f"{row.target}_mean_diagonal_auc"])
        comparison_rows.append({
            "target": row.target, "analysis": "run-held-out nested-TRF adjusted",
            "mean_diagonal_auc": row.mean_diagonal_auc, "mean_full_matrix_auc": row.mean_full_matrix_auc,
            "historical_adjusted_mean_diagonal_auc": historical_value,
            "descriptive_diagonal_difference": row.mean_diagonal_auc - historical_value,
            "participants": row.participants, "valid_runs": row.valid_runs,
            "folds": "leave-one-run-out", "aggregation": "run AUC -> equal run participant mean -> equal participant group mean",
            "inference": "dyad-coordinated within-run circular-shift refitting; joint fixed-500 max",
        })
    comparison = pd.DataFrame(comparison_rows)
    _atomic_csv(root / "tables" / "historical_comparison.csv", comparison)
    benchmark_path = root / "benchmark" / "benchmark.json"
    benchmark_result = json.loads(benchmark_path.read_text()) if benchmark_path.is_file() else {}
    coefficient_seconds = sum(float(_load_npz(path)["elapsed_seconds"]) for path in (root / "checkpoints" / "preprocessing" / "coefficients").glob("sub-*/*.npz"))
    null_seconds = sum(float(_load_npz(path)["elapsed_seconds"]) for path in (root / "checkpoints" / "null").glob("sub-*/*/resamples-*.npz"))
    package_bytes = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    runtime = {
        "benchmark": benchmark_result,
        "summed_coefficient_reconstruction_seconds": coefficient_seconds,
        "summed_null_participant_target_batch_seconds": null_seconds,
        "package_bytes": package_bytes, "package_gib": package_bytes / 1024**3,
        "free_disk_gib": shutil.disk_usage(root).free / 1024**3,
        "workers": int(config["resources"]["workers"]), "blas_threads": int(config["resources"]["blas_threads"]),
        "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    _atomic_json(root / "RUNTIME_RESOURCE_SUMMARY.json", runtime)
    lines = []
    for row in results.itertuples(index=False):
        evidence = "corrected evidence" if row.minimum_corrected_p < 0.05 else "no corrected evidence"
        lines.append(
            f"- {row.target.capitalize()}: mean diagonal AUC {row.mean_diagonal_auc:.4f}, mean full-matrix AUC "
            f"{row.mean_full_matrix_auc:.4f}, minimum joint-max corrected p {row.minimum_corrected_p:.4f}, "
            f"{int(row.significant_cells):,} significant cells ({evidence})."
        )
    final = f"""# Run-held-out duration/latency decoding report

## Answer

{chr(10).join(lines)}

These results ask whether the historical median-split duration and signed-latency labels can be decoded from TRF-adjusted voltage in an unseen recording run. Survival supports cross-run generalisation under this analysis. It does **not** establish information beyond partner context, because partner-context residualisation was deliberately not performed.

## Controlled design

The historical-replication cohort, target definitions, strict participant median splits, dropped median ties, MNE mintime equalisation, default `LinearSVC`, decision-score orientation, full-epoch linear detrending/centring, 64 channels, and 128 samples from −2 to 0 s were retained. Only TRF-adjusted broadband voltage was decoded. Decoder folds changed from shuffled trial folds to leave-one-complete-run-out folds.

The frozen cohort contains 31 participants and 243 participant-runs. Duration contributed 243 scorable run folds. Latency contributed 242; recording selected by site policy run 1 had two same-class events and is explicitly unscorable, never replaced by zero or chance. All participants retained at least two scorable runs for both targets, and every training fold contained both classes. Run AUCs were averaged equally within participant, followed by an equal-participant group mean.

## Isolation and reconstructed preprocessing

For outer run R, test-run voltage used the TRF excluding R. Every training run T used the independently tuned TRF excluding both R and T, so R entered neither TRF scaling, estimation, nor penalty selection for any representation supplied to its decoder fold. Existing nested tuning caches were reused. Their omitted full-epoch coefficients were reconstructed from the unchanged continuous voltage/features and saved selected penalties, then checked against every corresponding saved 128-sample nested adjustment before applying the historical 174-sample detrend/baseline transform. Maximum parity error was {verification['maximum_nested_cache_parity_error']:.3g} V.

## Dependence-aware approximate null

The fixed 500-resample null circularly shifted each ordered binary label sequence within participant/run. Identity and near-identity shifts were excluded using a prospectively frozen minimum circular distance of max(1, ceil(5% of the run's eligible events)). A shared uniform fraction per dyad/run selected an admissible offset for each available member and both targets, preserving dyad coordination despite differing sequence lengths. Every SVM was refitted. The statistic was group mean AUC minus 0.5, with one one-sided maximum across both complete 128×128 matrices. Corrected p-values use the plus-one convention. This is an approximate temporal-alignment null; irregular event spacing and residual serial structure mean it is not an exact conditional randomisation test and does not eliminate every dependence source.

## Historical comparison (descriptive only)

{comparison.to_markdown(index=False)}

The historical reference used shuffled trial folds, ten-fold averaging, and a non-dyad-aware participant sign-flip cluster procedure. The new analysis uses held-out runs, averages valid run AUCs within participant, and applies a jointly corrected dyad-coordinated shift null. Any significance change is not a formal between-analysis difference test.

## Verification and resources

Independent verification passed. Saved model parameters and held-out inputs reconstructed run AUCs to {verification['maximum_auc_reconstruction_error']:.3g}; participant/group aggregation reconstructed to {verification['maximum_participant_or_group_aggregation_error']:.3g}; null group maxima reconstructed to {verification['maximum_null_maximum_reconstruction_error']:.3g}; corrected p-maps reconstructed to {verification['maximum_corrected_p_reconstruction_error']:.3g}. Labels, class counts, channel/time alignment, exact exclusion identities, admissible shifts, shared dyad/run fractions, and byte-stable observed/null checkpoint reuse were checked.

The output package occupies {runtime['package_gib']:.2f} GiB, leaving {runtime['free_disk_gib']:.1f} GiB free. One worker and one BLAS thread were used.
"""
    report_path = root / "FINAL_REPORT.md"
    solver_description = "deterministic `LinearSVC` with the original objective, solver selection, C and tolerance, random seed 20261214, and a 100,000-iteration initial cap"
    report_path.write_text(final.replace("default `LinearSVC`", solver_description) if solver else final, encoding="utf-8")
    methods = """# Methods

Historical within-participant duration and signed-latency median-split assignments were decoded separately from leakage-safe TRF-adjusted broadband voltage. For each participant, each complete recording run was held out in turn. Test events from run R used the nuisance TRF excluding R; events from every training run T used the TRF excluding R and T. Nested penalty selection and feature scaling therefore never used the decoder test run. Reconstructed full epochs received the historical linear detrend and full −2.203125-to-0.5-s centring before selecting the 128 samples from −2 to 0 s. At each training time, channel mean and population standard deviation were learned from decoder training events, and a default linear SVM produced decision scores at every testing time. ROC AUC was calculated separately in each two-class held-out run, averaged across valid runs within participant, and then across participants with equal weight.

The approximate dependence-aware null used 500 prospectively scheduled within-participant/run circular shifts, excluding identity and near-identity offsets. Shared dyad/run fractions coordinated shifts across available dyad members and both targets. The complete decoder was refit for each shifted label realisation. One-sided familywise correction used the joint maximum group AUC-minus-0.5 statistic over duration, latency, and every train/test-time cell; p-values used `(1 + exceedances) / 501`.
"""
    if solver:
        methods = methods.replace("default linear SVM", solver_description)
    (root / "METHODS.md").write_text(methods, encoding="utf-8")
    caption = """**Run-held-out temporal-generalisation decoding of duration and signed latency from TRF-adjusted voltage.** Curves show the equal-participant mean diagonal AUC with pointwise 95% participant t intervals; matrices show equal-participant mean AUC for classifiers trained and tested at every pair of times relative to self-speech onset. Each run was scored separately and valid run matrices were averaged within participant. Thick black outlines mark cells significant at familywise p < .05 under one joint, one-sided 500-resample maximum-statistic correction spanning both 128 × 128 target matrices. The approximate null circularly shifted ordered labels within participant/run with dyad-coordinated offsets and complete classifier refitting. No partner-context residualisation was applied."""
    (root / "figures" / "CAPTION.md").write_text(caption + "\n", encoding="utf-8")
    provenance = {
        "analysis": "run-held-out duration/latency temporal-generalisation decoding",
        "branch": _git("branch", "--show-current"), "starting_commit": "1b712ed5d8f666fd4a4b384babb4299ba9e79128",
        "configuration": str(config_path.resolve()), "configuration_sha256": _sha256(config_path),
        "implementation": str(Path(__file__).resolve()), "implementation_sha256": _sha256(Path(__file__)),
        "frozen_specification_sha256": _sha256(root / "frozen" / "specification.json"),
        "nested_cache_manifest_sha256": _sha256(root / "frozen" / "nested_cache_manifest.csv"),
        "null_schedule_sha256": _sha256(root / "frozen" / "null_schedule.npz"),
        "observed_sha256": _sha256(root / "observed" / "observed_matrices.npz"),
        "inference_sha256": _sha256(root / "inference" / "joint_max_inference.npz"),
        "figure_paths": [str(path) for path in figures], "verification": verification,
    }
    _atomic_json(root / "PROVENANCE.json", provenance)
    _atomic_json(root / "RUN_STATE.json", {
        "status": "complete", "completed_observed_folds": int(pd.read_csv(root / "frozen" / "fold_eligibility.csv").scorable_auc.sum()),
        "completed_null_resamples": int(config["null"]["maximum_resamples"]),
    })
    return report_path


def run(
    config_path: Path,
    stage: str = "all",
    *,
    subject: str | None = None,
    target: str | None = None,
    batch_start: int | None = None,
) -> Path:
    config_path = Path(config_path).resolve()
    config = _load_yaml(config_path)
    if config.get("role") != "run_heldout_duration_latency_decoding":
        raise ValueError("Wrong configuration role")
    _activate_source_solver(config)
    if stage == "freeze":
        return freeze(config_path, config)
    if stage == "benchmark":
        return benchmark(config_path, config)
    if stage == "observed":
        return observed(config_path, config, subject_only=subject, target_only=target)
    if stage == "null":
        return null(config_path, config, subject_only=subject, target_only=target, batch_start=batch_start)
    if stage == "report":
        return report(config_path, config)
    freeze(config_path, config)
    benchmark(config_path, config)
    observed(config_path, config)
    null(config_path, config)
    return report(config_path, config)
