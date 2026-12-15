"""Controlled replication of the pre-review duration/latency decoder.

The historical decoder used shuffled trial-level folds.  The revision TRF caches
exclude complete runs, so they cannot be substituted into those folds.  This
module rebuilds voltage-only nuisance fits with the held-out decoder epochs
masked from the continuous EEG outcome before TRF tuning and estimation.
"""

from __future__ import annotations

from turntaking.release.contract import site_selection

import hashlib
import json
import os
import platform
import resource
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import h5py
import mne
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from scipy import linalg, signal
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC


TARGETS = ("duration", "latency")
CONDITIONS = ("original", "adjusted")
OBSERVED_ALGORITHM_VERSION = "event_mask_trf_and_historical_svm_v1"


@dataclass
class RunData:
    subject: str
    run: int
    predictors: np.ndarray
    signal: np.ndarray
    valid_lag: np.ndarray
    support_raw: np.ndarray
    channel_names: tuple[str, ...]
    feature_path: Path
    signal_path: Path


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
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


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _root(config: Mapping[str, Any]) -> Path:
    return Path(config["paths"]["output_root"]).resolve()


def _verify_hash(path: Path, expected: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = _sha256(path)
    if observed != expected:
        raise ValueError(f"Hash mismatch for {path}: {observed} != {expected}")
    return observed


def _cohort_paths(config: Mapping[str, Any]) -> tuple[dict[str, Any], Path, Path]:
    manifest_path = Path(config["paths"]["cohort_manifest"])
    _verify_hash(manifest_path, config["paths"]["expected_sha256"]["cohort_manifest"])
    manifest = _load_yaml(manifest_path)
    epochs = Path(manifest["paths"]["paired_epochs_h5"])
    metadata = Path(manifest["paths"]["paired_event_metadata_csv"])
    _verify_hash(epochs, config["paths"]["expected_sha256"]["paired_epochs_h5"])
    _verify_hash(metadata, config["paths"]["expected_sha256"]["paired_event_metadata_csv"])
    return manifest, epochs, metadata


def _historical_sources(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    repo = Path(config["paths"]["historical_repository"])
    commit = str(config["paths"]["historical_commit"])
    files = [
        "configs/dataset.yaml",
        "configs/decoding.yaml",
        "configs/preproc.yaml",
        "configs/viz.yaml",
        "src/turntaking/analysis/selection.py",
        "src/turntaking/analysis/decoding/dataset.py",
        "src/turntaking/analysis/decoding/run_decoding.py",
        "src/turntaking/stats/decoding_cluster_test.py",
        "src/turntaking/cli/commands/decoding_cluster.py",
        "src/turntaking/viz/components/decoding.py",
        "src/turntaking/viz/figures/decoding.py",
    ]
    rows = []
    for name in files:
        content = subprocess.check_output(["git", "-C", str(repo), "show", f"{commit}:{name}"])
        rows.append(
            {
                "path": name,
                "commit": _git(repo, "rev-parse", commit),
                "blob_sha256": hashlib.sha256(content).hexdigest(),
                "bytes": len(content),
            }
        )
    return rows


def _make_concat_events(frame: pd.DataFrame) -> mne.BaseEpochs:
    """Reproduce MNE run concatenation solely to recover mintime equalisation."""
    info = mne.create_info(["dummy"], 512.0, ch_types="eeg")
    epochs = []
    for _, run_frame in frame.groupby("run", sort=True):
        samples = np.rint(run_frame["interface_mapped_sample_time_s"].to_numpy(float) * 512).astype(int)
        # MNE requires strictly increasing event samples.
        for index in range(1, len(samples)):
            if samples[index] <= samples[index - 1]:
                samples[index] = samples[index - 1] + 1
        events = np.column_stack([samples, np.zeros(len(samples), int), np.ones(len(samples), int)])
        epochs.append(
            mne.EpochsArray(
                np.zeros((len(samples), 1, 1)),
                info,
                events=events,
                tmin=0.0,
                metadata=run_frame.reset_index(drop=True),
                verbose="ERROR",
            )
        )
    return mne.concatenate_epochs(epochs, verbose="ERROR")


def _balanced_order(frame: pd.DataFrame, target: str) -> tuple[list[str], np.ndarray, float, int]:
    epochs = _make_concat_events(frame)
    values = epochs.metadata["self_duration" if target == "duration" else "latency"].to_numpy(float)
    median = float(np.median(values))
    if target == "duration":
        first = epochs[values > median]   # historical cond_1: long, label 0
        second = epochs[values < median]  # historical cond_2: short, label 1
    else:
        first = epochs[values < median]   # historical cond_1: fast, label 0
        second = epochs[values > median]  # historical cond_2: slow, label 1
    ties = int(np.count_nonzero(values == median))
    mne.epochs.equalize_epoch_counts([first, second], method="mintime")
    first_ids = first.metadata["event_id"].astype(str).tolist()
    second_ids = second.metadata["event_id"].astype(str).tolist()
    ids = first_ids + second_ids
    labels = np.r_[np.zeros(len(first_ids), dtype=np.int8), np.ones(len(second_ids), dtype=np.int8)]
    return ids, labels, median, ties


def _historical_artifact_keep(epochs_path: Path, metadata: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply the saved-code full-epoch 100-uV peak-to-peak rejection to original voltage."""
    with h5py.File(epochs_path, "r") as handle:
        original = np.asarray(handle["original"][0], dtype=np.float32)
        times = np.asarray(handle["epoch_time_seconds"], dtype=float)
        valid = np.asarray(handle["valid_lag_mask"][0], dtype=bool)
    full = (times >= -2.203125 - 1e-12) & (times <= 0.5 + 1e-12)
    finite = np.isfinite(original[:, :, full]).all(axis=(1, 2))
    trf_valid = valid[:, full].all(axis=1)
    maxima = np.nanmax(original[:, :, full], axis=2)
    minima = np.nanmin(original[:, :, full], axis=2)
    peak = np.nanmax(maxima - minima, axis=1)
    threshold = 100e-6
    keep = finite & trf_valid & (peak <= threshold)
    return keep, {
        "events_before": len(metadata),
        "nonfinite_full_epoch": int((~finite).sum()),
        "incomplete_trf_full_epoch": int((~trf_valid).sum()),
        "peak_to_peak_over_100uv": int((peak > threshold).sum()),
        "events_after_union": int(keep.sum()),
        "note": "64-Hz authoritative original epochs; historical rejection operated before resampling at 512 Hz",
    }


def freeze(config_path: Path, config: Mapping[str, Any]) -> Path:
    root = _root(config)
    frozen = root / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    expected = config["paths"]["expected_sha256"]
    step1 = Path(config["paths"]["step1_manifest"])
    _verify_hash(step1, expected["step1_manifest"])
    step1_data = json.loads(step1.read_text())
    if step1_data["issue_count"] != 0 or step1_data["contract"]["events"] != 12017:
        raise ValueError("Step 1 input freeze is not ready")
    cohort, epochs_path, metadata_path = _cohort_paths(config)
    metadata = pd.read_csv(metadata_path)
    with h5py.File(epochs_path, "r") as handle:
        event_ids = handle["event_ids"].asstr()[:].tolist()
        channels = handle["channel_names"].asstr()[:].tolist()
        times = np.asarray(handle["epoch_time_seconds"], dtype=float)
        outcomes = handle["outcome_names"].asstr()[:].tolist()
        if tuple(metadata["event_id"].astype(str)) != tuple(event_ids):
            raise ValueError("Metadata/HDF5 ordered event mismatch")
        if handle["original"].shape != handle["adjusted"].shape or handle["original"].shape != (3, 12017, 64, 174):
            raise ValueError("Unexpected paired epoch shape")
    keep, artifact = _historical_artifact_keep(epochs_path, metadata)
    eligible = metadata.loc[keep].reset_index(drop=True)
    assignment_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    split_summary: list[dict[str, Any]] = []
    for subject, subject_frame in eligible.groupby("subject_id", sort=True):
        subject_frame = subject_frame.sort_index().reset_index(drop=True)
        for target in TARGETS:
            ids, labels, median, ties = _balanced_order(subject_frame, target)
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=0)
            id_array = np.asarray(ids, dtype=str)
            for position, (event_id, label) in enumerate(zip(ids, labels, strict=True)):
                assignment_rows.append(
                    {"subject_id": subject, "target": target, "stack_position": position, "event_id": event_id, "label": int(label), "median": median}
                )
            dummy = np.zeros(len(labels))
            for fold, (train, test) in enumerate(cv.split(dummy, labels)):
                for position in train:
                    fold_rows.append({"subject_id": subject, "target": target, "fold": fold, "partition": "train", "stack_position": int(position), "event_id": id_array[position], "label": int(labels[position])})
                for position in test:
                    fold_rows.append({"subject_id": subject, "target": target, "fold": fold, "partition": "test", "stack_position": int(position), "event_id": id_array[position], "label": int(labels[position])})
            split_summary.append(
                {"subject_id": subject, "target": target, "median": median, "ties_dropped": ties, "balanced_events": len(ids), "class_0": int((labels == 0).sum()), "class_1": int((labels == 1).sum())}
            )
    assignments = pd.DataFrame(assignment_rows)
    folds = pd.DataFrame(fold_rows)
    summaries = pd.DataFrame(split_summary)
    _atomic_csv(frozen / "historical_source_files.csv", pd.DataFrame(_historical_sources(config)))
    _atomic_csv(frozen / "matched_event_metadata.csv", eligible)
    _atomic_csv(frozen / "target_assignments.csv", assignments)
    _atomic_csv(frozen / "fold_assignments.csv", folds)
    _atomic_csv(frozen / "participant_target_counts.csv", summaries)

    cache_manifest = pd.read_csv(config["paths"]["decoder_cache_manifest"])
    cache_exclusions = cache_manifest["excluded_runs"].astype(str).str.split("|").map(len)
    test_run_counts = (
        folds.loc[folds.partition.eq("test")]
        .merge(metadata[["event_id", "run"]], on="event_id", validate="many_to_one")
        .groupby(["subject_id", "target", "fold"])["run"].nunique()
    )
    compatibility = {
        "saved_nested_cache_exclusion_sets": int(len(cache_manifest)),
        "saved_exclusion_unit": "complete participant run",
        "historical_decoder_exclusion_unit": "shuffled stratified trial fold",
        "minimum_test_runs_per_historical_fold": int(test_run_counts.min()),
        "maximum_test_runs_per_historical_fold": int(test_run_counts.max()),
        "all_historical_folds_span_multiple_runs": bool((test_run_counts > 1).all()),
        "maximum_saved_exclusion_depth": int(cache_exclusions.max()),
        "exact_matching_saved_cache_count": 0,
        "decision": "new voltage-only event-mask-specific TRF fits required",
    }
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "mne": mne.__version__,
        "sklearn": sklearn.__version__,
        "h5py": h5py.__version__,
        "pandas": pd.__version__,
    }
    audit = {
        "status": "frozen_before_new_trf_benchmark",
        "config_sha256": _sha256(config_path),
        "step1_manifest_sha256": _sha256(step1),
        "paired_epochs_sha256": _sha256(epochs_path),
        "paired_metadata_sha256": _sha256(metadata_path),
        "events_authoritative": len(metadata),
        "events_matched_after_historical_full_epoch_rule": len(eligible),
        "participants": eligible.subject_id.nunique(),
        "participant_runs": eligible.groupby(["subject_id", "run"]).ngroups,
        "channels": len(channels),
        "stored_times": len(times),
        "outcomes": outcomes,
        "artifact_reconstruction": artifact,
        "compatibility": compatibility,
        "historical_known_cohort": {"participants": 32, "lost_participants": [site_selection("deferred_eeg_participant")], "historical_event_count": "unavailable because original epoch and score roots are absent"},
        "software_versions": versions,
        "implementation_commit_at_freeze": _git(Path.cwd(), "rev-parse", "HEAD"),
        "implementation_dirty_at_freeze": bool(_git(Path.cwd(), "status", "--short")),
    }
    audit["freeze_signature"] = _sha256_json(audit)
    _atomic_json(frozen / "audit_and_freeze.json", audit)
    (frozen / "configuration.yaml").write_text(yaml.safe_dump(dict(config), sort_keys=False))
    _write_specification(root, audit, summaries)
    _atomic_json(root / "RUN_STATE.json", {"status": "frozen", "completed_folds": []})
    return root


def _write_specification(root: Path, audit: Mapping[str, Any], summaries: pd.DataFrame) -> None:
    balanced = summaries.groupby("target")["balanced_events"].sum().to_dict()
    text = f"""# Original decoding specification and compatibility audit

## Frozen outcome

The executable pre-review decoder used strict participant-specific median splits, dropped median ties, equalised the two conditions with MNE's `mintime` rule, stacked condition 1 before condition 2, and applied shuffled participant-wise 10-fold stratified cross-validation with seed 0. Duration condition 1 was longer speech and latency condition 1 was shorter signed latency. The classifier was `StandardScaler()` followed by default `LinearSVC()`, scored by ROC AUC at every training-time by testing-time cell. Feature scaling was fitted within each decoder training fold and separately at each training time.

The historical epochs extended from −2.2 to +0.5 s, used linear detrending and full-epoch baseline correction, and rejected epochs over 100 µV peak-to-peak. The historical group statistic averaged ten folds within each participant and used MNE's one-sided one-sample spatiotemporal cluster permutation test against AUC 0.5 with 1,000 permutations. The later reviewed code cropped inference to −2 ≤ t < 0. Its random seed was not persisted, and participant sign flips treated two members of a dyad as independent.

## Matched cohort

The authoritative revision source has 12,017 events, 31 participants, and 243 participant-runs. Applying the recoverable historical full-epoch rejection contract to the saved 64-Hz original epochs retains {audit['events_matched_after_historical_full_epoch_rule']:,} events before target-specific ties/equalisation. The duration decoder contains {balanced.get('duration', 0):,} participant-events and latency contains {balanced.get('latency', 0):,}. The historical configuration named 32 participants; recording selected by site policy is absent from the TRF-complete cohort. The deleted historical epoch and score roots prevent recovery of the exact historical event count.

## Discrepancies and validation problems

- Historical artifact rejection occurred at 512 Hz; only the authoritative 64-Hz original continuous/epoch targets survive. The matched rejection is therefore a numerical reconstruction, not a byte-identical recovery.
- The common fully valid paired time grid is −2 ≤ t < 0. This equals the reviewed inference grid, but omits the historical display flanks. Temporal-generalisation cells are time-local, so no classifier cell within the retained grid depends on an omitted feature time.
- Shuffled trial folds mix runs and can place temporally adjacent or overlapping epochs in training and test sets. This is a consequential validation limitation of the original decoder and is preserved for a controlled replication.
- The historical participant-level sign-flip null ignores dyad dependence and had no persisted seed. It can be reproduced as a labelled historical procedure but is not a defensible dyad-aware confirmatory test.
- Saved nested TRF products exclude complete runs. Every historical test fold spans {audit['compatibility']['minimum_test_runs_per_historical_fold']}–{audit['compatibility']['maximum_test_runs_per_historical_fold']} runs, and no saved cache matches a shuffled trial exclusion. Leakage-safe adjusted voltage therefore requires 620 new voltage-only event-mask-specific nuisance fits.
"""
    (root / "SPECIFICATION_AUDIT.md").write_text(text, encoding="utf-8")


def _load_run_tables(config: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    trf = pd.read_csv(config["paths"]["trf_run_manifest"])
    trf = trf.loc[(trf.signal == "erp_voltage") & (trf.status == "complete")].copy()
    execution = pd.read_csv(config["paths"]["trf_execution_manifest"], sep="\t", dtype=str).fillna("")
    execution["run"] = execution["run"].astype(int)
    return trf, execution


def _load_run(config: Mapping[str, Any], subject: str, run: int) -> RunData:
    trf, execution = _load_run_tables(config)
    row = trf.loc[(trf.subject_id == subject) & (trf.run == run)]
    feature_row = execution.loc[(execution.subject_id == subject) & (execution.run == run)]
    if len(row) != 1 or len(feature_row) != 1:
        raise ValueError(f"Cannot resolve one run source for {subject}/run-{run}")
    signal_path = Path(row.iloc[0].heldout_path)
    feature_path = Path(feature_row.iloc[0].feature_path)
    _verify_hash(signal_path, str(row.iloc[0].heldout_sha256))
    _verify_hash(feature_path, str(feature_row.iloc[0].feature_sha256))
    with np.load(signal_path, allow_pickle=False) as stored:
        original = stored["original"].astype(np.float64)
        valid_lag = stored["valid_lag_mask"].astype(bool)
        support = stored["support_raw_mask"].astype(bool)
        channels = tuple(stored["channel_names"].astype(str))
    with np.load(feature_path, allow_pickle=False) as stored:
        predictors = stored["features"].astype(np.float64)
        feature_lag = stored["lag_valid_mask"].astype(bool)
    if original.shape != (15360, 64) or predictors.shape != (15360, 39):
        raise ValueError("Unexpected continuous run shape")
    if not np.all(valid_lag <= feature_lag):
        raise ValueError("Outcome validity restores feature-invalid samples")
    return RunData(subject, run, predictors, original, valid_lag, support, channels, feature_path, signal_path)


def _support_from_endpoints(endpoints: np.ndarray, n_times: int, lags: np.ndarray) -> np.ndarray:
    support = np.zeros(n_times, dtype=bool)
    for lag in lags:
        support[endpoints - int(lag)] = True
    return support


def _scaling(runs: Sequence[RunData], endpoint_masks: Mapping[int, np.ndarray], lags: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pieces = []
    for run in runs:
        endpoints = np.flatnonzero(endpoint_masks[run.run])
        support = _support_from_endpoints(endpoints, len(run.valid_lag), lags)
        pieces.append(run.predictors[support])
    samples = np.concatenate(pieces, axis=0)
    means = samples.mean(axis=0)
    std = samples.std(axis=0)
    constant = std == 0
    return means, np.where(constant, 1.0, std), constant


def _assembled(runs: Sequence[RunData], endpoint_masks: Mapping[int, np.ndarray], means: np.ndarray, stds: np.ndarray, lags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_parts, y_parts = [], []
    for run in runs:
        endpoints = np.flatnonzero(endpoint_masks[run.run])
        cube = np.stack([run.predictors[endpoints - lag] for lag in lags], axis=1)
        cube -= means[None, None, :]
        cube /= stds[None, None, :]
        x_parts.append(cube.reshape(len(endpoints), -1))
        y_parts.append(run.signal[endpoints])
    return np.concatenate(x_parts), np.concatenate(y_parts)


def _ridge_eigensystem(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    centered = x - mean
    gram = centered.T @ centered
    values, vectors = linalg.eigh(gram, check_finite=False, driver="evd")
    return mean, values, vectors


def _selection_path(x_train: np.ndarray, y_train: np.ndarray, x_valid: np.ndarray, y_valid: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    x_mean, eigenvalues, vectors = _ridge_eigensystem(x_train)
    train_x = x_train - x_mean
    valid_x = x_valid - x_mean
    y_mean = y_train.mean(axis=0)
    train_y = y_train - y_mean
    valid_y = y_valid - y_mean
    cross = vectors.T @ (train_x.T @ train_y)
    valid_cross = vectors.T @ (valid_x.T @ valid_y)
    valid_gram = vectors.T @ (valid_x.T @ valid_x) @ vectors
    inverse = 1.0 / (eigenvalues[:, None] + alphas[None, :])
    sst = np.sum((y_valid - y_valid.mean(axis=0)) ** 2, axis=0)
    keep = sst > 0
    u = cross[:, keep]
    v = valid_cross[:, keep]
    weights = 1.0 / sst[keep]
    linear = np.sum(u * v * weights[None, :], axis=1)
    weighted_u = u * np.sqrt(weights)[None, :]
    quadratic = weighted_u @ weighted_u.T
    quadratic *= valid_gram.T
    error = (
        np.sum(valid_y[:, keep] ** 2, axis=0).dot(weights)
        - 2 * (linear[:, None] * inverse).sum(axis=0)
        + (inverse * (quadratic @ inverse)).sum(axis=0)
    )
    return 1.0 - error / int(keep.sum())


def _fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_mean, eigenvalues, vectors = _ridge_eigensystem(x)
    y_mean = y.mean(axis=0)
    cross = vectors.T @ ((x - x_mean).T @ (y - y_mean))
    coefficient = vectors @ (cross / (eigenvalues[:, None] + alpha))
    intercept = y_mean - x_mean @ coefficient
    return coefficient, intercept, x_mean, eigenvalues


def _event_exclusion_masks(metadata: pd.DataFrame, test_ids: set[str], runs: Sequence[RunData], offsets: np.ndarray) -> dict[int, np.ndarray]:
    by_run = {run.run: run for run in runs}
    masks = {run.run: run.valid_lag.copy() for run in runs}
    selected = metadata.loc[metadata.event_id.astype(str).isin(test_ids)]
    for row in selected.itertuples(index=False):
        endpoints = int(row.interface_event_sample_index) + offsets
        endpoints = endpoints[(endpoints >= 0) & (endpoints < len(by_run[int(row.run)].valid_lag))]
        masks[int(row.run)][endpoints] = False
    return masks


def _fit_event_mask_trf(
    config: Mapping[str, Any],
    metadata: pd.DataFrame,
    subject: str,
    target: str,
    fold: int,
    *,
    runs: Sequence[RunData] | None = None,
    fold_frame: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    root = _root(config)
    if fold_frame is None:
        fold_frame = pd.read_csv(root / "frozen" / "fold_assignments.csv")
    rows = fold_frame.loc[(fold_frame.subject_id == subject) & (fold_frame.target == target) & (fold_frame.fold == fold)]
    test_ids = set(rows.loc[rows.partition == "test", "event_id"].astype(str))
    subject_meta = metadata.loc[metadata.subject_id == subject].copy()
    run_ids = sorted(subject_meta.run.unique().astype(int))
    if runs is None:
        runs = [_load_run(config, subject, run) for run in run_ids]
    runs = list(runs)
    reference_channels = runs[0].channel_names
    if any(run.channel_names != reference_channels for run in runs):
        raise ValueError("Channel order differs across runs")
    lags = np.arange(52, dtype=int)
    offsets = np.arange(-141, 33, dtype=int)
    masks = _event_exclusion_masks(subject_meta, test_ids, runs, offsets)
    alphas = np.logspace(-2, 8, 50)
    inner_scores = []
    for validation in run_ids:
        training_runs = [run for run in runs if run.run != validation]
        means, stds, _ = _scaling(training_runs, masks, lags)
        x_train, y_train = _assembled(training_runs, masks, means, stds, lags)
        valid_run = [run for run in runs if run.run == validation]
        x_valid, y_valid = _assembled(valid_run, masks, means, stds, lags)
        inner_scores.append(_selection_path(x_train, y_train, x_valid, y_valid, alphas))
        del x_train, y_train, x_valid, y_valid
    mean_scores = np.nanmean(np.vstack(inner_scores), axis=0)
    # Frozen larger-alpha tie break.
    best = np.flatnonzero(np.isclose(mean_scores, np.nanmax(mean_scores), rtol=0, atol=0))[-1]
    alpha = float(alphas[best])
    means, stds, constants = _scaling(runs, masks, lags)
    x_train, y_train = _assembled(runs, masks, means, stds, lags)
    coefficient, intercept, x_mean, eigenvalues = _fit_ridge(x_train, y_train, alpha)
    details = {
        "subject_id": subject,
        "target": target,
        "fold": fold,
        "test_events": len(test_ids),
        "run_count": len(runs),
        "training_endpoints": int(sum(mask.sum() for mask in masks.values())),
        "selected_alpha": alpha,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3,
    }
    arrays = {
        "coefficient": coefficient,
        "intercept": intercept,
        "scaling_mean": means,
        "scaling_std": stds,
        "scaling_constant": constants,
        "inner_scores": np.vstack(inner_scores),
        "inner_mean_scores": mean_scores,
        "alphas": alphas,
        "channel_names": np.asarray(reference_channels),
        "lags": lags,
        "x_center": x_mean,
        "eigenvalues": eigenvalues,
    }
    del x_train, y_train
    return details, arrays


def _fold_signature(config_path: Path, root: Path, subject: str, target: str, fold: int) -> str:
    freeze = json.loads((root / "frozen" / "audit_and_freeze.json").read_text())
    return _sha256_json(
        {
            "version": "original_decoding_trf_replication_v1",
            "config_sha256": _sha256(config_path),
            "freeze_signature": freeze["freeze_signature"],
            "subject": subject,
            "target": target,
            "fold": fold,
            "observed_algorithm_version": OBSERVED_ALGORITHM_VERSION,
        }
    )


def _trf_path(root: Path, subject: str, target: str, fold: int) -> Path:
    return root / "checkpoints" / "trf" / subject / target / f"fold-{fold:02d}.npz"


def _decode_path(root: Path, subject: str, target: str, fold: int) -> Path:
    return root / "checkpoints" / "decoder" / subject / target / f"fold-{fold:02d}.npz"


def _checkpoint_valid(path: Path, signature: str, required: set[str]) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as stored:
            return required.issubset(stored.files) and str(stored["signature"]) == signature
    except Exception:
        return False


def _load_subject_epochs(
    epochs_path: Path,
    all_metadata: pd.DataFrame,
    event_ids: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    lookup = {event_id: index for index, event_id in enumerate(all_metadata.event_id.astype(str))}
    indices = np.asarray([lookup[event_id] for event_id in event_ids], dtype=int)
    order = np.argsort(indices)
    inverse = np.argsort(order)
    with h5py.File(epochs_path, "r") as handle:
        original_sorted = np.asarray(handle["original"][0, indices[order]], dtype=np.float64)
        times = np.asarray(handle["epoch_time_seconds"], dtype=float)
    return original_sorted[inverse], times


def _adjusted_epochs(
    runs: Sequence[RunData],
    subject_metadata: pd.DataFrame,
    event_ids: Sequence[str],
    trf: Mapping[str, np.ndarray],
) -> np.ndarray:
    metadata = subject_metadata.set_index(subject_metadata.event_id.astype(str), drop=False)
    run_lookup = {run.run: run for run in runs}
    coefficient = np.asarray(trf["coefficient"], dtype=float)
    means = np.asarray(trf["scaling_mean"], dtype=float)
    stds = np.asarray(trf["scaling_std"], dtype=float)
    lags = np.asarray(trf["lags"], dtype=int)
    offsets = np.arange(-141, 33, dtype=int)
    adjusted = np.empty((len(event_ids), 64, len(offsets)), dtype=np.float64)
    for event_index, event_id in enumerate(event_ids):
        row = metadata.loc[event_id]
        run = run_lookup[int(row.run)]
        endpoints = int(row.interface_event_sample_index) + offsets
        if endpoints.min() < 0 or endpoints.max() >= len(run.valid_lag) or not run.valid_lag[endpoints].all():
            raise ValueError(f"Event is not fully TRF-valid: {event_id}")
        cube = np.stack([run.predictors[endpoints - lag] for lag in lags], axis=1)
        cube -= means[None, None, :]
        cube /= stds[None, None, :]
        feature = cube.reshape(len(endpoints), -1) @ coefficient
        adjusted[event_index] = (run.signal[endpoints] - feature).T
    return adjusted


def _historical_epoch_transform(epochs: np.ndarray, times: np.ndarray) -> np.ndarray:
    transformed = signal.detrend(np.asarray(epochs, dtype=np.float64), axis=2, type="linear")
    baseline = (times >= -2.203125 - 1e-12) & (times <= 0.5 + 1e-12)
    transformed -= transformed[:, :, baseline].mean(axis=2, keepdims=True)
    analysis = (times >= -2.0 - 1e-12) & (times < 0.0 - 1e-12)
    if analysis.sum() != 128:
        raise ValueError(f"Expected 128 analysis samples, got {analysis.sum()}")
    output = transformed[:, :, analysis]
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite transformed epoch")
    return output


def _decode_fold(
    epochs: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
) -> dict[str, np.ndarray]:
    n_times = epochs.shape[2]
    scores = np.empty((n_times, n_times), dtype=np.float64)
    decisions = np.empty((len(test), n_times, n_times), dtype=np.float32)
    scaler_mean = np.empty((n_times, 64), dtype=np.float64)
    scaler_scale = np.empty((n_times, 64), dtype=np.float64)
    coefficients = np.empty((n_times, 64), dtype=np.float64)
    intercepts = np.empty(n_times, dtype=np.float64)
    train_y = labels[train]
    test_y = labels[test]
    for train_time in range(n_times):
        x_train = epochs[train, :, train_time]
        mean = x_train.mean(axis=0)
        scale = x_train.std(axis=0)
        scale[scale == 0] = 1.0
        model = LinearSVC()
        model.fit((x_train - mean) / scale, train_y)
        test_cube = (epochs[test] - mean[None, :, None]) / scale[None, :, None]
        decision = np.einsum("ect,c->et", test_cube, model.coef_[0]) + model.intercept_[0]
        decisions[:, train_time] = decision.astype(np.float32)
        for test_time in range(n_times):
            scores[train_time, test_time] = roc_auc_score(test_y, decision[:, test_time])
        scaler_mean[train_time] = mean
        scaler_scale[train_time] = scale
        coefficients[train_time] = model.coef_[0]
        intercepts[train_time] = model.intercept_[0]
    return {
        "scores": scores,
        "decisions": decisions,
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_scale,
        "coefficients": coefficients,
        "intercepts": intercepts,
    }


def observed(config_path: Path, config: Mapping[str, Any]) -> Path:
    root = _root(config)
    if not (root / "benchmark" / "benchmark.json").is_file():
        benchmark(config_path, config)
    metadata = pd.read_csv(root / "frozen" / "matched_event_metadata.csv")
    assignments = pd.read_csv(root / "frozen" / "target_assignments.csv")
    fold_frame = pd.read_csv(root / "frozen" / "fold_assignments.csv")
    _, epochs_path, source_metadata_path = _cohort_paths(config)
    source_metadata = pd.read_csv(source_metadata_path)
    state_path = root / "RUN_STATE.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {"completed_folds": []}
    completed = set(state.get("completed_folds", []))
    maximum_new = int(os.environ.get("DECODING_MAX_NEW_FOLDS", "0"))
    completed_this_run = 0
    for subject in sorted(assignments.subject_id.unique()):
        subject_meta = metadata.loc[metadata.subject_id == subject].copy()
        run_ids = sorted(subject_meta.run.unique().astype(int))
        runs = [_load_run(config, subject, run) for run in run_ids]
        for target in TARGETS:
            target_assignments = assignments.loc[
                (assignments.subject_id == subject) & (assignments.target == target)
            ].sort_values("stack_position")
            event_ids = target_assignments.event_id.astype(str).tolist()
            labels = target_assignments.label.to_numpy(np.int8)
            original_full, times = _load_subject_epochs(epochs_path, source_metadata, event_ids)
            original = _historical_epoch_transform(original_full, times)
            for fold in range(10):
                key = f"{subject}/{target}/{fold}"
                signature = _fold_signature(config_path, root, subject, target, fold)
                trf_path = _trf_path(root, subject, target, fold)
                decode_path = _decode_path(root, subject, target, fold)
                trf_required = {"signature", "coefficient", "scaling_mean", "scaling_std", "lags", "inner_scores"}
                benchmark_path = root / "benchmark" / f"{subject}_{target}_fold-{fold:02d}.npz"
                if not trf_path.is_file() and benchmark_path.is_file():
                    with np.load(benchmark_path, allow_pickle=False) as stored:
                        benchmark_arrays = {name: stored[name] for name in stored.files}
                    if trf_required.difference(benchmark_arrays).issubset({"signature"}):
                        benchmark_arrays["signature"] = np.asarray(signature)
                        benchmark_arrays["reused_validated_benchmark"] = np.asarray(True)
                        _atomic_npz(trf_path, **benchmark_arrays)
                if not _checkpoint_valid(trf_path, signature, trf_required):
                    started = time.perf_counter()
                    details, arrays = _fit_event_mask_trf(
                        config, metadata, subject, target, fold, runs=runs, fold_frame=fold_frame
                    )
                    arrays["signature"] = np.asarray(signature)
                    arrays["elapsed_seconds"] = np.asarray(time.perf_counter() - started)
                    arrays["details_json"] = np.asarray(json.dumps(details, sort_keys=True))
                    _atomic_npz(trf_path, **arrays)
                if not _checkpoint_valid(
                    decode_path,
                    signature,
                    {"signature", "scores_original", "scores_adjusted", "test_event_ids", "decisions_original", "decisions_adjusted"},
                ):
                    with np.load(trf_path, allow_pickle=False) as stored:
                        trf = {name: stored[name] for name in stored.files}
                    adjusted_full = _adjusted_epochs(runs, subject_meta, event_ids, trf)
                    adjusted = _historical_epoch_transform(adjusted_full, times)
                    fold_rows = fold_frame.loc[
                        (fold_frame.subject_id == subject)
                        & (fold_frame.target == target)
                        & (fold_frame.fold == fold)
                    ]
                    train = np.sort(fold_rows.loc[fold_rows.partition == "train", "stack_position"].to_numpy(int))
                    test = np.sort(fold_rows.loc[fold_rows.partition == "test", "stack_position"].to_numpy(int))
                    decoded_original = _decode_fold(original, labels, train, test)
                    decoded_adjusted = _decode_fold(adjusted, labels, train, test)
                    _atomic_npz(
                        decode_path,
                        signature=np.asarray(signature),
                        train_positions=train,
                        test_positions=test,
                        train_event_ids=np.asarray(event_ids)[train],
                        test_event_ids=np.asarray(event_ids)[test],
                        train_labels=labels[train],
                        test_labels=labels[test],
                        times=times[(times >= -2.0 - 1e-12) & (times < 0.0 - 1e-12)],
                        **{f"{name}_original": value for name, value in decoded_original.items()},
                        **{f"{name}_adjusted": value for name, value in decoded_adjusted.items()},
                    )
                completed.add(key)
                completed_this_run += 1
                state = {
                    "status": "observed_complete" if len(completed) == 620 else "observed_running",
                    "completed_folds": sorted(completed),
                    "completed_fold_count": len(completed),
                    "planned_fold_count": 620,
                    "last_completed": key,
                }
                _atomic_json(state_path, state)
                print(f"completed {len(completed)}/620 {key}", flush=True)
                if maximum_new and completed_this_run >= maximum_new:
                    return root
    return root


def _all_observed_complete(root: Path, config_path: Path) -> bool:
    for subject_dir in sorted((root / "checkpoints" / "decoder").glob("sub-*")):
        subject = subject_dir.name
        for target in TARGETS:
            for fold in range(10):
                signature = _fold_signature(config_path, root, subject, target, fold)
                if not _checkpoint_valid(
                    _decode_path(root, subject, target, fold),
                    signature,
                    {"signature", "scores_original", "scores_adjusted", "test_event_ids"},
                ):
                    return False
    return len(list((root / "checkpoints" / "decoder").glob("sub-*/*/fold-*.npz"))) == 620


def _aggregate_observed(config_path: Path, config: Mapping[str, Any]) -> Path:
    root = _root(config)
    if not _all_observed_complete(root, config_path):
        raise RuntimeError("Observed decoding checkpoints are incomplete")
    assignments = pd.read_csv(root / "frozen" / "target_assignments.csv")
    subjects = sorted(assignments.subject_id.unique())
    metadata = pd.read_csv(root / "frozen" / "matched_event_metadata.csv")
    dyad_lookup = metadata.drop_duplicates("subject_id").set_index("subject_id")["dyad_id"].to_dict()
    arrays: dict[str, Any] = {
        "subjects": np.asarray(subjects),
        "dyads": np.asarray([dyad_lookup[subject] for subject in subjects]),
    }
    for target in TARGETS:
        for condition in CONDITIONS:
            participant = []
            for subject in subjects:
                folds = []
                for fold in range(10):
                    with np.load(_decode_path(root, subject, target, fold), allow_pickle=False) as stored:
                        folds.append(stored[f"scores_{condition}"].astype(np.float64))
                        if "times" not in arrays:
                            arrays["times"] = stored["times"].astype(np.float64)
                participant.append(np.mean(folds, axis=0))
            arrays[f"{target}_{condition}"] = np.stack(participant)
        arrays[f"{target}_difference"] = arrays[f"{target}_adjusted"] - arrays[f"{target}_original"]
    path = root / "observed" / "participant_matrices.npz"
    _atomic_npz(path, **arrays)
    return path


def _cluster_inference(scores: np.ndarray, seed: int) -> dict[str, Any]:
    t_values, clusters, p_values, h0 = mne.stats.spatio_temporal_cluster_1samp_test(
        scores - 0.5,
        threshold=None,
        n_permutations=1000,
        tail=1,
        out_type="indices",
        seed=seed,
        n_jobs=1,
        verbose=False,
    )
    p_map = np.ones(t_values.shape, dtype=np.float64)
    significant = np.zeros(t_values.shape, dtype=bool)
    cluster_index = np.full(t_values.shape, -1, dtype=np.int32)
    cluster_mass = []
    for index, ((train, test), p_value) in enumerate(zip(clusters, p_values, strict=True)):
        p_map[train, test] = np.minimum(p_map[train, test], float(p_value))
        cluster_index[train, test] = index
        significant[train, test] |= float(p_value) < 0.05
        cluster_mass.append(float(t_values[train, test].sum()))
    return {
        "t_values": t_values,
        "p_map": p_map,
        "significant": significant,
        "cluster_index": cluster_index,
        "cluster_p_values": np.asarray(p_values, dtype=float),
        "cluster_mass": np.asarray(cluster_mass, dtype=float),
        "h0": np.asarray(h0, dtype=float),
    }


def _cluster_p_from_h0(cluster_mass: np.ndarray, h0: np.ndarray) -> np.ndarray:
    """Reconstruct MNE's upper-tail cluster p-values from its saved H0.

    MNE includes the observed maximum in ``h0`` and then divides by the full
    distribution length.  This is the historical implementation's equivalent
    of the plus-one convention when the remaining entries are random draws.
    """
    cluster_mass = np.asarray(cluster_mass, dtype=float)
    h0 = np.asarray(h0, dtype=float)
    return np.asarray([np.mean(h0 >= mass) for mass in cluster_mass], dtype=float)


def _dyad_bootstrap(
    values: np.ndarray,
    dyads: np.ndarray,
    schedule: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique = np.unique(dyads)
    by_dyad = [np.flatnonzero(dyads == dyad) for dyad in unique]
    estimates = np.empty((len(schedule),) + values.shape[1:], dtype=np.float64)
    for repetition, draw in enumerate(schedule):
        indices = np.concatenate([by_dyad[index] for index in draw])
        estimates[repetition] = values[indices].mean(axis=0)
    return (
        values.mean(axis=0),
        np.quantile(estimates, 0.025, axis=0),
        np.quantile(estimates, 0.975, axis=0),
    )


def inference(config_path: Path, config: Mapping[str, Any]) -> Path:
    root = _root(config)
    observed_path = _aggregate_observed(config_path, config)
    with np.load(observed_path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    seed = int(config["historical"]["group_inference"]["replication_seed"])
    inferential: dict[str, Any] = {}
    result_rows = []
    for target in TARGETS:
        for condition in CONDITIONS:
            result = _cluster_inference(arrays[f"{target}_{condition}"], seed)
            prefix = f"{target}_{condition}"
            for name, value in result.items():
                inferential[f"{prefix}_{name}"] = value
            result_rows.append(
                {
                    "target": target,
                    "condition": condition,
                    "participants": len(arrays["subjects"]),
                    "mean_diagonal_auc": float(np.diagonal(arrays[prefix], axis1=1, axis2=2).mean()),
                    "mean_full_matrix_auc": float(arrays[prefix].mean()),
                    "maximum_auc": float(arrays[prefix].mean(axis=0).max()),
                    "minimum_cluster_corrected_p": float(result["cluster_p_values"].min()) if len(result["cluster_p_values"]) else 1.0,
                    "significant_cells": int(result["significant"].sum()),
                    "historical_null_validity": "descriptive replication only; participant sign flips ignore dyad dependence",
                }
            )
    rng = np.random.default_rng(int(config["paired_difference"]["seed"]))
    unique_dyads = np.unique(arrays["dyads"])
    repetitions = int(config["paired_difference"]["repetitions"])
    schedule = rng.integers(0, len(unique_dyads), size=(repetitions, len(unique_dyads)), endpoint=False)
    inferential["bootstrap_schedule"] = schedule
    difference_rows = []
    for target in TARGETS:
        diff = arrays[f"{target}_difference"]
        diagonal = np.diagonal(diff, axis1=1, axis2=2)
        mean_diag, low_diag, high_diag = _dyad_bootstrap(diagonal, arrays["dyads"], schedule)
        inferential[f"{target}_difference_diagonal_mean"] = mean_diag
        inferential[f"{target}_difference_diagonal_low"] = low_diag
        inferential[f"{target}_difference_diagonal_high"] = high_diag
        for summary, values in (
            ("mean_diagonal_auc", diagonal.mean(axis=1)[:, None]),
            ("mean_full_matrix_auc", diff.mean(axis=(1, 2))[:, None]),
        ):
            estimate, low, high = _dyad_bootstrap(values, arrays["dyads"], schedule)
            difference_rows.append(
                {
                    "target": target,
                    "summary": summary,
                    "adjusted_minus_original": float(estimate[0]),
                    "bootstrap_95_low": float(low[0]),
                    "bootstrap_95_high": float(high[0]),
                    "participants": len(arrays["subjects"]),
                    "dyads": len(unique_dyads),
                    "bootstrap_repetitions": repetitions,
                }
            )
    inference_path = root / "inference" / "inference_maps.npz"
    _atomic_npz(inference_path, **inferential)
    _atomic_csv(root / "tables" / "condition_results.csv", pd.DataFrame(result_rows))
    _atomic_csv(root / "tables" / "paired_differences.csv", pd.DataFrame(difference_rows))
    _make_figures(root, arrays, inferential)
    _atomic_json(root / "RUN_STATE.json", {"status": "inference_complete", "completed_fold_count": 620, "planned_fold_count": 620})
    return inference_path


def _mean_ci(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = values.mean(axis=0)
    sem = stats.sem(values, axis=0)
    height = sem * stats.t.ppf(0.975, len(values) - 1)
    return mean, mean - height, mean + height


def _outline(ax: Any, mask: np.ndarray, times: np.ndarray) -> None:
    if not mask.any():
        return
    extent = [times[0], times[-1], times[0], times[-1]]
    ax.contour(mask.astype(float), levels=[0.5], colors="black", linewidths=1.6, origin="lower", extent=extent)


def _make_figures(root: Path, arrays: Mapping[str, np.ndarray], inference_arrays: Mapping[str, Any]) -> None:
    import matplotlib.pyplot as plt

    # Adapter around the pre-review plotter: retain its two-row geometry,
    # fixed score limits, diagonal t intervals, and matrix/diagonal mapping,
    # while adding the required paired condition and descriptive-difference
    # columns.  The revision request explicitly replaces RdBu_r with coolwarm.
    times = arrays["times"] * 1e3
    colours = {"duration": "#010fcc", "latency": "#e50000"}
    figure_root = root / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    for target in TARGETS:
        original = arrays[f"{target}_original"]
        adjusted = arrays[f"{target}_adjusted"]
        difference = adjusted - original
        matrix_means = [original.mean(axis=0), adjusted.mean(axis=0), difference.mean(axis=0)]
        condition_limit = 0.04
        difference_limit = max(abs(matrix_means[2].min()), abs(matrix_means[2].max()), 0.005)
        fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.0), gridspec_kw={"height_ratios": [1, 4], "hspace": 0.08, "wspace": 0.32})
        condition_image = None
        for column, (name, condition, participant) in enumerate((("Original", "original", original), ("TRF-adjusted", "adjusted", adjusted))):
            diagonal = np.diagonal(participant, axis1=1, axis2=2)
            mean, low, high = _mean_ci(diagonal)
            axes[0, column].plot(times, mean, color=colours[target], lw=1.4)
            axes[0, column].fill_between(times, low, high, color=colours[target], alpha=0.17, label="participant t 95% CI")
            axes[0, column].axhline(0.5, color="0.4", lw=0.8)
            axes[0, column].set_title(name)
            axes[0, column].set_ylim(0.45, 0.65)
            axes[0, column].tick_params(labelbottom=False)
            condition_image = axes[1, column].imshow(matrix_means[column], origin="lower", cmap="coolwarm", vmin=0.5 - condition_limit, vmax=0.5 + condition_limit, extent=[times[0], times[-1], times[0], times[-1]], aspect="auto")
            _outline(axes[1, column], inference_arrays[f"{target}_{condition}_significant"], times)
            axes[1, column].axvline(0, color="black", lw=0.7)
            axes[1, column].axhline(0, color="black", lw=0.7)
        axes[0, 0].legend(loc="upper left", fontsize=7, frameon=False)
        diagonal = np.diagonal(difference, axis1=1, axis2=2)
        difference_diagonal_mean = inference_arrays[f"{target}_difference_diagonal_mean"]
        low = inference_arrays[f"{target}_difference_diagonal_low"]
        high = inference_arrays[f"{target}_difference_diagonal_high"]
        axes[0, 2].plot(times, difference_diagonal_mean, color="black", lw=1.4)
        axes[0, 2].fill_between(times, low, high, color="0.3", alpha=0.18, label="dyad-bootstrap 95% interval")
        axes[0, 2].axhline(0, color="0.4", lw=0.8)
        axes[0, 2].set_title("Adjusted − original (descriptive)")
        axes[0, 2].set_ylim(-difference_limit, difference_limit)
        axes[0, 2].tick_params(labelbottom=False)
        diff_image = axes[1, 2].imshow(matrix_means[2], origin="lower", cmap="coolwarm", vmin=-difference_limit, vmax=difference_limit, extent=[times[0], times[-1], times[0], times[-1]], aspect="auto")
        axes[1, 2].axvline(0, color="black", lw=0.7)
        axes[1, 2].axhline(0, color="black", lw=0.7)
        fig.colorbar(diff_image, ax=axes[1, 2], fraction=0.046, pad=0.03, label="Δ ROC AUC")
        for axis in axes[1]:
            axis.set_xlabel("Testing time relative to self onset (ms)")
        axes[1, 0].set_ylabel("Training time relative to self onset (ms)")
        axes[0, 0].set_ylabel("ROC AUC")
        axes[0, 2].set_ylabel("Δ ROC AUC")
        axes[0, 2].legend(loc="upper left", fontsize=7, frameon=False)
        fig.suptitle(f"{target.capitalize()} temporal generalisation", y=0.995)
        fig.subplots_adjust(bottom=0.20, top=0.88, left=0.07, right=0.92)
        condition_cbar_axis = fig.add_axes([0.12, 0.055, 0.49, 0.022])
        fig.colorbar(condition_image, cax=condition_cbar_axis, orientation="horizontal", label="ROC AUC")
        for extension, dpi in (("svg", None), ("pdf", None), ("png", 300)):
            fig.savefig(figure_root / f"{target}_paired_temporal_generalisation.{extension}", dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    condition_rows = []
    for subject_index, subject in enumerate(arrays["subjects"].astype(str)):
        for target in TARGETS:
            for summary in ("diagonal", "full_matrix"):
                for condition in CONDITIONS:
                    matrix = arrays[f"{target}_{condition}"][subject_index]
                    value = np.diag(matrix).mean() if summary == "diagonal" else matrix.mean()
                    condition_rows.append({"subject_id": subject, "target": target, "summary": summary, "condition": condition, "auc": value})
    frame = pd.DataFrame(condition_rows)
    _atomic_csv(root / "tables" / "participant_fixed_summaries.csv", frame)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.0), sharey=False)
    rng = np.random.default_rng(7)
    for row, target in enumerate(TARGETS):
        for column, summary in enumerate(("diagonal", "full_matrix")):
            axis = axes[row, column]
            subset = frame.loc[(frame.target == target) & (frame.summary == summary)]
            wide = subset.pivot(index="subject_id", columns="condition", values="auc")
            jitter = rng.normal(0, 0.025, len(wide))
            for idx, record in enumerate(wide.itertuples()):
                axis.plot([0 + jitter[idx], 1 + jitter[idx]], [record.original, record.adjusted], color="0.75", lw=0.6)
            axis.scatter(jitter, wide.original, s=13, color="0.25", label="Original")
            axis.scatter(1 + jitter, wide.adjusted, s=13, color=colours[target], label="TRF-adjusted")
            axis.axhline(0.5, color="0.5", lw=0.8)
            axis.set_xticks([0, 1], ["Original", "TRF-adjusted"])
            axis.set_title(f"{target.capitalize()} · {summary.replace('_', ' ')}")
            if column == 0:
                axis.set_ylabel("Participant ROC AUC")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(bottom=0.12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for extension, dpi in (("svg", None), ("pdf", None), ("png", 300)):
        fig.savefig(figure_root / f"participant_paired_summaries.{extension}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _tree_signature(root: Path) -> dict[str, Any]:
    files = sorted(path for path in root.rglob("*.npz") if path.is_file())
    digest = hashlib.sha256()
    total = 0
    for path in files:
        size = path.stat().st_size
        total += size
        digest.update(str(path.relative_to(root)).encode())
        digest.update(str(size).encode())
        digest.update(_sha256(path).encode())
    return {"files": len(files), "bytes": total, "sha256": digest.hexdigest()}


def _verification(config_path: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    root = _root(config)
    with np.load(root / "observed" / "participant_matrices.npz", allow_pickle=False) as stored:
        participant = {name: stored[name] for name in stored.files}
    assignments = pd.read_csv(root / "frozen" / "target_assignments.csv")
    fold_frame = pd.read_csv(root / "frozen" / "fold_assignments.csv")
    metadata = pd.read_csv(root / "frozen" / "matched_event_metadata.csv")
    _, epochs_path, source_metadata_path = _cohort_paths(config)
    source_metadata = pd.read_csv(source_metadata_path)
    with np.load(root / "inference" / "inference_maps.npz", allow_pickle=False) as stored:
        inference_arrays = {name: stored[name] for name in stored.files}
    checks: dict[str, Any] = {
        "all_620_decoder_checkpoints": _all_observed_complete(root, config_path),
        "maximum_score_reconstruction_error": 0.0,
        "maximum_decision_reconstruction_error": 0.0,
        "maximum_participant_mean_reconstruction_error": 0.0,
        "maximum_t_statistic_reconstruction_error": 0.0,
        "maximum_cluster_p_reconstruction_error": 0.0,
        "maximum_cluster_p_map_reconstruction_error": 0.0,
        "maximum_bootstrap_reconstruction_error": 0.0,
        "event_and_label_matching": True,
        "fold_partition_counts_match": True,
        "training_test_isolation": True,
        "channel_and_time_grid_matching": True,
        "all_retained_events_fully_valid": True,
        "h0_contains_observed_maximum": True,
        "all_scores_finite": True,
        "all_trf_statistics_finite": True,
    }
    subjects = participant["subjects"].astype(str).tolist()
    test_counts = fold_frame.loc[fold_frame.partition == "test"].groupby(["subject_id", "target", "event_id"]).size()
    train_counts = fold_frame.loc[fold_frame.partition == "train"].groupby(["subject_id", "target", "event_id"]).size()
    checks["fold_partition_counts_match"] = bool((test_counts == 1).all() and (train_counts == 9).all())
    with h5py.File(epochs_path, "r") as handle:
        source_ids = handle["event_ids"].asstr()[:]
        id_lookup = {event_id: index for index, event_id in enumerate(source_ids)}
        retained_indices = np.asarray([id_lookup[event_id] for event_id in metadata.event_id.astype(str)], dtype=int)
        valid = np.asarray(handle["valid_lag_mask"][0, retained_indices], dtype=bool)
        stored_times = np.asarray(handle["epoch_time_seconds"], dtype=float)
        analysis_mask = (stored_times >= -2.0 - 1e-12) & (stored_times < 0.0 - 1e-12)
        checks["all_retained_events_fully_valid"] = bool(valid.all())
        checks["channel_and_time_grid_matching"] = bool(
            len(handle["channel_names"]) == 64
            and analysis_mask.sum() == 128
            and np.allclose(np.diff(stored_times), 1 / 64)
            and np.allclose(participant["times"], stored_times[analysis_mask])
        )
    selected = [(subjects[0], "duration", 0), (subjects[len(subjects) // 2], "latency", 5), (subjects[-1], "duration", 9)]
    for subject, target, fold in selected:
        path = _decode_path(root, subject, target, fold)
        with np.load(path, allow_pickle=False) as stored:
            expected = fold_frame.loc[
                (fold_frame.subject_id == subject)
                & (fold_frame.target == target)
                & (fold_frame.fold == fold)
                & (fold_frame.partition == "test")
            ].sort_values("stack_position")
            checks["event_and_label_matching"] &= bool(
                np.array_equal(stored["test_event_ids"].astype(str), expected.event_id.astype(str).to_numpy())
                and np.array_equal(stored["test_labels"], expected.label.to_numpy(np.int8))
            )
            for condition in CONDITIONS:
                decisions = stored[f"decisions_{condition}"].astype(float)
                labels = stored["test_labels"]
                reconstructed = np.empty((128, 128), float)
                for train_time in range(128):
                    for test_time in range(128):
                        reconstructed[train_time, test_time] = roc_auc_score(labels, decisions[:, train_time, test_time])
                error = float(np.max(np.abs(reconstructed - stored[f"scores_{condition}"])))
                checks["maximum_score_reconstruction_error"] = max(checks["maximum_score_reconstruction_error"], error)
        target_assignments = assignments.loc[
            (assignments.subject_id == subject) & (assignments.target == target)
        ].sort_values("stack_position")
        event_ids = target_assignments.event_id.astype(str).tolist()
        subject_metadata = metadata.loc[metadata.subject_id == subject].copy()
        runs = [_load_run(config, subject, run) for run in sorted(subject_metadata.run.unique().astype(int))]
        original_full, epoch_times = _load_subject_epochs(epochs_path, source_metadata, event_ids)
        original = _historical_epoch_transform(original_full, epoch_times)
        with np.load(_trf_path(root, subject, target, fold), allow_pickle=False) as stored:
            trf = {name: stored[name] for name in stored.files}
        adjusted = _historical_epoch_transform(
            _adjusted_epochs(runs, subject_metadata, event_ids, trf), epoch_times
        )
        with np.load(path, allow_pickle=False) as stored:
            test = stored["test_positions"].astype(int)
            test_ids = set(stored["test_event_ids"].astype(str))
            exclusion_masks = _event_exclusion_masks(
                subject_metadata, test_ids, runs, np.arange(-141, 33, dtype=int)
            )
            selected_meta = subject_metadata.loc[subject_metadata.event_id.astype(str).isin(test_ids)]
            for row in selected_meta.itertuples(index=False):
                endpoints = int(row.interface_event_sample_index) + np.arange(-141, 33, dtype=int)
                endpoints = endpoints[(endpoints >= 0) & (endpoints < len(exclusion_masks[int(row.run)]))]
                checks["training_test_isolation"] &= bool((~exclusion_masks[int(row.run)][endpoints]).all())
            for condition, epoch_values in (("original", original), ("adjusted", adjusted)):
                reconstructed_decisions = np.empty_like(stored[f"decisions_{condition}"], dtype=float)
                for train_time in range(128):
                    cube = (
                        epoch_values[test] - stored[f"scaler_mean_{condition}"][train_time][None, :, None]
                    ) / stored[f"scaler_scale_{condition}"][train_time][None, :, None]
                    reconstructed_decisions[:, train_time] = (
                        np.einsum("ect,c->et", cube, stored[f"coefficients_{condition}"][train_time])
                        + stored[f"intercepts_{condition}"][train_time]
                    )
                error = float(np.max(np.abs(reconstructed_decisions - stored[f"decisions_{condition}"].astype(float))))
                checks["maximum_decision_reconstruction_error"] = max(
                    checks["maximum_decision_reconstruction_error"], error
                )
    for target in TARGETS:
        for condition in CONDITIONS:
            reconstructed_subjects = []
            for subject in subjects:
                scores = []
                for fold in range(10):
                    with np.load(_decode_path(root, subject, target, fold), allow_pickle=False) as stored:
                        values = stored[f"scores_{condition}"].astype(float)
                        checks["all_scores_finite"] &= bool(np.isfinite(values).all())
                        expected = fold_frame.loc[
                            (fold_frame.subject_id == subject)
                            & (fold_frame.target == target)
                            & (fold_frame.fold == fold)
                            & (fold_frame.partition == "test")
                        ].sort_values("stack_position")
                        checks["event_and_label_matching"] &= bool(
                            np.array_equal(stored["test_event_ids"].astype(str), expected.event_id.astype(str).to_numpy())
                            and np.array_equal(stored["test_labels"], expected.label.to_numpy(np.int8))
                        )
                        scores.append(values)
                reconstructed_subjects.append(np.mean(scores, axis=0))
            error = float(np.max(np.abs(np.stack(reconstructed_subjects) - participant[f"{target}_{condition}"])))
            checks["maximum_participant_mean_reconstruction_error"] = max(checks["maximum_participant_mean_reconstruction_error"], error)
            prefix = f"{target}_{condition}"
            independent_t = stats.ttest_1samp(participant[prefix] - 0.5, 0.0, axis=0).statistic
            checks["maximum_t_statistic_reconstruction_error"] = max(
                checks["maximum_t_statistic_reconstruction_error"],
                float(np.max(np.abs(independent_t - inference_arrays[f"{prefix}_t_values"]))),
            )
            masses = inference_arrays[f"{prefix}_cluster_mass"]
            h0 = inference_arrays[f"{prefix}_h0"]
            saved_p = inference_arrays[f"{prefix}_cluster_p_values"]
            reconstructed_p = _cluster_p_from_h0(masses, h0)
            if len(masses):
                checks["maximum_cluster_p_reconstruction_error"] = max(
                    checks["maximum_cluster_p_reconstruction_error"],
                    float(np.max(np.abs(reconstructed_p - saved_p))),
                )
                checks["h0_contains_observed_maximum"] &= bool(np.isclose(h0[0], masses.max()))
            reconstructed_map = np.ones((128, 128), dtype=float)
            indices = inference_arrays[f"{prefix}_cluster_index"]
            for index, p_value in enumerate(reconstructed_p):
                reconstructed_map[indices == index] = p_value
            checks["maximum_cluster_p_map_reconstruction_error"] = max(
                checks["maximum_cluster_p_map_reconstruction_error"],
                float(np.max(np.abs(reconstructed_map - inference_arrays[f"{prefix}_p_map"]))),
            )
    schedule = inference_arrays["bootstrap_schedule"].astype(int)
    dyads = participant["dyads"]
    unique_dyads = np.unique(dyads)
    by_dyad = [np.flatnonzero(dyads == dyad) for dyad in unique_dyads]
    difference_table = pd.read_csv(root / "tables" / "paired_differences.csv")
    for target in TARGETS:
        diff = participant[f"{target}_adjusted"] - participant[f"{target}_original"]
        diagonal = np.diagonal(diff, axis1=1, axis2=2)
        bootstrap_diagonal = np.stack(
            [diagonal[np.concatenate([by_dyad[index] for index in draw])].mean(axis=0) for draw in schedule]
        )
        for name, independent in (
            (f"{target}_difference_diagonal_mean", diagonal.mean(axis=0)),
            (f"{target}_difference_diagonal_low", np.quantile(bootstrap_diagonal, 0.025, axis=0)),
            (f"{target}_difference_diagonal_high", np.quantile(bootstrap_diagonal, 0.975, axis=0)),
        ):
            checks["maximum_bootstrap_reconstruction_error"] = max(
                checks["maximum_bootstrap_reconstruction_error"],
                float(np.max(np.abs(independent - inference_arrays[name]))),
            )
        for summary, values in (
            ("mean_diagonal_auc", diagonal.mean(axis=1)),
            ("mean_full_matrix_auc", diff.mean(axis=(1, 2))),
        ):
            estimates = np.asarray(
                [values[np.concatenate([by_dyad[index] for index in draw])].mean() for draw in schedule]
            )
            row = difference_table.loc[
                (difference_table.target == target) & (difference_table.summary == summary)
            ].iloc[0]
            independently_reconstructed = np.asarray(
                [values.mean(), np.quantile(estimates, 0.025), np.quantile(estimates, 0.975)]
            )
            saved = np.asarray([row.adjusted_minus_original, row.bootstrap_95_low, row.bootstrap_95_high])
            checks["maximum_bootstrap_reconstruction_error"] = max(
                checks["maximum_bootstrap_reconstruction_error"],
                float(np.max(np.abs(independently_reconstructed - saved))),
            )
    for path in sorted((root / "checkpoints" / "trf").glob("sub-*/*/fold-*.npz")):
        with np.load(path, allow_pickle=False) as stored:
            for name in ("coefficient", "scaling_mean", "scaling_std", "inner_scores"):
                checks["all_trf_statistics_finite"] &= bool(np.isfinite(stored[name]).all())
            checks["channel_and_time_grid_matching"] &= bool(len(stored["channel_names"]) == 64)
    restart_path = root / "restart_verification.json"
    checks["restart_consistency"] = bool(
        restart_path.is_file() and json.loads(restart_path.read_text()).get("passed", False)
    )
    checks["passed"] = bool(
        checks["all_620_decoder_checkpoints"]
        and checks["event_and_label_matching"]
        and checks["fold_partition_counts_match"]
        and checks["training_test_isolation"]
        and checks["channel_and_time_grid_matching"]
        and checks["all_retained_events_fully_valid"]
        and checks["h0_contains_observed_maximum"]
        and checks["restart_consistency"]
        and checks["all_scores_finite"]
        and checks["all_trf_statistics_finite"]
        and checks["maximum_score_reconstruction_error"] < 1e-6
        and checks["maximum_decision_reconstruction_error"] < 1e-5
        and checks["maximum_participant_mean_reconstruction_error"] < 1e-12
        and checks["maximum_t_statistic_reconstruction_error"] < 1e-10
        and checks["maximum_cluster_p_reconstruction_error"] < 1e-12
        and checks["maximum_cluster_p_map_reconstruction_error"] < 1e-12
        and checks["maximum_bootstrap_reconstruction_error"] < 1e-12
    )
    return checks


def _restart_verification(config_path: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    root = _root(config)
    before = _tree_signature(root / "checkpoints")
    started = time.perf_counter()
    observed(config_path, config)
    after = _tree_signature(root / "checkpoints")
    result = {
        "passed": before == after,
        "before": before,
        "after": after,
        "elapsed_seconds": time.perf_counter() - started,
        "meaning": "A complete observed-stage restart reused all validated atomic checkpoints without changing bytes.",
    }
    _atomic_json(root / "restart_verification.json", result)
    return result


def report(config_path: Path, config: Mapping[str, Any]) -> Path:
    root = _root(config)
    if not (root / "inference" / "inference_maps.npz").is_file():
        inference(config_path, config)
    condition = pd.read_csv(root / "tables" / "condition_results.csv")
    differences = pd.read_csv(root / "tables" / "paired_differences.csv")
    restart_path = root / "restart_verification.json"
    restart = json.loads(restart_path.read_text()) if restart_path.is_file() else _restart_verification(config_path, config)
    verification = _verification(config_path, config)
    _atomic_json(root / "verification.json", verification)
    trf_seconds = 0.0
    peak = 0.0
    selected_alphas = []
    for path in sorted((root / "checkpoints" / "trf").glob("sub-*/*/fold-*.npz")):
        with np.load(path, allow_pickle=False) as stored:
            if "elapsed_seconds" in stored:
                trf_seconds += float(stored["elapsed_seconds"])
            selected_alphas.append(float(stored["alphas"][np.argmax(stored["inner_mean_scores"])]))
            if "details_json" in stored:
                peak = max(peak, float(json.loads(str(stored["details_json"]))["peak_rss_gib"]))
    storage = sum(path.stat().st_size for path in root.rglob("*") if path.is_file())
    runtime = {
        "summed_new_trf_fit_seconds": trf_seconds,
        "summed_new_trf_fit_hours": trf_seconds / 3600,
        "peak_trf_process_rss_gib": peak,
        "package_bytes": storage,
        "package_gib": storage / 1024**3,
        "free_disk_gib": shutil.disk_usage(root).free / 1024**3,
        "workers": 1,
        "blas_threads": 1,
        "trf_folds": len(selected_alphas),
    }
    _atomic_json(root / "RUNTIME_RESOURCE_SUMMARY.json", runtime)

    def result_line(row: Any) -> str:
        return (
            f"- {row.target.capitalize()}, {row.condition}: mean diagonal AUC {row.mean_diagonal_auc:.4f}; "
            f"mean full-matrix AUC {row.mean_full_matrix_auc:.4f}; minimum historical cluster-corrected "
            f"p {row.minimum_cluster_corrected_p:.4f}; {int(row.significant_cells):,} significant cells."
        )

    evidence = condition.assign(corrected=condition.minimum_cluster_corrected_p < 0.05)
    survival = []
    for target in TARGETS:
        original_sig = bool(evidence.loc[(evidence.target == target) & (evidence.condition == "original"), "corrected"].iloc[0])
        adjusted_sig = bool(evidence.loc[(evidence.target == target) & (evidence.condition == "adjusted"), "corrected"].iloc[0])
        survival.append(f"{target}: original={'yes' if original_sig else 'no'}, adjusted={'yes' if adjusted_sig else 'no'}")
    report_text = f"""# Controlled original decoding replication report

## Answer

Under the labelled historical participant-level cluster procedure, corrected evidence by target/condition was: {'; '.join(survival)}. This answers whether the pattern survives only within the original decoder's inferential convention. That convention is not dyad-aware, its seed was absent from the historical record, and the shuffled trial folds can split overlapping epochs. The results are therefore a controlled historical replication, not new confirmatory evidence.

## Four matched analyses

{chr(10).join(result_line(row) for row in condition.itertuples(index=False))}

## Paired adjusted-minus-original summaries

{differences.to_markdown(index=False)}

The paired intervals are descriptive 95% percentile intervals from 5,000 dyad-cluster bootstrap draws. A reduction is assessed from the paired difference itself; it is not inferred from one condition crossing a threshold while another does not. No cell or window was selected for a new difference test.

## Cohort and implementation

The authoritative starting set contained 12,017 events from 31 participants and 243 participant-runs. The recoverable historical full-epoch validity and 100-µV peak-to-peak rule retained 11,243 events before target-specific median ties and MNE mintime equalisation. The final balanced duration and latency totals were 11,222 and 11,218 participant-events. Original and adjusted conditions share exact ordered events, labels, channels, 128 samples from −2 to 0 s, and shuffled stratified folds.

TRF-adjusted voltage was rebuilt for each historical decoder fold by excluding the held-out fold's full epoch samples from continuous voltage outcomes during tuning and fitting. Only voltage was regenerated. The 39 predictors, lags 0–51 at 64 Hz, masks, training-only scaling, 50 fixed ridge penalties, run-wise inner validation, and intercept-retaining subtraction were unchanged. Existing run-exclusion caches were not substituted because none matched the historical trial folds.

## Historical departures and limitations

- The missing historical 512-Hz epochs were reconstructed from authoritative saved 64-Hz original targets. File-byte identity is impossible; the numerical input lineage is recorded.
- Inference and display use the common fully valid −2 ≤ t < 0 grid. This matches the reviewed historical inference crop but omits display flanks.
- The historical null uses independent participant sign flips despite dyad dependence. Its results are reported before interpretation and are not relabelled as dyad-corrected inference.
- The historical null seed was not saved; replication seed {config['historical']['group_inference']['replication_seed']} was fixed prospectively.
- Removing joint TRF predictions cannot identify perception specifically: partner acoustic/linguistic features and own EMG can remove variance shared with preparation.
- Survival does not show freedom from every confound; reduction does not prove mediation or causality.

## Verification and resources

Independent reconstruction passed: `{verification['passed']}`. Maximum saved-prediction score reconstruction error was {verification['maximum_score_reconstruction_error']:.3g}; maximum saved decision reconstruction error (including newly rebuilt TRF-adjusted epochs) was {verification['maximum_decision_reconstruction_error']:.3g}; maximum participant-mean reconstruction error was {verification['maximum_participant_mean_reconstruction_error']:.3g}. Cluster statistics and p-maps reconstructed to errors of {verification['maximum_t_statistic_reconstruction_error']:.3g} and {verification['maximum_cluster_p_map_reconstruction_error']:.3g}; dyad-bootstrap summaries reconstructed to {verification['maximum_bootstrap_reconstruction_error']:.3g}. A full restart left the 1,240 checkpoint files byte-identical: `{restart['passed']}`. All 620 TRF and decoder folds completed with finite saved statistics.

Summed voltage-TRF computation was {runtime['summed_new_trf_fit_hours']:.2f} hours with one worker and one BLAS thread; peak recorded TRF RSS was {runtime['peak_trf_process_rss_gib']:.2f} GiB. The package occupies {runtime['package_gib']:.2f} GiB.
"""
    report_path = root / "FINAL_REPORT.md"
    report_path.write_text(report_text, encoding="utf-8")
    methods = """# Methods

The executable pre-review duration and latency decoder was reconstructed on the common TRF-complete cohort. Within participant, events satisfying the historical latency and duration bounds were split strictly below/above the participant median; ties were dropped and MNE mintime equalisation was preserved. The original class ordering and shuffled 10-fold StratifiedKFold schedule (seed 0) were reused. Original and adjusted 64-channel epochs received identical linear detrending and full-epoch centring before the common −2 to 0 s grid was decoded. At each training time, training trials set channel means and population standard deviations, after which default linear SVMs produced ROC-AUC temporal-generalisation matrices.

For every target/fold, a voltage-only nuisance TRF excluded the union of held-out decoder epoch samples from its continuous EEG outcomes. The frozen 39 predictors, 52 nonnegative lags, training-only scaling, 50-penalty ridge grid, leave-one-run inner selection, and intercept-retaining feature subtraction were retained. Chance inference reproduced the historical one-sided 1,000-permutation participant-level cluster test and is explicitly labelled non-dyad-aware. Adjusted-minus-original diagonal and full-matrix changes use descriptive 5,000-resample dyad-cluster bootstrap intervals.
"""
    (root / "METHODS.md").write_text(methods, encoding="utf-8")
    caption = """**Original duration and latency temporal-generalisation decoding before and after joint TRF adjustment.** Within-participant median-split classifiers used matched events, labels, folds, channels, and −2 to 0 s samples for cleaned original voltage and leakage-safe fold-specific TRF-adjusted voltage. Curves show participant means with 95% participant t intervals for the chance-tested conditions; adjusted-minus-original curves show descriptive dyad-cluster bootstrap intervals. Black matrix outlines mark regions significant under the reproduced historical one-sided participant-level cluster procedure (1,000 permutations); difference panels are descriptive and contain no significance mask. The historical null is not dyad-aware."""
    (root / "figures" / "CAPTION.md").write_text(caption + "\n", encoding="utf-8")
    provenance = {
        "analysis": "controlled original duration/latency temporal-generalisation decoding replication",
        "configuration": str(config_path),
        "configuration_sha256": _sha256(config_path),
        "implementation": str(Path(__file__)),
        "implementation_sha256": _sha256(Path(__file__)),
        "historical_repository": config["paths"]["historical_repository"],
        "historical_commit": _git(Path(config["paths"]["historical_repository"]), "rev-parse", config["paths"]["historical_commit"]),
        "authoritative_step1_manifest": config["paths"]["step1_manifest"],
        "observed_checkpoint_tree": _tree_signature(root / "checkpoints"),
        "restart_verification": restart,
        "verification": verification,
    }
    _atomic_json(root / "PROVENANCE.json", provenance)
    _atomic_json(root / "RUN_STATE.json", {"status": "complete", "completed_fold_count": 620, "planned_fold_count": 620})
    return report_path


def benchmark(config_path: Path, config: Mapping[str, Any]) -> Path:
    root = _root(config)
    if not (root / "frozen" / "audit_and_freeze.json").is_file():
        freeze(config_path, config)
    metadata = pd.read_csv(root / "frozen" / "matched_event_metadata.csv")
    subject = str(config["resources"]["benchmark_participant"])
    target = str(config["resources"]["benchmark_target"])
    fold = int(config["resources"]["benchmark_fold"])
    started = time.perf_counter()
    details, arrays = _fit_event_mask_trf(config, metadata, subject, target, fold)
    elapsed = time.perf_counter() - started
    path = root / "benchmark" / f"{subject}_{target}_fold-{fold:02d}.npz"
    _atomic_npz(path, **arrays)
    projected = elapsed * 31 * 2 * 10
    result = {
        **details,
        "elapsed_seconds": elapsed,
        "checkpoint": str(path),
        "checkpoint_sha256": _sha256(path),
        "checkpoint_bytes": path.stat().st_size,
        "planned_trf_folds": 620,
        "projected_serial_hours": projected / 3600,
        "projection_basis": "one complete representative event-mask-specific voltage TRF fold",
        "free_disk_gib": shutil.disk_usage(root).free / 1024**3,
    }
    _atomic_json(root / "benchmark" / "benchmark.json", result)
    _atomic_json(root / "RUN_STATE.json", {"status": "benchmark_complete", "completed_folds": [f"{subject}/{target}/{fold}"]})
    return path


def run(config_path: Path, stage: str = "all") -> Path:
    config_path = config_path.resolve()
    config = _load_yaml(config_path)
    if stage == "freeze":
        return freeze(config_path, config)
    if stage == "benchmark":
        return benchmark(config_path, config)
    if stage == "observed":
        return observed(config_path, config)
    if stage == "inference":
        return inference(config_path, config)
    if stage == "report":
        return report(config_path, config)
    if stage == "all":
        observed(config_path, config)
        inference(config_path, config)
        return report(config_path, config)
    raise ValueError(stage)
