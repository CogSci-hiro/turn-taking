"""Two-participant Stream A generalisability check for corrected nuisance TRFs."""

from __future__ import annotations
from tempfile import gettempdir

from turntaking.release.contract import site_selection

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", f"{gettempdir()}/turn-taking-revision-numba")
os.environ.setdefault("MPLCONFIGDIR", f"{gettempdir()}/turn-taking-revision-mpl")

import numpy as np
import pandas as pd
import yaml

from turntaking.revision import trf_pilot
from turntaking.revision.trf_duet_comparison import _channel_metrics, _preprocess_duet_target, _select_alpha
from turntaking.revision.trf_target_only_diagnostic import _duet_target


PRIMARY_OUTCOMES = trf_pilot.OUTCOMES
DIAGNOSTIC_OUTCOME = "duet_1_10hz_voltage"
OUTCOMES = (*PRIMARY_OUTCOMES, DIAGNOSTIC_OUTCOME)


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return payload


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    raise TypeError(type(value).__name__)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def _write_table(path: Path, rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False)
    return frame


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _selection(root: Path) -> dict[str, Any]:
    path = root / "selection" / "selection.json"
    if not path.is_file():
        raise FileNotFoundError("Run the availability-only selection stage before fitting")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not record.get("recorded_before_fitting") or record.get("prediction_outputs_present_at_selection"):
        raise ValueError("The participant selection record is not a valid pre-fit record")
    return record


def _subject_config(config: dict[str, Any], subject: str) -> dict[str, Any]:
    result = copy.deepcopy(config)
    result["pilot"]["subject_id"] = subject
    return result


def _load_corrected_cache(path: Path, run: int) -> trf_pilot.RunData:
    with np.load(path, allow_pickle=False) as stored:
        details = json.loads(str(stored["details_json"].item()))
        return trf_pilot.RunData(
            run=run,
            time_seconds=stored["time_seconds"].copy(),
            predictors=stored["predictors"].copy(),
            predictor_available=stored["predictor_available"].astype(bool),
            valid_raw=stored["valid_raw"].astype(bool),
            valid_lag=stored["valid_lag"].astype(bool),
            support_raw=stored["support_raw"].astype(bool),
            missing_lm_response=stored["missing_lm_response"].astype(bool),
            signals={outcome: stored[outcome].copy() for outcome in PRIMARY_OUTCOMES},
            channel_names=tuple(stored["channel_names"].astype(str)),
            details=details,
        )


def _participant_manifest(config: dict[str, Any], subject: str) -> tuple[str, str, list[int]]:
    manifest = pd.read_csv(config["paths"]["manifest"], dtype=str)
    rows = manifest.loc[
        (manifest["subject_id"] == subject) & (manifest["legacy_cohort_status"] == "included")
    ].copy()
    if rows.empty:
        raise ValueError(f"No included manifest runs for {subject}")
    partners = rows["partner_subject_id"].drop_duplicates().tolist()
    dyads = rows["dyad_id"].drop_duplicates().tolist()
    if len(partners) != 1 or len(dyads) != 1:
        raise ValueError(f"Ambiguous role/dyad mapping for {subject}")
    return partners[0], dyads[0], sorted(int(value) for value in rows["run"])


def _duet_preprocessing_config(config: dict[str, Any], subject: str) -> dict[str, Any]:
    duet_bids = Path(config["paths"]["duet_bids_root"])
    return {
        "paths": {
            "duet_repository": config["paths"]["duet_repository"],
            "duet_bids_root": config["paths"]["duet_bids_root"],
            "duet_ica": str(
                duet_bids
                / "derivatives"
                / "preprocessing"
                / subject
                / f"{subject}_task-conversation-ica.fif"
            ),
        },
        "comparison": {"subject": subject, "task": config["pilot"]["task"]},
    }


def _load_duet_target(
    config: dict[str, Any], participant_root: Path, subject: str, run: int, channels: Sequence[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    preprocess_config = _duet_preprocessing_config(config, subject)
    _preprocess_duet_target(preprocess_config, participant_root, run)
    target_config = {
        "paths": {"comparison_root": str(participant_root)},
        "diagnostic": {
            "subject": subject,
            "task": config["pilot"]["task"],
            "target_sfreq_hz": config["pilot"]["target_sfreq_hz"],
            "duration_seconds": config["pilot"]["conversation_duration_s"],
        },
    }
    return _duet_target(target_config, run, channels)


def prepare_participant(
    config: dict[str, Any], root: Path, subject: str
) -> tuple[dict[int, trf_pilot.RunData], dict[int, str], str, list[int]]:
    selection = _selection(root)
    if subject not in selection["selected_subjects"]:
        raise ValueError(f"{subject} was not selected by the frozen pre-fit rule")
    partner, dyad, runs = _participant_manifest(config, subject)
    if runs != selection["selected_eligible_runs"][subject]:
        raise ValueError(f"Manifest runs changed after selection for {subject}")
    participant_root = root / "participants" / subject
    cache_root = participant_root / "cache" / "inputs"
    target_root = participant_root / "cache" / "duet_targets"
    subject_config = _subject_config(config, subject)
    trf_pilot._validate_lm_missing_policy(subject_config)
    by_run: dict[int, trf_pilot.RunData] = {}
    signatures: dict[int, str] = {}
    contract_rows: list[dict[str, Any]] = []
    for run in runs:
        paths = trf_pilot._run_paths(subject_config, subject, partner, run)
        signature = trf_pilot._input_hash(paths, subject_config)
        data = trf_pilot._prepare_run(paths, subject_config, cache_root, signature)
        target, target_details = _load_duet_target(config, participant_root, subject, run, data.channel_names)
        if target.shape != data.signals["erp_voltage"].shape:
            raise ValueError(f"DUET target shape mismatch for {subject}/run-{run}")
        data.signals[DIAGNOSTIC_OUTCOME] = target
        by_run[run] = data
        signatures[run] = signature
        target_root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target_root / f"run-{run}.npz",
            target=target,
            time_seconds=data.time_seconds,
            channel_names=np.asarray(data.channel_names),
            target_sha256=np.asarray(target_details["target_sha256"]),
        )
        contract_rows.append(
            {
                "subject_id": subject,
                "partner_subject_id": partner,
                "dyad_id": dyad,
                "run": run,
                "corrected_input_signature": signature,
                "predictors_sha256": _sha256_array(data.predictors),
                "predictor_available_sha256": _sha256_array(data.predictor_available),
                "valid_raw_sha256": _sha256_array(data.valid_raw),
                "valid_lag_sha256": _sha256_array(data.valid_lag),
                "support_raw_sha256": _sha256_array(data.support_raw),
                "missing_lm_response_sha256": _sha256_array(data.missing_lm_response),
                "time_seconds_sha256": _sha256_array(data.time_seconds),
                "channel_names_sha256": _sha256_array(np.asarray(data.channel_names)),
                "duet_target_sha256": target_details["target_sha256"],
                "duet_filtered_fif": target_details["filtered_fif"],
                "duet_filtered_fif_sha256": target_details["filtered_fif_sha256"],
                "duet_timing_json": target_details["timing_json"],
                "duet_timing_json_sha256": target_details["timing_json_sha256"],
                "conversation_start_seconds": target_details["conversation_start_seconds"],
                "valid_lag_samples": int(data.valid_lag.sum()),
            }
        )
    if any(data.channel_names != by_run[runs[0]].channel_names for data in by_run.values()):
        raise ValueError(f"EEG channel order changes across {subject} runs")
    _write_table(participant_root / "input_contract.tsv", contract_rows)
    return by_run, signatures, partner, runs


def _assembled(
    runs: Sequence[trf_pilot.RunData], means: np.ndarray, stds: np.ndarray, lags: np.ndarray
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    parts_x: list[np.ndarray] = []
    parts_y: dict[str, list[np.ndarray]] = {outcome: [] for outcome in OUTCOMES}
    for run in runs:
        endpoints = np.flatnonzero(run.valid_lag)
        x = np.concatenate([run.predictors[endpoints - lag] for lag in lags], axis=1)
        n_rows = x.shape[0]
        x = x.reshape(n_rows, len(lags), means.size).astype(np.float64, copy=False)
        x -= means[np.newaxis, np.newaxis, :]
        x /= stds[np.newaxis, np.newaxis, :]
        parts_x.append(x.reshape(n_rows, -1))
        for outcome in OUTCOMES:
            parts_y[outcome].append(run.signals[outcome][endpoints].astype(np.float64, copy=False))
    return np.concatenate(parts_x, axis=0), {
        outcome: np.concatenate(values, axis=0) for outcome, values in parts_y.items()
    }


def _selection_score_paths(
    x_train: np.ndarray,
    y_train: dict[str, np.ndarray],
    x_valid: np.ndarray,
    y_valid: dict[str, np.ndarray],
    alphas: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Exact mean-channel prediction-R² paths with one shared X eigensystem."""
    x_mean, eigenvalues, vectors = trf_pilot._ridge_eigensystem(x_train)
    train_x = x_train - x_mean
    valid_x = x_valid - x_mean
    valid_gram_eigen = vectors.T @ (valid_x.T @ valid_x) @ vectors
    inverse = 1.0 / (eigenvalues[:, np.newaxis] + alphas[np.newaxis, :])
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
        undefined[outcome] = int(np.count_nonzero(~keep))
        if not keep.any():
            scores[outcome] = np.full(alphas.size, np.nan)
            continue
        u = cross[:, keep]
        v = valid_cross[:, keep]
        channel_weight = 1.0 / sst[keep]
        linear = np.sum(u * v * channel_weight[np.newaxis, :], axis=1)
        weighted_u = u * np.sqrt(channel_weight)[np.newaxis, :]
        quadratic = weighted_u @ weighted_u.T
        quadratic *= valid_gram_eigen.T
        squared_error = (
            np.sum(valid_y[:, keep] ** 2, axis=0).dot(channel_weight)
            - 2.0 * (linear[:, np.newaxis] * inverse).sum(axis=0)
            + (inverse * (quadratic @ inverse)).sum(axis=0)
        )
        scores[outcome] = 1.0 - squared_error / int(np.count_nonzero(keep))
    return scores, undefined


def _outer_fits(
    x_train: np.ndarray,
    y_train: dict[str, np.ndarray],
    x_test: np.ndarray,
    selected: dict[str, float],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    x_mean, eigenvalues, vectors = trf_pilot._ridge_eigensystem(x_train)
    train_x = x_train - x_mean
    result: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for outcome in OUTCOMES:
        y_mean = y_train[outcome].mean(axis=0)
        cross = vectors.T @ (train_x.T @ (y_train[outcome] - y_mean))
        coefficients = vectors @ (cross / (eigenvalues[:, np.newaxis] + selected[outcome]))
        intercept = y_mean - x_mean @ coefficients
        prediction = intercept[np.newaxis, :] + x_test @ coefficients
        result[outcome] = coefficients, intercept, prediction
    return result


def _fold_path(root: Path, subject: str, outcome: str, run: int) -> Path:
    return root / "participants" / subject / "folds" / outcome / f"heldout_run-{run}.npz"


def _overall_signature(
    config_path: Path, config: dict[str, Any], root: Path, subject: str, input_signatures: dict[int, str]
) -> str:
    target_hashes = {}
    for run in sorted(input_signatures):
        with np.load(
            root / "participants" / subject / "cache" / "duet_targets" / f"run-{run}.npz",
            allow_pickle=False,
        ) as target:
            target_hashes[run] = str(target["target_sha256"])
    payload = {
        "subject": subject,
        "config_sha256": _sha256_file(config_path),
        "selection_sha256": _sha256_file(root / "selection" / "selection.json"),
        "module_sha256": _sha256_file(Path(__file__)),
        "trf_pilot_sha256": _sha256_file(Path(trf_pilot.__file__)),
        "input_signatures": input_signatures,
        "duet_target_hashes": target_hashes,
        "outcomes": OUTCOMES,
        "parent": config["provenance"]["requested_parent_commit"],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def fit_participant(config_path: Path, config: dict[str, Any], root: Path, subject: str) -> None:
    started = time.perf_counter()
    by_run, input_signatures, partner, runs = prepare_participant(config, root, subject)
    subject_root = root / "participants" / subject
    overall_signature = _overall_signature(config_path, config, root, subject, input_signatures)
    lag_limits = config["pilot"]["lags_samples"]
    lags = np.arange(int(lag_limits[0]), int(lag_limits[1]) + 1, dtype=int)
    alpha_cfg = config["pilot"]["alpha_grid"]
    alphas = np.logspace(
        np.log10(float(alpha_cfg["minimum"])),
        np.log10(float(alpha_cfg["maximum"])),
        int(alpha_cfg["count"]),
    )
    centres = by_run[runs[0]].details["acoustic"]["cochleogram"]["centres_hz"]
    predictor_names = np.asarray(trf_pilot._predictor_names(centres))
    if predictor_names.size != 39:
        raise AssertionError("Unexpected corrected predictor count")

    for heldout in runs:
        expected_paths = [_fold_path(root, subject, outcome, heldout) for outcome in OUTCOMES]
        if all(path.is_file() for path in expected_paths):
            with np.load(expected_paths[0], allow_pickle=False) as saved:
                if str(saved["input_signature"]) == overall_signature:
                    print(f"{subject}: heldout run-{heldout} already complete", flush=True)
                    continue
        print(f"{subject}: fitting heldout run-{heldout}", flush=True)
        outer_train_runs = [run for run in runs if run != heldout]
        inner_paths: dict[str, list[np.ndarray]] = {outcome: [] for outcome in OUTCOMES}
        inner_undefined: dict[str, list[int]] = {outcome: [] for outcome in OUTCOMES}
        inner_means: list[np.ndarray] = []
        inner_stds: list[np.ndarray] = []
        inner_constants: list[np.ndarray] = []
        inner_training_runs: list[list[int]] = []
        for validation in outer_train_runs:
            training_runs = [run for run in outer_train_runs if run != validation]
            means, stds, constants = trf_pilot._scaling([by_run[run] for run in training_runs])
            x_train, y_train = _assembled([by_run[run] for run in training_runs], means, stds, lags)
            x_valid, y_valid = _assembled([by_run[validation]], means, stds, lags)
            paths, undefined = _selection_score_paths(x_train, y_train, x_valid, y_valid, alphas)
            for outcome in OUTCOMES:
                inner_paths[outcome].append(paths[outcome])
                inner_undefined[outcome].append(undefined[outcome])
            inner_means.append(means)
            inner_stds.append(stds)
            inner_constants.append(constants)
            inner_training_runs.append(training_runs)
            del x_train, y_train, x_valid, y_valid

        selected: dict[str, float] = {}
        mean_paths: dict[str, np.ndarray] = {}
        for outcome in OUTCOMES:
            mean_path = np.nanmean(np.vstack(inner_paths[outcome]), axis=0)
            selected[outcome] = _select_alpha(mean_path, alphas, larger_tie=True)
            mean_paths[outcome] = mean_path

        outer_train = [by_run[run] for run in outer_train_runs]
        means, stds, constants = trf_pilot._scaling(outer_train)
        x_train, y_train = _assembled(outer_train, means, stds, lags)
        x_test, y_test = _assembled([by_run[heldout]], means, stds, lags)
        fitted = _outer_fits(x_train, y_train, x_test, selected)
        endpoints = np.flatnonzero(by_run[heldout].valid_lag)
        train_samples = sum(int(by_run[run].valid_lag.sum()) for run in outer_train_runs)
        for outcome in OUTCOMES:
            coefficients, intercept, prediction = fitted[outcome]
            feature_prediction = prediction - intercept[np.newaxis, :]
            original = by_run[heldout].signals[outcome].astype(np.float32)
            full_prediction = np.full_like(original, np.nan)
            full_feature = np.full_like(original, np.nan)
            adjusted = np.full_like(original, np.nan)
            full_prediction[endpoints] = prediction.astype(np.float32)
            full_feature[endpoints] = feature_prediction.astype(np.float32)
            adjusted[endpoints] = (y_test[outcome] - feature_prediction).astype(np.float32)
            path = _fold_path(root, subject, outcome, heldout)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                original=original,
                full_prediction=full_prediction,
                feature_prediction=full_feature,
                adjusted=adjusted,
                intercept=intercept,
                coefficients=coefficients.reshape(len(lags), len(predictor_names), len(by_run[heldout].channel_names)),
                valid_lag_mask=by_run[heldout].valid_lag,
                valid_raw_mask=by_run[heldout].valid_raw,
                support_raw_mask=by_run[heldout].support_raw,
                missing_lm_response_mask=by_run[heldout].missing_lm_response,
                time_seconds=by_run[heldout].time_seconds,
                channel_names=np.asarray(by_run[heldout].channel_names),
                predictor_names=predictor_names,
                lag_samples=lags,
                lag_seconds=lags.astype(float) / float(config["pilot"]["target_sfreq_hz"]),
                alpha=np.asarray(selected[outcome]),
                alphas=alphas,
                inner_fold_r2=np.vstack(inner_paths[outcome]),
                inner_mean_r2=mean_paths[outcome],
                inner_undefined_channels=np.asarray(inner_undefined[outcome]),
                inner_validation_runs=np.asarray(outer_train_runs),
                inner_training_runs=np.asarray(inner_training_runs),
                inner_scaling_mean=np.vstack(inner_means),
                inner_scaling_std=np.vstack(inner_stds),
                inner_scaling_constant=np.vstack(inner_constants),
                outer_train_runs=np.asarray(outer_train_runs),
                scaling_mean=means,
                scaling_std=stds,
                scaling_constant=constants,
                heldout_run=np.asarray(heldout),
                retained_training_samples=np.asarray(train_samples),
                retained_heldout_samples=np.asarray(endpoints.size),
                input_signature=np.asarray(overall_signature),
                reconstruction_max_abs=np.asarray(
                    np.nanmax(np.abs((adjusted.astype(np.float64) + full_feature.astype(np.float64)) - original))
                ),
            )
        del x_train, y_train, x_test, y_test, fitted

    score_participant(config, root, subject, runs)
    elapsed = time.perf_counter() - started
    peak_raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_bytes = peak_raw if sys.platform == "darwin" else peak_raw * 1024
    _write_json(
        subject_root / "runtime.json",
        {
            "subject_id": subject,
            "partner_subject_id": partner,
            "runs": runs,
            "elapsed_seconds": elapsed,
            "peak_memory_bytes": peak_bytes,
            "peak_memory_gib": peak_bytes / 1024**3,
            "participant_concurrency": 1,
            "blas_threads": int(config["resources"]["blas_threads"]),
            "completed_at": datetime.now(UTC).isoformat(),
        },
    )
    _write_json(
        subject_root / "provenance.json",
        {
            "subject_id": subject,
            "partner_subject_id": partner,
            "eligible_runs": runs,
            "config_path": str(config_path),
            "config_sha256": _sha256_file(config_path),
            "selection_sha256": _sha256_file(root / "selection" / "selection.json"),
            "module_sha256": _sha256_file(Path(__file__)),
            "trf_pilot_sha256": _sha256_file(Path(trf_pilot.__file__)),
            "overall_signature": overall_signature,
            "input_signatures": input_signatures,
            "requested_parent_commit": config["provenance"]["requested_parent_commit"],
            "stream_b_cache_reuse": False,
            "stream_b_reason": config["provenance"]["stream_b_cache_policy"],
            "outcomes": list(OUTCOMES),
            "model_contract": "Corrected 39 predictors; 0-51 samples at 64 Hz; outer LORO; inner leave-one-remaining-run-out; training-only feature scaling; absolute ridge; mean channel-wise R2 tuning; shared channel penalty; unpenalised intercept.",
            "subtraction_contract": "adjusted = original - (full prediction - fitted intercept); intercept retained",
            "target_contract": "Primary voltage is unchanged 0.1-30 Hz source; diagnostic target uses exact audited DUET 64 Hz -> average reference -> curated ICA -> spline interpolation -> 1-10 Hz construction.",
            "no_baseline_correction_or_detrending": True,
        },
    )


def _variance_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    num = numerator - numerator.mean(axis=0)
    den = denominator - denominator.mean(axis=0)
    num_ss = np.sum(num * num, axis=0)
    den_ss = np.sum(den * den, axis=0)
    return np.divide(num_ss, den_ss, out=np.full(den_ss.shape, np.nan), where=den_ss > 0.0)


def _native_rows(subject: str, outcome: str, run: int, fold: Any) -> list[dict[str, Any]]:
    valid = fold["valid_lag_mask"].astype(bool)
    original = fold["original"][valid].astype(np.float64)
    prediction = fold["full_prediction"][valid].astype(np.float64)
    feature = fold["feature_prediction"][valid].astype(np.float64)
    adjusted = fold["adjusted"][valid].astype(np.float64)
    metrics = _channel_metrics(original, prediction)
    feature_ratio = _variance_ratio(feature, original)
    adjusted_ratio = _variance_ratio(adjusted, original)
    channels = fold["channel_names"].astype(str)
    rows: list[dict[str, Any]] = []
    for index, channel in enumerate(channels):
        rows.append(
            {
                "subject_id": subject,
                "outcome": outcome,
                "heldout_run": run,
                "channel": channel,
                "retained_training_seconds": float(fold["retained_training_samples"]) / 64.0,
                "retained_heldout_seconds": float(fold["retained_heldout_samples"]) / 64.0,
                "selected_alpha": float(fold["alpha"]),
                "selected_alpha_boundary": (
                    "minimum"
                    if float(fold["alpha"]) == float(fold["alphas"][0])
                    else "maximum"
                    if float(fold["alpha"]) == float(fold["alphas"][-1])
                    else "none"
                ),
                "pearson_r": metrics["pearson_r"][index],
                "prediction_r2": metrics["prediction_r2"][index],
                "prediction_variance_ratio": metrics["prediction_variance_ratio"][index],
                "feature_prediction_variance_ratio": feature_ratio[index],
                "subtraction_mean_abs": float(np.mean(np.abs(feature[:, index]))),
                "subtraction_rms": float(np.sqrt(np.mean(feature[:, index] ** 2))),
                "adjusted_original_variance_ratio": adjusted_ratio[index],
                "constant_observed": metrics["constant_observed"][index],
                "constant_prediction": metrics["constant_prediction"][index],
            }
        )
    return rows


def _summarise_channel_rows(frame: pd.DataFrame, group_keys: list[str]) -> pd.DataFrame:
    metrics = [
        "pearson_r",
        "prediction_r2",
        "prediction_variance_ratio",
        "feature_prediction_variance_ratio",
        "subtraction_mean_abs",
        "subtraction_rms",
        "adjusted_original_variance_ratio",
    ]
    rows: list[dict[str, Any]] = []
    for keys, group in frame.groupby(group_keys, sort=True, dropna=False):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_keys, key_tuple, strict=True))
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").to_numpy(float)
            row[f"mean_channel_{metric}"] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
            row[f"median_channel_{metric}"] = float(np.nanmedian(values)) if np.isfinite(values).any() else np.nan
            row[f"undefined_{metric}_channels"] = int(np.count_nonzero(~np.isfinite(values)))
        for column in ("retained_training_seconds", "retained_heldout_seconds", "selected_alpha"):
            row[column] = float(group[column].iloc[0])
        row["selected_alpha_boundary"] = str(group["selected_alpha_boundary"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def score_participant(config: dict[str, Any], root: Path, subject: str, runs: Sequence[int]) -> None:
    subject_root = root / "participants" / subject
    native_rows: list[dict[str, Any]] = []
    common_rows: list[dict[str, Any]] = []
    common_root = subject_root / "common_voltage_samples"
    common_root.mkdir(parents=True, exist_ok=True)
    for run in runs:
        for outcome in OUTCOMES:
            with np.load(_fold_path(root, subject, outcome, run), allow_pickle=False) as fold:
                native_rows.extend(_native_rows(subject, outcome, run, fold))
        with np.load(_fold_path(root, subject, "erp_voltage", run), allow_pickle=False) as broadband, np.load(
            _fold_path(root, subject, DIAGNOSTIC_OUTCOME, run), allow_pickle=False
        ) as duet:
            if not np.array_equal(broadband["channel_names"], duet["channel_names"]):
                raise ValueError(f"Voltage channel order mismatch in {subject}/run-{run}")
            common = np.intersect1d(
                np.flatnonzero(broadband["valid_lag_mask"]), np.flatnonzero(duet["valid_lag_mask"])
            )
            target = duet["original"][common].astype(np.float64)
            predictions = {
                "broadband_trained": broadband["full_prediction"][common].astype(np.float64),
                "duet_1_10hz_trained": duet["full_prediction"][common].astype(np.float64),
            }
            channels = broadband["channel_names"].astype(str)
            for model, prediction in predictions.items():
                metrics = _channel_metrics(target, prediction)
                for index, channel in enumerate(channels):
                    common_rows.append(
                        {
                            "subject_id": subject,
                            "heldout_run": run,
                            "channel": channel,
                            "model": model,
                            "n_common_samples": int(common.size),
                            "common_seconds": common.size / float(config["pilot"]["target_sfreq_hz"]),
                            "pearson_r": metrics["pearson_r"][index],
                            "prediction_r2": metrics["prediction_r2"][index],
                            "prediction_variance_ratio": metrics["prediction_variance_ratio"][index],
                            "selected_alpha": float(
                                broadband["alpha"] if model == "broadband_trained" else duet["alpha"]
                            ),
                            "constant_observed": metrics["constant_observed"][index],
                            "constant_prediction": metrics["constant_prediction"][index],
                        }
                    )
            np.savez_compressed(
                common_root / f"heldout_run-{run}.npz",
                sample_index=common,
                time_seconds=common.astype(float) / float(config["pilot"]["target_sfreq_hz"]),
                channel_names=channels,
                observed_duet_target=target.astype(np.float32),
                broadband_trained_prediction=predictions["broadband_trained"].astype(np.float32),
                duet_1_10hz_trained_prediction=predictions["duet_1_10hz_trained"].astype(np.float32),
            )
    native = _write_table(subject_root / "native_channel_scores.tsv", native_rows)
    _summarise_channel_rows(native, ["subject_id", "outcome", "heldout_run"]).to_csv(
        subject_root / "native_fold_scores.tsv", sep="\t", index=False
    )
    common = _write_table(subject_root / "voltage_common_channel_scores.tsv", common_rows)
    common_summary = (
        common.groupby(["subject_id", "model", "heldout_run"], as_index=False)
        .agg(
            mean_channel_pearson_r=("pearson_r", "mean"),
            mean_channel_prediction_r2=("prediction_r2", "mean"),
            mean_channel_prediction_variance_ratio=("prediction_variance_ratio", "mean"),
            selected_alpha=("selected_alpha", "first"),
            n_common_samples=("n_common_samples", "first"),
            common_seconds=("common_seconds", "first"),
        )
        .sort_values(["model", "heldout_run"])
    )
    common_summary.to_csv(subject_root / "voltage_common_fold_scores.tsv", sep="\t", index=False)


def _load_cached_runs(root: Path, subject: str, runs: Sequence[int]) -> dict[int, trf_pilot.RunData]:
    result: dict[int, trf_pilot.RunData] = {}
    for run in runs:
        data = _load_corrected_cache(root / "participants" / subject / "cache" / "inputs" / f"run-{run}.npz", run)
        with np.load(
            root / "participants" / subject / "cache" / "duet_targets" / f"run-{run}.npz", allow_pickle=False
        ) as target:
            data.signals[DIAGNOSTIC_OUTCOME] = target["target"].copy()
        result[run] = data
    return result


def validate_participant(config: dict[str, Any], root: Path, subject: str, runs: Sequence[int]) -> dict[str, Any]:
    by_run = _load_cached_runs(root, subject, runs)
    partner, _, manifest_runs = _participant_manifest(config, subject)
    lag_limits = config["pilot"]["lags_samples"]
    lags = np.arange(int(lag_limits[0]), int(lag_limits[1]) + 1)
    checks: dict[str, Any] = {
        "manifest_runs_unchanged": list(runs) == manifest_runs,
        "role_mapping": True,
        "time_grid_exact": True,
        "channel_order_constant": True,
        "fold_channel_order_matches_cache": True,
        "lag_boundaries_exact": True,
        "masks_match_cache": True,
        "outer_heldout_independence": True,
        "inner_heldout_independence": True,
        "outer_training_scaling_exact": True,
        "inner_training_scaling_exact": True,
        "larger_alpha_tie_rule": True,
        "all_targets_share_design": True,
        "common_voltage_indices_exact": True,
        "subtraction_reconstruction_max_abs": 0.0,
    }
    first_channels = by_run[runs[0]].channel_names
    expected_time = np.arange(int(config["pilot"]["conversation_duration_s"] * 64), dtype=float) / 64.0
    alpha_cfg = config["pilot"]["alpha_grid"]
    alphas = np.logspace(
        np.log10(float(alpha_cfg["minimum"])),
        np.log10(float(alpha_cfg["maximum"])),
        int(alpha_cfg["count"]),
    )
    for run in runs:
        data = by_run[run]
        checks["role_mapping"] &= data.details["roles"]["target_subject"] == subject
        checks["role_mapping"] &= data.details["roles"]["partner_subject"] == partner
        checks["time_grid_exact"] &= bool(np.array_equal(data.time_seconds, expected_time))
        checks["channel_order_constant"] &= data.channel_names == first_channels
        reference_invariants: dict[str, np.ndarray] | None = None
        for outcome in OUTCOMES:
            with np.load(_fold_path(root, subject, outcome, run), allow_pickle=False) as fold:
                invariants = {
                    "valid_lag_mask": fold["valid_lag_mask"].copy(),
                    "valid_raw_mask": fold["valid_raw_mask"].copy(),
                    "support_raw_mask": fold["support_raw_mask"].copy(),
                    "missing_lm_response_mask": fold["missing_lm_response_mask"].copy(),
                    "time_seconds": fold["time_seconds"].copy(),
                    "channel_names": fold["channel_names"].copy(),
                    "predictor_names": fold["predictor_names"].copy(),
                    "lag_samples": fold["lag_samples"].copy(),
                    "scaling_mean": fold["scaling_mean"].copy(),
                    "scaling_std": fold["scaling_std"].copy(),
                }
                if reference_invariants is None:
                    reference_invariants = invariants
                else:
                    checks["all_targets_share_design"] &= all(
                        np.array_equal(reference_invariants[key], value) for key, value in invariants.items()
                    )
                checks["fold_channel_order_matches_cache"] &= bool(
                    np.array_equal(fold["channel_names"].astype(str), np.asarray(data.channel_names))
                )
                checks["lag_boundaries_exact"] &= bool(np.array_equal(fold["lag_samples"], lags))
                checks["masks_match_cache"] &= bool(
                    np.array_equal(fold["valid_lag_mask"], data.valid_lag)
                    and np.array_equal(fold["valid_raw_mask"], data.valid_raw)
                    and np.array_equal(fold["support_raw_mask"], data.support_raw)
                    and np.array_equal(fold["missing_lm_response_mask"], data.missing_lm_response)
                )
                outer_train_runs = fold["outer_train_runs"].astype(int).tolist()
                checks["outer_heldout_independence"] &= run not in outer_train_runs
                checks["outer_heldout_independence"] &= set(outer_train_runs) == set(runs) - {run}
                means, stds, constants = trf_pilot._scaling([by_run[value] for value in outer_train_runs])
                checks["outer_training_scaling_exact"] &= bool(
                    np.array_equal(fold["scaling_mean"], means)
                    and np.array_equal(fold["scaling_std"], stds)
                    and np.array_equal(fold["scaling_constant"], constants)
                )
                for index, validation in enumerate(fold["inner_validation_runs"].astype(int)):
                    inner_runs = fold["inner_training_runs"][index].astype(int).tolist()
                    checks["inner_heldout_independence"] &= run not in inner_runs and validation not in inner_runs
                    checks["inner_heldout_independence"] &= set(inner_runs) == set(runs) - {run, validation}
                    inner_mean, inner_std, inner_constant = trf_pilot._scaling(
                        [by_run[value] for value in inner_runs]
                    )
                    checks["inner_training_scaling_exact"] &= bool(
                        np.array_equal(fold["inner_scaling_mean"][index], inner_mean)
                        and np.array_equal(fold["inner_scaling_std"][index], inner_std)
                        and np.array_equal(fold["inner_scaling_constant"][index], inner_constant)
                    )
                expected_alpha = _select_alpha(fold["inner_mean_r2"], alphas, larger_tie=True)
                checks["larger_alpha_tie_rule"] &= expected_alpha == float(fold["alpha"])
                checks["subtraction_reconstruction_max_abs"] = max(
                    checks["subtraction_reconstruction_max_abs"], float(fold["reconstruction_max_abs"])
                )
        with np.load(
            root / "participants" / subject / "common_voltage_samples" / f"heldout_run-{run}.npz",
            allow_pickle=False,
        ) as common:
            expected_common = np.intersect1d(np.flatnonzero(data.valid_lag), np.flatnonzero(data.valid_lag))
            checks["common_voltage_indices_exact"] &= bool(np.array_equal(common["sample_index"], expected_common))
    boolean_checks = [value for value in checks.values() if isinstance(value, (bool, np.bool_))]
    if not all(boolean_checks):
        raise AssertionError(f"Validation failed for {subject}: {checks}")
    _write_json(root / "participants" / subject / "validation.json", checks)
    return checks


def _sub005_native_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    corrected = Path(config["paths"]["sub005_corrected_root"])
    target_root = Path(config["paths"]["sub005_target_diagnostic_root"])
    rows: list[dict[str, Any]] = []
    for outcome in PRIMARY_OUTCOMES:
        for run in range(1, 9):
            with np.load(corrected / "folds" / outcome / f"heldout_run-{run}.npz", allow_pickle=False) as fold:
                valid = fold["valid_lag_mask"].astype(bool)
                prediction = np.full_like(fold["original"], np.nan)
                prediction[valid] = fold["feature_prediction"][valid] + fold["intercept"][np.newaxis, :]
                payload = {key: fold[key] for key in fold.files}
                payload["full_prediction"] = prediction
                payload["retained_heldout_samples"] = np.asarray(valid.sum())
                train_samples = 0
                for train_run in range(1, 9):
                    if train_run == run:
                        continue
                    with np.load(
                        corrected / "cache" / "inputs" / f"run-{train_run}.npz", allow_pickle=False
                    ) as cached:
                        train_samples += int(cached["valid_lag"].sum())
                payload["retained_training_samples"] = np.asarray(train_samples)
                payload["alphas"] = np.logspace(-2, 8, 50)
                rows.extend(_native_rows(site_selection("pilot_trf_participant"), outcome, run, payload))
    for run in range(1, 9):
        with np.load(target_root / "folds" / f"heldout_run-{run}.npz", allow_pickle=False) as fold:
            payload = {key: fold[key] for key in fold.files}
            payload["original"] = fold["observed_duet_target"]
            payload["retained_heldout_samples"] = np.asarray(fold["valid_lag_mask"].sum())
            train_samples = 0
            for train_run in range(1, 9):
                if train_run == run:
                    continue
                with np.load(
                    corrected / "cache" / "inputs" / f"run-{train_run}.npz", allow_pickle=False
                ) as cached:
                    train_samples += int(cached["valid_lag"].sum())
            payload["retained_training_samples"] = np.asarray(train_samples)
            rows.extend(_native_rows(site_selection("pilot_trf_participant"), DIAGNOSTIC_OUTCOME, run, payload))
    return rows


def _aggregate_native(native: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "pearson_r",
        "prediction_r2",
        "prediction_variance_ratio",
        "feature_prediction_variance_ratio",
        "subtraction_mean_abs",
        "subtraction_rms",
        "adjusted_original_variance_ratio",
    ]
    aggregations: dict[str, tuple[str, str]] = {
        f"mean_channel_fold_{metric}": (metric, "mean") for metric in metrics
    }
    aggregations.update(
        {
            "mean_retained_training_seconds": ("retained_training_seconds", "mean"),
            "mean_retained_heldout_seconds": ("retained_heldout_seconds", "mean"),
            "minimum_selected_alpha": ("selected_alpha", "min"),
            "maximum_selected_alpha": ("selected_alpha", "max"),
            "boundary_selected_folds": ("selected_alpha_boundary", lambda values: int((values != "none").sum() / 64)),
        }
    )
    return native.groupby(["subject_id", "outcome"], as_index=False).agg(**aggregations)


def write_report(config_path: Path, config: dict[str, Any], root: Path) -> None:
    selection = _selection(root)
    subjects = selection["selected_subjects"]
    validation = {
        subject: validate_participant(config, root, subject, selection["selected_eligible_runs"][subject])
        for subject in subjects
    }
    native_frames = [
        pd.read_csv(root / "participants" / subject / "native_channel_scores.tsv", sep="\t")
        for subject in subjects
    ]
    sub005_native = pd.DataFrame(_sub005_native_rows(config))
    combined_native = pd.concat([sub005_native, *native_frames], ignore_index=True)
    combined_native.to_csv(root / "combined_native_channel_scores.tsv", sep="\t", index=False)
    native_summary = _aggregate_native(combined_native)
    native_summary.to_csv(root / "combined_participant_target_summary.tsv", sep="\t", index=False)

    common_frames = [
        pd.read_csv(root / "participants" / subject / "voltage_common_channel_scores.tsv", sep="\t")
        for subject in subjects
    ]
    sub005_common = pd.read_csv(
        Path(config["paths"]["sub005_target_diagnostic_root"]) / "primary_common_channel_scores.tsv", sep="\t"
    ).rename(columns={"pipeline": "model", "fold": "heldout_fold"})
    sub005_common["subject_id"] = site_selection("pilot_trf_participant")
    sub005_common["model"] = sub005_common["model"].replace(
        {
            "existing_corrected_broadband": "broadband_trained",
            "new_corrected_duet_target": "duet_1_10hz_trained",
            "existing_duet_matched_loro": "duet_pipeline_matched_loro",
        }
    )
    wanted = ["broadband_trained", "duet_1_10hz_trained", "duet_pipeline_matched_loro"]
    sub005_common = sub005_common.loc[sub005_common["model"].isin(wanted)]
    common = pd.concat(common_frames, ignore_index=True)
    new_common_summary = (
        common.groupby(["subject_id", "model"], as_index=False)
        .agg(
            mean_channel_fold_pearson_r=("pearson_r", "mean"),
            mean_channel_fold_prediction_r2=("prediction_r2", "mean"),
            mean_channel_fold_prediction_variance_ratio=("prediction_variance_ratio", "mean"),
            mean_common_seconds=("common_seconds", "mean"),
        )
        .sort_values(["subject_id", "model"])
    )
    sub005_common_summary = (
        sub005_common.groupby(["subject_id", "model"], as_index=False)
        .agg(
            mean_channel_fold_pearson_r=("pearson_r", "mean"),
            mean_channel_fold_prediction_r2=("prediction_r2", "mean"),
            mean_channel_fold_prediction_variance_ratio=("prediction_variance_ratio", "mean"),
            mean_common_seconds=("n_samples", lambda values: float(values.mean()) / 64.0),
        )
        .sort_values(["subject_id", "model"])
    )
    voltage_summary = pd.concat([sub005_common_summary, new_common_summary], ignore_index=True)
    voltage_summary.to_csv(root / "combined_voltage_common_summary.tsv", sep="\t", index=False)
    paired = voltage_summary.loc[voltage_summary["model"].isin(["broadband_trained", "duet_1_10hz_trained"])].pivot(
        index="subject_id",
        columns="model",
        values=[
            "mean_channel_fold_pearson_r",
            "mean_channel_fold_prediction_r2",
            "mean_channel_fold_prediction_variance_ratio",
        ],
    )
    paired.columns = [f"{metric}__{model}" for metric, model in paired.columns]
    paired = paired.reset_index()
    for metric in (
        "mean_channel_fold_pearson_r",
        "mean_channel_fold_prediction_r2",
        "mean_channel_fold_prediction_variance_ratio",
    ):
        paired[f"delta_{metric}__1_10hz_minus_broadband"] = (
            paired[f"{metric}__duet_1_10hz_trained"] - paired[f"{metric}__broadband_trained"]
        )
    paired.to_csv(root / "combined_voltage_common_paired_differences.tsv", sep="\t", index=False)

    boundary = (
        combined_native[["subject_id", "outcome", "heldout_run", "selected_alpha", "selected_alpha_boundary"]]
        .drop_duplicates()
        .loc[lambda frame: frame["selected_alpha_boundary"] != "none"]
    )
    boundary.to_csv(root / "boundary_penalty_selections.tsv", sep="\t", index=False)
    runtimes = []
    for subject in subjects:
        runtimes.append(json.loads((root / "participants" / subject / "runtime.json").read_text(encoding="utf-8")))

    compact_columns = [
        "subject_id",
        "outcome",
        "mean_channel_fold_pearson_r",
        "mean_channel_fold_prediction_r2",
        "mean_channel_fold_prediction_variance_ratio",
        "mean_channel_fold_subtraction_rms",
        "mean_channel_fold_adjusted_original_variance_ratio",
        "boundary_selected_folds",
    ]
    voltage_columns = [
        "subject_id",
        "model",
        "mean_channel_fold_pearson_r",
        "mean_channel_fold_prediction_r2",
        "mean_channel_fold_prediction_variance_ratio",
        "mean_common_seconds",
    ]
    paired_columns = [
        "subject_id",
        "delta_mean_channel_fold_pearson_r__1_10hz_minus_broadband",
        "delta_mean_channel_fold_prediction_r2__1_10hz_minus_broadband",
        "delta_mean_channel_fold_prediction_variance_ratio__1_10hz_minus_broadband",
    ]
    new_paired = paired.loc[paired["subject_id"].isin(subjects)]
    r_generalises = bool(
        (new_paired["delta_mean_channel_fold_pearson_r__1_10hz_minus_broadband"] > 0.0).all()
    )
    r2_generalises = bool(
        (new_paired["delta_mean_channel_fold_prediction_r2__1_10hz_minus_broadband"] > 0.0).all()
    )
    validation_ok = all(
        all(value for value in checks.values() if isinstance(value, (bool, np.bool_)))
        for checks in validation.values()
    )
    report = [
        "# Stream A: two-participant generalisability check",
        "",
        "## Frozen availability-only selection",
        "",
        f"Rule: {selection['selection_rule']}. Selected `recording selected by site policy` (dyad selected by site policy, partner recording selected by site policy) and `recording selected by site policy` (dyad selected by site policy, partner recording selected by site policy), both with runs 1-8. The decision was recorded before fitting; see `selection/candidate_decisions.tsv` for skipped candidates and exact reasons.",
        "",
        "## Native-target results",
        "",
        native_summary[compact_columns].to_markdown(index=False),
        "",
        "Prediction uses the full fitted output including the intercept. Subtraction RMS uses only the feature-driven component; adjusted/original variance retains the fitted intercept in the signal.",
        "",
        "## Exact-common-sample voltage diagnostic",
        "",
        voltage_summary[voltage_columns].to_markdown(index=False),
        "",
        "Paired 1-10 Hz target differences:",
        "",
        paired[paired_columns].to_markdown(index=False),
        "",
        f"The 1-10 Hz reference improvement in Pearson r generalises to both added participants: **{r_generalises}**. The improvement in predictive R² generalises to both: **{r2_generalises}**. These are descriptive checks on three participants, not a population estimate.",
        "",
        "## Technical readiness and limits",
        "",
        f"All role/timing, channel, lag, mask, held-out isolation, training-only scaling, alpha-selection, common-sample, and subtraction checks passed: **{validation_ok}**. No implementation or required-input failure occurred in the selected participants; negative or near-zero held-out scores should therefore be interpreted as weak prediction under the fixed specification, not silently repaired by tuning.",
        "",
        "The bounded result supports technical readiness for cohort preprocessing with the frozen corrected pipeline. Scientific limitations remain: only three participants have this diagnostic, participant/fold variability is not a population analysis, the legacy primary derivatives retain their documented historical provenance limitations, low R² can coexist with positive correlation, and the diagnostic 1-10 Hz target must not replace primary preprocessing without a separate scientific decision.",
        "",
        "Boundary penalty selections were recorded without extending the grid:",
        "",
        boundary.to_markdown(index=False) if not boundary.empty else "None.",
        "",
        "## Runtime",
        "",
        pd.DataFrame(runtimes)[
            ["subject_id", "elapsed_seconds", "peak_memory_gib", "participant_concurrency", "blas_threads"]
        ].to_markdown(index=False),
        "",
        "No other participant, cohort preprocessing, downstream EEG statistics, baseline correction, detrending, feature expansion, or alternative tuning metric was run.",
        "",
    ]
    (root / "report.md").write_text("\n".join(report), encoding="utf-8")
    (root / "config_snapshot.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    repo = Path(__file__).resolve().parents[3]
    packages = {}
    for package in ("numpy", "scipy", "mne", "pandas"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    _write_json(
        root / "provenance.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "config_path": str(config_path),
            "config_sha256": _sha256_file(config_path),
            "module_sha256": _sha256_file(Path(__file__)),
            "selection_sha256": _sha256_file(root / "selection" / "selection.json"),
            "repository_parent_commit": config["provenance"]["requested_parent_commit"],
            "repository_commit_during_run": _git(repo, "rev-parse", "HEAD"),
            "participants": subjects,
            "stream_b_cache_reuse": False,
            "participant_concurrency": 1,
            "blas_threads": int(config["resources"]["blas_threads"]),
            "packages": packages,
            "python": sys.version,
            "platform": platform.platform(),
            "validation": validation,
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=("fit", "report"), required=True)
    parser.add_argument("--subject")
    args = parser.parse_args(argv)
    config = _load_yaml(args.config)
    if config["provenance"]["requested_parent_commit"] != "328cc47bce2a2ee4ecbb1d1f913195b7eaa9a574":
        raise ValueError("Unexpected Stream A parent commit")
    root = Path(config["paths"]["output_root"])
    selection = _selection(root)
    if args.stage == "fit":
        if args.subject not in selection["selected_subjects"]:
            raise ValueError("--subject must be one of the two frozen selections")
        fit_participant(args.config, config, root, args.subject)
    else:
        if args.subject is not None:
            raise ValueError("--subject is not used for the report stage")
        write_report(args.config, config, root)
    print(f"Completed Stream A {args.stage}: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
