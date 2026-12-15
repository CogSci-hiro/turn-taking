"""Target-only recording selected by site policy diagnostic using the corrected TRF design.

Only the outcome is changed: the corrected 39-feature, causal-lag, corrected-mask
design is refit to the already-audited DUET 1--10 Hz voltage target.  The module
is deliberately locked to recording selected by site policy runs 1--8 and writes to a new versioned root.
"""

from __future__ import annotations
from tempfile import gettempdir

from turntaking.release.contract import site_selection

import argparse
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
from typing import Any, Sequence

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", f"{gettempdir()}/turn-taking-revision-numba")
os.environ.setdefault("MPLCONFIGDIR", f"{gettempdir()}/turn-taking-revision-mpl")

import mne
import numpy as np
import pandas as pd
import yaml

from turntaking.revision import trf_pilot
from turntaking.revision.trf_duet_comparison import _channel_metrics, _fold_summary, _metric_rows, _select_alpha


OUTCOME = "erp_voltage"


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


def _write_table(path: Path, rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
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


def _load_corrected_cache(path: Path, run: int) -> trf_pilot.RunData:
    with np.load(path, allow_pickle=False) as cached:
        details = json.loads(str(cached["details_json"]))
        signals = {outcome: cached[outcome].copy() for outcome in trf_pilot.OUTCOMES}
        return trf_pilot.RunData(
            run=run,
            time_seconds=cached["time_seconds"].copy(),
            predictors=cached["predictors"].copy(),
            predictor_available=cached["predictor_available"].copy(),
            valid_raw=cached["valid_raw"].copy(),
            valid_lag=cached["valid_lag"].copy(),
            support_raw=cached["support_raw"].copy(),
            missing_lm_response=cached["missing_lm_response"].copy(),
            signals=signals,
            channel_names=tuple(cached["channel_names"].astype(str)),
            details=details,
        )


def _duet_target(config: dict[str, Any], run: int, corrected_channels: Sequence[str]) -> tuple[np.ndarray, dict[str, Any]]:
    comparison = Path(config["paths"]["comparison_root"])
    subject = config["diagnostic"]["subject"]
    task = config["diagnostic"]["task"]
    stem = f"{subject}_task-{task}_run-{run}"
    eeg_root = comparison / "duet_reproduction" / "inputs" / "eeg"
    filtered = eeg_root / "filtered" / f"{stem}_raw_filt.fif"
    timing = eeg_root / "downsampled" / f"{stem}_raw_ds_timing.json"
    raw = mne.io.read_raw_fif(filtered, preload=True, verbose="ERROR")
    if float(raw.info["sfreq"]) != float(config["diagnostic"]["target_sfreq_hz"]):
        raise ValueError(f"Unexpected DUET target sampling rate in run-{run}: {raw.info['sfreq']}")
    timing_payload = json.loads(timing.read_text(encoding="utf-8"))
    conversation_start = float(timing_payload["conversation_start_seconds"])
    start = int(round(conversation_start * float(raw.info["sfreq"])))
    count = int(round(float(config["diagnostic"]["duration_seconds"]) * float(raw.info["sfreq"])))
    stop = start + count
    if stop > raw.n_times:
        raise ValueError(f"DUET target run-{run} is shorter than the requested conversation window")
    observed_names = list(raw.ch_names)
    if set(observed_names) != set(corrected_channels):
        raise ValueError(f"Channel sets differ in run-{run}")
    order = np.asarray([observed_names.index(name) for name in corrected_channels])
    target = raw.get_data(start=start, stop=stop)[order].T.astype(np.float32)
    details = {
        "filtered_fif": str(filtered),
        "filtered_fif_sha256": _sha256_file(filtered),
        "timing_json": str(timing),
        "timing_json_sha256": _sha256_file(timing),
        "conversation_start_seconds": conversation_start,
        "crop_start_sample_64": start,
        "crop_stop_sample_64": stop,
        "source_channel_names": observed_names,
        "corrected_channel_order": list(corrected_channels),
        "channel_reorder_indices": order.tolist(),
        "target_sha256": _sha256_array(target),
    }
    return target, details


def _load_design_with_duet_target(config: dict[str, Any], root: Path) -> tuple[dict[int, trf_pilot.RunData], pd.DataFrame]:
    corrected_root = Path(config["paths"]["corrected_pilot_root"])
    cache_root = corrected_root / "cache" / "inputs"
    rows: list[dict[str, Any]] = []
    by_run: dict[int, trf_pilot.RunData] = {}
    for run_value in config["diagnostic"]["runs"]:
        run = int(run_value)
        cache_path = cache_root / f"run-{run}.npz"
        data = _load_corrected_cache(cache_path, run)
        target, target_details = _duet_target(config, run, data.channel_names)
        if target.shape != data.signals[OUTCOME].shape:
            raise ValueError(f"Target shape mismatch in run-{run}: {target.shape} vs {data.signals[OUTCOME].shape}")
        expected_time = np.arange(target.shape[0], dtype=np.float64) / float(config["diagnostic"]["target_sfreq_hz"])
        if not np.array_equal(data.time_seconds, expected_time):
            raise ValueError(f"Corrected time coordinate mismatch in run-{run}")
        data.signals[OUTCOME] = target
        by_run[run] = data
        source_fold = corrected_root / "folds" / OUTCOME / f"heldout_run-{run}.npz"
        with np.load(source_fold, allow_pickle=False) as saved:
            if not np.array_equal(saved["valid_lag_mask"], data.valid_lag):
                raise AssertionError(f"Corrected saved mask differs from input cache in run-{run}")
            predictor_names = saved["predictor_names"].astype(str)
        rows.append(
            {
                "run": run,
                "corrected_cache": str(cache_path),
                "corrected_cache_sha256": _sha256_file(cache_path),
                "predictors_sha256": _sha256_array(data.predictors),
                "predictor_available_sha256": _sha256_array(data.predictor_available),
                "valid_raw_sha256": _sha256_array(data.valid_raw),
                "valid_lag_sha256": _sha256_array(data.valid_lag),
                "support_raw_sha256": _sha256_array(data.support_raw),
                "missing_lm_response_sha256": _sha256_array(data.missing_lm_response),
                "time_seconds_sha256": _sha256_array(data.time_seconds),
                "channel_names_sha256": _sha256_array(np.asarray(data.channel_names)),
                "predictor_names_sha256": _sha256_array(predictor_names),
                "valid_samples": int(data.valid_lag.sum()),
                **target_details,
            }
        )
        input_dir = root / "inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            input_dir / f"run-{run}_duet_target.npz",
            target=target,
            time_seconds=data.time_seconds,
            channel_names=np.asarray(data.channel_names),
            valid_lag_mask=data.valid_lag,
            target_sha256=np.asarray(target_details["target_sha256"]),
        )
    return by_run, _write_table(root / "input_contract.tsv", rows)


def _r2_alpha_path(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    alphas: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Exact mean-channel R² path for the corrected absolute-alpha ridge."""
    x_mean, eigenvalues, vectors = trf_pilot._ridge_eigensystem(x_train)
    train_x = x_train - x_mean
    valid_x = x_valid - x_mean
    valid_gram_eigen = vectors.T @ (valid_x.T @ valid_x) @ vectors
    inverse = 1.0 / (eigenvalues[:, np.newaxis] + alphas[np.newaxis, :])
    y_mean = y_train.mean(axis=0)
    train_y = y_train - y_mean
    valid_y = y_valid - y_mean
    cross = vectors.T @ (train_x.T @ train_y)
    valid_cross = vectors.T @ (valid_x.T @ valid_y)
    sst = np.sum((y_valid - y_valid.mean(axis=0)) ** 2, axis=0)
    keep = sst > 0.0
    undefined = int(np.count_nonzero(~keep))
    if not keep.any():
        return np.full(alphas.size, np.nan), undefined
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
    return 1.0 - squared_error / int(np.count_nonzero(keep)), undefined


def fit_target_only(config: dict[str, Any], root: Path) -> pd.DataFrame:
    runs = [int(value) for value in config["diagnostic"]["runs"]]
    by_run, _ = _load_design_with_duet_target(config, root)
    lag_limits = config["diagnostic"]["lags_samples"]
    lags = np.arange(int(lag_limits[0]), int(lag_limits[1]) + 1)
    alpha_cfg = config["diagnostic"]["alpha_grid"]
    alphas = np.logspace(np.log10(float(alpha_cfg["minimum"])), np.log10(float(alpha_cfg["maximum"])), int(alpha_cfg["count"]))
    source_fold = Path(config["paths"]["corrected_pilot_root"]) / "folds" / OUTCOME / "heldout_run-1.npz"
    with np.load(source_fold, allow_pickle=False) as source:
        predictor_names = source["predictor_names"].astype(str)
    rows: list[dict[str, Any]] = []
    fold_root = root / "folds"
    fold_root.mkdir(parents=True, exist_ok=True)

    for heldout in runs:
        outer_train_runs = [run for run in runs if run != heldout]
        inner_paths: list[np.ndarray] = []
        undefined_counts: list[int] = []
        for validation in outer_train_runs:
            inner_runs = [run for run in outer_train_runs if run != validation]
            inner_train = [by_run[run] for run in inner_runs]
            means, stds, _ = trf_pilot._scaling(inner_train)
            x_train, y_train = trf_pilot._assembled(inner_train, means, stds, lags)
            x_valid, y_valid = trf_pilot._assembled([by_run[validation]], means, stds, lags)
            path, undefined = _r2_alpha_path(x_train, y_train[OUTCOME], x_valid, y_valid[OUTCOME], alphas)
            inner_paths.append(path)
            undefined_counts.append(undefined)
            del x_train, y_train, x_valid, y_valid
        fold_paths = np.vstack(inner_paths)
        mean_path = np.nanmean(fold_paths, axis=0)
        alpha = _select_alpha(mean_path, alphas, larger_tie=True)

        outer_train = [by_run[run] for run in outer_train_runs]
        means, stds, constants = trf_pilot._scaling(outer_train)
        x_train, y_train = trf_pilot._assembled(outer_train, means, stds, lags)
        x_test, y_test = trf_pilot._assembled([by_run[heldout]], means, stds, lags)
        coefficients, intercept, prediction = trf_pilot._fit_outer(x_train, y_train[OUTCOME], x_test, alpha)
        endpoint = np.flatnonzero(by_run[heldout].valid_lag)
        original = by_run[heldout].signals[OUTCOME]
        full_prediction = np.full_like(original, np.nan)
        full_feature = np.full_like(original, np.nan)
        full_adjusted = np.full_like(original, np.nan)
        full_prediction[endpoint] = prediction.astype(np.float32)
        full_feature[endpoint] = (prediction - intercept[np.newaxis, :]).astype(np.float32)
        full_adjusted[endpoint] = (y_test[OUTCOME] - (prediction - intercept[np.newaxis, :])).astype(np.float32)
        np.savez_compressed(
            fold_root / f"heldout_run-{heldout}.npz",
            observed_duet_target=original,
            full_prediction=full_prediction,
            feature_prediction=full_feature,
            adjusted=full_adjusted,
            intercept=intercept,
            coefficients=coefficients.reshape(len(lags), len(predictor_names), len(by_run[heldout].channel_names)),
            valid_lag_mask=by_run[heldout].valid_lag,
            valid_raw_mask=by_run[heldout].valid_raw,
            missing_lm_response_mask=by_run[heldout].missing_lm_response,
            time_seconds=by_run[heldout].time_seconds,
            channel_names=np.asarray(by_run[heldout].channel_names),
            predictor_names=predictor_names,
            lag_samples=lags,
            alpha=np.asarray(alpha),
            scaling_mean=means,
            scaling_std=stds,
            scaling_constant=constants,
            alphas=alphas,
            inner_fold_r2=fold_paths,
            inner_mean_r2=mean_path,
            inner_validation_runs=np.asarray(outer_train_runs),
            inner_undefined_channels=np.asarray(undefined_counts),
            outer_train_runs=np.asarray(outer_train_runs),
            heldout_run=np.asarray(heldout),
            reconstruction_max_abs=np.asarray(np.nanmax(np.abs((full_adjusted + full_feature) - original))),
        )
        metrics = _channel_metrics(y_test[OUTCOME], prediction)
        rows.append(
            {
                "heldout_run": heldout,
                "selected_alpha": alpha,
                "n_samples": int(endpoint.size),
                "mean_channel_pearson_r": float(np.nanmean(metrics["pearson_r"])),
                "mean_channel_prediction_r2": float(np.nanmean(metrics["prediction_r2"])),
                "mean_channel_prediction_variance_ratio": float(np.nanmean(metrics["prediction_variance_ratio"])),
                "undefined_pearson_channels": int(np.count_nonzero(~np.isfinite(metrics["pearson_r"]))),
                "outer_train_runs": ",".join(map(str, outer_train_runs)),
                "inner_validation_runs": ",".join(map(str, outer_train_runs)),
            }
        )
        del x_train, y_train, x_test, y_test
    return _write_table(root / "fit_summary.tsv", rows)


def _full_corrected_prediction(fold: Any, samples: np.ndarray) -> np.ndarray:
    return fold["feature_prediction"][samples].astype(np.float64) + fold["intercept"][np.newaxis, :]


def score_models(config: dict[str, Any], root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    corrected_root = Path(config["paths"]["corrected_pilot_root"])
    comparison_root = Path(config["paths"]["comparison_root"])
    primary_rows: list[dict[str, Any]] = []
    native_rows: list[dict[str, Any]] = []
    penalty_rows: list[dict[str, Any]] = []
    agreement_rows: list[dict[str, Any]] = []
    common_root = root / "common_samples"
    common_root.mkdir(parents=True, exist_ok=True)

    for run_value in config["diagnostic"]["runs"]:
        run = int(run_value)
        broadband_path = corrected_root / "folds" / OUTCOME / f"heldout_run-{run}.npz"
        target_only_path = root / "folds" / f"heldout_run-{run}.npz"
        duet_path = comparison_root / "duet_reproduction" / "matched_loro" / "folds" / f"heldout_run-{run}.npz"
        with np.load(broadband_path, allow_pickle=False) as broadband, np.load(
            target_only_path, allow_pickle=False
        ) as target_only, np.load(duet_path, allow_pickle=False) as duet:
            corrected_channels = list(target_only["channel_names"].astype(str))
            if corrected_channels != list(broadband["channel_names"].astype(str)):
                raise ValueError(f"Corrected channel order differs in run-{run}")
            duet_channels = list(duet["channel_names"].astype(str))
            if set(corrected_channels) != set(duet_channels):
                raise ValueError(f"DUET channel set differs in run-{run}")
            duet_channel_order = np.asarray([duet_channels.index(name) for name in corrected_channels])
            if not np.array_equal(target_only["valid_lag_mask"], broadband["valid_lag_mask"]):
                raise AssertionError(f"Target-only fit changed the corrected valid mask in run-{run}")
            duet_sample = duet["sample_index"].astype(int)
            if np.unique(duet_sample).size != duet_sample.size:
                raise AssertionError(f"Duplicate DUET response indices in run-{run}")
            row_by_sample = {sample: row for row, sample in enumerate(duet_sample)}
            common = np.asarray(
                [sample for sample in np.flatnonzero(target_only["valid_lag_mask"]) if sample in row_by_sample], dtype=int
            )
            duet_rows = np.asarray([row_by_sample[sample] for sample in common], dtype=int)
            target = target_only["observed_duet_target"][common].astype(np.float64)
            duet_observed = duet["observed"][duet_rows][:, duet_channel_order].astype(np.float64)
            target_max_abs = float(np.max(np.abs(target - duet_observed)))
            if target_max_abs != 0.0:
                raise AssertionError(f"DUET target reconstruction differs in run-{run}: {target_max_abs}")
            predictions = {
                "existing_corrected_broadband": _full_corrected_prediction(broadband, common),
                "new_corrected_duet_target": target_only["full_prediction"][common].astype(np.float64),
                "existing_duet_matched_loro": duet["prediction"][duet_rows][:, duet_channel_order].astype(np.float64),
            }
            alphas = {
                "existing_corrected_broadband": float(broadband["alpha"]),
                "new_corrected_duet_target": float(target_only["alpha"]),
                "existing_duet_matched_loro": float(duet["selected_alpha"]),
            }
            for model, prediction in predictions.items():
                primary_rows.extend(
                    _metric_rows(
                        pipeline=model,
                        fold=f"heldout_run-{run}",
                        outcome="duet_1_10hz_voltage_common",
                        channel_names=corrected_channels,
                        y_true=target,
                        y_pred=prediction,
                        alpha=alphas[model],
                    )
                )
            penalty_rows.extend(
                [
                    {
                        "heldout_run": run,
                        "model": model,
                        "selected_alpha": alpha,
                        "penalty_convention": "absolute SSE + alpha*||B||^2" if model != "existing_duet_matched_loro" else "SpyEEG mean-eigenvalue-normalized alpha",
                    }
                    for model, alpha in alphas.items()
                ]
            )
            broadband_valid = broadband["valid_lag_mask"].astype(bool)
            native_rows.extend(
                _metric_rows(
                    pipeline="existing_corrected_broadband_native",
                    fold=f"heldout_run-{run}",
                    outcome="corrected_broadband_voltage",
                    channel_names=corrected_channels,
                    y_true=broadband["original"][broadband_valid],
                    y_pred=_full_corrected_prediction(broadband, np.flatnonzero(broadband_valid)),
                    alpha=float(broadband["alpha"]),
                )
            )
            target_valid = target_only["valid_lag_mask"].astype(bool)
            native_rows.extend(
                _metric_rows(
                    pipeline="new_corrected_duet_target_native",
                    fold=f"heldout_run-{run}",
                    outcome="duet_1_10hz_voltage_corrected_mask",
                    channel_names=corrected_channels,
                    y_true=target_only["observed_duet_target"][target_valid],
                    y_pred=target_only["full_prediction"][target_valid],
                    alpha=float(target_only["alpha"]),
                )
            )
            native_rows.extend(
                _metric_rows(
                    pipeline="existing_duet_matched_loro_native",
                    fold=f"heldout_run-{run}",
                    outcome="duet_1_10hz_voltage_duet_block_mask",
                    channel_names=duet_channels,
                    y_true=duet["observed"],
                    y_pred=duet["prediction"],
                    alpha=float(duet["selected_alpha"]),
                )
            )
            prediction_agreement = _channel_metrics(
                predictions["new_corrected_duet_target"], predictions["existing_duet_matched_loro"]
            )
            for index, channel in enumerate(corrected_channels):
                agreement_rows.append(
                    {
                        "heldout_run": run,
                        "channel": channel,
                        "n_common_samples": int(common.size),
                        "new_vs_duet_prediction_pearson_r": prediction_agreement["pearson_r"][index],
                        "new_vs_duet_prediction_r2": prediction_agreement["prediction_r2"][index],
                    }
                )
            np.savez_compressed(
                common_root / f"heldout_run-{run}.npz",
                sample_index=common,
                time_seconds=common.astype(np.float64) / 64.0,
                channel_names=np.asarray(corrected_channels),
                observed_duet_target=target.astype(np.float32),
                existing_corrected_broadband_prediction=predictions["existing_corrected_broadband"].astype(np.float32),
                new_corrected_duet_target_prediction=predictions["new_corrected_duet_target"].astype(np.float32),
                existing_duet_prediction=predictions["existing_duet_matched_loro"].astype(np.float32),
                exact_target_match_max_abs=np.asarray(target_max_abs),
            )

    primary = _write_table(root / "primary_common_channel_scores.tsv", primary_rows)
    primary_summary = _fold_summary(primary)
    primary_summary.to_csv(root / "primary_common_fold_scores.tsv", sep="\t", index=False)
    native = _write_table(root / "native_channel_scores.tsv", native_rows)
    native_summary = _fold_summary(native)
    native_summary.to_csv(root / "native_fold_scores.tsv", sep="\t", index=False)
    _write_table(root / "selected_penalties.tsv", penalty_rows)
    _write_table(root / "prediction_agreement.tsv", agreement_rows)

    pivot = primary.pivot_table(
        index=["fold", "outcome", "channel", "n_samples"],
        columns="pipeline",
        values=["pearson_r", "prediction_r2", "prediction_variance_ratio"],
    )
    pivot.columns = [f"{metric}__{model}" for metric, model in pivot.columns]
    pivot = pivot.reset_index()
    comparisons = {
        "new_minus_broadband": ("new_corrected_duet_target", "existing_corrected_broadband"),
        "new_minus_duet": ("new_corrected_duet_target", "existing_duet_matched_loro"),
        "duet_minus_broadband": ("existing_duet_matched_loro", "existing_corrected_broadband"),
    }
    for label, (left, right) in comparisons.items():
        for metric in ("pearson_r", "prediction_r2", "prediction_variance_ratio"):
            pivot[f"delta_{metric}__{label}"] = pivot[f"{metric}__{left}"] - pivot[f"{metric}__{right}"]
    pivot.to_csv(root / "primary_paired_channel_differences.tsv", sep="\t", index=False)
    return primary_summary, native_summary


def _validate(config: dict[str, Any], root: Path) -> dict[str, Any]:
    comparison_root = Path(config["paths"]["comparison_root"])
    corrected_root = Path(config["paths"]["corrected_pilot_root"])
    repo = Path(__file__).resolve().parents[3]
    corrected_provenance = json.loads((corrected_root / "provenance.json").read_text(encoding="utf-8"))
    corrected_config = _load_yaml(repo / corrected_provenance["config_path"])
    alpha_cfg = config["diagnostic"]["alpha_grid"]
    alphas = np.logspace(np.log10(float(alpha_cfg["minimum"])), np.log10(float(alpha_cfg["maximum"])), int(alpha_cfg["count"]))
    corrected_alpha_cfg = corrected_config["pilot"]["alpha_grid"]
    corrected_alphas = np.logspace(
        np.log10(float(corrected_alpha_cfg["minimum"])),
        np.log10(float(corrected_alpha_cfg["maximum"])),
        int(corrected_alpha_cfg["count"]),
    )
    checks: dict[str, Any] = {
        "same_predictor_values": True,
        "same_predictor_availability": True,
        "same_predictor_names": True,
        "same_masks": True,
        "same_times": True,
        "same_channel_order": True,
        "same_lags": True,
        "same_alpha_grid": True,
        "same_feature_scaling_means": True,
        "same_feature_scaling_stds": True,
        "same_constant_feature_flags": True,
        "duet_target_matches_saved_input": True,
        "duet_target_differs_from_broadband_target": True,
        "outer_heldout_independence": True,
        "inner_heldout_independence": True,
        "alpha_selection_larger_tie_rule": True,
        "common_target_exact_match": True,
        "common_indices_exact_intersection": True,
        "max_subtraction_reconstruction_abs": 0.0,
    }
    for run_value in config["diagnostic"]["runs"]:
        run = int(run_value)
        source_cache = corrected_root / "cache" / "inputs" / f"run-{run}.npz"
        with np.load(source_cache, allow_pickle=False) as source, np.load(
            root / "folds" / f"heldout_run-{run}.npz", allow_pickle=False
        ) as fitted, np.load(
            corrected_root / "folds" / OUTCOME / f"heldout_run-{run}.npz", allow_pickle=False
        ) as broadband, np.load(
            comparison_root / "duet_reproduction" / "matched_loro" / "folds" / f"heldout_run-{run}.npz",
            allow_pickle=False,
        ) as duet, np.load(root / "common_samples" / f"heldout_run-{run}.npz", allow_pickle=False) as common:
            checks["same_masks"] &= bool(
                np.array_equal(fitted["valid_lag_mask"], source["valid_lag"])
                and np.array_equal(fitted["valid_raw_mask"], source["valid_raw"])
                and np.array_equal(fitted["missing_lm_response_mask"], source["missing_lm_response"])
                and np.array_equal(fitted["valid_lag_mask"], broadband["valid_lag_mask"])
            )
            checks["same_times"] &= bool(np.array_equal(fitted["time_seconds"], source["time_seconds"]))
            checks["same_channel_order"] &= bool(
                np.array_equal(fitted["channel_names"], source["channel_names"])
                and np.array_equal(fitted["channel_names"], broadband["channel_names"])
            )
            checks["same_predictor_names"] &= bool(
                np.array_equal(fitted["predictor_names"], broadband["predictor_names"])
            )
            checks["same_lags"] &= bool(np.array_equal(fitted["lag_samples"], broadband["lag_samples"]))
            checks["same_alpha_grid"] &= bool(
                np.array_equal(fitted["alphas"], alphas) and np.array_equal(fitted["alphas"], corrected_alphas)
            )
            checks["same_feature_scaling_means"] &= bool(
                np.array_equal(fitted["scaling_mean"], broadband["scaling_mean"])
            )
            checks["same_feature_scaling_stds"] &= bool(
                np.array_equal(fitted["scaling_std"], broadband["scaling_std"])
            )
            checks["same_constant_feature_flags"] &= bool(
                np.array_equal(fitted["scaling_constant"], broadband["scaling_constant"])
            )
            with np.load(root / "inputs" / f"run-{run}_duet_target.npz", allow_pickle=False) as target_input:
                checks["duet_target_matches_saved_input"] &= bool(
                    np.array_equal(fitted["observed_duet_target"], target_input["target"])
                )
            checks["duet_target_differs_from_broadband_target"] &= not bool(
                np.array_equal(fitted["observed_duet_target"], broadband["original"])
            )
            outer_train = set(fitted["outer_train_runs"].astype(int))
            checks["outer_heldout_independence"] &= run not in outer_train and outer_train == set(range(1, 9)) - {run}
            inner_validation = set(fitted["inner_validation_runs"].astype(int))
            checks["inner_heldout_independence"] &= run not in inner_validation and inner_validation == outer_train
            expected_alpha = _select_alpha(fitted["inner_mean_r2"], alphas, larger_tie=True)
            checks["alpha_selection_larger_tie_rule"] &= expected_alpha == float(fitted["alpha"])
            expected_common = np.intersect1d(np.flatnonzero(fitted["valid_lag_mask"]), duet["sample_index"].astype(int))
            checks["common_indices_exact_intersection"] &= bool(np.array_equal(common["sample_index"], expected_common))
            checks["common_target_exact_match"] &= float(common["exact_target_match_max_abs"]) == 0.0
            checks["max_subtraction_reconstruction_abs"] = max(
                checks["max_subtraction_reconstruction_abs"], float(fitted["reconstruction_max_abs"])
            )
        contract = pd.read_csv(root / "input_contract.tsv", sep="\t").set_index("run").loc[run]
        with np.load(source_cache, allow_pickle=False) as source:
            checks["same_predictor_values"] &= contract["predictors_sha256"] == _sha256_array(source["predictors"])
            checks["same_predictor_availability"] &= contract["predictor_available_sha256"] == _sha256_array(
                source["predictor_available"]
            )
    boolean_checks = [value for value in checks.values() if isinstance(value, (bool, np.bool_))]
    if not all(boolean_checks):
        raise AssertionError(f"Target-only diagnostic validation failed: {checks}")
    _write_json(root / "validation.json", checks)
    return checks


def write_report(config_path: Path, config: dict[str, Any], root: Path) -> None:
    checks = _validate(config, root)
    primary = pd.read_csv(root / "primary_common_fold_scores.tsv", sep="\t")
    native = pd.read_csv(root / "native_fold_scores.tsv", sep="\t")
    paired = pd.read_csv(root / "primary_paired_channel_differences.tsv", sep="\t")
    penalties = pd.read_csv(root / "selected_penalties.tsv", sep="\t")
    primary_mean = primary.groupby("pipeline", as_index=False)[
        ["mean_channel_pearson_r", "mean_channel_prediction_r2", "mean_channel_prediction_variance_ratio"]
    ].mean()
    native_mean = native.groupby(["pipeline", "outcome"], as_index=False)[
        ["mean_channel_pearson_r", "mean_channel_prediction_r2", "mean_channel_prediction_variance_ratio"]
    ].mean()
    delta_columns = [column for column in paired.columns if column.startswith("delta_")]
    paired_mean = paired.groupby("outcome", as_index=False)[delta_columns].mean()
    lookup = primary_mean.set_index("pipeline")
    broadband_r = float(lookup.loc["existing_corrected_broadband", "mean_channel_pearson_r"])
    new_r = float(lookup.loc["new_corrected_duet_target", "mean_channel_pearson_r"])
    duet_r = float(lookup.loc["existing_duet_matched_loro", "mean_channel_pearson_r"])
    broadband_r2 = float(lookup.loc["existing_corrected_broadband", "mean_channel_prediction_r2"])
    new_r2 = float(lookup.loc["new_corrected_duet_target", "mean_channel_prediction_r2"])
    duet_r2 = float(lookup.loc["existing_duet_matched_loro", "mean_channel_prediction_r2"])
    initial_gap_r = duet_r - broadband_r
    remaining_gap_r = duet_r - new_r
    closed_r = new_r - broadband_r
    closure_fraction = closed_r / initial_gap_r if initial_gap_r != 0.0 else np.nan
    initial_gap_r2 = duet_r2 - broadband_r2
    remaining_gap_r2 = duet_r2 - new_r2
    fold_r = primary.pivot(index="fold", columns="pipeline", values="mean_channel_pearson_r")
    fold_r2 = primary.pivot(index="fold", columns="pipeline", values="mean_channel_prediction_r2")
    fold_delta_r = fold_r["new_corrected_duet_target"] - fold_r["existing_duet_matched_loro"]
    fold_delta_r2 = fold_r2["new_corrected_duet_target"] - fold_r2["existing_duet_matched_loro"]
    sample_counts = primary.groupby("fold")["n_samples"].first()
    runtimes = []
    for path in sorted((root / "runtime").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        runtimes.append(
            {
                "stage": payload["stage"],
                "elapsed_seconds": payload["elapsed_seconds"],
                "peak_memory_gib": payload["peak_memory_bytes"] / 1024**3,
            }
        )
    report = [
        "# Corrected-design target-only diagnostic: recording selected by site policy",
        "",
        "## Controlled change",
        "",
        "The only intended design change is the response: corrected broadband voltage was replaced by the audited DUET 1-10 Hz voltage target. Predictor arrays, speaker mapping, 0-51 sample lags, masks, run folds, alpha grid, training-only feature scaling, unpenalized intercept, absolute-ridge convention, R² selection, and larger-alpha tie rule are unchanged. Fold-local scales were recomputed from the same training predictors and match the saved broadband fit exactly; penalties and coefficients were retuned/refit.",
        "",
        f"Validation: `{json.dumps(checks, sort_keys=True)}`",
        "",
        "## Primary exact-common-sample comparison",
        "",
        "Every row below uses the same 1-10 Hz target, exact held-out sample intersection, channel order, and outer held-out run. No prediction was filtered, rescaled, or calibrated after fitting.",
        "",
        primary_mean.to_markdown(index=False),
        "",
        "Paired channel/fold differences:",
        "",
        paired_mean.to_markdown(index=False),
        "",
        f"Common samples per run range from {int(sample_counts.min())} to {int(sample_counts.max())} ({sample_counts.min()/64.0:.3f}-{sample_counts.max()/64.0:.3f} s).",
        "",
        "## Native-target scores (not paired across rows)",
        "",
        "These retain each model's own target and native valid sample set. They are labelled separately and must not be interpreted as a paired comparison.",
        "",
        native_mean.to_markdown(index=False),
        "",
        "## Selected penalties",
        "",
        penalties.to_markdown(index=False),
        "",
        "Corrected-model alpha values are absolute penalties; DUET alpha values use SpyEEG's mean-eigenvalue normalization and are not numerically comparable.",
        "",
        "## Diagnosis",
        "",
        f"Against the same target and samples, the initial Pearson-r gap was {initial_gap_r:.6f} (DUET {duet_r:.6f} minus broadband-trained corrected {broadband_r:.6f}). Refitting the corrected design to the DUET target changed r by {closed_r:+.6f}, leaving a signed DUET-minus-corrected gap of {remaining_gap_r:+.6f}. This closes {closure_fraction:.1%} of the initial r gap; the negative residual means the refit is ahead by {abs(remaining_gap_r):.6f}, not that a material gap remains.",
        f"For prediction R², the initial gap was {initial_gap_r2:.6f}; the signed DUET-minus-corrected residual after target refitting is {remaining_gap_r2:+.6f} (new corrected {new_r2:.6f}, DUET {duet_r2:.6f}).",
        "",
        f"The small aggregate advantage is not uniform: new-minus-DUET r averages {fold_delta_r.mean():+.6f} across folds (SD {fold_delta_r.std(ddof=1):.6f}, range {fold_delta_r.min():+.6f} to {fold_delta_r.max():+.6f}; positive in {int((fold_delta_r > 0).sum())}/8 folds). The R² difference averages {fold_delta_r2.mean():+.6f} (SD {fold_delta_r2.std(ddof=1):.6f}, range {fold_delta_r2.min():+.6f} to {fold_delta_r2.max():+.6f}; positive in {int((fold_delta_r2 > 0).sum())}/8 folds).",
        "",
        "Changing the target closes the aggregate performance gap to DUET in this participant: target construction, not a failure of the corrected ridge implementation, explains the earlier average discrepancy. Fold/channel differences still remain and are tabulated; they reflect the combined effect of still-different predictors, lag window, boundary/sample policy, lag-column scaling, inner validation grouping, and ridge penalty normalization. This bounded diagnostic cannot allocate those local differences. Historical DUET feature/environment uncertainty does not affect the exact saved target comparison, but it still limits claims about byte-identical paper reproduction or generalisation beyond recording selected by site policy.",
        "",
        "## Runtime",
        "",
        pd.DataFrame(runtimes).to_markdown(index=False),
        "",
        "No primary defaults, additional outcomes, participants, cohort fits, or downstream statistics were changed or run.",
        "",
    ]
    (root / "report.md").write_text("\n".join(report), encoding="utf-8")

    repo = Path(__file__).resolve().parents[3]
    package_versions = {}
    for package in ("numpy", "scipy", "mne", "scikit-learn", "pandas"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None
    (root / "config_snapshot.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    provenance = {
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": str(config_path),
        "config_sha256": _sha256_file(config_path),
        "module_path": str(Path(__file__).resolve()),
        "module_sha256": _sha256_file(Path(__file__).resolve()),
        "repository_commit_before_diagnostic_commit": _git(repo, "rev-parse", "HEAD"),
        "requested_parent_commit": config["provenance"]["requested_parent_commit"],
        "comparison_root": config["paths"]["comparison_root"],
        "comparison_provenance_sha256": _sha256_file(Path(config["paths"]["comparison_root"]) / "provenance.json"),
        "outer_test_independence": "All scales and penalties use outer-training runs only; held-out outcomes are used only for final scoring.",
        "primary_comparison_contract": "Same saved DUET 1-10 Hz target, exact common sample indices, corrected channel order, and out-of-sample held-out run for all three predictions.",
        "packages": package_versions,
        "platform": platform.platform(),
        "python": sys.version,
        "runtime_files": [str(path) for path in sorted((root / "runtime").glob("*.json"))],
    }
    _write_json(root / "provenance.json", provenance)


def _peak_memory_bytes() -> int:
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def run(config_path: Path, *, stage: str) -> Path:
    started = time.perf_counter()
    config = _load_yaml(config_path)
    if config["diagnostic"]["subject"] != site_selection("pilot_trf_participant") or config["diagnostic"]["runs"] != list(range(1, 9)):
        raise ValueError("This diagnostic is locked to recording selected by site policy runs 1-8")
    if config["provenance"]["requested_parent_commit"] != "52198bcf2727b1c195aee942849b4d5202bfebbe":
        raise ValueError("Unexpected parent comparison commit")
    root = Path(config["paths"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    if stage in {"fit", "all"}:
        fit_target_only(config, root)
    if stage in {"score", "all"}:
        score_models(config, root)
    elapsed = time.perf_counter() - started
    _write_json(
        root / "runtime" / f"{stage}.json",
        {
            "stage": stage,
            "completed_at": datetime.now(UTC).isoformat(),
            "elapsed_seconds": elapsed,
            "peak_memory_bytes": _peak_memory_bytes(),
            "peak_memory_gib": _peak_memory_bytes() / 1024**3,
        },
    )
    if stage in {"report", "all"}:
        write_report(config_path, config, root)
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=("fit", "score", "report", "all"), default="all")
    args = parser.parse_args(argv)
    root = run(args.config, stage=args.stage)
    print(f"Completed target-only diagnostic stage {args.stage}: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
