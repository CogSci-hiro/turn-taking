"""Bounded recording selected by site policy comparison of the corrected nuisance TRF and DUET TRF.

The command deliberately refuses subjects other than recording selected by site policy.  It rescales or
fits nothing with outer-test outcomes: all standardisation and alpha selection
are confined to the corresponding training partition.  Historical inputs and
outputs are read-only; every new derivative is written beneath the versioned
comparison root in the supplied configuration.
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
from dataclasses import dataclass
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
from scipy import linalg
from sklearn.model_selection import GroupKFold

from turntaking.revision import trf_pilot


OUTCOMES = trf_pilot.OUTCOMES
DUET_CONFIGURED_PREDICTORS = (
    "other_speech_envelope",
    "other_f0",
    "other_f1_f2",
    "other_phoneme_onsets",
    "other_syllable_onsets",
    "other_token_onsets",
    "other_surprisal",
    "other_entropy",
    "other_function_word_onsets",
    "other_content_word_onsets",
)


@dataclass(frozen=True)
class DuetPrepared:
    designs: tuple[Any, ...]
    endpoint_samples: tuple[np.ndarray, ...]
    channel_names: tuple[str, ...]
    predictor_names: tuple[str, ...]
    lag_samples: np.ndarray


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in {path}")
    return value


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _write_table(path: Path, rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False)
    return frame


def _channel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, np.ndarray]:
    """Return channel-wise predictive metrics without suppressing negative R²."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2:
        raise ValueError(f"Expected matching sample-by-channel arrays, got {y.shape} and {p.shape}")
    yc = y - y.mean(axis=0)
    pc = p - p.mean(axis=0)
    yss = np.sum(yc * yc, axis=0)
    pss = np.sum(pc * pc, axis=0)
    covariance = np.sum(yc * pc, axis=0)
    denom = np.sqrt(yss * pss)
    pearson = covariance / np.where(denom > 0.0, denom, 1.0)
    pearson[denom <= 0.0] = np.nan
    sse = np.sum((y - p) ** 2, axis=0)
    r2 = 1.0 - sse / np.where(yss > 0.0, yss, 1.0)
    r2[yss <= 0.0] = np.nan
    variance_ratio = pss / np.where(yss > 0.0, yss, 1.0)
    variance_ratio[yss <= 0.0] = np.nan
    return {
        "pearson_r": pearson,
        "prediction_r2": r2,
        "prediction_variance_ratio": variance_ratio,
        "constant_observed": yss <= 0.0,
        "constant_prediction": pss <= 0.0,
    }


def _metric_rows(
    *,
    pipeline: str,
    fold: str,
    outcome: str,
    channel_names: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    alpha: float,
    n_samples: int | None = None,
) -> list[dict[str, Any]]:
    metrics = _channel_metrics(y_true, y_pred)
    count = int(y_true.shape[0] if n_samples is None else n_samples)
    rows: list[dict[str, Any]] = []
    for index, channel in enumerate(channel_names):
        rows.append(
            {
                "pipeline": pipeline,
                "fold": fold,
                "outcome": outcome,
                "channel": channel,
                "n_samples": count,
                "selected_alpha": float(alpha),
                **{key: value[index] for key, value in metrics.items()},
            }
        )
    return rows


def _fold_summary(channel_frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["pipeline", "fold", "outcome", "n_samples", "selected_alpha"]
    records: list[dict[str, Any]] = []
    for values, group in channel_frame.groupby(keys, sort=True, dropna=False):
        row = dict(zip(keys, values, strict=True))
        for metric in ("pearson_r", "prediction_r2", "prediction_variance_ratio"):
            data = pd.to_numeric(group[metric], errors="coerce").to_numpy(float)
            row[f"mean_channel_{metric}"] = float(np.nanmean(data)) if np.isfinite(data).any() else np.nan
            row[f"median_channel_{metric}"] = float(np.nanmedian(data)) if np.isfinite(data).any() else np.nan
            row[f"undefined_{metric}_channels"] = int(np.count_nonzero(~np.isfinite(data)))
        records.append(row)
    return pd.DataFrame(records)


def rescore_corrected(config: dict[str, Any], root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = Path(config["paths"]["corrected_pilot_root"])
    rows: list[dict[str, Any]] = []
    for outcome in OUTCOMES:
        for run in config["comparison"]["runs"]:
            fold_path = source / "folds" / outcome / f"heldout_run-{run}.npz"
            with np.load(fold_path, allow_pickle=False) as fold:
                valid = fold["valid_lag_mask"].astype(bool)
                prediction = fold["feature_prediction"][valid].astype(np.float64) + fold["intercept"][np.newaxis, :]
                rows.extend(
                    _metric_rows(
                        pipeline="corrected_r2_selected_saved",
                        fold=f"heldout_run-{run}",
                        outcome=outcome,
                        channel_names=fold["channel_names"].astype(str),
                        y_true=fold["original"][valid],
                        y_pred=prediction,
                        alpha=float(fold["alpha"]),
                    )
                )
    channels = _write_table(root / "corrected_saved" / "channel_scores.tsv", rows)
    summary = _fold_summary(channels)
    summary.to_csv(root / "corrected_saved" / "fold_scores.tsv", sep="\t", index=False)
    return channels, summary


def _load_corrected_runs(config: dict[str, Any]) -> dict[int, trf_pilot.RunData]:
    source = Path(config["paths"]["corrected_pilot_root"]) / "cache" / "inputs"
    result: dict[int, trf_pilot.RunData] = {}
    for run in config["comparison"]["runs"]:
        with np.load(source / f"run-{run}.npz", allow_pickle=False) as cached:
            details = json.loads(str(cached["details_json"]))
            signals = {outcome: cached[outcome].copy() for outcome in OUTCOMES}
            result[int(run)] = trf_pilot.RunData(
                run=int(run),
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
    return result


def _pearson_alpha_paths(
    x_train: np.ndarray,
    y_train: dict[str, np.ndarray],
    x_valid: np.ndarray,
    y_valid: dict[str, np.ndarray],
    alphas: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Exact mean-channel Pearson paths for conventional absolute-alpha ridge."""
    x_mean, eigenvalues, vectors = trf_pilot._ridge_eigensystem(x_train)
    train_x = x_train - x_mean
    valid_eigen = (x_valid - x_mean) @ vectors
    valid_eigen -= valid_eigen.mean(axis=0)
    gram = valid_eigen.T @ valid_eigen
    inverse = 1.0 / (eigenvalues[:, np.newaxis] + alphas[np.newaxis, :])
    scores: dict[str, np.ndarray] = {}
    undefined: dict[str, np.ndarray] = {}
    for outcome in OUTCOMES:
        train_y = y_train[outcome] - y_train[outcome].mean(axis=0)
        cross = vectors.T @ (train_x.T @ train_y)
        valid_y = y_valid[outcome] - y_valid[outcome].mean(axis=0)
        yss = np.sum(valid_y * valid_y, axis=0)
        eigen_y = valid_eigen.T @ valid_y
        path = np.full(alphas.size, np.nan)
        path_undefined = np.zeros(alphas.size, dtype=int)
        for alpha_index in range(alphas.size):
            weights = cross * inverse[:, alpha_index, np.newaxis]
            pred_ss = np.sum(weights * (gram @ weights), axis=0)
            pred_ss = np.maximum(pred_ss, 0.0)
            covariance = np.sum(weights * eigen_y, axis=0)
            denom = np.sqrt(pred_ss * yss)
            channel_r = covariance / np.where(denom > 0.0, denom, 1.0)
            channel_r[denom <= 0.0] = np.nan
            finite = np.isfinite(channel_r)
            path_undefined[alpha_index] = int(np.count_nonzero(~finite))
            if finite.any():
                path[alpha_index] = float(np.mean(channel_r[finite]))
        scores[outcome] = path
        undefined[outcome] = path_undefined
    return scores, undefined


def _select_alpha(path: np.ndarray, alphas: np.ndarray, *, larger_tie: bool) -> float:
    if not np.isfinite(path).any():
        raise RuntimeError("Every alpha score is undefined")
    winners = np.flatnonzero(path == np.nanmax(path))
    return float(alphas[winners[-1] if larger_tie else winners[0]])


def compare_corrected_selection(config: dict[str, Any], root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = [int(value) for value in config["comparison"]["runs"]]
    by_run = _load_corrected_runs(config)
    lag_limits = config["comparison"]["corrected_lags_samples"]
    lags = np.arange(int(lag_limits[0]), int(lag_limits[1]) + 1)
    alpha_cfg = config["comparison"]["alpha_grid"]
    alphas = np.logspace(np.log10(float(alpha_cfg["minimum"])), np.log10(float(alpha_cfg["maximum"])), int(alpha_cfg["count"]))
    saved_root = Path(config["paths"]["corrected_pilot_root"])
    rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    output_dir = root / "corrected_metric_selection"
    output_dir.mkdir(parents=True, exist_ok=True)

    for heldout in runs:
        train_runs = [run for run in runs if run != heldout]
        inner_paths = {outcome: [] for outcome in OUTCOMES}
        inner_undefined = {outcome: [] for outcome in OUTCOMES}
        for validation in train_runs:
            inner_train = [by_run[run] for run in train_runs if run != validation]
            means, stds, _ = trf_pilot._scaling(inner_train)
            x_train, y_train = trf_pilot._assembled(inner_train, means, stds, lags)
            x_valid, y_valid = trf_pilot._assembled([by_run[validation]], means, stds, lags)
            scores, undefined = _pearson_alpha_paths(x_train, y_train, x_valid, y_valid, alphas)
            for outcome in OUTCOMES:
                inner_paths[outcome].append(scores[outcome])
                inner_undefined[outcome].append(undefined[outcome])
            del x_train, y_train, x_valid, y_valid

        selected_r: dict[str, float] = {}
        for outcome in OUTCOMES:
            fold_paths = np.vstack(inner_paths[outcome])
            mean_path = np.nanmean(fold_paths, axis=0)
            selected_r[outcome] = _select_alpha(mean_path, alphas, larger_tie=True)
            np.savez_compressed(
                output_dir / f"heldout_run-{heldout}_{outcome}_pearson_selection.npz",
                alphas=alphas,
                inner_fold_scores=fold_paths,
                inner_mean_scores=mean_path,
                inner_undefined_channels=np.vstack(inner_undefined[outcome]),
                validation_runs=np.asarray(train_runs),
                selected_alpha=np.asarray(selected_r[outcome]),
            )

        outer_train = [by_run[run] for run in train_runs]
        means, stds, constants = trf_pilot._scaling(outer_train)
        x_train, y_train = trf_pilot._assembled(outer_train, means, stds, lags)
        x_test, y_test = trf_pilot._assembled([by_run[heldout]], means, stds, lags)
        endpoint = np.flatnonzero(by_run[heldout].valid_lag)
        for outcome in OUTCOMES:
            saved_path = saved_root / "folds" / outcome / f"heldout_run-{heldout}.npz"
            with np.load(saved_path, allow_pickle=False) as saved:
                saved_prediction = saved["feature_prediction"][endpoint] + saved["intercept"][np.newaxis, :]
                r2_alpha = float(saved["alpha"])
            rows.extend(
                _metric_rows(
                    pipeline="corrected_r2_selected_saved",
                    fold=f"heldout_run-{heldout}",
                    outcome=outcome,
                    channel_names=by_run[heldout].channel_names,
                    y_true=y_test[outcome],
                    y_pred=saved_prediction,
                    alpha=r2_alpha,
                )
            )
            coefficients, intercept, prediction = trf_pilot._fit_outer(x_train, y_train[outcome], x_test, selected_r[outcome])
            feature_prediction = prediction - intercept[np.newaxis, :]
            original = by_run[heldout].signals[outcome].astype(np.float32)
            full_feature = np.full_like(original, np.nan)
            full_adjusted = np.full_like(original, np.nan)
            full_feature[endpoint] = feature_prediction.astype(np.float32)
            full_adjusted[endpoint] = (y_test[outcome] - feature_prediction).astype(np.float32)
            np.savez_compressed(
                output_dir / f"heldout_run-{heldout}_{outcome}_pearson_selected.npz",
                original=original,
                feature_prediction=full_feature,
                adjusted=full_adjusted,
                intercept=intercept,
                valid_lag_mask=by_run[heldout].valid_lag,
                valid_raw_mask=by_run[heldout].valid_raw,
                missing_lm_response_mask=by_run[heldout].missing_lm_response,
                time_seconds=by_run[heldout].time_seconds,
                channel_names=np.asarray(by_run[heldout].channel_names),
                lag_samples=lags,
                scaling_mean=means,
                scaling_std=stds,
                scaling_constant=constants,
                selected_alpha=np.asarray(selected_r[outcome]),
                reconstruction_max_abs=np.asarray(np.nanmax(np.abs((full_adjusted + full_feature) - original))),
            )
            rows.extend(
                _metric_rows(
                    pipeline="corrected_pearson_selected",
                    fold=f"heldout_run-{heldout}",
                    outcome=outcome,
                    channel_names=by_run[heldout].channel_names,
                    y_true=y_test[outcome],
                    y_pred=prediction,
                    alpha=selected_r[outcome],
                )
            )
            selection_rows.append(
                {
                    "heldout_run": heldout,
                    "outcome": outcome,
                    "r2_selected_alpha": r2_alpha,
                    "pearson_selected_alpha": selected_r[outcome],
                    "same_alpha": r2_alpha == selected_r[outcome],
                }
            )
        del x_train, y_train, x_test, y_test

    channels = _write_table(output_dir / "channel_scores.tsv", rows)
    summary = _fold_summary(channels)
    summary.to_csv(output_dir / "fold_scores.tsv", sep="\t", index=False)
    selections = _write_table(output_dir / "selected_alphas.tsv", selection_rows)
    paired = channels.pivot_table(
        index=["fold", "outcome", "channel", "n_samples"],
        columns="pipeline",
        values=["pearson_r", "prediction_r2", "prediction_variance_ratio"],
    )
    paired.columns = [f"{metric}__{pipeline}" for metric, pipeline in paired.columns]
    paired = paired.reset_index()
    for metric in ("pearson_r", "prediction_r2", "prediction_variance_ratio"):
        paired[f"delta_{metric}_pearson_minus_r2"] = (
            paired[f"{metric}__corrected_pearson_selected"] - paired[f"{metric}__corrected_r2_selected_saved"]
        )
    paired.to_csv(output_dir / "paired_channel_differences.tsv", sep="\t", index=False)
    del selections
    return channels, summary


def _install_duet_imports(config: dict[str, Any]) -> Path:
    repo = Path(config["paths"]["duet_repository"])
    source = str(repo / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    return repo


def _preprocess_duet_target(config: dict[str, Any], root: Path, run: int) -> tuple[Path, Path]:
    _install_duet_imports(config)
    from duet.config import ProjectConfig
    from duet.preprocessing.downsampling import downsample_edf_to_fif
    from duet.preprocessing.filtering import bandpass_filter_fif_to_fif
    from duet.preprocessing.ica import apply_ica_fif_to_fif
    from duet.preprocessing.interpolation import interpolate_bads_fif_to_fif
    from duet.preprocessing.reref import rereference_fif_to_fif

    subject = config["comparison"]["subject"]
    task = config["comparison"]["task"]
    stem = f"{subject}_task-{task}_run-{run}"
    bids = Path(config["paths"]["duet_bids_root"])
    input_edf = bids / subject / "eeg" / f"{stem}_eeg.edf"
    channels = bids / subject / "eeg" / f"{stem}_channels.tsv"
    stage = root / "duet_reproduction" / "inputs" / "eeg"
    downsampled = stage / "downsampled" / f"{stem}_raw_ds.fif"
    timing = downsampled.with_name(f"{downsampled.stem}_timing.json")
    reref = stage / "reref" / f"{stem}_raw_reref.fif"
    ica_applied = stage / "ica_applied" / f"{stem}_raw_ica.fif"
    interpolated = stage / "interpolated" / f"{stem}_raw_interp.fif"
    filtered = stage / "filtered" / f"{stem}_raw_filt.fif"
    if filtered.exists() and timing.exists():
        return filtered, timing
    project = ProjectConfig(
        raw={
            "eeg": {"sfreq_hz": 2048},
            "preprocessing": {"montage": {"name": "biosemi64", "on_missing": "ignore", "match_case": False}},
        }
    )
    downsample_edf_to_fif(
        input_edf_path=input_edf,
        channels_tsv_path=channels,
        output_fif_path=downsampled,
        config=project,
        target_sfreq_hz=64.0,
        preload=False,
    )
    rereference_fif_to_fif(
        input_fif_path=downsampled,
        channels_tsv_path=channels,
        output_fif_path=reref,
        config=project,
        preload=True,
        reference="average",
    )
    apply_ica_fif_to_fif(
        input_fif_path=reref,
        ica_path=Path(config["paths"]["duet_ica"]),
        output_fif_path=ica_applied,
        config=project,
        preload=True,
    )
    interpolate_bads_fif_to_fif(
        input_fif_path=ica_applied,
        channels_tsv_path=channels,
        output_fif_path=interpolated,
        config=project,
        method="spline",
        preload=True,
    )
    bandpass_filter_fif_to_fif(
        input_fif_path=interpolated,
        output_fif_path=filtered,
        config=project,
        l_freq_hz=1.0,
        h_freq_hz=10.0,
        preload=True,
    )
    return filtered, timing


def _duet_predictor_paths(config: dict[str, Any], root: Path, run: int, *, target_length: int) -> tuple[tuple[str, ...], list[tuple[Path, ...]]]:
    _install_duet_imports(config)
    from duet.features.acoustic.envelope import EnvelopeExtractionConfig
    from duet.features.pipelines.acoustics import run_envelope_pipeline
    from duet.trf.pipeline import _expand_predictor_names

    subject = config["comparison"]["subject"]
    partner = config["comparison"]["partner"]
    task = config["comparison"]["task"]
    target_stem = f"{subject}_task-{task}_run-{run}"
    partner_stem = f"{partner}_task-{task}_run-{run}"
    feature_root = Path(config["paths"]["duet_feature_root"])
    lm_root = Path(config["paths"]["duet_lm_root"])
    generated = root / "duet_reproduction" / "inputs" / "features" / "continuous" / "envelope"
    envelope = generated / f"{target_stem}_desc-other_envelope_feature.npy"
    envelope_json = envelope.with_suffix(".json")
    if not envelope.exists():
        settings = config["duet_paper_proxy"]["envelope"]
        run_envelope_pipeline(
            audio_path=Path(config["paths"]["duet_bids_root"]) / partner / "audio" / f"{partner_stem}.wav",
            eeg_sampling_rate_hz=64.0,
            eeg_sample_count=target_length,
            output_values_path=envelope,
            output_sidecar_path=envelope_json,
            config=EnvelopeExtractionConfig(
                frame_length_seconds=float(settings["frame_length_seconds"]),
                frame_step_seconds=float(settings["frame_step_seconds"]),
                envtype=str(settings["envtype"]),
                broadband_lowpass_hz=float(settings["broadband_lowpass_hz"]),
                smoothing_frames=int(settings["smoothing_frames"]),
            ),
            feature_name="other_speech_envelope",
            source_subject=partner,
            source_role="other",
            ipu_path=Path(config["paths"]["duet_ipu_root"]) / f"{partner}_run-{run}_ipu.csv",
        )

    def derived(kind: str, descriptor: str, suffix: str = "features.tsv") -> Path:
        return feature_root / "events" / kind / f"{target_stem}_desc-other_{descriptor}_{suffix}"

    def lm(kind: str, descriptor: str) -> Path:
        folder = lm_root / "features" / "events" / kind
        matches = sorted(folder.glob(f"{partner}_ses-*_task-{task}_run-{run}_desc-{descriptor}_features.tsv"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one LM file for {partner} run-{run} {kind}, got {matches}")
        return matches[0]

    concrete = _expand_predictor_names(DUET_CONFIGURED_PREDICTORS)
    mapping: dict[str, tuple[Path, ...]] = {
        "other_speech_envelope": (envelope,),
        "other_f0": (feature_root / "continuous" / "f0" / f"{target_stem}_desc-other_f0_feature.npy",),
        "other_f1": (derived("vowels", "vowels"),),
        "other_f2": (derived("vowels", "vowels"),),
        "other_phoneme_onsets": (derived("phonemes", "phonemes"),),
        "other_syllable_onsets": (derived("syllables", "syllables"),),
        "other_token_onsets": (derived("tokens", "tokens"),),
        "other_surprisal": (lm("lm_surprisal", "lmSurprisal"),),
        "other_entropy": (lm("lm_shannon_entropy", "lmShannonEntropy"),),
        "other_function_word_onsets": (derived("function_words", "function_words"),),
        "other_content_word_onsets": (derived("content_words", "content_words"),),
    }
    return concrete, [mapping[name] for name in concrete]


def prepare_duet(config: dict[str, Any], root: Path) -> DuetPrepared:
    repo = _install_duet_imports(config)
    import mne
    from duet.trf.config import TrfConfig
    from duet.trf.pipeline import (
        TrfRunInput,
        _load_predictor_matrix,
        build_lagged_segment_design,
        compute_lag_samples,
        crop_target_to_conversation_window,
        split_run_into_segments,
    )

    paper_mapping = _load_yaml(repo / "config" / "trf.yaml")["trf"]
    paper_config = TrfConfig.from_mapping(paper_mapping)
    designs: list[Any] = []
    endpoint_samples: list[np.ndarray] = []
    channel_names: tuple[str, ...] | None = None
    predictor_names: tuple[str, ...] | None = None
    input_rows: list[dict[str, Any]] = []
    duration_samples = int(round(float(config["comparison"]["duration_seconds"]) * 64.0))
    for run in config["comparison"]["runs"]:
        filtered, timing = _preprocess_duet_target(config, root, int(run))
        raw = mne.io.read_raw_fif(filtered, preload=True, verbose="ERROR")
        observed_channels = tuple(raw.ch_names)
        if channel_names is None:
            channel_names = observed_channels
        elif observed_channels != channel_names:
            raise ValueError(f"DUET channel order changed in run-{run}")
        timing_payload = json.loads(timing.read_text(encoding="utf-8"))
        conversation_start = float(timing_payload["conversation_start_seconds"])
        target, start, stop = crop_target_to_conversation_window(
            raw.get_data().T.astype(np.float32),
            sampling_rate_hz=float(raw.info["sfreq"]),
            conversation_start_seconds=conversation_start,
            duration_seconds=float(config["comparison"]["duration_seconds"]),
        )
        target = target[:duration_samples]
        concrete, paths = _duet_predictor_paths(config, root, int(run), target_length=duration_samples)
        predictors = _load_predictor_matrix(
            predictor_names=concrete,
            predictor_paths=paths,
            paths=None,
            subject_id=config["comparison"]["subject"],
            task=config["comparison"]["task"],
            run_id=str(run),
            source_sfreq=64.0,
            target_sfreq=64.0,
            target_length=target.shape[0],
            conversation_start_seconds=conversation_start,
        )
        shared = min(predictors.shape[0], target.shape[0])
        run_input = TrfRunInput(
            subject_id=config["comparison"]["subject"],
            task=config["comparison"]["task"],
            run_id=str(run),
            predictor_names=concrete,
            predictor_values=predictors[:shared],
            target_values=target[:shared],
            sampling_rate_hz=64.0,
            conversation_start_seconds=conversation_start,
            cropped_start_sample=int(start),
            cropped_stop_sample=int(stop),
            source_duration_seconds=float(raw.n_times / raw.info["sfreq"]),
        )
        segments, skipped = split_run_into_segments(run_input, paper_config)
        if skipped:
            raise RuntimeError(f"Unexpected skipped DUET segments in run-{run}: {skipped}")
        lag_samples = compute_lag_samples(tmin_seconds=-0.20, tmax_seconds=1.0, sampling_rate_hz=64.0)
        for segment in segments:
            design = build_lagged_segment_design(segment, lag_samples)
            max_future = int(max(0, np.max(lag_samples)))
            max_past = int(max(0, abs(np.min(lag_samples))))
            endpoint = segment.start_sample + np.arange(max_future, segment.predictor_values.shape[0] - max_past)
            if endpoint.size != design.target_matrix.shape[0]:
                raise AssertionError("DUET endpoint map disagrees with lagged design")
            designs.append(design)
            endpoint_samples.append(endpoint)
        predictor_names = concrete
        for path_group in paths:
            for path in path_group:
                input_rows.append({"run": run, "path": str(path), "sha256": _sha256(path)})
        subject = config["comparison"]["subject"]
        partner = config["comparison"]["partner"]
        task = config["comparison"]["task"]
        bids = Path(config["paths"]["duet_bids_root"])
        source_paths = (
            bids / subject / "eeg" / f"{subject}_task-{task}_run-{run}_eeg.edf",
            bids / subject / "eeg" / f"{subject}_task-{task}_run-{run}_channels.tsv",
            bids / partner / "audio" / f"{partner}_task-{task}_run-{run}.wav",
            Path(config["paths"]["duet_ipu_root"]) / f"{partner}_run-{run}_ipu.csv",
        )
        for path in source_paths:
            input_rows.append({"run": run, "path": str(path), "sha256": _sha256(path)})
        input_rows.extend(
            [
                {"run": run, "path": str(filtered), "sha256": _sha256(filtered)},
                {"run": run, "path": str(timing), "sha256": _sha256(timing)},
            ]
        )
    ica_path = Path(config["paths"]["duet_ica"])
    input_rows.append({"run": "all", "path": str(ica_path), "sha256": _sha256(ica_path)})
    _write_table(root / "duet_reproduction" / "input_manifest.tsv", input_rows)
    if channel_names is None or predictor_names is None:
        raise RuntimeError("No DUET inputs prepared")
    return DuetPrepared(tuple(designs), tuple(endpoint_samples), channel_names, predictor_names, lag_samples)


def _concat_designs(designs: Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.concatenate([item.design_matrix for item in designs], axis=0).astype(np.float32, copy=False),
        np.concatenate([item.target_matrix for item in designs], axis=0).astype(np.float32, copy=False),
    )


def _standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std == 0.0, 1.0, std)
    return (train - mean) / std, (test - mean) / std, mean, std


def _duet_eigensystem(x_train: np.ndarray, y_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    gram = x_train.T @ x_train
    # Match SpyEEG 0.2.7's ``_ridge_fit_SVD`` precision and default SciPy
    # eigensolver: DUET concatenates float32 designs before forming X.T @ X.
    values, vectors = linalg.eigh(gram, overwrite_a=False)
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]
    keep = values > np.finfo(float).eps
    values = values[keep]
    vectors = vectors[:, keep]
    if values.size == 0:
        raise RuntimeError("DUET design has no positive eigenvalues")
    cross = vectors.T @ (x_train.T @ y_train)
    return values, vectors, cross, float(np.mean(values))


def _duet_alpha_path(x_train: np.ndarray, y_train: np.ndarray, x_valid: np.ndarray, y_valid: np.ndarray, alphas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x_train_z, x_valid_z, _, _ = _standardize(x_train, x_valid)
    y_train_z, y_valid_z, _, _ = _standardize(y_train, y_valid)
    values, vectors, cross, normalizer = _duet_eigensystem(x_train_z, y_train_z)
    valid_eigen = x_valid_z @ vectors
    valid_eigen -= valid_eigen.mean(axis=0)
    gram = valid_eigen.T @ valid_eigen
    y_center = y_valid_z - y_valid_z.mean(axis=0)
    yss = np.sum(y_center * y_center, axis=0)
    eigen_y = valid_eigen.T @ y_center
    scores = np.full(alphas.size, np.nan)
    undefined = np.zeros(alphas.size, dtype=int)
    for index, alpha in enumerate(alphas):
        weights = cross / (values[:, np.newaxis] + normalizer * float(alpha))
        pred_ss = np.maximum(np.sum(weights * (gram @ weights), axis=0), 0.0)
        covariance = np.sum(weights * eigen_y, axis=0)
        denom = np.sqrt(pred_ss * yss)
        channel_r = covariance / np.where(denom > 0.0, denom, 1.0)
        channel_r[denom <= 0.0] = np.nan
        finite = np.isfinite(channel_r)
        undefined[index] = int(np.count_nonzero(~finite))
        if finite.any():
            scores[index] = float(np.mean(channel_r[finite]))
    return scores, undefined


def _duet_fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, alpha: float) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x_train_z, x_test_z, x_mean, x_std = _standardize(x_train, x_test)
    y_train_z, _, y_mean, y_std = _standardize(y_train, y_train[:1])
    values, vectors, cross, normalizer = _duet_eigensystem(x_train_z, y_train_z)
    coefficients = vectors @ (cross / (values[:, np.newaxis] + normalizer * float(alpha)))
    prediction_z = x_test_z @ coefficients
    prediction = prediction_z * y_std + y_mean
    return prediction, {
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "coefficients_standardized": coefficients,
        "eigenvalue_mean": np.asarray(normalizer),
    }


def _fit_duet_scheme(
    prepared: DuetPrepared,
    *,
    root: Path,
    scheme: str,
    alphas: np.ndarray,
    outer_splits: Sequence[tuple[np.ndarray, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    fold_dir = root / "duet_reproduction" / scheme / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    for fold_number, (train_index, test_index) in enumerate(outer_splits, start=1):
        train_designs = [prepared.designs[index] for index in train_index]
        test_designs = [prepared.designs[index] for index in test_index]
        inner_groups = np.asarray([item.segment.segment_id for item in train_designs], dtype=object)
        inner = GroupKFold(n_splits=4)
        inner_paths: list[np.ndarray] = []
        inner_undefined: list[np.ndarray] = []
        units = np.arange(len(train_designs))
        for inner_train, inner_valid in inner.split(units, groups=inner_groups):
            x_train, y_train = _concat_designs([train_designs[index] for index in inner_train])
            x_valid, y_valid = _concat_designs([train_designs[index] for index in inner_valid])
            score_path, undefined = _duet_alpha_path(x_train, y_train, x_valid, y_valid, alphas)
            inner_paths.append(score_path)
            inner_undefined.append(undefined)
        paths = np.vstack(inner_paths)
        mean_path = np.nanmean(paths, axis=0)
        alpha = _select_alpha(mean_path, alphas, larger_tie=False)
        x_train, y_train = _concat_designs(train_designs)
        x_test, y_test = _concat_designs(test_designs)
        prediction, fit = _duet_fit_predict(x_train, y_train, x_test, alpha)
        run_labels = np.concatenate(
            [np.repeat(item.segment.run_id, item.target_matrix.shape[0]) for item in test_designs]
        )
        sample_indices = np.concatenate([prepared.endpoint_samples[index] for index in test_index])
        segment_labels = np.concatenate(
            [np.repeat(item.segment.segment_id, item.target_matrix.shape[0]) for item in test_designs]
        )
        fold_name = f"outer_fold-{fold_number}" if scheme == "native_5fold" else f"heldout_run-{test_designs[0].segment.run_id}"
        np.savez_compressed(
            fold_dir / f"{fold_name}.npz",
            observed=y_test.astype(np.float32),
            prediction=prediction.astype(np.float32),
            run_id=run_labels,
            segment_id=segment_labels,
            train_segment_ids=np.asarray([item.segment.segment_id for item in train_designs]),
            test_segment_ids=np.asarray([item.segment.segment_id for item in test_designs]),
            sample_index=sample_indices,
            channel_names=np.asarray(prepared.channel_names),
            predictor_names=np.asarray(prepared.predictor_names),
            lag_samples=prepared.lag_samples,
            selected_alpha=np.asarray(alpha),
            alphas=alphas,
            inner_fold_pearson=paths,
            inner_mean_pearson=mean_path,
            inner_undefined_channels=np.vstack(inner_undefined),
            **fit,
        )
        rows.extend(
            _metric_rows(
                pipeline=f"duet_{scheme}",
                fold=fold_name,
                outcome="erp_voltage",
                channel_names=prepared.channel_names,
                y_true=y_test,
                y_pred=prediction,
                alpha=alpha,
            )
        )
    channels = _write_table(root / "duet_reproduction" / scheme / "channel_scores.tsv", rows)
    summary = _fold_summary(channels)
    summary.to_csv(root / "duet_reproduction" / scheme / "fold_scores.tsv", sep="\t", index=False)
    return channels, summary


def reproduce_duet(config: dict[str, Any], root: Path) -> tuple[DuetPrepared, pd.DataFrame, pd.DataFrame]:
    prepared = prepare_duet(config, root)
    alpha_cfg = config["comparison"]["alpha_grid"]
    alphas = np.logspace(np.log10(float(alpha_cfg["minimum"])), np.log10(float(alpha_cfg["maximum"])), int(alpha_cfg["count"]))
    units = np.arange(len(prepared.designs))
    run_groups = np.asarray([item.segment.run_id for item in prepared.designs], dtype=object)
    native = list(GroupKFold(n_splits=5).split(units, groups=run_groups))
    native_channels, native_summary = _fit_duet_scheme(prepared, root=root, scheme="native_5fold", alphas=alphas, outer_splits=native)
    loro: list[tuple[np.ndarray, np.ndarray]] = []
    for run in [str(value) for value in config["comparison"]["runs"]]:
        loro.append((np.flatnonzero(run_groups != run), np.flatnonzero(run_groups == run)))
    loro_channels, loro_summary = _fit_duet_scheme(prepared, root=root, scheme="matched_loro", alphas=alphas, outer_splits=loro)
    del native_channels
    return prepared, native_summary, loro_summary


def matched_common_evaluation(config: dict[str, Any], root: Path, prepared: DuetPrepared) -> pd.DataFrame:
    corrected_root = Path(config["paths"]["corrected_pilot_root"])
    duet_fold_root = root / "duet_reproduction" / "matched_loro" / "folds"
    (root / "matched_common").mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    target_rows: list[dict[str, Any]] = []
    for run in config["comparison"]["runs"]:
        with np.load(corrected_root / "folds" / "erp_voltage" / f"heldout_run-{run}.npz", allow_pickle=False) as corrected, np.load(
            duet_fold_root / f"heldout_run-{run}.npz", allow_pickle=False
        ) as duet:
            corrected_channels = list(corrected["channel_names"].astype(str))
            duet_channels = list(duet["channel_names"].astype(str))
            if set(corrected_channels) != set(duet_channels):
                raise ValueError(f"Cannot match channel sets in run-{run}")
            order = np.asarray([duet_channels.index(name) for name in corrected_channels])
            duet_indices = duet["sample_index"].astype(int)
            duet_rows_by_sample = {sample: index for index, sample in enumerate(duet_indices)}
            common = np.asarray(
                [sample for sample in np.flatnonzero(corrected["valid_lag_mask"]) if sample in duet_rows_by_sample], dtype=int
            )
            duet_row = np.asarray([duet_rows_by_sample[sample] for sample in common], dtype=int)
            corrected_y = corrected["original"][common].astype(np.float64)
            corrected_p = corrected["feature_prediction"][common].astype(np.float64) + corrected["intercept"][np.newaxis, :]
            duet_y = duet["observed"][duet_row][:, order].astype(np.float64)
            duet_p = duet["prediction"][duet_row][:, order].astype(np.float64)
            alpha_corrected = float(corrected["alpha"])
            alpha_duet = float(duet["selected_alpha"])
            evaluations = (
                ("corrected_prediction_on_corrected_target", corrected_y, corrected_p, alpha_corrected),
                ("duet_prediction_on_corrected_target", corrected_y, duet_p, alpha_duet),
                ("corrected_prediction_on_duet_target", duet_y, corrected_p, alpha_corrected),
                ("duet_prediction_on_duet_target", duet_y, duet_p, alpha_duet),
            )
            for label, observed, prediction, alpha in evaluations:
                rows.extend(
                    _metric_rows(
                        pipeline=label,
                        fold=f"heldout_run-{run}",
                        outcome="erp_voltage_common_valid",
                        channel_names=corrected_channels,
                        y_true=observed,
                        y_pred=prediction,
                        alpha=alpha,
                    )
                )
            target_metrics = _channel_metrics(corrected_y, duet_y)
            prediction_agreement = _channel_metrics(corrected_p, duet_p)
            for index, channel in enumerate(corrected_channels):
                target_rows.append(
                    {
                        "heldout_run": run,
                        "channel": channel,
                        "n_common_samples": common.size,
                        "target_pearson_r": target_metrics["pearson_r"][index],
                        "target_r2_duet_as_prediction_of_corrected": target_metrics["prediction_r2"][index],
                        "prediction_pearson_r": prediction_agreement["pearson_r"][index],
                        "prediction_r2_duet_as_prediction_of_corrected": prediction_agreement["prediction_r2"][index],
                    }
                )
            np.savez_compressed(
                root / "matched_common" / f"heldout_run-{run}.npz",
                sample_index=common,
                time_seconds=common.astype(float) / 64.0,
                channel_names=np.asarray(corrected_channels),
                corrected_observed=corrected_y.astype(np.float32),
                corrected_prediction=corrected_p.astype(np.float32),
                duet_observed=duet_y.astype(np.float32),
                duet_prediction=duet_p.astype(np.float32),
            )
    channels = _write_table(root / "matched_common" / "channel_scores.tsv", rows)
    summary = _fold_summary(channels)
    summary.to_csv(root / "matched_common" / "fold_scores.tsv", sep="\t", index=False)
    _write_table(root / "matched_common" / "target_and_prediction_agreement.tsv", target_rows)
    return summary


def _audit_rows() -> list[dict[str, str]]:
    return [
        {"dimension": "Target", "corrected": "0.1-30 Hz preprocessed voltage plus derived log alpha/beta power", "duet_paper_proxy": "1-10 Hz voltage only", "implication": "ERP targets are not numerically equivalent; DUET has no alpha/beta benchmark."},
        {"dimension": "EEG preprocessing", "corrected": "Existing upstream-preprocessed 512 Hz 0.1-30 Hz filtered FIF, then resampled to 64 Hz", "duet_paper_proxy": "Raw EDF -> 64 Hz -> average reference -> curated ICA -> spline interpolation -> 1-10 Hz", "implication": "Order and passband can materially alter the target."},
        {"dimension": "Predictors", "corrected": "39 columns: partner envelope, positive derivative, 32-band cochleogram, phoneme, syllable, surprisal, entropy, self EMG", "duet_paper_proxy": "11 columns: partner envelope, F0, F1/F2, phoneme, syllable, token, surprisal, entropy, function/content word", "implication": "Feature spaces test different nuisance hypotheses."},
        {"dimension": "Speaker role", "corrected": "recording selected by site policy acoustic/linguistic; recording selected by site policy EMG", "duet_paper_proxy": "All predictors are other/partner speech (recording selected by site policy)", "implication": "Role mapping agrees for shared speech predictors."},
        {"dimension": "Lag convention", "corrected": "0..51 samples: predictor history, 0..0.796875 s", "duet_paper_proxy": "SpyEEG order 63..-12 samples: -0.1875..0.984375 s", "implication": "DUET includes future and longer past support."},
        {"dimension": "Boundaries/masks", "corrected": "Continuous runs; artifact/signal/edge and corrected lexical-missing masks; gaps retained", "duet_paper_proxy": "Four 60 s blocks/run; both lag edges dropped per block; no artifact or LM-missing response mask", "implication": "Training/evaluation samples differ."},
        {"dimension": "Outer CV", "corrected": "8-fold leave-one-run-out", "duet_paper_proxy": "5-fold GroupKFold by run across 32 blocks", "implication": "Native fold summaries are not directly paired."},
        {"dimension": "Inner CV", "corrected": "Leave-one-remaining-run-out", "duet_paper_proxy": "4-fold GroupKFold by segment_id", "implication": "DUET inner train/validation can contain different blocks from the same run."},
        {"dimension": "X scaling", "corrected": "Each unlagged feature scaled once on training lag support; scale repeated across lags", "duet_paper_proxy": "Every lagged design column scaled independently", "implication": "Penalty geometry differs."},
        {"dimension": "Y/intercept", "corrected": "Y unscaled; explicit unpenalized intercept", "duet_paper_proxy": "Y scaled per channel; fit_intercept=false; train means restored for original-unit scoring", "implication": "Equivalent mean restoration, different fitting parameterization."},
        {"dimension": "Ridge penalty", "corrected": "SSE + alpha*||B||^2 (absolute alpha)", "duet_paper_proxy": "SpyEEG denominator eigenvalue + mean_positive_eigenvalue*alpha", "implication": "Identical alpha numbers imply different regularization."},
        {"dimension": "Grid", "corrected": "50 log-spaced 1e-2..1e8", "duet_paper_proxy": "50 log-spaced 1e-2..1e8", "implication": "Grid labels match, effective penalties do not."},
        {"dimension": "Selection", "corrected": "Mean channel prediction R², equal channel/fold weight, larger-alpha exact tie", "duet_paper_proxy": "Mean channel Pearson r, then nanmean folds, first/smaller-alpha tie", "implication": "Metric and tie rule differ."},
        {"dimension": "Paper revision certainty", "corrected": "Committed v2 pilot", "duet_paper_proxy": "HEAD 4928b784 plus completed May 7-9 workflow log; no tag/release", "implication": "Best recoverable proxy, not an immutable paper archive."},
    ]


def _sample_accounting(config: dict[str, Any], root: Path) -> pd.DataFrame:
    cache = Path(config["paths"]["corrected_pilot_root"]) / "cache" / "inputs"
    rows: list[dict[str, Any]] = []
    for run in config["comparison"]["runs"]:
        with np.load(cache / f"run-{run}.npz", allow_pickle=False) as corrected, np.load(
            root / "duet_reproduction" / "matched_loro" / "folds" / f"heldout_run-{run}.npz", allow_pickle=False
        ) as duet, np.load(root / "matched_common" / f"heldout_run-{run}.npz", allow_pickle=False) as common:
            valid_raw = corrected["valid_raw"].astype(bool)
            valid_lag = corrected["valid_lag"].astype(bool)
            missing = corrected["missing_lm_response"].astype(bool)
            n_total = int(valid_lag.size)
            rows.append(
                {
                    "run": run,
                    "total_samples": n_total,
                    "corrected_valid_samples": int(valid_lag.sum()),
                    "corrected_valid_seconds": float(valid_lag.sum() / 64.0),
                    "corrected_excluded_samples": int((~valid_lag).sum()),
                    "corrected_base_invalid_samples_nonexclusive": int((~valid_raw).sum()),
                    "corrected_lag_history_only_samples": int(np.count_nonzero((~valid_lag) & valid_raw & (~missing))),
                    "corrected_missing_lexical_lag_support_samples_nonexclusive": int(missing.sum()),
                    "duet_valid_samples": int(duet["sample_index"].size),
                    "duet_valid_seconds": float(duet["sample_index"].size / 64.0),
                    "duet_block_lag_edge_excluded_samples": int(n_total - duet["sample_index"].size),
                    "common_valid_samples": int(common["sample_index"].size),
                    "common_valid_seconds": float(common["sample_index"].size / 64.0),
                }
            )
    return _write_table(root / "sample_accounting.tsv", rows)


def _write_source_manifest(config: dict[str, Any], root: Path) -> None:
    repo = Path(config["paths"]["duet_repository"])
    paths = [
        repo / "config" / name
        for name in ("config.yaml", "paths.yaml", "preprocessing.yaml", "features.yaml", "trf.yaml")
    ]
    paths.extend(
        [
            repo / "pyproject.toml",
            repo / "src" / "duet" / "trf" / "pipeline.py",
            repo / "src" / "duet" / "trf" / "config.py",
            repo / "src" / "duet" / "features" / "acoustic" / "envelope.py",
            repo / "src" / "duet" / "preprocessing" / "downsampling.py",
            repo / "src" / "duet" / "preprocessing" / "reref.py",
            repo / "src" / "duet" / "preprocessing" / "ica.py",
            repo / "src" / "duet" / "preprocessing" / "interpolation.py",
            repo / "src" / "duet" / "preprocessing" / "filtering.py",
            Path(config["duet_paper_proxy"]["evidence_log"]),
        ]
    )
    rows = [{"path": str(path), "sha256": _sha256(path)} for path in paths]
    _write_table(root / "duet_source_manifest.tsv", rows)


def _write_validation(config: dict[str, Any], root: Path) -> None:
    alpha_cfg = config["comparison"]["alpha_grid"]
    alphas = np.logspace(np.log10(float(alpha_cfg["minimum"])), np.log10(float(alpha_cfg["maximum"])), int(alpha_cfg["count"]))
    corrected_selection_ok = True
    reconstruction_max = 0.0
    for path in sorted((root / "corrected_metric_selection").glob("*_pearson_selection.npz")):
        with np.load(path, allow_pickle=False) as fold:
            expected = _select_alpha(fold["inner_mean_scores"], alphas, larger_tie=True)
            corrected_selection_ok &= expected == float(fold["selected_alpha"])
    for path in sorted((root / "corrected_metric_selection").glob("*_pearson_selected.npz")):
        with np.load(path, allow_pickle=False) as fold:
            reconstruction_max = max(reconstruction_max, float(fold["reconstruction_max_abs"]))

    duet_selection_ok = True
    duet_fold_isolation = True
    for scheme in ("native_5fold", "matched_loro"):
        for path in sorted((root / "duet_reproduction" / scheme / "folds").glob("*.npz")):
            with np.load(path, allow_pickle=False) as fold:
                expected = _select_alpha(fold["inner_mean_pearson"], alphas, larger_tie=False)
                duet_selection_ok &= expected == float(fold["selected_alpha"])
                duet_fold_isolation &= set(fold["train_segment_ids"].astype(str)).isdisjoint(
                    set(fold["test_segment_ids"].astype(str))
                )

    common_exact = True
    corrected_root = Path(config["paths"]["corrected_pilot_root"])
    for run in config["comparison"]["runs"]:
        with np.load(root / "matched_common" / f"heldout_run-{run}.npz", allow_pickle=False) as common, np.load(
            corrected_root / "folds" / "erp_voltage" / f"heldout_run-{run}.npz", allow_pickle=False
        ) as corrected, np.load(
            root / "duet_reproduction" / "matched_loro" / "folds" / f"heldout_run-{run}.npz", allow_pickle=False
        ) as duet:
            expected = np.intersect1d(np.flatnonzero(corrected["valid_lag_mask"]), duet["sample_index"].astype(int))
            common_exact &= np.array_equal(common["sample_index"], expected)

    score_files = [
        root / "corrected_saved" / "channel_scores.tsv",
        root / "corrected_metric_selection" / "channel_scores.tsv",
        root / "duet_reproduction" / "native_5fold" / "channel_scores.tsv",
        root / "duet_reproduction" / "matched_loro" / "channel_scores.tsv",
        root / "matched_common" / "channel_scores.tsv",
    ]
    undefined_counts = {}
    constant_counts = {}
    for path in score_files:
        table = pd.read_csv(path, sep="\t")
        undefined_counts[str(path.relative_to(root))] = int(table["pearson_r"].isna().sum())
        constant_counts[str(path.relative_to(root))] = {
            "observed": int(table["constant_observed"].astype(bool).sum()),
            "prediction": int(table["constant_prediction"].astype(bool).sum()),
        }
    checks = {
        "corrected_pearson_alpha_larger_tie_rule_reproduced": bool(corrected_selection_ok),
        "duet_native_first_max_tie_rule_reproduced": bool(duet_selection_ok),
        "duet_outer_train_test_segments_disjoint": bool(duet_fold_isolation),
        "common_samples_equal_exact_index_intersection": bool(common_exact),
        "subtraction_reconstruction_max_abs": reconstruction_max,
        "undefined_pearson_counts": undefined_counts,
        "constant_signal_counts": constant_counts,
        "negative_r2_retained": True,
        "full_prediction_for_r2": "feature_prediction + fitted intercept for corrected; train-mean-restored original-unit prediction for DUET",
    }
    if not all((corrected_selection_ok, duet_selection_ok, duet_fold_isolation, common_exact)):
        raise AssertionError(f"Comparison validation failed: {checks}")
    _write_json(root / "validation.json", checks)


def _write_report(config: dict[str, Any], root: Path) -> None:
    audit = _write_table(root / "pipeline_differences.tsv", _audit_rows())
    accounting = _sample_accounting(config, root)
    _write_source_manifest(config, root)
    _write_validation(config, root)
    corrected = pd.read_csv(root / "corrected_saved" / "fold_scores.tsv", sep="\t")
    selection = pd.read_csv(root / "corrected_metric_selection" / "fold_scores.tsv", sep="\t")
    selected = pd.read_csv(root / "corrected_metric_selection" / "selected_alphas.tsv", sep="\t")
    native = pd.read_csv(root / "duet_reproduction" / "native_5fold" / "fold_scores.tsv", sep="\t")
    loro = pd.read_csv(root / "duet_reproduction" / "matched_loro" / "fold_scores.tsv", sep="\t")
    common = pd.read_csv(root / "matched_common" / "fold_scores.tsv", sep="\t")

    def compact(frame: pd.DataFrame, columns: Sequence[str]) -> str:
        return frame.loc[:, list(columns)].to_markdown(index=False)

    selection_means = selection.groupby(["pipeline", "outcome"], as_index=False)[
        ["mean_channel_pearson_r", "mean_channel_prediction_r2", "mean_channel_prediction_variance_ratio"]
    ].mean()
    common_means = common.groupby("pipeline", as_index=False)[
        ["mean_channel_pearson_r", "mean_channel_prediction_r2", "mean_channel_prediction_variance_ratio"]
    ].mean()
    paired = pd.read_csv(root / "corrected_metric_selection" / "paired_channel_differences.tsv", sep="\t")
    paired_means = paired.groupby("outcome", as_index=False)[
        ["delta_pearson_r_pearson_minus_r2", "delta_prediction_r2_pearson_minus_r2"]
    ].mean()
    common_lookup = common_means.set_index("pipeline")
    corrected_common_r = float(common_lookup.loc["corrected_prediction_on_corrected_target", "mean_channel_pearson_r"])
    duet_on_corrected_r = float(common_lookup.loc["duet_prediction_on_corrected_target", "mean_channel_pearson_r"])
    corrected_on_duet_r = float(common_lookup.loc["corrected_prediction_on_duet_target", "mean_channel_pearson_r"])
    duet_common_r = float(common_lookup.loc["duet_prediction_on_duet_target", "mean_channel_pearson_r"])
    native_mean_r = float(native["mean_channel_pearson_r"].mean())
    corrected_erp_mean_r = float(corrected.loc[corrected["outcome"] == "erp_voltage", "mean_channel_pearson_r"].mean())
    alpha_changes = int((~selected["same_alpha"].astype(bool)).sum())
    reconstruction = []
    for path in sorted((root / "corrected_metric_selection").glob("*_pearson_selected.npz")):
        with np.load(path, allow_pickle=False) as fold:
            reconstruction.append(float(fold["reconstruction_max_abs"]))
    runtime_rows = []
    for path in sorted((root / "runtime").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        runtime_rows.append(
            {
                "stage": payload["stage"],
                "elapsed_seconds": payload["elapsed_seconds"],
                "peak_memory_gib": payload["peak_memory_bytes"] / 1024**3,
            }
        )
    runtime_frame = pd.DataFrame(runtime_rows)
    lines = [
        "# Sub-005 corrected-TRF versus DUET comparison",
        "",
        "## Scope and provenance",
        "",
        f"The DUET paper proxy is commit `{config['duet_paper_proxy']['commit']}`. {config['duet_paper_proxy']['caveat']}",
        "The final historical `duet-reviewing` derivative tree is absent. The changed current envelope setting was regenerated from immutable audio/IPU inputs; surviving F0 and linguistic derivatives were hashed. Therefore this is source-faithful but cannot be certified byte-identical to the May 2026 run.",
        "The repository declared VoxAtlas >=0.2.0 at the paper-proxy revision, but its current local DUET environment contains 0.1.1 and no lockfile records the May execution environment. The regenerated envelope therefore uses the declared 0.2.0 API; surviving May 5 F0/event derivatives retain their recorded provenance. This environment ambiguity is part of the reproduction uncertainty.",
        "",
        "## Actual pipeline differences",
        "",
        audit.to_markdown(index=False),
        "",
        "## Retained samples",
        "",
        "Corrected exclusions combine base signal/feature invalidity, lag histories that touch those invalid samples, and genuine missing-lexical-event lag support. The latter counts are nonexclusive with other reasons. DUET excludes exactly 75 response samples per 60 s block (300/run) for its bidirectional lag support and applies no additional artifact/LM response mask.",
        "",
        accounting.to_markdown(index=False),
        "",
        "## Saved corrected pilot rescored (full corrected sample)",
        "",
        compact(corrected, ["fold", "outcome", "selected_alpha", "n_samples", "mean_channel_pearson_r", "mean_channel_prediction_r2", "mean_channel_prediction_variance_ratio"]),
        "",
        "## DUET reproduction",
        "",
        "Native 5-fold GroupKFold results:",
        "",
        compact(native, ["fold", "selected_alpha", "n_samples", "mean_channel_pearson_r", "mean_channel_prediction_r2", "mean_channel_prediction_variance_ratio"]),
        "",
        "Outer leave-one-run-out DUET results (inner structure remains DUET's 4-fold segment grouping):",
        "",
        compact(loro, ["fold", "selected_alpha", "n_samples", "mean_channel_pearson_r", "mean_channel_prediction_r2", "mean_channel_prediction_variance_ratio"]),
        "",
        "No surviving published participant-level recording selected by site policy fold scores were found, so no numerical historical participant comparison is possible.",
        "",
        "## R²-selected versus Pearson-selected corrected model",
        "",
        selection_means.to_markdown(index=False),
        "",
        "Paired Pearson-selected minus R²-selected outer-test differences (channel/fold mean):",
        "",
        paired_means.to_markdown(index=False),
        "",
        selected.to_markdown(index=False),
        "",
        f"Pearson selection changed the penalty in {alpha_changes}/24 outer outcome folds. Maximum subtraction reconstruction error across Pearson-selected folds: `{max(reconstruction):.3g}`. The saved R²-selected folds use the same subtraction identity; DUET is a prediction benchmark and does not perform nuisance subtraction.",
        "",
        "## Exact common held-out samples",
        "",
        "Both models are out-of-sample under the same outer held-out run here. Because their targets differ, the table reports each prediction against both the corrected and DUET voltage targets; rows sharing a target are the directly comparable pair.",
        "",
        common_means.to_markdown(index=False),
        "",
        "## Diagnosis",
        "",
        f"Pearson-based tuning did not rescue the corrected model: it changed most alphas but slightly reduced mean held-out Pearson r for ERP, alpha, and beta. Thus weak prediction is not explained by using R² rather than r for regularisation selection. Native DUET appears stronger on its own voltage target (mean r {native_mean_r:.4f} versus corrected ERP {corrected_erp_mean_r:.4f}), but that native comparison mixes folds, samples, targets, features, lags, scaling, and solver conventions.",
        "",
        f"The exact common-sample comparison is more diagnostic. On the corrected 0.1-30 Hz target, corrected and DUET predictions are effectively tied (r {corrected_common_r:.4f} versus {duet_on_corrected_r:.4f}); on the DUET 1-10 Hz target, DUET is clearly better (r {duet_common_r:.4f} versus {corrected_on_duet_r:.4f}). This points primarily to target preprocessing plus its interaction with alignment/lags/features, not to the selection score. No clear implementation bug was found. Because several DUET settings co-vary, the present comparison cannot assign the gain uniquely to filtering, alignment, features, validation, or penalty normalization.",
        "",
        "Recommended next step: run one separately versioned target-only diagnostic—keep the corrected features, masks, lags, CV, scaling, intercept, and absolute-ridge solver fixed, but predict the DUET 1-10 Hz voltage target. That isolates the leading explanation without a broad parameter search. Remaining uncertainty is the missing byte-identical May 2026 derivative tree and unrecorded VoxAtlas environment.",
        "",
        "## Runtime",
        "",
        runtime_frame.to_markdown(index=False) if not runtime_frame.empty else "Runtime records were unavailable.",
        "",
        "No cohort fit or downstream EEG statistic was run.",
        "",
    ]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _provenance(config_path: Path, config: dict[str, Any], root: Path) -> None:
    duet_repo = Path(config["paths"]["duet_repository"])
    revision_repo = Path(__file__).resolve().parents[3]
    evidence = Path(config["duet_paper_proxy"]["evidence_log"])
    (root / "config_snapshot.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    package_versions = {}
    for package in ("numpy", "scipy", "mne", "scikit-learn", "spyeeg", "voxatlas", "pandas"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None
    payload = {
        "created_at": datetime.now(UTC).isoformat(),
        "config_path": str(config_path),
        "config_sha256": _sha256(config_path),
        "comparison_module": str(Path(__file__).resolve()),
        "comparison_module_sha256": _sha256(Path(__file__).resolve()),
        "revision_repository_commit_before_comparison_commit": _git(revision_repo, "rev-parse", "HEAD"),
        "duet_repository_commit": _git(duet_repo, "rev-parse", "HEAD"),
        "duet_repository_status": _git(duet_repo, "status", "--short"),
        "duet_evidence_log": str(evidence),
        "duet_evidence_log_sha256": _sha256(evidence),
        "historical_participant_scores_found": False,
        "historical_derivative_uncertainty": config["duet_paper_proxy"]["caveat"],
        "reproduction_environment_packages": package_versions,
        "declared_duet_environment_note": "DUET pyproject at the proxy revision pins NumPy 1.26.4/MNE 1.10.2, leaves SpyEEG unpinned, and requires VoxAtlas >=0.2.0; no historical lockfile was found.",
        "outer_test_independence": "All means/scales and alpha choices use outer-training data only; no held-out outcome calibration or rescaling.",
        "common_sample_rule": "Exact intersection of corrected valid_lag_mask indices and DUET per-segment lag-valid response indices within the same held-out run; timestamps are unchanged.",
        "platform": platform.platform(),
        "python": sys.version,
        "stage_runtime_files": [str(path) for path in sorted((root / "runtime").glob("*.json"))],
    }
    _write_json(root / "provenance.json", payload)


def _peak_memory_bytes() -> int:
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


def run(config_path: Path, *, stage: str = "all") -> Path:
    started = time.perf_counter()
    config = _load_yaml(config_path)
    if config["comparison"]["subject"] != site_selection("pilot_trf_participant") or config["comparison"]["runs"] != list(range(1, 9)):
        raise ValueError("This bounded comparison is locked to recording selected by site policy runs 1-8")
    root = Path(config["paths"]["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    if stage in {"rescore", "all"}:
        rescore_corrected(config, root)
    if stage in {"selection", "all"}:
        compare_corrected_selection(config, root)
    if stage in {"duet", "all"}:
        reproduce_duet(config, root)
    if stage in {"matched", "all"}:
        prepared = prepare_duet(config, root)
        matched_common_evaluation(config, root, prepared)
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
        _write_report(config, root)
        _provenance(config_path, config, root)
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=("rescore", "selection", "duet", "matched", "report", "all"), default="all")
    args = parser.parse_args(argv)
    root = run(args.config, stage=args.stage)
    print(f"Completed bounded TRF/DUET comparison: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
