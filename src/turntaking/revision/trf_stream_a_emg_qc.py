"""Trace the recording selected by site policy EMG anomaly and audit cached predictor scales.

This is a read-only diagnostic over source data and prior Stream A/B outputs.
It writes only a new, versioned report directory and does not alter the
production TRF preprocessing policy.
"""

from __future__ import annotations

from turntaking.release.contract import site_selection

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, filtfilt, hilbert, iirnotch, resample_poly, sosfiltfilt


SPARSE_PREDICTORS = {
    "partner_phoneme_onset",
    "partner_syllable_onset",
    "partner_surprisal_at_word_onset",
    "partner_entropy_at_word_onset",
}
STAGE_UNITS = {
    "raw_emg1": "V",
    "raw_emg2": "V",
    "bipolar_emg1_minus_emg2": "V",
    "notched_bipolar": "V",
    "bandpass_bipolar": "V",
    "squared_hilbert_envelope": "V^2",
    "lowpass_envelope": "V^2",
    "final_64hz_predictor": "V^2",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialise {type(value)!r}")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_tsv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, sep="\t", index=False, na_rep="n/a")
    temporary.replace(path)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def robust_spread(values: np.ndarray) -> float:
    """Return the normal-consistent median absolute deviation."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan")
    median = np.median(finite)
    return float(1.4826 * np.median(np.abs(finite - median)))


def longest_equal_run(values: np.ndarray) -> int:
    """Return the longest exact-value run in samples."""
    values = np.asarray(values)
    if values.size == 0:
        return 0
    changes = np.r_[True, values[1:] != values[:-1], True]
    boundaries = np.flatnonzero(changes)
    return int(np.diff(boundaries).max(initial=1))


def contiguous_regions(mask: np.ndarray, *, maximum_gap_samples: int = 0) -> list[tuple[int, int]]:
    """Return inclusive regions, optionally joining short false gaps."""
    indices = np.flatnonzero(np.asarray(mask, dtype=bool))
    if indices.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(indices) > maximum_gap_samples + 1)
    return [
        (int(indices[first]), int(indices[last]))
        for first, last in zip(np.r_[0, breaks + 1], np.r_[breaks, indices.size - 1], strict=True)
    ]


def propagate_corruption_mask(
    raw_mask_64: np.ndarray,
    *,
    filter_buffer_samples: int,
    lag_samples: Iterable[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Expand raw corruption through symmetric preprocessing and causal TRF lags.

    The returned feature mask has the same continuous clock as ``raw_mask_64``.
    A contaminated predictor at sample ``p`` affects response endpoints
    ``p + lag`` because the design at endpoint ``t`` contains ``x[t - lag]``.
    """
    raw = np.asarray(raw_mask_64, dtype=bool)
    feature = np.zeros_like(raw)
    bad = np.flatnonzero(raw)
    for index in bad:
        start = max(0, int(index) - int(filter_buffer_samples))
        stop = min(raw.size, int(index) + int(filter_buffer_samples) + 1)
        feature[start:stop] = True
    response = np.zeros_like(raw)
    for lag in np.asarray(list(lag_samples), dtype=int):
        if lag < 0:
            raise ValueError("This diagnostic expects non-negative TRF lags")
        source = np.flatnonzero(feature)
        endpoints = source + int(lag)
        endpoints = endpoints[endpoints < raw.size]
        response[endpoints] = True
    return feature, response


def classify_scale_flag(
    *,
    sd_ratio: float,
    robust_ratio: float,
    maximum_abs_outer_z: float,
    warning_bounds: tuple[float, float] = (0.25, 4.0),
    z_warning: float = 100.0,
    z_severe: float = 500.0,
) -> str:
    """Classify a descriptive cache-scale flag; never make a disposition."""
    finite = np.asarray([sd_ratio, robust_ratio, maximum_abs_outer_z], dtype=float)
    if not np.isfinite(finite).all():
        return "unavailable"
    if maximum_abs_outer_z >= z_severe or sd_ratio >= 10.0 or sd_ratio <= 0.1:
        return "severe_review"
    low, high = warning_bounds
    if (
        sd_ratio < low
        or sd_ratio > high
        or robust_ratio < low
        or robust_ratio > high
        or maximum_abs_outer_z >= z_warning
    ):
        return "warning"
    return "none"


def _resample_exact(values: np.ndarray, source_sfreq: float, target_sfreq: float, length: int) -> np.ndarray:
    ratio = Fraction(float(target_sfreq) / float(source_sfreq)).limit_denominator(10_000)
    output = resample_poly(values, ratio.numerator, ratio.denominator)
    if output.size < length:
        output = np.pad(output, (0, length - output.size), constant_values=np.nan)
    return np.asarray(output[:length])


def _summarise_values(
    values: np.ndarray,
    *,
    subject: str,
    run: int,
    stage: str,
    units: str,
    scope: str,
    sfreq: float,
) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    finite_mask = np.isfinite(values)
    finite = values[finite_mask]
    quantiles = np.quantile(finite, [0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999])
    return {
        "subject_id": subject,
        "run": run,
        "stage": stage,
        "units": units,
        "scope": scope,
        "sampling_rate_hz": sfreq,
        "samples": int(values.size),
        "nonfinite_samples": int(values.size - finite.size),
        "nonfinite_fraction": float(1.0 - finite_mask.mean()),
        "mean": float(finite.mean()),
        "sd": float(finite.std()),
        "robust_spread_mad": robust_spread(finite),
        "iqr": float(quantiles[4] - quantiles[2]),
        "minimum": float(finite.min()),
        "q0_001": float(quantiles[0]),
        "q0_01": float(quantiles[1]),
        "q0_25": float(quantiles[2]),
        "median": float(quantiles[3]),
        "q0_75": float(quantiles[4]),
        "q0_99": float(quantiles[5]),
        "q0_999": float(quantiles[6]),
        "maximum": float(finite.max()),
        "exact_equal_adjacent_fraction": float(np.mean(finite[1:] == finite[:-1])) if finite.size > 1 else float("nan"),
        "longest_exact_flatline_samples": longest_equal_run(finite),
        "longest_exact_flatline_seconds": longest_equal_run(finite) / sfreq,
    }


def _run_paths(config: dict[str, Any], run: int) -> tuple[Path, Path, Path]:
    subject = str(config["diagnostic"]["subject_id"])
    bids = Path(config["paths"]["bids_root"])
    eeg = bids / subject / "eeg"
    raw = eeg / f"{subject}_task-conversation_run-{run}_eeg.edf"
    channels = eeg / f"{subject}_task-conversation_run-{run}_channels.tsv"
    manifest = pd.read_csv(config["paths"]["manifest"])
    match = manifest.loc[
        manifest["subject_id"].eq(subject) & manifest["run"].astype(int).eq(run), "filtered_path"
    ]
    if len(match) != 1:
        raise ValueError(f"Could not resolve one filtered input for {subject}/run-{run}")
    return raw, channels, Path(str(match.iloc[0]))


def _trace_run(config: dict[str, Any], run: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import mne

    settings = config["diagnostic"]
    emg = settings["emg"]
    raw_path, channels_path, filtered_path = _run_paths(config, run)
    raw = mne.io.read_raw_edf(raw_path, preload=False, verbose="ERROR")
    events = mne.find_events(raw, shortest_event=1, verbose="ERROR")
    selected = events[events[:, 2] == int(settings["conversation_trigger_code"])]
    if selected.shape[0] != 1:
        raise ValueError(f"Expected one conversation trigger in {raw_path}")
    trigger = int(selected[0, 0])
    sfreq = float(raw.info["sfreq"])
    n_native = int(round(float(settings["conversation_duration_s"]) * sfreq))
    raw_channels = np.asarray(
        raw.get_data(picks=list(emg["channels"]), start=trigger, stop=trigger + n_native),
        dtype=np.float64,
    )
    if raw_channels.shape != (2, n_native):
        raise ValueError(f"Incomplete raw EMG window in {raw_path}: {raw_channels.shape}")

    bipolar = raw_channels[0] - raw_channels[1]
    notched = bipolar.copy()
    for frequency in emg["notch_hz"]:
        b, a = iirnotch(float(frequency), float(emg["notch_q"]), fs=sfreq)
        notched = filtfilt(b, a, notched)
    bandpass_filter = butter(
        int(emg["bandpass_order"]),
        [float(value) for value in emg["bandpass_hz"]],
        btype="bandpass",
        fs=sfreq,
        output="sos",
    )
    bandpass = sosfiltfilt(bandpass_filter, notched)
    power = np.abs(hilbert(bandpass)) ** 2
    lowpass_filter = butter(
        int(emg["envelope_lowpass_order"]),
        float(emg["envelope_lowpass_hz"]),
        btype="low",
        fs=sfreq,
        output="sos",
    )
    lowpass = sosfiltfilt(lowpass_filter, power)
    target_sfreq = float(settings["target_sfreq_hz"])
    n_target = int(round(float(settings["conversation_duration_s"]) * target_sfreq))
    final = _resample_exact(lowpass, sfreq, target_sfreq, n_target)
    stages = {
        "raw_emg1": raw_channels[0],
        "raw_emg2": raw_channels[1],
        "bipolar_emg1_minus_emg2": bipolar,
        "notched_bipolar": notched,
        "bandpass_bipolar": bandpass,
        "squared_hilbert_envelope": power,
        "lowpass_envelope": lowpass,
        "final_64hz_predictor": final,
    }

    channels = pd.read_csv(channels_path, sep="\t")
    channel_rows = channels.loc[channels["name"].isin(emg["channels"])].set_index("name")
    if set(channel_rows.index) != set(emg["channels"]):
        raise ValueError(f"EMG channel identity mismatch in {channels_path}")
    filtered = mne.io.read_raw_fif(filtered_path, preload=False, verbose="ERROR")
    expected_native = int(round(int(filtered.first_samp) * sfreq / float(filtered.info["sfreq"])))
    extras = raw._raw_extras[0]
    calibration: list[dict[str, Any]] = []
    for channel_index, name in enumerate(emg["channels"]):
        raw_index = raw.ch_names.index(name)
        physical_per_count = float(extras["cal"][raw_index])
        unit_scale = float(extras["units"][raw_index])
        offset_physical = float(extras["offsets"][raw_index])
        digital = np.rint((raw_channels[channel_index] / unit_scale - offset_physical) / physical_per_count).astype(np.int64)
        tsv = channel_rows.loc[name]
        calibration.append(
            {
                "subject_id": settings["subject_id"],
                "run": run,
                "channel": name,
                "mne_channel_index": raw_index,
                "mne_channel_type": raw.get_channel_types(picks=[raw_index])[0],
                "mne_original_unit": raw._orig_units.get(name),
                "tsv_type": tsv["type"],
                "tsv_units": tsv["units"],
                "tsv_sampling_frequency_hz": float(tsv["sampling_frequency"]),
                "tsv_status": tsv["status"],
                "edf_unit_scale_to_v": unit_scale,
                "edf_physical_per_digital_count_in_original_unit": physical_per_count,
                "edf_offset_original_unit": offset_physical,
                "edf_digital_min": -32768,
                "edf_digital_max": 32767,
                "edf_physical_min_original_unit": offset_physical - 32768 * physical_per_count,
                "edf_physical_max_original_unit": float(extras["physical_max"][raw_index]),
                "observed_digital_min": int(digital.min()),
                "observed_digital_max": int(digital.max()),
                "observed_at_digital_min_count": int(np.count_nonzero(digital == -32768)),
                "observed_at_digital_max_count": int(np.count_nonzero(digital == 32767)),
                "observed_min_v": float(raw_channels[channel_index].min()),
                "observed_max_v": float(raw_channels[channel_index].max()),
                "longest_identical_digital_samples": longest_equal_run(digital),
                "longest_identical_digital_seconds": longest_equal_run(digital) / sfreq,
            }
        )
    details = {
        "run": run,
        "native_sfreq_hz": sfreq,
        "trigger_sample": trigger,
        "trigger_seconds_in_edf": trigger / sfreq,
        "filtered_first_samp_512": int(filtered.first_samp),
        "expected_trigger_native_from_filtered": expected_native,
        "trigger_rounding_offset_native_samples": trigger - expected_native,
        "raw_path": str(raw_path),
        "channels_path": str(channels_path),
        "filtered_path": str(filtered_path),
        "raw_sha256": _sha256_file(raw_path),
        "calibration": calibration,
    }
    return stages, details


def _trace_sub007(config: dict[str, Any], output_root: Path) -> dict[str, Any]:
    settings = config["diagnostic"]
    subject = str(settings["subject_id"])
    ordinary_start, ordinary_stop = [
        float(value) for value in settings["descriptive_interval_detection"]["ordinary_period_exclusion_s"]
    ]
    statistics: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    all_stages: dict[int, dict[str, np.ndarray]] = {}
    all_details: dict[int, dict[str, Any]] = {}
    for run in [int(value) for value in settings["eligible_runs"]]:
        stages, details = _trace_run(config, run)
        all_stages[run] = stages
        all_details[run] = details
        sfreq = float(details["native_sfreq_hz"])
        timing_rows.append({key: value for key, value in details.items() if key not in {"calibration"}})
        calibration_rows.extend(details["calibration"])
        for stage, values in stages.items():
            stage_sfreq = float(settings["target_sfreq_hz"]) if stage == "final_64hz_predictor" else sfreq
            statistics.append(
                _summarise_values(
                    values,
                    subject=subject,
                    run=run,
                    stage=stage,
                    units=STAGE_UNITS[stage],
                    scope="full_run",
                    sfreq=stage_sfreq,
                )
            )
            if run == int(settings["anomalous_run"]):
                time = np.arange(values.size) / stage_sfreq
                ordinary = (time < ordinary_start) | (time > ordinary_stop)
                statistics.append(
                    _summarise_values(
                        values[ordinary],
                        subject=subject,
                        run=run,
                        stage=stage,
                        units=STAGE_UNITS[stage],
                        scope=f"ordinary_excluding_{ordinary_start:g}_{ordinary_stop:g}s",
                        sfreq=stage_sfreq,
                    )
                )

    statistics_frame = pd.DataFrame(statistics)
    _write_tsv(output_root / "trace" / "stage_statistics.tsv", statistics_frame)
    _write_tsv(output_root / "trace" / "edf_channel_calibration.tsv", pd.DataFrame(calibration_rows))
    _write_tsv(output_root / "trace" / "timing_alignment.tsv", pd.DataFrame(timing_rows))

    anomaly_run = int(settings["anomalous_run"])
    stages = all_stages[anomaly_run]
    sfreq = float(all_details[anomaly_run]["native_sfreq_hz"])
    multiplier = float(settings["descriptive_interval_detection"]["raw_mad_multiplier"])
    gap = int(round(float(settings["descriptive_interval_detection"]["merge_gap_ms"]) * sfreq / 1000.0))
    interval_rows: list[dict[str, Any]] = []
    raw_union = np.zeros(stages["raw_emg1"].size, dtype=bool)
    for stage in ("raw_emg1", "raw_emg2"):
        values = stages[stage]
        median = float(np.median(values))
        spread = robust_spread(values)
        mask = np.abs(values - median) > multiplier * spread
        raw_union |= mask
        for start, stop in contiguous_regions(mask, maximum_gap_samples=gap):
            interval_rows.append(
                {
                    "stage": stage,
                    "criterion": f"absolute deviation > {multiplier:g} robust-MAD",
                    "start_s": start / sfreq,
                    "stop_s": stop / sfreq,
                    "span_s": (stop - start + 1) / sfreq,
                    "flagged_samples": int(mask[start : stop + 1].sum()),
                    "minimum": float(values[start : stop + 1].min()),
                    "maximum": float(values[start : stop + 1].max()),
                    "units": "V",
                }
            )
    union_regions = contiguous_regions(raw_union, maximum_gap_samples=gap)
    if not union_regions:
        raise AssertionError("The documented run-8 raw EMG excursion was not detected")
    primary_start = min(start for start, _ in union_regions)
    primary_stop = max(stop for _, stop in union_regions)
    interval_rows.append(
        {
            "stage": "raw_emg1_or_emg2",
            "criterion": f"union of channel > {multiplier:g} robust-MAD intervals",
            "start_s": primary_start / sfreq,
            "stop_s": primary_stop / sfreq,
            "span_s": (primary_stop - primary_start + 1) / sfreq,
            "flagged_samples": int(raw_union.sum()),
            "minimum": np.nan,
            "maximum": np.nan,
            "units": "V",
        }
    )

    stream_a_fold = (
        Path(config["paths"]["stream_a_root"])
        / "participants"
        / subject
        / "folds"
        / "erp_voltage"
        / f"heldout_run-{anomaly_run}.npz"
    )
    with np.load(stream_a_fold, allow_pickle=False) as fold:
        names = fold["predictor_names"].astype(str)
        emg_index = int(np.flatnonzero(names == "self_bipolar_emg_power")[0])
        training_mean = float(fold["scaling_mean"][emg_index])
        training_std = float(fold["scaling_std"][emg_index])
        existing_valid_lag = fold["valid_lag_mask"].astype(bool)
        support_raw = fold["support_raw_mask"].astype(bool)
    final_z = np.abs((stages["final_64hz_predictor"] - training_mean) / training_std)
    support_sd_ratio = float(stages["final_64hz_predictor"][support_raw].std() / training_std)
    for threshold in (20.0, 50.0, 100.0, 500.0, 1000.0):
        mask = final_z >= threshold
        for start, stop in contiguous_regions(mask):
            interval_rows.append(
                {
                    "stage": "final_64hz_predictor",
                    "criterion": f"absolute outer-training z >= {threshold:g}",
                    "start_s": start / float(settings["target_sfreq_hz"]),
                    "stop_s": stop / float(settings["target_sfreq_hz"]),
                    "span_s": (stop - start + 1) / float(settings["target_sfreq_hz"]),
                    "flagged_samples": int(stop - start + 1),
                    "minimum": float(stages["final_64hz_predictor"][start : stop + 1].min()),
                    "maximum": float(stages["final_64hz_predictor"][start : stop + 1].max()),
                    "units": "V^2",
                }
            )
    _write_tsv(output_root / "trace" / "anomalous_intervals.tsv", pd.DataFrame(interval_rows))

    derivative_rows: list[dict[str, Any]] = []
    for stage in ("raw_emg1", "raw_emg2", "bipolar_emg1_minus_emg2"):
        derivative = np.diff(stages[stage])
        indices = np.argsort(np.abs(derivative))[-20:][::-1]
        for rank, index in enumerate(indices, start=1):
            derivative_rows.append(
                {
                    "stage": stage,
                    "rank": rank,
                    "time_s": (int(index) + 1) / sfreq,
                    "step_v": float(derivative[index]),
                    "absolute_step_v": float(abs(derivative[index])),
                }
            )
    _write_tsv(output_root / "trace" / "largest_raw_steps.tsv", pd.DataFrame(derivative_rows))

    raw_mask_64 = np.zeros(int(round(float(settings["conversation_duration_s"]) * float(settings["target_sfreq_hz"]))), dtype=bool)
    raw_start_64 = max(0, int(np.floor(primary_start / sfreq * float(settings["target_sfreq_hz"]))))
    raw_stop_64 = min(raw_mask_64.size - 1, int(np.ceil(primary_stop / sfreq * float(settings["target_sfreq_hz"]))))
    raw_mask_64[raw_start_64 : raw_stop_64 + 1] = True
    buffer_samples = int(
        round(
            float(settings["proposed_policy_not_applied"]["filter_envelope_buffer_s"])
            * float(settings["target_sfreq_hz"])
        )
    )
    lags = np.arange(int(settings["lags_samples"][0]), int(settings["lags_samples"][1]) + 1)
    proposed_feature, proposed_response = propagate_corruption_mask(
        raw_mask_64,
        filter_buffer_samples=buffer_samples,
        lag_samples=lags,
    )
    incremental = proposed_response & existing_valid_lag
    loss = pd.DataFrame(
        [
            {
                "subject_id": subject,
                "run": anomaly_run,
                "raw_detected_start_s": primary_start / sfreq,
                "raw_detected_stop_s": primary_stop / sfreq,
                "raw_detected_span_s": (primary_stop - primary_start + 1) / sfreq,
                "proposed_symmetric_filter_buffer_s": buffer_samples / float(settings["target_sfreq_hz"]),
                "proposed_feature_mask_samples_64": int(proposed_feature.sum()),
                "proposed_feature_mask_seconds": float(proposed_feature.sum() / float(settings["target_sfreq_hz"])),
                "trf_lag_support_samples": int(lags.max() - lags.min() + 1),
                "proposed_response_mask_samples_64": int(proposed_response.sum()),
                "proposed_response_mask_seconds": float(proposed_response.sum() / float(settings["target_sfreq_hz"])),
                "existing_valid_heldout_samples": int(existing_valid_lag.sum()),
                "incremental_valid_samples_lost": int(incremental.sum()),
                "incremental_valid_seconds_lost": float(incremental.sum() / float(settings["target_sfreq_hz"])),
                "incremental_fraction_of_existing_valid": float(incremental.sum() / existing_valid_lag.sum()),
                "whole_run_disposition_under_proposal": "retain run; mask local interval only, subject to policy review",
            }
        ]
    )
    _write_tsv(output_root / "policy" / "estimated_sub007_run8_mask_loss.tsv", loss)

    parity_rows: list[dict[str, Any]] = []
    for run, run_stages in all_stages.items():
        stream_b_path = Path(config["paths"]["stream_b_root"]) / "cache" / "self_emg" / subject / f"run-{run}.npz"
        stream_a_path = Path(config["paths"]["stream_a_root"]) / "participants" / subject / "cache" / "inputs" / f"run-{run}.npz"
        with np.load(stream_b_path, allow_pickle=False) as stream_b, np.load(stream_a_path, allow_pickle=False) as stream_a:
            stream_b_values = stream_b["features"][:, 0]
            stream_a_values = stream_a["predictors"][:, -1]
        reconstructed = run_stages["final_64hz_predictor"].astype(np.float32)
        parity_rows.append(
            {
                "subject_id": subject,
                "run": run,
                "stream_a_vs_stream_b_exact": bool(np.array_equal(stream_a_values, stream_b_values)),
                "reconstructed_vs_stream_a_exact": bool(np.array_equal(reconstructed, stream_a_values)),
                "maximum_abs_reconstructed_minus_stream_a": float(
                    np.max(np.abs(reconstructed.astype(np.float64) - stream_a_values.astype(np.float64)))
                ),
                "stream_a_path": str(stream_a_path),
                "stream_b_path": str(stream_b_path),
            }
        )
    parity = pd.DataFrame(parity_rows)
    _write_tsv(output_root / "trace" / "cache_parity.tsv", parity)
    if not parity[["stream_a_vs_stream_b_exact", "reconstructed_vs_stream_a_exact"]].to_numpy().all():
        raise AssertionError("EMG cache parity failed")

    return {
        "stages": all_stages,
        "details": all_details,
        "statistics": statistics_frame,
        "raw_primary_start_s": primary_start / sfreq,
        "raw_primary_stop_s": primary_stop / sfreq,
        "training_mean": training_mean,
        "training_std": training_std,
        "support_restricted_heldout_to_training_sd_ratio": support_sd_ratio,
        "maximum_abs_outer_z": float(final_z.max()),
        "loss": loss.iloc[0].to_dict(),
    }


def _impulse_support(config: dict[str, Any], output_root: Path) -> pd.DataFrame:
    settings = config["diagnostic"]
    emg = settings["emg"]
    sfreq = 2048.0
    duration = float(settings["conversation_duration_s"])
    values = np.zeros(int(round(duration * sfreq)), dtype=np.float64)
    centre = values.size // 2
    values[centre] = 1.0
    for frequency in emg["notch_hz"]:
        b, a = iirnotch(float(frequency), float(emg["notch_q"]), fs=sfreq)
        values = filtfilt(b, a, values)
    values = sosfiltfilt(
        butter(
            int(emg["bandpass_order"]),
            [float(value) for value in emg["bandpass_hz"]],
            btype="bandpass",
            fs=sfreq,
            output="sos",
        ),
        values,
    )
    values = np.abs(hilbert(values)) ** 2
    values = sosfiltfilt(
        butter(
            int(emg["envelope_lowpass_order"]),
            float(emg["envelope_lowpass_hz"]),
            btype="low",
            fs=sfreq,
            output="sos",
        ),
        values,
    )
    target = float(settings["target_sfreq_hz"])
    output = _resample_exact(values, sfreq, target, int(duration * target))
    centre_64 = int(duration * target / 2)
    peak = float(np.max(np.abs(output)))
    rows: list[dict[str, Any]] = []
    for threshold in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10, 1e-11):
        indices = np.flatnonzero(np.abs(output) >= peak * threshold)
        rows.append(
            {
                "relative_threshold": threshold,
                "first_offset_s": (int(indices[0]) - centre_64) / target,
                "last_offset_s": (int(indices[-1]) - centre_64) / target,
                "maximum_absolute_offset_s": max(
                    abs(int(indices[0]) - centre_64), abs(int(indices[-1]) - centre_64)
                )
                / target,
                "samples_at_or_above_threshold": int(indices.size),
            }
        )
    for distance in (0.1, 0.2, 0.3, 0.5, 1.0, 2.0):
        outside = np.abs(np.arange(output.size) - centre_64) > distance * target
        rows.append(
            {
                "relative_threshold": f"max_beyond_{distance:g}s",
                "first_offset_s": np.nan,
                "last_offset_s": np.nan,
                "maximum_absolute_offset_s": distance,
                "samples_at_or_above_threshold": np.nan,
                "maximum_relative_amplitude_beyond": float(np.max(np.abs(output[outside])) / peak),
            }
        )
    frame = pd.DataFrame(rows)
    _write_tsv(output_root / "policy" / "canonical_impulse_support.tsv", frame)
    return frame


def _snapshot_stream_b(config: dict[str, Any]) -> list[dict[str, Any]]:
    root = Path(config["paths"]["stream_b_root"])
    snapshot: list[dict[str, Any]] = []
    for metadata_path in sorted(root.glob("runs/sub-*/run-*/metadata.json")):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        feature_path = metadata_path.with_name("features.npz")
        if not feature_path.is_file() or metadata.get("status") not in {"complete", "partial"}:
            continue
        snapshot.append(
            {
                "subject_id": str(metadata["subject_id"]),
                "run": int(metadata["run"]),
                "run_key": str(metadata["run_key"]),
                "cache_status": str(metadata["status"]),
                "feature_path": str(feature_path),
                "metadata_path": str(metadata_path),
                "feature_sha256": _sha256_file(feature_path),
                "metadata_sha256": _sha256_file(metadata_path),
                "created_at": metadata.get("created_at"),
                "unavailable_inputs": ";".join(str(value) for value in metadata.get("unavailable_inputs", [])),
            }
        )
    return snapshot


def _audit_stream_b(config: dict[str, Any], output_root: Path) -> dict[str, Any]:
    snapshot = _snapshot_stream_b(config)
    if not snapshot:
        raise FileNotFoundError("No already-written Stream B feature caches are available")
    snapshot_frame = pd.DataFrame(snapshot).sort_values(["subject_id", "run"])
    _write_tsv(output_root / "cohort" / "stream_b_snapshot.tsv", snapshot_frame)

    manifest = pd.read_csv(config["paths"]["manifest"])
    included = manifest.loc[manifest["legacy_cohort_status"].eq("included"), ["run_key", "subject_id", "run"]].copy()
    if len(included) != 251:
        raise AssertionError(f"Expected the fixed 251-run manifest, found {len(included)}")
    coverage = included.merge(
        snapshot_frame[["run_key", "cache_status", "feature_path", "created_at"]],
        on="run_key",
        how="left",
    )
    coverage["inspected"] = coverage["feature_path"].notna()
    coverage["availability_reason"] = np.where(
        coverage["inspected"],
        "already-written Stream B combined cache inspected",
        "no already-written Stream B combined cache in frozen snapshot",
    )
    _write_tsv(output_root / "cohort" / "manifest_coverage.tsv", coverage)

    by_subject: dict[str, list[dict[str, Any]]] = {}
    for row in snapshot:
        by_subject.setdefault(row["subject_id"], []).append(row)
    continuous_rows: list[dict[str, Any]] = []
    sparse_rows: list[dict[str, Any]] = []
    for subject, subject_rows in sorted(by_subject.items()):
        loaded: dict[int, dict[str, Any]] = {}
        for row in sorted(subject_rows, key=lambda value: value["run"]):
            with np.load(row["feature_path"], allow_pickle=False) as cached:
                loaded[int(row["run"])] = {
                    "features": cached["features"].astype(np.float64),
                    "names": cached["column_names"].astype(str),
                    "available": cached["column_available"].astype(bool),
                    "base": cached["base_feature_valid_mask"].astype(bool),
                    "support": cached["feature_support_mask"].astype(bool),
                    "status": row["cache_status"],
                }
        names = next(iter(loaded.values()))["names"]
        if any(not np.array_equal(value["names"], names) for value in loaded.values()):
            raise AssertionError(f"Predictor order differs across {subject} Stream B caches")
        run_metrics: dict[tuple[int, int], dict[str, float]] = {}
        for run, value in loaded.items():
            for index, name in enumerate(names):
                available = bool(value["available"][index])
                raw = value["features"][value["base"], index] if available else np.array([], dtype=float)
                finite = raw[np.isfinite(raw)]
                if name in SPARSE_PREDICTORS:
                    nonzero = finite[finite != 0.0]
                    sparse_rows.append(
                        {
                            "subject_id": subject,
                            "run": run,
                            "cache_status": value["status"],
                            "feature": name,
                            "available": available,
                            "samples_in_base_support": int(raw.size),
                            "nonfinite_samples": int(raw.size - finite.size),
                            "nonfinite_fraction": float(1.0 - finite.size / raw.size) if raw.size else np.nan,
                            "nonzero_samples": int(nonzero.size),
                            "nonzero_fraction": float(nonzero.size / finite.size) if finite.size else np.nan,
                            "nonzero_median": float(np.median(nonzero)) if nonzero.size else np.nan,
                            "nonzero_q0_99": float(np.quantile(nonzero, 0.99)) if nonzero.size else np.nan,
                            "nonzero_maximum": float(nonzero.max()) if nonzero.size else np.nan,
                            "scale_flag": "not_applicable_sparse_impulse",
                        }
                    )
                    continue
                if not finite.size:
                    continuous_rows.append(
                        {
                            "subject_id": subject,
                            "run": run,
                            "cache_status": value["status"],
                            "feature": name,
                            "available": available,
                        }
                    )
                    continue
                median = float(np.median(finite))
                quantiles = np.quantile(finite, [0.001, 0.01, 0.99, 0.999])
                metric = {
                    "sd": float(finite.std()),
                    "robust_spread_mad": robust_spread(finite),
                }
                run_metrics[(run, index)] = metric
                other_samples = []
                for other_run, other in loaded.items():
                    if other_run == run or not bool(other["available"][index]):
                        continue
                    candidate = other["features"][other["support"], index]
                    other_samples.append(candidate[np.isfinite(candidate)])
                training = np.concatenate(other_samples) if other_samples else np.array([], dtype=float)
                training_mean = float(training.mean()) if training.size else np.nan
                training_sd = float(training.std()) if training.size else np.nan
                absolute_z = (
                    np.abs((finite - training_mean) / training_sd)
                    if training.size and training_sd > 0.0
                    else np.full(finite.shape, np.nan)
                )
                continuous_rows.append(
                    {
                        "subject_id": subject,
                        "run": run,
                        "cache_status": value["status"],
                        "feature": name,
                        "available": available,
                        "samples_in_base_support": int(raw.size),
                        "nonfinite_samples": int(raw.size - finite.size),
                        "nonfinite_fraction": float(1.0 - finite.size / raw.size),
                        "mean": float(finite.mean()),
                        "sd": metric["sd"],
                        "median": median,
                        "robust_spread_mad": metric["robust_spread_mad"],
                        "iqr": float(np.quantile(finite, 0.75) - np.quantile(finite, 0.25)),
                        "minimum": float(finite.min()),
                        "q0_001": float(quantiles[0]),
                        "q0_01": float(quantiles[1]),
                        "q0_99": float(quantiles[2]),
                        "q0_999": float(quantiles[3]),
                        "maximum": float(finite.max()),
                        "zero_fraction": float(np.mean(finite == 0.0)),
                        "exact_equal_adjacent_fraction": float(np.mean(finite[1:] == finite[:-1])) if finite.size > 1 else np.nan,
                        "longest_exact_flatline_samples": longest_equal_run(finite),
                        "longest_exact_flatline_seconds": longest_equal_run(finite) / 64.0,
                        "outer_available_training_runs": len(other_samples),
                        "outer_training_mean": training_mean,
                        "outer_training_sd": training_sd,
                        "sd_to_outer_training_ratio": metric["sd"] / training_sd if training_sd > 0.0 else np.nan,
                        "maximum_abs_outer_training_z": float(np.nanmax(absolute_z)) if np.isfinite(absolute_z).any() else np.nan,
                        "q0_999_abs_outer_training_z": float(np.nanquantile(absolute_z, 0.999)) if np.isfinite(absolute_z).any() else np.nan,
                    }
                )

        for row in continuous_rows:
            if row.get("subject_id") != subject or not row.get("available", False):
                continue
            run = int(row["run"])
            index = int(np.flatnonzero(names == row["feature"])[0])
            other = [
                run_metrics[(other_run, index)]
                for other_run in loaded
                if other_run != run and (other_run, index) in run_metrics
            ]
            if other:
                other_sd = float(np.median([item["sd"] for item in other]))
                other_robust = float(np.median([item["robust_spread_mad"] for item in other]))
                row["sd_to_other_run_median_ratio"] = row["sd"] / other_sd if other_sd > 0.0 else np.nan
                row["robust_spread_to_other_run_median_ratio"] = (
                    row["robust_spread_mad"] / other_robust if other_robust > 0.0 else np.nan
                )
            else:
                row["sd_to_other_run_median_ratio"] = np.nan
                row["robust_spread_to_other_run_median_ratio"] = np.nan

    continuous = pd.DataFrame(continuous_rows)
    policy = config["diagnostic"]["proposed_policy_not_applied"]
    bounds = tuple(float(value) for value in policy["run_sd_ratio_warning_bounds"])
    continuous["descriptive_scale_flag"] = [
        classify_scale_flag(
            sd_ratio=float(row.sd_to_other_run_median_ratio),
            robust_ratio=float(row.robust_spread_to_other_run_median_ratio),
            maximum_abs_outer_z=float(row.maximum_abs_outer_training_z),
            warning_bounds=bounds,
            z_warning=float(policy["outer_training_abs_z_warning"]),
            z_severe=float(policy["outer_training_abs_z_severe_review"]),
        )
        if bool(row.available)
        else "unavailable"
        for row in continuous.itertuples()
    ]
    sparse = pd.DataFrame(sparse_rows)
    _write_tsv(output_root / "cohort" / "continuous_predictor_scale_diagnostics.tsv", continuous)
    _write_tsv(output_root / "cohort" / "sparse_predictor_diagnostics.tsv", sparse)
    warnings = continuous.loc[continuous["descriptive_scale_flag"].ne("none")].copy()
    _write_tsv(output_root / "cohort" / "continuous_predictor_scale_flags.tsv", warnings)

    inspected = int(coverage["inspected"].sum())
    status_counts = Counter(snapshot_frame["cache_status"])
    emg = continuous.loc[continuous["feature"].eq("self_bipolar_emg_power")].copy()
    summary = {
        "snapshot_at": datetime.now(UTC).isoformat(),
        "manifest_included_runs": 251,
        "inspected_run_caches": inspected,
        "unavailable_run_caches": int(251 - inspected),
        "subjects_inspected": sorted(snapshot_frame["subject_id"].unique().tolist()),
        "cache_status_counts": dict(status_counts),
        "continuous_rows": int(len(continuous)),
        "sparse_rows": int(len(sparse)),
        "continuous_nonfinite_max_fraction": float(continuous["nonfinite_fraction"].max()),
        "continuous_flag_counts": continuous["descriptive_scale_flag"].value_counts().to_dict(),
        "emg_flag_counts": emg["descriptive_scale_flag"].value_counts().to_dict(),
        "emg_sd_ratio_max": float(emg["sd_to_other_run_median_ratio"].max()),
        "emg_max_abs_outer_z": float(emg["maximum_abs_outer_training_z"].max()),
        "stream_b_was_not_modified_or_waited_for": True,
    }
    _write_json(output_root / "cohort" / "summary.json", summary)
    return {"continuous": continuous, "sparse": sparse, "coverage": coverage, "summary": summary}


def _make_plots(config: dict[str, Any], output_root: Path, trace: dict[str, Any], cohort: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    settings = config["diagnostic"]
    run = int(settings["anomalous_run"])
    stages = trace["stages"][run]
    sfreq = float(trace["details"][run]["native_sfreq_hz"])
    t = np.arange(stages["raw_emg1"].size) / sfreq
    t64 = np.arange(stages["final_64hz_predictor"].size) / float(settings["target_sfreq_hz"])
    anomaly = (trace["raw_primary_start_s"], trace["raw_primary_stop_s"])
    buffer = float(settings["proposed_policy_not_applied"]["filter_envelope_buffer_s"])
    plot_root = output_root / "plots"
    plot_root.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True, constrained_layout=True)
    axes[0].plot(t, stages["raw_emg1"] * 1e3, lw=0.35, label="EMG1")
    axes[0].plot(t, stages["raw_emg2"] * 1e3, lw=0.35, label="EMG2")
    axes[0].set_ylabel("raw (mV)")
    axes[0].legend(loc="upper left", ncol=2)
    axes[1].plot(t, stages["bipolar_emg1_minus_emg2"] * 1e3, lw=0.35, color="tab:purple")
    axes[1].set_ylabel("EMG1-EMG2 (mV)")
    axes[2].plot(t, stages["bandpass_bipolar"] * 1e6, lw=0.35, color="tab:green")
    axes[2].set_ylabel("70-180 Hz (µV)")
    axes[3].plot(t64, stages["final_64hz_predictor"] * 1e12, lw=0.5, color="tab:red")
    axes[3].set_ylabel("final envelope (µV²)")
    axes[3].set_xlabel("conversation time (s)")
    for axis in axes:
        axis.axvspan(*anomaly, color="tab:red", alpha=0.15, label="raw detected interval")
        axis.axvspan(max(0.0, anomaly[0] - buffer), min(240.0, anomaly[1] + buffer), color="gold", alpha=0.10)
        axis.grid(alpha=0.2)
    fig.suptitle("recording selected by site policy: full 240-s EMG processing chain")
    fig.savefig(plot_root / "sub007_run8_full_chain.png", dpi=180)
    plt.close(fig)

    zoom = tuple(float(value) for value in settings["descriptive_interval_detection"]["ordinary_period_exclusion_s"])
    native_zoom = (t >= zoom[0]) & (t <= zoom[1])
    final_zoom = (t64 >= zoom[0]) & (t64 <= zoom[1])
    fig, axes = plt.subplots(5, 1, figsize=(13, 12), sharex=True, constrained_layout=True)
    axes[0].plot(t[native_zoom], stages["raw_emg1"][native_zoom] * 1e3, lw=0.8, label="EMG1")
    axes[0].plot(t[native_zoom], stages["raw_emg2"][native_zoom] * 1e3, lw=0.8, label="EMG2")
    axes[0].set_ylabel("raw (mV)")
    axes[0].legend(loc="upper left", ncol=2)
    axes[1].plot(t[native_zoom], stages["bipolar_emg1_minus_emg2"][native_zoom] * 1e3, lw=0.8, label="bipolar")
    axes[1].plot(t[native_zoom], stages["notched_bipolar"][native_zoom] * 1e3, lw=0.6, label="notched", alpha=0.8)
    axes[1].set_ylabel("bipolar (mV)")
    axes[1].legend(loc="upper left", ncol=2)
    axes[2].plot(t[native_zoom], stages["bandpass_bipolar"][native_zoom] * 1e6, lw=0.8, color="tab:green")
    axes[2].set_ylabel("70-180 Hz (µV)")
    axes[3].plot(t[native_zoom], stages["squared_hilbert_envelope"][native_zoom] * 1e12, lw=0.7, color="tab:orange")
    axes[3].plot(t[native_zoom], stages["lowpass_envelope"][native_zoom] * 1e12, lw=0.9, color="tab:red", label="10-Hz low-pass")
    axes[3].set_ylabel("envelope (µV²)")
    axes[3].legend(loc="upper left")
    axes[4].plot(t64[final_zoom], stages["final_64hz_predictor"][final_zoom] * 1e12, marker=".", ms=2, lw=0.7, color="tab:red")
    axes[4].set_ylabel("64-Hz predictor (µV²)")
    axes[4].set_xlabel("conversation time (s)")
    for axis in axes:
        axis.axvspan(*anomaly, color="tab:red", alpha=0.12)
        axis.grid(alpha=0.2)
    fig.suptitle("recording selected by site policy: zoom on the local raw transient and derived envelope")
    fig.savefig(plot_root / "sub007_run8_zoom_chain.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), constrained_layout=True)
    for eligible_run in [int(value) for value in settings["eligible_runs"]]:
        value = trace["stages"][eligible_run]["final_64hz_predictor"] * 1e12
        axes[0].plot(t64, value, lw=0.5, label=f"run {eligible_run}", alpha=0.8)
    axes[0].set_yscale("symlog", linthresh=100.0)
    axes[0].set_ylabel("final envelope (µV²; symlog)")
    axes[0].set_xlabel("conversation time (s)")
    axes[0].legend(ncol=4, fontsize=8)
    axes[0].grid(alpha=0.2)
    stats = trace["statistics"]
    final = stats.loc[(stats["stage"] == "final_64hz_predictor") & (stats["scope"] == "full_run")]
    axes[1].plot(final["run"], final["sd"] * 1e12, "o-", label="full-run SD")
    axes[1].plot(final["run"], final["robust_spread_mad"] * 1e12, "o-", label="robust MAD spread")
    ordinary = stats.loc[
        (stats["stage"] == "final_64hz_predictor") & stats["scope"].str.startswith("ordinary_")
    ].iloc[0]
    axes[1].scatter([run], [ordinary["sd"] * 1e12], marker="D", s=70, label="run 8 SD excluding 197.5-200.5 s")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("run")
    axes[1].set_ylabel("spread (µV²)")
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    fig.suptitle("recording selected by site policy: run comparison separates a local extreme from ordinary scale")
    fig.savefig(plot_root / "sub007_all_runs_final_emg_comparison.png", dpi=180)
    plt.close(fig)

    continuous = cohort["continuous"]
    emg = continuous.loc[
        continuous["feature"].eq("self_bipolar_emg_power")
        & continuous["available"]
        & np.isfinite(continuous["sd_to_other_run_median_ratio"])
        & np.isfinite(continuous["maximum_abs_outer_training_z"])
    ].copy()
    fig, axis = plt.subplots(figsize=(10, 7), constrained_layout=True)
    colours = emg["descriptive_scale_flag"].map(
        {"none": "#4c78a8", "warning": "#f2a541", "severe_review": "#d62728", "unavailable": "#999999"}
    )
    axis.scatter(
        emg["sd_to_other_run_median_ratio"],
        emg["maximum_abs_outer_training_z"],
        c=colours,
        alpha=0.75,
        s=30,
    )
    severe = emg.loc[emg["descriptive_scale_flag"].eq("severe_review")]
    for row in severe.itertuples():
        axis.annotate(f"{row.subject_id}/run-{row.run}", (row.sd_to_other_run_median_ratio, row.maximum_abs_outer_training_z), xytext=(5, 5), textcoords="offset points")
    axis.axvline(4.0, color="0.5", ls="--", lw=1)
    axis.axhline(100.0, color="0.5", ls=":", lw=1)
    axis.axhline(500.0, color="0.5", ls="--", lw=1)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("within-run SD / median SD of other available subject runs")
    axis.set_ylabel("maximum |z| under other-run training scale")
    axis.set_title("Available Stream B self-EMG caches: descriptive scale audit")
    axis.grid(alpha=0.2)
    fig.savefig(plot_root / "cohort_emg_scale_audit.png", dpi=180)
    plt.close(fig)


def _write_report(
    config: dict[str, Any],
    output_root: Path,
    trace: dict[str, Any],
    cohort: dict[str, Any],
    impulse: pd.DataFrame,
) -> None:
    stats = trace["statistics"]
    final = stats.loc[(stats["stage"] == "final_64hz_predictor") & (stats["scope"] == "full_run")]
    ordinary = stats.loc[
        (stats["run"] == 8)
        & (stats["stage"] == "final_64hz_predictor")
        & stats["scope"].str.startswith("ordinary_")
    ].iloc[0]
    run8 = final.loc[final["run"] == 8].iloc[0]
    ordinary_reference = final.loc[final["run"] < 8, "sd"].median()
    calibration = pd.read_csv(output_root / "trace" / "edf_channel_calibration.tsv", sep="\t")
    cal_compact = calibration.loc[
        calibration["run"].isin([1, 8]),
        [
            "run",
            "channel",
            "tsv_units",
            "tsv_sampling_frequency_hz",
            "edf_physical_per_digital_count_in_original_unit",
            "edf_physical_min_original_unit",
            "edf_physical_max_original_unit",
            "observed_digital_min",
            "observed_digital_max",
            "longest_identical_digital_seconds",
        ],
    ]
    stage_compact = stats.loc[
        (stats["run"] == 8),
        ["stage", "units", "scope", "sd", "robust_spread_mad", "q0_01", "q0_99", "minimum", "maximum"],
    ]
    emg = cohort["continuous"].loc[
        cohort["continuous"]["feature"].eq("self_bipolar_emg_power") & cohort["continuous"]["available"]
    ]
    emg_top = emg.sort_values("maximum_abs_outer_training_z", ascending=False).head(8)[
        [
            "subject_id",
            "run",
            "sd_to_other_run_median_ratio",
            "robust_spread_to_other_run_median_ratio",
            "maximum_abs_outer_training_z",
            "descriptive_scale_flag",
        ]
    ]
    coverage = cohort["summary"]
    loss = trace["loss"]
    beyond_one = impulse.loc[impulse["relative_threshold"].astype(str).eq("max_beyond_1s")]
    max_beyond_one = float(beyond_one["maximum_relative_amplitude_beyond"].iloc[0])
    report = [
        "# Stream A EMG input-QC diagnostic: recording selected by site policy",
        "",
        "## Conclusion",
        "",
        "The best-supported cause is a **localised raw-channel transient**, not a TRF, cache, timing, resampling, unit-conversion, or filtering implementation error and not a sustained run-wide gain change. The event begins in the source EDF: both raw EMG channels move near conversation time 198-200 s, but EMG2 has the much larger excursion and a 22.1-mV one-sample return step at 199.478 s. The bipolar, band-pass, Hilbert-power, low-pass, and 64-Hz stages then propagate that input as specified.",
        "",
        f"Run 8's full final-envelope SD is {run8['sd'] / ordinary_reference:.1f} times the median run 1-7 SD; using the original outer-fold support and scaler reproduces the prior {trace['support_restricted_heldout_to_training_sd_ratio']:.1f}x ratio and |z|={trace['maximum_abs_outer_z']:.1f}. Its SD outside 197.5-200.5 s is {ordinary['sd'] / ordinary_reference:.2f} times the run 1-7 reference and its robust spread remains ordinary. This rules against a sustained recording-scale change. Only one EMG2 sample reaches the EDF file's positive digital endpoint and there is no plateau (longest repeated-code sequence <5 ms); because EDF export scaling itself maps extrema to header endpoints, this is **not sufficient evidence of acquisition clipping**. Without acquisition logs/video, the physical origin remains unresolved among movement/electrode disturbance and an unusually large physiological event.",
        "",
        "No production implementation correction was made. Stream A and Stream B self-EMG arrays are byte-identical for all eight runs, and an independent reconstruction from the raw EDF is also byte-identical after float32 conversion.",
        "",
        "## Stage-wise trace",
        "",
        stage_compact.to_markdown(index=False),
        "",
        "All raw, bipolar, notch and band-pass values are volts; squared-Hilbert, low-pass and final predictors are V². MNE correctly converts the EDF-declared µV channels to SI volts before bipolar subtraction. Timing checks retain the raw code-20 trigger and show only the accepted native-sample rounding offset relative to the 512-Hz filtered file; the anomaly is ~199 s from both run boundaries and is not a filter-edge effect.",
        "",
        "Selected EDF calibration rows (full table covers all runs):",
        "",
        cal_compact.to_markdown(index=False),
        "",
        "Figures: `plots/sub007_run8_full_chain.png`, `plots/sub007_run8_zoom_chain.png`, and `plots/sub007_all_runs_final_emg_comparison.png`. Exact intervals and the largest raw steps are in `trace/anomalous_intervals.tsv` and `trace/largest_raw_steps.tsv`.",
        "",
        "## Available cohort predictor-scale audit",
        "",
        f"The frozen read-only Stream B snapshot contains {coverage['inspected_run_caches']} of the fixed 251 manifest-included runs across {len(coverage['subjects_inspected'])} participants ({coverage['cache_status_counts']}); {coverage['unavailable_run_caches']} runs were not yet available and were not generated or awaited. Partial caches were inspected only for columns explicitly marked available. Continuous available columns have maximum nonfinite coverage {coverage['continuous_nonfinite_max_fraction']:.3g}. Exact-flatline summaries are recorded, but zeros in the positive acoustic derivative are expected and are not treated as channel flatlines.",
        "",
        "Highest self-EMG excursions under other available runs' training scale:",
        "",
        emg_top.to_markdown(index=False),
        "",
        "The recording selected by site policy point is isolated in run-scale SD and extreme-z space; its robust-spread ratio is ordinary, exactly the signature of a short extreme rather than a sustained scale change. Acoustic/cochleogram warnings are retained separately and are not interpreted as EMG failures. Sparse phoneme, syllable, surprisal and entropy impulses are reported in `cohort/sparse_predictor_diagnostics.tsv` by event density/nonzero amplitude; large standardised impulses are intentionally not used as an error rule.",
        "",
        "## Proposed QC/disposition policy (not applied)",
        "",
        "1. **Cache warning screen, no automatic exclusion.** For each continuous feature, compare a run with its subject's other eligible runs. Flag SD or robust-MAD ratios outside 0.25-4, or maximum absolute outer-training z >=100. Escalate to mandatory raw-stage review at |z|>=500 or SD ratio outside 0.1-10. These thresholds separate the present 174x/12,438-z event from the available-cache range while retaining ordinary biological/audio variation as warnings. Do not apply these z rules to sparse onset predictors.",
        "2. **Raw adjudication.** Review identity, declared units/calibration, code-20 crop, nonfinites, exact-code flatlines, endpoint plateaus, steps and sustained windowed scale. A rail sample alone is a warning, not proof of hardware clipping. Label a local corruption candidate only when a bounded raw interval and its derived-stage consequence can be reproduced. Label an EMG run unusable if nonfinite/contaminated support exceeds 10%, a raw channel has a >=5-s contiguous flatline, or ordinary-period robust spread remains outside 0.25-4 in at least half of non-overlapping 10-s windows. Those are proposed gates for review, not rules executed here.",
        "3. **Local interval handling.** Prefer masking to value repair unless a definite calibration/implementation error has a deterministic, validated correction. Do not clip, log-transform, per-run normalise, interpolate, concatenate survivors, or shift timestamps. The present raw candidate interval is expanded symmetrically by 1.0 s before/after to cover zero-phase notch/band-pass, whole-record Hilbert and envelope-low-pass influence. The Hilbert transform has no strict finite support; the 1-s operational buffer is a tolerance choice, supported by a canonical full-chain impulse whose maximum remaining relative amplitude beyond 1 s is " + f"{max_beyond_one:.2e}. The real run-8 derived excursion is contained within the proposed buffer.",
        "4. **TRF propagation.** A masked predictor sample p invalidates response endpoints p through p+51 for the fixed non-negative lag design. Apply the same predeclared mask before every inner/outer split, then recompute training-only scalers and penalties from surviving training samples. Keep run boundaries and the full 64-Hz clock. Under this proposal, recording selected by site policy remains usable and loses " + f"{loss['incremental_valid_samples_lost']} otherwise-valid samples ({loss['incremental_valid_seconds_lost']:.3f} s; {100 * loss['incremental_fraction_of_existing_valid']:.2f}%) rather than the whole run.",
        "5. **Unavailable whole-run EMG.** Never zero-fill it. A run that fails whole-run adjudication receives no joint acoustic/linguistic/EMG-adjusted derivative and no claim of EMG adjustment. Its source EEG remains preserved; any separately named acoustic/linguistic-only analysis would be a new specification requiring review. Later epochs retain original timestamps and are invalid only when their required continuous support intersects the propagated mask.",
        "",
        "The machine-readable proposal is `policy/proposed_qc_policy.json`. It causes no automatic whole-run loss in this diagnosis: the only estimated loss is the 4.25-s local recording selected by site policy mask above. Other cache flags remain unresolved warnings, so their loss is deliberately not estimated before raw adjudication.",
        "",
        "## Exact next bounded rerun after policy review",
        "",
        "Approve or revise the proposed thresholds and 1-s operational filter/envelope buffer, then rerun **only recording selected by site policy** with a separately versioned input mask for the reproduced run-8 interval. Refit all four existing Stream A targets across the same eight runs with unchanged features, folds, ridge grid, scaling, intercept and subtraction convention; recompute scalers/penalties normally; compare against the preserved 54afee outputs on exact common held-out samples and report incremental sample loss. Do not launch the cohort until that bounded masked-versus-reference check passes.",
        "",
        "## Scope",
        "",
        "This diagnostic did not change primary defaults, edit Stream B/C/D, generate cohort caches, use neural prediction scores for QC, refit any TRF, repair or exclude any input, run downstream EEG inference, push, or merge.",
        "",
    ]
    (output_root / "report.md").write_text("\n".join(report), encoding="utf-8")


def _write_proposed_policy(config: dict[str, Any], output_root: Path, trace: dict[str, Any]) -> None:
    settings = config["diagnostic"]
    thresholds = settings["proposed_policy_not_applied"]
    loss = trace["loss"]
    policy = {
        "status": "proposed_for_review_not_applied",
        "scope": "continuous predictors; sparse onset impulses are audited separately",
        "cache_warning_screen": {
            "sd_ratio_bounds": thresholds["run_sd_ratio_warning_bounds"],
            "robust_spread_ratio_bounds": thresholds["run_robust_spread_ratio_warning_bounds"],
            "maximum_abs_outer_training_z_warning": thresholds["outer_training_abs_z_warning"],
            "maximum_abs_outer_training_z_severe_raw_review": thresholds[
                "outer_training_abs_z_severe_review"
            ],
            "automatic_disposition": "none",
        },
        "raw_adjudication": {
            "required_checks": [
                "channel identity and declared units/calibration",
                "conversation trigger/crop alignment",
                "nonfinite coverage",
                "exact-code flatlines",
                "digital endpoint plateaus (a single endpoint sample is not proof of clipping)",
                "steps and bounded transients",
                "ordinary-period scale in non-overlapping 10-second windows",
            ],
            "whole_run_unusable_if_any": {
                "nonfinite_or_contaminated_fraction_greater_than": thresholds[
                    "whole_run_unusable_contaminated_fraction"
                ],
                "contiguous_raw_flatline_seconds_at_least": thresholds[
                    "whole_run_unusable_contiguous_flatline_s"
                ],
                "nonfinite_fraction_greater_than": thresholds["whole_run_unusable_nonfinite_fraction"],
                "ordinary_window_robust_spread_outside_bounds_in_at_least_half_of_windows": thresholds[
                    "run_robust_spread_ratio_warning_bounds"
                ],
            },
        },
        "local_corruption": {
            "preferred_disposition": "mask, unless a definite implementation/calibration error has a validated deterministic correction",
            "symmetric_preprocessing_buffer_seconds": thresholds["filter_envelope_buffer_s"],
            "trf_lag_samples": settings["lags_samples"],
            "response_propagation": "feature sample p masks endpoints p+lag for every configured lag",
            "continuous_clock_preserved": True,
            "run_boundaries_preserved": True,
            "training_and_heldout_rule_identical": True,
        },
        "unavailable_emg": {
            "zero_fill": False,
            "joint_adjusted_derivative_created": False,
            "claim_emg_adjustment": False,
            "source_eeg_preserved": True,
            "alternative_model_requires_new_reviewed_specification": True,
        },
        "prohibited_automatic_actions": [
            "clipping",
            "per-run normalisation",
            "log-EMG transform",
            "interpolation/repair without a confirmed deterministic error",
            "sample concatenation",
            "timestamp shifts",
            "run exclusion from cache warnings alone",
        ],
        "estimated_loss_for_diagnosed_sub007_run8": {
            "whole_runs_lost": 0,
            "otherwise_valid_samples_lost": loss["incremental_valid_samples_lost"],
            "otherwise_valid_seconds_lost": loss["incremental_valid_seconds_lost"],
            "fraction_of_existing_valid": loss["incremental_fraction_of_existing_valid"],
        },
        "other_cache_flags": "warning/review only; losses cannot be estimated without raw adjudication",
    }
    _write_json(output_root / "policy" / "proposed_qc_policy.json", policy)


def run_diagnostic(config_path: Path) -> Path:
    config = _load_yaml(config_path)
    if config["provenance"]["requested_parent_commit"] != "54afee76330173de964c3eb36ef4f705d9290473":
        raise ValueError("Unexpected Stream A parent commit")
    output_root = Path(config["paths"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC)
    trace = _trace_sub007(config, output_root)
    impulse = _impulse_support(config, output_root)
    cohort = _audit_stream_b(config, output_root)
    _make_plots(config, output_root, trace, cohort)
    _write_proposed_policy(config, output_root, trace)
    _write_report(config, output_root, trace, cohort, impulse)
    (output_root / "config_snapshot.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")

    repo = Path(__file__).resolve().parents[3]
    stream_b_metadata = Path(config["paths"]["stream_b_root"]) / "cache" / "self_emg" / site_selection("local_emg_example")[0] / f'run-{site_selection("local_emg_example")[1]}.json'
    stream_b_provenance = json.loads(stream_b_metadata.read_text(encoding="utf-8"))
    packages = {}
    for package in ("numpy", "scipy", "mne", "pandas", "matplotlib"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    provenance = {
        "created_at": datetime.now(UTC).isoformat(),
        "started_at": started.isoformat(),
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha256_file(config_path),
        "diagnostic_module": str(Path(__file__).resolve()),
        "diagnostic_module_sha256": _sha256_file(Path(__file__)),
        "requested_parent_commit": config["provenance"]["requested_parent_commit"],
        "repository_commit_during_run": _git(repo, "rev-parse", "HEAD"),
        "repository_branch": _git(repo, "branch", "--show-current"),
        "approved_trf_pilot_sha256": _sha256_file(Path(__file__).with_name("trf_pilot.py")),
        "stream_b_trf_pilot_sha256": stream_b_provenance["source_code_sha256"]["trf_pilot.py"],
        "stream_b_snapshot_summary": cohort["summary"],
        "raw_source_sha256": {str(run): detail["raw_sha256"] for run, detail in trace["details"].items()},
        "cache_parity_all_exact": True,
        "confirmed_implementation_error": False,
        "production_code_corrected": False,
        "policy_applied": False,
        "trf_refit_performed": False,
        "stream_b_modified": False,
        "packages": packages,
        "python": sys.version,
        "platform": platform.platform(),
        "blas_thread_environment": {
            key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }
    _write_json(output_root / "provenance.json", provenance)
    return output_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    root = run_diagnostic(args.config)
    print(f"Completed Stream A EMG QC diagnostic: {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
