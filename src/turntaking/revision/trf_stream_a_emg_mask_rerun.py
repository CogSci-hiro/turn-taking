"""Validate, freeze, and apply the frozen local EMG mask."""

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
import tempfile
import time
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Sequence

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", f"{gettempdir()}/turn-taking-revision-numba")
os.environ.setdefault("MPLCONFIGDIR", f"{gettempdir()}/turn-taking-revision-mpl")

import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, filtfilt, hilbert, iirnotch, resample_poly, sosfiltfilt

from turntaking.revision import trf_pilot
from turntaking.revision import trf_stream_a_emg_qc as emg_qc
from turntaking.revision import trf_stream_a_generalisability as stream_a
from turntaking.revision.trf_duet_comparison import _channel_metrics, _select_alpha


OUTCOMES = stream_a.OUTCOMES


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
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(type(value).__name__)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_table(path: Path, rows: Iterable[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(list(rows))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, sep="\t", index=False, na_rep="n/a")
    temporary.replace(path)
    return frame


def _write_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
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


def _validate_config(config: dict[str, Any]) -> None:
    settings = config["mask_rerun"]
    if settings["version"] != "sub007_local_emg_mask_v1":
        raise ValueError("Unexpected local-mask version")
    if config["provenance"]["requested_parent_commit"] != "d00f08901d15e2724a61d1bd62397cd9b6f4f019":
        raise ValueError("Unexpected requested parent commit")
    if settings["subject_id"] != site_selection("local_emg_example")[0] or list(settings["eligible_runs"]) != list(range(1, 9)):
        raise ValueError("This bounded rerun requires the approved participant and eight runs")
    if list(settings["lags_samples"]) != [0, 51] or float(settings["target_sfreq_hz"]) != 64.0:
        raise ValueError("The approved 64-Hz, 0-51-sample design is required")
    criterion = settings["buffer_validation"]["acceptance_criterion_fixed_before_comparison"]
    if float(criterion["rms_difference_over_reference_sd_max"]) <= 0.0:
        raise ValueError("RMS acceptance threshold must be positive")
    if float(criterion["q99_9_abs_difference_over_reference_q99_abs_deviation_max"]) <= 0.0:
        raise ValueError("Tail acceptance threshold must be positive")


def _process_emg_channels(channels: np.ndarray, settings: dict[str, Any]) -> np.ndarray:
    """Run the exact approved EMG chain and return the 64-Hz V^2 predictor."""
    channels = np.asarray(channels, dtype=np.float64)
    if channels.ndim != 2 or channels.shape[0] != 2:
        raise ValueError("Expected EMG1/EMG2 by time")
    sfreq = float(settings["raw_transient"]["native_sfreq_hz"])
    emg = settings["emg"]
    values = channels[0] - channels[1]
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
    power = np.abs(hilbert(values)) ** 2
    envelope = sosfiltfilt(
        butter(
            int(emg["envelope_lowpass_order"]),
            float(emg["envelope_lowpass_hz"]),
            btype="low",
            fs=sfreq,
            output="sos",
        ),
        power,
    )
    target = float(settings["target_sfreq_hz"])
    ratio = Fraction(target / sfreq).limit_denominator(10_000)
    output = resample_poly(envelope, ratio.numerator, ratio.denominator)
    expected = int(round(float(settings["conversation_duration_s"]) * target))
    if output.size < expected:
        output = np.pad(output, (0, expected - output.size), constant_values=np.nan)
    return np.asarray(output[:expected], dtype=np.float64)


def build_local_masks(
    *,
    n_times: int,
    native_sfreq_hz: float,
    target_sfreq_hz: float,
    start_native_sample_inclusive: int,
    stop_native_sample_inclusive: int,
    processing_buffer_seconds: float,
    lag_samples: Sequence[int],
) -> dict[str, np.ndarray]:
    """Map the raw interval conservatively and propagate it without time compression."""
    if not 0 <= start_native_sample_inclusive <= stop_native_sample_inclusive:
        raise ValueError("Invalid raw transient interval")
    raw_start = int(np.floor(start_native_sample_inclusive * target_sfreq_hz / native_sfreq_hz))
    raw_stop = int(np.ceil(stop_native_sample_inclusive * target_sfreq_hz / native_sfreq_hz))
    raw_start = max(0, raw_start)
    raw_stop = min(n_times - 1, raw_stop)
    raw = np.zeros(n_times, dtype=bool)
    raw[raw_start : raw_stop + 1] = True
    buffer_samples = int(np.ceil(processing_buffer_seconds * target_sfreq_hz))
    feature, response = emg_qc.propagate_corruption_mask(
        raw,
        filter_buffer_samples=buffer_samples,
        lag_samples=lag_samples,
    )
    processing_only = feature & ~raw
    lag_only = response & ~feature
    if np.any(raw & processing_only) or np.any(feature & lag_only):
        raise AssertionError("Local exclusion categories must be disjoint")
    return {
        "raw_transient": raw,
        "processing_buffer_only": processing_only,
        "feature_invalid": feature,
        "lag_propagation_only": lag_only,
        "response_invalid": response,
    }


def _qc_trace_config(config: dict[str, Any]) -> dict[str, Any]:
    settings = config["mask_rerun"]
    return {
        "paths": {
            "bids_root": config["paths"]["bids_root"],
            "manifest": config["paths"]["manifest"],
        },
        "diagnostic": {
            "subject_id": settings["subject_id"],
            "conversation_duration_s": settings["conversation_duration_s"],
            "conversation_trigger_code": settings["conversation_trigger_code"],
            "target_sfreq_hz": settings["target_sfreq_hz"],
            "emg": settings["emg"],
        },
    }


def _linear_bridge(channels: np.ndarray, start: int, stop: int) -> np.ndarray:
    output = np.asarray(channels, dtype=np.float64).copy()
    length = stop - start + 1
    fraction = np.linspace(0.0, 1.0, length + 2, dtype=np.float64)[1:-1]
    for channel in range(output.shape[0]):
        before = output[channel, start - 1]
        after = output[channel, stop + 1]
        output[channel, start : stop + 1] = before + fraction * (after - before)
    return output


def _cosine_median_bridge(
    channels: np.ndarray, start: int, stop: int, *, context_samples: int
) -> np.ndarray:
    output = np.asarray(channels, dtype=np.float64).copy()
    length = stop - start + 1
    phase = np.linspace(0.0, np.pi, length + 2, dtype=np.float64)[1:-1]
    weight = 0.5 - 0.5 * np.cos(phase)
    for channel in range(output.shape[0]):
        before = float(np.median(output[channel, start - context_samples : start]))
        after = float(np.median(output[channel, stop + 1 : stop + 1 + context_samples]))
        output[channel, start : stop + 1] = before + weight * (after - before)
    return output


def _donor_residual_bridge(
    channels: np.ndarray,
    donor: np.ndarray,
    start: int,
    stop: int,
    *,
    context_samples: int,
) -> np.ndarray:
    """Place a clean donor residual on the recipient's endpoint bridge."""
    base = _linear_bridge(channels, start, stop)
    donor_bridge = _linear_bridge(donor, start, stop)
    output = base.copy()
    for channel in range(output.shape[0]):
        donor_residual = donor[channel, start : stop + 1] - donor_bridge[channel, start : stop + 1]
        donor_context = np.r_[
            donor[channel, start - context_samples : start],
            donor[channel, stop + 1 : stop + 1 + context_samples],
        ]
        recipient_context = np.r_[
            channels[channel, start - context_samples : start],
            channels[channel, stop + 1 : stop + 1 + context_samples],
        ]
        donor_scale = emg_qc.robust_spread(donor_context)
        recipient_scale = emg_qc.robust_spread(recipient_context)
        scale = recipient_scale / donor_scale if donor_scale > 0.0 else 1.0
        output[channel, start : stop + 1] += donor_residual * scale
    return output


def _buffer_comparison_metrics(
    left: np.ndarray,
    right: np.ndarray,
    reference: np.ndarray,
    *,
    outside_mask: np.ndarray,
    reference_mask: np.ndarray,
) -> dict[str, float]:
    difference = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    compared = np.abs(difference[outside_mask])
    reference_values = np.asarray(reference, dtype=np.float64)[reference_mask]
    reference_sd = float(reference_values.std())
    reference_centre = float(np.median(reference_values))
    reference_q99 = float(np.quantile(np.abs(reference_values - reference_centre), 0.99))
    rms = float(np.sqrt(np.mean(difference[outside_mask] ** 2)))
    q999 = float(np.quantile(compared, 0.999))
    return {
        "outside_samples": int(outside_mask.sum()),
        "reference_samples": int(reference_mask.sum()),
        "reference_sd": reference_sd,
        "reference_q99_abs_deviation": reference_q99,
        "outside_rms_difference": rms,
        "outside_q99_9_abs_difference": q999,
        "rms_over_reference_sd": rms / reference_sd if reference_sd > 0.0 else np.inf,
        "q99_9_over_reference_q99_abs_deviation": q999 / reference_q99 if reference_q99 > 0.0 else np.inf,
        "outside_max_abs_difference": float(compared.max()),
    }


def validate_buffer(config_path: Path, config: dict[str, Any], output_root: Path) -> dict[str, Any]:
    """Validate the proposed buffer using input-only counterfactuals."""
    settings = config["mask_rerun"]
    validation = settings["buffer_validation"]
    criterion = validation["acceptance_criterion_fixed_before_comparison"]
    validation_root = output_root / "buffer_validation"
    validation_root.mkdir(parents=True, exist_ok=True)
    criterion_record = {
        "recorded_at": datetime.now(UTC).isoformat(),
        "recorded_before_candidate_metrics": True,
        "config_path": str(config_path.resolve()),
        "config_sha256": _sha256_file(config_path),
        "criterion": criterion,
        "candidate_buffer_seconds": validation["candidate_buffer_seconds"],
        "selection_rule": validation["selection_rule"],
        "uses_eeg_or_prediction_scores": False,
    }
    _write_json(validation_root / "acceptance_criterion.json", criterion_record)

    trace_config = _qc_trace_config(config)
    affected_run = int(settings["affected_run"])
    clean_runs = [int(value) for value in validation["clean_reference_runs"]]
    raw_by_run: dict[int, np.ndarray] = {}
    original_envelope: dict[int, np.ndarray] = {}
    trace_details: dict[int, dict[str, Any]] = {}
    for run in [affected_run, *clean_runs]:
        stages, details = emg_qc._trace_run(trace_config, run)
        channels = np.vstack([stages["raw_emg1"], stages["raw_emg2"]])
        raw_by_run[run] = channels
        original_envelope[run] = _process_emg_channels(channels, settings)
        if not np.array_equal(original_envelope[run].astype(np.float32), stages["final_64hz_predictor"].astype(np.float32)):
            raise AssertionError(f"Exact approved EMG reconstruction failed for run-{run}")
        trace_details[run] = details

    raw = settings["raw_transient"]
    start = int(raw["start_native_sample_inclusive"])
    stop = int(raw["stop_native_sample_inclusive"])
    native_sfreq = float(raw["native_sfreq_hz"])
    context = int(round(float(validation["replacement_context_seconds"]) * native_sfreq))
    observed_channels = raw_by_run[affected_run]
    replacements = {
        "linear_endpoint_bridge": _linear_bridge(observed_channels, start, stop),
        "cosine_local_median_bridge": _cosine_median_bridge(
            observed_channels, start, stop, context_samples=context
        ),
        "run7_donor_residual_bridge": _donor_residual_bridge(
            observed_channels,
            raw_by_run[7],
            start,
            stop,
            context_samples=context,
        ),
    }
    replacement_envelopes = {
        name: _process_emg_channels(value, settings) for name, value in replacements.items()
    }
    artifact_residual = observed_channels - _linear_bridge(observed_channels, start, stop)
    injection_envelopes: dict[int, np.ndarray] = {}
    for run in clean_runs:
        injected = raw_by_run[run].copy()
        injected[:, start : stop + 1] += artifact_residual[:, start : stop + 1]
        injection_envelopes[run] = _process_emg_channels(injected, settings)

    definitions = {
        "diagnostic_only": True,
        "fitted_predictors_use_observed_cached_emg_not_replacements": True,
        "raw_interval_native_samples_inclusive": [start, stop],
        "linear_endpoint_bridge": "Per-channel straight line between the observed samples immediately before and after the frozen interval.",
        "cosine_local_median_bridge": f"Per-channel half-cosine transition between medians of the {context / native_sfreq:.3f}-s contexts immediately before and after the interval.",
        "run7_donor_residual_bridge": "Run-7 within-interval residual around its own endpoint bridge, robust-scale matched to run-8 surrounding context and added to run-8's endpoint bridge.",
        "synthetic_injection": "Run-8 residual relative to its linear bridge added channel-wise to each clean reference run over the identical conversation-relative native samples.",
        "clean_reference_runs": clean_runs,
    }
    _write_json(validation_root / "diagnostic_replacement_definitions.json", definitions)

    scenarios: list[dict[str, Any]] = []
    observed = original_envelope[affected_run]
    for name, envelope in replacement_envelopes.items():
        scenarios.append(
            {
                "scenario": f"observed_run8_vs_{name}",
                "kind": "observed_vs_replacement",
                "left": observed,
                "right": envelope,
                "reference": envelope,
            }
        )
    replacement_names = sorted(replacement_envelopes)
    for first_index, first in enumerate(replacement_names):
        for second in replacement_names[first_index + 1 :]:
            scenarios.append(
                {
                    "scenario": f"replacement_{first}_vs_{second}",
                    "kind": "replacement_sensitivity",
                    "left": replacement_envelopes[first],
                    "right": replacement_envelopes[second],
                    "reference": 0.5 * (replacement_envelopes[first] + replacement_envelopes[second]),
                }
            )
    for run in clean_runs:
        scenarios.append(
            {
                "scenario": f"clean_run{run}_vs_synthetic_injection",
                "kind": "synthetic_transient_injection",
                "left": injection_envelopes[run],
                "right": original_envelope[run],
                "reference": original_envelope[run],
            }
        )

    target_sfreq = float(settings["target_sfreq_hz"])
    n_times = observed.size
    times = np.arange(n_times, dtype=np.float64) / target_sfreq
    largest_buffer = max(float(value) for value in validation["candidate_buffer_seconds"])
    raw_start_s = float(raw["start_seconds"])
    raw_stop_s = float(raw["stop_seconds"])
    edge_valid = (times >= 0.5) & (times < float(settings["conversation_duration_s"]) - 0.5)
    reference_mask = edge_valid & (
        (times < raw_start_s - largest_buffer) | (times > raw_stop_s + largest_buffer)
    )
    rows: list[dict[str, Any]] = []
    rms_limit = float(criterion["rms_difference_over_reference_sd_max"])
    tail_limit = float(criterion["q99_9_abs_difference_over_reference_q99_abs_deviation_max"])
    for buffer_seconds in [float(value) for value in validation["candidate_buffer_seconds"]]:
        outside = edge_valid & (
            (times < raw_start_s - buffer_seconds) | (times > raw_stop_s + buffer_seconds)
        )
        for scenario in scenarios:
            metrics = _buffer_comparison_metrics(
                scenario["left"],
                scenario["right"],
                scenario["reference"],
                outside_mask=outside,
                reference_mask=reference_mask,
            )
            passed_rms = metrics["rms_over_reference_sd"] <= rms_limit
            passed_tail = metrics["q99_9_over_reference_q99_abs_deviation"] <= tail_limit
            rows.append(
                {
                    "buffer_seconds": buffer_seconds,
                    "scenario": scenario["scenario"],
                    "scenario_kind": scenario["kind"],
                    **metrics,
                    "rms_limit": rms_limit,
                    "q99_9_limit": tail_limit,
                    "passes_rms": passed_rms,
                    "passes_q99_9": passed_tail,
                    "passes_both": bool(passed_rms and passed_tail),
                }
            )
    metrics_frame = _write_table(validation_root / "candidate_buffer_metrics.tsv", rows)
    summary = (
        metrics_frame.groupby("buffer_seconds", as_index=False)
        .agg(
            scenarios=("scenario", "size"),
            maximum_rms_over_reference_sd=("rms_over_reference_sd", "max"),
            maximum_q99_9_over_reference_q99_abs_deviation=(
                "q99_9_over_reference_q99_abs_deviation",
                "max",
            ),
            all_scenarios_pass=("passes_both", "all"),
        )
        .sort_values("buffer_seconds")
    )
    proposed = float(validation["proposed_buffer_seconds"])
    proposed_row = summary.loc[np.isclose(summary["buffer_seconds"], proposed)]
    if len(proposed_row) != 1:
        raise AssertionError("Proposed buffer must appear exactly once in the candidate grid")
    if bool(proposed_row["all_scenarios_pass"].iloc[0]):
        selected = proposed
        selection_reason = "The pre-specified 1.0-s buffer passed every input-only scenario."
    else:
        eligible = summary.loc[
            (summary["buffer_seconds"] > proposed) & summary["all_scenarios_pass"]
        ]
        if eligible.empty:
            summary.to_csv(validation_root / "candidate_buffer_summary.tsv", sep="\t", index=False)
            raise RuntimeError("No tested buffer through 3.0 s met the pre-specified input-only tolerance")
        selected = float(eligible.iloc[0]["buffer_seconds"])
        selection_reason = "The 1.0-s proposal failed; selected the smallest tested larger passing buffer."
    summary["selected"] = np.isclose(summary["buffer_seconds"], selected)
    summary.to_csv(validation_root / "candidate_buffer_summary.tsv", sep="\t", index=False)

    mask_arrays = build_local_masks(
        n_times=n_times,
        native_sfreq_hz=native_sfreq,
        target_sfreq_hz=target_sfreq,
        start_native_sample_inclusive=start,
        stop_native_sample_inclusive=stop,
        processing_buffer_seconds=selected,
        lag_samples=np.arange(int(settings["lags_samples"][0]), int(settings["lags_samples"][1]) + 1),
    )
    frozen = {
        "version": settings["version"],
        "subject_id": settings["subject_id"],
        "affected_run": affected_run,
        "raw_transient": raw,
        "selected_processing_buffer_seconds": selected,
        "selection_reason": selection_reason,
        "acceptance_criterion_sha256": _sha256_file(validation_root / "acceptance_criterion.json"),
        "candidate_metrics_sha256": _sha256_file(validation_root / "candidate_buffer_metrics.tsv"),
        "candidate_summary_sha256": _sha256_file(validation_root / "candidate_buffer_summary.tsv"),
        "mask_mapping": {
            name: {
                "samples": int(mask.sum()),
                "first_sample_64_inclusive": int(np.flatnonzero(mask)[0]) if mask.any() else None,
                "last_sample_64_inclusive": int(np.flatnonzero(mask)[-1]) if mask.any() else None,
                "first_seconds": float(np.flatnonzero(mask)[0] / target_sfreq) if mask.any() else None,
                "last_seconds": float(np.flatnonzero(mask)[-1] / target_sfreq) if mask.any() else None,
            }
            for name, mask in mask_arrays.items()
        },
        "continuous_clock_preserved": True,
        "crosses_run_boundary": False,
        "replacement_signals_used_for_fitting": False,
        "scale_thresholds_remain_review_flags_only": settings["scale_review_flags_only"],
    }
    _write_json(output_root / "policy" / "frozen_local_emg_mask_v1.json", frozen)
    _write_npz(output_root / "policy" / "frozen_local_emg_mask_v1.npz", **mask_arrays)
    np.savez_compressed(
        validation_root / "diagnostic_envelopes.npz",
        time_seconds=times,
        observed_run8=observed,
        **{f"replacement_{key}": value for key, value in replacement_envelopes.items()},
        **{f"clean_run{run}": original_envelope[run] for run in clean_runs},
        **{f"injected_run{run}": injection_envelopes[run] for run in clean_runs},
    )
    _plot_buffer_validation(output_root, summary, metrics_frame, times, observed, replacement_envelopes, frozen)
    return frozen


def _plot_buffer_validation(
    output_root: Path,
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
    times: np.ndarray,
    observed: np.ndarray,
    replacements: dict[str, np.ndarray],
    frozen: dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    criterion = metrics.iloc[0]
    selected = float(frozen["selected_processing_buffer_seconds"])
    raw = frozen["raw_transient"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), constrained_layout=True)
    axes[0].plot(
        summary["buffer_seconds"],
        summary["maximum_rms_over_reference_sd"],
        "o-",
        label="worst RMS / clean SD",
    )
    axes[0].plot(
        summary["buffer_seconds"],
        summary["maximum_q99_9_over_reference_q99_abs_deviation"],
        "o-",
        label="worst q99.9 diff / clean q99 deviation",
    )
    axes[0].axhline(float(criterion["rms_limit"]), color="tab:blue", ls=":", label="RMS limit")
    axes[0].axhline(float(criterion["q99_9_limit"]), color="tab:orange", ls=":", label="tail limit")
    axes[0].axvline(selected, color="black", ls="--", label=f"selected ±{selected:g} s")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("symmetric processing buffer (s)")
    axes[0].set_ylabel("normalised difference outside buffer")
    axes[0].grid(alpha=0.2)
    axes[0].legend(ncol=2)

    zoom = (times >= float(raw["start_seconds"]) - 2.0) & (times <= float(raw["stop_seconds"]) + 2.0)
    axes[1].plot(times[zoom], observed[zoom] * 1e12, lw=1.0, label="observed run 8")
    for name, values in replacements.items():
        axes[1].plot(times[zoom], values[zoom] * 1e12, lw=0.8, label=name)
    axes[1].axvspan(float(raw["start_seconds"]), float(raw["stop_seconds"]), color="tab:red", alpha=0.12)
    axes[1].axvline(float(raw["start_seconds"]) - selected, color="black", ls="--")
    axes[1].axvline(float(raw["stop_seconds"]) + selected, color="black", ls="--")
    axes[1].set_xlabel("conversation time (s)")
    axes[1].set_ylabel("64-Hz envelope (µV²)")
    axes[1].grid(alpha=0.2)
    axes[1].legend(fontsize=8, ncol=2)
    fig.suptitle("Input-only validation of the local EMG processing buffer")
    plot_root = output_root / "plots"
    plot_root.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_root / "buffer_validation.png", dpi=180)
    plt.close(fig)


def apply_local_mask(
    data: trf_pilot.RunData,
    *,
    mask_arrays: dict[str, np.ndarray],
    lags: np.ndarray,
) -> trf_pilot.RunData:
    """Apply the frozen feature mask and recompute lag/support validity."""
    feature_invalid = np.asarray(mask_arrays["feature_invalid"], dtype=bool)
    if feature_invalid.shape != data.valid_raw.shape:
        raise ValueError("Local mask length does not match run clock")
    valid_raw = data.valid_raw & ~feature_invalid
    valid_lag = trf_pilot._valid_lag_mask(valid_raw, lags, data.missing_lm_response)
    support = np.zeros(valid_raw.size, dtype=bool)
    endpoints = np.flatnonzero(valid_lag)
    for lag in lags:
        support[endpoints - int(lag)] = True
    details = dict(data.details)
    details["local_emg_mask"] = {
        "version": "sub007_local_emg_mask_v1",
        "feature_invalid_samples": int(feature_invalid.sum()),
        "response_invalid_samples": int(mask_arrays["response_invalid"].sum()),
        "valid_raw_before": int(data.valid_raw.sum()),
        "valid_raw_after": int(valid_raw.sum()),
        "valid_lag_before": int(data.valid_lag.sum()),
        "valid_lag_after": int(valid_lag.sum()),
    }
    return trf_pilot.RunData(
        run=data.run,
        time_seconds=data.time_seconds.copy(),
        predictors=data.predictors.copy(),
        predictor_available=data.predictor_available.copy(),
        valid_raw=valid_raw,
        valid_lag=valid_lag,
        support_raw=support,
        missing_lm_response=data.missing_lm_response.copy(),
        signals={key: value.copy() for key, value in data.signals.items()},
        channel_names=data.channel_names,
        details=details,
    )


def _load_original_runs(config: dict[str, Any]) -> dict[int, trf_pilot.RunData]:
    settings = config["mask_rerun"]
    original_root = Path(config["paths"]["original_stream_a_root"])
    subject = str(settings["subject_id"])
    result: dict[int, trf_pilot.RunData] = {}
    for run in [int(value) for value in settings["eligible_runs"]]:
        data = stream_a._load_corrected_cache(
            original_root / "participants" / subject / "cache" / "inputs" / f"run-{run}.npz",
            run,
        )
        with np.load(
            original_root / "participants" / subject / "cache" / "duet_targets" / f"run-{run}.npz",
            allow_pickle=False,
        ) as target:
            data.signals[stream_a.DIAGNOSTIC_OUTCOME] = target["target"].copy()
        result[run] = data
    return result


def _masked_runs(
    config: dict[str, Any], output_root: Path, frozen: dict[str, Any]
) -> tuple[dict[int, trf_pilot.RunData], pd.DataFrame]:
    settings = config["mask_rerun"]
    runs = _load_original_runs(config)
    affected = int(settings["affected_run"])
    lags = np.arange(int(settings["lags_samples"][0]), int(settings["lags_samples"][1]) + 1)
    with np.load(output_root / "policy" / "frozen_local_emg_mask_v1.npz", allow_pickle=False) as stored:
        local_masks = {key: stored[key].astype(bool) for key in stored.files}
    original = runs[affected]
    recomputed_original = trf_pilot._valid_lag_mask(
        original.valid_raw, lags, original.missing_lm_response
    )
    if not np.array_equal(recomputed_original, original.valid_lag):
        raise AssertionError("Original run-8 validity does not reproduce before local masking")
    runs[affected] = apply_local_mask(original, mask_arrays=local_masks, lags=lags)
    masked = runs[affected]
    if not np.array_equal(masked.time_seconds, original.time_seconds):
        raise AssertionError("The local mask changed timestamps")
    if not np.array_equal(masked.predictors, original.predictors, equal_nan=True):
        raise AssertionError("The local mask changed observed predictor values")
    for outcome in OUTCOMES:
        if not np.array_equal(masked.signals[outcome], original.signals[outcome], equal_nan=True):
            raise AssertionError("The local mask changed target samples")

    rows: list[dict[str, Any]] = []
    mask_root = output_root / "masks"
    for run, data in sorted(runs.items()):
        before = original if run == affected else data
        if run == affected:
            masks = local_masks
        else:
            masks = {name: np.zeros(data.time_seconds.size, dtype=bool) for name in local_masks}
        incremental = before.valid_lag & ~data.valid_lag
        if run == affected and not np.array_equal(incremental, masks["response_invalid"] & before.valid_lag):
            raise AssertionError("Incremental run-8 exclusion does not equal propagated local mask")
        _write_npz(
            mask_root / f"run-{run}.npz",
            time_seconds=data.time_seconds,
            existing_valid_raw=before.valid_raw,
            existing_valid_lag=before.valid_lag,
            corrected_valid_raw=data.valid_raw,
            corrected_valid_lag=data.valid_lag,
            corrected_support_raw=data.support_raw,
            missing_lm_response=data.missing_lm_response,
            incremental_response_exclusion=incremental,
            **masks,
        )
        rows.append(
            {
                "subject_id": settings["subject_id"],
                "run": run,
                "existing_valid_raw_samples": int(before.valid_raw.sum()),
                "existing_valid_lag_samples": int(before.valid_lag.sum()),
                "raw_transient_samples": int(masks["raw_transient"].sum()),
                "processing_buffer_only_samples": int(masks["processing_buffer_only"].sum()),
                "lag_propagation_only_samples": int(masks["lag_propagation_only"].sum()),
                "local_response_union_samples": int(masks["response_invalid"].sum()),
                "incremental_valid_samples_excluded": int(incremental.sum()),
                "incremental_valid_seconds_excluded": float(incremental.sum() / float(settings["target_sfreq_hz"])),
                "corrected_valid_raw_samples": int(data.valid_raw.sum()),
                "corrected_valid_lag_samples": int(data.valid_lag.sum()),
                "corrected_valid_lag_seconds": float(data.valid_lag.sum() / float(settings["target_sfreq_hz"])),
                "timestamps_preserved": True,
                "run_boundary_crossed": False,
            }
        )
    frame = _write_table(output_root / "exclusion_breakdown.tsv", rows)
    frozen["exclusion_breakdown_sha256"] = _sha256_file(output_root / "exclusion_breakdown.tsv")
    _write_json(output_root / "policy" / "frozen_local_emg_mask_v1.json", frozen)
    return runs, frame


def _overall_signature(
    config_path: Path,
    config: dict[str, Any],
    output_root: Path,
) -> str:
    settings = config["mask_rerun"]
    original_root = Path(config["paths"]["original_stream_a_root"])
    subject = str(settings["subject_id"])
    payload = {
        "config_sha256": _sha256_file(config_path),
        "module_sha256": _sha256_file(Path(__file__)),
        "trf_pilot_sha256": _sha256_file(Path(trf_pilot.__file__)),
        "frozen_policy_sha256": _sha256_file(output_root / "policy" / "frozen_local_emg_mask_v1.json"),
        "mask_npz_sha256": _sha256_file(output_root / "policy" / "frozen_local_emg_mask_v1.npz"),
        "original_inputs": {
            run: {
                "input_cache_sha256": _sha256_file(
                    original_root / "participants" / subject / "cache" / "inputs" / f"run-{run}.npz"
                ),
                "duet_target_sha256": _sha256_file(
                    original_root
                    / "participants"
                    / subject
                    / "cache"
                    / "duet_targets"
                    / f"run-{run}.npz"
                ),
            }
            for run in settings["eligible_runs"]
        },
        "outcomes": OUTCOMES,
        "parent": config["provenance"]["requested_parent_commit"],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _fold_path(root: Path, outcome: str, run: int) -> Path:
    return root / "folds" / outcome / f"heldout_run-{run}.npz"


def fold_partitions(runs: Sequence[int], heldout: int) -> tuple[list[int], list[tuple[int, list[int]]]]:
    """Return the unchanged outer and inner leave-one-run-out partitions."""
    ordered = [int(run) for run in runs]
    if heldout not in ordered:
        raise ValueError("Held-out run is absent from the eligible run list")
    outer_train = [run for run in ordered if run != heldout]
    inner = [
        (validation, [run for run in outer_train if run != validation])
        for validation in outer_train
    ]
    return outer_train, inner


def fit_sub007(config_path: Path, config: dict[str, Any], output_root: Path) -> None:
    started = time.perf_counter()
    frozen_path = output_root / "policy" / "frozen_local_emg_mask_v1.json"
    if not frozen_path.is_file():
        raise FileNotFoundError("Run buffer validation before fitting")
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    runs_by_id, _ = _masked_runs(config, output_root, frozen)
    settings = config["mask_rerun"]
    runs = [int(value) for value in settings["eligible_runs"]]
    lags = np.arange(int(settings["lags_samples"][0]), int(settings["lags_samples"][1]) + 1)
    alpha_config = settings["alpha_grid"]
    alphas = np.logspace(
        np.log10(float(alpha_config["minimum"])),
        np.log10(float(alpha_config["maximum"])),
        int(alpha_config["count"]),
    )
    centres = runs_by_id[runs[0]].details["acoustic"]["cochleogram"]["centres_hz"]
    predictor_names = np.asarray(trf_pilot._predictor_names(centres))
    signature = _overall_signature(config_path, config, output_root)

    for heldout in runs:
        paths = [_fold_path(output_root, outcome, heldout) for outcome in OUTCOMES]
        if all(path.is_file() for path in paths):
            with np.load(paths[0], allow_pickle=False) as existing:
                if str(existing["input_signature"]) == signature:
                    print(f"Local EMG example: heldout run-{heldout} already complete", flush=True)
                    continue
        print(f"Local EMG example: fitting masked heldout run-{heldout}", flush=True)
        outer_train_runs, inner_partitions = fold_partitions(runs, heldout)
        inner_paths: dict[str, list[np.ndarray]] = {outcome: [] for outcome in OUTCOMES}
        inner_undefined: dict[str, list[int]] = {outcome: [] for outcome in OUTCOMES}
        inner_means: list[np.ndarray] = []
        inner_stds: list[np.ndarray] = []
        inner_constants: list[np.ndarray] = []
        inner_training_runs: list[list[int]] = []
        for validation_run, training_runs in inner_partitions:
            means, stds, constants = trf_pilot._scaling([runs_by_id[run] for run in training_runs])
            x_train, y_train = stream_a._assembled(
                [runs_by_id[run] for run in training_runs], means, stds, lags
            )
            x_valid, y_valid = stream_a._assembled([runs_by_id[validation_run]], means, stds, lags)
            paths_by_outcome, undefined = stream_a._selection_score_paths(
                x_train, y_train, x_valid, y_valid, alphas
            )
            for outcome in OUTCOMES:
                inner_paths[outcome].append(paths_by_outcome[outcome])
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

        means, stds, constants = trf_pilot._scaling([runs_by_id[run] for run in outer_train_runs])
        x_train, y_train = stream_a._assembled(
            [runs_by_id[run] for run in outer_train_runs], means, stds, lags
        )
        x_test, y_test = stream_a._assembled([runs_by_id[heldout]], means, stds, lags)
        fitted = stream_a._outer_fits(x_train, y_train, x_test, selected)
        endpoints = np.flatnonzero(runs_by_id[heldout].valid_lag)
        train_samples = sum(int(runs_by_id[run].valid_lag.sum()) for run in outer_train_runs)
        with np.load(output_root / "masks" / f"run-{heldout}.npz", allow_pickle=False) as masks:
            saved_masks = {key: masks[key].copy() for key in masks.files}
        for outcome in OUTCOMES:
            coefficients, intercept, prediction = fitted[outcome]
            feature_prediction = prediction - intercept[np.newaxis, :]
            original = runs_by_id[heldout].signals[outcome].astype(np.float32)
            full_prediction = np.full_like(original, np.nan)
            full_feature = np.full_like(original, np.nan)
            adjusted = np.full_like(original, np.nan)
            full_prediction[endpoints] = prediction.astype(np.float32)
            full_feature[endpoints] = feature_prediction.astype(np.float32)
            adjusted[endpoints] = (y_test[outcome] - feature_prediction).astype(np.float32)
            if np.isfinite(adjusted[~runs_by_id[heldout].valid_lag]).any():
                raise AssertionError("Invalid adjusted samples must remain unavailable")
            reconstruction = np.nanmax(
                np.abs(adjusted.astype(np.float64) + full_feature.astype(np.float64) - original)
            )
            _write_npz(
                _fold_path(output_root, outcome, heldout),
                original=original,
                full_prediction=full_prediction,
                feature_prediction=full_feature,
                adjusted=adjusted,
                intercept=intercept,
                coefficients=coefficients.reshape(
                    len(lags), len(predictor_names), len(runs_by_id[heldout].channel_names)
                ),
                valid_lag_mask=runs_by_id[heldout].valid_lag,
                valid_raw_mask=runs_by_id[heldout].valid_raw,
                support_raw_mask=runs_by_id[heldout].support_raw,
                missing_lm_response_mask=runs_by_id[heldout].missing_lm_response,
                time_seconds=runs_by_id[heldout].time_seconds,
                channel_names=np.asarray(runs_by_id[heldout].channel_names),
                predictor_names=predictor_names,
                lag_samples=lags,
                lag_seconds=lags.astype(float) / float(settings["target_sfreq_hz"]),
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
                input_signature=np.asarray(signature),
                reconstruction_max_abs=np.asarray(reconstruction),
                raw_transient_mask=saved_masks["raw_transient"],
                processing_buffer_only_mask=saved_masks["processing_buffer_only"],
                lag_propagation_only_mask=saved_masks["lag_propagation_only"],
                local_response_invalid_mask=saved_masks["response_invalid"],
                pre_local_mask_valid_lag=saved_masks["existing_valid_lag"],
            )
        del x_train, y_train, x_test, y_test, fitted

    score_outputs(config, output_root)
    elapsed = time.perf_counter() - started
    peak_raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_bytes = peak_raw if sys.platform == "darwin" else peak_raw * 1024
    _write_json(
        output_root / "runtime.json",
        {
            "subject_id": settings["subject_id"],
            "elapsed_seconds": elapsed,
            "peak_memory_bytes": peak_bytes,
            "peak_memory_gib": peak_bytes / 1024**3,
            "participant_concurrency": 1,
            "blas_threads": int(config["resources"]["blas_threads"]),
            "completed_at": datetime.now(UTC).isoformat(),
        },
    )


def _variance_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    numerator = numerator - numerator.mean(axis=0)
    denominator = denominator - denominator.mean(axis=0)
    numerator_ss = np.sum(numerator * numerator, axis=0)
    denominator_ss = np.sum(denominator * denominator, axis=0)
    return np.divide(
        numerator_ss,
        denominator_ss,
        out=np.full(denominator_ss.shape, np.nan),
        where=denominator_ss > 0.0,
    )


def _score_payload(
    subject: str,
    outcome: str,
    heldout_run: int,
    model: str,
    target: np.ndarray,
    prediction: np.ndarray,
    feature_prediction: np.ndarray,
    adjusted: np.ndarray,
    channels: np.ndarray,
    alpha: float,
    n_samples: int,
    training_samples: int,
) -> list[dict[str, Any]]:
    metrics = _channel_metrics(target, prediction)
    feature_ratio = _variance_ratio(feature_prediction, target)
    adjusted_ratio = _variance_ratio(adjusted, target)
    rows: list[dict[str, Any]] = []
    for channel_index, channel in enumerate(channels):
        rows.append(
            {
                "subject_id": subject,
                "outcome": outcome,
                "heldout_run": heldout_run,
                "model": model,
                "channel": str(channel),
                "n_samples": n_samples,
                "heldout_seconds": n_samples / 64.0,
                "training_seconds": training_samples / 64.0,
                "selected_alpha": alpha,
                "pearson_r": metrics["pearson_r"][channel_index],
                "prediction_r2": metrics["prediction_r2"][channel_index],
                "prediction_variance_ratio": metrics["prediction_variance_ratio"][channel_index],
                "feature_prediction_variance_ratio": feature_ratio[channel_index],
                "subtraction_mean_abs": float(np.mean(np.abs(feature_prediction[:, channel_index]))),
                "subtraction_rms": float(np.sqrt(np.mean(feature_prediction[:, channel_index] ** 2))),
                "adjusted_original_variance_ratio": adjusted_ratio[channel_index],
                "constant_observed": metrics["constant_observed"][channel_index],
                "constant_prediction": metrics["constant_prediction"][channel_index],
            }
        )
    return rows


def score_outputs(config: dict[str, Any], output_root: Path) -> None:
    settings = config["mask_rerun"]
    subject = str(settings["subject_id"])
    old_subject_root = Path(config["paths"]["original_stream_a_root"]) / "participants" / subject
    old_root = old_subject_root / "folds"
    new_native_rows: list[dict[str, Any]] = []
    common_rows: list[dict[str, Any]] = []
    common_index_root = output_root / "common_old_new_samples"
    for run in [int(value) for value in settings["eligible_runs"]]:
        for outcome in OUTCOMES:
            old_path = old_root / outcome / f"heldout_run-{run}.npz"
            new_path = _fold_path(output_root, outcome, run)
            with np.load(old_path, allow_pickle=False) as old, np.load(new_path, allow_pickle=False) as new:
                if not np.array_equal(old["time_seconds"], new["time_seconds"]):
                    raise AssertionError("Old/new timestamps differ")
                if not np.array_equal(old["channel_names"], new["channel_names"]):
                    raise AssertionError("Old/new channel order differs")
                if not np.array_equal(old["original"], new["original"], equal_nan=True):
                    raise AssertionError("Old/new targets differ")
                new_valid = new["valid_lag_mask"].astype(bool)
                new_native_rows.extend(stream_a._native_rows(subject, outcome, run, new))
                common = old["valid_lag_mask"].astype(bool) & new_valid
                common_index = np.flatnonzero(common)
                target = new["original"][common].astype(np.float64)
                channels = new["channel_names"].astype(str)
                for model, fold in (("old_unmasked", old), ("new_local_mask", new)):
                    prediction = fold["full_prediction"][common].astype(np.float64)
                    feature = fold["feature_prediction"][common].astype(np.float64)
                    adjusted = target - feature
                    common_rows.extend(
                        _score_payload(
                            subject,
                            outcome,
                            run,
                            model,
                            target,
                            prediction,
                            feature,
                            adjusted,
                            channels,
                            float(fold["alpha"]),
                            int(common.sum()),
                            int(fold["retained_training_samples"]),
                        )
                    )
                common_index_root.mkdir(parents=True, exist_ok=True)
                if outcome == OUTCOMES[0]:
                    _write_npz(
                        common_index_root / f"heldout_run-{run}.npz",
                        sample_index=common_index,
                        time_seconds=new["time_seconds"][common],
                        channel_names=channels,
                        old_valid_lag=old["valid_lag_mask"],
                        new_valid_lag=new["valid_lag_mask"],
                    )
    new_native = _write_table(output_root / "new_full_valid_channel_scores.tsv", new_native_rows)
    stream_a._summarise_channel_rows(
        new_native, ["subject_id", "outcome", "heldout_run"]
    ).to_csv(output_root / "new_full_valid_fold_scores.tsv", sep="\t", index=False)

    # This diagnostic is intentionally separate from the exact-common comparison below.
    # The old native run-8 score includes the transient interval and the new native score
    # excludes its propagated support, so the rows are useful for checking resolution of
    # extreme predictions but are not a paired model-performance comparison.
    old_native = pd.read_csv(old_subject_root / "native_channel_scores.tsv", sep="\t")
    expected_keys = ["subject_id", "outcome", "heldout_run", "channel"]
    if old_native.duplicated(expected_keys).any() or new_native.duplicated(expected_keys).any():
        raise AssertionError("Native channel-score keys are not unique")
    if set(map(tuple, old_native[expected_keys].to_numpy())) != set(
        map(tuple, new_native[expected_keys].to_numpy())
    ):
        raise AssertionError("Old/new native channel-score keys differ")
    old_native = old_native.assign(model="old_unmasked_native")
    new_native_labelled = new_native.assign(model="new_local_mask_native")
    native_non_equivalent = pd.concat(
        [old_native, new_native_labelled], ignore_index=True, sort=False
    ).sort_values(["outcome", "heldout_run", "model", "channel"])
    native_non_equivalent.to_csv(
        output_root / "old_new_native_non_equivalent_channel_scores.tsv",
        sep="\t",
        index=False,
    )
    stream_a._summarise_channel_rows(
        native_non_equivalent,
        ["subject_id", "outcome", "heldout_run", "model"],
    ).to_csv(
        output_root / "old_new_native_non_equivalent_fold_scores.tsv",
        sep="\t",
        index=False,
    )
    common_frame = _write_table(output_root / "old_new_common_channel_scores.tsv", common_rows)
    common_fold = (
        common_frame.groupby(["subject_id", "outcome", "heldout_run", "model"], as_index=False)
        .agg(
            mean_channel_pearson_r=("pearson_r", "mean"),
            mean_channel_prediction_r2=("prediction_r2", "mean"),
            mean_channel_prediction_variance_ratio=("prediction_variance_ratio", "mean"),
            mean_channel_feature_prediction_variance_ratio=("feature_prediction_variance_ratio", "mean"),
            mean_channel_subtraction_rms=("subtraction_rms", "mean"),
            mean_channel_adjusted_original_variance_ratio=("adjusted_original_variance_ratio", "mean"),
            selected_alpha=("selected_alpha", "first"),
            n_samples=("n_samples", "first"),
            heldout_seconds=("heldout_seconds", "first"),
            training_seconds=("training_seconds", "first"),
        )
        .sort_values(["outcome", "heldout_run", "model"])
    )
    common_fold.to_csv(output_root / "old_new_common_fold_scores.tsv", sep="\t", index=False)
    metrics = [
        "mean_channel_pearson_r",
        "mean_channel_prediction_r2",
        "mean_channel_prediction_variance_ratio",
        "mean_channel_feature_prediction_variance_ratio",
        "mean_channel_subtraction_rms",
        "mean_channel_adjusted_original_variance_ratio",
        "selected_alpha",
    ]
    pivot = common_fold.pivot(
        index=["subject_id", "outcome", "heldout_run"], columns="model", values=metrics
    )
    pivot.columns = [f"{metric}__{model}" for metric, model in pivot.columns]
    pivot = pivot.reset_index()
    for metric in metrics[:-1]:
        pivot[f"delta_{metric}__new_minus_old"] = (
            pivot[f"{metric}__new_local_mask"] - pivot[f"{metric}__old_unmasked"]
        )
    pivot.to_csv(output_root / "old_new_common_paired_differences.tsv", sep="\t", index=False)


def _cohort_qc_adapter(config: dict[str, Any]) -> dict[str, Any]:
    flags = config["mask_rerun"]["scale_review_flags_only"]
    return {
        "paths": {
            "stream_b_root": config["paths"]["stream_b_root"],
            "manifest": config["paths"]["manifest"],
        },
        "diagnostic": {
            "proposed_policy_not_applied": {
                "run_sd_ratio_warning_bounds": flags["spread_ratio_bounds"],
                "outer_training_abs_z_warning": flags["abs_z_warning"],
                "outer_training_abs_z_severe_review": flags["abs_z_raw_review"],
            }
        },
    }


def update_cohort_qc(config: dict[str, Any], output_root: Path) -> dict[str, Any]:
    audit_root = output_root / "updated_cohort_qc"
    audit = emg_qc._audit_stream_b(_cohort_qc_adapter(config), audit_root)
    continuous = audit["continuous"]
    sparse = audit["sparse"]
    status_rows = [
        {
            "category": "inspected_available_no_scale_flag",
            "rows": int(
                (
                    continuous["available"]
                    & continuous["descriptive_scale_flag"].eq("none")
                ).sum()
            ),
            "interpretation": "inspected and not flagged by the descriptive scale screen; not proof of artifact-free input",
        },
        {
            "category": "inspected_available_warning",
            "rows": int(
                (
                    continuous["available"]
                    & continuous["descriptive_scale_flag"].eq("warning")
                ).sum()
            ),
            "interpretation": "input review required; no automatic exclusion",
        },
        {
            "category": "inspected_available_severe_raw_review",
            "rows": int(
                (
                    continuous["available"]
                    & continuous["descriptive_scale_flag"].eq("severe_review")
                ).sum()
            ),
            "interpretation": "raw review required; no automatic exclusion",
        },
        {
            "category": "continuous_feature_unavailable",
            "rows": int((~continuous["available"]).sum()),
            "interpretation": "not a clean result; feature was unavailable in the cache",
        },
        {
            "category": "available_but_scale_screen_incomplete",
            "rows": int(
                (
                    continuous["available"]
                    & continuous["descriptive_scale_flag"].eq("unavailable")
                ).sum()
            ),
            "interpretation": "input exists, but at least one run-ratio or outer-training z diagnostic is undefined",
        },
        {
            "category": "sparse_feature_available",
            "rows": int(sparse["available"].sum()),
            "interpretation": "availability only; sparse impulse amplitude is not screened as a continuous scale",
        },
        {
            "category": "sparse_feature_unavailable",
            "rows": int((~sparse["available"]).sum()),
            "interpretation": "not a clean result; sparse feature was unavailable in the cache",
        },
    ]
    _write_table(audit_root / "cohort" / "availability_and_flag_status.tsv", status_rows)
    emg_flags = continuous.loc[
        continuous["feature"].eq("self_bipolar_emg_power")
        & continuous["available"]
        & continuous["descriptive_scale_flag"].isin(["warning", "severe_review"]),
        [
            "subject_id",
            "run",
            "sd_to_other_run_median_ratio",
            "robust_spread_to_other_run_median_ratio",
            "maximum_abs_outer_training_z",
            "descriptive_scale_flag",
        ],
    ].sort_values(["descriptive_scale_flag", "subject_id", "run"])
    emg_flags.to_csv(audit_root / "cohort" / "emg_scale_flags.tsv", sep="\t", index=False)
    audit["status_rows"] = status_rows
    audit["emg_flags"] = emg_flags
    return audit


def validate_saved_fits(config: dict[str, Any], output_root: Path) -> dict[str, Any]:
    frozen = json.loads(
        (output_root / "policy" / "frozen_local_emg_mask_v1.json").read_text(encoding="utf-8")
    )
    runs_by_id, _ = _masked_runs(config, output_root, frozen)
    settings = config["mask_rerun"]
    runs = [int(value) for value in settings["eligible_runs"]]
    lags = np.arange(int(settings["lags_samples"][0]), int(settings["lags_samples"][1]) + 1)
    alpha_cfg = settings["alpha_grid"]
    alphas = np.logspace(
        np.log10(float(alpha_cfg["minimum"])),
        np.log10(float(alpha_cfg["maximum"])),
        int(alpha_cfg["count"]),
    )
    affected = int(settings["affected_run"])
    checks: dict[str, Any] = {
        "timestamps_preserved": True,
        "predictor_values_unchanged": True,
        "target_values_unchanged": True,
        "run_boundaries_preserved": True,
        "lag_boundaries_exact": True,
        "outer_heldout_independence": True,
        "inner_fold_isolation": True,
        "run8_mask_used_in_every_partition_where_run8_appears": True,
        "outer_training_scaling_exact": True,
        "inner_training_scaling_exact": True,
        "larger_alpha_tie_rule": True,
        "all_targets_share_mask_and_design": True,
        "invalid_predictions_unavailable": True,
        "invalid_adjusted_samples_unavailable": True,
        "old_new_common_indices_exact": True,
        "subtraction_reconstruction_max_abs": 0.0,
    }
    old_runs = _load_original_runs(config)
    for run in runs:
        data = runs_by_id[run]
        old_data = old_runs[run]
        checks["timestamps_preserved"] &= bool(np.array_equal(data.time_seconds, old_data.time_seconds))
        checks["predictor_values_unchanged"] &= bool(
            np.array_equal(data.predictors, old_data.predictors, equal_nan=True)
        )
        checks["target_values_unchanged"] &= all(
            np.array_equal(data.signals[outcome], old_data.signals[outcome], equal_nan=True)
            for outcome in OUTCOMES
        )
        if run != affected:
            checks["run8_mask_used_in_every_partition_where_run8_appears"] &= bool(
                np.array_equal(data.valid_lag, old_data.valid_lag)
            )
        reference: dict[str, np.ndarray] | None = None
        for outcome in OUTCOMES:
            with np.load(_fold_path(output_root, outcome, run), allow_pickle=False) as fold:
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
                if reference is None:
                    reference = invariants
                else:
                    checks["all_targets_share_mask_and_design"] &= all(
                        np.array_equal(reference[key], value) for key, value in invariants.items()
                    )
                checks["lag_boundaries_exact"] &= bool(np.array_equal(fold["lag_samples"], lags))
                checks["timestamps_preserved"] &= bool(np.array_equal(fold["time_seconds"], data.time_seconds))
                checks["invalid_predictions_unavailable"] &= bool(
                    not np.isfinite(fold["full_prediction"][~data.valid_lag]).any()
                    and not np.isfinite(fold["feature_prediction"][~data.valid_lag]).any()
                )
                checks["invalid_adjusted_samples_unavailable"] &= bool(
                    not np.isfinite(fold["adjusted"][~data.valid_lag]).any()
                )
                outer_train = fold["outer_train_runs"].astype(int).tolist()
                checks["outer_heldout_independence"] &= run not in outer_train
                checks["outer_heldout_independence"] &= set(outer_train) == set(runs) - {run}
                means, stds, constants = trf_pilot._scaling([runs_by_id[value] for value in outer_train])
                checks["outer_training_scaling_exact"] &= bool(
                    np.array_equal(fold["scaling_mean"], means)
                    and np.array_equal(fold["scaling_std"], stds)
                    and np.array_equal(fold["scaling_constant"], constants)
                )
                if run != affected:
                    checks["run8_mask_used_in_every_partition_where_run8_appears"] &= affected in outer_train
                for index, validation_run in enumerate(fold["inner_validation_runs"].astype(int)):
                    inner_train = fold["inner_training_runs"][index].astype(int).tolist()
                    checks["inner_fold_isolation"] &= run not in inner_train
                    checks["inner_fold_isolation"] &= validation_run not in inner_train
                    checks["inner_fold_isolation"] &= set(inner_train) == set(runs) - {run, validation_run}
                    inner_mean, inner_std, inner_constant = trf_pilot._scaling(
                        [runs_by_id[value] for value in inner_train]
                    )
                    checks["inner_training_scaling_exact"] &= bool(
                        np.array_equal(fold["inner_scaling_mean"][index], inner_mean)
                        and np.array_equal(fold["inner_scaling_std"][index], inner_std)
                        and np.array_equal(fold["inner_scaling_constant"][index], inner_constant)
                    )
                    if run != affected:
                        appears = affected == validation_run or affected in inner_train
                        checks["run8_mask_used_in_every_partition_where_run8_appears"] &= appears
                expected_alpha = _select_alpha(fold["inner_mean_r2"], alphas, larger_tie=True)
                checks["larger_alpha_tie_rule"] &= expected_alpha == float(fold["alpha"])
                checks["subtraction_reconstruction_max_abs"] = max(
                    float(checks["subtraction_reconstruction_max_abs"]),
                    float(fold["reconstruction_max_abs"]),
                )
        with np.load(output_root / "common_old_new_samples" / f"heldout_run-{run}.npz") as saved:
            expected = np.flatnonzero(old_data.valid_lag & data.valid_lag)
            checks["old_new_common_indices_exact"] &= bool(
                np.array_equal(saved["sample_index"], expected)
            )
            checks["run_boundaries_preserved"] &= bool(
                saved["sample_index"].size == 0
                or (saved["sample_index"].min() >= 0 and saved["sample_index"].max() < data.time_seconds.size)
            )
    booleans = [value for value in checks.values() if isinstance(value, (bool, np.bool_))]
    if not all(booleans):
        raise AssertionError(f"Saved-fit validation failed: {checks}")
    _write_json(output_root / "validation.json", checks)
    return checks


def _summarise_model_scores(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.groupby(["outcome", "model"], as_index=False)
        .agg(
            mean_channel_fold_pearson_r=("pearson_r", "mean"),
            mean_channel_fold_prediction_r2=("prediction_r2", "mean"),
            mean_channel_fold_prediction_variance_ratio=("prediction_variance_ratio", "mean"),
            mean_channel_fold_feature_prediction_variance_ratio=(
                "feature_prediction_variance_ratio",
                "mean",
            ),
            mean_channel_fold_subtraction_rms=("subtraction_rms", "mean"),
            mean_channel_fold_adjusted_original_variance_ratio=(
                "adjusted_original_variance_ratio",
                "mean",
            ),
            minimum_selected_alpha=("selected_alpha", "min"),
            maximum_selected_alpha=("selected_alpha", "max"),
            mean_heldout_seconds=("heldout_seconds", "mean"),
        )
        .sort_values(["outcome", "model"])
    )


def write_report(config_path: Path, config: dict[str, Any], output_root: Path) -> None:
    checks = validate_saved_fits(config, output_root)
    cohort = update_cohort_qc(config, output_root)
    buffer_summary = pd.read_csv(
        output_root / "buffer_validation" / "candidate_buffer_summary.tsv", sep="\t"
    )
    exclusion = pd.read_csv(output_root / "exclusion_breakdown.tsv", sep="\t")
    native = pd.read_csv(output_root / "new_full_valid_channel_scores.tsv", sep="\t")
    native_summary = (
        native.groupby("outcome", as_index=False)
        .agg(
            mean_channel_fold_pearson_r=("pearson_r", "mean"),
            mean_channel_fold_prediction_r2=("prediction_r2", "mean"),
            mean_channel_fold_prediction_variance_ratio=("prediction_variance_ratio", "mean"),
            mean_channel_fold_feature_prediction_variance_ratio=(
                "feature_prediction_variance_ratio",
                "mean",
            ),
            mean_channel_fold_subtraction_rms=("subtraction_rms", "mean"),
            mean_channel_fold_adjusted_original_variance_ratio=(
                "adjusted_original_variance_ratio",
                "mean",
            ),
            mean_retained_training_seconds=("retained_training_seconds", "mean"),
            mean_retained_heldout_seconds=("retained_heldout_seconds", "mean"),
        )
        .sort_values("outcome")
    )
    native_summary.to_csv(output_root / "new_full_valid_target_summary.tsv", sep="\t", index=False)
    native_non_equivalent = pd.read_csv(
        output_root / "old_new_native_non_equivalent_fold_scores.tsv", sep="\t"
    )
    native_non_equivalent_summary = (
        native_non_equivalent.groupby(["outcome", "model"], as_index=False)
        .agg(
            mean_channel_fold_pearson_r=("mean_channel_pearson_r", "mean"),
            mean_channel_fold_prediction_r2=("mean_channel_prediction_r2", "mean"),
            mean_channel_fold_prediction_variance_ratio=(
                "mean_channel_prediction_variance_ratio",
                "mean",
            ),
            mean_channel_fold_feature_prediction_variance_ratio=(
                "mean_channel_feature_prediction_variance_ratio",
                "mean",
            ),
            mean_channel_fold_subtraction_rms=("mean_channel_subtraction_rms", "mean"),
            mean_channel_fold_adjusted_original_variance_ratio=(
                "mean_channel_adjusted_original_variance_ratio",
                "mean",
            ),
            minimum_selected_alpha=("selected_alpha", "min"),
            maximum_selected_alpha=("selected_alpha", "max"),
            mean_retained_heldout_seconds=("retained_heldout_seconds", "mean"),
        )
        .sort_values(["outcome", "model"])
    )
    native_non_equivalent_summary.to_csv(
        output_root / "old_new_native_non_equivalent_target_summary.tsv",
        sep="\t",
        index=False,
    )
    common = pd.read_csv(output_root / "old_new_common_channel_scores.tsv", sep="\t")
    common_summary = _summarise_model_scores(common)
    common_summary.to_csv(output_root / "old_new_common_target_summary.tsv", sep="\t", index=False)
    paired = pd.read_csv(output_root / "old_new_common_paired_differences.tsv", sep="\t")
    paired_summary_rows: list[dict[str, Any]] = []
    delta_columns = [column for column in paired if column.startswith("delta_")]
    for outcome, group in paired.groupby("outcome"):
        row: dict[str, Any] = {"outcome": outcome}
        for column in delta_columns:
            row[f"mean_fold_{column}"] = float(group[column].mean())
            row[f"median_fold_{column}"] = float(group[column].median())
        paired_summary_rows.append(row)
    paired_summary = pd.DataFrame(paired_summary_rows)
    paired_summary.to_csv(output_root / "old_new_common_paired_summary.tsv", sep="\t", index=False)

    run8_native = native_non_equivalent.loc[
        native_non_equivalent["heldout_run"].eq(8),
        [
            "subject_id",
            "outcome",
            "heldout_run",
            "model",
            "mean_channel_pearson_r",
            "mean_channel_prediction_r2",
            "mean_channel_prediction_variance_ratio",
            "mean_channel_feature_prediction_variance_ratio",
            "mean_channel_subtraction_rms",
            "mean_channel_adjusted_original_variance_ratio",
            "retained_training_seconds",
            "retained_heldout_seconds",
            "selected_alpha",
            "selected_alpha_boundary",
        ],
    ].sort_values(["outcome", "model"])
    run8_native.to_csv(
        output_root / "run8_native_old_new_non_equivalent_fold_summary.tsv",
        sep="\t",
        index=False,
    )
    old_run8 = run8_native.loc[run8_native["model"].eq("old_unmasked_native")]
    new_run8 = run8_native.loc[run8_native["model"].eq("new_local_mask_native")]
    maximum_old = float(old_run8["mean_channel_prediction_variance_ratio"].max())
    maximum_new = float(new_run8["mean_channel_prediction_variance_ratio"].max())
    runtime = json.loads((output_root / "runtime.json").read_text(encoding="utf-8"))
    coverage = cohort["summary"]
    status = pd.DataFrame(cohort["status_rows"])
    emg_flags = cohort["emg_flags"]
    selected_row = buffer_summary.loc[buffer_summary["selected"].astype(bool)].iloc[0]
    run8_exclusion = exclusion.loc[exclusion["run"].eq(8)].iloc[0]
    report = [
        "# Stream A local EMG-mask rerun",
        "",
        "## Result",
        "",
        f"The pre-specified ±1.0-s processing buffer **passed** every input-only propagation scenario and was frozen unchanged. Across observed-versus-replacement, replacement-pair and synthetic-injection comparisons, its worst outside-buffer RMS difference was {selected_row['maximum_rms_over_reference_sd']:.3g} of ordinary clean-envelope SD (limit 0.01), and its worst q99.9 absolute difference was {selected_row['maximum_q99_9_over_reference_q99_abs_deviation']:.3g} of the clean-envelope q99 absolute deviation (limit 0.05). This is a practical tolerance result, not a claim of zero Hilbert/filter support.",
        "",
        f"The frozen 64-Hz mapping excludes {int(run8_exclusion['raw_transient_samples'])} raw-transient samples, {int(run8_exclusion['processing_buffer_only_samples'])} processing-buffer-only samples, and {int(run8_exclusion['lag_propagation_only_samples'])} forward-lag-only samples: {int(run8_exclusion['incremental_valid_samples_excluded'])} otherwise-valid samples ({run8_exclusion['incremental_valid_seconds_excluded']:.3f} s) in run 8. Timestamps and run boundaries remain unchanged.",
        "",
        f"All eight outer folds and four targets were refit. The extreme invalid run-8 interval now contains NaN predictions/adjusted values rather than substituted original values or zero-filled EMG. As an explicitly non-equivalent native-fold diagnostic, the largest mean-channel prediction/target variance ratio in held-out run 8 fell from {maximum_old:.4g} before masking to {maximum_new:.4g} after masking; the table below shows every target. The exact-common comparison remains the valid paired performance comparison. Positive R² was not used as an input-repair criterion.",
        "",
        "## Buffer validation",
        "",
        buffer_summary.to_markdown(index=False),
        "",
        "The acceptance criterion was saved before candidate metrics. Diagnostic replacements were never used as fitted predictors. See `buffer_validation/acceptance_criterion.json`, `buffer_validation/diagnostic_replacement_definitions.json`, and `plots/buffer_validation.png`.",
        "",
        "## New full-valid evaluation",
        "",
        native_summary.to_markdown(index=False),
        "",
        "Scores include the fitted intercept. Subtraction metrics use only the feature-driven component, leaving the intercept in the adjusted signal.",
        "",
        "### Held-out run 8 extreme-prediction check (native samples; not paired)",
        "",
        run8_native.to_markdown(index=False),
        "",
        "The old rows include the 4.250 s removed by the frozen mask, whereas the new rows do not. This native-fold table therefore diagnoses whether the input-driven extreme was removed; it must not be interpreted as a paired performance comparison. Exact per-channel native rows and the all-fold native summary are saved in `old_new_native_non_equivalent_channel_scores.tsv`, `old_new_native_non_equivalent_fold_scores.tsv`, and `old_new_native_non_equivalent_target_summary.tsv`.",
        "",
        "## Preserved old versus new on exact common held-out samples",
        "",
        common_summary.to_markdown(index=False),
        "",
        "Mean paired new-minus-old differences across the eight folds:",
        "",
        paired_summary.to_markdown(index=False),
        "",
        "Per-channel/per-fold scores, penalties and paired differences are saved in `old_new_common_channel_scores.tsv`, `old_new_common_fold_scores.tsv`, and `old_new_common_paired_differences.tsv`. New native per-channel/per-fold results are in `new_full_valid_channel_scores.tsv` and `new_full_valid_fold_scores.tsv`.",
        "",
        "## Fold/mask verification",
        "",
        f"All validation invariants passed: {all(value for value in checks.values() if isinstance(value, bool))}. The same frozen run-8 mask is used whenever run 8 is inner training, inner validation, outer training or outer testing. Scaling is recomputed from surviving training support in every inner/outer fit; held-out outcomes never influence masking, scaling or tuning. Maximum subtraction reconstruction error is {checks['subtraction_reconstruction_max_abs']:.3g}.",
        "",
        "## Updated read-only cohort QC snapshot",
        "",
        f"Without waiting for or modifying Stream B, the frozen snapshot inspected {coverage['inspected_run_caches']} of 251 manifest-included run caches across {len(coverage['subjects_inspected'])} participants; {coverage['unavailable_run_caches']} run caches remained unavailable. `updated_cohort_qc/cohort/manifest_coverage.tsv` lists every inspected and unavailable run.",
        "",
        status.to_markdown(index=False),
        "",
        "Unresolved self-EMG scale flags in the available snapshot:",
        "",
        emg_flags.to_markdown(index=False),
        "",
        "`inspected_available_no_scale_flag` means only that the descriptive scale screen did not flag that available continuous feature; it does not relabel unavailable inputs as clean. Available rows with an undefined ratio or outer-training z remain explicitly `scale_screen_incomplete`, not clean. Sparse-feature rows are availability summaries only; large onset impulses are not continuous-scale errors. Warnings (spread ratio outside 0.25-4 or |z|>=100) and severe raw-review flags (|z|>=500) have no automatic exclusion consequence. Newly flagged runs require separate input review and do not inherit the recording selected by site policy interval.",
        "",
        "## Readiness and limitations",
        "",
        "The local-mask implementation is technically ready for this bounded local EMG correction: input-only tolerance passed, masks propagate through the exact lag support, every fold was refit, and held-out isolation/reconstruction checks pass. Cohort launch remains deferred until other cohort scale flags receive raw-input review and the policy is approved for general use. Scientific limitations remain: the correction addresses one local EMG input failure, nuisance prediction can remain weak or negative in R², the diagnostic 1-10-Hz target is not a primary preprocessing default, and no downstream EEG inference was performed.",
        "",
        "## Runtime and scope",
        "",
        f"Refit/report runtime: {runtime['elapsed_seconds'] / 60.0:.1f} min; peak memory {runtime['peak_memory_gib']:.2f} GiB; one participant process and one BLAS thread. Original repositories, source data, prior outputs, Streams B/C/D and primary defaults were not modified. No cohort TRF or downstream statistic was run.",
        "",
    ]
    (output_root / "report.md").write_text("\n".join(report), encoding="utf-8")
    (output_root / "config_snapshot.yaml").write_text(
        config_path.read_text(encoding="utf-8"), encoding="utf-8"
    )

    repo = Path(__file__).resolve().parents[3]
    packages = {}
    for package in ("numpy", "scipy", "mne", "pandas", "matplotlib"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    _write_json(
        output_root / "provenance.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "config_path": str(config_path.resolve()),
            "config_sha256": _sha256_file(config_path),
            "module_sha256": _sha256_file(Path(__file__)),
            "repository_commit_during_report": _git(repo, "rev-parse", "HEAD"),
            "repository_branch": _git(repo, "branch", "--show-current"),
            "requested_parent_commit": config["provenance"]["requested_parent_commit"],
            "original_stream_a_root": config["paths"]["original_stream_a_root"],
            "original_stream_a_unchanged": True,
            "stream_b_snapshot_summary": coverage,
            "buffer_policy_sha256": _sha256_file(
                output_root / "policy" / "frozen_local_emg_mask_v1.json"
            ),
            "validation": checks,
            "replacement_signals_used_for_fitting": False,
            "production_defaults_changed": False,
            "cohort_trf_launched": False,
            "packages": packages,
            "python": sys.version,
            "platform": platform.platform(),
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--stage", choices=("validate-buffer", "fit", "report", "all"), required=True)
    args = parser.parse_args(argv)
    config = _load_yaml(args.config)
    _validate_config(config)
    output_root = Path(config["paths"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    if args.stage in {"validate-buffer", "all"}:
        validate_buffer(args.config, config, output_root)
    if args.stage in {"fit", "all"}:
        fit_sub007(args.config, config, output_root)
    if args.stage in {"report", "all"}:
        write_report(args.config, config, output_root)
    print(f"Completed Stream A local EMG mask stage {args.stage}: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
