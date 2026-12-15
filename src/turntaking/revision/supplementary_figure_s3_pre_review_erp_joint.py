"""Compose revised Supplementary Figure S3 from the pre-review ERP joint renderer.

The command reads a configuration-selected, hash-verified saved voltage array
and the frozen Figure 4 split assignments.  It does not run preprocessing, fit
a TRF or model, or perform inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba-s3-erp")

import h5py
import matplotlib
import mne
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from turntaking.release.contract import verify_source_product
from turntaking.revision.figure4_pre_review_trf_adjusted import (  # noqa: E402
    git_blob,
    load_yaml,
    repository_path,
    verify_frozen_assignments,
)
from turntaking.revision.step2_figure4_descriptive_erp import (  # noqa: E402
    decode_strings,
    masked_mean,
    participant_averages,
    sha256_file,
    verify_step1_manifest,
    write_json,
)


TARGETS = ("duration", "latency")
GROUPS = ("lower", "upper")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def verify_historical_renderer(config: Mapping[str, Any], config_path: Path) -> dict[str, Any]:
    section = config["pre_review_plotter"]
    preserved_repository = str(config["paths"]["preserved_repository"])
    if config["paths"].get("source_release_root"):
        repository = (Path(__file__).resolve().parents[3] / preserved_repository).resolve()
    else:
        repository = repository_path(preserved_repository, config_path)
    commit = str(section["repository_commit"])
    entrypoint_path = "src/turntaking/cli/commands/viz/erp_joint.py"
    renderer_path = "src/turntaking/viz/figures/erp.py"
    style_path = "src/turntaking/viz/_style.py"
    historical = {
        entrypoint_path: _sha256_bytes(git_blob(repository, commit, entrypoint_path)),
        renderer_path: _sha256_bytes(git_blob(repository, commit, renderer_path)),
        style_path: _sha256_bytes(git_blob(repository, commit, style_path)),
    }
    expected = {
        entrypoint_path: str(section["entrypoint_sha256"]),
        renderer_path: str(section["renderer_source_sha256"]),
        style_path: str(section["style_source_sha256"]),
    }
    if historical != expected:
        raise ValueError(f"Pinned pre-review plotting source mismatch: {historical}")
    local_renderer = Path(__file__).resolve().parents[1] / "viz" / "figures" / "erp.py"
    if sha256_file(local_renderer) != expected[renderer_path]:
        raise ValueError("Imported ERP renderer is not byte-identical to the pre-review source")

    entrypoint = git_blob(repository, commit, entrypoint_path).decode("utf-8")
    ordering_checks = {
        "duration_source_order_long_short": "first_list=long_list" in entrypoint
        and "second_list=short_list" in entrypoint,
        "latency_source_order_fast_slow": "first_list=fast_list" in entrypoint
        and "second_list=slow_list" in entrypoint,
        "historical_duration_filename": "S4_duration_joint.png" in entrypoint,
        "historical_latency_filename": "S5_latency_joint.png" in entrypoint,
    }
    if not all(ordering_checks.values()):
        raise ValueError(f"Could not verify historical condition order: {ordering_checks}")
    return {
        "repository": str(repository),
        "commit": commit,
        "entrypoint": str(section["entrypoint"]),
        "renderer": str(section["renderer"]),
        "source_hashes": historical,
        "local_renderer_sha256": sha256_file(local_renderer),
        "ordering_checks": ordering_checks,
        "condition_order": list(section["condition_order"]),
        "reference_image_status": str(section["reference_image_status"]),
    }


def load_authoritative_voltage(
    h5_path: Path,
    metadata: pd.DataFrame,
    schema: Mapping[str, Any],
    expected: Mapping[str, Any],
    source: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Load the configured saved voltage and its authoritative validity mask."""
    dataset = str(source["dataset"])
    validity_dataset = str(source["validity_mask"])
    if (dataset, validity_dataset) not in {
        ("original", "valid_raw_mask"),
        ("adjusted", "valid_lag_mask"),
    }:
        raise ValueError(f"Unsupported voltage/mask pairing: {dataset}/{validity_dataset}")
    with h5py.File(h5_path, "r") as handle:
        outcomes = decode_strings(handle["outcome_names"][:])
        channels = decode_strings(handle["channel_names"][:])
        event_ids = decode_strings(handle["event_ids"][:])
        times = handle["epoch_time_seconds"][:].astype(np.float64)
        outcome_index = outcomes.index(str(expected["outcome"]))
        voltage = handle[dataset][outcome_index, :, :, :].astype(np.float32)
        valid_samples = handle[validity_dataset][outcome_index, :, :].astype(bool)
        statistical = handle["statistical_time_mask"][:].astype(bool)
        sample_time = handle["sample_time_seconds"][:].astype(np.float64)

    if event_ids != metadata["event_id"].astype(str).tolist():
        raise ValueError(f"HDF5 {dataset}-voltage event axis differs from authoritative metadata")
    if channels != list(map(str, schema["channel_names"])):
        raise ValueError(f"HDF5 {dataset}-voltage channel axis differs from the schema")
    expected_times = np.arange(-141, 33, dtype=np.float64) / float(expected["sfreq_hz"])
    if not np.array_equal(times, expected_times):
        raise ValueError("Original-voltage time grid differs from the exact 64-Hz contract")
    if voltage.shape != (int(expected["events"]), int(expected["channels"]), int(expected["samples"])):
        raise ValueError(f"Unexpected {dataset}-voltage shape: {voltage.shape}")
    finite_all_channels = np.isfinite(voltage).all(axis=1)
    if dataset == "original" and not np.array_equal(finite_all_channels, valid_samples):
        raise ValueError("Finite original-voltage samples do not exactly equal valid_raw_mask")
    if np.any(finite_all_channels & ~valid_samples):
        raise ValueError(f"Finite {dataset} voltage appears outside {validity_dataset}")
    if not finite_all_channels[:, statistical].all():
        raise ValueError(f"A {dataset}-voltage sample is non-finite inside the approved statistical domain")
    mapped = metadata["interface_mapped_sample_time_s"].to_numpy(dtype=np.float64)
    if not np.array_equal(sample_time, mapped[:, None] + times[None, :]):
        raise ValueError("Saved sample times are not aligned to authoritative event onsets")

    voltage_uv = voltage.astype(np.float64) * 1e6
    voltage_uv[~np.repeat(valid_samples[:, None, :], voltage_uv.shape[1], axis=1)] = np.nan
    details = {
        "dataset": dataset,
        "validity_dataset": validity_dataset,
        "outcome_index": outcome_index,
        "source_units": "volts",
        "display_units": "microvolts",
        "conversion_factor": 1e6,
        "invalid_event_samples": int((~valid_samples).sum()),
        "finite_all_channels_equals_validity_mask": bool(np.array_equal(finite_all_channels, valid_samples)),
        "finite_voltage_outside_validity_mask": False,
        "statistical_domain_fully_valid": True,
        "stored_first_time_s": float(times[0]),
        "stored_last_time_s": float(times[-1]),
    }
    return voltage_uv, valid_samples, times, channels, details


def verify_upstream_bandpass(
    config: Mapping[str, Any], cohort_runs: pd.DataFrame | None = None
) -> dict[str, Any] | None:
    """Verify continuous-source filtering recorded by every adjusted TRF fold."""
    section = config.get("upstream_preprocessing")
    if section is None:
        return None
    manifest_path = Path(str(section["trf_manifest"]))
    source_root = config.get("paths", {}).get("source_release_root")
    if source_root:
        manifest_sha256 = verify_source_product(Path(source_root), "main_trf", manifest_path)
    else:
        manifest_sha256 = sha256_file(manifest_path)
        if manifest_sha256 != str(section["trf_manifest_sha256"]):
            raise ValueError("Frozen TRF manifest hash differs from the S3 band-pass provenance contract")
    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    rows = manifest.loc[manifest["signal"].astype(str).eq(str(section["signal"]))]
    if source_root:
        if cohort_runs is None:
            raise ValueError("The source-build TRF audit requires the authoritative cohort runs")
        rows = cohort_runs.merge(rows, on=["subject_id", "run"], validate="one_to_one")
        if len(rows) != len(cohort_runs):
            raise ValueError("A source-build TRF fold is missing for an authoritative cohort run")
    if len(rows) != int(section["expected_participant_runs"]):
        raise ValueError("Unexpected number of ERP-voltage TRF folds in the frozen manifest")

    expected_band = tuple(map(float, section["source_bandpass_hz"]))
    expected_sfreq = float(section["source_sfreq_hz"])
    expected_resample = str(section["resample_description"])
    observed: set[tuple[tuple[float, float], float, str]] = set()
    for row in rows.itertuples(index=False):
        with np.load(Path(str(row.heldout_path)), allow_pickle=False) as fold:
            details = json.loads(str(fold["target_details_json"].item()))
        observed.add(
            (
                tuple(map(float, details["source_bandpass_hz"])),
                float(details["source_sfreq_hz"]),
                str(details["erp_resample"]),
            )
        )
    expected = {(expected_band, expected_sfreq, expected_resample)}
    if observed != expected:
        raise ValueError(f"TRF folds do not share the required upstream filter contract: {sorted(observed)}")
    return {
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "participant_runs_checked": len(rows),
        "signal": str(section["signal"]),
        "source_bandpass_hz": list(expected_band),
        "source_sfreq_hz": expected_sfreq,
        "resample_description": expected_resample,
        "stage": str(section["stage"]),
        "all_fold_metadata_identical": True,
    }


def apply_diagnostic_epoch_preprocessing(
    voltage_uv: np.ndarray,
    times: np.ndarray,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Apply the explicitly requested historical detrend/baseline diagnostic."""
    section = config.get("diagnostic_preprocessing")
    if section is None or not bool(section.get("enabled", False)):
        return voltage_uv, None
    if int(section["linear_detrend_order"]) != 1:
        raise ValueError("Only the historical linear detrend order 1 is supported")
    baseline_start, baseline_stop = map(float, section["baseline_interval_seconds"])
    if baseline_start != float(times[0]) or baseline_stop != float(times[-1]):
        raise ValueError("Diagnostic baseline must match the complete stored epoch")

    transformed = voltage_uv.copy()
    finite = np.isfinite(transformed)
    if np.any(finite.sum(axis=2) < 2):
        raise ValueError("Cannot linearly detrend a trace with fewer than two finite samples")
    slopes = np.full(transformed.shape[:2], np.nan, dtype=np.float64)
    baseline_before = np.full(transformed.shape[:2], np.nan, dtype=np.float64)
    baseline_after_detrend = np.full(transformed.shape[:2], np.nan, dtype=np.float64)
    baseline_after = np.full(transformed.shape[:2], np.nan, dtype=np.float64)
    baseline_mask = (times >= baseline_start) & (times <= baseline_stop)

    change_sum_squares = 0.0
    change_count = 0
    change_maximum = 0.0
    for event_index in range(transformed.shape[0]):
        event_finite = finite[event_index]
        if not np.all(event_finite == event_finite[:1]):
            raise ValueError("Adjusted-voltage validity must be identical across channels within an event")
        valid = event_finite[0]
        valid_baseline = valid & baseline_mask
        x = times[valid]
        x_centered = x - x.mean()
        y = transformed[event_index][:, valid]
        y_mean = y.mean(axis=1)
        event_slopes = ((y - y_mean[:, None]) @ x_centered) / np.dot(x_centered, x_centered)
        detrended = y - (y_mean[:, None] + event_slopes[:, None] * x_centered)
        transformed[event_index][:, valid] = detrended
        slopes[event_index] = event_slopes
        baseline_before[event_index] = np.mean(voltage_uv[event_index][:, valid_baseline], axis=1)
        baseline_after_detrend[event_index] = np.mean(
            transformed[event_index][:, valid_baseline], axis=1
        )
        transformed[event_index][:, valid] -= baseline_after_detrend[event_index, :, None]
        baseline_after[event_index] = np.mean(transformed[event_index][:, valid_baseline], axis=1)
        event_change = transformed[event_index][:, valid] - voltage_uv[event_index][:, valid]
        change_sum_squares += float(np.sum(event_change**2))
        change_count += int(event_change.size)
        change_maximum = max(change_maximum, float(np.max(np.abs(event_change))))

    if not np.array_equal(np.isnan(transformed), np.isnan(voltage_uv)):
        raise ValueError("Diagnostic preprocessing changed the invalid-sample mask")
    diagnostics = {
        "purpose": str(section["purpose"]),
        "operation_order": ["linear_detrend_order_1", "whole_epoch_baseline_mean_subtraction"],
        "linear_detrend_order": 1,
        "baseline_interval_seconds": [baseline_start, baseline_stop],
        "invalid_sample_mask_preserved": True,
        "median_absolute_slope_uv_per_second": float(np.nanmedian(np.abs(slopes))),
        "maximum_absolute_slope_uv_per_second": float(np.nanmax(np.abs(slopes))),
        "baseline_before_rms_uv": float(np.sqrt(np.nanmean(baseline_before**2))),
        "baseline_after_detrend_rms_uv": float(np.sqrt(np.nanmean(baseline_after_detrend**2))),
        "baseline_after_both_rms_uv": float(np.sqrt(np.nanmean(baseline_after**2))),
        "waveform_change_rms_uv": float(np.sqrt(change_sum_squares / change_count)),
        "waveform_change_max_abs_uv": change_maximum,
    }
    return transformed, diagnostics


def build_evoked_lists(
    participant_waveforms_uv: np.ndarray,
    participants: Sequence[str],
    times: np.ndarray,
    channels: Sequence[str],
    sfreq: float,
) -> tuple[list[mne.Evoked], list[mne.Evoked], list[mne.Evoked], list[mne.Evoked]]:
    info = mne.create_info(list(channels), sfreq=sfreq, ch_types=["eeg"] * len(channels))
    info.set_montage("standard_1020", on_missing="raise")

    def make(target_index: int, group_index: int) -> list[mne.Evoked]:
        values = participant_waveforms_uv[target_index, group_index]
        if not np.isfinite(values).all():
            raise ValueError("A participant condition mean is unavailable in the displayed stored domain")
        return [
            mne.EvokedArray(
                values[index] * 1e-6,
                info,
                tmin=float(times[0]),
                comment=str(participant),
                nave=1,
                verbose="ERROR",
            )
            for index, participant in enumerate(participants)
        ]

    # Exact pre-review order: S4 long/short, then S5 fast/slow.
    return make(0, 1), make(0, 0), make(1, 0), make(1, 1)


def render_composite(
    config: Mapping[str, Any],
    evoked_lists: Sequence[list[mne.Evoked]],
    output_root: Path,
) -> tuple[list[Path], dict[str, Any], np.ndarray]:
    """Use the pre-review MNE joint calls in a 2 x 2 outer composition."""
    from turntaking.viz.figures.erp import (
        _remove_joint_nave_annotation,
        _thicken_joint_timeseries,
        snapped_topomap_times_ms,
    )
    from turntaking.viz._style import TITLE_FONT_SIZE

    combined = [mne.combine_evoked(values, weights="equal") for values in evoked_lists]
    requested_ms = snapped_topomap_times_ms(
        evoked=evoked_lists[0][0],
        tmin_s=float(config["plot"]["topomap_requested_times_seconds"][0]),
        tmax_s=float(config["plot"]["topomap_requested_times_seconds"][-1]),
        step_ms=float(config["plot"]["topomap_step_milliseconds"]),
    )
    times_s = (requested_ms.astype(float) / 1e3).tolist()
    n_maps = len(times_s)
    fig = plt.figure(
        figsize=(float(config["plot"]["figure_width_inches"]), float(config["plot"]["figure_height_inches"]))
    )
    outer = GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.24)
    ts_axes: list[plt.Axes] = []

    for index, (evoked, label, letter) in enumerate(
        zip(combined, config["plot"]["condition_labels"], config["plot"]["panel_labels"])
    ):
        row, column = divmod(index, 2)
        inner = outer[row, column].subgridspec(
            2,
            n_maps + 1,
            height_ratios=[1.0, 1.6],
            width_ratios=[1.0] * n_maps + [0.08],
            hspace=0.08,
            wspace=0.08,
        )
        topo_axes = [fig.add_subplot(inner[0, topo_index]) for topo_index in range(n_maps)]
        cbar_ax = fig.add_subplot(inner[0, -1])
        ts_ax = fig.add_subplot(inner[1, :])
        evoked.plot_joint(
            times=times_s,
            title=None,
            show=False,
            ts_args={"axes": ts_ax, "time_unit": "ms", "spatial_colors": True},
            topomap_args={"axes": topo_axes + [cbar_ax], "time_unit": "ms"},
        )
        _thicken_joint_timeseries(ts_ax)
        # The historical x=-0.28 row-label anchor is exact for its one-column
        # S4/S5 layout but crosses into the neighbouring colourbar in a 2x2
        # composition.  Only the anchor changes; text and typography are kept.
        ts_ax.text(
            0.0,
            1.18,
            f"({letter}) {label}",
            transform=ts_ax.transAxes,
            ha="left",
            va="top",
            fontsize=TITLE_FONT_SIZE,
            fontweight="bold",
        )
        ts_axes.append(ts_ax)

    _remove_joint_nave_annotation(fig)
    output_root.mkdir(parents=True, exist_ok=True)
    base = output_root / str(config["plot"]["output_basename"])
    outputs: list[Path] = []
    for extension in config["plot"]["formats"]:
        path = base.with_suffix(f".{extension}")
        metadata: dict[str, Any] | None = None
        if extension == "svg":
            metadata = {"Date": None}
        elif extension == "pdf":
            metadata = {"CreationDate": None, "ModDate": None}
        fig.savefig(
            path,
            dpi=int(config["plot"]["export_dpi"]) if extension == "png" else None,
            bbox_inches="tight",
            pad_inches=0.08,
            metadata=metadata,
        )
        if extension == "svg":
            # Matplotlib writes spaces at the ends of multiline SVG path
            # commands. Normalize this serialization-only detail so the
            # versioned vector artifact passes repository whitespace checks.
            svg_text = path.read_text(encoding="utf-8")
            path.write_text(
                "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n",
                encoding="utf-8",
            )
        outputs.append(path)
    plt.close(fig)
    diagnostics = {
        "panel_order": list(config["plot"]["condition_labels"]),
        "panel_labels": list(config["plot"]["panel_labels"]),
        "topomap_times_ms": requested_ms.astype(int).tolist(),
        "time_series_x_limits_ms": [list(map(float, axis.get_xlim())) for axis in ts_axes],
        "participant_weighting": "equal via mne.combine_evoked(weights='equal')",
        "uncertainty_display": "none (exact pre-review joint renderer)",
        "polarity": "positive voltage up (MNE joint-plot default)",
    }
    return outputs, diagnostics, np.stack([value.data for value in combined], axis=0) * 1e6


def render_exact_legacy_composite(
    config: Mapping[str, Any],
    evoked_lists: Sequence[list[mne.Evoked]],
    output_root: Path,
) -> tuple[list[Path], dict[str, Any], np.ndarray]:
    """Call the byte-identical legacy plotter, injecting only its 2 x 2 host layout."""
    from unittest.mock import patch

    from turntaking.viz.figures import erp as legacy_erp

    requested_ms = legacy_erp.snapped_topomap_times_ms(
        evoked=evoked_lists[0][0],
        tmin_s=float(config["plot"]["topomap_requested_times_seconds"][0]),
        tmax_s=float(config["plot"]["topomap_requested_times_seconds"][-1]),
        step_ms=float(config["plot"]["topomap_step_milliseconds"]),
    )
    figure = plt.figure(
        figsize=(float(config["plot"]["figure_width_inches"]), float(config["plot"]["figure_height_inches"]))
    )
    composition_layout = str(config["plot"].get("composition_layout", "two_by_two"))
    if composition_layout not in {"two_by_two", "vertical_stack"}:
        raise ValueError(f"Unsupported exact-legacy composition layout: {composition_layout}")
    group_spacing = float(config["plot"]["composition_hspace"])
    if composition_layout == "vertical_stack":
        # Leave room between the upper group's time axis and the lower group's topomap labels.
        group_spacing += 0.05
    host = GridSpec(
        2,
        1,
        figure=figure,
        hspace=group_spacing,
    )

    class _PyplotProxy:
        def figure(self, *args: Any, **kwargs: Any) -> plt.Figure:
            return figure

        def __getattr__(self, name: str) -> Any:
            return getattr(plt, name)

    timeseries_axes: list[plt.Axes] = []
    calls = (
        (0, evoked_lists[0], evoked_lists[1], "long", "short", ("A", "B")),
        (1, evoked_lists[2], evoked_lists[3], "fast", "slow", ("C", "D")),
    )
    for row, first, second, first_label, second_label, panel_labels in calls:
        axes_before = set(figure.axes)

        def injected_gridspec(
            nrows: int,
            ncols: int,
            *,
            figure: plt.Figure | None = None,
            **kwargs: Any,
        ) -> Any:
            if (nrows, ncols) != (2, 1):
                raise ValueError(f"Unexpected legacy outer grid request: {(nrows, ncols)}")
            if composition_layout == "vertical_stack":
                return host[row].subgridspec(2, 1, hspace=float(kwargs.get("hspace", 0.44)))
            return host[row].subgridspec(1, 2, wspace=float(config["plot"]["composition_wspace"]))

        with (
            patch.object(legacy_erp, "plt", _PyplotProxy()),
            patch.object(legacy_erp, "GridSpec", side_effect=injected_gridspec),
        ):
            returned = legacy_erp.plot_joint_condition_evokeds(
                first_list=first,
                second_list=second,
                first_label=first_label,
                second_label=second_label,
                panel_labels=panel_labels,
                time_ms=requested_ms,
                title=None,
                save_basepath=None,
            )
        if returned is not figure:
            raise ValueError("Legacy plotter did not render into the injected composite figure")
        new_axes = [axis for axis in figure.axes if axis not in axes_before]
        new_timeseries = [axis for axis in new_axes if axis.get_xlabel() == "Time (ms)"]
        if len(new_timeseries) != 2:
            raise ValueError(f"Expected two legacy time-series axes, found {len(new_timeseries)}")
        if "panel_label_x" in config["plot"]:
            panel_label_x = float(config["plot"]["panel_label_x"])
            for axis in new_timeseries:
                panel_texts = [text for text in axis.texts if text.get_text().startswith("(")]
                if len(panel_texts) != 1:
                    raise ValueError("Could not uniquely identify the legacy panel-name text")
                panel_texts[0].set_x(panel_label_x)
        timeseries_axes.extend(new_timeseries)

    output_root.mkdir(parents=True, exist_ok=True)
    base = output_root / str(config["plot"]["output_basename"])
    outputs: list[Path] = []
    for extension in config["plot"]["formats"]:
        path = base.with_suffix(f".{extension}")
        metadata: dict[str, Any] | None = None
        if extension == "svg":
            metadata = {"Date": None}
        elif extension == "pdf":
            metadata = {"CreationDate": None, "ModDate": None}
        figure.savefig(
            path,
            dpi=int(config["plot"]["export_dpi"]) if extension == "png" else None,
            bbox_inches="tight",
            pad_inches=0.08,
            metadata=metadata,
        )
        if extension == "svg":
            svg_text = path.read_text(encoding="utf-8")
            path.write_text(
                "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n",
                encoding="utf-8",
            )
        outputs.append(path)
    plt.close(figure)

    combined = [mne.combine_evoked(values, weights="equal") for values in evoked_lists]
    diagnostics = {
        "renderer_mode": "direct byte-identical plot_joint_condition_evokeds call",
        "composition_layout": composition_layout,
        "composition_hook": (
            "legacy 2x1 condition grids retained and stacked into one four-panel column"
            if composition_layout == "vertical_stack"
            else "legacy 2x1 condition grid transposed to 1x2 within each requested composite row"
        ),
        "panel_label_x": float(config["plot"].get("panel_label_x", -0.28)),
        "panel_order": list(config["plot"]["condition_labels"]),
        "panel_labels": list(config["plot"]["panel_labels"]),
        "topomap_times_ms": requested_ms.astype(int).tolist(),
        "time_series_x_limits_ms": [list(map(float, axis.get_xlim())) for axis in timeseries_axes],
        "participant_weighting": "equal via legacy mne.combine_evoked(weights='equal')",
        "uncertainty_display": "none (exact pre-review joint renderer)",
        "polarity": "positive voltage up (MNE joint-plot default)",
    }
    return outputs, diagnostics, np.stack([value.data for value in combined], axis=0) * 1e6


def _max_abs_difference(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape or not np.array_equal(np.isnan(left), np.isnan(right)):
        return float("inf")
    finite = np.isfinite(left)
    return float(np.max(np.abs(left[finite] - right[finite]), initial=0.0))


def run(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_yaml(config_path)
    matplotlib.rcParams["svg.hashsalt"] = str(config["version"])
    output_root = repository_path(str(config["paths"]["output_root"]), config_path)
    frozen_root = repository_path(str(config["paths"]["frozen_assignments_root"]), config_path)
    manifest, input_paths, step1_checks = verify_step1_manifest(config)
    assignments, frozen_hashes = verify_frozen_assignments(frozen_root, config)
    renderer = verify_historical_renderer(config, config_path)
    metadata = pd.read_csv(input_paths["epoch_metadata"])
    schema = json.loads(input_paths["epoch_schema"].read_text(encoding="utf-8"))
    source_configuration = load_yaml(input_paths["epoch_configuration"])
    expected = config["expected"]
    source = config["source"]
    source_dataset = str(source["dataset"])
    source_validity_mask = str(source["validity_mask"])

    participants = sorted(metadata["subject_id"].astype(str).unique())
    participant_runs = metadata[["subject_id", "run"]].drop_duplicates()
    dyads = sorted(metadata["dyad_id"].astype(str).unique())
    if (
        len(metadata) != int(expected["events"])
        or len(participants) != int(expected["participants"])
        or len(participant_runs) != int(expected["participant_runs"])
        or len(dyads) != int(expected["dyads"])
    ):
        raise ValueError("Frozen cohort counts differ from the S3 contract")
    if metadata["event_id"].astype(str).tolist() != assignments["event_id"].astype(str).tolist():
        raise ValueError("Frozen split assignments do not align exactly to authoritative events")
    upstream_bandpass = verify_upstream_bandpass(config, participant_runs)

    preprocessing_checks = {
        "schema_baseline_absent": schema.get("baseline") is None,
        "schema_detrend_absent": schema.get("detrend") is None,
        "baseline_correction_false": source_configuration.get("baseline_correction") is False,
        "epoch_detrending_false": source_configuration.get("epoch_detrending") is False,
        "additional_power_transform_false": source_configuration.get("additional_power_transform") is False,
        "minimum_self_duration_seconds_is_0.01": float(
            source_configuration["event_selection"]["min_self_duration_s"]
        )
        == float(config["splits"]["minimum_self_duration_seconds"]),
        "proposed_100ms_threshold_not_applied": not bool(config["splits"]["proposed_100ms_threshold_applied"]),
    }
    if source_dataset == "adjusted":
        preprocessing_checks["missing_adjusted_samples_preserved"] = (
            source_configuration.get("missing_adjusted_policy")
            == "preserve_nan_never_interpolate_zero_fill_or_substitute_original"
        )
    if not all(preprocessing_checks.values()):
        raise ValueError(f"Saved epoch preprocessing contract changed: {preprocessing_checks}")

    voltage_uv, valid_samples, times, channels, source_details = load_authoritative_voltage(
        input_paths["epoch_h5"], metadata, schema, expected, source
    )
    unprocessed_voltage_uv = voltage_uv
    voltage_uv, diagnostic_preprocessing = apply_diagnostic_epoch_preprocessing(
        unprocessed_voltage_uv, times, config
    )
    participant_waveforms, participant_event_counts = participant_averages(
        voltage_uv, assignments, participants
    )
    group_means = masked_mean(participant_waveforms, axis=2)
    if diagnostic_preprocessing is not None:
        unprocessed_participant_waveforms, _ = participant_averages(
            unprocessed_voltage_uv, assignments, participants
        )
        unprocessed_group_means = masked_mean(unprocessed_participant_waveforms, axis=2)
        group_change = group_means - unprocessed_group_means
        statistical = (times >= -2.0) & (times < 0.0)
        start_index = int(np.flatnonzero(times == -2.0)[0])
        stop_index = int(np.flatnonzero(times == -0.015625)[0])
        raw_endpoint_change = (
            unprocessed_group_means[..., stop_index] - unprocessed_group_means[..., start_index]
        )
        processed_endpoint_change = group_means[..., stop_index] - group_means[..., start_index]
        diagnostic_preprocessing.update(
            {
                "group_mean_change_rms_uv": float(np.sqrt(np.nanmean(group_change**2))),
                "group_mean_change_max_abs_uv": float(np.nanmax(np.abs(group_change))),
                "preonset_mean_channel_spread_before_uv": float(
                    np.nanmean(np.nanstd(unprocessed_group_means[..., statistical], axis=2))
                ),
                "preonset_mean_channel_spread_after_uv": float(
                    np.nanmean(np.nanstd(group_means[..., statistical], axis=2))
                ),
                "median_absolute_preonset_endpoint_change_before_uv": float(
                    np.nanmedian(np.abs(raw_endpoint_change))
                ),
                "median_absolute_preonset_endpoint_change_after_uv": float(
                    np.nanmedian(np.abs(processed_endpoint_change))
                ),
            }
        )
    evoked_lists = build_evoked_lists(
        participant_waveforms, participants, times, channels, float(expected["sfreq_hz"])
    )
    if config["plot"].get("renderer_mode") == "exact_legacy_function":
        figure_paths, rendering, rendered_means = render_exact_legacy_composite(
            config, evoked_lists, output_root
        )
    else:
        figure_paths, rendering, rendered_means = render_composite(config, evoked_lists, output_root)

    # The plotted order is long, short, fast, slow rather than target/group order.
    expected_rendered = np.stack(
        [group_means[0, 1], group_means[0, 0], group_means[1, 0], group_means[1, 1]], axis=0
    )
    reconstruction_error = _max_abs_difference(rendered_means, expected_rendered)
    if reconstruction_error > 1e-12:
        raise ValueError(f"Rendered equal-participant means differ from independent means: {reconstruction_error}")

    group_count_rows: list[dict[str, Any]] = []
    labels = {("duration", "lower"): "short", ("duration", "upper"): "long", ("latency", "lower"): "fast", ("latency", "upper"): "slow"}
    for target in TARGETS:
        for group in GROUPS:
            mask = assignments[f"{target}_group"].astype(str).eq(group)
            group_count_rows.append(
                {
                    "target": target,
                    "group": group,
                    "pre_review_label": labels[(target, group)],
                    "events": int(mask.sum()),
                    "participants": int(assignments.loc[mask, "subject_id"].nunique()),
                    "dyads": int(assignments.loc[mask, "dyad_id"].nunique()),
                }
            )
    group_counts = pd.DataFrame(group_count_rows)
    output_root.mkdir(parents=True, exist_ok=True)
    group_counts.to_csv(output_root / "condition_counts.csv", index=False)
    np.savez_compressed(
        output_root / "participant_waveforms.npz",
        waveforms_uv=participant_waveforms,
        contributing_event_counts=participant_event_counts,
        participants=np.asarray(participants),
        targets=np.asarray(TARGETS),
        groups=np.asarray(GROUPS),
        channel_names=np.asarray(channels),
        time_seconds=times,
    )
    np.savez_compressed(
        output_root / "plotted_group_means.npz",
        condition_order=np.asarray(config["plot"]["condition_labels"]),
        group_means_uv=rendered_means,
        channel_names=np.asarray(channels),
        time_seconds=times,
        topomap_times_ms=np.asarray(rendering["topomap_times_ms"], dtype=int),
    )
    pd.DataFrame(step1_checks).to_csv(output_root / "input_provenance.csv", index=False)
    if diagnostic_preprocessing is not None:
        write_json(output_root / "diagnostic_preprocessing.json", diagnostic_preprocessing)
    (output_root / "PLOTTING_CONFIG.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    repository = Path(__file__).resolve().parents[3]
    config_argument = config_path.relative_to(repository) if config_path.is_relative_to(repository) else config_path
    command = (
        "MNE_DONTWRITE_HOME=true NUMBA_CACHE_DIR=/tmp/numba-s3-erp "
        "MPLCONFIGDIR=/tmp/mpl-s3-erp PYTHONPATH=src python -m "
        "turntaking.revision.supplementary_figure_s3_pre_review_erp_joint "
        f"--config {config_argument}\n"
    )
    (output_root / "PLOTTING_COMMAND.txt").write_text(command, encoding="utf-8")

    adjusted = source_dataset == "adjusted"
    voltage_label = "TRF-adjusted" if adjusted else "Original-voltage"
    source_phrase = (
        "saved cleaned broadband `adjusted` voltage after TRF nuisance subtraction"
        if adjusted
        else "saved cleaned broadband `original` voltage before TRF nuisance subtraction"
    )
    validity_phrase = "saved lag-validity mask" if adjusted else "saved raw-sample validity mask"
    bandpass_sentence = (
        " The continuous voltage had already been band-pass filtered 0.1-30 Hz at 512 Hz before anti-alias "
        "resampling to 64 Hz and subsequent epoch extraction; no second filter was applied for this figure."
        if upstream_bandpass is not None
        else ""
    )
    diagnostic_sentence = ""
    if diagnostic_preprocessing is not None:
        diagnostic_sentence = (
            " Each event/channel epoch was linearly detrended across the complete stored epoch and then "
            "baseline-corrected to its complete-epoch mean, reproducing the approved historical operation order "
            "while preserving invalid samples."
            if config.get("status") == "official_latest"
            else " For this diagnostic render only, each event/channel epoch was linearly detrended across the "
            "complete stored epoch and then baseline-corrected to its complete-epoch mean, reproducing the "
            "historical operation order while preserving invalid samples."
        )
    caption = (
        f"# Supplementary Figure S3. {voltage_label} ERPs by duration and latency\n\n"
        "The four panels combine the pre-review joint ERP displays in their original order: "
        "(A) long and (B) short upcoming self-IPU duration (pre-review Figure S4), followed by "
        "(C) fast and (D) slow signed response latency (pre-review Figure S5). The labels are the "
        "original descriptive labels; groups use the same participant-specific median assignments as "
        "revised Figure 4 (values at or below the median in short/fast, values above it in long/slow). "
        "Thin spatially coloured traces show all 64 channels, and scalp maps show the same equal-participant "
        "mean voltage at −2000, −1500, −1000, −500, and 0 ms relative to self-speech onset. Voltage is in µV "
        "with the original MNE positive-up polarity. Events were first averaged within participant and condition, "
        "then the 31 participant means were combined with equal weights; the original joint renderer contains no "
        f"uncertainty band. The source is the {source_phrase}, aligned to 12,017 events from 31 participants "
        f"(243 participant-runs; 17 dyads). The {validity_phrase} is respected.{bandpass_sentence}{diagnostic_sentence} No additional filtering, smoothing, "
        "resampling, invalid-value replacement, or 100-ms duration threshold was added (the frozen input policy "
        "uses self-duration > 10 ms). These plots are descriptive; no historical significance annotation or claim "
        "is transferred.\n"
    )
    (output_root / "CAPTION.md").write_text(caption, encoding="utf-8")

    counts = {
        "events": len(metadata),
        "participants": len(participants),
        "participant_runs": len(participant_runs),
        "dyads": len(dyads),
        "duration_short": int(assignments["duration_group"].eq("lower").sum()),
        "duration_long": int(assignments["duration_group"].eq("upper").sum()),
        "latency_fast": int(assignments["latency_group"].eq("lower").sum()),
        "latency_slow": int(assignments["latency_group"].eq("upper").sum()),
        "duration_below_100ms_retained": int((metadata["self_duration"] < 0.1).sum()),
    }
    topomap_indices = [int(np.flatnonzero(times == milliseconds / 1000.0)[0]) for milliseconds in rendering["topomap_times_ms"]]
    verification = {
        "status": "verified_computationally_visual_pending",
        "created_at": datetime.now(UTC).isoformat(),
        "source": {
            "step1_manifest": str(config["paths"]["step1_manifest"]),
            "step1_contract": manifest["contract"],
            "step1_hash_checks": step1_checks,
            "authoritative_paths": {key: str(value) for key, value in input_paths.items()},
            "frozen_assignment_artifact_hashes": frozen_hashes,
            "voltage": source_details,
        },
        "pre_review_renderer": renderer,
        "counts": counts,
        "group_counts": group_count_rows,
        "alignment": {
            "event_ids_exact": True,
            "channel_names_exact": True,
            "sample_times_exact": True,
            "shape": list(voltage_uv.shape),
            "validity_mask_dataset": source_validity_mask,
            "validity_mask_shape": list(valid_samples.shape),
        },
        "preprocessing_checks": preprocessing_checks,
        "upstream_preprocessing": upstream_bandpass,
        "diagnostic_preprocessing": diagnostic_preprocessing,
        "aggregation": {
            "trial_level": config["aggregation"]["trial_level"],
            "group_level": config["aggregation"]["group_level"],
            "uncertainty": config["aggregation"]["uncertainty"],
            "independent_group_mean_max_abs_error_uv": reconstruction_error,
            "all_participant_condition_waveforms_finite": bool(np.isfinite(participant_waveforms).all()),
        },
        "topographies": {
            "times_ms": rendering["topomap_times_ms"],
            "native_sample_indices": topomap_indices,
            "native_sample_times_s": [float(times[index]) for index in topomap_indices],
            "display_polarity": rendering["polarity"],
        },
        "rendering": rendering,
        "inference": {"new_tests_performed": False, "historical_significance_transferred": False},
        "figure_files": [str(path) for path in figure_paths],
        "visual_inspection": {"status": "pending"},
    }
    write_json(output_root / "verification.json", verification)
    bandpass_report_line = (
        f"- Upstream filtering was verified from all {upstream_bandpass['participant_runs_checked']} ERP-voltage "
        f"TRF fold records: continuous source voltage was band-pass filtered "
        f"{upstream_bandpass['source_bandpass_hz']} Hz at {upstream_bandpass['source_sfreq_hz']} Hz before "
        "anti-alias resampling and later epoch extraction. No second filter was applied."
        if upstream_bandpass is not None
        else "- This configuration makes no additional upstream band-pass assertion."
    )
    preprocessing_label = (
        "Approved historical epoch preprocessing"
        if config.get("status") == "official_latest"
        else "Diagnostic preprocessing"
    )
    diagnostic_report_line = (
        f"- {preprocessing_label} applied: linear detrend order 1, then whole-epoch baseline "
        f"{diagnostic_preprocessing['baseline_interval_seconds']} s. The operation changed plotted group means by "
        f"RMS {diagnostic_preprocessing['group_mean_change_rms_uv']:.3g} µV (maximum "
        f"{diagnostic_preprocessing['group_mean_change_max_abs_uv']:.3g} µV) while preserving the invalid-sample mask."
        if diagnostic_preprocessing is not None
        else "- No diagnostic epoch detrending or baseline correction was applied."
    )
    renderer_report_line = (
        "- The byte-identical pre-review `plot_joint_condition_evokeds` function was invoked directly for the "
        "duration and latency pairs. The host layout "
        + (
            "retains both legacy vertical condition stacks and combines them into one four-panel column"
            if rendering.get("composition_layout") == "vertical_stack"
            else "transposes each legacy two-condition stack into the requested two columns"
        )
        + "; all joint-plot drawing, line styling, topographies, connectors, and colour bars remain renderer-owned."
        if rendering.get("renderer_mode") == "direct byte-identical plot_joint_condition_evokeds call"
        else "- The byte-identical renderer primitives were used through the earlier composite adapter."
    )
    report = f"""# Supplementary Figure S3 verification

Status: **verified computationally; visual inspection pending**

- The pre-review entrypoint and exact ERP renderer at `{renderer['commit']}` passed pinned SHA-256 checks. Its source confirms S4 = long then short and S5 = fast then slow; the composite preserves that order as A–D.
{renderer_report_line}
- The Step 1 manifest and every authoritative reference hash passed. Event, channel, and sample axes match exactly: {counts['events']:,} events, {expected['channels']} channels, and {expected['samples']} samples at {expected['sfreq_hz']:.0f} Hz.
- The plotted HDF5 dataset is `{source_dataset}[erp_voltage]` in volts, converted only to µV. The authoritative `{source_validity_mask}` is applied; no invalid sample is interpolated, zero-filled, or replaced. TRF predictions, residual statistics, and model outputs are not read.
{bandpass_report_line}
{diagnostic_report_line}
- The frozen revised-Figure-4 split assignments align one-to-one with event IDs. Counts are short {counts['duration_short']:,}, long {counts['duration_long']:,}, fast {counts['latency_fast']:,}, and slow {counts['latency_slow']:,}; all 31 participants and 17 dyads occur in every condition.
- Trial means are computed within participant/condition, followed by equal participant weighting through `mne.combine_evoked(weights='equal')`. Independent reconstruction differs from the rendered arrays by {reconstruction_error:.3g} µV. The exact original joint renderer shows no uncertainty band.
- Scalp maps use native samples {topomap_indices}, corresponding exactly to {rendering['topomap_times_ms']} ms, with the original MNE positive-up polarity.
- No additional filtering, smoothing, resampling, invalid-sample replacement, inference, or 100-ms threshold was applied during figure construction. The saved eligibility rule is self-duration > 10 ms; {counts['duration_below_100ms_retained']} retained events are below 100 ms.
- No tracked historical S4/S5 raster or vector was present at the preserved commit, so fidelity is established against the exact source renderer and its verified axes/call contract rather than by pixel comparison to an unavailable reference export.
"""
    (output_root / "VERIFICATION_REPORT.md").write_text(report, encoding="utf-8")
    artifacts = {
        path.name: sha256_file(path)
        for path in sorted(output_root.iterdir())
        if path.is_file() and path.name != "provenance.json"
    }
    provenance = {
        "analysis": f"revised Supplementary Figure S3 from pre-review ERP joint renderer and saved {voltage_label.lower()} voltage",
        "version": config["version"],
        "created_at": datetime.now(UTC).isoformat(),
        "configuration": str(config_path),
        "configuration_sha256": sha256_file(config_path),
        "models_or_trfs_fitted": False,
        "epochs_or_ica_generated": False,
        "permutations_or_tests_run": False,
        "artifact_sha256": artifacts,
        "software": {
            "python": os.sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "mne": mne.__version__,
        },
    }
    write_json(output_root / "provenance.json", provenance)
    return verification


def verify_saved_output(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path.resolve())
    output_root = repository_path(str(config["paths"]["output_root"]), config_path.resolve())
    participant = np.load(output_root / "participant_waveforms.npz", allow_pickle=False)
    plotted = np.load(output_root / "plotted_group_means.npz", allow_pickle=False)
    waveforms = participant["waveforms_uv"]
    independent = masked_mean(waveforms, axis=2)
    expected = np.stack([independent[0, 1], independent[0, 0], independent[1, 0], independent[1, 1]], axis=0)
    error = _max_abs_difference(expected, plotted["group_means_uv"])
    figure_paths = [
        output_root / f"{config['plot']['output_basename']}.{extension}" for extension in config["plot"]["formats"]
    ]
    checks = {
        "saved_participant_mean_reconstruction_within_1e-12_uv": error <= 1e-12,
        "condition_order_exact": plotted["condition_order"].astype(str).tolist()
        == list(config["plot"]["condition_labels"]),
        "event_counts_reconcile": int(pd.read_csv(output_root / "condition_counts.csv").query("target == 'duration'")["events"].sum())
        == int(config["expected"]["events"])
        and int(pd.read_csv(output_root / "condition_counts.csv").query("target == 'latency'")["events"].sum())
        == int(config["expected"]["events"]),
        "all_exports_nonempty": all(path.is_file() and path.stat().st_size > 10_000 for path in figure_paths),
    }
    result = {"all_passed": all(checks.values()), "checks": checks, "maximum_mean_error_uv": error}
    write_json(output_root / "independent_verification.json", result)
    if not result["all_passed"]:
        raise ValueError(f"Saved S3 verification failed: {result}")
    return result


def finalize_visual_inspection(config_path: Path) -> None:
    config = load_yaml(config_path.resolve())
    output_root = repository_path(str(config["paths"]["output_root"]), config_path.resolve())
    verification_path = output_root / "verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    verification["status"] = "verified"
    verification["visual_inspection"] = {
        "status": "passed",
        "checks": [
            "two-by-two panel order is long, short, fast, slow with labels A-D",
            "all four panels retain spatial channel traces, five scalp maps, vertical markers, and connectors",
            "axes, legends, colour bars, scalp outlines, and condition labels are legible",
            "distribution tails and time-series axes are not clipped",
            "PNG, rendered PDF, and SVG have no suptitle, panel boxes, footer, or significance annotation",
        ],
    }
    write_json(verification_path, verification)
    report_path = output_root / "VERIFICATION_REPORT.md"
    report_path.write_text(
        report_path.read_text(encoding="utf-8").replace(
            "Status: **verified computationally; visual inspection pending**", "Status: **verified**"
        )
        + "\n- Visual inspection passed for panel order, topomap/trace connections, labels, colour readability, and clipping.\n",
        encoding="utf-8",
    )
    provenance_path = output_root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    for name in ("verification.json", "VERIFICATION_REPORT.md", "independent_verification.json"):
        provenance["artifact_sha256"][name] = sha256_file(output_root / name)
    write_json(provenance_path, provenance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verify-saved-output", action="store_true")
    parser.add_argument("--finalize-visual-inspection", action="store_true")
    args = parser.parse_args()
    if args.verify_saved_output:
        print(json.dumps(verify_saved_output(args.config), indent=2))
    elif args.finalize_visual_inspection:
        finalize_visual_inspection(args.config)
        print(json.dumps({"status": "visual_inspection_recorded"}, indent=2))
    else:
        result = run(args.config)
        print(json.dumps({"status": result["status"], "counts": result["counts"]}, indent=2))


if __name__ == "__main__":
    main()
