"""Render Supplementary Figure S1 from frozen preprocessing/TRF outputs.

This module is deliberately plotting-only.  It reads saved ICA solutions, the
approved local EMG diagnostic package, and validated held-out TRF score tables;
it never opens EEG recordings, rebuilds features, or fits a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Patch


# These affect only MNE's reader/runtime setup.  They avoid attempts to write
# user-level caches and the optional numba cache; no numerical operation in
# this plotting module relies on JIT compilation.
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")


TARGET_LABELS = {
    "erp_voltage": "Voltage",
    "log_alpha_power": "Log-alpha",
    "log_beta_power": "Log-beta",
}
TARGET_COLOUR_KEYS = {
    "erp_voltage": "voltage",
    "log_alpha_power": "log_alpha",
    "log_beta_power": "log_beta",
}


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return payload


def _path(value: str | Path) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser().resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _input_path(root: Path, value: str | Path) -> Path:
    candidate = Path(os.path.expandvars(str(value))).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()


def _stable_subject_order(values: Iterable[str]) -> list[str]:
    return sorted(values, key=lambda value: int(str(value).split("-")[-1]))


def load_ica_counts(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Read unique participant-level ICA solutions used by the completed cohort."""

    trf_root = _path(config["paths"]["trf_root"])
    ica_root = _path(config["paths"]["ica_root"])
    completion_path = _input_path(trf_root, config["inputs"]["participant_completion_manifest"])
    completion = pd.read_csv(completion_path, sep="\t")
    subjects = _stable_subject_order(completion.loc[completion["status"].eq("complete"), "subject_id"].tolist())
    expected = int(config["expected"]["completed_participants"])
    if len(subjects) != expected:
        raise ValueError(f"Completed participant count is {len(subjects)}, expected {expected}")

    # MNE is imported only here so pure table/plot helpers remain testable
    # without triggering MNE's optional numba setup.
    import mne

    available: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    input_records: list[dict[str, Any]] = [
        {"name": "participant_completion_manifest", "path": str(completion_path), "sha256": _sha256(completion_path)}
    ]
    template = str(config["inputs"]["ica_filename"])
    for subject in subjects:
        path = (ica_root / subject / template.format(subject_id=subject)).resolve()
        if not path.is_file():
            unavailable.append({"subject_id": subject, "path": str(path), "reason": "saved ICA solution unavailable"})
            continue
        file_hash = _sha256(path)
        ica = mne.preprocessing.read_ica(path, verbose="ERROR")
        fitted = int(ica.n_components_)
        exclusion_entries = [int(value) for value in ica.exclude]
        removed_indices = sorted(set(exclusion_entries))
        if any(value < 0 or value >= fitted for value in removed_indices):
            raise ValueError(f"Out-of-range ICA exclusion index in {path}")
        removed = len(removed_indices)
        retained = fitted - removed
        available.append(
            {
                "subject_id": subject,
                "solution_path": str(path),
                "solution_sha256": file_hash,
                "fitted_components": fitted,
                "retained_components": retained,
                "removed_components": removed,
                "retained_percent": 100.0 * retained / fitted,
                "removed_percent": 100.0 * removed / fitted,
                "saved_exclusion_entries": len(exclusion_entries),
                "duplicate_exclusion_entries": len(exclusion_entries) - removed,
                "unique_removed_indices": " | ".join(str(value) for value in removed_indices),
            }
        )
        input_records.append({"name": f"ica_{subject}", "path": str(path), "sha256": file_hash})

    frame = pd.DataFrame(available)
    unavailable_frame = pd.DataFrame(unavailable, columns=["subject_id", "path", "reason"])
    if frame.empty:
        raise ValueError("No saved ICA solutions were available")

    # A solution may be reused across recordings.  The cohort currently has
    # one distinct saved file per completed participant, but byte identity is
    # checked so that reuse cannot silently create repeated bars.
    deduplicated: list[dict[str, Any]] = []
    for _, group in frame.groupby("solution_sha256", sort=False):
        first = group.iloc[0].to_dict()
        count_columns = [
            "fitted_components",
            "retained_components",
            "removed_components",
            "saved_exclusion_entries",
            "duplicate_exclusion_entries",
            "unique_removed_indices",
        ]
        for column in count_columns:
            if group[column].nunique(dropna=False) != 1:
                raise ValueError(f"Byte-identical ICA files disagree on {column}")
        first["subject_id"] = " | ".join(_stable_subject_order(group["subject_id"].tolist()))
        first["reused_by_participant_count"] = int(len(group))
        deduplicated.append(first)
    result = pd.DataFrame(deduplicated)
    result.insert(0, "solution_order", np.arange(1, len(result) + 1))
    if not np.allclose(result["retained_percent"] + result["removed_percent"], 100.0):
        raise AssertionError("ICA retained and removed percentages do not sum to 100")
    return result, unavailable_frame, input_records


def load_emg(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Load the exact saved local EMG envelope and frozen mask arrays."""

    root = _path(config["paths"]["emg_root"])
    diagnostic_path = _input_path(root, config["inputs"]["emg_diagnostic_envelopes"])
    mask_path = _input_path(root, config["inputs"]["emg_run_mask"])
    policy_path = _input_path(root, config["inputs"]["emg_policy"])
    with np.load(diagnostic_path) as handle:
        diagnostic_time = np.asarray(handle["time_seconds"], dtype=float)
        observed = np.asarray(handle["observed_run8"], dtype=float)
    with np.load(mask_path) as handle:
        mask_time = np.asarray(handle["time_seconds"], dtype=float)
        masks = {
            name: np.asarray(handle[name], dtype=bool)
            for name in [
                "raw_transient",
                "processing_buffer_only",
                "feature_invalid",
                "lag_propagation_only",
                "response_invalid",
            ]
        }
    if not np.array_equal(diagnostic_time, mask_time):
        raise ValueError("EMG diagnostic and mask time vectors are not exactly aligned")
    if observed.shape != diagnostic_time.shape or any(value.shape != diagnostic_time.shape for value in masks.values()):
        raise ValueError("EMG trace/mask length mismatch")
    if not np.array_equal(masks["feature_invalid"], masks["raw_transient"] | masks["processing_buffer_only"]):
        raise ValueError("Saved predictor mask is not raw transient union processing buffer")
    if not np.array_equal(masks["response_invalid"], masks["feature_invalid"] | masks["lag_propagation_only"]):
        raise ValueError("Saved response mask is not predictor mask union forward lag support")
    expected_predictor = int(config["expected"]["emg_predictor_excluded_samples"])
    expected_response = int(config["expected"]["emg_response_excluded_samples"])
    if int(masks["feature_invalid"].sum()) != expected_predictor:
        raise ValueError("Frozen predictor-mask count differs from the expected 221 samples")
    if int(masks["response_invalid"].sum()) != expected_response:
        raise ValueError("Frozen response-mask count differs from the expected 272 samples")

    window_start, window_stop = [float(value) for value in config["figure"]["emg_window_seconds"]]
    keep = (diagnostic_time >= window_start) & (diagnostic_time <= window_stop)
    multiplier = float(config["definitions"]["emg_display_multiplier"])
    frame = pd.DataFrame(
        {
            "sample_index_64hz": np.flatnonzero(keep),
            "time_seconds": diagnostic_time[keep],
            "emg_envelope_source_v2": observed[keep],
            "emg_envelope_display_microvolt2": observed[keep] * multiplier,
            **{name: values[keep] for name, values in masks.items()},
        }
    )
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    summary = {
        "sampling_frequency_hz": float(1.0 / np.median(np.diff(diagnostic_time))),
        "window_seconds": [window_start, window_stop],
        "raw_transient_samples": int(masks["raw_transient"].sum()),
        "processing_buffer_only_samples": int(masks["processing_buffer_only"].sum()),
        "predictor_excluded_samples": int(masks["feature_invalid"].sum()),
        "forward_lag_only_samples": int(masks["lag_propagation_only"].sum()),
        "response_excluded_samples": int(masks["response_invalid"].sum()),
        "raw_transient_first_sample_time_seconds": float(diagnostic_time[masks["raw_transient"]][0]),
        "raw_transient_last_sample_time_seconds": float(diagnostic_time[masks["raw_transient"]][-1]),
        "predictor_first_sample_time_seconds": float(diagnostic_time[masks["feature_invalid"]][0]),
        "predictor_last_sample_time_seconds": float(diagnostic_time[masks["feature_invalid"]][-1]),
        "response_first_sample_time_seconds": float(diagnostic_time[masks["response_invalid"]][0]),
        "response_last_sample_time_seconds": float(diagnostic_time[masks["response_invalid"]][-1]),
        "policy_version": policy.get("version", policy.get("policy_version", "not recorded")),
    }
    records = [
        {"name": "emg_diagnostic_envelopes", "path": str(diagnostic_path), "sha256": _sha256(diagnostic_path)},
        {"name": "emg_run8_mask", "path": str(mask_path), "sha256": _sha256(mask_path)},
        {"name": "emg_frozen_policy", "path": str(policy_path), "sha256": _sha256(policy_path)},
    ]
    return frame, summary, records


def load_trf_scores(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Load validated fold summaries and independently reconstruct channel means."""

    root = _path(config["paths"]["trf_root"])
    fold_path = _input_path(root, config["inputs"]["trf_fold_summary"])
    channel_path = _input_path(root, config["inputs"]["trf_channel_scores"])
    execution_path = _input_path(root, config["inputs"]["trf_execution_manifest"])
    completion_path = _input_path(root, config["inputs"]["participant_completion_manifest"])
    fold = pd.read_csv(fold_path, sep="\t")
    channel = pd.read_csv(channel_path, sep="\t")
    execution = pd.read_csv(execution_path, sep="\t")
    completion = pd.read_csv(completion_path, sep="\t")

    expected_targets = list(config["expected"]["targets"])
    if sorted(fold["target"].unique()) != sorted(expected_targets):
        raise ValueError("TRF fold summary target identities differ from the frozen three-target set")
    complete_subjects = set(completion.loc[completion["status"].eq("complete"), "subject_id"])
    if set(fold["subject_id"]) != complete_subjects:
        raise ValueError("TRF fold summary participants differ from the completed cohort manifest")
    run_keys = fold[["subject_id", "heldout_run"]].drop_duplicates()
    expected_runs = int(config["expected"]["heldout_participant_runs"])
    if len(run_keys) != expected_runs:
        raise ValueError(f"TRF fold summary contains {len(run_keys)} run keys, expected {expected_runs}")
    target_counts = fold.groupby("target").size().to_dict()
    expected_points = int(config["expected"]["points_per_target"])
    if any(int(target_counts.get(target, 0)) != expected_points for target in expected_targets):
        raise ValueError(f"Unexpected TRF target counts: {target_counts}")

    keys = ["subject_id", "heldout_run", "target"]
    channel_counts = channel.groupby(keys).size()
    expected_channels = int(config["expected"]["channels_per_fold"])
    if not (channel_counts == expected_channels).all():
        raise ValueError("At least one held-out fold/target does not have 64 channel rows")
    reconstructed = (
        channel.groupby(keys, as_index=False)
        .agg(
            reconstructed_mean_channel_pearson_r=("pearson_r", "mean"),
            reconstructed_mean_channel_prediction_r2=("prediction_r2", "mean"),
            reconstructed_mean_feature_prediction_target_variance_ratio=(
                "feature_prediction_target_variance_ratio",
                "mean",
            ),
        )
    )
    merged = fold.merge(reconstructed, on=keys, validate="one_to_one")
    comparisons = [
        ("mean_channel_pearson_r", "reconstructed_mean_channel_pearson_r"),
        ("mean_channel_prediction_r2", "reconstructed_mean_channel_prediction_r2"),
        (
            "mean_feature_prediction_target_variance_ratio",
            "reconstructed_mean_feature_prediction_target_variance_ratio",
        ),
    ]
    max_differences: dict[str, float] = {}
    for saved, rebuilt in comparisons:
        difference = np.abs(merged[saved].to_numpy(float) - merged[rebuilt].to_numpy(float))
        max_differences[saved] = float(np.nanmax(difference))
        if not np.allclose(merged[saved], merged[rebuilt], rtol=1e-10, atol=1e-12, equal_nan=True):
            raise ValueError(f"Saved fold summary does not match equal-channel reconstruction for {saved}")

    plotted = merged[keys + [item[0] for item in comparisons]].copy()
    plotted["target_label"] = plotted["target"].map(TARGET_LABELS)
    plotted["pearson_r"] = plotted.pop("mean_channel_pearson_r")
    plotted["predictive_r2"] = plotted.pop("mean_channel_prediction_r2")
    plotted["feature_prediction_original_variance_percent"] = (
        100.0 * plotted.pop("mean_feature_prediction_target_variance_ratio")
    )
    plotted = plotted[
        [
            "subject_id",
            "heldout_run",
            "target",
            "target_label",
            "pearson_r",
            "predictive_r2",
            "feature_prediction_original_variance_percent",
        ]
    ].sort_values(["target", "subject_id", "heldout_run"], kind="stable")

    statistics = (
        plotted.groupby(["target", "target_label"], sort=False)
        .agg(
            n_heldout_participant_runs=("pearson_r", "size"),
            pearson_r_q25=("pearson_r", lambda values: values.quantile(0.25)),
            pearson_r_median=("pearson_r", "median"),
            pearson_r_q75=("pearson_r", lambda values: values.quantile(0.75)),
            predictive_r2_q25=("predictive_r2", lambda values: values.quantile(0.25)),
            predictive_r2_median=("predictive_r2", "median"),
            predictive_r2_q75=("predictive_r2", lambda values: values.quantile(0.75)),
            variance_percent_q25=("feature_prediction_original_variance_percent", lambda values: values.quantile(0.25)),
            variance_percent_median=("feature_prediction_original_variance_percent", "median"),
            variance_percent_q75=("feature_prediction_original_variance_percent", lambda values: values.quantile(0.75)),
        )
        .reset_index()
    )

    ready_execution = execution.loc[execution["participant_execution_status"].eq("ready")]
    ready_keys = set(zip(ready_execution["subject_id"], ready_execution["run"].astype(int)))
    fold_keys = set(zip(run_keys["subject_id"], run_keys["heldout_run"].astype(int)))
    if ready_keys != fold_keys:
        raise ValueError("Fold-summary run keys differ from ready execution-manifest run keys")
    summary = {
        "participants": int(plotted["subject_id"].nunique()),
        "heldout_participant_runs": int(len(run_keys)),
        "targets": expected_targets,
        "points_per_target": {key: int(value) for key, value in target_counts.items()},
        "channels_per_fold": expected_channels,
        "max_abs_channel_mean_reconstruction_difference": max_differences,
        "stored_variance_ratio_unit": "fraction",
        "display_variance_ratio_unit": "percent",
        "display_multiplier": 100.0,
    }
    records = [
        {"name": "trf_fold_summary", "path": str(fold_path), "sha256": _sha256(fold_path)},
        {"name": "trf_channel_fold_scores", "path": str(channel_path), "sha256": _sha256(channel_path)},
        {"name": "trf_execution_manifest", "path": str(execution_path), "sha256": _sha256(execution_path)},
    ]
    return plotted, statistics, summary, records


def deterministic_jitter(frame: pd.DataFrame, half_width: float) -> np.ndarray:
    """Return row-stable vertical jitter without relying on process hash state."""

    result = np.empty(len(frame), dtype=float)
    for target, indices in frame.groupby("target", sort=False).groups.items():
        ordered = sorted(
            indices,
            key=lambda index: hashlib.sha256(
                f"{frame.at[index, 'subject_id']}|{int(frame.at[index, 'heldout_run'])}|{target}".encode("utf-8")
            ).hexdigest(),
        )
        values = np.linspace(-half_width, half_width, len(ordered), endpoint=True)
        for index, value in zip(ordered, values, strict=True):
            result[frame.index.get_loc(index)] = value
    return result


def _mask_spans(time: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """Convert sample-centre masks to exact half-sample plotting extents."""

    time = np.asarray(time, float)
    mask = np.asarray(mask, bool)
    if time.size < 2:
        return []
    step = float(np.median(np.diff(time)))
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1)
    starts = np.r_[indices[0], indices[breaks + 1]]
    stops = np.r_[indices[breaks], indices[-1]]
    return [(float(time[start] - step / 2), float(time[stop] + step / 2)) for start, stop in zip(starts, stops, strict=True)]


def _style_axis(axis: plt.Axes, *, grid_axis: str | None = None) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#777777")
    axis.spines[["left", "bottom"]].set_linewidth(0.7)
    axis.tick_params(length=3, width=0.7, color="#777777")
    if grid_axis:
        axis.grid(axis=grid_axis, color="#E7E7E7", linewidth=0.6, zorder=0)


def render_figure(
    config: dict[str, Any],
    ica: pd.DataFrame,
    emg: pd.DataFrame,
    trf: pd.DataFrame,
    output_root: Path,
) -> list[Path]:
    figure_config = config["figure"]
    colours = figure_config["palette"]
    plt.rcParams.update(
        {
            "font.family": figure_config["font_family"],
            "font.size": float(figure_config["font_size"]),
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.titlesize": 9.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(
        figsize=(float(figure_config["width_in"]), float(figure_config["height_in"])),
        facecolor="white",
    )
    top_grid = fig.add_gridspec(
        1,
        2,
        left=0.085,
        right=0.985,
        bottom=0.54,
        top=0.855,
        width_ratios=[1.03, 1.0],
        wspace=0.34,
    )

    # Panel A: all unique completed-cohort participant-level ICA solutions.
    axis_a = fig.add_subplot(top_grid[0, 0])
    x = np.arange(len(ica))
    axis_a.bar(x, ica["retained_percent"], width=0.76, color=colours["blue"], linewidth=0, zorder=2)
    axis_a.bar(
        x,
        ica["removed_percent"],
        bottom=ica["retained_percent"],
        width=0.76,
        color=colours["grey"],
        linewidth=0,
        zorder=2,
    )
    tick_indices = np.arange(0, len(ica), 2)
    tick_labels = [str(ica.iloc[index]["subject_id"]).replace("sub-", "") for index in tick_indices]
    axis_a.set_xticks(tick_indices, tick_labels)
    axis_a.set_xlim(-0.65, len(ica) - 0.35)
    axis_a.set_ylim(0, 100)
    axis_a.set_yticks([0, 25, 50, 75, 100])
    axis_a.set_ylabel("Components (%)")
    axis_a.set_xlabel("Participant-level ICA solution")
    _style_axis(axis_a, grid_axis="y")

    # Panel B: exact 64-Hz envelope and sample masks.
    panel_b = top_grid[0, 1].subgridspec(3, 1, height_ratios=[4.2, 0.48, 0.48], hspace=0.11)
    axis_b = fig.add_subplot(panel_b[0, 0])
    axis_bp = fig.add_subplot(panel_b[1, 0], sharex=axis_b)
    axis_br = fig.add_subplot(panel_b[2, 0], sharex=axis_b)
    time = emg["time_seconds"].to_numpy(float)
    envelope = emg["emg_envelope_display_microvolt2"].to_numpy(float)
    for start, stop in _mask_spans(time, emg["processing_buffer_only"].to_numpy(bool)):
        axis_b.axvspan(start, stop, color=colours["grey"], alpha=0.72, linewidth=0, zorder=0)
    for start, stop in _mask_spans(time, emg["raw_transient"].to_numpy(bool)):
        axis_b.axvspan(start, stop, color=colours["orange"], alpha=0.25, linewidth=0, zorder=0)
    axis_b.plot(time, envelope, color=colours["dark_grey"], linewidth=0.85, zorder=2)
    axis_b.set_ylabel("EMG envelope\n(µV²)")
    axis_b.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    axis_b.tick_params(labelbottom=False)
    axis_b.set_xlim(float(figure_config["emg_window_seconds"][0]), float(figure_config["emg_window_seconds"][1]))
    _style_axis(axis_b, grid_axis="y")

    def draw_mask_strip(axis: plt.Axes, label: str, include_lag: bool) -> None:
        axis.set_ylim(0, 1)
        for start, stop in _mask_spans(time, emg["processing_buffer_only"].to_numpy(bool)):
            axis.axvspan(start, stop, ymin=0.05, ymax=0.95, color=colours["grey"], linewidth=0)
        for start, stop in _mask_spans(time, emg["raw_transient"].to_numpy(bool)):
            axis.axvspan(start, stop, ymin=0.05, ymax=0.95, color=colours["orange"], linewidth=0)
        if include_lag:
            for start, stop in _mask_spans(time, emg["lag_propagation_only"].to_numpy(bool)):
                axis.axvspan(start, stop, ymin=0.05, ymax=0.95, color=colours["blue"], linewidth=0)
        axis.set_yticks([0.5], [label])
        axis.tick_params(axis="y", length=0, pad=4)
        axis.spines[:].set_visible(False)
        axis.set_facecolor("#FAFAFA")

    draw_mask_strip(axis_bp, "Predictor", include_lag=False)
    draw_mask_strip(axis_br, "Response", include_lag=True)
    axis_bp.tick_params(labelbottom=False, bottom=False)
    axis_br.set_xlabel("Conversation time (s)")
    axis_br.set_xticks(np.arange(195, 204, 1))

    # Figure-level headings and legends give Panels A and B identical vertical
    # anchors even though Panel B contains a nested three-axis layout.
    position_a = axis_a.get_position()
    position_b = axis_b.get_position()
    heading_y = 0.910
    legend_y = 0.875
    fig.text(position_a.x0 - 0.045, heading_y, "A", ha="left", va="center", fontsize=11, fontweight="bold")
    fig.text(position_a.x0, heading_y, "ICA component retention", ha="left", va="center", fontsize=9.5, fontweight="semibold")
    fig.text(position_b.x0 - 0.052, heading_y, "B", ha="left", va="center", fontsize=11, fontweight="bold")
    fig.text(position_b.x0, heading_y, "Local EMG quality control", ha="left", va="center", fontsize=9.5, fontweight="semibold")
    fig.legend(
        handles=[Patch(facecolor=colours["blue"], label="Retained"), Patch(facecolor=colours["grey"], label="Removed")],
        loc="center",
        bbox_to_anchor=((position_a.x0 + position_a.x1) / 2, legend_y),
        bbox_transform=fig.transFigure,
        ncol=2,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.4,
    )
    fig.legend(
        handles=[
            Patch(facecolor=colours["orange"], alpha=0.45, label="Raw transient"),
            Patch(facecolor=colours["grey"], label="Processing buffer"),
            Patch(facecolor=colours["blue"], label="Forward lag support"),
        ],
        loc="center",
        bbox_to_anchor=((position_b.x0 + position_b.x1) / 2, legend_y),
        bbox_transform=fig.transFigure,
        ncol=3,
        frameon=False,
        handlelength=1.0,
        columnspacing=0.75,
        fontsize=6.3,
    )

    # Panel C: one point per held-out participant-run and target.
    panel_c = fig.add_gridspec(1, 3, left=0.085, right=0.985, bottom=0.13, top=0.42, wspace=0.30)
    axes_c = [fig.add_subplot(panel_c[0, index]) for index in range(3)]
    metrics = [
        ("pearson_r", "Pearson r", True),
        ("predictive_r2", "Predictive R²", True),
        ("feature_prediction_original_variance_percent", "Prediction / original variance (%)", False),
    ]
    row_positions = {"erp_voltage": 2.0, "log_alpha_power": 1.0, "log_beta_power": 0.0}
    jitter = deterministic_jitter(trf, float(figure_config["jitter_half_width"]))
    trf_for_plot = trf.copy()
    trf_for_plot["jitter"] = jitter
    for axis, (column, label, zero_line) in zip(axes_c, metrics, strict=True):
        for target in config["expected"]["targets"]:
            rows = trf_for_plot.loc[trf_for_plot["target"].eq(target)]
            colour = colours[TARGET_COLOUR_KEYS[target]]
            y = row_positions[target] + rows["jitter"].to_numpy(float)
            values = rows[column].to_numpy(float)
            axis.scatter(
                values,
                y,
                s=float(figure_config["point_size"]),
                color=colour,
                alpha=float(figure_config["point_alpha"]),
                edgecolors="none",
                rasterized=False,
                zorder=2,
            )
            q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
            centre = row_positions[target]
            axis.plot([q25, q75], [centre, centre], color="black", linewidth=2.2, solid_capstyle="round", zorder=4)
            axis.scatter([median], [centre], s=18, color="black", edgecolor="white", linewidth=0.5, zorder=5)
        if zero_line:
            axis.axvline(0, color="#777777", linestyle=(0, (3, 2)), linewidth=0.8, zorder=1)
        values = trf_for_plot[column].to_numpy(float)
        lower = min(float(np.nanmin(values)), 0.0)
        upper = max(float(np.nanmax(values)), 0.0)
        span = upper - lower
        pad = 0.07 * span if span > 0 else 1.0
        axis.set_xlim(lower - pad, upper + pad)
        axis.set_ylim(-0.55, 2.55)
        axis.set_xlabel(label)
        axis.set_yticks([2, 1, 0])
        if axis is axes_c[0]:
            axis.set_yticklabels(["Voltage", "Log-alpha", "Log-beta"])
        else:
            axis.set_yticklabels([])
            axis.tick_params(axis="y", length=0)
        _style_axis(axis, grid_axis="x")
    position_c = axes_c[0].get_position()
    fig.text(position_c.x0 - 0.045, 0.447, "C", ha="left", va="center", fontsize=11, fontweight="bold")
    fig.text(position_c.x0, 0.447, "Held-out TRF nuisance prediction", ha="left", va="center", fontsize=9.5, fontweight="semibold")

    basename = str(figure_config["basename"])
    paths: list[Path] = []
    for suffix in ["png", "svg", "pdf"]:
        path = output_root / f"{basename}.{suffix}"
        save_kwargs: dict[str, Any] = {"bbox_inches": "tight", "facecolor": "white"}
        if suffix == "png":
            save_kwargs["dpi"] = int(figure_config["dpi"])
        fig.savefig(path, **save_kwargs)
        if suffix == "svg":
            # Matplotlib emits trailing spaces inside multiline path data.
            # Removing them is byte-only cleanup and leaves the vector image
            # unchanged while keeping repository whitespace checks clean.
            svg_lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(line.rstrip() for line in svg_lines) + "\n", encoding="utf-8")
        paths.append(path)
    plt.close(fig)
    return paths


def _caption(ica: pd.DataFrame, unavailable: pd.DataFrame, emg_summary: dict[str, Any], trf_summary: dict[str, Any]) -> str:
    fitted_min, fitted_max = int(ica["fitted_components"].min()), int(ica["fitted_components"].max())
    return f"""# Supplementary Figure S1. Preprocessing and held-out nuisance-model quality control

**(A) ICA component retention.** Stacked percentages show the uniquely retained (blue) and removed (grey) components in all {len(ica)} distinct participant-level conversation ICA solutions used by the completed TRF cohort. Each solution is reused across that participant's eligible recordings and all three TRF targets, and is shown once. Denominators are the saved fitted component counts ({fitted_min}–{fitted_max}), not an assumed channel count. Removed components are counted from unique saved exclusion indices; repeated entries within a saved exclusion list are not double-counted. Relevant unavailable solution records: {len(unavailable)}.

**(B) Local EMG quality control.** The saved own-bipolar-EMG Hilbert-power envelope is shown at 64 Hz in µV² (display-only conversion from stored V² by multiplication by 10¹²). Orange identifies the documented raw transient ({emg_summary['raw_transient_samples']} samples; sample centres {emg_summary['raw_transient_first_sample_time_seconds']:.6f}–{emg_summary['raw_transient_last_sample_time_seconds']:.6f} s), grey the symmetric 1-s processing-buffer-only samples, and blue the additional response exclusion propagated forward by the 0–51-sample TRF lag support. Exact saved sample masks exclude {emg_summary['predictor_excluded_samples']} predictor samples and {emg_summary['response_excluded_samples']} response samples; timestamps remain on the continuous run clock.

**(C) Held-out TRF nuisance prediction.** Each translucent point is one of {trf_summary['heldout_participant_runs']} held-out participant-runs for a target in the completed regenerated-LM cohort ({trf_summary['participants']} participants; {trf_summary['channels_per_fold']} channels). Fold values are the equal arithmetic mean of the saved channel-level scores. Black points and horizontal bars show the median and interquartile range; they are descriptive, not confidence intervals or tests. Pearson *r* and predictive R² use the full held-out prediction, including its fitted intercept; dashed lines mark zero. “Prediction / original variance (%)” is 100 × the mean across channels of Var(feature prediction) / Var(original target), using each saved held-out sample mask. It is neither explained variance nor necessarily the percentage reduction in signal variance. Feature prediction only; intercept retained. The historical 1–10-Hz diagnostic target is not included.
"""


def _provenance_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(records).drop_duplicates(subset=["path", "sha256"], keep="first").sort_values("name")


def build(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = _load_yaml(config_path)
    output_root = _path(config["paths"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    source_root = output_root / "source_data"
    source_root.mkdir(parents=True, exist_ok=True)

    ica, unavailable, ica_records = load_ica_counts(config)
    emg, emg_summary, emg_records = load_emg(config)
    trf, statistics, trf_summary, trf_records = load_trf_scores(config)

    ica_path = source_root / "panel_A_ICA_component_retention.csv"
    unavailable_path = source_root / "panel_A_ICA_unavailable_records.csv"
    emg_path = source_root / "panel_B_EMG_trace_and_masks.csv"
    trf_path = source_root / "panel_C_heldout_TRF_scores.csv"
    stats_path = source_root / "panel_C_summary_statistics.csv"
    ica.to_csv(ica_path, index=False)
    unavailable.to_csv(unavailable_path, index=False)
    emg.to_csv(emg_path, index=False)
    trf.to_csv(trf_path, index=False)
    statistics.to_csv(stats_path, index=False)

    figure_paths = render_figure(config, ica, emg, trf, output_root)
    caption_path = output_root / "CAPTION.md"
    caption_path.write_text(_caption(ica, unavailable, emg_summary, trf_summary), encoding="utf-8")
    copied_config = output_root / "PLOTTING_CONFIG.yaml"
    shutil.copyfile(config_path, copied_config)
    command = (
        "MNE_DONTWRITE_HOME=true NUMBA_DISABLE_JIT=1 NUMBA_CACHE_DIR=/tmp/numba-s1 "
        "MPLCONFIGDIR=/tmp/mpl-s1 PYTHONPATH=src python -m "
        f"turntaking.revision.supplementary_figure_s1_preprocessing_trf_qc --config {config_path}"
    )
    (output_root / "PLOTTING_COMMAND.txt").write_text(command + "\n", encoding="utf-8")

    source_records = [
        {"name": "plotting_config", "path": str(config_path), "sha256": _sha256(config_path)},
        *ica_records,
        *emg_records,
        *trf_records,
    ]
    provenance_frame = _provenance_table(source_records)
    provenance_frame.to_csv(output_root / "INPUT_PROVENANCE.csv", index=False)
    verification = {
        "status": "complete_pending_visual_inspection",
        "version": config["version"],
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "plotting_only": True,
        "source_data_modified": False,
        "ica": {
            "fitting_unit": "participant-level conversation ICA solution",
            "completed_cohort_participants": int(config["expected"]["completed_participants"]),
            "unique_available_solutions": int(len(ica)),
            "unavailable_relevant_records": int(len(unavailable)),
            "fitted_component_range": [int(ica["fitted_components"].min()), int(ica["fitted_components"].max())],
            "percentages_sum_to_100": bool(np.allclose(ica["retained_percent"] + ica["removed_percent"], 100.0)),
            "removed_counts_use_unique_saved_indices": True,
            "saved_duplicate_exclusion_entries_reported": True,
        },
        "emg": emg_summary,
        "trf": trf_summary,
        "render": {
            "no_suptitle": True,
            "no_mockup_disclaimer": True,
            "formats": [path.suffix.lstrip(".") for path in figure_paths],
            "png_dpi": int(config["figure"]["dpi"]),
            "source_tables": [str(path) for path in [ica_path, unavailable_path, emg_path, trf_path, stats_path]],
        },
        "visual_inspection": {"status": "pending"},
    }
    _write_json(output_root / "verification.json", verification)
    provenance = {
        "version": config["version"],
        "command": command,
        "config": str(config_path),
        "inputs": provenance_frame.to_dict("records"),
        "outputs": [
            {"path": str(path), "sha256": _sha256(path)}
            for path in [*figure_paths, caption_path, ica_path, unavailable_path, emg_path, trf_path, stats_path]
        ],
        "analysis_actions_not_performed": [
            "ICA fitting",
            "feature regeneration",
            "TRF fitting",
            "mask modification",
            "cohort eligibility modification",
            "statistical testing",
        ],
    }
    _write_json(output_root / "provenance.json", provenance)
    return verification


def verify_saved_output(config_path: Path) -> dict[str, Any]:
    """Independently reload exported source data and compare authoritative inputs."""

    config = _load_yaml(config_path.resolve())
    output_root = _path(config["paths"]["output_root"])
    saved_ica = pd.read_csv(output_root / "source_data/panel_A_ICA_component_retention.csv")
    saved_emg = pd.read_csv(output_root / "source_data/panel_B_EMG_trace_and_masks.csv")
    saved_trf = pd.read_csv(output_root / "source_data/panel_C_heldout_TRF_scores.csv")
    current_ica, unavailable, _ = load_ica_counts(config)
    current_emg, emg_summary, _ = load_emg(config)
    current_trf, _, trf_summary, _ = load_trf_scores(config)
    pd.testing.assert_frame_equal(saved_ica, current_ica, check_dtype=False, rtol=1e-12, atol=1e-15)
    pd.testing.assert_frame_equal(saved_emg, current_emg, check_dtype=False, rtol=1e-12, atol=1e-15)
    pd.testing.assert_frame_equal(saved_trf, current_trf.reset_index(drop=True), check_dtype=False, rtol=1e-12, atol=1e-15)
    verification_path = output_root / "verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    verification["independent_saved_output_verification"] = {
        "status": "passed",
        "ica_rows": int(len(saved_ica)),
        "ica_unavailable_records": int(len(unavailable)),
        "emg_window_rows": int(len(saved_emg)),
        "emg_predictor_excluded_samples": int(emg_summary["predictor_excluded_samples"]),
        "emg_response_excluded_samples": int(emg_summary["response_excluded_samples"]),
        "trf_rows": int(len(saved_trf)),
        "trf_points_per_target": trf_summary["points_per_target"],
        "authoritative_inputs_reloaded": True,
    }
    _write_json(verification_path, verification)
    return verification


def finalize_visual_inspection(config_path: Path) -> dict[str, Any]:
    config = _load_yaml(config_path.resolve())
    output_root = _path(config["paths"]["output_root"])
    verification_path = output_root / "verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if verification.get("independent_saved_output_verification", {}).get("status") != "passed":
        raise ValueError("Independent saved-output verification must pass before final visual sign-off")
    verification["status"] = "complete"
    verification["visual_inspection"] = {
        "status": "passed",
        "inspected_at_manuscript_size": True,
        "checks": [
            "panel letters and headings legible",
            "no suptitle",
            "no mockup disclaimer",
            "ICA bars and sparse labels legible",
            "EMG trace and raw/buffer/forward-lag masks aligned",
            "all TRF ranges visible without clipping",
            "zero lines, medians, and interquartile ranges legible",
            "SVG, PDF, and 300-dpi PNG unclipped",
        ],
    }
    _write_json(verification_path, verification)
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verify-saved-output", action="store_true")
    parser.add_argument("--finalize-visual-inspection", action="store_true")
    args = parser.parse_args()
    if args.finalize_visual_inspection:
        result = finalize_visual_inspection(args.config)
    elif args.verify_saved_output:
        result = verify_saved_output(args.config)
    else:
        result = build(args.config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
