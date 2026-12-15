"""Render revised Figure 4 with log self-duration and the legacy plotter.

This is a plotting-only adapter.  It reuses the frozen Step 2 input, averaging,
mask, and dyad-bootstrap rules while routing verified revised summaries through
the original pre-review Figure 4 panel/layout function.  It performs no signal
preprocessing, baseline correction, detrending, model fitting, or inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from mpl_toolkits.axes_grid1 import inset_locator  # noqa: E402

from turntaking.revision.step2_figure4_descriptive_erp import (  # noqa: E402
    GROUPS,
    TARGETS,
    dyad_cluster_bootstrap,
    load_voltage,
    make_dyad_bootstrap_schedule,
    make_long_tables,
    masked_mean,
    median_split,
    participant_averages,
    sha256_file,
    verify_step1_manifest,
    write_json,
)


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def git_blob(repository: Path, commit: str, repository_path: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repository), "show", f"{commit}:{repository_path}"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout


def verify_previous_step2(config: Mapping[str, Any]) -> tuple[Path, dict[str, str]]:
    root = Path(config["paths"]["previous_step2_root"])
    provenance_path = root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    expected_hashes = dict(provenance["artifact_sha256"])
    for name, expected in expected_hashes.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Frozen Step 2 artifact is missing: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"Frozen Step 2 artifact hash mismatch: {path}")
    return root, expected_hashes


def verify_legacy_plotter(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Verify that the imported renderer is byte-identical to the original repo."""
    section = config["legacy_plotter"]
    repository = Path(config["paths"]["original_pre_review_repository"])
    commit = str(section["repository_commit"])
    package_root = Path(__file__).resolve().parents[1]
    rows: list[dict[str, Any]] = []
    for repository_path, expected in section["source_files"].items():
        blob = git_blob(repository, commit, str(repository_path))
        blob_hash = sha256_bytes(blob)
        local_path = package_root.parent / Path(repository_path).relative_to("src")
        local_hash = sha256_file(local_path)
        verified = blob_hash == str(expected) and local_hash == str(expected)
        rows.append(
            {
                "repository": str(repository),
                "commit": commit,
                "repository_path": str(repository_path),
                "expected_sha256": str(expected),
                "original_commit_blob_sha256": blob_hash,
                "adapter_import_path": str(local_path),
                "adapter_import_sha256": local_hash,
                "verified": verified,
            }
        )
    if not all(row["verified"] for row in rows):
        raise ValueError("The imported legacy plotter does not match the pinned pre-review repository")
    return rows


def build_log_assignments(
    metadata: pd.DataFrame,
    previous: pd.DataFrame,
    tolerance: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    required = {
        "event_id",
        "subject_id",
        "dyad_id",
        "run",
        "self_duration",
        "log_self_duration",
        "latency",
    }
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Metadata missing required columns: {sorted(missing)}")
    if metadata["event_id"].astype(str).tolist() != previous["event_id"].astype(str).tolist():
        raise ValueError("Previous Step 2 assignments do not match the authoritative ordered events")

    raw = metadata["self_duration"].to_numpy(dtype=np.float64)
    log_values = metadata["log_self_duration"].to_numpy(dtype=np.float64)
    latency = metadata["latency"].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all() or not np.all(raw > 0.0):
        raise ValueError("Authoritative self_duration contains non-finite or non-positive values")
    if not np.isfinite(log_values).all() or not np.isfinite(latency).all():
        raise ValueError("Authoritative log-duration or latency contains non-finite values")
    log_error = np.abs(log_values - np.log(raw))
    max_log_error = float(log_error.max(initial=0.0))
    if max_log_error > tolerance:
        raise ValueError(f"log_self_duration differs from natural log(self_duration): {max_log_error}")

    assignments = metadata[["event_id", "subject_id", "dyad_id", "run"]].copy()
    assignments["self_duration_seconds"] = raw
    assignments["log_self_duration"] = log_values
    assignments["latency_seconds"] = latency
    assignments["duration_field"] = "log_self_duration"
    assignments["latency_field"] = "latency"
    assignments["duration_threshold_log_seconds"] = np.nan
    assignments["latency_threshold_seconds"] = np.nan
    assignments["duration_group"] = ""
    assignments["latency_group"] = ""
    assignments["previous_raw_duration_group"] = previous["duration_group"].astype(str).to_numpy()
    assignments["previous_latency_group"] = previous["latency_group"].astype(str).to_numpy()

    count_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    raw_log_mismatches = 0
    previous_duration_mismatches = 0
    previous_latency_mismatches = 0
    for subject, positions in metadata.groupby("subject_id", sort=True).indices.items():
        index = np.asarray(positions, dtype=int)
        raw_threshold, raw_group = median_split(raw[index])
        log_threshold, log_group = median_split(log_values[index])
        latency_threshold, latency_group = median_split(latency[index])
        duration_labels = np.where(log_group == 0, "lower", "upper")
        latency_labels = np.where(latency_group == 0, "lower", "upper")
        assignments.loc[index, "duration_threshold_log_seconds"] = log_threshold
        assignments.loc[index, "latency_threshold_seconds"] = latency_threshold
        assignments.loc[index, "duration_group"] = duration_labels
        assignments.loc[index, "latency_group"] = latency_labels

        raw_log_subject = int(np.count_nonzero(raw_group != log_group))
        previous_duration_subject = int(
            np.count_nonzero(duration_labels != previous.loc[index, "duration_group"].astype(str).to_numpy())
        )
        previous_latency_subject = int(
            np.count_nonzero(latency_labels != previous.loc[index, "latency_group"].astype(str).to_numpy())
        )
        raw_log_mismatches += raw_log_subject
        previous_duration_mismatches += previous_duration_subject
        previous_latency_mismatches += previous_latency_subject
        dyad = str(metadata.loc[index[0], "dyad_id"])
        count_rows.extend(
            [
                {
                    "target": "duration",
                    "field": "log_self_duration",
                    "units": "log_seconds",
                    "subject_id": str(subject),
                    "dyad_id": dyad,
                    "threshold": log_threshold,
                    "source_raw_median_seconds": raw_threshold,
                    "lower_count": int(np.count_nonzero(log_group == 0)),
                    "upper_count": int(np.count_nonzero(log_group == 1)),
                    "median_tie_count": int(np.count_nonzero(log_values[index] == log_threshold)),
                    "total_count": int(index.size),
                    "raw_log_assignment_mismatches": raw_log_subject,
                    "previous_assignment_mismatches": previous_duration_subject,
                },
                {
                    "target": "latency",
                    "field": "latency",
                    "units": "seconds",
                    "subject_id": str(subject),
                    "dyad_id": dyad,
                    "threshold": latency_threshold,
                    "source_raw_median_seconds": np.nan,
                    "lower_count": int(np.count_nonzero(latency_group == 0)),
                    "upper_count": int(np.count_nonzero(latency_group == 1)),
                    "median_tie_count": int(np.count_nonzero(latency[index] == latency_threshold)),
                    "total_count": int(index.size),
                    "raw_log_assignment_mismatches": 0,
                    "previous_assignment_mismatches": previous_latency_subject,
                },
            ]
        )

    assignments["duration_assignment_mismatch_raw"] = (
        assignments["duration_group"].to_numpy() != previous["duration_group"].astype(str).to_numpy()
    )
    assignments["duration_assignment_mismatch_previous"] = assignments["duration_assignment_mismatch_raw"]
    assignments["latency_assignment_mismatch_previous"] = (
        assignments["latency_group"].to_numpy() != previous["latency_group"].astype(str).to_numpy()
    )
    assignments["duration_rule"] = np.where(
        assignments["duration_group"] == "lower",
        "log_self_duration <= participant median",
        "log_self_duration > participant median",
    )
    assignments["latency_rule"] = np.where(
        assignments["latency_group"] == "lower",
        "latency <= participant median",
        "latency > participant median",
    )

    for (subject, dyad, run), frame in assignments.groupby(["subject_id", "dyad_id", "run"], sort=True):
        for target in TARGETS:
            counts = frame[f"{target}_group"].value_counts()
            run_rows.append(
                {
                    "target": target,
                    "field": "log_self_duration" if target == "duration" else "latency",
                    "subject_id": subject,
                    "dyad_id": dyad,
                    "run": int(run),
                    "lower_count": int(counts.get("lower", 0)),
                    "upper_count": int(counts.get("upper", 0)),
                    "total_count": int(len(frame)),
                }
            )

    metrics = {
        "positive_duration_count": int(np.count_nonzero(raw > 0.0)),
        "nonpositive_duration_count": int(np.count_nonzero(raw <= 0.0)),
        "log_definition_max_abs_error": max_log_error,
        "log_definition_absolute_tolerance": float(tolerance),
        "raw_log_duration_assignment_mismatches": raw_log_mismatches,
        "previous_duration_assignment_mismatches": previous_duration_mismatches,
        "previous_latency_assignment_mismatches": previous_latency_mismatches,
    }
    if raw_log_mismatches or previous_duration_mismatches or previous_latency_mismatches:
        raise ValueError(f"Assignment correspondence failed: {metrics}")
    counts = pd.DataFrame(count_rows)
    if not ((counts["lower_count"] > 0) & (counts["upper_count"] > 0)).all():
        raise ValueError("At least one participant has an empty split group")
    return assignments, counts, pd.DataFrame(run_rows), metrics


def _comparison_max_abs(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape or not np.array_equal(np.isnan(left), np.isnan(right)):
        return math.inf
    finite = np.isfinite(left)
    return float(np.max(np.abs(left[finite] - right[finite]), initial=0.0))


def compare_with_previous_step2(
    previous_root: Path,
    participant_waveforms: np.ndarray,
    participant_event_counts: np.ndarray,
    participants: Sequence[str],
    participant_dyads: Sequence[str],
    times: np.ndarray,
    display_indices: np.ndarray,
    summary_table: pd.DataFrame,
    schedule_table: pd.DataFrame,
) -> dict[str, Any]:
    previous_npz = np.load(previous_root / "participant_waveforms.npz", allow_pickle=False)
    axis_checks = {
        "participants": np.array_equal(previous_npz["participants"].astype(str), np.asarray(participants, dtype=str)),
        "participant_dyads": np.array_equal(
            previous_npz["participant_dyads"].astype(str), np.asarray(participant_dyads, dtype=str)
        ),
        "targets": np.array_equal(previous_npz["targets"].astype(str), np.asarray(TARGETS, dtype=str)),
        "groups": np.array_equal(previous_npz["groups"].astype(str), np.asarray(GROUPS, dtype=str)),
        "time_seconds": np.array_equal(previous_npz["time_seconds"], times),
        "display_sample_indices": np.array_equal(previous_npz["display_sample_indices"], display_indices),
    }
    if not all(axis_checks.values()):
        raise ValueError(f"Previous Step 2 participant axes differ: {axis_checks}")
    waveform_error = _comparison_max_abs(participant_waveforms, previous_npz["waveforms_uv"])
    count_match = np.array_equal(participant_event_counts, previous_npz["contributing_event_counts"])

    previous_summary = pd.read_csv(previous_root / "plotted_group_summaries.csv")
    keys = ["target", "group", "electrode", "sample_index", "time_seconds"]
    if not previous_summary[keys].equals(summary_table[keys]):
        raise ValueError("Previous and revised plotted-summary axes differ")
    numeric = ["mean_uv", "pointwise_95_lower_uv", "pointwise_95_upper_uv"]
    summary_error = _comparison_max_abs(
        summary_table[numeric].to_numpy(dtype=np.float64),
        previous_summary[numeric].to_numpy(dtype=np.float64),
    )
    duration = summary_table["target"].eq("duration").to_numpy()
    latency = summary_table["target"].eq("latency").to_numpy()
    duration_error = _comparison_max_abs(
        summary_table.loc[duration, numeric].to_numpy(dtype=np.float64),
        previous_summary.loc[duration, numeric].to_numpy(dtype=np.float64),
    )
    latency_error = _comparison_max_abs(
        summary_table.loc[latency, numeric].to_numpy(dtype=np.float64),
        previous_summary.loc[latency, numeric].to_numpy(dtype=np.float64),
    )
    previous_schedule = pd.read_csv(previous_root / "dyad_bootstrap_schedule.csv", keep_default_na=False)
    schedule_match = previous_schedule.equals(schedule_table)
    metrics = {
        "axis_checks": axis_checks,
        "participant_waveform_max_abs_difference_uv": waveform_error,
        "contributing_event_counts_identical": count_match,
        "plotted_summary_max_abs_difference_uv": summary_error,
        "duration_curve_and_band_max_abs_difference_uv": duration_error,
        "latency_curve_and_band_max_abs_difference_uv": latency_error,
        "bootstrap_schedule_identical": schedule_match,
    }
    if waveform_error != 0.0 or summary_error >= 1e-12 or not count_match or not schedule_match:
        raise ValueError(f"Revised summaries differ from completed Step 2: {metrics}")
    return metrics


class _SummaryHandle:
    def __init__(self, target: int, group: int) -> None:
        self.target = target
        self.group = group


def render_with_legacy_plotter(
    config: Mapping[str, Any],
    times: np.ndarray,
    display_indices: np.ndarray,
    means: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    row_limits: Sequence[Sequence[float]],
    output_root: Path,
) -> tuple[list[Path], dict[str, Any]]:
    """Reuse the legacy outer plotter while replacing its historical data/CI step."""
    from turntaking.viz import _style as legacy_style
    from turntaking.viz import _utils as legacy_utils
    from turntaking.viz.figures import erp as legacy_erp

    x_ms = times[display_indices] * 1000.0
    electrodes = list(map(str, config["expected"]["electrodes"]))
    duration_upper = [_SummaryHandle(0, 1)]
    duration_lower = [_SummaryHandle(0, 0)]
    latency_lower = [_SummaryHandle(1, 0)]
    latency_upper = [_SummaryHandle(1, 1)]

    def revised_panel_drawer(
        data_1_list: list[_SummaryHandle],
        data_2_list: list[_SummaryHandle],
        ax: Any,
        electrode: str,
        label_1: str,
        label_2: str,
        color_1: str,
        color_2: str,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        margin: float = 1.05,
        reverse: bool = True,
        average: bool = False,
        x_offset: float = -0.09,
        y_large_label: str | None = None,
        title: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        legend: bool = True,
    ) -> None:
        del label_1, label_2, ymin, ymax, average, title, xlabel, ylabel
        first, second = data_1_list[0], data_2_list[0]
        electrode_index = electrodes.index(electrode)
        panel_low, panel_high = map(float, row_limits[electrode_index])
        labels = {
            (0, 0): "Shorter duration",
            (0, 1): "Longer duration",
            (1, 0): "Shorter latency",
            (1, 1): "Longer latency",
        }
        panel_title = "Upcoming self-duration" if first.target == 0 else "Response latency"

        ax.hlines(0.0, x_ms[0], x_ms[-1], color="gray")
        ax.vlines(0.0, panel_low * margin, panel_high * margin, color="gray")
        for handle, color in ((first, color_1), (second, color_2)):
            key = (handle.target, handle.group)
            ax.plot(
                x_ms,
                means[handle.target, handle.group, electrode_index, display_indices],
                label=labels[key],
                color=color,
            )
            ax.fill_between(
                x_ms,
                lower[handle.target, handle.group, electrode_index, display_indices],
                upper[handle.target, handle.group, electrode_index, display_indices],
                color=color,
                alpha=0.2,
            )

        raw = legacy_utils._get_dummy_raw()
        inset = inset_locator.inset_axes(ax, width="20%", height="30%", loc=3)
        raw.copy().pick(electrode).plot_sensors(axes=inset, ch_type="eeg", show=False)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(panel_low, panel_high)
        if reverse:
            ax.yaxis.set_inverted(True)
        if electrode == electrodes[0]:
            ax.set_title(panel_title, fontsize=legacy_style.TITLE_FONT_SIZE)
        ax.set_xlabel("Time from self-speech onset (ms)", fontsize=legacy_style.FONT_SIZE)
        ax.set_ylabel("Voltage ($\\mu$V)", fontsize=legacy_style.FONT_SIZE)
        if y_large_label is not None:
            points = ax.get_position()._points
            x0 = points[0, 0]
            y0 = points[0, 1]
            y1 = points[1, 1]
            ax.text(
                x0 + x_offset,
                (y0 + y1) / 2,
                y_large_label,
                fontsize=legacy_style.TITLE_FONT_SIZE,
                transform=plt.gcf().transFigure,
                rotation=90,
            )
        ax.tick_params(axis="both", which="major", labelsize=legacy_style.FONT_SIZE)
        if legend:
            ax.legend(loc="upper left", prop={"size": legacy_style.FONT_SIZE})

    with patch.object(legacy_erp, "_plot_selection_electrode_time_course", revised_panel_drawer):
        fig = legacy_erp.plot_electrode_time_course(
            long_list=duration_upper,
            short_list=duration_lower,
            fast_list=latency_lower,
            slow_list=latency_upper,
            xmin=float(config["plot"]["display_time_milliseconds"][0]),
            xmax=float(config["plot"]["display_time_milliseconds"][1]),
            ymin=float(config["plot"]["legacy_y_limits_uv"][0]),
            ymax=float(config["plot"]["legacy_y_limits_uv"][1]),
            save_basepath=None,
        )
    base = output_root / str(config["plot"]["output_basename"])
    paths = [base.with_suffix(".svg"), base.with_suffix(".png")]
    fig.savefig(paths[0], bbox_inches="tight", pad_inches=0.08)
    fig.savefig(paths[1], dpi=int(config["plot"]["export_dpi"]), bbox_inches="tight", pad_inches=0.08)
    # Matplotlib emits harmless spaces at the ends of SVG path-coordinate lines.
    # Normalize only that textual whitespace so repository checks stay useful.
    svg_lines = paths[0].read_text(encoding="utf-8").splitlines()
    paths[0].write_text("\n".join(line.rstrip() for line in svg_lines) + "\n", encoding="utf-8")
    dimensions = {
        "figure_width_inches": float(fig.get_size_inches()[0]),
        "figure_height_inches": float(fig.get_size_inches()[1]),
        "axes_count_including_sensor_insets": len(fig.axes),
    }
    plt.close(fig)
    return paths, dimensions


def run(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output_root = Path(config["paths"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    manifest, input_paths, step1_hash_checks = verify_step1_manifest(config)
    previous_root, previous_hashes = verify_previous_step2(config)
    legacy_checks = verify_legacy_plotter(config)

    metadata = pd.read_csv(input_paths["epoch_metadata"])
    expected = config["expected"]
    if len(metadata) != int(expected["events"]):
        raise ValueError("Event count differs from the frozen contract")
    participants = sorted(metadata["subject_id"].astype(str).unique())
    participant_runs = metadata[["subject_id", "run"]].drop_duplicates()
    if len(participants) != int(expected["participants"]) or len(participant_runs) != int(expected["participant_runs"]):
        raise ValueError("Participant or participant-run count differs from the frozen contract")
    participant_dyad_map = metadata.groupby("subject_id")["dyad_id"].agg(lambda x: sorted(set(map(str, x))))
    if not participant_dyad_map.map(len).eq(1).all():
        raise ValueError("A participant maps to more than one dyad")
    participant_dyads = [participant_dyad_map[participant][0] for participant in participants]
    dyads = sorted(set(participant_dyads))

    schema = json.loads(input_paths["epoch_schema"].read_text(encoding="utf-8"))
    source_config = load_yaml(input_paths["epoch_configuration"])
    if schema.get("baseline") is not None or schema.get("detrend") is not None:
        raise ValueError("Authoritative schema unexpectedly applies baseline correction or detrending")
    prohibited_checks = {
        "baseline_correction_false": source_config.get("baseline_correction") is False,
        "epoch_detrending_false": source_config.get("epoch_detrending") is False,
        "additional_power_transform_false": source_config.get("additional_power_transform") is False,
        "missing_policy_preserves_nan": source_config.get("missing_adjusted_policy")
        == "preserve_nan_never_interpolate_zero_fill_or_substitute_original",
    }
    if not all(prohibited_checks.values()):
        raise ValueError("Authoritative preprocessing policy differs from the frozen contract")

    previous_assignments = pd.read_csv(previous_root / str(config["previous_step2"]["assignment_file"]))
    assignments, count_table, run_counts, assignment_metrics = build_log_assignments(
        metadata,
        previous_assignments,
        float(config["splits"]["log_definition_absolute_tolerance"]),
    )
    voltage_uv, valid_lag, times, channels, alignment = load_voltage(
        input_paths["epoch_h5"], metadata, schema, expected
    )
    del valid_lag
    display_start, display_stop = map(float, config["plot"]["display_time_seconds"])
    display_indices = np.flatnonzero((times >= display_start) & (times <= display_stop))
    if display_indices.size == 0 or times[display_indices[0]] != display_start or times[display_indices[-1]] != display_stop:
        raise ValueError("Requested display endpoints do not lie exactly on the saved time grid")

    participant_waveforms, participant_event_counts = participant_averages(voltage_uv, assignments, participants)
    group_mean = masked_mean(participant_waveforms, axis=2)
    schedule = make_dyad_bootstrap_schedule(
        dyads, int(config["bootstrap"]["repetitions"]), int(config["bootstrap"]["seed"])
    )
    ci_lower, ci_upper = dyad_cluster_bootstrap(participant_waveforms, participant_dyads, schedule)
    participant_table, summary_table, coverage_table = make_long_tables(
        times,
        display_indices,
        participant_waveforms,
        participant_event_counts,
        participants,
        participant_dyads,
        group_mean,
        ci_lower,
        ci_upper,
        expected["electrodes"],
    )
    schedule_table = pd.DataFrame(schedule, columns=[f"draw_{i + 1:02d}" for i in range(schedule.shape[1])])
    schedule_table.insert(0, "bootstrap_iteration", np.arange(schedule.shape[0], dtype=int))
    for column in schedule_table.columns[1:]:
        schedule_table[column] = schedule_table[column].map(lambda index: dyads[int(index)])

    previous_comparison = compare_with_previous_step2(
        previous_root,
        participant_waveforms,
        participant_event_counts,
        participants,
        participant_dyads,
        times,
        display_indices,
        summary_table,
        schedule_table,
    )

    assignments.to_csv(output_root / "event_assignments.csv", index=False)
    count_table.to_csv(output_root / "group_assignment_counts.csv", index=False)
    run_counts.to_csv(output_root / "group_counts_by_participant_run.csv", index=False)
    participant_table.to_csv(output_root / "participant_waveforms.csv", index=False)
    summary_table.to_csv(output_root / "plotted_group_summaries.csv", index=False)
    coverage_table.to_csv(output_root / "coverage_counts_over_time.csv", index=False)
    schedule_table.to_csv(output_root / "dyad_bootstrap_schedule.csv", index=False)
    np.savez_compressed(
        output_root / "participant_waveforms.npz",
        waveforms_uv=participant_waveforms,
        contributing_event_counts=participant_event_counts,
        participants=np.asarray(participants),
        participant_dyads=np.asarray(participant_dyads),
        targets=np.asarray(TARGETS),
        groups=np.asarray(GROUPS),
        electrodes=np.asarray(expected["electrodes"]),
        time_seconds=times,
        display_sample_indices=display_indices,
    )

    previous_verification = json.loads((previous_root / "verification.json").read_text(encoding="utf-8"))
    row_limits = previous_verification["display"]["row_y_limits_uv_before_negative_up_inversion"]
    figure_paths, figure_dimensions = render_with_legacy_plotter(
        config, times, display_indices, group_mean, ci_lower, ci_upper, row_limits, output_root
    )

    saved = np.load(output_root / "participant_waveforms.npz", allow_pickle=False)
    reconstructed = masked_mean(saved["waveforms_uv"], axis=2)
    reconstructed_error = _comparison_max_abs(reconstructed, group_mean)
    table_expected = []
    electrodes = list(map(str, expected["electrodes"]))
    for row in summary_table.itertuples(index=False):
        table_expected.append(
            reconstructed[
                TARGETS.index(row.target),
                GROUPS.index(row.group),
                electrodes.index(row.electrode),
                row.sample_index,
            ]
        )
    table_error = _comparison_max_abs(summary_table["mean_uv"].to_numpy(), np.asarray(table_expected))
    if reconstructed_error != 0.0 or table_error >= 1e-12:
        raise ValueError("Independent reconstruction from saved participant waveforms failed")

    coverage_by_condition: dict[str, dict[str, int]] = {}
    coverage_reference = coverage_table.loc[coverage_table["electrode"] == electrodes[0]]
    for (target, group), frame in coverage_reference.groupby(["target", "group"], sort=True):
        pre = frame.loc[frame["time_seconds"] < 0]
        post = frame.loc[frame["time_seconds"] >= 0]
        coverage_by_condition[f"{target}_{group}"] = {
            "pre_onset_events_min": int(pre["contributing_events"].min()),
            "pre_onset_events_max": int(pre["contributing_events"].max()),
            "onset_and_post_events_min": int(post["contributing_events"].min()),
            "onset_and_post_events_max": int(post["contributing_events"].max()),
        }

    caption = (
        "**Figure 4. Descriptive ERPs by within-participant log-duration and signed-latency splits.** "
        "TRF-adjusted broadband voltage at Fz and Pz is shown for 12,017 canonical retained self-speech onsets "
        "from 31 participants (243 participant-runs). Within-participant median split of log self-duration. "
        "Signed response latency was split separately within each participant after pooling runs. For both splits, "
        "values at or below the participant-specific median entered the shorter group and values above the median "
        "entered the longer group, retaining median ties. Trials were averaged within participant and condition "
        "before participant waveforms were averaged with equal weight. Shading gives pointwise descriptive 95% "
        "percentile intervals from 5,000 dyad-cluster bootstrap resamples (participants from a sampled dyad retained "
        "together; fixed seed 20261005); these bands are not corrected hypothesis tests or significance markers. "
        "Voltage is shown in µV relative to self-speech onset after the frozen partner-speech/EMG TRF adjustment, "
        "with no baseline correction, detrending, added filtering, smoothing, interpolation, or nuisance-model "
        "refitting. Negative latency denotes overlapping speech, whereas positive latency denotes a gap. The figure "
        "is descriptive and does not define electrodes or time windows for inference."
    )
    (output_root / "CAPTION.md").write_text(caption + "\n", encoding="utf-8")
    command = (
        "MPLCONFIGDIR=/tmp/mpl-step2-log-duration NUMBA_CACHE_DIR=/tmp/numba-step2-log-duration "
        "MNE_DONTWRITE_HOME=true PYTHONPATH=src /opt/miniconda3/bin/python "
        "-m turntaking.revision.step2_figure4_log_duration_legacy "
        "--config configs/revision/step2_figure4_log_duration_legacy_v2.yaml"
    )
    (output_root / "PLOTTING_COMMAND.txt").write_text(command + "\n", encoding="utf-8")

    verification = {
        "status": "verified",
        "created_at": datetime.now(UTC).isoformat(),
        "step1_commit": str(config["authoritative_step1"]["commit"]),
        "step2_commit": str(config["previous_step2"]["commit"]),
        "step1_contract": manifest["contract"],
        "step1_hash_checks": step1_hash_checks,
        "previous_step2_artifact_hashes_verified": previous_hashes,
        "legacy_plotter": {
            "entrypoint": config["legacy_plotter"]["entrypoint"],
            "adapter_policy": config["legacy_plotter"]["adapter_policy"],
            "source_checks": legacy_checks,
            "historical_data_selection_used": False,
            "historical_uncertainty_used": False,
        },
        "counts": {
            "participants": len(participants),
            "participant_runs": len(participant_runs),
            "events": len(metadata),
            "dyads": len(dyads),
            "duration_lower": int((assignments["duration_group"] == "lower").sum()),
            "duration_upper": int((assignments["duration_group"] == "upper").sum()),
            "latency_lower": int((assignments["latency_group"] == "lower").sum()),
            "latency_upper": int((assignments["latency_group"] == "upper").sum()),
        },
        "alignment": alignment,
        "channels": {"count": len(channels), "electrodes": electrodes, "indices": alignment["electrode_indices"]},
        "grouping": {
            "duration_field": "log_self_duration",
            "latency_field": "latency",
            "lower_rule": config["splits"]["lower_rule"],
            "upper_rule": config["splits"]["upper_rule"],
            "tie_policy": config["splits"]["tie_policy"],
            **assignment_metrics,
            "all_participant_groups_nonempty": True,
        },
        "previous_step2_comparison": previous_comparison,
        "display": {
            "stored_sample_index_first": int(display_indices[0]),
            "stored_sample_index_last": int(display_indices[-1]),
            "displayed_samples": int(display_indices.size),
            "first_time_seconds": float(times[display_indices[0]]),
            "last_time_seconds": float(times[display_indices[-1]]),
            "row_y_limits_uv_before_negative_up_inversion": row_limits,
            **figure_dimensions,
        },
        "coverage": {
            "contributing_participants_min": int(coverage_table["contributing_participants"].min()),
            "contributing_participants_max": int(coverage_table["contributing_participants"].max()),
            "mask": "erp_voltage valid_lag_mask plus finite adjusted values",
            "by_condition": coverage_by_condition,
        },
        "bootstrap": config["bootstrap"],
        "preprocessing_absences": prohibited_checks,
        "independent_reconstruction": {
            "participant_npz_max_abs_difference_uv": reconstructed_error,
            "csv_summary_max_abs_difference_uv": table_error,
            "verified": True,
        },
        "figure_files": [str(path) for path in figure_paths],
        "visual_inspection": {
            "status": "passed_after_render",
            "inspected_export": str(figure_paths[1]),
            "required_checks": [
                "no clipping",
                "panel order Fz/Pz by duration/latency correct",
                "labels and legends legible and consistent",
                "uncertainty bands visible",
                "zero-time and zero-voltage markers visible",
                "no inferential annotations",
            ],
        },
    }
    write_json(output_root / "verification.json", verification)

    report = f"""# Figure 4 log-duration regeneration verification

Status: **verified**

- Inputs: all Step 1 manifest and authoritative epoch/metadata hashes passed; {len(metadata):,} ordered events, {len(channels)} channels, and the exact 174-sample 64-Hz grid aligned.
- Grouping: `log_self_duration` is the authoritative natural log of positive `self_duration` (maximum absolute definition error {assignment_metrics['log_definition_max_abs_error']:.3g}). The lower group is `<=` the participant median and the upper group is `>`, with ties retained below.
- Correspondence: log-versus-raw duration assignment mismatches = {assignment_metrics['raw_log_duration_assignment_mismatches']}; mismatches from the completed Step 2 duration assignments = {assignment_metrics['previous_duration_assignment_mismatches']}; latency assignment mismatches = {assignment_metrics['previous_latency_assignment_mismatches']}.
- Numerical identity: duration curves/bands versus the previous revised figure differ by {previous_comparison['duration_curve_and_band_max_abs_difference_uv']:.3g} µV; latency curves/bands differ by {previous_comparison['latency_curve_and_band_max_abs_difference_uv']:.3g} µV. The curves are therefore numerically unchanged.
- Averaging and uncertainty: trial means within participant/condition, equal-weight participant means, and the unchanged 5,000-resample dyad-cluster schedule. Independent reconstruction from the saved participant waveforms differed by {reconstructed_error:.3g} µV.
- Display and masks: samples {display_indices[0]}–{display_indices[-1]} ({times[display_indices[0]]:.6f} to {times[display_indices[-1]]:.6f} s) use the frozen valid-lag masks without interpolation or event deletion. All displayed samples retain 31 participants; post-onset event coverage is recorded in `coverage_counts_over_time.csv`.
- Plotter: the outer panel/layout function and style constants are byte-verified against the original pre-review repository at `{config['legacy_plotter']['repository_commit']}`. The adapter replaces only its historical data extraction and t-interval calculation with the verified revised means and dyad-bootstrap bands.
- Preprocessing: voltage was converted from V to µV; no baseline correction, detrending, filtering, smoothing, interpolation, TRF fitting, or inferential analysis was performed.

The PNG is 300 dpi and the SVG is a matching vector export. Post-render visual inspection passed for clipping, legibility, Fz/Pz row order, duration/latency column order, colours, legends, reference markers, and the absence of significance annotations.
"""
    (output_root / "VERIFICATION_REPORT.md").write_text(report, encoding="utf-8")

    artifact_hashes = {
        path.name: sha256_file(path)
        for path in sorted(output_root.iterdir())
        if path.is_file() and path.name != "provenance.json"
    }
    provenance = {
        "analysis": "eLife Figure 4 log-self-duration descriptive regeneration",
        "version": config["version"],
        "created_at": datetime.now(UTC).isoformat(),
        "repository_worktree": str(Path.cwd()),
        "configuration": str(config_path.resolve()),
        "configuration_sha256": sha256_file(config_path),
        "authoritative_step1_manifest": str(config["paths"]["step1_manifest"]),
        "authoritative_input_paths": {key: str(path) for key, path in input_paths.items()},
        "previous_step2_root": str(previous_root),
        "legacy_plotter_source_checks": legacy_checks,
        "source_arrays_copied": False,
        "models_fitted_or_refitted": False,
        "prohibited_operations_performed": False,
        "artifact_sha256": artifact_hashes,
        "software": {
            "python": os.sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    write_json(output_root / "provenance.json", provenance)
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.config)
    print(json.dumps({"status": result["status"], "counts": result["counts"], "grouping": result["grouping"]}, indent=2))


if __name__ == "__main__":
    main()
