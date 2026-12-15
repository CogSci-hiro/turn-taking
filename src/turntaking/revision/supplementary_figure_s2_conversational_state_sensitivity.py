"""Render Supplementary Figure S2 from frozen primary and sensitivity results.

The module reads saved behavioural metadata, conversational-state assignments,
and final corrected p-maps.  It never fits a model, generates a resample, or
changes cohort eligibility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import yaml

from turntaking.release.contract import verify_resolved_config, verify_source_product


STATE_DISPLAY = {
    "partner_only": "Partner only",
    "self_only": "Self only",
    "both": "Overlap",
    "neither": "Neither",
}
TARGET_DISPLAY = {"MD": "Log duration", "ML": "Signed latency", "MA": "Self speech act"}
SIGNAL_DISPLAY = {"erp_voltage": "Voltage", "log_alpha_power": "Alpha", "log_beta_power": "Beta"}


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def _path(value: str | Path) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser().resolve()


def _child(root: Path, value: str | Path) -> Path:
    candidate = Path(os.path.expandvars(str(value))).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _decode(values: np.ndarray) -> np.ndarray:
    return np.asarray([value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values])


def _verify_hash(path: Path, expected: str, label: str) -> dict[str, str]:
    observed = _sha256(path)
    if observed != expected:
        raise ValueError(f"{label} hash mismatch: {observed} != {expected}")
    return {"name": label, "path": str(path), "sha256": observed}


def _load_plotting_config(config_path: Path) -> dict[str, Any]:
    config = _load_yaml(config_path)
    step1 = _path(config["paths"]["step1_manifest"])
    release_root = step1.parents[2]
    if config_path.is_relative_to(release_root / "resolved_configs"):
        verify_resolved_config(release_root, config_path)
        config["verified_sha256"].update(
            step1_manifest=verify_source_product(release_root, "step1", step1),
            paired_metadata=verify_source_product(release_root, "epochs", _path(config["paths"]["paired_metadata"])),
        )
    return config


def load_state_proportions(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[dict[str, str]]]:
    """Reconstruct equal-participant state proportions from the saved matrix."""

    metadata_path = _path(config["paths"]["paired_metadata"])
    sensitivity_root = _path(config["paths"]["sensitivity_root"])
    h5_path = _child(sensitivity_root, config["inputs"]["conversational_metadata"])
    saved_path = _child(sensitivity_root, config["inputs"]["saved_composition_timecourse"])
    expected_hashes = config["verified_sha256"]
    records = [
        _verify_hash(metadata_path, expected_hashes["paired_metadata"], "paired_metadata"),
        _verify_hash(h5_path, expected_hashes["conversational_metadata"], "conversational_metadata"),
        _verify_hash(saved_path, expected_hashes["saved_composition_timecourse"], "saved_composition_timecourse"),
    ]

    metadata = pd.read_csv(metadata_path)
    if metadata["event_id"].duplicated().any():
        raise ValueError("Paired metadata event IDs are not unique")
    expected = config["expected"]
    if len(metadata) != int(expected["events"]):
        raise ValueError("Paired metadata event count differs from the frozen cohort")
    if metadata["subject_id"].nunique() != int(expected["participants"]):
        raise ValueError("Participant count differs from the frozen cohort")
    if metadata["dyad_id"].nunique() != int(expected["dyads"]):
        raise ValueError("Dyad count differs from the frozen cohort")

    with h5py.File(h5_path, "r") as handle:
        event_ids = _decode(np.asarray(handle["event_ids"]))
        times = np.asarray(handle["nominal_epoch_time_seconds"], dtype=float)
        state_codes = np.asarray(handle["conversational_state_code"], dtype=np.uint8)
        labels = json.loads(str(handle.attrs["state_labels_json"]))
    if labels != list(expected["state_labels"]):
        raise ValueError(f"Unexpected state-code labels: {labels}")
    if state_codes.shape != (int(expected["events"]), int(expected["statistical_samples"])):
        raise ValueError(f"Unexpected state matrix shape: {state_codes.shape}")
    if not np.array_equal(event_ids, metadata["event_id"].astype(str).to_numpy()):
        raise ValueError("Conversational-state and paired-metadata event axes differ")
    if not np.isin(state_codes, np.arange(len(labels), dtype=np.uint8)).all():
        raise ValueError("Conversational-state matrix contains unavailable or invalid state codes")
    expected_times = np.arange(-128, 0, dtype=float) / float(expected["sampling_frequency_hz"])
    if not np.array_equal(times, expected_times):
        raise ValueError("Conversational-state times differ from the frozen native grid")

    participants = sorted(metadata["subject_id"].astype(str).unique())
    subject = metadata["subject_id"].astype(str).to_numpy()
    participant_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    participant_arrays: dict[str, list[np.ndarray]] = {label: [] for label in labels}
    for participant in participants:
        keep = subject == participant
        for code, label in enumerate(labels):
            values = np.mean(state_codes[keep] == code, axis=0)
            participant_arrays[label].append(values)
            participant_rows.extend(
                {
                    "subject_id": participant,
                    "time_seconds": float(time),
                    "state": label,
                    "proportion": float(value),
                }
                for time, value in zip(times, values, strict=True)
            )
    for label in labels:
        values = np.mean(np.stack(participant_arrays[label], axis=0), axis=0)
        group_rows.extend(
            {
                "time_seconds": float(time),
                "state": label,
                "state_label": STATE_DISPLAY[label],
                "equal_participant_proportion": float(value),
                "equal_participant_percent": float(100.0 * value),
                "participants": len(participants),
                "events": len(metadata),
            }
            for time, value in zip(times, values, strict=True)
        )
    group = pd.DataFrame(group_rows)
    participant = pd.DataFrame(participant_rows)
    wide = group.pivot(index="time_seconds", columns="state", values="equal_participant_proportion")
    maximum_sum_error = float(np.max(np.abs(wide[labels].sum(axis=1).to_numpy() - 1.0)))
    if maximum_sum_error > 1e-12:
        raise AssertionError("State proportions do not sum to one at every time sample")

    saved = pd.read_csv(saved_path)
    saved = saved.loc[saved["latency_group"].eq("overall")]
    saved = saved[["time_seconds", "state", "equal_participant_proportion"]].sort_values(
        ["time_seconds", "state"], kind="stable"
    )
    rebuilt = group[["time_seconds", "state", "equal_participant_proportion"]].sort_values(
        ["time_seconds", "state"], kind="stable"
    )
    pd.testing.assert_frame_equal(saved.reset_index(drop=True), rebuilt.reset_index(drop=True), rtol=1e-12, atol=1e-15)
    summary = {
        "events": len(metadata),
        "participants": len(participants),
        "dyads": int(metadata["dyad_id"].nunique()),
        "times": len(times),
        "state_labels": labels,
        "maximum_sum_to_one_error": maximum_sum_error,
        "saved_timecourse_reconstruction_exact_within_tolerance": True,
        "event_axis_exact": True,
        "time_axis_exact": True,
    }
    return group, participant, summary, records


def load_partner_offset_histogram(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build fixed-bin counts for selected partner offset relative to self onset."""

    metadata = pd.read_csv(_path(config["paths"]["paired_metadata"]))
    required = ["event_id", "subject_id", "self_onset_s", "partner_offset_s", "latency"]
    if metadata[required].isna().any().any():
        raise ValueError("Missing value in the frozen partner-offset histogram fields")
    values = metadata["partner_offset_s"].to_numpy(float) - metadata["self_onset_s"].to_numpy(float)
    identity_error = float(np.max(np.abs(values + metadata["latency"].to_numpy(float))))
    if identity_error > 1e-10:
        raise ValueError("Partner-offset relative time is inconsistent with signed latency")
    histogram = config["histogram"]
    lower = float(histogram["lower_s"])
    upper = float(histogram["upper_s"])
    width = float(histogram["bin_width_s"])
    bins = int(round((upper - lower) / width))
    edges = np.linspace(lower, upper, bins + 1)
    counts, returned = np.histogram(values, bins=edges)
    if not np.array_equal(edges, returned):
        raise AssertionError("Histogram returned unexpected bin edges")
    outside = int(np.sum((values < lower) | (values > upper)))
    if outside or int(counts.sum()) != len(values):
        raise ValueError("Eligible partner-offset observations were dropped by the fixed bins")
    table = pd.DataFrame(
        {
            "bin_index": np.arange(bins),
            "left_edge_s": edges[:-1],
            "right_edge_s": edges[1:],
            "centre_s": (edges[:-1] + edges[1:]) / 2.0,
            "count": counts,
            "left_closed": True,
            "right_closed": [False] * (bins - 1) + [True],
        }
    )
    events = metadata[["event_id", "subject_id", "self_onset_s", "partner_offset_s", "latency"]].copy()
    events["selected_partner_offset_relative_to_self_onset_s"] = values
    summary = {
        "events": len(values),
        "minimum_s": float(values.min()),
        "maximum_s": float(values.max()),
        "bins": bins,
        "bin_width_s": width,
        "histogram_total": int(counts.sum()),
        "outside_range": outside,
        "maximum_abs_offset_plus_latency_identity_error_s": identity_error,
        "definition": "selected partner offset minus self onset",
        "signed_latency_definition": "self onset minus selected partner offset",
    }
    return table, events, summary


def load_corrected_electrode_profiles(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, str]]]:
    """Count channels with saved final corrected p <= threshold at each time."""

    roots = {
        "primary": _path(config["paths"]["primary_root"]),
        "adjusted": _path(config["paths"]["sensitivity_root"]),
    }
    expected = config["expected"]
    threshold = float(config["inference"]["corrected_p_threshold"])
    expected_hashes = config["verified_sha256"]
    records: list[dict[str, str]] = []
    result_tables: dict[str, pd.DataFrame] = {}
    for analysis, root in roots.items():
        result_path = _child(root, config["inputs"]["target_signal_results"])
        hash_key = f"{analysis if analysis == 'primary' else 'sensitivity'}_target_signal_results"
        records.append(_verify_hash(result_path, expected_hashes[hash_key], hash_key))
        table = pd.read_csv(result_path)
        if len(table) != 9:
            raise ValueError(f"{analysis} target-signal ledger does not have nine rows")
        result_tables[analysis] = table.set_index(["target", "signal"], verify_integrity=True)

    rows: list[dict[str, Any]] = []
    reference_channels: np.ndarray | None = None
    reference_times: np.ndarray | None = None
    sum_checks: dict[str, dict[str, int | None]] = {"primary": {}, "adjusted": {}}
    missing_fields: list[str] = []
    for target in expected["targets"]:
        for signal in expected["signals"]:
            primary_axes: tuple[np.ndarray, np.ndarray] | None = None
            for analysis, root in roots.items():
                ledger = result_tables[analysis].loc[(target, signal)]
                if int(ledger["restriction_df"]) != int(expected["restriction_df"][target]):
                    raise ValueError(f"Unexpected restriction df for {analysis} {target} {signal}")
                map_path = _child(root, str(config["inputs"]["final_map_pattern"]).format(target=target, signal=signal))
                records.append({"name": f"{analysis}_{target}_{signal}_final_map", "path": str(map_path), "sha256": _sha256(map_path)})
                with np.load(map_path, allow_pickle=False) as handle:
                    channels = np.asarray(handle["channel_names"]).astype(str)
                    times = np.asarray(handle["time_seconds"], dtype=float)
                    has_final = "final_corrected_p" in handle.files
                    p_values = np.asarray(handle["final_corrected_p"], dtype=float) if has_final else None
                available = bool(ledger["ordinary_final_p_available"])
                if available != has_final:
                    raise ValueError(f"Ledger/map final-p availability mismatch for {analysis} {target} {signal}")
                if channels.shape != (int(expected["channels"]),) or times.shape != (int(expected["statistical_samples"]),):
                    raise ValueError(f"Unexpected axes for {analysis} {target} {signal}")
                if reference_channels is None:
                    reference_channels, reference_times = channels, times
                if not np.array_equal(channels, reference_channels) or not np.array_equal(times, reference_times):
                    raise ValueError("Channel/time axes differ across saved fields")
                if analysis == "primary":
                    primary_axes = channels, times
                elif primary_axes is not None and (
                    not np.array_equal(channels, primary_axes[0]) or not np.array_equal(times, primary_axes[1])
                ):
                    raise ValueError("Primary and adjusted axes differ")
                if available:
                    assert p_values is not None
                    if p_values.shape != (len(channels), len(times)) or not np.isfinite(p_values).all():
                        raise ValueError(f"Invalid final corrected p-map for {analysis} {target} {signal}")
                    counts = np.sum(p_values <= threshold, axis=0).astype(int)
                    total = int(counts.sum())
                    if total != int(ledger["significant_nodes"]):
                        raise ValueError(f"Profile sum differs from ledger node total for {analysis} {target} {signal}")
                else:
                    if analysis != "adjusted" or target != "ML":
                        raise ValueError(f"Unexpected unavailable final map: {analysis} {target} {signal}")
                    if str(ledger["status"]) != str(config["inference"]["adjusted_latency_status"]):
                        raise ValueError("Adjusted latency unavailable for an unexpected reason")
                    counts = np.full(len(times), np.nan)
                    total = None
                    missing_fields.append(f"{target}__{signal}")
                sum_checks[analysis][f"{target}__{signal}"] = total
                rows.extend(
                    {
                        "time_seconds": float(time),
                        "target": target,
                        "target_label": TARGET_DISPLAY[target],
                        "signal": signal,
                        "signal_label": SIGNAL_DISPLAY[signal],
                        "analysis": analysis,
                        "analysis_label": "Primary model" if analysis == "primary" else "+ State / offset controls",
                        "ordinary_final_p_available": available,
                        "corrected_electrode_count": float(count) if np.isfinite(count) else np.nan,
                    }
                    for time, count in zip(times, counts, strict=True)
                )
    if set(missing_fields) != {f"ML__{signal}" for signal in expected["signals"]}:
        raise ValueError(f"Unexpected unavailable adjusted fields: {missing_fields}")
    summary = {
        "channels": int(len(reference_channels)),
        "times": int(len(reference_times)),
        "time_start_s": float(reference_times[0]),
        "time_stop_s": float(reference_times[-1]),
        "threshold": threshold,
        "profile_sum_checks": sum_checks,
        "unavailable_adjusted_fields": missing_fields,
        "unavailable_values_encoded_as_missing": True,
        "self_speech_act_restriction_df": int(expected["restriction_df"]["MA"]),
    }
    return pd.DataFrame(rows), summary, records


def _style_axis(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#777777")
    axis.spines[["left", "bottom"]].set_linewidth(0.7)
    axis.tick_params(length=3, width=0.7, color="#777777")


def render_figure(
    config: dict[str, Any],
    states: pd.DataFrame,
    histogram: pd.DataFrame,
    profiles: pd.DataFrame,
    output_root: Path,
) -> list[Path]:
    figure_config = config["figure"]
    colours = figure_config["palette"]
    states_order = list(config["expected"]["state_labels"])
    plt.rcParams.update(
        {
            "font.family": figure_config["font_family"],
            "font.size": float(figure_config["font_size"]),
            "axes.labelsize": 8,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(
        figsize=(float(figure_config["width_in"]), float(figure_config["height_in"])),
        facecolor="white",
    )

    top = fig.add_gridspec(1, 2, left=0.09, right=0.985, bottom=0.695, top=0.91, wspace=0.31)
    axis_a = fig.add_subplot(top[0, 0])
    axis_b = fig.add_subplot(top[0, 1])
    times = np.sort(states["time_seconds"].unique())
    state_values = [
        states.loc[states["state"].eq(state)].sort_values("time_seconds")["equal_participant_percent"].to_numpy(float)
        for state in states_order
    ]
    axis_a.stackplot(
        times,
        state_values,
        colors=[colours[state] for state in states_order],
        labels=[STATE_DISPLAY[state] for state in states_order],
        step="mid",
        linewidth=0,
    )
    axis_a.axvline(0, color="#555555", linestyle=(0, (3, 2)), linewidth=0.8, clip_on=False)
    axis_a.set_xlim(-2, 0)
    axis_a.set_ylim(0, 100)
    axis_a.set_yticks([0, 25, 50, 75, 100])
    axis_a.set_xlabel("Time from self onset (s)")
    axis_a.set_ylabel("Epochs (%)")
    axis_a.text(0.02, 0.96, "Equal participant weighting", transform=axis_a.transAxes, va="top", fontsize=7)
    axis_a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=4,
        frameon=False,
        handlelength=1.2,
        columnspacing=0.8,
        fontsize=6.6,
    )
    _style_axis(axis_a)

    width = histogram["right_edge_s"].to_numpy(float) - histogram["left_edge_s"].to_numpy(float)
    axis_b.bar(
        histogram["left_edge_s"],
        histogram["count"],
        width=width,
        align="edge",
        color=colours["partner_only"],
        edgecolor="white",
        linewidth=0.25,
    )
    axis_b.axvline(0, color="#555555", linestyle=(0, (3, 2)), linewidth=0.8)
    axis_b.set_xlim(float(config["histogram"]["lower_s"]), float(config["histogram"]["upper_s"]))
    axis_b.set_xlabel("Selected partner offset relative to self onset (s)")
    axis_b.set_ylabel("Events")
    axis_b.text(0.02, 0.96, "Partner ends before", transform=axis_b.transAxes, ha="left", va="top", fontsize=7)
    axis_b.text(0.98, 0.96, "Partner ends after", transform=axis_b.transAxes, ha="right", va="top", fontsize=7)
    _style_axis(axis_b)

    position_a = axis_a.get_position()
    position_b = axis_b.get_position()
    heading_y = 0.945
    fig.text(position_a.x0 - 0.045, heading_y, "A", fontsize=11, fontweight="bold", va="center")
    fig.text(position_a.x0, heading_y, "Conversational state across the epoch", fontsize=9.5, fontweight="semibold", va="center")
    fig.text(position_b.x0 - 0.045, heading_y, "B", fontsize=11, fontweight="bold", va="center")
    fig.text(position_b.x0, heading_y, "Partner-offset timing", fontsize=9.5, fontweight="semibold", va="center")

    grid = fig.add_gridspec(3, 3, left=0.165, right=0.985, bottom=0.09, top=0.545, wspace=0.20, hspace=0.25)
    axes: dict[tuple[str, str], plt.Axes] = {}
    targets = list(config["expected"]["targets"])
    signals = list(config["expected"]["signals"])
    for row_index, target in enumerate(targets):
        for column_index, signal in enumerate(signals):
            axis = fig.add_subplot(grid[row_index, column_index])
            axes[(target, signal)] = axis
            primary = profiles.loc[
                profiles["target"].eq(target) & profiles["signal"].eq(signal) & profiles["analysis"].eq("primary")
            ].sort_values("time_seconds")
            adjusted = profiles.loc[
                profiles["target"].eq(target) & profiles["signal"].eq(signal) & profiles["analysis"].eq("adjusted")
            ].sort_values("time_seconds")
            axis.plot(
                primary["time_seconds"],
                primary["corrected_electrode_count"],
                color=colours["primary"],
                linestyle=(0, (3, 2)),
                linewidth=1.25,
                drawstyle="steps-mid",
                zorder=2,
            )
            if target != "ML":
                if not adjusted["ordinary_final_p_available"].all():
                    raise ValueError(f"Completed adjusted profile unexpectedly unavailable: {target} {signal}")
                axis.plot(
                    adjusted["time_seconds"],
                    adjusted["corrected_electrode_count"],
                    color=colours["adjusted"],
                    linewidth=1.55,
                    drawstyle="steps-mid",
                    zorder=3,
                )
            else:
                if adjusted["corrected_electrode_count"].notna().any():
                    raise ValueError("Adjusted latency must be missing rather than zero")
                axis.text(
                    0.04,
                    0.88,
                    "Adjusted: no final p-map",
                    transform=axis.transAxes,
                    fontsize=6.3,
                    color="#333333",
                    va="top",
                )
            axis.set_xlim(-2, 0)
            axis.set_ylim(0, 64)
            axis.set_xticks([-2, -1, 0])
            axis.set_yticks([0, 32, 64])
            if row_index < 2:
                axis.set_xticklabels([])
            if column_index > 0:
                axis.set_yticklabels([])
            if row_index == 0:
                axis.set_title(SIGNAL_DISPLAY[signal], pad=5, fontweight="semibold")
            _style_axis(axis)

    for target in targets:
        position = axes[(target, signals[0])].get_position()
        fig.text(
            0.105,
            (position.y0 + position.y1) / 2,
            TARGET_DISPLAY[target],
            rotation=90,
            ha="center",
            va="center",
            fontsize=7.7,
            fontweight="semibold",
        )

    fig.text(0.045, 0.595, "C", fontsize=11, fontweight="bold", va="center")
    fig.text(0.075, 0.595, "Timing and extent of corrected evidence", fontsize=9.5, fontweight="semibold", va="center")
    fig.legend(
        handles=[
            Line2D([0], [0], color=colours["primary"], linestyle=(0, (3, 2)), linewidth=1.25, label="Primary model"),
            Line2D([0], [0], color=colours["adjusted"], linewidth=1.55, label="+ State / offset controls"),
        ],
        loc="center",
        bbox_to_anchor=(0.70, 0.595),
        ncol=2,
        frameon=False,
        handlelength=2.4,
        columnspacing=1.4,
    )
    fig.text(0.558, 0.038, "Time from self onset (s)", ha="center", va="center", fontsize=8)
    fig.text(0.025, 0.315, "Electrodes with corrected evidence", rotation=90, ha="center", va="center", fontsize=8)

    basename = str(figure_config["basename"])
    paths: list[Path] = []
    for suffix in ["png", "svg", "pdf"]:
        path = output_root / f"{basename}.{suffix}"
        options: dict[str, Any] = {"bbox_inches": "tight", "facecolor": "white"}
        if suffix == "png":
            options["dpi"] = int(figure_config["dpi"])
        fig.savefig(path, **options)
        if suffix == "svg":
            lines = path.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
        paths.append(path)
    plt.close(fig)
    return paths


def _caption() -> str:
    return """# Supplementary Figure S2. Conversational-state sensitivity analysis

**(A) Conversational state across the pre-onset epoch.** At each native 64-Hz sample, the proportion of retained epochs in each mutually exclusive IPU-based state was calculated separately for every participant and then averaged with equal participant weighting (12,017 events; 31 participants; 17 dyads). The four displayed proportions sum to 100% at every sample. Self onset is marked at 0 s; no observation was appended at that time and the native profiles were not smoothed.

**(B) Selected partner-offset timing.** Counts show the selected partner IPU offset relative to self onset (selected partner offset minus self onset) in fixed 50-ms bins spanning −1 to +1 s. Negative values indicate that the selected partner ended before self onset; positive values indicate that the selected partner ended after self onset. This event-level histogram concerns the selected partner IPU used by the frozen signed-latency definition. In contrast, the additional-control model uses sample-wise elapsed time since the most recent past partner offset.

**(C) Timing and extent of corrected evidence.** Each native-sample profile counts the number of the 64 electrodes whose saved final corrected *p* value is ≤ .05 at that time; profile height therefore describes the spatial extent of thresholded evidence, not effect magnitude. Dashed grey profiles show the approved primary model and solid deep-blue profiles show the additional conversational-state and partner-offset controls. Rows show log duration, signed latency, and the joint four-contrast self-speech-act category test; columns show voltage, alpha power, and beta power. The adjusted latency analysis stopped after 150 of the fixed maximum 500 dyad-level resamples because corrected significance could no longer be reached, so it has no ordinary final corrected p-map and no adjusted profile is drawn. Differences between thresholded fields are descriptive and are not formal between-model tests. The planned 100-ms duration threshold was not applied in these frozen inputs.
"""


def build(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = _load_plotting_config(config_path)
    output_root = _path(config["paths"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    source_root = output_root / "source_data"
    source_root.mkdir(parents=True, exist_ok=True)

    step1_path = _path(config["paths"]["step1_manifest"])
    step1_record = _verify_hash(step1_path, config["verified_sha256"]["step1_manifest"], "step1_manifest")
    step1 = json.loads(step1_path.read_text(encoding="utf-8"))
    contract = step1["contract"]
    for key in ["events", "participants", "channels"]:
        if int(contract[key]) != int(config["expected"][key]):
            raise ValueError(f"Step 1 contract mismatch for {key}")

    states, participant_states, state_summary, state_records = load_state_proportions(config)
    histogram, histogram_events, histogram_summary = load_partner_offset_histogram(config)
    profiles, profile_summary, profile_records = load_corrected_electrode_profiles(config)

    paths = {
        "state_proportions": source_root / "panel_A_equal_participant_state_proportions.csv",
        "participant_state_proportions": source_root / "panel_A_participant_state_proportions.csv",
        "histogram": source_root / "panel_B_partner_offset_histogram_bins.csv",
        "histogram_events": source_root / "panel_B_partner_offset_event_values.csv",
        "profiles": source_root / "panel_C_corrected_electrode_counts.csv",
    }
    states.to_csv(paths["state_proportions"], index=False)
    participant_states.to_csv(paths["participant_state_proportions"], index=False)
    histogram.to_csv(paths["histogram"], index=False)
    histogram_events.to_csv(paths["histogram_events"], index=False)
    profiles.to_csv(paths["profiles"], index=False)
    figure_paths = render_figure(config, states, histogram, profiles, output_root)

    caption_path = output_root / "CAPTION.md"
    caption_path.write_text(_caption(), encoding="utf-8")
    shutil.copyfile(config_path, output_root / "PLOTTING_CONFIG.yaml")
    command = (
        "MNE_DONTWRITE_HOME=true MPLCONFIGDIR=/tmp/mpl-s2 PYTHONPATH=src python -m "
        f"turntaking.revision.supplementary_figure_s2_conversational_state_sensitivity --config {config_path}"
    )
    (output_root / "PLOTTING_COMMAND.txt").write_text(command + "\n", encoding="utf-8")

    input_records = [
        step1_record,
        {"name": "plotting_config", "path": str(config_path), "sha256": _sha256(config_path)},
        *state_records,
        *profile_records,
    ]
    provenance_table = pd.DataFrame(input_records).drop_duplicates(subset=["path", "sha256"], keep="first")
    provenance_table.sort_values("name").to_csv(output_root / "INPUT_PROVENANCE.csv", index=False)
    verification = {
        "status": "complete_pending_visual_inspection",
        "version": config["version"],
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "plotting_only": True,
        "source_arrays_modified": False,
        "eligibility_modified": False,
        "models_fitted": False,
        "resamples_generated": False,
        "duration_threshold_100ms_applied": bool(config["expected"]["duration_threshold_100ms_applied"]),
        "state_proportions": state_summary,
        "partner_offset_histogram": histogram_summary,
        "corrected_electrode_profiles": profile_summary,
        "render": {
            "no_suptitle": True,
            "no_explanatory_footer": True,
            "formats": [path.suffix.lstrip(".") for path in figure_paths],
            "png_dpi": int(config["figure"]["dpi"]),
            "source_tables": [str(path) for path in paths.values()],
        },
        "visual_inspection": {"status": "pending"},
    }
    _write_json(output_root / "verification.json", verification)
    provenance = {
        "version": config["version"],
        "command": command,
        "config": str(config_path),
        "inputs": provenance_table.to_dict("records"),
        "outputs": [
            {"path": str(path), "sha256": _sha256(path)}
            for path in [*figure_paths, caption_path, *paths.values()]
        ],
        "analysis_actions_not_performed": [
            "model fitting",
            "resampling",
            "eligibility changes",
            "p-value recomputation",
            "threshold changes",
            "state-profile smoothing",
        ],
    }
    _write_json(output_root / "provenance.json", provenance)
    return verification


def verify_saved_output(config_path: Path) -> dict[str, Any]:
    config = _load_plotting_config(config_path.resolve())
    output_root = _path(config["paths"]["output_root"])
    current_states, current_participant, state_summary, _ = load_state_proportions(config)
    current_histogram, current_events, histogram_summary = load_partner_offset_histogram(config)
    current_profiles, profile_summary, _ = load_corrected_electrode_profiles(config)
    saved = {
        "states": pd.read_csv(output_root / "source_data/panel_A_equal_participant_state_proportions.csv"),
        "participant": pd.read_csv(output_root / "source_data/panel_A_participant_state_proportions.csv"),
        "histogram": pd.read_csv(output_root / "source_data/panel_B_partner_offset_histogram_bins.csv"),
        "events": pd.read_csv(output_root / "source_data/panel_B_partner_offset_event_values.csv"),
        "profiles": pd.read_csv(output_root / "source_data/panel_C_corrected_electrode_counts.csv"),
    }
    for left, right in [
        (saved["states"], current_states),
        (saved["participant"], current_participant),
        (saved["histogram"], current_histogram),
        (saved["events"], current_events),
        (saved["profiles"], current_profiles),
    ]:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, rtol=1e-12, atol=1e-14)
    verification_path = output_root / "verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    verification["independent_saved_output_verification"] = {
        "status": "passed",
        "authoritative_inputs_reloaded": True,
        "event_channel_time_alignment_exact": True,
        "state_proportions_sum_to_100": state_summary["maximum_sum_to_one_error"] <= 1e-12,
        "histogram_counts_reconcile": histogram_summary["histogram_total"] == histogram_summary["events"],
        "profile_sums_reconcile_to_saved_node_totals": True,
        "unavailable_adjusted_latency_remains_missing": profile_summary["unavailable_values_encoded_as_missing"],
    }
    _write_json(verification_path, verification)
    return verification


def finalize_visual_inspection(config_path: Path) -> dict[str, Any]:
    config = _load_yaml(config_path.resolve())
    output_root = _path(config["paths"]["output_root"])
    verification_path = output_root / "verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    if verification.get("independent_saved_output_verification", {}).get("status") != "passed":
        raise ValueError("Independent saved-output verification must pass before visual sign-off")
    verification["status"] = "complete"
    verification["visual_inspection"] = {
        "status": "passed",
        "inspected_at_manuscript_size": True,
        "checks": [
            "no suptitle",
            "no explanatory or disclaimer footer below Panel C",
            "panel headings, legends, and axis labels legible",
            "adjusted-latency labels visible in all three latency panels",
            "state colours and grey/blue profile styles distinguishable",
            "no labels or distribution tails clipped",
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
    if args.verify_saved_output:
        result = verify_saved_output(args.config)
    elif args.finalize_visual_inspection:
        result = finalize_visual_inspection(args.config)
    else:
        result = build(args.config)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
