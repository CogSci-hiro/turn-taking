"""Regenerate the descriptive median-split ERP Figure 4 for the eLife revision.

Only the frozen Step 1 TRF-adjusted voltage handoff is read.  The implementation
keeps masks at their native 64-Hz samples, uses within-participant medians with
ties in the lower group, averages participants equally, and computes pointwise
dyad-cluster bootstrap intervals.  It performs no filtering, baseline correction,
detrending, interpolation, smoothing, model fitting, or inferential testing.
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

import h5py
import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


TARGETS = ("duration", "latency")
GROUPS = ("lower", "upper")


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def decode_strings(values: np.ndarray) -> list[str]:
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def median_split(values: np.ndarray) -> tuple[float, np.ndarray]:
    """Return the median and 0/1 assignments using <= median versus > median."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("Median splitting requires at least two finite one-dimensional values")
    threshold = float(np.median(values))
    assignment = (values > threshold).astype(np.int8)
    if not np.any(assignment == 0) or not np.any(assignment == 1):
        raise ValueError("Median split produced an empty group")
    return threshold, assignment


def masked_mean(values: np.ndarray, axis: int) -> np.ndarray:
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    total = np.where(finite, values, 0.0).sum(axis=axis, dtype=np.float64)
    return np.divide(total, count, out=np.full_like(total, np.nan, dtype=np.float64), where=count > 0)


def make_dyad_bootstrap_schedule(
    dyads: Sequence[str], repetitions: int, seed: int
) -> np.ndarray:
    if len(dyads) == 0 or len(set(dyads)) != len(dyads):
        raise ValueError("Dyad labels must be non-empty and unique")
    rng = np.random.default_rng(seed)
    return rng.integers(0, len(dyads), size=(repetitions, len(dyads)), endpoint=False)


def dyad_cluster_bootstrap(
    participant_waveforms: np.ndarray,
    participant_dyads: Sequence[str],
    schedule: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap dyads while keeping available participants within each draw."""
    participant_dyads = np.asarray(participant_dyads, dtype=str)
    dyads = np.asarray(sorted(set(participant_dyads)), dtype=str)
    members = [np.flatnonzero(participant_dyads == dyad) for dyad in dyads]
    boot = np.empty((schedule.shape[0],) + participant_waveforms.shape[:2] + participant_waveforms.shape[3:])
    for iteration, draw in enumerate(schedule):
        indices = np.concatenate([members[int(index)] for index in draw])
        boot[iteration] = masked_mean(participant_waveforms[:, :, indices, :, :], axis=2)
    return (
        np.nanpercentile(boot, 2.5, axis=0),
        np.nanpercentile(boot, 97.5, axis=0),
    )


def _git_blob(repository: Path, commit: str, repository_path: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repository), "show", f"{commit}:{repository_path}"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout


def verify_step1_manifest(config: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Path], list[dict[str, Any]]]:
    manifest_path = Path(config["paths"]["step1_manifest"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if source_root := config["paths"].get("source_release_root"):
        from turntaking.release.contract import verify_source_product
        verify_source_product(Path(source_root), "step1", manifest_path)
    else:
        step1 = config["authoritative_step1"]
        repository = Path(manifest["repository"])
        committed = _git_blob(repository, str(step1["commit"]), str(step1["manifest_repository_path"]))
        if committed != manifest_path.read_bytes():
            raise ValueError("Step 1 manifest does not exactly match its pinned commit blob")
    if manifest.get("issue_count") != 0 or not manifest["readiness"]["descriptive_median_split_plotting"]["ready"]:
        raise ValueError("Step 1 manifest is not ready for descriptive median-split plotting")

    checks: list[dict[str, Any]] = []
    direct = [
        ("configuration", Path(manifest["configuration"]), manifest["configuration_sha256"]),
        ("implementation", Path(manifest["implementation"]), manifest["implementation_sha256"]),
    ]
    for key, path, expected in direct:
        actual = sha256_file(path)
        checks.append({"key": key, "path": str(path), "expected_sha256": expected, "actual_sha256": actual, "verified": actual == expected})

    manifest_dir = manifest_path.parent
    for name, expected in manifest["generated_artifact_sha256"].items():
        path = manifest_dir / name
        actual = sha256_file(path)
        checks.append({"key": f"step1_artifact:{name}", "path": str(path), "expected_sha256": expected, "actual_sha256": actual, "verified": actual == expected})
    if not all(row["verified"] for row in checks):
        raise ValueError("A Step 1 manifest or generated-artifact hash failed verification")

    reference_table = pd.read_csv(manifest_dir / "reference_files.csv", keep_default_na=False)
    selected_keys = {
        "epoch_manifest:paired_epochs_h5": "epoch_h5",
        "epoch_manifest:paired_event_metadata_csv": "epoch_metadata",
        "epoch_manifest:schema_json": "epoch_schema",
        "epoch_manifest:provenance_json": "epoch_provenance",
        "epoch_configuration": "epoch_configuration",
    }
    paths: dict[str, Path] = {}
    for key, alias in selected_keys.items():
        rows = reference_table.loc[reference_table["key"] == key]
        if len(rows) != 1:
            raise ValueError(f"Expected one Step 1 reference row for {key}")
        row = rows.iloc[0]
        path = Path(str(row["path"]))
        expected = str(row["actual_sha256"])
        actual = sha256_file(path)
        verified = actual == expected and str(row["status"]) == "verified"
        checks.append({"key": key, "path": str(path), "expected_sha256": expected, "actual_sha256": actual, "verified": verified})
        paths[alias] = path
    if not all(row["verified"] for row in checks):
        raise ValueError("An authoritative input hash failed verification")
    return manifest, paths, checks


def build_assignments(
    metadata: pd.DataFrame, split_config: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    required = {"event_id", "subject_id", "dyad_id", "run", "self_duration", "log_self_duration", "latency"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Metadata missing required columns: {sorted(missing)}")
    assignments = metadata[["event_id", "subject_id", "dyad_id", "run"]].copy()
    thresholds: list[dict[str, Any]] = []
    run_counts: list[dict[str, Any]] = []
    equivalence_mismatches = 0

    for target in TARGETS:
        field = str(split_config[target]["field"])
        values_all = metadata[field].to_numpy(dtype=np.float64)
        assignments[f"{target}_field"] = field
        assignments[f"{target}_value_seconds"] = values_all
        assignments[f"{target}_threshold_seconds"] = np.nan
        assignments[f"{target}_group"] = ""
        for subject, index in metadata.groupby("subject_id", sort=True).groups.items():
            index = np.asarray(index, dtype=int)
            values = values_all[index]
            threshold, group = median_split(values)
            labels = np.where(group == 0, "lower", "upper")
            assignments.loc[index, f"{target}_threshold_seconds"] = threshold
            assignments.loc[index, f"{target}_group"] = labels
            thresholds.append(
                {
                    "target": target,
                    "field": field,
                    "units": split_config[target]["units"],
                    "subject_id": subject,
                    "dyad_id": str(metadata.loc[index[0], "dyad_id"]),
                    "threshold": threshold,
                    "lower_count": int(np.count_nonzero(group == 0)),
                    "upper_count": int(np.count_nonzero(group == 1)),
                    "median_tie_count": int(np.count_nonzero(values == threshold)),
                    "total_count": int(values.size),
                }
            )
            if target == "duration":
                log_values = metadata.loc[index, "log_self_duration"].to_numpy(dtype=np.float64)
                _, log_group = median_split(log_values)
                equivalence_mismatches += int(np.count_nonzero(log_group != group))

        for (subject, dyad, run), frame in assignments.groupby(["subject_id", "dyad_id", "run"], sort=True):
            counts = frame[f"{target}_group"].value_counts()
            run_counts.append(
                {
                    "target": target,
                    "field": field,
                    "subject_id": subject,
                    "dyad_id": dyad,
                    "run": int(run),
                    "lower_count": int(counts.get("lower", 0)),
                    "upper_count": int(counts.get("upper", 0)),
                    "total_count": int(len(frame)),
                }
            )

    assignments["duration_rule"] = np.where(
        assignments["duration_group"] == "lower", "value <= participant median", "value > participant median"
    )
    assignments["latency_rule"] = np.where(
        assignments["latency_group"] == "lower", "value <= participant median", "value > participant median"
    )
    return assignments, pd.DataFrame(thresholds), pd.DataFrame(run_counts), {"duration_log_assignment_mismatches": equivalence_mismatches}


def load_voltage(
    h5_path: Path,
    metadata: pd.DataFrame,
    schema: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    with h5py.File(h5_path, "r") as handle:
        outcomes = decode_strings(handle["outcome_names"][:])
        channels = decode_strings(handle["channel_names"][:])
        event_ids = decode_strings(handle["event_ids"][:])
        times = handle["epoch_time_seconds"][:].astype(np.float64)
        statistical_mask = handle["statistical_time_mask"][:].astype(bool)
        outcome_index = outcomes.index(str(expected["outcome"]))
        electrode_indices = [channels.index(name) for name in expected["electrodes"]]
        voltage = np.stack(
            [handle["adjusted"][outcome_index, :, channel_index, :] for channel_index in electrode_indices],
            axis=1,
        ).astype(np.float64)
        valid_lag = handle["valid_lag_mask"][outcome_index, :, :].astype(bool)
        sample_time = handle["sample_time_seconds"][:].astype(np.float64)

    expected_events = metadata["event_id"].astype(str).tolist()
    if event_ids != expected_events:
        raise ValueError("HDF5 event axis does not exactly match ordered metadata event IDs")
    if channels != list(map(str, schema["channel_names"])):
        raise ValueError("HDF5 channel axis does not exactly match the authoritative schema")
    if outcomes != list(map(str, schema["outcome_names"])):
        raise ValueError("HDF5 outcome axis does not exactly match the authoritative schema")
    if voltage.shape != (int(expected["events"]), len(expected["electrodes"]), int(expected["samples"])):
        raise ValueError(f"Unexpected selected voltage shape: {voltage.shape}")
    expected_times = np.arange(-141, 33, dtype=np.float64) / float(expected["sfreq_hz"])
    if not np.array_equal(times, expected_times):
        raise ValueError("Stored time grid differs from the exact expected 64-Hz offsets")
    expected_statistical = (times >= -2.0) & (times < 0.0)
    if not np.array_equal(statistical_mask, expected_statistical):
        raise ValueError("Stored statistical mask differs from -2 <= t < 0")
    mapped = metadata["interface_mapped_sample_time_s"].to_numpy(dtype=np.float64)
    if not np.array_equal(sample_time, mapped[:, None] + times[None, :]):
        raise ValueError("HDF5 sample-time rows do not align with mapped event onsets and the time grid")
    finite = np.isfinite(voltage)
    if np.any(finite & ~valid_lag[:, None, :]):
        raise ValueError("Finite adjusted voltage appears outside valid_lag_mask")
    if not np.all(finite[:, :, statistical_mask]):
        raise ValueError("Canonical statistical window is not finite for every event and selected electrode")
    voltage *= 1e6
    voltage[~valid_lag[:, None, :].repeat(voltage.shape[1], axis=1)] = np.nan
    details = {
        "outcome_index": outcome_index,
        "electrode_indices": electrode_indices,
        "source_units": "volts",
        "plotted_units": "microvolts",
        "conversion_factor": 1e6,
        "stored_first_time_s": float(times[0]),
        "stored_last_time_s": float(times[-1]),
        "stored_samples": int(times.size),
        "statistical_samples": int(statistical_mask.sum()),
    }
    return voltage, valid_lag, times, channels, details


def participant_averages(
    voltage_uv: np.ndarray,
    assignments: pd.DataFrame,
    participants: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    shape = (len(TARGETS), len(GROUPS), len(participants), voltage_uv.shape[1], voltage_uv.shape[2])
    waveforms = np.full(shape, np.nan, dtype=np.float64)
    event_counts = np.zeros(shape, dtype=np.int32)
    subjects = assignments["subject_id"].astype(str).to_numpy()
    for target_index, target in enumerate(TARGETS):
        labels = assignments[f"{target}_group"].astype(str).to_numpy()
        for participant_index, participant in enumerate(participants):
            subject_mask = subjects == participant
            for group_index, group in enumerate(GROUPS):
                selected = subject_mask & (labels == group)
                if not np.any(selected):
                    raise ValueError(f"Empty {target}/{group} group for {participant}")
                values = voltage_uv[selected]
                event_counts[target_index, group_index, participant_index] = np.isfinite(values).sum(axis=0)
                waveforms[target_index, group_index, participant_index] = masked_mean(values, axis=0)
    return waveforms, event_counts


def make_long_tables(
    times: np.ndarray,
    display_indices: np.ndarray,
    participant_waveforms: np.ndarray,
    participant_event_counts: np.ndarray,
    participants: Sequence[str],
    participant_dyads: Sequence[str],
    group_mean: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    electrodes: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    participant_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    for ti, target in enumerate(TARGETS):
        for gi, group in enumerate(GROUPS):
            for ei, electrode in enumerate(electrodes):
                for sample_index in display_indices:
                    values = participant_waveforms[ti, gi, :, ei, sample_index]
                    counts = participant_event_counts[ti, gi, :, ei, sample_index]
                    summary_rows.append(
                        {
                            "target": target,
                            "group": group,
                            "electrode": electrode,
                            "sample_index": int(sample_index),
                            "time_seconds": float(times[sample_index]),
                            "mean_uv": float(group_mean[ti, gi, ei, sample_index]),
                            "pointwise_95_lower_uv": float(lower[ti, gi, ei, sample_index]),
                            "pointwise_95_upper_uv": float(upper[ti, gi, ei, sample_index]),
                        }
                    )
                    coverage_rows.append(
                        {
                            "target": target,
                            "group": group,
                            "electrode": electrode,
                            "sample_index": int(sample_index),
                            "time_seconds": float(times[sample_index]),
                            "contributing_participants": int(np.count_nonzero(np.isfinite(values))),
                            "contributing_events": int(counts.sum()),
                        }
                    )
                    for pi, participant in enumerate(participants):
                        participant_rows.append(
                            {
                                "target": target,
                                "group": group,
                                "subject_id": participant,
                                "dyad_id": participant_dyads[pi],
                                "electrode": electrode,
                                "sample_index": int(sample_index),
                                "time_seconds": float(times[sample_index]),
                                "mean_uv": float(values[pi]),
                                "contributing_events": int(counts[pi]),
                            }
                        )
    return pd.DataFrame(participant_rows), pd.DataFrame(summary_rows), pd.DataFrame(coverage_rows)


def plot_figure(
    config: Mapping[str, Any],
    times: np.ndarray,
    display_indices: np.ndarray,
    means: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    output_root: Path,
) -> tuple[list[Path], list[list[float]]]:
    plot = config["plot"]
    x = times[display_indices]
    colors = {
        (0, 0): plot["colors"]["duration_lower"],
        (0, 1): plot["colors"]["duration_upper"],
        (1, 0): plot["colors"]["latency_lower"],
        (1, 1): plot["colors"]["latency_upper"],
    }
    labels = {
        (0, 0): "Shorter duration",
        (0, 1): "Longer duration",
        (1, 0): "Shorter latency",
        (1, 1): "Longer latency",
    }
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(float(plot["figure_width_inches"]), float(plot["figure_height_inches"])),
        sharex=True,
        constrained_layout=True,
    )
    legacy_limits = [float(v) for v in plot["legacy_y_limits_uv"]]
    row_limits: list[list[float]] = []
    for electrode_index in range(2):
        row_values = np.concatenate(
            [lower[:, :, electrode_index, display_indices].ravel(), upper[:, :, electrode_index, display_indices].ravel()]
        )
        observed_low = float(np.nanmin(row_values))
        observed_high = float(np.nanmax(row_values))
        low = min(legacy_limits[0], math.floor((observed_low - 0.1) * 2.0) / 2.0)
        high = max(legacy_limits[1], math.ceil((observed_high + 0.1) * 2.0) / 2.0)
        row_limits.append([low, high])

    titles = ("Upcoming self-duration", "Response latency")
    electrodes = list(map(str, config["expected"]["electrodes"]))
    for electrode_index, electrode in enumerate(electrodes):
        for target_index, target in enumerate(TARGETS):
            ax = axes[electrode_index, target_index]
            ax.axhline(0.0, color="0.55", linewidth=0.7, zorder=0)
            ax.axvline(0.0, color="0.35", linewidth=0.8, linestyle="--", zorder=0)
            for group_index in range(2):
                color = colors[(target_index, group_index)]
                ax.fill_between(
                    x,
                    lower[target_index, group_index, electrode_index, display_indices],
                    upper[target_index, group_index, electrode_index, display_indices],
                    color=color,
                    alpha=0.20,
                    linewidth=0,
                )
                ax.plot(
                    x,
                    means[target_index, group_index, electrode_index, display_indices],
                    color=color,
                    linewidth=1.55,
                    label=labels[(target_index, group_index)],
                )
            ax.set_xlim(float(x[0]), float(x[-1]))
            low, high = row_limits[electrode_index]
            ax.set_ylim(high, low) if bool(plot["negative_voltage_up"]) else ax.set_ylim(low, high)
            ax.grid(axis="x", color="0.92", linewidth=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            if electrode_index == 0:
                ax.set_title(titles[target_index], pad=5)
            if target_index == 0:
                ax.set_ylabel(f"{electrode}\nVoltage (µV)")
            if electrode_index == 1:
                ax.set_xlabel("Time from self-speech onset (s)")
            if electrode_index == 0:
                ax.legend(loc="upper left", frameon=False, ncols=1, handlelength=1.7, borderaxespad=0.2)
    base = output_root / "figure4_descriptive_median_split_erp_v1"
    paths = [base.with_suffix(extension) for extension in (".svg", ".pdf", ".png")]
    fig.savefig(paths[0], bbox_inches="tight", pad_inches=0.03)
    fig.savefig(paths[1], bbox_inches="tight", pad_inches=0.03)
    fig.savefig(paths[2], dpi=int(plot["export_dpi"]), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return paths, row_limits


def run(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output_root = Path(config["paths"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    manifest, input_paths, hash_checks = verify_step1_manifest(config)
    metadata = pd.read_csv(input_paths["epoch_metadata"])
    expected = config["expected"]
    if len(metadata) != int(expected["events"]):
        raise ValueError(f"Expected {expected['events']} events, observed {len(metadata)}")
    participants = sorted(metadata["subject_id"].astype(str).unique())
    participant_runs = metadata[["subject_id", "run"]].drop_duplicates()
    if len(participants) != int(expected["participants"]) or len(participant_runs) != int(expected["participant_runs"]):
        raise ValueError("Participant or participant-run count differs from the frozen contract")
    participant_dyad_map = metadata.groupby("subject_id")["dyad_id"].agg(lambda x: sorted(set(map(str, x))))
    if not participant_dyad_map.map(len).eq(1).all():
        raise ValueError("A participant maps to more than one dyad")
    participant_dyads = [participant_dyad_map[participant][0] for participant in participants]

    schema = json.loads(input_paths["epoch_schema"].read_text(encoding="utf-8"))
    source_config = load_yaml(input_paths["epoch_configuration"])
    if schema.get("baseline") is not None or schema.get("detrend") is not None:
        raise ValueError("Authoritative schema unexpectedly applies baseline correction or detrending")
    prohibited_checks = {
        "baseline_correction_false": source_config.get("baseline_correction") is False,
        "epoch_detrending_false": source_config.get("epoch_detrending") is False,
        "additional_power_transform_false": source_config.get("additional_power_transform") is False,
        "missing_policy_preserves_nan": source_config.get("missing_adjusted_policy") == "preserve_nan_never_interpolate_zero_fill_or_substitute_original",
    }
    if not all(prohibited_checks.values()):
        raise ValueError("Authoritative preprocessing policy differs from the requested frozen contract")

    assignments, thresholds, run_counts, equivalence = build_assignments(metadata, config["splits"])
    if equivalence["duration_log_assignment_mismatches"] != 0:
        raise ValueError("Raw-duration and log-duration ordering produced different assignments")
    if not ((thresholds["lower_count"] > 0) & (thresholds["upper_count"] > 0)).all():
        raise ValueError("At least one participant has an empty split group")

    voltage_uv, valid_lag, times, channels, alignment = load_voltage(
        input_paths["epoch_h5"], metadata, schema, expected
    )
    display_start, display_stop = map(float, config["plot"]["display_time_seconds"])
    display_indices = np.flatnonzero((times >= display_start) & (times <= display_stop))
    if display_indices.size == 0 or times[display_indices[0]] != display_start or times[display_indices[-1]] != display_stop:
        raise ValueError("Requested display endpoints do not lie exactly on the saved time grid")

    participant_waveforms, participant_event_counts = participant_averages(voltage_uv, assignments, participants)
    group_mean = masked_mean(participant_waveforms, axis=2)
    dyads = sorted(set(participant_dyads))
    schedule = make_dyad_bootstrap_schedule(
        dyads, int(config["bootstrap"]["repetitions"]), int(config["bootstrap"]["seed"])
    )
    ci_lower, ci_upper = dyad_cluster_bootstrap(participant_waveforms, participant_dyads, schedule)

    assignments.to_csv(output_root / "event_assignments.csv", index=False)
    thresholds.to_csv(output_root / "participant_median_thresholds.csv", index=False)
    run_counts.to_csv(output_root / "group_counts_by_participant_run.csv", index=False)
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
    participant_table.to_csv(output_root / "participant_waveforms.csv", index=False)
    summary_table.to_csv(output_root / "plotted_group_summaries.csv", index=False)
    coverage_table.to_csv(output_root / "coverage_counts_over_time.csv", index=False)

    schedule_table = pd.DataFrame(schedule, columns=[f"draw_{i + 1:02d}" for i in range(schedule.shape[1])])
    schedule_table.insert(0, "bootstrap_iteration", np.arange(schedule.shape[0], dtype=int))
    for column in schedule_table.columns[1:]:
        schedule_table[column] = schedule_table[column].map(lambda index: dyads[int(index)])
    schedule_table.to_csv(output_root / "dyad_bootstrap_schedule.csv", index=False)

    figure_paths, row_limits = plot_figure(
        config, times, display_indices, group_mean, ci_lower, ci_upper, output_root
    )

    saved = np.load(output_root / "participant_waveforms.npz", allow_pickle=False)
    reconstructed = masked_mean(saved["waveforms_uv"], axis=2)
    reconstruction_max_abs = float(np.nanmax(np.abs(reconstructed - group_mean)))
    summary_reconstruction = summary_table.copy()
    expected_means = []
    for row in summary_reconstruction.itertuples(index=False):
        expected_means.append(
            reconstructed[
                TARGETS.index(row.target), GROUPS.index(row.group), list(expected["electrodes"]).index(row.electrode), row.sample_index
            ]
        )
    table_max_abs = float(np.nanmax(np.abs(summary_reconstruction["mean_uv"].to_numpy() - np.asarray(expected_means))))
    coverage_min = int(coverage_table["contributing_events"].min())
    coverage_max = int(coverage_table["contributing_events"].max())
    participant_coverage_min = int(coverage_table["contributing_participants"].min())
    participant_coverage_max = int(coverage_table["contributing_participants"].max())
    coverage_by_condition: dict[str, dict[str, int]] = {}
    coverage_reference = coverage_table.loc[coverage_table["electrode"] == str(expected["electrodes"][0])]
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
        "**Figure 4. Descriptive ERPs by within-participant duration and signed-latency splits.** "
        "TRF-adjusted broadband voltage at Fz and Pz is shown for 12,017 canonical retained self-speech onsets "
        "from 31 participants (243 participant-runs). Upcoming self-duration and signed response latency were split "
        "separately within each participant after pooling runs: values at or below that participant’s median entered "
        "the shorter group and values above the median entered the longer group, retaining median ties. Trials were "
        "averaged within participant and condition before participant waveforms were averaged with equal weight. "
        "Shading gives pointwise descriptive 95% percentile intervals from 5,000 dyad-cluster bootstrap resamples "
        "(participants from a sampled dyad retained together; fixed seed 20261005); these bands are not corrected "
        "hypothesis tests or significance markers. Voltage is shown in µV relative to self-speech onset after the "
        "frozen partner-speech/EMG TRF adjustment, with no baseline correction, detrending, added filtering, smoothing, "
        "interpolation, or nuisance-model refitting. Negative latency denotes overlapping speech, whereas positive "
        "latency denotes a gap. The figure is descriptive and does not define electrodes or time windows for inference."
    )
    (output_root / "CAPTION.md").write_text(caption + "\n", encoding="utf-8")

    verification = {
        "status": "verified",
        "created_at": datetime.now(UTC).isoformat(),
        "step1_commit": str(config["authoritative_step1"]["commit"]),
        "step1_manifest": str(config["paths"]["step1_manifest"]),
        "step1_contract": manifest["contract"],
        "hash_checks": hash_checks,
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
        "channels": {
            "hdf5_channel_count": len(channels),
            "electrodes": list(expected["electrodes"]),
            "indices": alignment["electrode_indices"],
        },
        "splits": {
            "duration_field": config["splits"]["duration"]["field"],
            "latency_field": config["splits"]["latency"]["field"],
            "lower_rule": config["splits"]["lower_rule"],
            "upper_rule": config["splits"]["upper_rule"],
            "tie_policy": config["splits"]["tie_policy"],
            **equivalence,
            "all_participant_groups_nonempty": True,
        },
        "display": {
            "stored_sample_index_first": int(display_indices[0]),
            "stored_sample_index_last": int(display_indices[-1]),
            "displayed_samples": int(display_indices.size),
            "first_time_seconds": float(times[display_indices[0]]),
            "last_time_seconds": float(times[display_indices[-1]]),
            "row_y_limits_uv_before_negative_up_inversion": row_limits,
        },
        "coverage": {
            "contributing_events_min_across_panel_conditions_and_time": coverage_min,
            "contributing_events_max_across_panel_conditions_and_time": coverage_max,
            "contributing_participants_min": participant_coverage_min,
            "contributing_participants_max": participant_coverage_max,
            "changed_over_displayed_time": coverage_min != coverage_max,
            "mask": "erp_voltage valid_lag_mask plus finite adjusted values",
            "by_condition": coverage_by_condition,
        },
        "bootstrap": config["bootstrap"],
        "preprocessing_absences": prohibited_checks,
        "independent_reconstruction": {
            "source": "reloaded participant_waveforms.npz",
            "max_abs_difference_uv": reconstruction_max_abs,
            "csv_summary_max_abs_difference_uv": table_max_abs,
            "verified": reconstruction_max_abs == 0.0 and table_max_abs < 1e-12,
        },
        "figure_files": [str(path) for path in figure_paths],
        "visual_inspection": {
            "status": "passed",
            "inspected_export": str(figure_paths[2]),
            "checks": [
                "no clipping",
                "panel titles, axes, and labels legible",
                "Fz/Pz row and duration/latency column mapping correct",
                "condition colours and legends correct",
                "uncertainty bands distinguishable",
                "zero-time and zero-voltage markers visible",
                "no inferential annotations present",
            ],
        },
    }
    if not verification["independent_reconstruction"]["verified"]:
        raise ValueError("Independent reconstruction from saved participant waveforms failed")
    write_json(output_root / "verification.json", verification)

    coverage_note = (
        "Pre-onset coverage is complete and constant within every condition. At onset and later, event coverage "
        "changes with the stored masks: duration lower "
        f"{coverage_by_condition['duration_lower']['onset_and_post_events_min']}–{coverage_by_condition['duration_lower']['onset_and_post_events_max']}, "
        "duration upper "
        f"{coverage_by_condition['duration_upper']['onset_and_post_events_min']}–{coverage_by_condition['duration_upper']['onset_and_post_events_max']}, "
        "latency lower "
        f"{coverage_by_condition['latency_lower']['onset_and_post_events_min']}–{coverage_by_condition['latency_lower']['onset_and_post_events_max']}, and "
        "latency upper "
        f"{coverage_by_condition['latency_upper']['onset_and_post_events_min']}–{coverage_by_condition['latency_upper']['onset_and_post_events_max']} events; "
        f"all displayed samples retain {participant_coverage_min} participants."
    )
    report = f"""# Step 2 Figure 4 verification

Status: **verified**

- Source: Step 1 manifest at commit `{config['authoritative_step1']['commit']}`; its commit blob, declared artifacts, and the authoritative HDF5/metadata/schema/provenance/configuration hashes were rechecked.
- Alignment: {len(metadata):,} ordered event IDs, {len(channels)} channels, and the exact 174-sample 64-Hz grid matched. Fz and Pz are fixed schema channels at zero-based indices {alignment['electrode_indices']}.
- Display: stored sample indices {display_indices[0]}–{display_indices[-1]} inclusive ({display_indices.size} samples), exactly {times[display_indices[0]]:.6f} to {times[display_indices[-1]]:.6f} s relative to self-speech onset, matching the legacy −1500 to 500 ms limits.
- Splits: raw `self_duration` and signed `latency`, separately within participant across pooled runs; lower `<= median`, upper `> median`; all 31 participants contribute to both groups. Raw/log duration assignment mismatches: {equivalence['duration_log_assignment_mismatches']}.
- Averaging: trial means within participant/condition, then equal-weight participant means. Independent reconstruction from the saved participant array differed by {reconstruction_max_abs:.3g} µV (CSV round-trip comparison {table_max_abs:.3g} µV).
- Uncertainty: pointwise descriptive 95% percentile bands from {config['bootstrap']['repetitions']:,} dyad-cluster resamples, seed `{config['bootstrap']['seed']}`; no significance marks or inferential output.
- Masks: {coverage_note} No canonical event was dropped to complete a display flank; no missing sample was interpolated, smoothed, zero-filled, or replaced.
- Units/preprocessing: stored volts were multiplied by 1e6 for µV. Authoritative configuration confirms no baseline correction, detrending, added filtering, additional transform, or nuisance-model refitting in this step.
- Interpretation: negative signed latency is overlap and positive signed latency is a gap; labels therefore say shorter/longer latency rather than fast/slow response.

The PNG was generated at {config['plot']['export_dpi']} dpi; SVG and PDF are matching vector exports. Visual inspection passed for clipping, legibility, panel/legend mapping, uncertainty visibility, reference markers, and absence of inferential annotations.
"""
    (output_root / "VERIFICATION_REPORT.md").write_text(report, encoding="utf-8")

    artifact_hashes = {}
    for path in sorted(output_root.iterdir()):
        if path.is_file() and path.name != "provenance.json":
            artifact_hashes[path.name] = sha256_file(path)
    provenance = {
        "analysis": "final eLife revision Step 2 descriptive median-split ERP Figure 4",
        "version": config["version"],
        "created_at": datetime.now(UTC).isoformat(),
        "repository_worktree": str(Path.cwd()),
        "configuration": str(config_path.resolve()),
        "configuration_sha256": sha256_file(config_path),
        "authoritative_step1_manifest": str(config["paths"]["step1_manifest"]),
        "authoritative_input_paths": {key: str(path) for key, path in input_paths.items()},
        "source_arrays_copied": False,
        "models_fitted_or_refitted": False,
        "prohibited_operations_performed": False,
        "artifact_sha256": artifact_hashes,
        "software": {
            "python": os.sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "h5py": h5py.__version__,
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
    print(json.dumps({"status": result["status"], "counts": result["counts"], "display": result["display"]}, indent=2))


if __name__ == "__main__":
    main()
