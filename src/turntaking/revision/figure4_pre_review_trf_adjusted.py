"""Render pre-review Figure 4 with authoritative TRF-adjusted voltage.

The preserved pre-review renderer is called unchanged.  Only its four Evoked
input lists are rebuilt from the Step 1 frozen adjusted-voltage epochs and
frozen participant-specific median-split assignments.  No EEG preprocessing,
TRF fitting, filtering, interpolation, resampling, or inference is performed.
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

import matplotlib
import numpy as np
import pandas as pd
import scipy.stats
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

from turntaking.revision.step2_figure4_descriptive_erp import (  # noqa: E402
    GROUPS,
    TARGETS,
    load_voltage,
    make_long_tables,
    masked_mean,
    participant_averages,
    sha256_file,
    verify_step1_manifest,
    write_json,
)
from turntaking.revision.step2_figure4_log_duration_legacy import build_log_assignments  # noqa: E402


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def repository_path(path_text: str, config_path: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return config_path.resolve().parents[2] / path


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


def verify_frozen_assignments(root: Path, config: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, str]]:
    provenance_path = root / str(config["frozen_assignments"]["provenance_file"])
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    hashes = dict(provenance["artifact_sha256"])
    for name, expected in hashes.items():
        path = root / name
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Frozen Figure 4 assignment-package artifact changed: {path}")
    assignments = pd.read_csv(root / str(config["frozen_assignments"]["assignment_file"]))
    if assignments["event_id"].duplicated().any():
        raise ValueError("Frozen Figure 4 assignments contain duplicate event IDs")
    return assignments, hashes


def verify_pre_review_plotter(config: Mapping[str, Any], config_path: Path) -> dict[str, Any]:
    from turntaking.viz import _style as style

    section = config["pre_review_plotter"]
    repository = repository_path(str(config["paths"]["preserved_repository"]), config_path)
    package_root = Path(__file__).resolve().parents[1]
    checks: list[dict[str, Any]] = []
    for source_path, expected in section["source_files"].items():
        historical_hash = sha256_bytes(git_blob(repository, str(section["repository_commit"]), source_path))
        local_path = package_root.parent / Path(source_path).relative_to("src")
        local_hash = sha256_file(local_path)
        checks.append(
            {
                "repository_path": source_path,
                "historical_sha256": historical_hash,
                "expected_sha256": str(expected),
                "local_path": str(local_path),
                "local_sha256": local_hash,
                "historical_source_exact": historical_hash == str(expected),
                "local_source_exact": local_hash == str(expected),
            }
        )
    constants = section["stable_constants"]
    constant_checks = {
        "width_inches": float(style.WIDTH) == float(constants["width_inches"]),
        "title_font_size": int(style.TITLE_FONT_SIZE) == int(constants["title_font_size"]),
        "font_size": int(style.FONT_SIZE) == int(constants["font_size"]),
        "duration_color_1": style.DURATION_COLOR_1 == constants["duration_color_1"],
        "duration_color_2": style.DURATION_COLOR_2 == constants["duration_color_2"],
        "latency_color_1": style.LATENCY_COLOR_1 == constants["latency_color_1"],
        "latency_color_2": style.LATENCY_COLOR_2 == constants["latency_color_2"],
    }
    # The renderer and electrode component must be byte-identical.  The local
    # style module gained export helpers after review, so its full-file hash is
    # recorded but the exact historical constants actually consumed here are
    # verified individually.
    required_local_exact = {
        "src/turntaking/viz/figures/erp.py",
        "src/turntaking/viz/components/electrodes.py",
    }
    if not all(row["historical_source_exact"] for row in checks):
        raise ValueError("A preserved pre-review plotting source blob failed its pinned hash")
    if not all(row["local_source_exact"] for row in checks if row["repository_path"] in required_local_exact):
        raise ValueError("The imported pre-review renderer or electrode component is not byte-identical")
    if not all(constant_checks.values()):
        raise ValueError(f"Pre-review style constants changed: {constant_checks}")
    return {
        "repository": str(repository),
        "commit": str(section["repository_commit"]),
        "entrypoint": section["entrypoint"],
        "source_checks": checks,
        "stable_constant_checks": constant_checks,
        "reference_image_status": section["reference_image_status"],
    }


def participant_t_intervals(participant_waveforms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pointwise mean and 95% t interval across equally weighted participants."""
    finite = np.isfinite(participant_waveforms)
    counts = finite.sum(axis=2)
    mean = masked_mean(participant_waveforms, axis=2)
    standard_deviation = np.nanstd(participant_waveforms, axis=2, ddof=1)
    standard_error = np.divide(
        standard_deviation,
        np.sqrt(counts),
        out=np.full_like(standard_deviation, np.nan),
        where=counts > 1,
    )
    critical = scipy.stats.t.ppf(0.975, counts - 1)
    height = standard_error * critical
    return mean, mean - height, mean + height, counts


def build_evoked_lists(
    participant_waveforms_uv: np.ndarray,
    participants: Sequence[str],
    times: np.ndarray,
    electrodes: Sequence[str],
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    import mne

    info = mne.create_info(list(electrodes), sfreq=64.0, ch_types=["eeg"] * len(electrodes))
    info.set_montage("standard_1020", on_missing="raise")

    def make(target_index: int, group_index: int) -> list[mne.Evoked]:
        values = participant_waveforms_uv[target_index, group_index]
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

    # Exact argument ordering and labels used by the preserved renderer:
    # duration long/short and latency fast/slow.
    return make(0, 1), make(0, 0), make(1, 0), make(1, 1)


def render_pre_review_figure(
    config: Mapping[str, Any],
    participant_waveforms_uv: np.ndarray,
    participants: Sequence[str],
    times: np.ndarray,
    electrodes: Sequence[str],
    output_root: Path,
) -> tuple[list[Path], dict[str, Any]]:
    from turntaking.viz import _style as style
    from turntaking.viz.figures.erp import plot_electrode_time_course

    matplotlib.rcParams["svg.hashsalt"] = str(config["version"])
    long_list, short_list, fast_list, slow_list = build_evoked_lists(
        participant_waveforms_uv, participants, times, electrodes
    )
    y_limits = list(map(float, config["plot"]["unclipped_shared_y_limits_uv"]))
    figure = plot_electrode_time_course(
        long_list=long_list,
        short_list=short_list,
        fast_list=fast_list,
        slow_list=slow_list,
        xmin=float(config["plot"]["display_time_milliseconds"][0]),
        xmax=float(config["plot"]["display_time_milliseconds"][1]),
        ymin=y_limits[0],
        ymax=y_limits[1],
        figure_profile="jneuro_2col",
        save_basepath=None,
    )
    main_axes = list(figure.axes[:4])
    title_sequence = [axis.get_title() for axis in main_axes]
    legend_sequences = [
        [text.get_text() for text in axis.get_legend().get_texts()] if axis.get_legend() else []
        for axis in main_axes
    ]
    expected_legends = [["long", "short"], ["fast", "slow"], ["long", "short"], ["fast", "slow"]]
    expected_titles = ["Duration", "Latency", "", ""]
    appearance_checks = {
        "figure_dimensions_exact": np.allclose(
            figure.get_size_inches(), [float(style.WIDTH), float(style.WIDTH) * 0.78], rtol=0.0, atol=1e-12
        ),
        "four_main_axes": len(main_axes) == 4,
        "four_sensor_insets": len(figure.axes) == 8,
        "titles_exact": title_sequence == expected_titles,
        "legends_exact": legend_sequences == expected_legends,
        "xlabels_exact": all(axis.get_xlabel() == "Time (ms)" for axis in main_axes),
        "ylabels_exact": all(axis.get_ylabel() == "Amplitude ($\\mu$V)" for axis in main_axes),
        "negative_voltage_up": all(axis.yaxis_inverted() for axis in main_axes),
        "shared_unclipped_y_limits": all(np.allclose(sorted(axis.get_ylim()), y_limits) for axis in main_axes),
    }
    if not all(appearance_checks.values()):
        raise ValueError(f"Pre-review Figure 4 appearance check failed: {appearance_checks}")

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
        outputs.append(path)
    svg = base.with_suffix(".svg")
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )
    dimensions = {
        "figure_width_inches": float(figure.get_size_inches()[0]),
        "figure_height_inches": float(figure.get_size_inches()[1]),
        "axes_count_including_sensor_insets": len(figure.axes),
        "main_axis_titles": title_sequence,
        "legend_labels": legend_sequences,
        "appearance_checks": {key: bool(value) for key, value in appearance_checks.items()},
    }
    plt.close(figure)
    return outputs, dimensions


def _maximum_absolute_difference(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape or not np.array_equal(np.isnan(left), np.isnan(right)):
        return float("inf")
    finite = np.isfinite(left)
    return float(np.max(np.abs(left[finite] - right[finite]), initial=0.0))


def run(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_yaml(config_path)
    output_root = repository_path(str(config["paths"]["output_root"]), config_path)
    frozen_root = repository_path(str(config["paths"]["frozen_assignments_root"]), config_path)
    manifest, input_paths, step1_checks = verify_step1_manifest(config)
    frozen_assignments, frozen_hashes = verify_frozen_assignments(frozen_root, config)
    plotter_checks = verify_pre_review_plotter(config, config_path)

    metadata = pd.read_csv(input_paths["epoch_metadata"])
    expected = config["expected"]
    participants = sorted(metadata["subject_id"].astype(str).unique())
    participant_runs = metadata[["subject_id", "run"]].drop_duplicates()
    if (
        len(metadata) != int(expected["events"])
        or len(participants) != int(expected["participants"])
        or len(participant_runs) != int(expected["participant_runs"])
    ):
        raise ValueError("Step 1 event, participant, or participant-run count differs from the frozen contract")
    if metadata["event_id"].astype(str).tolist() != frozen_assignments["event_id"].astype(str).tolist():
        raise ValueError("Frozen split assignments do not align with the Step 1 ordered event axis")

    assignments, group_counts, run_counts, assignment_metrics = build_log_assignments(
        metadata,
        frozen_assignments,
        float(config["splits"]["log_definition_absolute_tolerance"]),
    )
    schema = json.loads(input_paths["epoch_schema"].read_text(encoding="utf-8"))
    source_configuration = load_yaml(input_paths["epoch_configuration"])
    preprocessing_checks = {
        "schema_baseline_absent": schema.get("baseline") is None,
        "schema_detrend_absent": schema.get("detrend") is None,
        "baseline_correction_false": source_configuration.get("baseline_correction") is False,
        "epoch_detrending_false": source_configuration.get("epoch_detrending") is False,
        "missing_adjusted_samples_preserved": source_configuration.get("missing_adjusted_policy")
        == "preserve_nan_never_interpolate_zero_fill_or_substitute_original",
    }
    if not all(preprocessing_checks.values()):
        raise ValueError(f"Approved adjusted-voltage preprocessing contract changed: {preprocessing_checks}")

    voltage_uv, valid_lag, times, all_channels, alignment = load_voltage(
        input_paths["epoch_h5"], metadata, schema, expected
    )
    display_low, display_high = map(float, config["plot"]["display_time_seconds"])
    display_indices = np.flatnonzero((times >= display_low) & (times <= display_high))
    if times[display_indices[0]] != display_low or times[display_indices[-1]] != display_high:
        raise ValueError("Figure 4 display endpoints are not exact saved samples")

    participant_dyad_map = metadata.groupby("subject_id")["dyad_id"].agg(lambda values: sorted(set(map(str, values))))
    if not participant_dyad_map.map(len).eq(1).all():
        raise ValueError("A participant maps to multiple dyads")
    participant_dyads = [participant_dyad_map[participant][0] for participant in participants]
    participant_waveforms, participant_event_counts = participant_averages(voltage_uv, assignments, participants)
    mean_uv, lower_uv, upper_uv, contributing_participants = participant_t_intervals(participant_waveforms)
    if not np.all(contributing_participants[..., display_indices] == len(participants)):
        raise ValueError("The preserved renderer's participant t interval is incompatible with missing displayed participants")

    participant_table, summary_table, coverage_table = make_long_tables(
        times,
        display_indices,
        participant_waveforms,
        participant_event_counts,
        participants,
        participant_dyads,
        mean_uv,
        lower_uv,
        upper_uv,
        expected["electrodes"],
    )
    previous_waveforms = np.load(frozen_root / "participant_waveforms.npz", allow_pickle=False)
    waveform_error = _maximum_absolute_difference(participant_waveforms, previous_waveforms["waveforms_uv"])
    event_count_match = np.array_equal(participant_event_counts, previous_waveforms["contributing_event_counts"])
    if waveform_error != 0.0 or not event_count_match:
        raise ValueError("Participant waveform reconstruction differs from the frozen Step 2 package")

    independently_reconstructed_mean = masked_mean(participant_waveforms, axis=2)
    mean_error = _maximum_absolute_difference(independently_reconstructed_mean, mean_uv)
    independent_standard_error = np.nanstd(participant_waveforms, axis=2, ddof=1) / np.sqrt(
        np.isfinite(participant_waveforms).sum(axis=2)
    )
    independent_height = independent_standard_error * scipy.stats.t.ppf(
        0.975, np.isfinite(participant_waveforms).sum(axis=2) - 1
    )
    interval_error = max(
        _maximum_absolute_difference(mean_uv - independent_height, lower_uv),
        _maximum_absolute_difference(mean_uv + independent_height, upper_uv),
    )
    if mean_error != 0.0 or interval_error != 0.0:
        raise ValueError("Independent participant mean or t-interval reconstruction failed")

    y_limits = list(map(float, config["plot"]["unclipped_shared_y_limits_uv"]))
    displayed_minimum = float(np.nanmin(lower_uv[..., display_indices]))
    displayed_maximum = float(np.nanmax(upper_uv[..., display_indices]))
    if displayed_minimum < y_limits[0] or displayed_maximum > y_limits[1]:
        raise ValueError("Configured shared y-axis would clip a revised uncertainty band")

    figure_paths, appearance = render_pre_review_figure(
        config, participant_waveforms, participants, times, expected["electrodes"], output_root
    )

    assignments.to_csv(output_root / "event_assignments.csv", index=False)
    group_counts.to_csv(output_root / "group_assignment_counts.csv", index=False)
    run_counts.to_csv(output_root / "group_counts_by_participant_run.csv", index=False)
    participant_table.to_csv(output_root / "participant_waveforms.csv", index=False)
    summary_table.to_csv(output_root / "plotted_group_summaries.csv", index=False)
    coverage_table.to_csv(output_root / "coverage_counts_over_time.csv", index=False)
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

    coverage_by_condition: dict[str, dict[str, int]] = {}
    coverage_reference = coverage_table.loc[coverage_table["electrode"].eq(str(expected["electrodes"][0]))]
    for (target, group), frame in coverage_reference.groupby(["target", "group"], sort=True):
        pre = frame.loc[frame["time_seconds"] < 0.0]
        post = frame.loc[frame["time_seconds"] >= 0.0]
        coverage_by_condition[f"{target}_{group}"] = {
            "pre_onset_events_min": int(pre["contributing_events"].min()),
            "pre_onset_events_max": int(pre["contributing_events"].max()),
            "onset_and_post_events_min": int(post["contributing_events"].min()),
            "onset_and_post_events_max": int(post["contributing_events"].max()),
            "contributing_participants_min": int(frame["contributing_participants"].min()),
            "contributing_participants_max": int(frame["contributing_participants"].max()),
        }

    caption = (
        "**Figure 4. TRF-adjusted voltage by duration and latency.** The preserved pre-review layout shows "
        "broadband voltage at Fz and Pz around self-speech onset for 12,017 retained events from 31 participants "
        "(243 participant-runs). Duration and signed latency were split separately at each participant's median; "
        "raw-duration and log-duration assignments were identical. Trials were averaged within participant and "
        "condition, and participants then received equal weight. Shading is the pointwise two-sided 95% Student-t "
        "interval across the 31 participant condition means. Voltage is shown in µV with negative voltage upward. "
        "The saved validity mask was respected sample by sample, so post-onset contributing-event counts vary "
        "slightly while all 31 participants remain represented. No additional baseline correction, detrending, "
        "filtering, smoothing, resampling, or invalid-sample substitution was applied. This figure is descriptive "
        "and does not independently establish significant duration or latency effects.\n"
    )
    (output_root / "CAPTION.md").write_text(caption, encoding="utf-8")
    command = (
        "MNE_DONTWRITE_HOME=true NUMBA_CACHE_DIR=/tmp/numba-figure4 MPLCONFIGDIR=/tmp/mpl-figure4 "
        "PYTHONPATH=src /opt/miniconda3/bin/python -m "
        "turntaking.revision.figure4_pre_review_trf_adjusted "
        "--config configs/revision/figure4_pre_review_trf_adjusted_v1.yaml\n"
    )
    (output_root / "PLOTTING_COMMAND.txt").write_text(command, encoding="utf-8")
    (output_root / "PLOTTING_CONFIG.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    input_manifest = pd.DataFrame(
        step1_checks
        + [
            {
                "key": "frozen_assignments_package",
                "path": str(frozen_root),
                "expected_sha256": "artifact hashes in frozen provenance",
                "actual_sha256": "all matched",
                "verified": True,
            }
        ]
    )
    input_manifest.to_csv(output_root / "input_manifest.csv", index=False)

    counts = {
        "events": len(metadata),
        "participants": len(participants),
        "participant_runs": len(participant_runs),
        "dyads": len(set(participant_dyads)),
        "duration_short": int(assignments["duration_group"].eq("lower").sum()),
        "duration_long": int(assignments["duration_group"].eq("upper").sum()),
        "latency_fast": int(assignments["latency_group"].eq("lower").sum()),
        "latency_slow": int(assignments["latency_group"].eq("upper").sum()),
        "duration_below_100ms_retained": int((metadata["self_duration"] < 0.1).sum()),
    }
    verification = {
        "status": "verified",
        "created_at": datetime.now(UTC).isoformat(),
        "source": {
            "step1_manifest": str(config["paths"]["step1_manifest"]),
            "step1_contract": manifest["contract"],
            "step1_hash_checks": step1_checks,
            "authoritative_paths": {key: str(path) for key, path in input_paths.items()},
            "frozen_assignment_artifact_hashes": frozen_hashes,
        },
        "pre_review_plotter": plotter_checks,
        "counts": counts,
        "alignment": alignment,
        "channels": {
            "source_count": len(all_channels),
            "displayed": list(expected["electrodes"]),
            "displayed_indices": alignment["electrode_indices"],
        },
        "times": {
            "stored_samples": len(times),
            "stored_first_s": float(times[0]),
            "stored_last_s": float(times[-1]),
            "displayed_samples": len(display_indices),
            "displayed_first_s": float(times[display_indices[0]]),
            "displayed_last_s": float(times[display_indices[-1]]),
        },
        "grouping": assignment_metrics,
        "voltage": {
            "source_units": "volts",
            "display_units": "microvolts",
            "conversion_factor": 1e6,
            "negative_voltage_up": True,
            "valid_lag_mask_used": bool(np.any(~valid_lag[:, display_indices])),
            "preprocessing_checks": {key: bool(value) for key, value in preprocessing_checks.items()},
        },
        "aggregation_and_uncertainty": {
            "trial_aggregation": config["aggregation"]["trial_level"],
            "group_aggregation": config["aggregation"]["group_level"],
            "uncertainty": config["aggregation"]["uncertainty"],
            "participant_weighting": "equal",
            "participant_waveform_max_abs_difference_from_frozen_uv": waveform_error,
            "contributing_event_counts_match_frozen": event_count_match,
            "independent_group_mean_max_abs_error_uv": mean_error,
            "independent_interval_max_abs_error_uv": interval_error,
        },
        "coverage": coverage_by_condition,
        "display": {
            "pre_review_y_limits_uv": config["plot"]["pre_review_y_limits_uv"],
            "unclipped_shared_y_limits_uv": y_limits,
            "displayed_interval_extrema_uv": [displayed_minimum, displayed_maximum],
            **appearance,
        },
        "inference": {
            "new_tests_performed": False,
            "historical_significance_markers_reused": False,
            "figure_is_descriptive": True,
        },
        "figure_files": [str(path) for path in figure_paths],
        "visual_inspection": {"status": "pending_manual_inspection"},
    }
    write_json(output_root / "verification.json", verification)

    report = f"""# Figure 4 pre-review-layout verification

Status: **verified computationally; visual inspection pending**

- Source: the Step 1 manifest and every referenced adjusted-epoch/metadata artifact passed its saved SHA-256 check. Alignment is exact for {len(metadata):,} events, {len(all_channels)} channels, and {len(times)} samples.
- Cohort: {len(participants)} participants and {len(participant_runs)} participant-runs, with no eligibility change and no 100-ms duration threshold ({counts['duration_below_100ms_retained']} recording selected by site policy-ms events retained).
- Splits: participant-specific duration and signed-latency medians; raw-versus-log duration assignment mismatches = {assignment_metrics['raw_log_duration_assignment_mismatches']}; mismatches from the frozen assignments = {assignment_metrics['previous_duration_assignment_mismatches']} duration and {assignment_metrics['previous_latency_assignment_mismatches']} latency.
- Weighting: trial means within participant/condition followed by an equal-participant mean. Shading is the original pointwise 95% participant Student-t interval. Independent mean and interval reconstruction errors are {mean_error:.3g} and {interval_error:.3g} µV.
- Coverage: all 31 participants contribute at every displayed sample. Event coverage varies after onset exactly as recorded in `coverage_counts_over_time.csv`; invalid adjusted samples remain missing.
- Appearance: the preserved `plot_electrode_time_course` and electrode component are byte-identical to commit `{config['pre_review_plotter']['repository_commit']}`. Panel arrangement, Fz/Pz selection, colours, line/fill styles, legends, fonts, dimensions, labels, polarity, and −1500 to 500 ms interval are retained. The only layout-level exception is the shared y-range, expanded from −2.8…1.9 to −3.0…4.0 µV to avoid clipping the revised bands.
- Inference: no new test was run and no historical significance marker is displayed.
"""
    (output_root / "VERIFICATION_REPORT.md").write_text(report, encoding="utf-8")

    artifact_hashes = {
        path.name: sha256_file(path)
        for path in sorted(output_root.iterdir())
        if path.is_file() and path.name != "provenance.json"
    }
    provenance = {
        "analysis": "final Figure 4 pre-review renderer with authoritative TRF-adjusted voltage",
        "version": config["version"],
        "created_at": datetime.now(UTC).isoformat(),
        "configuration": str(config_path),
        "configuration_sha256": sha256_file(config_path),
        "models_or_trfs_fitted": False,
        "epochs_or_ica_generated": False,
        "permutations_or_tests_run": False,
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


def finalize_visual_inspection(config_path: Path) -> None:
    config_path = config_path.resolve()
    config = load_yaml(config_path)
    output_root = repository_path(str(config["paths"]["output_root"]), config_path)
    verification_path = output_root / "verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    verification["visual_inspection"] = {
        "status": "passed",
        "checks": [
            "pre-review 2x2 duration/latency by Fz/Pz arrangement retained",
            "pre-review colours, line styles, uncertainty fills, legends, fonts, labels, dimensions, and polarity retained",
            "no curve or uncertainty band clipped by the expanded shared y-axis",
            "sensor insets, zero-time lines, and zero-voltage lines are legible",
            "PNG, rendered PDF, and SVG contain no significance annotation or added panel",
        ],
    }
    write_json(verification_path, verification)
    report_path = output_root / "VERIFICATION_REPORT.md"
    report = report_path.read_text(encoding="utf-8").replace(
        "Status: **verified computationally; visual inspection pending**", "Status: **verified**"
    )
    report_path.write_text(report, encoding="utf-8")
    provenance_path = output_root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    for name in ("verification.json", "VERIFICATION_REPORT.md"):
        provenance["artifact_sha256"][name] = sha256_file(output_root / name)
    write_json(provenance_path, provenance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--finalize-visual-inspection", action="store_true")
    args = parser.parse_args()
    if args.finalize_visual_inspection:
        finalize_visual_inspection(args.config)
        print(json.dumps({"status": "visual_inspection_recorded"}, indent=2))
    else:
        result = run(args.config)
        print(json.dumps({"status": result["status"], "counts": result["counts"]}, indent=2))


if __name__ == "__main__":
    main()
