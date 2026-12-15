"""Render corrected Figure 5 from the substantive saved 2-df follow-up.

This module is deliberately plotting-only.  It verifies the completed Part A
package, reuses the earlier temporary joint-plot design, and renders only saved
observed statistics, corrected p values, and coefficients.  It never fits a
model or generates a resample.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm, to_hex  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import ConnectionPatch  # noqa: E402

from turntaking.release.contract import verify_resolved_config, verify_source_product
from turntaking.revision.figure5_self_speech_act_voltage import (  # noqa: E402
    array_sha256,
    exact_native_indices,
    load_yaml,
    repository_path,
    sha256_file,
    time_edges,
    white_icefire,
    write_json,
)
from turntaking.revision.figure6_duration_association_alternatives import (  # noqa: E402
    draw_channel_trace_axis,
)


def contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    boolean = np.asarray(mask, dtype=bool)
    if boolean.ndim != 1:
        raise ValueError("Significance mask must be one-dimensional")
    padded = np.r_[False, boolean, False].astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    return [(int(start), int(stop)) for start, stop in zip(starts, stops, strict=True)]


def nearest_native_indices(
    times: np.ndarray, requested: Mapping[str, float]
) -> dict[str, int]:
    """Map nominal display times to nearest saved samples without interpolation."""
    time_values = np.asarray(times, dtype=float)
    if time_values.ndim != 1 or time_values.size < 2:
        raise ValueError("A one-dimensional native time vector is required")
    spacing = float(np.median(np.diff(time_values)))
    if spacing <= 0.0:
        raise ValueError("Native time samples must be strictly increasing")
    indices: dict[str, int] = {}
    for label, requested_time in requested.items():
        index = int(np.argmin(np.abs(time_values - float(requested_time))))
        distance = abs(float(time_values[index]) - float(requested_time))
        if distance > spacing + 1e-12:
            raise ValueError(
                f"Requested topography time {requested_time} s is more than one "
                "native sample from the saved domain"
            )
        indices[str(label)] = index
    return indices


def _input_paths(config: Mapping[str, Any], config_path: Path) -> dict[str, Path]:
    root = repository_path(str(config["paths"]["input_root"]), config_path)
    inputs = config["inputs"]
    paths = {
        key: (root / str(inputs[key])).resolve()
        for key in (
            "map_archive",
            "frozen_analysis",
            "verification",
            "result_report",
            "restriction_matrix",
            "rademacher_schedule",
            "final_report",
            "verification_summary",
        )
    }
    paths["analysis_config"] = repository_path(str(config["paths"]["analysis_config"]), config_path).resolve()
    plotter = str(config["paths"]["earlier_joint_plotter"])
    if config["paths"].get("source_release_root"):
        paths["earlier_joint_plotter"] = (Path(__file__).resolve().parents[3] / plotter).resolve()
    else:
        paths["earlier_joint_plotter"] = repository_path(plotter, config_path).resolve()
        paths["post_fit_note"] = (root / str(inputs["post_fit_note"])).resolve()
        for key in ("recovery_path_mapping", "earlier_joint_reference"):
            paths[key] = repository_path(str(config["paths"][key]), config_path).resolve()
    return paths


def _restriction_from_csv(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    table = pd.read_csv(path)
    if "restriction" not in table.columns:
        raise ValueError("Restriction table lacks its row-label column")
    columns = [str(value) for value in table.columns if value != "restriction"]
    labels = table["restriction"].astype(str).tolist()
    matrix = table[columns].to_numpy(dtype=float)
    return labels, columns, matrix


def load_verified_bundle(
    config: Mapping[str, Any], config_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    paths = _input_paths(config, config_path)
    source = config["paths"].get("source_release_root")
    release_root = Path(source) if source else None
    expected_hashes = config["inputs"]["expected_sha256"]
    input_records: list[dict[str, Any]] = []
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required corrected Figure 5 input is missing: {path}")
        if release_root and key == "analysis_config":
            actual = expected = verify_resolved_config(release_root, path)
        elif release_root and key != "earlier_joint_plotter":
            actual = expected = verify_source_product(release_root, "speech_act_followup", path)
        else:
            actual, expected = sha256_file(path), str(expected_hashes[key])
            if actual != expected:
                raise ValueError(f"Corrected Figure 5 input hash mismatch for {key}: {path}")
        input_records.append(
            {
                "key": key,
                "path": str(path),
                "expected_sha256": expected,
                "actual_sha256": actual,
            }
        )

    root = repository_path(str(config["paths"]["input_root"]), config_path).resolve()
    source_record = {"authoritative_root": str(root)}
    provenance_checks: dict[str, bool] = {}
    if release_root:
        source_record["statistics_receipt"] = str(release_root / "workflow/sources/speech_act_followup.json")
    else:
        recovered_root = repository_path(
            str(config["paths"]["recovered_input_root"]), config_path
        ).resolve()
        recovered_parity = {}
        for key in (
            "map_archive", "frozen_analysis", "verification", "result_report",
            "restriction_matrix", "rademacher_schedule",
        ):
            recovered = recovered_root / str(config["inputs"][key])
            recovered_parity[key] = recovered.is_file() and (
                sha256_file(recovered) == expected_hashes[key]
            )
        path_mapping = pd.read_csv(paths["recovery_path_mapping"])
        recovery_rows = path_mapping.loc[
            path_mapping["package"].astype(str).eq("self_act_linguistic_voltage_followup")
        ]
        if len(recovery_rows) != 1:
            raise ValueError("Recovery manifest does not uniquely identify the follow-up package")
        mapping = recovery_rows.iloc[0].to_dict()
        post_fit_note = json.loads(paths["post_fit_note"].read_text(encoding="utf-8"))
        provenance_checks = {
            "recovered_selected_files_are_hash_identical": all(recovered_parity.values()),
            "recovery_manifest_identifies_complete_package": (
                mapping["classification"] == "complete_output_survived_at_original_worktree_path"
            ),
            "post_fit_note_confirms_no_refit": bool(
                post_fit_note["production_completed_before_post_fit_changes"]
                and not post_fit_note["models_refit_after_post_fit_changes"]
                and not post_fit_note["null_resamples_regenerated_after_post_fit_changes"]
            ),
        }
        source_record.update(
            recovered_root=str(recovered_root),
            selected_file_hash_parity=recovered_parity,
            path_mapping_record=mapping,
        )

    identity = config["analysis_identity"]
    frozen = json.loads(paths["frozen_analysis"].read_text(encoding="utf-8"))
    source_verification = json.loads(paths["verification"].read_text(encoding="utf-8"))
    verification_summary = json.loads(
        paths["verification_summary"].read_text(encoding="utf-8")
    )
    analysis_config = load_yaml(paths["analysis_config"])
    result_table = pd.read_csv(paths["result_report"])
    restriction_labels, restriction_columns, restriction_matrix = _restriction_from_csv(
        paths["restriction_matrix"]
    )

    with np.load(paths["map_archive"], allow_pickle=False) as archive:
        required = {
            "channel_names",
            "time_seconds",
            "tested_columns",
            str(identity["coefficient_key"]),
            str(identity["statistic_key"]),
            "observed_upper_tail_tfce",
            str(identity["corrected_p_key"]),
            "null_maxima",
            "completed_resamples",
            "planned_resamples",
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Part A map archive lacks required arrays: {sorted(missing)}")
        channels = np.asarray(archive["channel_names"], dtype=str).copy()
        times = np.asarray(archive["time_seconds"], dtype=np.float64).copy()
        tested_columns = np.asarray(archive["tested_columns"], dtype=str).copy()
        coefficients_uv = np.asarray(
            archive[str(identity["coefficient_key"])], dtype=np.float64
        ).copy()
        statistic = np.asarray(
            archive[str(identity["statistic_key"])], dtype=np.float64
        ).copy()
        observed_tfce = np.asarray(
            archive["observed_upper_tail_tfce"], dtype=np.float64
        ).copy()
        corrected_p = np.asarray(
            archive[str(identity["corrected_p_key"])], dtype=np.float64
        ).copy()
        null_maxima = np.asarray(archive["null_maxima"], dtype=np.float64).copy()
        completed_resamples = int(np.asarray(archive["completed_resamples"]).item())
        planned_resamples = int(np.asarray(archive["planned_resamples"]).item())

    with np.load(paths["rademacher_schedule"], allow_pickle=False) as schedule:
        signs = np.asarray(schedule["signs"], dtype=np.int8).copy()
        dyad_labels = np.asarray(schedule["dyad_labels"], dtype=str).copy()
        schedule_seed = int(np.asarray(schedule["seed"]).item())

    expected_shape = (
        int(identity["expected_channels"]),
        int(identity["expected_samples"]),
    )
    expected_tested = np.asarray(identity["tested_columns"], dtype=str)
    expected_unrestricted = list(identity["unrestricted_self_columns"])
    reconstructed_p = (
        1.0
        + np.sum(
            null_maxima[:, None]
            >= observed_tfce.reshape(1, -1),
            axis=0,
        )
    ) / float(completed_resamples + 1)
    reconstructed_p = reconstructed_p.reshape(expected_shape)
    significant = corrected_p <= float(config["plot"]["corrected_p_threshold"])

    if len(result_table) != 1:
        raise ValueError("Part A result report must contain exactly one row")
    result = result_table.iloc[0]
    frozen_restriction = np.asarray(frozen["restriction"], dtype=float)
    tested_indices = list(map(int, frozen["tested_indices"]))
    design_columns = list(map(str, frozen["design_columns"]))
    expected_matrix = np.zeros((2, len(design_columns)), dtype=float)
    expected_matrix[0, tested_indices[0]] = 1.0
    expected_matrix[1, tested_indices[1]] = 1.0
    config_formula = str(analysis_config["part_a"]["formula"])
    report_text = paths["final_report"].read_text(encoding="utf-8")

    checks = {
        **provenance_checks,
        "source_root_is_authoritative_part_a": str(root).endswith(
            "self_act_linguistic_voltage_followup/v2/part_a"
        ),
        "source_verification_passed": bool(source_verification.get("passed")),
        "summary_part_a_passed": bool(verification_summary["part_a"]["passed"]),
        "events_exact": int(frozen["counts"]["events"])
        == int(identity["expected_events"]),
        "participants_exact": int(frozen["counts"]["participants"])
        == int(identity["expected_participants"]),
        "dyads_exact": int(frozen["counts"]["dyads"])
        == int(identity["expected_dyads"]),
        "design_shape_exact": list(frozen["design_shape"]) == [12017, 13],
        "design_rank_exact": int(frozen["design_rank"]) == 13,
        "formula_exact": config_formula
        == "y ~ log_other_duration + partner_speech_act + partner_speech_fraction + run + time_within_run + self_speech_act + (1|subject_id)",
        "participant_random_intercept_present": "(1|subject_id)" in config_formula,
        "required_fixed_effects_present": all(
            value in design_columns
            for value in (
                "self_speech_act[T.SPP]",
                "self_speech_act[T.MISC/other]",
                "partner_speech_act[T.SPP]",
                "log_other_duration",
                "partner_speech_fraction",
                "run",
                "time_within_run",
            )
        ),
        "restriction_rank_two": int(frozen["restriction_rank"])
        == int(identity["restriction_df"])
        == 2,
        "tested_columns_exact": np.array_equal(tested_columns, expected_tested)
        and list(frozen["tested_columns"]) == list(identity["tested_columns"]),
        "mixed_unknown_retained_unrestricted": all(
            value in frozen["unrestricted_columns"] for value in expected_unrestricted
        ),
        "restriction_matrix_exact": np.array_equal(frozen_restriction, expected_matrix)
        and np.array_equal(restriction_matrix, expected_matrix)
        and restriction_columns == design_columns
        and restriction_labels == ["SPP_vs_FPP", "MISC_other_vs_FPP"],
        "array_shapes_exact": statistic.shape == expected_shape
        and corrected_p.shape == expected_shape
        and observed_tfce.shape == expected_shape
        and coefficients_uv.shape == (2, *expected_shape),
        "channels_unique_exact": channels.shape == (64,)
        and np.unique(channels).size == 64,
        "native_time_domain_exact": times.shape == (128,)
        and np.isclose(times[0], -2.0, rtol=0.0, atol=1e-12)
        and np.isclose(times[-1], -0.015625, rtol=0.0, atol=1e-12)
        and np.allclose(np.diff(times), 1.0 / 64.0, rtol=0.0, atol=1e-12),
        "finite_nonnegative_f_statistic": bool(
            np.isfinite(statistic).all() and np.all(statistic >= 0.0)
        ),
        "corrected_p_reconstructed_exactly": np.array_equal(
            reconstructed_p, corrected_p
        ),
        "completed_500_resamples": completed_resamples
        == planned_resamples
        == int(identity["expected_resamples"])
        == 500,
        "dyad_schedule_exact": signs.shape == (500, 17)
        and dyad_labels.shape == (17,)
        and np.unique(dyad_labels).size == 17
        and np.all(np.isin(signs, (-1, 1)))
        and schedule_seed == int(analysis_config["part_a"]["seed"]),
        "result_significant_nodes_exact": int(significant.sum())
        == int(result["significant_nodes"])
        == int(identity["expected_significant_nodes"]),
        "result_minimum_corrected_p_exact": np.isclose(
            float(corrected_p.min()),
            float(result["minimum_corrected_p"]),
            rtol=0.0,
            atol=1e-15,
        )
        and np.isclose(
            float(corrected_p.min()),
            float(identity["expected_minimum_corrected_p"]),
            rtol=0.0,
            atol=1e-15,
        ),
        "result_report_names_joint_test": str(result["test"])
        == "self_SPP_and_MISC_other_versus_self_FPP_joint_omnibus"
        and int(result["restriction_df"]) == 2,
        "final_report_matches_result": f"{int(significant.sum())} nodes" in report_text
        and f"{float(corrected_p.min()):.6g}" in report_text,
    }
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        failed = sorted(key for key, passed in checks.items() if not passed)
        raise ValueError(f"Corrected Figure 5 source verification failed: {failed}")

    topography_config = config["topographies"]
    selection_mode = str(topography_config.get("selection_mode", "exact_native"))
    if selection_mode == "exact_native":
        indices = exact_native_indices(times, topography_config["requested_times_s"])
    elif selection_mode == "nearest_native_without_interpolation":
        indices = nearest_native_indices(
            times, topography_config["requested_times_s"]
        )
    else:
        raise ValueError(f"Unsupported topography selection mode: {selection_mode}")
    expected_indices = {
        str(key): int(value)
        for key, value in config["topographies"]["expected_native_indices"].items()
    }
    if indices != expected_indices:
        raise ValueError(f"Corrected Figure 5 native indices differ: {indices}")

    statistic_maximum = float(np.max(statistic))
    coefficient_limit_uv = float(np.max(np.abs(coefficients_uv)))
    if statistic_maximum <= 0.0 or coefficient_limit_uv <= 0.0:
        raise ValueError("Corrected Figure 5 colour limits must be positive")

    bundle = {
        "channels": channels,
        "times": times,
        "tested_columns": tested_columns,
        "coefficients_uv": coefficients_uv,
        "statistic": statistic,
        "observed_tfce": observed_tfce,
        "corrected_p": corrected_p,
        "significant": significant,
        "topography_indices": indices,
        "statistic_maximum": statistic_maximum,
        "coefficient_limit_uv": coefficient_limit_uv,
    }
    verification = {
        "status": "verified",
        "input_files": input_records,
        "source_and_recovery": source_record,
        "checks": checks,
        "analysis_identity": {
            "analysis_version": identity["analysis_version"],
            "formula": config_formula,
            "restriction_df": 2,
            "tested_columns": list(tested_columns),
            "unrestricted_self_columns": expected_unrestricted,
            "statistic": identity["statistic_name"],
            "statistic_array": identity["statistic_key"],
            "corrected_p_array": identity["corrected_p_key"],
            "correction": "500 dyad-level Rademacher resamples; upper-tail TFCE maximum correction",
        },
        "arrays": {
            "events": int(frozen["counts"]["events"]),
            "participants": int(frozen["counts"]["participants"]),
            "dyads": int(frozen["counts"]["dyads"]),
            "channels": int(channels.size),
            "times": int(times.size),
            "time_minimum_s": float(times[0]),
            "time_maximum_s": float(times[-1]),
            "minimum_corrected_p": float(corrected_p.min()),
            "corrected_significant_nodes": int(significant.sum()),
            "completed_resamples": completed_resamples,
            "statistic_sha256": array_sha256(statistic),
            "corrected_p_sha256": array_sha256(corrected_p),
            "significant_mask_sha256": array_sha256(significant),
            "coefficients_microvolts_sha256": array_sha256(coefficients_uv),
            "channel_order_sha256": array_sha256(channels),
            "time_vector_sha256": array_sha256(times),
        },
        "topographies": [
            {
                "label": label,
                "requested_time_s": float(
                    config["topographies"]["requested_times_s"][label]
                ),
                "native_index": int(index),
                "actual_time_s": float(times[index]),
                "requested_minus_actual_ms": float(
                    1000.0
                    * (
                        float(config["topographies"]["requested_times_s"][label])
                        - float(times[index])
                    )
                ),
                "display_label_ms": str(
                    config["topographies"]["display_labels_ms"][label]
                ),
                "corrected_significant_electrodes": int(
                    significant[:, index].sum()
                ),
            }
            for label, index in indices.items()
        ],
    }
    return bundle, verification


def _open_spines(axis: Any) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _draw_trace_axis(
    axis: Any,
    bundle: Mapping[str, Any],
    config: Mapping[str, Any],
    trace_color: Any,
) -> dict[str, Any]:
    times = np.asarray(bundle["times"], dtype=float)
    statistic = np.asarray(bundle["statistic"], dtype=float)
    significant = np.asarray(bundle["significant"], dtype=bool)
    plot = config["plot"]
    overlay_nodes = 0
    overlay_runs = 0
    isolated_nodes = 0
    for channel_index in range(statistic.shape[0]):
        values = statistic[channel_index]
        axis.plot(
            times,
            values,
            color=trace_color,
            linewidth=float(plot["background_linewidth"]),
            alpha=float(plot["background_alpha"]),
            zorder=1,
        )
        for start, stop in contiguous_true_runs(significant[channel_index]):
            run_length = stop - start
            overlay_nodes += run_length
            overlay_runs += 1
            if run_length == 1:
                isolated_nodes += 1
                axis.scatter(
                    times[start],
                    values[start],
                    s=float(plot["isolated_marker_size"]) ** 2,
                    color=trace_color,
                    linewidths=0.0,
                    zorder=4,
                )
            else:
                axis.plot(
                    times[start:stop],
                    values[start:stop],
                    color=trace_color,
                    linewidth=float(plot["significant_linewidth"]),
                    alpha=float(plot["significant_alpha"]),
                    solid_capstyle="round",
                    zorder=3,
                )
    trace_limit = float(bundle["statistic_maximum"]) * 1.05
    axis.axhline(0.0, color="#6B7280", linewidth=0.7, alpha=0.75, zorder=0)
    axis.set_xlim(float(times[0]), float(times[-1]))
    axis.set_ylim(0.0, trace_limit)
    axis.set_xticks([-2.0, -1.5, -1.0, -0.5, float(times[-1])])
    axis.set_xticklabels(["−2.0", "−1.5", "−1.0", "−0.5", "−0.016"])
    axis.set_xlabel("Time from self onset (s)")
    axis.set_ylabel("F statistic")
    axis.grid(axis="x", color="#D1D5DB", linewidth=0.45, alpha=0.50)
    axis.tick_params(labelsize=8.2)
    _open_spines(axis)
    axis.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=trace_color,
                alpha=float(plot["background_alpha"]),
                linewidth=float(plot["background_linewidth"]),
                label="All channel traces",
            ),
            Line2D(
                [0],
                [0],
                color=trace_color,
                alpha=1.0,
                linewidth=float(plot["significant_linewidth"]),
                label="Saved corrected p ≤ .05",
            ),
        ],
        loc="upper left",
        frameon=False,
        fontsize=7.8,
        handlelength=2.5,
    )
    return {
        "base_trace_count": int(statistic.shape[0]),
        "base_trace_samples_each": int(statistic.shape[1]),
        "significant_overlay_nodes": overlay_nodes,
        "significant_mask_nodes": int(significant.sum()),
        "overlay_runs": overlay_runs,
        "isolated_significant_nodes": isolated_nodes,
        "trace_color": to_hex(trace_color),
        "trace_y_limits": [0.0, trace_limit],
        "complete_native_domain": [float(times[0]), float(times[-1])],
        "connector_y": trace_limit,
    }


def render_figure(
    bundle: Mapping[str, Any], config: Mapping[str, Any], output_root: Path
) -> tuple[list[Path], dict[str, Any]]:
    import mne

    plot = config["plot"]
    topography = config["topographies"]
    channels = np.asarray(bundle["channels"], dtype=str)
    times = np.asarray(bundle["times"], dtype=float)
    statistic = np.asarray(bundle["statistic"], dtype=float)
    significant = np.asarray(bundle["significant"], dtype=bool)
    coefficients_uv = np.asarray(bundle["coefficients_uv"], dtype=float)
    indices = dict(bundle["topography_indices"])

    matplotlib.rcParams["svg.hashsalt"] = str(config["version"])
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    figure = plt.figure(figsize=tuple(plot["figure_size_inches"]), facecolor="white")
    outer = figure.add_gridspec(
        2,
        1,
        left=0.105,
        right=0.945,
        bottom=0.075,
        top=0.905,
        height_ratios=(1.55, 0.86),
        hspace=0.42,
    )
    joint = outer[0].subgridspec(
        2,
        4,
        height_ratios=(0.88, 1.18),
        width_ratios=(1.0, 1.0, 1.0, 0.075),
        hspace=0.12,
        wspace=0.18,
    )
    topo_axes = [figure.add_subplot(joint[0, index]) for index in range(3)]
    statistic_caxis = figure.add_subplot(joint[0, 3])
    main_axis = figure.add_subplot(joint[1, :3])
    coefficient_grid = outer[1].subgridspec(
        1, 3, width_ratios=(1.0, 1.0, 0.055), wspace=0.17
    )
    coefficient_axes = [
        figure.add_subplot(coefficient_grid[0, 0]),
        figure.add_subplot(coefficient_grid[0, 1]),
    ]
    coefficient_caxis = figure.add_subplot(coefficient_grid[0, 2])

    figure.suptitle(str(plot["title"]), fontsize=15.0, fontweight="semibold", y=0.975)
    joint_bounds = outer[0].get_position(figure)
    coefficient_bounds = outer[1].get_position(figure)
    for letter, title, bounds in (
        ("A", plot["joint_title"], joint_bounds),
        ("B", plot["coefficient_title"], coefficient_bounds),
    ):
        figure.text(
            bounds.x0 - 0.040,
            bounds.y1 + 0.015,
            letter,
            fontsize=13,
            fontweight="bold",
            va="bottom",
        )
        figure.text(
            bounds.x0,
            bounds.y1 + 0.015,
            str(title),
            fontsize=11.0,
            fontweight="semibold",
            va="bottom",
        )

    statistic_cmap = matplotlib.colormaps[str(plot["statistic_cmap"])]
    statistic_norm = Normalize(vmin=0.0, vmax=float(bundle["statistic_maximum"]))
    trace_color = statistic_cmap(float(plot["trace_color_fraction"]))
    main_panel_mode = str(plot.get("main_panel_mode", "traces"))
    if main_panel_mode != "traces":
        raise ValueError(f"Unsupported Figure 5 main_panel_mode: {main_panel_mode}")
    main_record = _draw_trace_axis(main_axis, bundle, config, trace_color)
    main_record["display_type"] = "channel_traces"

    montage_name = str(topography["montage"])
    info = mne.create_info(list(channels), sfreq=64.0, ch_types=["eeg"] * len(channels))
    montage = mne.channels.make_standard_montage(montage_name)
    if list(channels) != montage.ch_names:
        raise ValueError("Part A channels differ from MNE's BioSemi-64 channel order")
    info.set_montage(montage, on_missing="raise")
    marker_counts: dict[str, int] = {}
    guide_count = 0
    mne_clipping: dict[str, bool] = {}
    for axis, (label, index) in zip(topo_axes, indices.items(), strict=True):
        mask = significant[:, index]
        marker_counts[label] = int(mask.sum())
        image, contour_set = mne.viz.plot_topomap(
            statistic[:, index],
            info,
            axes=axis,
            show=False,
            contours=int(topography["contours"]),
            extrapolate="head",
            sphere=None,
            cmap=statistic_cmap,
            vlim=(0.0, float(bundle["statistic_maximum"])),
            sensors="k.",
            mask=mask,
            mask_params={
                "marker": "o",
                "markerfacecolor": str(topography["significant_marker_fill"]),
                "markeredgecolor": str(topography["significant_marker_outline"]),
                "markeredgewidth": 0.8,
                "markersize": float(topography["significant_marker_size"]),
                "linestyle": "None",
            },
        )
        for line in axis.lines:
            if line.get_marker() == ".":
                line.set_markersize(float(topography["nonsignificant_marker_size"]))
        mne_clipping[label] = bool(
            image.get_clip_path() is not None and contour_set.get_clip_path() is not None
        )
        axis.set_title(
            str(topography["display_labels_ms"][label]), fontsize=9.0, pad=1.5
        )
        selected_time = float(times[index])
        main_axis.axvline(
            selected_time,
            color=str(plot["guide_color"]),
            linewidth=float(plot["guide_linewidth"]),
            linestyle="--",
            alpha=0.9,
            zorder=0,
        )
        connector = ConnectionPatch(
            xyA=(0.5, 0.0),
            coordsA=axis.transAxes,
            xyB=(selected_time, float(main_record["connector_y"])),
            coordsB=main_axis.transData,
            color=str(plot["guide_color"]),
            linewidth=float(plot["guide_linewidth"]),
            alpha=0.9,
            clip_on=False,
            zorder=0,
        )
        figure.add_artist(connector)
        guide_count += 1

    statistic_mappable = ScalarMappable(norm=statistic_norm, cmap=statistic_cmap)
    statistic_mappable.set_array([])
    statistic_colorbar = figure.colorbar(
        statistic_mappable, cax=statistic_caxis, orientation="vertical"
    )
    statistic_colorbar.set_label("F statistic", fontsize=8.8, labelpad=4.0)
    statistic_colorbar.ax.tick_params(labelsize=7.5)

    x_edges = time_edges(times)
    y_edges = np.arange(channels.size + 1, dtype=float)
    coefficient_limit = float(bundle["coefficient_limit_uv"])
    coefficient_norm = TwoSlopeNorm(
        vmin=-coefficient_limit, vcenter=0.0, vmax=coefficient_limit
    )
    coefficient_cmap = white_icefire(list(plot["coefficient_cmap_colors"]))
    contrast_labels = list(config["analysis_identity"]["display_contrasts"])
    y_indices = np.unique(np.r_[np.arange(0, channels.size, 8), channels.size - 1])
    for position, (axis, values, label) in enumerate(
        zip(coefficient_axes, coefficients_uv, contrast_labels, strict=True)
    ):
        axis.pcolormesh(
            x_edges,
            y_edges,
            values,
            cmap=coefficient_cmap,
            norm=coefficient_norm,
            shading="flat",
            rasterized=False,
        )
        axis.set_xlim(x_edges[0], x_edges[-1])
        axis.set_ylim(channels.size, 0)
        axis.set_title(label, fontsize=10.0, pad=5.0)
        axis.set_xticks([-2.0, -1.5, -1.0, -0.5, float(times[-1])])
        axis.set_xticklabels(["−2.0", "−1.5", "−1.0", "−0.5", "−0.016"])
        axis.set_xlabel("Time from self onset (s)")
        axis.set_yticks(y_indices + 0.5, channels[y_indices])
        if position == 0:
            axis.set_ylabel("Electrode")
        else:
            axis.set_yticklabels([])
        axis.tick_params(labelsize=7.8)
        _open_spines(axis)
    coefficient_mappable = ScalarMappable(norm=coefficient_norm, cmap=coefficient_cmap)
    coefficient_mappable.set_array([])
    coefficient_colorbar = figure.colorbar(
        coefficient_mappable, cax=coefficient_caxis, orientation="vertical"
    )
    coefficient_colorbar.set_label("Voltage coefficient (µV)", fontsize=8.8, labelpad=4.0)
    coefficient_colorbar.ax.tick_params(labelsize=7.5)
    figure.text(
        coefficient_bounds.x1 - 0.005,
        coefficient_bounds.y1 + 0.015,
        "Reference: FPP",
        fontsize=8.2,
        ha="right",
        va="bottom",
        color="#4B5563",
    )

    output_root.mkdir(parents=True, exist_ok=True)
    basename = str(plot["output_basename"])
    outputs: list[Path] = []
    for extension in ("svg", "pdf", "png"):
        metadata: dict[str, Any] | None = None
        if extension == "svg":
            metadata = {"Date": None}
        elif extension == "pdf":
            metadata = {"CreationDate": None, "ModDate": None}
        path = output_root / f"{basename}.{extension}"
        figure.savefig(
            path,
            dpi=int(plot["dpi"]) if extension == "png" else None,
            bbox_inches="tight",
            pad_inches=0.04,
            facecolor="white",
            metadata=metadata,
        )
        outputs.append(path)
    plt.close(figure)
    return outputs, {
        "layout_source": str(config["paths"]["earlier_joint_plotter"]),
        "layout_reference": config["paths"].get("earlier_joint_reference"),
        "main_panel": main_record,
        "main_panel_mode": main_panel_mode,
        "main_panel_statistic": "saved observed F statistic",
        "main_panel_smoothing": False,
        "main_panel_channel_averaging": False,
        "main_panel_temporal_interpolation": False,
        "topography_normalization": [0.0, float(bundle["statistic_maximum"])],
        "topography_cmap": str(plot["statistic_cmap"]),
        "topography_indices": {key: int(value) for key, value in indices.items()},
        "topography_corrected_marker_counts": marker_counts,
        "topography_mne_clipping_active": mne_clipping,
        "guide_and_connector_count": guide_count,
        "coefficient_symmetric_normalization_uv": [
            -coefficient_limit,
            coefficient_limit,
        ],
        "coefficient_zero_rgba": list(coefficient_cmap(coefficient_norm(0.0))),
        "coefficient_palette": list(plot["coefficient_cmap_colors"]),
        "coefficient_maps": contrast_labels,
        "coefficient_masking": False,
        "montage": montage_name,
        "mne_version": mne.__version__,
        "panel_frames_added": False,
    }


def render_figure_fig6_style(
    bundle: Mapping[str, Any], config: Mapping[str, Any], output_root: Path
) -> tuple[list[Path], dict[str, Any]]:
    """Render all Figure 5 fields with the Figure 6 A/B trace/topomap plotter."""
    import mne

    plot = config["plot"]
    topography = config["topographies"]
    channels = np.asarray(bundle["channels"], dtype=str)
    times = np.asarray(bundle["times"], dtype=float)
    statistic = np.asarray(bundle["statistic"], dtype=float)
    significant = np.asarray(bundle["significant"], dtype=bool)
    coefficients_uv = np.asarray(bundle["coefficients_uv"], dtype=float)
    indices = dict(bundle["topography_indices"])
    contrast_labels = list(config["analysis_identity"]["display_contrasts"])

    matplotlib.rcParams["svg.hashsalt"] = str(config["version"])
    matplotlib.rcParams["contour.negative_linestyle"] = "solid"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    figure = plt.figure(figsize=tuple(plot["figure_size_inches"]), facecolor="white")
    outer = figure.add_gridspec(
        2,
        1,
        left=0.105,
        right=0.945,
        bottom=0.075,
        top=0.925,
        height_ratios=(1.22, 1.0),
        hspace=0.34,
    )
    joint = outer[0].subgridspec(
        2,
        4,
        height_ratios=(0.88, 1.16),
        width_ratios=(1.0, 1.0, 1.0, 0.075),
        hspace=0.12,
        wspace=0.18,
    )
    joint_topo_axes = [figure.add_subplot(joint[0, index]) for index in range(3)]
    joint_trace_axis = figure.add_subplot(joint[1, :3])
    joint_caxis = figure.add_subplot(joint[:, 3])

    coefficient_grid = outer[1].subgridspec(
        1, 3, width_ratios=(1.0, 1.0, 0.055), wspace=0.30
    )
    coefficient_topo_axes: list[list[Any]] = []
    coefficient_trace_axes: list[Any] = []
    for position in range(2):
        subgrid = coefficient_grid[0, position].subgridspec(
            2, 3, height_ratios=(0.86, 1.14), hspace=0.14, wspace=0.08
        )
        coefficient_topo_axes.append(
            [figure.add_subplot(subgrid[0, index]) for index in range(3)]
        )
        coefficient_trace_axes.append(figure.add_subplot(subgrid[1, :]))
    coefficient_caxis = figure.add_subplot(coefficient_grid[0, 2])

    joint_bounds = outer[0].get_position(figure)
    coefficient_bounds = outer[1].get_position(figure)
    for letter, title, bounds in (
        ("A", plot["joint_title"], joint_bounds),
        ("B", plot["coefficient_title"], coefficient_bounds),
    ):
        figure.text(
            bounds.x0 - 0.040,
            bounds.y1 + 0.024,
            letter,
            fontsize=13,
            fontweight="bold",
            va="bottom",
        )
        figure.text(
            bounds.x0,
            bounds.y1 + 0.024,
            str(title),
            fontsize=11.0,
            fontweight="semibold",
            va="bottom",
        )
    for position, label in enumerate(contrast_labels):
        bounds = coefficient_grid[0, position].get_position(figure)
        figure.text(
            (bounds.x0 + bounds.x1) / 2.0,
            bounds.y1 + 0.003,
            str(label),
            fontsize=9.5,
            ha="center",
            va="bottom",
        )
    figure.text(
        coefficient_bounds.x1 - 0.004,
        coefficient_bounds.y1 + 0.024,
        "Reference: FPP",
        fontsize=8.2,
        ha="right",
        va="bottom",
        color="#4B5563",
    )

    statistic_cmap = matplotlib.colormaps[str(plot["statistic_cmap"])]
    statistic_norm = Normalize(vmin=0.0, vmax=float(bundle["statistic_maximum"]))
    coefficient_limit = float(bundle["coefficient_limit_uv"])
    coefficient_cmap = white_icefire(list(plot["coefficient_cmap_colors"]))
    coefficient_norm = TwoSlopeNorm(
        vmin=-coefficient_limit, vcenter=0.0, vmax=coefficient_limit
    )
    figure6_style = dict(plot["figure6_trace_style"])

    def trace_config(
        y_label: str, background_alpha: float, background_linewidth: float
    ) -> dict[str, Any]:
        return {
            "palette": {
                "trace_colour_source": "shared_topography_colormap",
                "background_alpha": float(background_alpha),
                "background_linewidth": float(background_linewidth),
                "significant_alpha": float(figure6_style["significant_alpha"]),
                "significant_linewidth": float(figure6_style["significant_linewidth"]),
            },
            "plot": {
                "trace_y_label": y_label,
                "trace_x_label": "Time from self onset (s)",
            },
        }

    statistic_limit = float(bundle["statistic_maximum"]) * 1.04
    joint_trace_record = draw_channel_trace_axis(
        joint_trace_axis,
        {"times": times, "statistic": statistic, "significant": significant},
        trace_config(
            "F statistic",
            float(figure6_style["background_alpha"]),
            float(figure6_style["background_linewidth"]),
        ),
        statistic_limit,
        statistic_cmap,
        statistic_norm,
        y_limits=(0.0, statistic_limit),
    )
    coefficient_trace_records: list[dict[str, Any]] = []
    coefficient_trace_limit = coefficient_limit * 1.04
    for axis, coefficient in zip(
        coefficient_trace_axes, coefficients_uv, strict=True
    ):
        coefficient_trace_records.append(
            draw_channel_trace_axis(
                axis,
                {
                    "times": times,
                    "statistic": coefficient,
                    "significant": np.zeros_like(coefficient, dtype=bool),
                },
                trace_config(
                    "Voltage coefficient (µV)",
                    float(figure6_style["coefficient_background_alpha"]),
                    float(figure6_style["coefficient_background_linewidth"]),
                ),
                coefficient_trace_limit,
                coefficient_cmap,
                coefficient_norm,
                y_limits=(-coefficient_trace_limit, coefficient_trace_limit),
            )
        )

    montage_name = str(topography["montage"])
    info = mne.create_info(list(channels), sfreq=64.0, ch_types=["eeg"] * len(channels))
    montage = mne.channels.make_standard_montage(montage_name)
    if list(channels) != montage.ch_names:
        raise ValueError("Part A channels differ from MNE's BioSemi-64 channel order")
    info.set_montage(montage, on_missing="raise")

    marker_counts: dict[str, list[int]] = {"joint": [], "coefficients": []}
    clipping_checks: list[bool] = []
    guide_count = 0

    def draw_topography_set(
        axes: list[Any],
        values: np.ndarray,
        masks: np.ndarray,
        trace_axis: Any,
        trace_upper: float,
        cmap: Any,
        norm: Any,
        marker_group: str,
    ) -> None:
        nonlocal guide_count
        for axis, (label, index) in zip(axes, indices.items(), strict=True):
            mask = np.asarray(masks[:, index], dtype=bool)
            marker_counts[marker_group].append(int(mask.sum()))
            image, contour_set = mne.viz.plot_topomap(
                np.asarray(values[:, index], dtype=float),
                info,
                axes=axis,
                show=False,
                contours=int(topography["contours"]),
                extrapolate="head",
                sphere=None,
                cmap=cmap,
                vlim=(float(norm.vmin), float(norm.vmax)),
                sensors=False,
                mask=mask,
                mask_params={
                    "marker": "o",
                    "markerfacecolor": str(topography["significant_marker_fill"]),
                    "markeredgecolor": str(topography["significant_marker_outline"]),
                    "markeredgewidth": float(topography["significant_marker_edge_width"]),
                    "markersize": float(topography["significant_marker_size"]),
                    "linestyle": "None",
                },
            )
            contour_set.set_linestyle("solid")
            clipping_checks.append(
                bool(image.get_clip_path() is not None and contour_set.get_clip_path() is not None)
            )
            axis.set_title(str(topography["display_labels_ms"][label]), fontsize=8.0, pad=1.0)
            selected_time = float(times[index])
            connector = ConnectionPatch(
                xyA=(0.5, 0.0),
                coordsA=axis.transAxes,
                xyB=(selected_time, trace_upper),
                coordsB=trace_axis.transData,
                color=str(plot["guide_color"]),
                linewidth=float(plot["guide_linewidth"]),
                alpha=0.75,
                clip_on=False,
                zorder=0,
            )
            figure.add_artist(connector)
            trace_axis.axvline(
                selected_time,
                color=str(plot["guide_color"]),
                linewidth=float(plot["guide_linewidth"]),
                alpha=0.75,
                zorder=0,
            )
            guide_count += 1

    draw_topography_set(
        joint_topo_axes,
        statistic,
        significant,
        joint_trace_axis,
        statistic_limit,
        statistic_cmap,
        statistic_norm,
        "joint",
    )
    for axes, trace_axis, coefficient in zip(
        coefficient_topo_axes,
        coefficient_trace_axes,
        coefficients_uv,
        strict=True,
    ):
        draw_topography_set(
            axes,
            coefficient,
            np.zeros_like(coefficient, dtype=bool),
            trace_axis,
            coefficient_trace_limit,
            coefficient_cmap,
            coefficient_norm,
            "coefficients",
        )

    if not all(clipping_checks):
        raise ValueError("MNE standard topomap clipping is not active")
    for caxis, cmap, norm, label in (
        (joint_caxis, statistic_cmap, statistic_norm, "F statistic"),
        (coefficient_caxis, coefficient_cmap, coefficient_norm, "Voltage coefficient (µV)"),
    ):
        mappable = ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array([])
        colorbar = figure.colorbar(mappable, cax=caxis, orientation="vertical")
        colorbar.set_label(label, fontsize=8.8, labelpad=4.0)
        colorbar.ax.tick_params(labelsize=7.5)

    output_root.mkdir(parents=True, exist_ok=True)
    basename = str(plot["output_basename"])
    outputs: list[Path] = []
    for extension in ("svg", "pdf", "png"):
        metadata: dict[str, Any] | None = None
        if extension == "svg":
            metadata = {"Date": None}
        elif extension == "pdf":
            metadata = {"CreationDate": None, "ModDate": None}
        path = output_root / f"{basename}.{extension}"
        figure.savefig(
            path,
            dpi=int(plot["dpi"]),
            bbox_inches="tight",
            pad_inches=0.04,
            facecolor="white",
            metadata=metadata,
        )
        outputs.append(path)
    plt.close(figure)
    return outputs, {
        "renderer_source": "figure6_duration_association_alternatives.draw_channel_trace_axis",
        "main_panel_mode": "figure6_traces",
        "joint_trace": joint_trace_record,
        "coefficient_traces": coefficient_trace_records,
        "joint_topography_normalization": [0.0, float(bundle["statistic_maximum"])],
        "coefficient_topography_normalization_uv": [-coefficient_limit, coefficient_limit],
        "topography_indices": {key: int(value) for key, value in indices.items()},
        "corrected_marker_counts": marker_counts,
        "mne_standard_clipping_all_maps": bool(all(clipping_checks)),
        "topography_count": int(len(clipping_checks)),
        "guide_and_connector_count": guide_count,
        "coefficient_significance_markers": False,
        "coefficient_trace_style": "fully opaque; same linewidth as corrected joint-test sections; descriptive only",
        "coefficient_palette": list(plot["coefficient_cmap_colors"]),
        "montage": montage_name,
        "mne_version": mne.__version__,
        "panel_frames_added": False,
    }


def caption_text(
    verification: Mapping[str, Any], main_panel_mode: str = "traces"
) -> str:
    topographies = verification["topographies"]
    def format_native_ms(value_s: float) -> str:
        return f"{1000.0 * float(value_s):.3f}".replace("-", "−")

    time_text = ", ".join(
        f"{row['display_label_ms']} (nearest native sample "
        f"{format_native_ms(row['actual_time_s'])} ms; "
        f"index {row['native_index']})"
        for row in topographies
    )
    if main_panel_mode == "traces":
        return (
            "**Pre-onset voltage and upcoming speech act.** (A) Complete channel-wise traces show the saved observed "
            "F statistic for the joint 2-df test of SPP and MISC/other relative to FPP across all 64 electrodes "
            "and all 128 native pre-onset samples (−2.000 to −0.015625 s; 64 Hz). Thin semitransparent lines show "
            "all channel traces; thick opaque sections mark exactly the samples with saved final corrected p ≤ .05, "
            "without channel averaging, smoothing, or bridging across gaps. Vertical guides and connectors identify "
            f"the three fixed scalp-map samples: {time_text}. The maps show the same saved F statistic with one "
            "zero-based inferno normalization. The model included self and partner speech act, partner duration, partner "
            "speech fraction, run, time within run, and a participant random intercept. Mixed and Unknown/unresolved "
            "were retained in the fitted model but excluded from the tested 2-df restriction. Inference used 500 saved "
            "dyad-level Rademacher resamples and upper-tail TFCE maximum correction (834 corrected nodes; minimum "
            "corrected p = .003992). This joint result does not establish either individual contrast as significant. "
            "(B) The two saved tested coefficient fields from that same fitted model are shown descriptively relative "
            "to FPP in µV, with one symmetric white-centred ice–fire scale and no coefficient-level significance "
            "markers."
        )
    if main_panel_mode == "figure6_traces":
        display_text = (
            "The Figure 6 A/B channel-trace renderer shows all saved channel values with colours drawn from "
            "the same normalization as the corresponding scalp maps; opaque thick sections mark exactly the "
            "samples with saved final corrected p ≤ .05, without channel averaging, smoothing, temporal "
            "interpolation, or gap bridging. "
        )
    else:
        raise ValueError(f"Unsupported Figure 5 main_panel_mode: {main_panel_mode}")
    return (
        "**Pre-onset voltage and upcoming speech act.** (A) The saved observed F statistic for the joint 2-df "
        "test of SPP and MISC/other relative to FPP is displayed across all 64 electrodes and all 128 native "
        "pre-onset samples (−2.000 to −0.015625 s; 64 Hz). "
        + display_text
        + "Vertical guides and connectors identify "
        f"the three fixed scalp-map samples: {time_text}. The maps show the same saved F statistic with one "
        "zero-based inferno normalization. The model included self and partner speech act, partner duration, partner "
        "speech fraction, run, time within run, and a participant random intercept. Mixed and Unknown/unresolved "
        "were retained in the fitted model but excluded from the tested 2-df restriction. Inference used 500 saved "
        "dyad-level Rademacher resamples and upper-tail TFCE maximum correction (834 corrected nodes; minimum "
        "corrected p = .003992). This joint result does not establish either individual contrast as significant. "
        "(B) The two saved tested coefficient fields from that same fitted model are shown descriptively relative "
        "to FPP in µV using the same Figure 6 A/B scalp-map-plus-channel-trace renderer. These descriptive "
        "coefficient traces are fully opaque and use the same linewidth as the corrected sections in panel A; "
        "this styling does not indicate coefficient-level significance. The coefficient maps share one symmetric "
        "white-centred ice–fire scale and have no coefficient-level significance markers."
    )


def _write_plotted_arrays(output_root: Path, bundle: Mapping[str, Any]) -> Path:
    indices = dict(bundle["topography_indices"])
    path = output_root / "plotted_arrays.npz"
    np.savez_compressed(
        path,
        channel_names=np.asarray(bundle["channels"], dtype=str),
        time_seconds=np.asarray(bundle["times"], dtype=float),
        observed_f=np.asarray(bundle["statistic"], dtype=float),
        corrected_p=np.asarray(bundle["corrected_p"], dtype=float),
        significant=np.asarray(bundle["significant"], dtype=bool),
        coefficients_microvolts=np.asarray(bundle["coefficients_uv"], dtype=float),
        topography_labels=np.asarray(list(indices), dtype=str),
        topography_indices=np.asarray(list(indices.values()), dtype=np.int64),
        topography_f=np.asarray(bundle["statistic"], dtype=float)[
            :, np.asarray(list(indices.values()), dtype=int)
        ],
    )
    return path


def verify_saved_outputs(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_yaml(config_path)
    output_root = repository_path(str(config["paths"]["output_root"]), config_path)
    bundle, _ = load_verified_bundle(config, config_path)
    with np.load(output_root / "plotted_arrays.npz", allow_pickle=False) as plotted:
        labels = np.asarray(plotted["topography_labels"], dtype=str)
        indices = np.asarray(plotted["topography_indices"], dtype=int)
        expected_indices = np.asarray(list(bundle["topography_indices"].values()), dtype=int)
        main_panel_mode = str(config["plot"].get("main_panel_mode", "traces"))
        checks = {
            "observed_f_exact": np.array_equal(
                plotted["observed_f"], bundle["statistic"]
            ),
            "corrected_p_exact": np.array_equal(
                plotted["corrected_p"], bundle["corrected_p"]
            ),
            "corrected_mask_exact": np.array_equal(
                plotted["significant"], bundle["significant"]
            ),
            "coefficient_maps_exact": np.array_equal(
                plotted["coefficients_microvolts"], bundle["coefficients_uv"]
            ),
            "channel_order_exact": np.array_equal(
                plotted["channel_names"], bundle["channels"]
            ),
            "time_vector_exact": np.array_equal(
                plotted["time_seconds"], bundle["times"]
            ),
            "topography_indices_exact": np.array_equal(indices, expected_indices),
            "topography_labels_exact": np.array_equal(
                labels, np.asarray(list(bundle["topography_indices"]), dtype=str)
            ),
            "topography_samples_exact": np.array_equal(
                plotted["topography_f"],
                np.asarray(bundle["statistic"])[:, expected_indices],
            ),
            "requested_main_panel_mode": main_panel_mode
            in {"traces", "figure6_traces"},
        }
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        failed = sorted(key for key, passed in checks.items() if not passed)
        raise ValueError(f"Corrected Figure 5 saved-output verification failed: {failed}")
    result = {"status": "passed", "checks": checks}
    write_json(output_root / "saved_output_verification.json", result)
    return result


def _manuscript_reference_audit(output_root: Path) -> Path:
    path = output_root / "MANUSCRIPT_REFERENCE_AUDIT.md"
    path.write_text(
        "# Figure 5 manuscript-reference audit\n\n"
        "The release manifest now points Figure 5 to the substantive "
        "`self_act_linguistic_voltage_followup/v2/part_a` 2-df joint test. "
        "The preserved superseded `v1` package still documents the separate revised-primary "
        "five-category 4-df render for provenance only; the superseded `v2` package preserves "
        "the earlier channel-trace display of the correct 2-df result. No manuscript source document is stored "
        "in this integration repository. Any external manuscript sentence, caption, cross-reference, "
        "or supplement that still describes Figure 5 as the revised-primary four-contrast/Wald-over-four "
        "result must be updated to the substantive 2-df SPP and MISC/other versus FPP joint test.\n",
        encoding="utf-8",
    )
    return path


def run(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_yaml(config_path)
    output_root = repository_path(str(config["paths"]["output_root"]), config_path)
    bundle, verification = load_verified_bundle(config, config_path)
    main_panel_mode = str(config["plot"].get("main_panel_mode", "traces"))
    if main_panel_mode == "figure6_traces":
        figure_paths, rendering = render_figure_fig6_style(
            bundle, config, output_root
        )
    else:
        figure_paths, rendering = render_figure(bundle, config, output_root)
    caption = caption_text(verification, main_panel_mode=main_panel_mode)
    prohibited = "".join(("omni", "bus"))
    visible_text = " ".join(
        [
            str(config["plot"]["title"]),
            str(config["plot"]["joint_title"]),
            str(config["plot"]["coefficient_title"]),
            caption,
        ]
    ).lower()
    if prohibited in visible_text:
        raise ValueError("Prohibited terminology is present in corrected Figure 5 visible text")

    output_root.mkdir(parents=True, exist_ok=True)
    caption_path = output_root / "CAPTION.md"
    caption_path.write_text(caption + "\n", encoding="utf-8")
    command_path = output_root / "PLOTTING_COMMAND.txt"
    repository_root = Path(__file__).resolve().parents[3]
    try:
        config_argument = config_path.relative_to(repository_root)
    except ValueError:
        config_argument = config_path
    command_path.write_text(
        "MNE_DONTWRITE_HOME=true NUMBA_CACHE_DIR=/tmp/numba-figure5-followup "
        "MPLCONFIGDIR=/tmp/mpl-figure5-followup PYTHONPATH=src /opt/miniconda3/bin/python "
        "-m turntaking.revision.figure5_self_speech_act_voltage_followup "
        f"--config {config_argument}\n"
        "MNE_DONTWRITE_HOME=true PYTHONPATH=src /opt/miniconda3/bin/python "
        "-m turntaking.revision.figure5_self_speech_act_voltage_followup "
        f"--config {config_argument} "
        "--verify-saved-output\n",
        encoding="utf-8",
    )
    snapshot_path = output_root / "PLOTTING_CONFIG.yaml"
    snapshot_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    pd.DataFrame(verification["input_files"]).to_csv(
        output_root / "input_manifest.csv", index=False
    )
    plotted_arrays_path = _write_plotted_arrays(output_root, bundle)
    audit_path = _manuscript_reference_audit(output_root)
    verification["rendering"] = rendering
    verification["visible_text_checks"] = {
        "prohibited_term_absent": True,
        "individual_contrast_significance_claim_absent": True,
        "joint_test_limitation_present": True,
    }
    verification["figure_files"] = [str(path) for path in figure_paths]
    verification["visual_inspection"] = {"status": "pending_manual_inspection"}
    verification_path = output_root / "verification.json"
    write_json(verification_path, verification)
    saved_output = verify_saved_outputs(config_path)
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    verification["saved_output_verification"] = saved_output
    write_json(verification_path, verification)

    artifact_paths = [
        *figure_paths,
        caption_path,
        command_path,
        snapshot_path,
        output_root / "input_manifest.csv",
        plotted_arrays_path,
        output_root / "saved_output_verification.json",
        audit_path,
        verification_path,
    ]
    provenance = {
        "analysis": "final Figure 5 from substantive self-speech-act voltage follow-up Part A",
        "analysis_version": config["analysis_identity"]["analysis_version"],
        "version": config["version"],
        "created_at": datetime.now(UTC).isoformat(),
        "plotting_only": True,
        "model_fitting": False,
        "resampling": False,
        "eligibility_changes": False,
        "supersedes_render_only": "outputs/revision/figure5_self_speech_act_voltage/v1",
        "earlier_joint_plotter": {
            "path": str(_input_paths(config, config_path)["earlier_joint_plotter"]),
            "sha256": config["inputs"]["expected_sha256"]["earlier_joint_plotter"],
            **(
                {
                    "reference_path": str(_input_paths(config, config_path)["earlier_joint_reference"]),
                    "reference_sha256": config["inputs"]["expected_sha256"]["earlier_joint_reference"],
                }
                if not config["paths"].get("source_release_root")
                else {}
            ),
        },
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "artifact_sha256": {path.name: sha256_file(path) for path in artifact_paths},
        "software": {
            "python": os.sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "mne": rendering["mne_version"],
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
            "PNG, SVG, and rendered PDF contain the same two-section joint-trace and coefficient layout",
            "all 64 channel traces remain visible across the complete native pre-onset domain",
            "thick corrected segments remain visually distinct and no gaps are bridged",
            "the requested scalp-map times and their guide connectors are legible and aligned to the recorded native samples",
            "all three scalp maps share one zero-based inferno normalization",
            "the two descriptive coefficient maps share one symmetric white-centred scale",
            "no enclosing panel boxes, clipped tails, individual-contrast significance markers, or prohibited visible terminology are present",
        ],
    }
    write_json(verification_path, verification)
    provenance_path = output_root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["artifact_sha256"]["verification.json"] = sha256_file(verification_path)
    write_json(provenance_path, provenance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verify-saved-output", action="store_true")
    parser.add_argument("--finalize-visual-inspection", action="store_true")
    args = parser.parse_args()
    if args.verify_saved_output:
        print(json.dumps(verify_saved_outputs(args.config), indent=2))
    elif args.finalize_visual_inspection:
        finalize_visual_inspection(args.config)
        print(json.dumps({"status": "visual_inspection_recorded"}, indent=2))
    else:
        result = run(args.config)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "topographies": result["topographies"],
                    "significant_nodes": result["arrays"][
                        "corrected_significant_nodes"
                    ],
                    "minimum_corrected_p": result["arrays"][
                        "minimum_corrected_p"
                    ],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
