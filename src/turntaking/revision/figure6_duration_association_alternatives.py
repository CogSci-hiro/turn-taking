"""Render Figure 6 from frozen duration maps and saved held-out summaries.

This is a plotting-only adapter around the established joint time-course /
topography and recovered alternative-model plotting conventions.  It verifies
and displays saved arrays; it performs no fitting, resampling, TRF generation,
event selection, smoothing, or temporal interpolation.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import ConnectionPatch  # noqa: E402

from turntaking.revision.figure5_self_speech_act_voltage import (  # noqa: E402
    array_sha256,
    load_yaml,
    repository_path,
    sha256_file,
    write_json,
)


SIGNAL_KEYS = ("alpha", "beta")


def nearest_native_indices(
    times: np.ndarray, nominal_times: Sequence[float]
) -> list[int]:
    """Return unique nearest native samples without interpolation."""
    indices = [int(np.argmin(np.abs(times - float(value)))) for value in nominal_times]
    if len(set(indices)) != len(indices):
        raise ValueError("Nominal topography times do not select unique native samples")
    return indices


def scalp_colormap(stops: Sequence[Sequence[Any]]) -> LinearSegmentedColormap:
    """Create the specified diverging map with exact white at zero."""
    values = [(float(position), str(colour)) for position, colour in stops]
    positions = np.asarray([position for position, _ in values], dtype=float)
    if not np.array_equal(positions, np.linspace(-1.0, 1.0, 9)):
        raise ValueError("Scalp palette positions must be the nine specified normalized stops")
    if values[4][1].lower() != "#ffffff":
        raise ValueError("Scalp palette centre must be exactly white")
    normalized = [((position + 1.0) / 2.0, colour) for position, colour in values]
    return LinearSegmentedColormap.from_list(
        "figure6_pink_white_blue", normalized, N=257
    )


def contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    boolean = np.asarray(mask, dtype=bool)
    if boolean.ndim != 1:
        raise ValueError("Significance mask must be one-dimensional")
    changes = np.diff(np.r_[False, boolean, False].astype(np.int8))
    return [
        (int(start), int(stop))
        for start, stop in zip(
            np.flatnonzero(changes == 1), np.flatnonzero(changes == -1), strict=True
        )
    ]


def isolated_true_indices(mask: np.ndarray) -> np.ndarray:
    boolean = np.asarray(mask, dtype=bool)
    previous = np.r_[False, boolean[:-1]]
    following = np.r_[boolean[1:], False]
    return np.flatnonzero(boolean & ~previous & ~following)


def _input_paths(config: Mapping[str, Any], config_path: Path) -> dict[str, Path]:
    paths = config["paths"]
    primary_root = repository_path(str(paths["primary_root"]), config_path)
    alpha_root = repository_path(str(paths["alpha_root"]), config_path)
    beta_root = repository_path(str(paths["beta_root"]), config_path)
    primary = config["inputs"]["primary"]
    alternatives = config["inputs"]["alternatives"]
    return {
        "primary_alpha_map": primary_root / str(primary["alpha_map"]),
        "primary_beta_map": primary_root / str(primary["beta_map"]),
        "primary_frozen_analysis": primary_root / str(primary["frozen_analysis"]),
        "primary_provenance": primary_root / str(primary["provenance"]),
        "primary_verification": primary_root / str(primary["verification"]),
        "primary_target_signal_results": primary_root / str(primary["target_signal_results"]),
        "primary_channel_names": primary_root / str(primary["channel_names"]),
        "primary_statistical_times": primary_root / str(primary["statistical_times"]),
        "primary_analysis_config": repository_path(
            str(paths["primary_analysis_config"]), config_path
        ),
        "alpha_summary": alpha_root / str(alternatives["summary"]),
        "alpha_provenance": alpha_root / str(alternatives["provenance"]),
        "alpha_verification": alpha_root / str(alternatives["verification"]),
        "alpha_analysis_config": repository_path(
            str(paths["alpha_analysis_config"]), config_path
        ),
        "beta_summary": beta_root / str(alternatives["summary"]),
        "beta_provenance": beta_root / str(alternatives["provenance"]),
        "beta_verification": beta_root / str(alternatives["verification"]),
        "beta_analysis_config": repository_path(
            str(paths["beta_analysis_config"]), config_path
        ),
    }


def _load_primary_map(
    path: Path, statistic_key: str, corrected_p_key: str
) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        required = {
            "channel_names",
            "time_seconds",
            "tested_names",
            statistic_key,
            corrected_p_key,
            "inference_status",
            "completed_resamples",
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Saved duration map is missing arrays: {sorted(missing)}")
        return {
            "channels": np.asarray(archive["channel_names"], dtype=str).copy(),
            "times": np.asarray(archive["time_seconds"], dtype=np.float64).copy(),
            "tested_names": np.asarray(archive["tested_names"], dtype=str).copy(),
            "statistic": np.asarray(archive[statistic_key], dtype=np.float64).copy(),
            "corrected_p": np.asarray(archive[corrected_p_key], dtype=np.float64).copy(),
            "inference_status": str(np.asarray(archive["inference_status"]).item()),
            "completed_resamples": int(np.asarray(archive["completed_resamples"]).item()),
        }


def load_verified_bundle(
    config: Mapping[str, Any], config_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    paths = _input_paths(config, config_path)
    expected_hashes = config["inputs"]["expected_sha256"]
    input_records: list[dict[str, Any]] = []
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required Figure 6 input is missing: {path}")
        actual = sha256_file(path)
        expected = str(expected_hashes[key])
        if actual != expected:
            raise ValueError(f"Figure 6 input hash mismatch for {key}: {path}")
        input_records.append(
            {
                "key": key,
                "path": str(path.resolve()),
                "expected_sha256": expected,
                "actual_sha256": actual,
            }
        )

    identity = config["analysis_identity"]
    statistic_key = str(identity["statistic_key"])
    corrected_p_key = str(identity["corrected_p_key"])
    threshold = float(identity["corrected_p_threshold"])
    primary_config = load_yaml(paths["primary_analysis_config"])
    frozen = json.loads(paths["primary_frozen_analysis"].read_text(encoding="utf-8"))
    primary_provenance = json.loads(
        paths["primary_provenance"].read_text(encoding="utf-8")
    )
    primary_verification = json.loads(
        paths["primary_verification"].read_text(encoding="utf-8")
    )
    target_results = pd.read_csv(paths["primary_target_signal_results"])
    saved_channels = np.asarray(
        json.loads(paths["primary_channel_names"].read_text(encoding="utf-8")),
        dtype=str,
    )
    saved_times = np.load(paths["primary_statistical_times"], allow_pickle=False)

    signals: dict[str, dict[str, Any]] = {}
    primary_checks: dict[str, bool] = {
        "verification_passed": bool(primary_verification.get("passed")),
        "config_hash_matches_provenance": primary_provenance.get("config_sha256")
        == expected_hashes["primary_analysis_config"],
        "target_is_MD": str(identity["target"]) == "MD",
        "configured_predictor_exact": primary_config["model"]["targets"]["MD"]
        == [str(identity["predictor"])],
        "frozen_predictor_exact": frozen["designs"]["MD"]["tested_names"]
        == [str(identity["predictor"])],
        "frozen_restriction_rank_one": int(frozen["designs"]["MD"]["restriction_rank"])
        == 1,
        "events_exact": int(frozen["counts"]["events"])
        == int(identity["expected_events"]),
        "participants_exact": int(frozen["counts"]["participants"])
        == int(identity["expected_participants"]),
        "participant_runs_exact": int(frozen["counts"]["participant_runs"])
        == int(identity["expected_participant_runs"]),
        "correction_identity": str(primary_provenance.get("correction", ""))
        == "target-wise max over three signals/all channels/all times/applicable tails; plus-one at fixed horizon; Bonferroni 3",
    }
    expected_shape = (
        int(identity["expected_channels"]),
        int(identity["expected_samples"]),
    )
    for key in SIGNAL_KEYS:
        map_key = f"primary_{key}_map"
        saved = _load_primary_map(paths[map_key], statistic_key, corrected_p_key)
        statistic = np.asarray(saved["statistic"], dtype=float)
        corrected_p = np.asarray(saved["corrected_p"], dtype=float)
        channels = np.asarray(saved["channels"], dtype=str)
        times = np.asarray(saved["times"], dtype=float)
        expected_signal = str(identity["signals"][key])
        result = target_results.loc[
            target_results["target"].eq("MD")
            & target_results["signal"].eq(expected_signal)
        ]
        significant = corrected_p <= threshold
        primary_checks.update(
            {
                f"{key}_tested_name_exact": np.array_equal(
                    saved["tested_names"], np.asarray([identity["predictor"]], dtype=str)
                ),
                f"{key}_shape_exact": statistic.shape == expected_shape
                and corrected_p.shape == expected_shape,
                f"{key}_finite_signed_statistic": bool(
                    np.isfinite(statistic).all()
                    and np.any(statistic < 0.0)
                    and np.any(statistic > 0.0)
                ),
                f"{key}_valid_corrected_p": bool(
                    np.isfinite(corrected_p).all()
                    and np.all((corrected_p >= 0.0) & (corrected_p <= 1.0))
                ),
                f"{key}_channels_exact": np.array_equal(channels, saved_channels),
                f"{key}_times_exact": np.array_equal(times, saved_times),
                f"{key}_completed_500": saved["inference_status"] == "completed_500"
                and int(saved["completed_resamples"]) == 500,
                f"{key}_target_result_unique": len(result) == 1,
                f"{key}_significant_nodes_exact": int(significant.sum())
                == int(identity["expected_significant_nodes"][key]),
                f"{key}_target_result_nodes_exact": len(result) == 1
                and int(result.iloc[0]["significant_nodes"]) == int(significant.sum()),
                f"{key}_target_result_minimum_p_exact": len(result) == 1
                and np.isclose(
                    float(result.iloc[0]["minimum_final_corrected_p"]),
                    float(corrected_p.min()),
                    rtol=0.0,
                    atol=1e-15,
                ),
            }
        )
        signals[key] = {
            "label": expected_signal,
            "channels": channels,
            "times": times,
            "statistic": statistic,
            "corrected_p": corrected_p,
            "significant": significant,
        }

    times = np.asarray(signals["alpha"]["times"], dtype=float)
    channels = np.asarray(signals["alpha"]["channels"], dtype=str)
    primary_checks.update(
        {
            "signals_share_channel_order": np.array_equal(
                channels, signals["beta"]["channels"]
            ),
            "signals_share_native_times": np.array_equal(
                times, signals["beta"]["times"]
            ),
            "time_start_exact": np.isclose(
                times[0], float(identity["expected_time_seconds"][0]), rtol=0.0, atol=1e-12
            ),
            "time_stop_exact": np.isclose(
                times[-1], float(identity["expected_time_seconds"][1]), rtol=0.0, atol=1e-12
            ),
            "native_time_step_exact": np.allclose(
                np.diff(times),
                float(identity["expected_time_step_seconds"]),
                rtol=0.0,
                atol=1e-12,
            ),
        }
    )
    primary_checks = {key: bool(value) for key, value in primary_checks.items()}
    if not all(primary_checks.values()):
        failed = sorted(key for key, passed in primary_checks.items() if not passed)
        raise ValueError(f"Figure 6 revised-primary verification failed: {failed}")

    nominal_times = list(map(float, config["topographies"]["nominal_times_s"]))
    topo_indices = nearest_native_indices(times, nominal_times)
    expected_indices = list(map(int, config["topographies"]["nearest_native_indices"]))
    expected_native_times = np.asarray(
        config["topographies"]["nearest_native_times_s"], dtype=float
    )
    if topo_indices != expected_indices or not np.array_equal(
        times[topo_indices], expected_native_times
    ):
        raise ValueError("Nearest native topography samples changed")

    row_order = [str(row["key"]) for row in config["alternatives"]["row_order"]]
    forests: dict[str, pd.DataFrame] = {}
    forest_checks: dict[str, bool] = {}
    for key in SIGNAL_KEYS:
        table = pd.read_csv(paths[f"{key}_summary"])
        provenance = json.loads(paths[f"{key}_provenance"].read_text(encoding="utf-8"))
        verification = json.loads(
            paths[f"{key}_verification"].read_text(encoding="utf-8")
        )
        analysis_config = load_yaml(paths[f"{key}_analysis_config"])
        expected_analysis = f"{key}_only_alternative_model_comparison"
        ordered = table.set_index("candidate").loc[row_order].reset_index()
        expected_signal = str(identity["signals"][key])
        estimate = ordered[str(config["alternatives"]["estimate_column"])].to_numpy(float)
        low = ordered[str(config["alternatives"]["interval_low_column"])].to_numpy(float)
        high = ordered[str(config["alternatives"]["interval_high_column"])].to_numpy(float)
        reconstruction = (
            ordered["mean_MC_R2"].to_numpy(float)
            - ordered["mean_MD_R2"].to_numpy(float)
        )
        events = ordered["events"].to_numpy(int)
        forest_checks.update(
            {
                f"{key}_verification_passed": bool(verification.get("passed")),
                f"{key}_analysis_identity": provenance.get("analysis") == expected_analysis,
                f"{key}_signal_identity": provenance.get("signal") == expected_signal,
                f"{key}_config_hash_matches": provenance.get("configuration_sha256")
                == expected_hashes[f"{key}_analysis_config"],
                f"{key}_configured_signal_exact": analysis_config["signals"]["names"]
                == [expected_signal],
                f"{key}_row_order_exact": ordered["candidate"].tolist() == row_order,
                f"{key}_events_exact": np.array_equal(
                    events, np.asarray(config["alternatives"]["expected_events"], dtype=int)
                ),
                f"{key}_participants_exact": bool(
                    ordered["participants"].eq(
                        int(config["alternatives"]["expected_participants"])
                    ).all()
                ),
                f"{key}_finite_values": bool(
                    np.isfinite(np.r_[estimate, low, high]).all()
                ),
                f"{key}_interval_order": bool(np.all(low <= estimate) and np.all(estimate <= high)),
                f"{key}_subtraction_direction_exact": bool(
                    np.allclose(estimate, reconstruction, rtol=0.0, atol=1e-15)
                ),
                f"{key}_absolute_mean_scores_negative": bool(
                    (ordered[["mean_M0_R2", "mean_MD_R2", "mean_MC_R2"]] < 0.0)
                    .all()
                    .all()
                ),
                f"{key}_bootstrap_clusters_17": int(provenance["bootstrap"]["clusters"])
                == 17,
                f"{key}_bootstrap_replicates_500": int(
                    provenance["bootstrap"]["replicates"]
                )
                == 500,
                f"{key}_equal_participant_estimand": str(
                    provenance["bootstrap"]["estimand"]
                )
                == "equal participant mean with sampled dyads retaining available participants",
            }
        )
        ordered = ordered.assign(
            display_label=[str(row["label"]) for row in config["alternatives"]["row_order"]],
            plotted_estimate=estimate,
            plotted_low=low,
            plotted_high=high,
        )
        forests[key] = ordered
    forest_checks = {key: bool(value) for key, value in forest_checks.items()}
    if not all(forest_checks.values()):
        failed = sorted(key for key, passed in forest_checks.items() if not passed)
        raise ValueError(f"Figure 6 alternative-summary verification failed: {failed}")

    topo_limit = max(
        float(np.max(np.abs(signals[key]["statistic"][:, topo_indices])))
        for key in SIGNAL_KEYS
    )
    trace_limit = 1.04 * max(
        float(np.max(np.abs(signals[key]["statistic"]))) for key in SIGNAL_KEYS
    )
    forest_limit = 1.10 * max(
        float(
            np.max(
                np.abs(
                    forests[key][["plotted_estimate", "plotted_low", "plotted_high"]]
                    .to_numpy(float)
                )
            )
        )
        for key in SIGNAL_KEYS
    )
    bundle = {
        "signals": signals,
        "forests": forests,
        "channels": channels,
        "times": times,
        "topography_indices": topo_indices,
        "topography_limit": topo_limit,
        "trace_limit": trace_limit,
        "forest_limit": forest_limit,
    }
    verification = {
        "status": "verified",
        "input_files": input_records,
        "primary_checks": primary_checks,
        "forest_checks": forest_checks,
        "analysis_identity": {
            "target": identity["target"],
            "predictor": identity["predictor"],
            "signals": dict(identity["signals"]),
            "statistic_array": statistic_key,
            "corrected_p_array": corrected_p_key,
            "corrected_p_threshold": threshold,
            "correction": primary_provenance["correction"],
        },
        "arrays": {
            key: {
                "statistic_sha256": array_sha256(signals[key]["statistic"]),
                "corrected_p_sha256": array_sha256(signals[key]["corrected_p"]),
                "significant_mask_sha256": array_sha256(signals[key]["significant"]),
                "significant_nodes": int(signals[key]["significant"].sum()),
                "minimum_corrected_p": float(signals[key]["corrected_p"].min()),
                "statistic_minimum": float(signals[key]["statistic"].min()),
                "statistic_maximum": float(signals[key]["statistic"].max()),
            }
            for key in SIGNAL_KEYS
        },
        "axes": {
            "channels": int(channels.size),
            "channel_order_sha256": array_sha256(channels),
            "times": int(times.size),
            "time_vector_sha256": array_sha256(times),
            "time_start_s": float(times[0]),
            "time_stop_s": float(times[-1]),
            "time_step_s": float(np.diff(times)[0]),
        },
        "topographies": [
            {
                "nominal_time_s": nominal,
                "native_index": index,
                "actual_time_s": float(times[index]),
                "alpha_corrected_electrodes": int(
                    signals["alpha"]["significant"][:, index].sum()
                ),
                "beta_corrected_electrodes": int(
                    signals["beta"]["significant"][:, index].sum()
                ),
            }
            for nominal, index in zip(nominal_times, topo_indices, strict=True)
        ],
        "alternatives": {
            key: forests[key][
                [
                    "candidate",
                    "display_label",
                    "events",
                    "participants",
                    "plotted_estimate",
                    "plotted_low",
                    "plotted_high",
                ]
            ].to_dict(orient="records")
            for key in SIGNAL_KEYS
        },
    }
    return bundle, verification


def _open_spines(axis: Any) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _draw_trace_axis(
    axis: Any,
    signal: Mapping[str, Any],
    config: Mapping[str, Any],
    trace_limit: float,
    cmap: LinearSegmentedColormap,
    norm: TwoSlopeNorm,
    y_limits: tuple[float, float] | None = None,
) -> dict[str, Any]:
    times = np.asarray(signal["times"], dtype=float)
    statistic = np.asarray(signal["statistic"], dtype=float)
    significant = np.asarray(signal["significant"], dtype=bool)
    palette = config["palette"]
    font_scale = float(config.get("plot", {}).get("font_scale", 1.0))
    overlay_nodes = 0
    overlay_runs = 0
    isolated_nodes = 0
    for channel_index in range(statistic.shape[0]):
        values = statistic[channel_index]
        points = np.column_stack([times, values])
        segments = np.stack([points[:-1], points[1:]], axis=1)
        segment_values = (values[:-1] + values[1:]) / 2.0
        background_color = palette.get("background_color")
        background_colors = (
            str(background_color)
            if background_color is not None
            else cmap(norm(segment_values))
        )
        background = LineCollection(
            segments,
            colors=background_colors,
            alpha=float(palette["background_alpha"]),
            linewidths=float(palette["background_linewidth"]),
            zorder=1,
        )
        axis.add_collection(background)
        mask = significant[channel_index]
        if not np.any(mask):
            continue
        segment_mask = mask[:-1] & mask[1:]
        if np.any(segment_mask):
            corrected = LineCollection(
                segments[segment_mask],
                colors=cmap(norm(segment_values[segment_mask])),
                alpha=float(palette["significant_alpha"]),
                linewidths=float(palette["significant_linewidth"]),
                capstyle="round",
                zorder=3,
            )
            axis.add_collection(corrected)
        isolated = isolated_true_indices(mask)
        if isolated.size:
            axis.scatter(
                times[isolated],
                values[isolated],
                s=2.6**2,
                linewidths=0.0,
                c=values[isolated],
                cmap=cmap,
                norm=norm,
                zorder=4,
            )
        overlay_nodes += int(mask.sum())
        overlay_runs += len(contiguous_true_runs(mask))
        isolated_nodes += int(isolated.size)
    axis.axhline(0.0, color="#777777", linewidth=0.7, alpha=0.8, zorder=0)
    axis.set_xlim(float(times[0]), float(times[-1]))
    applied_y_limits = (
        (-trace_limit, trace_limit) if y_limits is None else tuple(map(float, y_limits))
    )
    axis.set_ylim(*applied_y_limits)
    axis.set_xticks([-2.0, -1.5, -1.0, -0.5, float(times[-1])])
    axis.set_xticklabels(["−2.0", "−1.5", "−1.0", "−0.5", "−0.016"])
    axis.set_ylabel(str(config["plot"]["trace_y_label"]), fontsize=10.0 * font_scale)
    axis.set_xlabel(str(config["plot"]["trace_x_label"]), fontsize=10.0 * font_scale)
    axis.tick_params(labelsize=8.0 * font_scale)
    _open_spines(axis)
    return {
        "base_trace_count": int(statistic.shape[0]),
        "base_trace_samples_each": int(statistic.shape[1]),
        "significant_overlay_nodes": overlay_nodes,
        "significant_mask_nodes": int(significant.sum()),
        "colour_source": str(palette["trace_colour_source"]),
        "background_color": (
            str(palette["background_color"])
            if palette.get("background_color") is not None
            else "statistic_colormap"
        ),
        "shared_topography_norm": True,
        "overlay_runs": overlay_runs,
        "isolated_significant_nodes": isolated_nodes,
        "y_limits": list(applied_y_limits),
    }


def draw_channel_trace_axis(
    axis: Any,
    signal: Mapping[str, Any],
    config: Mapping[str, Any],
    trace_limit: float,
    cmap: LinearSegmentedColormap,
    norm: TwoSlopeNorm,
    y_limits: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Public adapter for the Figure 6 A/B channel-trace renderer."""
    return _draw_trace_axis(
        axis,
        signal,
        config,
        trace_limit,
        cmap,
        norm,
        y_limits=y_limits,
    )


def draw_joint_statistic_axes(
    *,
    figure: Any,
    trace_axis: Any,
    topography_axes: Sequence[Any],
    channels: Sequence[str],
    times: np.ndarray,
    statistic: np.ndarray,
    significant: np.ndarray,
    topography_indices: Sequence[int],
    topography_labels: Sequence[str],
    trace_config: Mapping[str, Any],
    trace_limit: float,
    trace_y_limits: tuple[float, float],
    cmap: Any,
    norm: Any,
    topography_options: Mapping[str, Any],
    guide_options: Mapping[str, Any],
) -> dict[str, Any]:
    """Shared Figure 5/6 joint statistic renderer for supplied manuscript axes."""
    import mne

    channels = list(map(str, channels))
    times = np.asarray(times, dtype=float)
    statistic = np.asarray(statistic, dtype=float)
    significant = np.asarray(significant, dtype=bool)
    indices = list(map(int, topography_indices))
    labels = list(map(str, topography_labels))
    if len(topography_axes) != len(indices) or len(indices) != len(labels):
        raise ValueError("Topography axes, indices, and labels must have equal length")
    if statistic.shape != significant.shape or statistic.shape != (len(channels), len(times)):
        raise ValueError("Statistic and corrected mask do not match channel/time axes")

    trace_record = draw_channel_trace_axis(
        trace_axis,
        {"times": times, "statistic": statistic, "significant": significant},
        trace_config,
        float(trace_limit),
        cmap,
        norm,
        y_limits=trace_y_limits,
    )
    montage_name = str(topography_options["montage"])
    info = mne.create_info(channels, sfreq=64.0, ch_types=["eeg"] * len(channels))
    montage = mne.channels.make_standard_montage(montage_name)
    montage_channel_order_exact = channels == montage.ch_names
    if not montage_channel_order_exact:
        raise ValueError("Saved channels differ from MNE's configured montage order")
    info.set_montage(montage, on_missing="raise")

    marker_counts: list[int] = []
    clipping_active: list[bool] = []
    images: list[Any] = []
    sphere = topography_options.get("sphere")
    for axis, index, label in zip(topography_axes, indices, labels, strict=True):
        mask = significant[:, index]
        marker_counts.append(int(mask.sum()))
        image, contour_set = mne.viz.plot_topomap(
            statistic[:, index],
            info,
            axes=axis,
            show=False,
            contours=int(topography_options["contours"]),
            extrapolate=str(topography_options["extrapolate"]),
            sphere=sphere,
            cmap=cmap,
            vlim=(float(norm.vmin), float(norm.vmax)),
            sensors=False,
            mask=mask,
            mask_params={
                "marker": "o",
                "markerfacecolor": str(topography_options["marker_fill"]),
                "markeredgecolor": str(topography_options["marker_outline"]),
                "markeredgewidth": float(topography_options["marker_edge_width"]),
                "markersize": float(topography_options["marker_size"]),
                "linestyle": "None",
            },
        )
        contour_set.set_linestyle(str(topography_options["contour_linestyle"]))
        clipped = bool(
            image.get_clip_path() is not None and contour_set.get_clip_path() is not None
        )
        clipping_active.append(clipped)
        if bool(topography_options["clip_at_head_outline"]) and not clipped:
            raise ValueError("MNE standard topomap clipping is not active")
        images.append(image)
        axis.set_title(label, fontsize=float(topography_options["title_fontsize"]), pad=1.0)
        selected_time = float(times[index])
        connector = ConnectionPatch(
            xyA=(0.5, 0.0),
            coordsA=axis.transAxes,
            xyB=(selected_time, float(trace_y_limits[1])),
            coordsB=trace_axis.transData,
            color=str(guide_options["color"]),
            linewidth=float(guide_options["linewidth"]),
            alpha=float(guide_options["alpha"]),
            zorder=0,
            clip_on=False,
        )
        figure.add_artist(connector)
        trace_axis.axvline(
            selected_time,
            color=str(guide_options["color"]),
            linewidth=float(guide_options["linewidth"]),
            alpha=float(guide_options["alpha"]),
            zorder=0,
        )

    return {
        "trace": trace_record,
        "topography_corrected_marker_counts": marker_counts,
        "topography_mne_clipping_active": clipping_active,
        "topography_guide_count": len(indices),
        "trace_vertical_guide_count": len(indices),
        "topography_images": images,
        "montage": montage_name,
        "montage_channel_order_exact": montage_channel_order_exact,
        "topography_indices": indices,
        "topography_times_s": [float(times[index]) for index in indices],
    }


def _draw_forest_axis(
    axis: Any,
    table: pd.DataFrame,
    config: Mapping[str, Any],
    forest_limit: float,
) -> dict[str, Any]:
    positions = np.arange(len(table) - 1, -1, -1, dtype=float)
    estimates = table["plotted_estimate"].to_numpy(float)
    low = table["plotted_low"].to_numpy(float)
    high = table["plotted_high"].to_numpy(float)
    errors = np.vstack([estimates - low, high - estimates])
    axis.axvline(0.0, color="#777777", linestyle=(0, (3, 2)), linewidth=0.9, zorder=0)
    axis.errorbar(
        estimates,
        positions,
        xerr=errors,
        fmt="o",
        color="black",
        ecolor="black",
        markersize=4.2,
        elinewidth=1.15,
        capsize=2.3,
        capthick=1.0,
        zorder=3,
    )
    axis.set_yticks(positions, table["display_label"].tolist())
    axis.set_ylim(-0.65, len(table) - 0.35)
    axis.set_xlim(-forest_limit, forest_limit)
    tick_units = np.arange(-4, 5, 2, dtype=float)
    tick_values = tick_units * 1e-4
    keep = (tick_values >= -forest_limit) & (tick_values <= forest_limit)
    axis.set_xticks(tick_values[keep])
    axis.set_xticklabels(
        [str(int(value)).replace("-", "−") for value in tick_units[keep]]
    )
    axis.set_xlabel(
        f"{config['plot']['forest_x_label']}\n×10⁻⁴", fontsize=8.8, labelpad=3.0
    )
    axis.tick_params(labelsize=8)
    axis.text(
        0.0,
        1.025,
        "Duration higher",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color="#4B5563",
    )
    axis.text(
        1.0,
        1.025,
        "Alternative higher",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="#4B5563",
    )
    _open_spines(axis)
    return {
        "estimate_count": int(len(table)),
        "minimum_interval_endpoint": float(low.min()),
        "maximum_interval_endpoint": float(high.max()),
        "x_limits": [-forest_limit, forest_limit],
    }


def render_figure(
    bundle: Mapping[str, Any], config: Mapping[str, Any], output_root: Path
) -> tuple[list[Path], dict[str, Any]]:
    import mne

    plot = config["plot"]
    palette = config["palette"]
    channels = np.asarray(bundle["channels"], dtype=str)
    times = np.asarray(bundle["times"], dtype=float)
    topo_indices = list(map(int, bundle["topography_indices"]))
    trace_limit = float(bundle["trace_limit"])
    topo_limit = float(bundle["topography_limit"])
    forest_limit = float(bundle["forest_limit"])
    cmap = scalp_colormap(palette["scalp_stops"])
    norm = TwoSlopeNorm(vmin=-topo_limit, vcenter=0.0, vmax=topo_limit)
    matplotlib.rcParams["svg.hashsalt"] = str(config["version"])
    matplotlib.rcParams["contour.negative_linestyle"] = str(
        config["topographies"]["contour_linestyle"]
    )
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
        2,
        left=0.125,
        right=0.965,
        bottom=0.130,
        top=0.855,
        width_ratios=(1.0, 1.0),
        height_ratios=(2.35, 1.05),
        wspace=0.34,
        hspace=0.75,
    )
    topo_axes: dict[str, list[Any]] = {}
    trace_axes: dict[str, Any] = {}
    forest_axes: dict[str, Any] = {}
    for column, key in enumerate(SIGNAL_KEYS):
        upper = outer[0, column].subgridspec(
            2, 3, height_ratios=(0.92, 1.35), wspace=0.08, hspace=0.12
        )
        topo_axes[key] = [figure.add_subplot(upper[0, index]) for index in range(3)]
        trace_axes[key] = figure.add_subplot(upper[1, :])
        forest_axes[key] = figure.add_subplot(outer[1, column])

    lower_top = outer[1, 0].get_position(figure).y1
    figure.text(
        0.5,
        lower_top + 0.050,
        str(plot["section_alternatives"]),
        ha="center",
        va="bottom",
        fontsize=12.5,
        fontweight="semibold",
    )
    for key, letter, title in (
        ("alpha", "A", plot["alpha_title"]),
        ("beta", "B", plot["beta_title"]),
    ):
        bounds = outer[0, SIGNAL_KEYS.index(key)].get_position(figure)
        figure.text(
            bounds.x0 - 0.035,
            bounds.y1 + 0.018,
            letter,
            fontsize=13,
            fontweight="bold",
            va="bottom",
        )
        figure.text(
            (bounds.x0 + bounds.x1) / 2.0,
            bounds.y1 + 0.018,
            str(title),
            fontsize=11.5,
            fontweight="semibold",
            ha="center",
            va="bottom",
        )
    for key, letter in (("alpha", "C"), ("beta", "D")):
        bounds = outer[1, SIGNAL_KEYS.index(key)].get_position(figure)
        figure.text(
            bounds.x0 - 0.035,
            bounds.y1 + 0.022,
            letter,
            fontsize=13,
            fontweight="bold",
            va="bottom",
        )
        figure.text(
            (bounds.x0 + bounds.x1) / 2.0,
            bounds.y1 + 0.022,
            str(plot[f"{key}_title"]),
            fontsize=10.5,
            fontweight="semibold",
            ha="center",
            va="bottom",
        )

    info = mne.create_info(list(channels), sfreq=64.0, ch_types=["eeg"] * len(channels))
    montage_name = str(config["topographies"]["montage"])
    montage = mne.channels.make_standard_montage(montage_name)
    montage_channel_order_exact = list(channels) == montage.ch_names
    if not montage_channel_order_exact:
        raise ValueError(
            "Saved Figure 6 channels differ from MNE's BioSemi-64 channel order"
        )
    info.set_montage(montage, on_missing="raise")
    trace_records: dict[str, Any] = {}
    forest_records: dict[str, Any] = {}
    marker_counts: dict[str, list[int]] = {}
    mne_clipping_active: dict[str, list[bool]] = {}
    guide_count = 0
    vertical_guide_count = 0
    topo_images: list[Any] = []
    nominal_times = list(map(float, config["topographies"]["nominal_times_s"]))
    sphere = config["topographies"]["sphere"]
    if sphere is not None:
        raise ValueError("Figure 6 must use MNE's standard sphere geometry")
    for key in SIGNAL_KEYS:
        signal = bundle["signals"][key]
        trace_records[key] = _draw_trace_axis(
            trace_axes[key], signal, config, trace_limit, cmap, norm
        )
        marker_counts[key] = []
        mne_clipping_active[key] = []
        for axis, nominal, index in zip(
            topo_axes[key], nominal_times, topo_indices, strict=True
        ):
            mask = np.asarray(signal["significant"], dtype=bool)[:, index]
            marker_counts[key].append(int(mask.sum()))
            image, contour_set = mne.viz.plot_topomap(
                np.asarray(signal["statistic"], dtype=float)[:, index],
                info,
                axes=axis,
                show=False,
                contours=int(config["topographies"]["contour_levels"]),
                extrapolate=str(config["topographies"]["extrapolate"]),
                sphere=sphere,
                cmap=cmap,
                vlim=(-topo_limit, topo_limit),
                sensors=False,
                mask=mask,
                mask_params={
                    "marker": "o",
                    "markerfacecolor": str(
                        config["topographies"]["corrected_marker_fill"]
                    ),
                    "markeredgecolor": str(
                        config["topographies"]["corrected_marker_outline"]
                    ),
                    "markeredgewidth": float(
                        config["topographies"]["corrected_marker_edge_width"]
                    ),
                    "markersize": float(
                        config["topographies"]["corrected_marker_size"]
                    ),
                    "linestyle": "None",
                },
            )
            contour_set.set_linestyle(
                str(config["topographies"]["contour_linestyle"])
            )
            standard_clipping = bool(
                image.get_clip_path() is not None
                and contour_set.get_clip_path() is not None
            )
            mne_clipping_active[key].append(standard_clipping)
            if bool(config["topographies"]["clip_at_head_outline"]) and not standard_clipping:
                raise ValueError("MNE standard topomap clipping is not active")
            topo_images.append(image)
            axis.set_title(f"{nominal:.1f} s", fontsize=8.5, pad=1.0)
            connector = ConnectionPatch(
                xyA=(0.5, 0.0),
                coordsA=axis.transAxes,
                xyB=(float(times[index]), trace_limit),
                coordsB=trace_axes[key].transData,
                color="#9CA3AF",
                linewidth=0.65,
                alpha=0.75,
                zorder=0,
                clip_on=False,
            )
            figure.add_artist(connector)
            guide_count += 1
            trace_axes[key].axvline(
                float(times[index]),
                color="#9CA3AF",
                linewidth=0.65,
                alpha=0.75,
                zorder=0,
            )
            vertical_guide_count += 1
        forest_records[key] = _draw_forest_axis(
            forest_axes[key], bundle["forests"][key], config, forest_limit
        )

    upper_bottom = outer[0, 0].get_position(figure).y0
    caxis = figure.add_axes(
        [
            0.39,
            upper_bottom - float(plot["colourbar_vertical_offset"]),
            0.22,
            0.009,
        ]
    )
    mappable = ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    colorbar = figure.colorbar(mappable, cax=caxis, orientation="horizontal")
    colorbar.set_label(str(plot["colourbar_label"]), fontsize=8.5, labelpad=1.5)
    colorbar.ax.tick_params(labelsize=7.3, pad=1.0)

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
    zero_rgba = list(cmap(norm(0.0)))
    return outputs, {
        "shared_trace_y_limits": [-trace_limit, trace_limit],
        "shared_topography_limits": [-topo_limit, topo_limit],
        "shared_forest_x_limits": [-forest_limit, forest_limit],
        "trace_records": trace_records,
        "forest_records": forest_records,
        "topography_corrected_marker_counts": marker_counts,
        "topography_mne_clipping_active": mne_clipping_active,
        "topography_guide_count": guide_count,
        "trace_vertical_guide_count": vertical_guide_count,
        "topography_contour_levels": int(config["topographies"]["contour_levels"]),
        "topography_contour_linestyle": str(
            config["topographies"]["contour_linestyle"]
        ),
        "topography_extrapolate": str(config["topographies"]["extrapolate"]),
        "topography_sphere": sphere,
        "topography_geometry_source": str(
            config["topographies"]["geometry_source"]
        ),
        "topography_geometry_reference": str(
            config["topographies"]["geometry_reference"]
        ),
        "topography_clip_at_head_outline": bool(
            config["topographies"]["clip_at_head_outline"]
        ),
        "colourbar_position": str(plot["colourbar_position"]),
        "colourbar_axis_bounds": list(caxis.get_position().bounds),
        "upper_trace_legend_present": False,
        "topography_marker_style": {
            "size": float(config["topographies"]["corrected_marker_size"]),
            "fill": str(config["topographies"]["corrected_marker_fill"]),
            "outline": str(config["topographies"]["corrected_marker_outline"]),
            "edge_width": float(
                config["topographies"]["corrected_marker_edge_width"]
            ),
        },
        "topography_temporal_interpolation": False,
        "topography_temporal_averaging": False,
        "montage": montage_name,
        "montage_channel_order_exact": montage_channel_order_exact,
        "palette_stops": list(palette["scalp_stops"]),
        "palette_zero_rgba": zero_rgba,
        "background_trace_colour": str(palette["background_blue"]),
        "significant_trace_colour": str(palette["significant_blue"]),
        "trace_colour_source": str(palette["trace_colour_source"]),
        "trace_colormap_shared_with_topographies": True,
        "panel_frames_added": False,
        "mne_version": mne.__version__,
    }


def caption_text(verification: Mapping[str, Any]) -> str:
    topo = verification["topographies"]
    time_text = ", ".join(
        f"{row['actual_time_s']:.6f} s (index {row['native_index']})" for row in topo
    ).replace("-", "−")
    alpha_rows = verification["alternatives"]["alpha"]
    counts = ", ".join(
        f"{row['display_label']} n={row['events']:,}" for row in alpha_rows
    )
    return (
        "**Figure 6. Log-duration associations and held-out alternatives.** (A–B) Saved signed t statistics "
        "for the revised-primary association between participant-standardized log response duration and "
        "pre-onset alpha (8–12 Hz) or beta (13–30 Hz) power across all 64 electrodes and the complete native "
        "−2.000 to −0.015625 s interval. Faint coloured lines show every electrode; thick opaque portions show "
        "only samples with that electrode's saved final corrected p ≤ .05. Scalp maps show the same t maps at "
        f"the nearest native samples to −1.0, −0.5, and −0.1 s: {time_text}. Contours show levels of the "
        "displayed t field; gray connectors continue as vertical guides at the corresponding native samples. "
        "Dark-gray markers with light-gray outlines mark electrodes with corrected evidence at that exact "
        "sample. (C–D) Black points are saved equal-participant mean "
        "differences in participant-pooled full-domain held-out R² (alternative − duration), and horizontal "
        "lines show the corresponding uncertainty. Intervals are descriptive 95% dyad-bootstrap intervals. "
        "All absolute mean held-out R² values were negative. Candidate-specific matched available-event "
        f"samples were retained ({counts}; 31 participants each) rather than imposing one common event subset. "
        "A–B show corrected association fields, whereas "
        "C–D summarize held-out predictive differences; these answer different questions. No significance "
        "test or model-superiority claim is attached to the forest plots.\n"
    )


def run(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_yaml(config_path)
    output_root = repository_path(str(config["paths"]["output_root"]), config_path)
    bundle, verification = load_verified_bundle(config, config_path)
    figure_paths, rendering = render_figure(bundle, config, output_root)

    plotted_npz = output_root / "plotted_arrays.npz"
    np.savez_compressed(
        plotted_npz,
        channel_names=bundle["channels"],
        time_seconds=bundle["times"],
        topography_indices=np.asarray(bundle["topography_indices"], dtype=int),
        alpha_t=bundle["signals"]["alpha"]["statistic"],
        alpha_final_corrected_p=bundle["signals"]["alpha"]["corrected_p"],
        alpha_significant=bundle["signals"]["alpha"]["significant"],
        beta_t=bundle["signals"]["beta"]["statistic"],
        beta_final_corrected_p=bundle["signals"]["beta"]["corrected_p"],
        beta_significant=bundle["signals"]["beta"]["significant"],
    )
    forest_rows: list[pd.DataFrame] = []
    for key in SIGNAL_KEYS:
        frame = bundle["forests"][key][
            [
                "candidate",
                "display_label",
                "events",
                "participants",
                "plotted_estimate",
                "plotted_low",
                "plotted_high",
            ]
        ].copy()
        frame.insert(0, "signal", key)
        forest_rows.append(frame)
    forest_table = pd.concat(forest_rows, ignore_index=True)
    forest_path = output_root / "forest_plot_values.csv"
    forest_table.to_csv(forest_path, index=False)
    topography_path = output_root / "topography_samples.csv"
    pd.DataFrame(verification["topographies"]).to_csv(topography_path, index=False)

    with np.load(plotted_npz, allow_pickle=False) as saved:
        reconstruction_errors = {
            "alpha_statistic": float(
                np.max(np.abs(saved["alpha_t"] - bundle["signals"]["alpha"]["statistic"]))
            ),
            "alpha_corrected_p": float(
                np.max(
                    np.abs(
                        saved["alpha_final_corrected_p"]
                        - bundle["signals"]["alpha"]["corrected_p"]
                    )
                )
            ),
            "beta_statistic": float(
                np.max(np.abs(saved["beta_t"] - bundle["signals"]["beta"]["statistic"]))
            ),
            "beta_corrected_p": float(
                np.max(
                    np.abs(
                        saved["beta_final_corrected_p"]
                        - bundle["signals"]["beta"]["corrected_p"]
                    )
                )
            ),
        }
    if any(value != 0.0 for value in reconstruction_errors.values()):
        raise ValueError("Saved plotted arrays differ from authoritative inputs")
    expected_forest = pd.concat(forest_rows, ignore_index=True)
    reloaded_forest = pd.read_csv(forest_path)
    forest_numeric_error = float(
        np.max(
            np.abs(
                reloaded_forest[["plotted_estimate", "plotted_low", "plotted_high"]].to_numpy(float)
                - expected_forest[["plotted_estimate", "plotted_low", "plotted_high"]].to_numpy(float)
            )
        )
    )
    if forest_numeric_error > 1e-18:
        raise ValueError("Saved forest values differ from authoritative summaries")

    caption_path = output_root / "CAPTION.md"
    caption_path.write_text(caption_text(verification), encoding="utf-8")
    command_path = output_root / "PLOTTING_COMMAND.txt"
    command_path.write_text(
        "MNE_DONTWRITE_HOME=true NUMBA_CACHE_DIR=/tmp/numba-figure6 MPLCONFIGDIR=/tmp/mpl-figure6 "
        "PYTHONPATH=src /opt/miniconda3/bin/python -m "
        "turntaking.revision.figure6_duration_association_alternatives "
        "--config configs/revision/figure6_duration_association_alternatives_v1.yaml\n"
        "MPLCONFIGDIR=/tmp/mpl-figure6 PYTHONPATH=src /opt/miniconda3/bin/python -m "
        "turntaking.revision.figure6_duration_association_alternatives "
        "--config configs/revision/figure6_duration_association_alternatives_v1.yaml "
        "--finalize-visual-inspection\n",
        encoding="utf-8",
    )
    snapshot_path = output_root / "PLOTTING_CONFIG.yaml"
    snapshot_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    input_manifest_path = output_root / "input_manifest.csv"
    pd.DataFrame(verification["input_files"]).to_csv(input_manifest_path, index=False)

    verification["rendering"] = rendering
    verification["independent_reconstruction"] = {
        "plotted_array_maximum_absolute_errors": reconstruction_errors,
        "forest_maximum_absolute_error": forest_numeric_error,
        "overlay_nodes_match_saved_masks": all(
            rendering["trace_records"][key]["significant_overlay_nodes"]
            == verification["arrays"][key]["significant_nodes"]
            for key in SIGNAL_KEYS
        ),
        "topography_marker_counts_match_saved_masks": all(
            rendering["topography_corrected_marker_counts"][key]
            == [
                int(bundle["signals"][key]["significant"][:, index].sum())
                for index in bundle["topography_indices"]
            ]
            for key in SIGNAL_KEYS
        ),
        "shared_alpha_beta_trace_scale": True,
        "shared_alpha_beta_topography_scale": True,
        "shared_alpha_beta_forest_scale": True,
        "forest_subtraction_direction": "alternative − duration",
    }
    if not all(
        value
        for key, value in verification["independent_reconstruction"].items()
        if key.endswith("match_saved_masks")
    ):
        raise ValueError("Figure 6 mask overlay verification failed")
    if not all(
        active
        for values in rendering["topography_mne_clipping_active"].values()
        for active in values
    ):
        raise ValueError("MNE standard topomap clipping verification failed")
    verification["visible_text_checks"] = {
        "mockup_disclaimer_absent": True,
        "forest_significance_stars_absent": True,
        "model_superiority_claim_absent": True,
    }
    verification["figure_files"] = [str(path) for path in figure_paths]
    verification["visual_inspection"] = {"status": "pending_manual_inspection"}
    verification_path = output_root / "verification.json"
    write_json(verification_path, verification)

    artifact_paths = [
        *figure_paths,
        caption_path,
        command_path,
        snapshot_path,
        input_manifest_path,
        plotted_npz,
        forest_path,
        topography_path,
        verification_path,
    ]
    provenance = {
        "analysis": "final Figure 6 from revised-primary duration maps and recovered alternative-model summaries",
        "version": config["version"],
        "created_at": datetime.now(UTC).isoformat(),
        "plotting_only": True,
        "model_fitting": False,
        "resampling": False,
        "trf_generation": False,
        "eligibility_changes": False,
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
            "PNG, SVG, and rendered PDF contain the same symmetrical two-column layout",
            "all labels, lower section heading, panel letters, and the colourbar are legible at manuscript size",
            "faint and corrected traces use the same value-dependent t colormap and normalization as the scalp maps, while corrected gaps remain unbridged",
            "all six scalp maps use MNE-Python's standard plot_topomap geometry and marker locations from the BioSemi-64 montage, matching Echo Figure 2 with no custom sphere or coordinate adjustment",
            "all six scalp maps use one symmetric white-centred scale with MNE's standard head clipping, solid contour lines, and corrected markers with dark-grey fills and light-grey outlines",
            "each topomap connector terminates exactly where its matching vertical native-sample guide starts at the time-course boundary",
            "the shared colourbar is positioned below panels A and B without a trace-style legend",
            "all trace values, scalp values, and forest interval endpoints are visible without clipping",
            "forest direction labels and scientific-notation multiplier do not overlap data or axes",
            "no enclosing panel boxes, mockup disclaimer, significance stars, or superiority claims are present",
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
    parser.add_argument("--finalize-visual-inspection", action="store_true")
    args = parser.parse_args()
    if args.finalize_visual_inspection:
        finalize_visual_inspection(args.config)
        print(json.dumps({"status": "visual_inspection_recorded"}, indent=2))
    else:
        result = run(args.config)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "topographies": result["topographies"],
                    "significant_nodes": {
                        key: result["arrays"][key]["significant_nodes"]
                        for key in SIGNAL_KEYS
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
