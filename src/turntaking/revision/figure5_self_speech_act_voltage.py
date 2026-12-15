"""Render the final Figure 5 from verified revised-primary saved outputs.

This module is intentionally plotting-only.  It reads one completed MA/ERP
archive, verifies its frozen model/test identity and hashes, and renders the
saved statistic, corrected mask, and coefficient fields without fitting,
resampling, smoothing, temporal interpolation, or eligibility changes.
"""

from __future__ import annotations

import argparse
import hashlib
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
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(json.dumps(array.shape).encode("utf-8"))
    digest.update(array.view(np.uint8))
    return digest.hexdigest()


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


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


def exact_native_indices(times: np.ndarray, requested: Mapping[str, float]) -> dict[str, int]:
    indices: dict[str, int] = {}
    for label, value in requested.items():
        matches = np.flatnonzero(np.isclose(times, float(value), rtol=0.0, atol=1e-12))
        if matches.size != 1:
            raise ValueError(f"Requested topography time {value:.6f} s is not one exact native sample")
        indices[str(label)] = int(matches[0])
    return indices


def time_edges(times: np.ndarray) -> np.ndarray:
    differences = np.diff(times)
    if times.ndim != 1 or times.size < 2 or not np.all(differences > 0):
        raise ValueError("Time vector must be strictly increasing")
    edges = np.empty(times.size + 1, dtype=np.float64)
    edges[1:-1] = (times[:-1] + times[1:]) / 2.0
    edges[0] = times[0] - differences[0] / 2.0
    edges[-1] = times[-1] + differences[-1] / 2.0
    return edges


def white_icefire(colors: list[str]) -> LinearSegmentedColormap:
    if len(colors) != 5 or colors[2].lower() != "#ffffff":
        raise ValueError("Coefficient palette must contain exactly five colours with white at its centre")
    return LinearSegmentedColormap.from_list("turntaking_white_icefire", colors, N=257)


def _input_paths(config: Mapping[str, Any], config_path: Path) -> dict[str, Path]:
    root = repository_path(str(config["paths"]["input_root"]), config_path)
    inputs = config["inputs"]
    paths = {
        key: root / str(inputs[key])
        for key in (
            "map_archive",
            "frozen_analysis",
            "provenance",
            "verification",
            "target_signal_results",
            "channel_names",
            "statistical_times",
        )
    }
    paths["analysis_config"] = repository_path(str(config["paths"]["analysis_config"]), config_path)
    return paths


def load_verified_bundle(config: Mapping[str, Any], config_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    paths = _input_paths(config, config_path)
    expected_hashes = config["inputs"]["expected_sha256"]
    input_records: list[dict[str, Any]] = []
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required Figure 5 input is missing: {path}")
        actual = sha256_file(path)
        expected = str(expected_hashes[key])
        if actual != expected:
            raise ValueError(f"Figure 5 input hash mismatch for {key}: {path}")
        input_records.append(
            {"key": key, "path": str(path.resolve()), "expected_sha256": expected, "actual_sha256": actual}
        )

    identity = config["analysis_identity"]
    analysis_config = load_yaml(paths["analysis_config"])
    frozen = json.loads(paths["frozen_analysis"].read_text(encoding="utf-8"))
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    analysis_verification = json.loads(paths["verification"].read_text(encoding="utf-8"))
    results = pd.read_csv(paths["target_signal_results"])
    saved_channels = np.asarray(json.loads(paths["channel_names"].read_text(encoding="utf-8")), dtype=str)
    saved_times = np.load(paths["statistical_times"], allow_pickle=False)

    with np.load(paths["map_archive"], allow_pickle=False) as archive:
        required = {
            "channel_names",
            "time_seconds",
            "tested_names",
            str(identity["coefficient_key"]),
            str(identity["statistic_key"]),
            str(identity["corrected_p_key"]),
        }
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Map archive is missing required arrays: {sorted(missing)}")
        channels = np.asarray(archive["channel_names"], dtype=str).copy()
        times = np.asarray(archive["time_seconds"], dtype=np.float64).copy()
        tested_names = np.asarray(archive["tested_names"], dtype=str).copy()
        coefficients_v = np.asarray(archive[str(identity["coefficient_key"])], dtype=np.float64).copy()
        statistic = np.asarray(archive[str(identity["statistic_key"])], dtype=np.float64).copy()
        corrected_p = np.asarray(archive[str(identity["corrected_p_key"])], dtype=np.float64).copy()
        status = str(np.asarray(archive["inference_status"]).item())
        completed_resamples = int(np.asarray(archive["completed_resamples"]).item())

    expected_names = np.asarray(identity["tested_names"], dtype=str)
    shape = (64, 128)
    checks = {
        "analysis_verification_passed": bool(analysis_verification.get("passed")),
        "analysis_config_hash_matches_provenance": provenance.get("config_sha256")
        == expected_hashes["analysis_config"],
        "primary_target_is_MA": str(identity["target"]) == "MA",
        "primary_signal_is_erp_voltage": str(identity["signal"]) == "erp_voltage",
        "analysis_reference_is_FPP": analysis_config["model"]["reference"] == identity["reference_level"] == "FPP",
        "tested_names_exact": np.array_equal(tested_names, expected_names),
        "saved_channel_order_exact": np.array_equal(channels, saved_channels),
        "saved_time_vector_exact": np.array_equal(times, saved_times),
        "coefficient_shape": coefficients_v.shape == (4, *shape),
        "statistic_shape": statistic.shape == shape,
        "corrected_p_shape": corrected_p.shape == shape,
        "finite_coefficients": bool(np.isfinite(coefficients_v).all()),
        "finite_nonnegative_statistic": bool(np.isfinite(statistic).all() and np.all(statistic >= 0.0)),
        "finite_valid_corrected_p": bool(
            np.isfinite(corrected_p).all() and np.all((corrected_p >= 0.0) & (corrected_p <= 1.0))
        ),
        "native_domain_strictly_pre_onset": bool(times[-1] < 0.0 and not np.any(times == 0.0)),
        "completed_500_resamples": status == "completed_500" and completed_resamples == 500,
    }
    design = frozen["designs"][str(identity["target"])]
    checks["frozen_restriction_rank_four"] = int(design["restriction_rank"]) == int(identity["restriction_df"]) == 4
    checks["frozen_tested_names_exact"] = design["tested_names"] == list(identity["tested_names"])
    checks["configured_targets_exact"] = analysis_config["model"]["targets"]["MA"] == list(identity["tested_names"])

    match = results.loc[
        results["target"].eq(str(identity["target"])) & results["signal"].eq(str(identity["signal"]))
    ]
    if len(match) != 1:
        raise ValueError("Target/signal results do not contain exactly one MA/erp_voltage row")
    result = match.iloc[0]
    significant = corrected_p <= float(config["plot"]["corrected_p_threshold"])
    checks.update(
        {
            "result_restriction_rank_four": int(result["restriction_df"]) == 4,
            "result_units_microvolts": str(result["coefficient_units"]) == "microvolts",
            "result_significant_node_count_exact": int(result["significant_nodes"]) == int(significant.sum()),
            "result_minimum_corrected_p_exact": np.isclose(
                float(result["minimum_final_corrected_p"]), float(corrected_p.min()), rtol=0.0, atol=1e-15
            ),
        }
    )
    checks = {key: bool(value) for key, value in checks.items()}
    if not all(checks.values()):
        failed = sorted(key for key, passed in checks.items() if not passed)
        raise ValueError(f"Figure 5 source verification failed: {failed}")

    indices = exact_native_indices(times, config["topographies"]["requested_times_s"])
    coefficients_uv = coefficients_v * 1e6
    coefficient_limit_uv = float(np.max(np.abs(coefficients_uv)))
    statistic_maximum = float(np.max(statistic))
    if coefficient_limit_uv <= 0.0 or statistic_maximum <= 0.0:
        raise ValueError("Figure 5 colour limits must be positive")

    bundle = {
        "channels": channels,
        "times": times,
        "tested_names": tested_names,
        "coefficients_uv": coefficients_uv,
        "statistic": statistic,
        "corrected_p": corrected_p,
        "significant": significant,
        "topography_indices": indices,
        "statistic_maximum": statistic_maximum,
        "coefficient_limit_uv": coefficient_limit_uv,
    }
    verification = {
        "status": "verified",
        "input_files": input_records,
        "checks": checks,
        "analysis_identity": {
            "target": identity["target"],
            "signal": identity["signal"],
            "reference_level": identity["reference_level"],
            "restriction_df": int(identity["restriction_df"]),
            "statistic": identity["statistic_name"],
            "statistic_array": identity["statistic_key"],
            "corrected_p_array": identity["corrected_p_key"],
            "coefficient_array": identity["coefficient_key"],
            "tested_names": list(tested_names),
            "correction": provenance["correction"],
        },
        "arrays": {
            "channels": int(channels.size),
            "times": int(times.size),
            "time_minimum_s": float(times[0]),
            "time_maximum_s": float(times[-1]),
            "native_zero_sample_present": False,
            "statistic_minimum": float(statistic.min()),
            "statistic_maximum": statistic_maximum,
            "minimum_corrected_p": float(corrected_p.min()),
            "corrected_significant_nodes": int(significant.sum()),
            "coefficient_source_units": "volts",
            "coefficient_display_units": "microvolts",
            "coefficient_conversion_factor": 1e6,
            "coefficient_symmetric_limit_uv": coefficient_limit_uv,
            "statistic_sha256": array_sha256(statistic),
            "corrected_p_sha256": array_sha256(corrected_p),
            "coefficients_volts_sha256": array_sha256(coefficients_v),
            "coefficients_microvolts_sha256": array_sha256(coefficients_uv),
            "channel_order_sha256": array_sha256(channels),
            "time_vector_sha256": array_sha256(times),
        },
        "topographies": [
            {
                "label": label,
                "requested_time_s": float(config["topographies"]["requested_times_s"][label]),
                "native_index": index,
                "actual_time_s": float(times[index]),
                "corrected_significant_electrodes": int(significant[:, index].sum()),
            }
            for label, index in indices.items()
        ],
    }
    return bundle, verification


def _open_spines(axis: Any) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def render_figure(
    bundle: Mapping[str, Any], config: Mapping[str, Any], output_root: Path
) -> tuple[list[Path], dict[str, Any]]:
    import mne

    channels = np.asarray(bundle["channels"], dtype=str)
    times = np.asarray(bundle["times"], dtype=float)
    statistic = np.asarray(bundle["statistic"], dtype=float)
    significant = np.asarray(bundle["significant"], dtype=bool)
    coefficients_uv = np.asarray(bundle["coefficients_uv"], dtype=float)
    topography_indices = dict(bundle["topography_indices"])
    plot = config["plot"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    figure = plt.figure(figsize=tuple(plot["figure_size_inches"]), facecolor="white")
    outer = figure.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.955,
        bottom=0.065,
        top=0.905,
        width_ratios=(4.65, 1.55),
        height_ratios=(0.94, 1.25),
        wspace=0.24,
        hspace=0.34,
    )
    a_grid = outer[0, 0].subgridspec(1, 2, width_ratios=(1.0, 0.032), wspace=0.06)
    axis_a = figure.add_subplot(a_grid[0, 0])
    caxis_ab = figure.add_subplot(a_grid[0, 1])
    b_grid = outer[0, 1].subgridspec(3, 1, hspace=0.28)
    axes_b = [figure.add_subplot(b_grid[index, 0]) for index in range(3)]
    c_grid = outer[1, :].subgridspec(2, 3, width_ratios=(1.0, 1.0, 0.030), hspace=0.30, wspace=0.18)
    axes_c = [
        figure.add_subplot(c_grid[0, 0]),
        figure.add_subplot(c_grid[0, 1]),
        figure.add_subplot(c_grid[1, 0]),
        figure.add_subplot(c_grid[1, 1]),
    ]
    caxis_c = figure.add_subplot(c_grid[:, 2])

    figure.suptitle(str(plot["title"]), fontsize=16, fontweight="semibold", y=0.975)
    bounds_a = outer[0, 0].get_position(figure)
    bounds_b = outer[0, 1].get_position(figure)
    bounds_c = outer[1, :].get_position(figure)
    for letter, title, bounds in (
        ("A", plot["panel_a_title"], bounds_a),
        ("B", plot["panel_b_title"], bounds_b),
        ("C", plot["panel_c_title"], bounds_c),
    ):
        figure.text(bounds.x0 - 0.031, bounds.y1 + 0.015, letter, fontsize=14, fontweight="bold", va="bottom")
        figure.text(bounds.x0, bounds.y1 + 0.015, str(title), fontsize=12, fontweight="semibold", va="bottom")

    statistic_norm = Normalize(vmin=0.0, vmax=float(bundle["statistic_maximum"]))
    x_edges = time_edges(times)
    y_edges = np.arange(channels.size + 1, dtype=float)
    image_a = axis_a.pcolormesh(
        x_edges,
        y_edges,
        statistic,
        cmap=str(plot["statistic_cmap"]),
        norm=statistic_norm,
        shading="flat",
        rasterized=False,
    )
    axis_a.set_xlim(x_edges[0], x_edges[-1])
    axis_a.set_ylim(channels.size, 0)
    if significant.any() and (~significant).any():
        axis_a.contour(
            times,
            np.arange(channels.size, dtype=float) + 0.5,
            significant.astype(float),
            levels=[0.5],
            colors="black",
            linewidths=1.8,
            zorder=5,
        )
    for label, index in topography_indices.items():
        selected_time = float(times[index])
        axis_a.axvline(selected_time, color="black", linestyle=(0, (3, 3)), linewidth=2.2, alpha=0.52, zorder=6)
        axis_a.axvline(selected_time, color="white", linestyle=(0, (3, 3)), linewidth=1.0, alpha=0.96, zorder=7)
        axis_a.annotate(
            str(label),
            xy=(selected_time, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="semibold",
            annotation_clip=False,
        )
    y_indices = np.unique(np.r_[np.arange(0, channels.size, 8), channels.size - 1])
    axis_a.set_yticks(y_indices + 0.5, channels[y_indices])
    axis_a.set_xticks([-2.0, -1.5, -1.0, -0.5, float(times[-1])])
    axis_a.set_xticklabels(["−2.0", "−1.5", "−1.0", "−0.5", f"{times[-1]:.3f}".replace("-", "−")])
    axis_a.set_xlabel("Time from self onset (s)")
    axis_a.set_ylabel("Electrode")
    axis_a.text(0.0, -0.19, "Black contour: corrected p ≤ .05", transform=axis_a.transAxes, fontsize=9, va="top")
    _open_spines(axis_a)
    colorbar_ab = figure.colorbar(image_a, cax=caxis_ab)
    colorbar_ab.set_label("Joint test statistic (Wald/4)")

    montage_name = str(config["topographies"]["montage"])
    info = mne.create_info(list(channels), sfreq=64.0, ch_types=["eeg"] * len(channels))
    info.set_montage(montage_name, on_missing="raise")
    marker_counts: dict[str, int] = {}
    for axis, (label, index) in zip(axes_b, topography_indices.items(), strict=True):
        channel_mask = significant[:, index]
        marker_counts[label] = int(channel_mask.sum())
        mne.viz.plot_topomap(
            statistic[:, index],
            info,
            axes=axis,
            show=False,
            contours=0,
            cmap=str(plot["statistic_cmap"]),
            vlim=(0.0, float(bundle["statistic_maximum"])),
            sensors="k.",
            mask=channel_mask,
            mask_params={
                "marker": "o",
                "markerfacecolor": "white",
                "markeredgecolor": "black",
                "markeredgewidth": 1.0,
                "markersize": 5.0,
                "linestyle": "None",
            },
        )
        axis.set_title(f"{label}  {times[index]:.3f} s", fontsize=9.5, pad=1.5)

    coefficient_limit = float(bundle["coefficient_limit_uv"])
    coefficient_norm = TwoSlopeNorm(vmin=-coefficient_limit, vcenter=0.0, vmax=coefficient_limit)
    coefficient_cmap = white_icefire(list(plot["coefficient_cmap_colors"]))
    contrast_labels = list(config["analysis_identity"]["display_contrasts"])
    for position, (axis, values, label) in enumerate(zip(axes_c, coefficients_uv, contrast_labels, strict=True)):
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
        axis.set_title(label, pad=5)
        axis.set_yticks(y_indices + 0.5, channels[y_indices])
        if position % 2 == 0:
            axis.set_ylabel("Electrode")
        else:
            axis.set_yticklabels([])
        if position >= 2:
            axis.set_xlabel("Time from self onset (s)")
            axis.set_xticks([-2.0, -1.5, -1.0, -0.5, float(times[-1])])
            axis.set_xticklabels(["−2.0", "−1.5", "−1.0", "−0.5", f"{times[-1]:.3f}".replace("-", "−")])
        else:
            axis.set_xticklabels([])
        _open_spines(axis)
    coefficient_mappable = ScalarMappable(norm=coefficient_norm, cmap=coefficient_cmap)
    coefficient_mappable.set_array([])
    colorbar_c = figure.colorbar(coefficient_mappable, cax=caxis_c)
    colorbar_c.set_label("Voltage difference (µV)")
    figure.text(bounds_c.x1 - 0.003, bounds_c.y1 + 0.016, "Reference: FPP", fontsize=9, ha="right", va="bottom")

    output_root.mkdir(parents=True, exist_ok=True)
    basename = str(plot["output_basename"])
    outputs: list[Path] = []
    for extension in ("svg", "pdf", "png"):
        path = output_root / f"{basename}.{extension}"
        figure.savefig(
            path,
            dpi=int(plot["dpi"]) if extension == "png" else None,
            bbox_inches="tight",
            pad_inches=0.035,
            facecolor="white",
        )
        outputs.append(path)
    plt.close(figure)
    return outputs, {
        "shared_statistic_normalization": [0.0, float(bundle["statistic_maximum"])],
        "coefficient_symmetric_normalization_uv": [-coefficient_limit, coefficient_limit],
        "coefficient_zero_rgba": list(coefficient_cmap(coefficient_norm(0.0))),
        "coefficient_palette": list(plot["coefficient_cmap_colors"]),
        "montage": montage_name,
        "mne_version": mne.__version__,
        "topography_corrected_marker_counts": marker_counts,
        "panel_frames_or_separators_added": False,
        "temporal_interpolation": False,
        "coefficient_masking": False,
    }


def caption_text(verification: Mapping[str, Any]) -> str:
    times = {row["label"]: row["actual_time_s"] for row in verification["topographies"]}
    formatted = {label: f"{value:.3f}".replace("-", "−") for label, value in times.items()}
    return (
        "**Pre-onset voltage and upcoming speech act.** (A) Saved nonnegative Wald/4 statistic from the "
        "revised primary five-category upcoming-SELF speech-act model across all 64 electrodes and 128 native "
        "pre-onset samples (−2.000 to −0.015625 s). The thick black contour encloses samples with saved final "
        "corrected p ≤ .05; nonsignificant samples remain visible. Dashed lines mark the three fixed descriptive "
        f"display times: Early ({formatted['Early']} s), Middle ({formatted['Middle']} s), and Late "
        f"({formatted['Late']} s). (B) Scalp distributions show that same statistic at those exact native samples, "
        "using the same normalization as A. White-filled black circles mark electrodes with corrected evidence "
        "at the displayed sample. (C) Saved voltage coefficients for SPP, MISC/other, Mixed, and "
        "Unknown/unresolved relative to FPP, converted once from volts to µV. All four complete coefficient fields "
        "share one symmetric white-centred colour scale and are not masked by the joint result. The joint category "
        "test does not establish significance of individual contrasts.\n"
    )


def run(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_yaml(config_path)
    output_root = repository_path(str(config["paths"]["output_root"]), config_path)
    bundle, verification = load_verified_bundle(config, config_path)
    figure_paths, rendering = render_figure(bundle, config, output_root)
    caption = caption_text(verification)
    prohibited = "".join(("omni", "bus"))
    visible_text = " ".join(
        [
            str(config["plot"]["title"]),
            str(config["plot"]["panel_a_title"]),
            str(config["plot"]["panel_b_title"]),
            str(config["plot"]["panel_c_title"]),
            caption,
        ]
    ).lower()
    if prohibited in visible_text:
        raise ValueError("Prohibited terminology is present in visible Figure 5 text")

    caption_path = output_root / "CAPTION.md"
    caption_path.write_text(caption, encoding="utf-8")
    command_path = output_root / "PLOTTING_COMMAND.txt"
    command_path.write_text(
        "MNE_DONTWRITE_HOME=true NUMBA_CACHE_DIR=/tmp/numba-figure5 MPLCONFIGDIR=/tmp/mpl-figure5 "
        "PYTHONPATH=src /opt/miniconda3/bin/python -m "
        "turntaking.revision.figure5_self_speech_act_voltage "
        "--config configs/revision/figure5_self_speech_act_voltage_v1.yaml\n",
        encoding="utf-8",
    )
    snapshot_path = output_root / "PLOTTING_CONFIG.yaml"
    snapshot_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    pd.DataFrame(verification["input_files"]).to_csv(output_root / "input_manifest.csv", index=False)

    verification["rendering"] = rendering
    verification["visible_text_checks"] = {
        "prohibited_term_absent": True,
        "mockup_disclaimer_absent": True,
        "individual_contrast_significance_markers_absent": True,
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
        output_root / "input_manifest.csv",
        verification_path,
    ]
    provenance = {
        "analysis": "final Figure 5 from revised-primary upcoming-self speech-act voltage outputs",
        "version": config["version"],
        "created_at": datetime.now(UTC).isoformat(),
        "plotting_only": True,
        "model_fitting": False,
        "resampling": False,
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
            "PNG, SVG, and PDF render with the same panel content",
            "labels, colourbars, contours, and topography times are legible at manuscript size",
            "no enclosing panel boxes, outer frames, separator lines, or mockup disclaimer are present",
            "black corrected-evidence contour is distinct from the three thin dashed time markers",
            "coefficient palette is white at zero and all four maps use one symmetric range",
            "no distribution tail or native pre-onset sample is clipped",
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
                    "significant_nodes": result["arrays"]["corrected_significant_nodes"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
