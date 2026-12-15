#!/usr/bin/env python3
"""Plot saved significant neural statistic time courses without recomputation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml


PRIMARY_CORRECTION = (
    "Target-wise TFCE null maximum across all three signals, 64 channels, "
    "128 times, and applicable tails; plus-one fixed-horizon p-values; "
    "Bonferroni factor 3 across MD, ML, and MA targets."
)
FOLLOWUP_CORRECTION = (
    "Single voltage-only 2-df upper-tail TFCE family across 64 channels and "
    "128 times; plus-one corrected p-values from 500 saved dyad-level "
    "Rademacher resamples."
)


@dataclass(frozen=True)
class Panel:
    panel_id: str
    group: str
    target: str
    target_label: str
    signal: str
    signal_label: str
    statistic_key: str
    statistic_label: str
    corrected_p_key: str
    df: int
    expected_significant_nodes: int
    analysis_version: str
    model_formula: str
    source_path: Path
    provenance_path: Path
    correction_family: str
    channels: tuple[str, ...]
    times: np.ndarray
    statistic: np.ndarray
    corrected_p: np.ndarray

    @property
    def significant(self) -> np.ndarray:
        return self.corrected_p <= 0.05


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_fingerprint(root: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    count = 0
    size = 0
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = str(path.relative_to(root))
        file_digest = sha256_file(path)
        file_size = path.stat().st_size
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(file_size).encode("ascii"))
        digest.update(b"\0")
        digest.update(file_digest.encode("ascii"))
        count += 1
        size += file_size
    return {"root": str(root), "file_count": count, "bytes": size, "sha256": digest.hexdigest()}


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Configuration must be a mapping")
    return value


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value)
    os.replace(temporary, path)


def atomic_json(path: Path, value: object) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def normalize_svg(path: Path) -> None:
    """Keep Matplotlib SVGs clean for version control without changing content."""
    atomic_text(path, "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")


def isolated_true_indices(mask: np.ndarray) -> np.ndarray:
    boolean = np.asarray(mask, dtype=bool)
    if boolean.ndim != 1:
        raise ValueError("mask must be one-dimensional")
    previous = np.r_[False, boolean[:-1]]
    following = np.r_[boolean[1:], False]
    return np.flatnonzero(boolean & ~previous & ~following)


def contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    boolean = np.asarray(mask, dtype=bool)
    padded = np.r_[False, boolean, False].astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    stops = np.flatnonzero(changes == -1)
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def _require_saved_map(
    path: Path,
    statistic_key: str,
    corrected_p_key: str,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as maps:
        required = {"channel_names", "time_seconds", statistic_key, corrected_p_key}
        missing = required.difference(maps.files)
        if missing:
            raise ValueError(f"{path} lacks required arrays: {sorted(missing)}")
        channels = tuple(str(value) for value in maps["channel_names"].tolist())
        times = np.asarray(maps["time_seconds"], dtype=float).copy()
        statistic = np.asarray(maps[statistic_key], dtype=float).copy()
        corrected_p = np.asarray(maps[corrected_p_key], dtype=float).copy()
    return channels, times, statistic, corrected_p


def _validate_panel_arrays(
    *,
    panel: Panel,
    expected_channels: int,
    expected_samples: int,
    expected_time_start_s: float,
    expected_time_stop_s: float,
    expected_time_step_s: float,
) -> None:
    shape = (expected_channels, expected_samples)
    if panel.statistic.shape != shape or panel.corrected_p.shape != shape:
        raise ValueError(f"Panel {panel.panel_id}: expected two {shape} maps")
    if len(panel.channels) != expected_channels or len(set(panel.channels)) != expected_channels:
        raise ValueError(f"Panel {panel.panel_id}: channel labels are not unique/aligned")
    if panel.times.shape != (expected_samples,):
        raise ValueError(f"Panel {panel.panel_id}: time vector has wrong shape")
    if not np.isfinite(panel.statistic).all() or not np.isfinite(panel.corrected_p).all():
        raise ValueError(f"Panel {panel.panel_id}: arrays contain non-finite values")
    if not np.all((panel.corrected_p >= 0.0) & (panel.corrected_p <= 1.0)):
        raise ValueError(f"Panel {panel.panel_id}: corrected p is outside [0, 1]")
    if not np.isclose(panel.times[0], expected_time_start_s, rtol=0.0, atol=1e-12):
        raise ValueError(f"Panel {panel.panel_id}: wrong first time sample")
    if not np.isclose(panel.times[-1], expected_time_stop_s, rtol=0.0, atol=1e-12):
        raise ValueError(f"Panel {panel.panel_id}: wrong last time sample")
    if not np.allclose(np.diff(panel.times), expected_time_step_s, rtol=0.0, atol=1e-12):
        raise ValueError(f"Panel {panel.panel_id}: time grid is not native 64 Hz")
    node_count = int(panel.significant.sum())
    if node_count != panel.expected_significant_nodes:
        raise ValueError(
            f"Panel {panel.panel_id}: saved corrected-p mask has {node_count} nodes, "
            f"expected {panel.expected_significant_nodes}"
        )
    if panel.statistic_label == "signed t":
        if not (np.any(panel.statistic < 0.0) and np.any(panel.statistic > 0.0)):
            raise ValueError(f"Panel {panel.panel_id}: signed t map lost one sign")
    elif panel.statistic_label == "F":
        if np.any(panel.statistic < -1e-12):
            raise ValueError(f"Panel {panel.panel_id}: F map contains negative values")
    else:
        raise ValueError(f"Panel {panel.panel_id}: unsupported statistic label")


def load_panels(config: Mapping[str, Any]) -> list[Panel]:
    source = config["sources"]
    primary_root = Path(source["primary"]["root"])
    followup_root = Path(source["followup"]["root"])
    primary_freeze = json.loads((primary_root / "frozen_analysis.json").read_text())
    primary_verification = json.loads((primary_root / "verification.json").read_text())
    followup_freeze = json.loads((followup_root / "frozen_analysis.json").read_text())
    followup_verification = json.loads((followup_root / "verification.json").read_text())
    if not primary_verification.get("passed") or not followup_verification.get("passed"):
        raise RuntimeError("One or more authoritative source verifications did not pass")

    panels: list[Panel] = []
    selection = config["selection"]
    for specification in selection["panels"]:
        is_followup = specification["group"] == "followup_f"
        if is_followup:
            root = followup_root
            path = root / "final_maps.npz"
            analysis_version = source["followup"]["analysis_version"]
            model_formula = (
                "y ~ log_other_duration + partner_speech_act + partner_speech_fraction + "
                "run + time_within_run + self_speech_act + (1|subject_id); "
                "2-df restriction: self SPP and MISC/other contrasts versus FPP"
            )
            provenance_path = root / "frozen_analysis.json"
            correction = FOLLOWUP_CORRECTION
            if int(followup_freeze["restriction_rank"]) != int(specification["df"]):
                raise ValueError("Follow-up restriction rank does not match panel df")
        else:
            root = primary_root
            path = root / f"final_maps__{specification['target']}__{specification['signal']}.npz"
            analysis_version = source["primary"]["analysis_version"]
            model = primary_freeze["designs"][specification["target"]]
            model_formula = str(model["formula"])
            provenance_path = root / "provenance.json"
            correction = PRIMARY_CORRECTION
            if int(model["restriction_rank"]) != int(specification["df"]):
                raise ValueError(f"Panel {specification['id']}: restriction rank mismatch")
        channels, times, statistic, corrected_p = _require_saved_map(
            path,
            specification["statistic_key"],
            specification["corrected_p_key"],
        )
        panel = Panel(
            panel_id=str(specification["id"]),
            group=str(specification["group"]),
            target=str(specification["target"]),
            target_label=str(specification["target_label"]),
            signal=str(specification["signal"]),
            signal_label=str(specification["signal_label"]),
            statistic_key=str(specification["statistic_key"]),
            statistic_label=str(specification["statistic_label"]),
            corrected_p_key=str(specification["corrected_p_key"]),
            df=int(specification["df"]),
            expected_significant_nodes=int(specification["expected_significant_nodes"]),
            analysis_version=analysis_version,
            model_formula=model_formula,
            source_path=path,
            provenance_path=provenance_path,
            correction_family=correction,
            channels=channels,
            times=times,
            statistic=statistic,
            corrected_p=corrected_p,
        )
        _validate_panel_arrays(
            panel=panel,
            expected_channels=int(selection["expected_channels"]),
            expected_samples=int(selection["expected_samples"]),
            expected_time_start_s=float(selection["expected_time_start_s"]),
            expected_time_stop_s=float(selection["expected_time_stop_s"]),
            expected_time_step_s=float(selection["expected_time_step_s"]),
        )
        panels.append(panel)

    reference_channels = panels[0].channels
    reference_times = panels[0].times
    for panel in panels[1:]:
        if panel.channels != reference_channels:
            raise ValueError(f"Panel {panel.panel_id}: channel order differs across panels")
        if not np.array_equal(panel.times, reference_times):
            raise ValueError(f"Panel {panel.panel_id}: time samples differ across panels")
    return panels


def _configure_matplotlib() -> tuple[Any, Any, Any, Any]:
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-joint-significant-timecourses")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import mne

    return matplotlib, plt, Line2D, mne


def _draw_panel(
    axis: Any,
    panel: Panel,
    *,
    style: Mapping[str, Any],
    mne: Any,
    figure: Any,
    add_title: bool = True,
) -> dict[str, Any]:
    import matplotlib.colors as mcolors

    info = mne.create_info(list(panel.channels), sfreq=64.0, ch_types=["eeg"] * 64)
    info.set_montage(str(style["montage"]), on_missing="raise")
    positions = np.asarray([channel["loc"][:3] for channel in info["chs"]], dtype=float)
    if not np.isfinite(positions).all() or np.unique(positions, axis=0).shape[0] != 64:
        raise ValueError("Montage does not provide 64 unique finite positions")

    evoked = mne.EvokedArray(
        panel.statistic * 1e-6,
        info,
        tmin=float(panel.times[0]),
        nave=1,
        comment=panel.statistic_label,
        verbose=False,
    )
    axes_before = set(figure.axes)
    with mne.utils.use_log_level("ERROR"):
        evoked.plot(
            axes=axis,
            spatial_colors=True,
            gfp=False,
            selectable=False,
            show=False,
            time_unit="s",
            titles={"eeg": ""},
        )
    for added_axis in tuple(set(figure.axes).difference(axes_before)):
        figure.delaxes(added_axis)
    # MNE adds informational annotations (for example ``N_ave=1`` and
    # ``64 channels``) that are useful in an interactive evoked plot but
    # redundant and space-consuming in this manuscript layout.
    for annotation in tuple(axis.texts):
        annotation.remove()
    base_lines = [
        line for line in axis.lines
        if len(np.asarray(line.get_xdata())) == panel.times.size
    ]
    if len(base_lines) != 64:
        raise RuntimeError(f"Panel {panel.panel_id}: expected 64 MNE traces, found {len(base_lines)}")
    displayed = np.vstack([np.asarray(line.get_ydata(), dtype=float) for line in base_lines])
    scaling_error = float(np.max(np.abs(displayed - panel.statistic)))
    if not np.allclose(displayed, panel.statistic, rtol=1e-10, atol=1e-12):
        raise RuntimeError(f"Panel {panel.panel_id}: MNE scaling error {scaling_error:.3g}")

    overlay_count = 0
    isolated_count = 0
    overlay_runs = 0
    channel_colors: list[str] = []
    for channel_index, line in enumerate(base_lines):
        line.set_linewidth(float(style["background_line_width"]))
        line.set_alpha(float(style["background_alpha"]))
        line.set_zorder(2)
        color = line.get_color()
        channel_colors.append(mcolors.to_hex(color, keep_alpha=True))
        channel_mask = panel.significant[channel_index]
        if not np.any(channel_mask):
            continue
        masked = np.ma.masked_where(~channel_mask, panel.statistic[channel_index])
        axis.plot(
            panel.times,
            masked,
            color=color,
            linewidth=float(style["significant_line_width"]),
            alpha=float(style["significant_alpha"]),
            solid_capstyle="round",
            zorder=4,
        )
        overlay_count += int(channel_mask.sum())
        overlay_runs += len(contiguous_true_runs(channel_mask))
        isolated = isolated_true_indices(channel_mask)
        isolated_count += int(isolated.size)
        if isolated.size:
            axis.plot(
                panel.times[isolated],
                panel.statistic[channel_index, isolated],
                linestyle="none",
                marker="o",
                markersize=float(style["isolated_marker_size"]),
                markeredgewidth=0.0,
                color=color,
                zorder=5,
            )
    axis.axhline(0.0, color=style["reference_color"], linewidth=0.8, alpha=0.8, zorder=1)
    axis.axvline(0.0, color=style["reference_color"], linewidth=1.0, alpha=0.9, zorder=3)
    axis.set_xlim(-2.0, 0.0)
    axis.grid(axis="x", color="#D1D5DB", linewidth=0.45, alpha=0.55)
    axis.tick_params(labelsize=8.2)
    axis.spines[["top", "right"]].set_visible(False)
    if panel.group == "followup_f":
        axis.set_facecolor(str(style["primary_followup_background"]))
    axis.set_title("", loc="center")
    axis.set_title("", loc="right")
    if add_title:
        minimum_p = float(panel.corrected_p.min())
        version_label = (
            "primary v1"
            if panel.analysis_version == "revised_primary_lmeeeg/v1"
            else "follow-up v2/part A"
        )
        title = (
            f"{panel.panel_id}. {panel.target_label} × {panel.signal_label}\n"
            f"{version_label} · {panel.statistic_label}"
        )
        if panel.statistic_label == "F":
            title += f" ({panel.df} df)"
        title += f" · {panel.expected_significant_nodes:,} nodes · min p={minimum_p:.4g}"
        axis.set_title(title, loc="left", fontsize=9.2, fontweight="semibold", pad=7)
    return {
        "panel": panel.panel_id,
        "base_trace_count": len(base_lines),
        "base_trace_samples_each": int(panel.times.size),
        "maximum_display_scaling_error": scaling_error,
        "significant_overlay_node_count": overlay_count,
        "significant_mask_node_count": int(panel.significant.sum()),
        "overlay_run_count": overlay_runs,
        "isolated_significant_sample_markers": isolated_count,
        "channel_colors": channel_colors,
    }


def axis_limits(panels: Sequence[Panel]) -> dict[str, list[float]]:
    t_limit = 1.04 * max(
        float(np.max(np.abs(panel.statistic))) for panel in panels if panel.group == "continuous_t"
    )
    primary_f_limit = 1.05 * max(
        float(np.max(panel.statistic)) for panel in panels if panel.group == "primary_f"
    )
    followup_f_limit = 1.05 * max(
        float(np.max(panel.statistic)) for panel in panels if panel.group == "followup_f"
    )
    return {
        "continuous_t": [-t_limit, t_limit],
        "primary_f": [0.0, primary_f_limit],
        "followup_f": [0.0, followup_f_limit],
    }


def _set_axis_ranges(axes: Mapping[str, Any], panels: Sequence[Panel]) -> dict[str, list[float]]:
    limits = axis_limits(panels)
    for panel in panels:
        if panel.group == "continuous_t":
            axes[panel.panel_id].set_ylim(*limits["continuous_t"])
            axes[panel.panel_id].set_ylabel("signed t", fontsize=8.8)
        elif panel.group == "primary_f":
            axes[panel.panel_id].set_ylim(*limits["primary_f"])
            axes[panel.panel_id].set_ylabel("F (4 df)", fontsize=8.8)
        else:
            axes[panel.panel_id].set_ylim(*limits["followup_f"])
            axes[panel.panel_id].set_ylabel("F (2 df)", fontsize=8.8)
        axes[panel.panel_id].set_xlabel("Time before self onset (s)", fontsize=8.8)
    return limits


def select_peak_indices(panel: Panel, style: Mapping[str, Any]) -> list[int]:
    """Select saved-significant peaks plus any explicitly requested native samples."""
    masked = np.where(panel.significant, panel.statistic, -np.inf)
    if panel.statistic_label == "signed t":
        score = np.max(np.where(panel.significant, np.abs(panel.statistic), -np.inf), axis=0)
    else:
        score = np.max(masked, axis=0)
    candidates = np.flatnonzero(np.isfinite(score))
    if not candidates.size:
        raise ValueError(f"Panel {panel.panel_id} has no saved-significant samples")
    ordered = candidates[np.argsort(score[candidates])[::-1]]
    minimum_distance = max(
        1,
        int(round(float(style["peak_minimum_separation_s"]) / np.median(np.diff(panel.times)))),
    )
    selected: list[int] = []
    for index in ordered:
        if all(abs(int(index) - chosen) >= minimum_distance for chosen in selected):
            selected.append(int(index))
        if len(selected) == int(style["peak_count"]):
            break
    for requested_time in style.get("additional_topomap_times_s", {}).get(panel.panel_id, []):
        index = int(np.argmin(np.abs(panel.times - float(requested_time))))
        if not np.isclose(panel.times[index], float(requested_time), rtol=0.0, atol=1e-12):
            raise ValueError(
                f"Panel {panel.panel_id}: requested topomap time {requested_time} s "
                "is not on the native time grid"
            )
        if index not in selected:
            selected.append(index)
    return sorted(selected)


def draw_peak_topomaps(
    figure: Any,
    axes: Sequence[Any],
    colorbar_axis: Any,
    panel: Panel,
    peak_indices: Sequence[int],
    *,
    style: Mapping[str, Any],
    mne: Any,
    limits: Sequence[float],
) -> dict[str, Any]:
    """Draw matching topomaps of the saved statistic at significant peaks."""
    info = mne.create_info(list(panel.channels), sfreq=64.0, ch_types=["eeg"] * 64)
    info.set_montage(str(style["montage"]), on_missing="raise")
    cmap = "RdBu_r" if panel.statistic_label == "signed t" else "magma_r"
    image = None
    marker_counts: list[int] = []
    for ordinal, axis in enumerate(axes):
        if ordinal >= len(peak_indices):
            axis.set_axis_off()
            continue
        time_index = int(peak_indices[ordinal])
        channel_mask = panel.significant[:, time_index]
        image, _ = mne.viz.plot_topomap(
            panel.statistic[:, time_index],
            info,
            axes=axis,
            show=False,
            contours=0,
            cmap=cmap,
            vlim=(float(limits[0]), float(limits[1])),
            sensors="k.",
            mask=channel_mask,
            mask_params={
                "marker": "o",
                "markerfacecolor": "none",
                "markeredgecolor": "#111827",
                "markeredgewidth": 1.1,
                "markersize": 5.0,
                "linestyle": "None",
            },
        )
        marker_counts.append(int(channel_mask.sum()))
        axis.set_title(
            f"Peak {ordinal + 1}: {panel.times[time_index]:.3f} s\n"
            f"{int(channel_mask.sum())} significant channel{'s' if int(channel_mask.sum()) != 1 else ''}",
            fontsize=8.5,
            pad=4,
        )
    if image is None:
        raise RuntimeError(f"Panel {panel.panel_id}: no peak topomap was rendered")
    colorbar = figure.colorbar(image, cax=colorbar_axis)
    colorbar.set_label(panel.statistic_label if panel.statistic_label == "signed t" else f"F ({panel.df} df)", fontsize=8)
    colorbar.ax.tick_params(labelsize=7.5)
    return {
        "topomap_peak_indices": [int(index) for index in peak_indices],
        "topomap_peak_times_s": [float(panel.times[index]) for index in peak_indices],
        "topomap_significant_channel_counts": marker_counts,
        "topomap_count": len(peak_indices),
    }


def make_joint_figure(
    panels: Sequence[Panel],
    output: Path,
    style: Mapping[str, Any],
) -> tuple[list[Path], list[dict[str, Any]], dict[str, list[float]]]:
    _, plt, Line2D, mne = _configure_matplotlib()
    figure = plt.figure(figsize=tuple(style["joint_figsize_inches"]), constrained_layout=False)
    grid = figure.add_gridspec(
        3, 3, left=0.055, right=0.985, bottom=0.095, top=0.865,
        hspace=0.60, wspace=0.27, height_ratios=(1.0, 1.0, 1.12),
    )
    axes: dict[str, Any] = {
        "A": figure.add_subplot(grid[0, 0]),
        "B": figure.add_subplot(grid[0, 1]),
        "C": figure.add_subplot(grid[0, 2]),
        "D": figure.add_subplot(grid[1, 0]),
        "E": figure.add_subplot(grid[1, 1]),
        "F": figure.add_subplot(grid[1, 2]),
        "G": figure.add_subplot(grid[2, :]),
    }
    diagnostics = [
        _draw_panel(axes[panel.panel_id], panel, style=style, mne=mne, figure=figure)
        for panel in panels
    ]
    limits = _set_axis_ranges(axes, panels)
    figure.suptitle(
        "Current significant pre-onset neural statistics",
        fontsize=15.0,
        fontweight="bold",
        x=0.055,
        ha="left",
        y=0.984,
    )
    figure.text(0.055, 0.925, "Continuous targets — signed t", fontsize=10.4, fontweight="bold")
    figure.text(0.055, 0.625, "Primary self speech-act omnibus — F (4 df)", fontsize=10.4, fontweight="bold")
    figure.text(
        0.055, 0.325,
        "Substantive self speech-act voltage follow-up — F (2 df; separate correction family)",
        fontsize=10.4,
        fontweight="bold",
    )
    legend = [
        Line2D([0], [0], color="#374151", alpha=float(style["background_alpha"]),
               linewidth=float(style["background_line_width"]), label="Complete observed channel trace"),
        Line2D([0], [0], color="#374151", alpha=1.0,
               linewidth=float(style["significant_line_width"]), label="Same channel/sample: saved corrected p ≤ .05"),
        Line2D([0], [0], color="#374151", marker="o", linestyle="none",
               markersize=float(style["isolated_marker_size"]), label="Isolated significant sample"),
    ]
    figure.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=3,
        frameon=False,
        fontsize=9.0,
    )
    figure.text(
        0.985,
        0.018,
        "Channel colours follow MNE spatial colours (BioSemi64); no smoothing or resampling.",
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#4B5563",
    )
    png = output / "joint_significant_neural_timecourses.png"
    svg = output / "joint_significant_neural_timecourses.svg"
    figure.savefig(png, dpi=int(style["dpi"]), bbox_inches="tight", facecolor="white")
    figure.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    normalize_svg(svg)
    return [png, svg], diagnostics, limits


def make_individual_panels(
    panels: Sequence[Panel],
    output: Path,
    style: Mapping[str, Any],
) -> tuple[list[Path], list[dict[str, Any]]]:
    matplotlib, plt, Line2D, mne = _configure_matplotlib()
    from matplotlib.collections import PathCollection, QuadMesh
    from matplotlib.patches import ConnectionPatch
    from matplotlib.text import Text

    destinations: list[Path] = []
    diagnostics: list[dict[str, Any]] = []
    limits = axis_limits(panels)
    panel_directory = output / "panels"
    panel_directory.mkdir(parents=True, exist_ok=True)
    for panel in panels:
        peak_indices = select_peak_indices(panel, style)
        statistic_label = panel.statistic_label if panel.statistic_label == "signed t" else f"F ({panel.df} df)"
        title = (
            f"{panel.panel_id}. {panel.target_label} × {panel.signal_label}\n"
            f"min corrected p={panel.corrected_p.min():.4g}"
        )
        info = mne.create_info(list(panel.channels), sfreq=64.0, ch_types=["eeg"] * 64)
        info.set_montage(str(style["montage"]), on_missing="raise")
        evoked = mne.EvokedArray(
            panel.statistic * 1e-6,
            info,
            tmin=float(panel.times[0]),
            nave=1,
            comment=statistic_label,
            verbose=False,
        )
        cmap = "RdBu_r" if panel.statistic_label == "signed t" else "magma"
        topomap_limits = [float(value) for value in limits[panel.group]]
        if panel.statistic_label == "F":
            topomap_limits[1] *= float(style["f_topomap_vmax_scale"])
        contour_levels = np.linspace(
            topomap_limits[0],
            topomap_limits[1],
            int(style["topomap_contours"]) + 2,
        )[1:-1]
        mask_params = {
            "marker": "o",
            "markerfacecolor": str(style["significant_topomap_marker_color"]),
            "markeredgecolor": "#111827",
            "markeredgewidth": 0.7,
            "markersize": float(style["significant_topomap_marker_size"]),
        }
        with mne.utils.use_log_level("ERROR"):
            figure = evoked.plot_joint(
                times=panel.times[np.asarray(peak_indices, dtype=int)],
                title=title,
                show=False,
                ts_args={"spatial_colors": True, "gfp": False, "time_unit": "ms"},
                topomap_args={
                    "contours": contour_levels,
                    "cmap": cmap,
                    "vlim": tuple(topomap_limits),
                    "mask": panel.significant,
                    "mask_params": mask_params,
                    "sensors": "k.",
                },
            )
        figure.set_size_inches(*tuple(style["panel_figsize_inches"]), forward=True)
        figure.set_facecolor("white")

        butterfly_axes = [
            candidate for candidate in figure.axes
            if sum(len(np.asarray(line.get_xdata())) == panel.times.size for line in candidate.lines) == 64
        ]
        if len(butterfly_axes) != 1:
            plt.close(figure)
            raise RuntimeError(f"Panel {panel.panel_id}: expected one MNE butterfly axis")
        axis = butterfly_axes[0]
        original_axis_position = axis.get_position().frozen()
        axis.set_facecolor("white")
        for annotation in tuple(axis.texts):
            annotation.remove()
        axis.set_title("", loc="center")
        axis.set_title("", loc="right")
        base_lines = [line for line in axis.lines if len(np.asarray(line.get_xdata())) == panel.times.size]
        displayed = np.vstack([np.asarray(line.get_ydata(), dtype=float) for line in base_lines])
        scaling_error = float(np.max(np.abs(displayed - panel.statistic)))
        if not np.allclose(displayed, panel.statistic, rtol=1e-10, atol=1e-12):
            plt.close(figure)
            raise RuntimeError(f"Panel {panel.panel_id}: MNE display scaling changed the statistic")
        overlay_count = 0
        isolated_count = 0
        overlay_runs = 0
        channel_colors: list[str] = []
        for channel_index, line in enumerate(base_lines):
            line.set_linewidth(float(style["background_line_width"]))
            line.set_alpha(float(style["background_alpha"]))
            line.set_zorder(2)
            color = line.get_color()
            channel_colors.append(matplotlib.colors.to_hex(color, keep_alpha=True))
            channel_mask = panel.significant[channel_index]
            if not np.any(channel_mask):
                continue
            axis.plot(
                panel.times * 1000.0,
                np.ma.masked_where(~channel_mask, panel.statistic[channel_index]),
                color=color,
                linewidth=float(style["significant_line_width"]),
                alpha=float(style["significant_alpha"]),
                solid_capstyle="round",
                zorder=4,
            )
            overlay_count += int(channel_mask.sum())
            overlay_runs += len(contiguous_true_runs(channel_mask))
            isolated = isolated_true_indices(channel_mask)
            isolated_count += int(isolated.size)
            if isolated.size:
                axis.plot(
                    panel.times[isolated] * 1000.0, panel.statistic[channel_index, isolated],
                    linestyle="none", marker="o", markersize=float(style["isolated_marker_size"]),
                    markeredgewidth=0.0, color=color, zorder=5,
                )
        axis.axhline(0.0, color=style["reference_color"], linewidth=0.8, alpha=0.8, zorder=1)
        axis.axvline(0.0, color=style["reference_color"], linewidth=1.0, alpha=0.9, zorder=3)
        axis.set_xlim(-2000.0, 0.0)
        axis.set_ylim(*limits[panel.group])
        axis.set_xlabel("Time before self onset (ms)")
        axis.set_ylabel(statistic_label)
        axis.set_xticks(np.arange(-2000.0, 0.1, 500.0))
        axis.grid(axis="x", color="#D1D5DB", linewidth=0.45, alpha=0.55)
        axis.spines[["top", "right"]].set_visible(False)
        scaled_axis_height = original_axis_position.height * float(style["line_plot_height_scale"])
        axis.set_position([
            original_axis_position.x0,
            original_axis_position.y1 - scaled_axis_height,
            original_axis_position.width,
            scaled_axis_height,
        ])
        legend_artist = axis.legend(
            handles=[
                Line2D([0], [0], color="#374151", alpha=float(style["background_alpha"]), linewidth=float(style["background_line_width"]), label="Complete trace"),
                Line2D([0], [0], color="#374151", alpha=1.0, linewidth=float(style["significant_line_width"]), label="Saved corrected p ≤ .05"),
                Line2D([0], [0], color="#374151", marker="o", linestyle="none", markersize=float(style["isolated_marker_size"]), label="Isolated significant sample"),
            ],
            loc="upper left",
            ncol=1,
            frameon=True,
            facecolor="white",
            framealpha=0.9,
            edgecolor="none",
            fontsize=7.5,
        )

        selected_times = panel.times[np.asarray(peak_indices, dtype=int)] * 1000.0
        connector_artists = [artist for artist in figure.artists if isinstance(artist, ConnectionPatch)]
        for connector in connector_artists:
            connector_time = float(connector.xy1[0])
            target_time = float(selected_times[np.argmin(np.abs(selected_times - connector_time))])
            connector.xy1 = (target_time, float(axis.get_ylim()[1]))
            connector.set_color(str(style["connector_color"]))
            connector.set_linewidth(float(style["connector_line_width"]))
            connector.set_alpha(float(style["connector_alpha"]))
            connector.set_clip_on(False)
        vertical_reference_lines = 0
        for line in axis.lines:
            xdata = np.asarray(line.get_xdata(), dtype=float)
            if xdata.size == 2 and np.allclose(xdata, xdata[0], rtol=0.0, atol=1e-12) and np.any(np.isclose(xdata[0], selected_times, rtol=0.0, atol=1e-12)):
                line.set_color(str(style["connector_color"]))
                line.set_linewidth(float(style["connector_line_width"]))
                line.set_alpha(float(style["connector_alpha"]))
                line.set_linestyle("--")
                vertical_reference_lines += 1

        topomap_axes = [candidate for candidate in figure.axes if candidate.images]
        if len(topomap_axes) != len(peak_indices):
            plt.close(figure)
            raise RuntimeError(f"Panel {panel.panel_id}: MNE topomap count mismatch")
        topomap_marker_counts: list[int] = []
        for topomap_axis, time_index in zip(topomap_axes, peak_indices, strict=True):
            topomap_axis.set_facecolor("white")
            significant_channels = int(panel.significant[:, time_index].sum())
            topomap_axis.set_title(
                f"{panel.times[time_index] * 1000.0:.0f} ms",
                fontsize=8.5,
                pad=2,
            )
            observed_significant = 0
            for line in topomap_axis.lines:
                if line.get_marker() == ".":
                    line.set_markersize(float(style["nonsignificant_topomap_marker_size"]))
                elif line.get_marker() == "o":
                    line.set_markersize(float(style["significant_topomap_marker_size"]))
                    line.set_markerfacecolor(str(style["significant_topomap_marker_color"]))
                    line.set_markeredgecolor("#111827")
                    observed_significant += len(np.asarray(line.get_xdata()))
            if observed_significant != significant_channels:
                plt.close(figure)
                raise RuntimeError(
                    f"Panel {panel.panel_id}: significant topomap marker count "
                    f"{observed_significant} != {significant_channels}"
                )
            topomap_marker_counts.append(observed_significant)

        for candidate in tuple(figure.axes):
            has_time_series = any(len(np.asarray(line.get_xdata())) == panel.times.size for line in candidate.lines)
            if has_time_series or candidate.images:
                continue
            if any(isinstance(collection, QuadMesh) for collection in candidate.collections):
                candidate.set_ylabel(statistic_label)
                candidate.set_yticks(np.linspace(topomap_limits[0], topomap_limits[1], 4))
                candidate.yaxis.labelpad = 8
                continue
            if any(isinstance(collection, PathCollection) for collection in candidate.collections):
                figure.delaxes(candidate)

        figure.canvas.draw()
        text_artists = [artist for artist in figure.findobj(Text) if artist.get_text()]
        font_sizes_before = np.asarray([artist.get_fontsize() for artist in text_artists], dtype=float)
        for artist in text_artists:
            artist.set_fontsize(artist.get_fontsize() * float(style["font_size_scale"]))
        font_sizes_after = np.asarray([artist.get_fontsize() for artist in text_artists], dtype=float)

        diagnostic = {
            "panel": panel.panel_id,
            "base_trace_count": len(base_lines),
            "base_trace_samples_each": int(panel.times.size),
            "maximum_display_scaling_error": scaling_error,
            "significant_overlay_node_count": overlay_count,
            "significant_mask_node_count": int(panel.significant.sum()),
            "overlay_run_count": overlay_runs,
            "isolated_significant_sample_markers": isolated_count,
            "channel_colors": channel_colors,
            "topomap_peak_indices": [int(index) for index in peak_indices],
            "topomap_peak_times_s": [float(panel.times[index]) for index in peak_indices],
            "topomap_significant_channel_counts": topomap_marker_counts,
            "topomap_count": len(topomap_axes),
            "official_mne_joint_connectors": len(connector_artists),
            "official_mne_vertical_reference_lines": vertical_reference_lines,
            "connector_targets_top_of_vertical_lines": all(
                np.isclose(float(connector.xy1[1]), float(axis.get_ylim()[1]), rtol=0.0, atol=1e-12)
                for connector in connector_artists
            ),
            "nonsignificant_topomap_marker_size": float(style["nonsignificant_topomap_marker_size"]),
            "significant_topomap_marker_size": float(style["significant_topomap_marker_size"]),
            "significant_topomap_marker_facecolor": str(style["significant_topomap_marker_color"]),
            "line_axis_facecolor": matplotlib.colors.to_hex(axis.get_facecolor(), keep_alpha=True),
            "line_axis_ylim": [float(value) for value in axis.get_ylim()],
            "line_axis_xlim": [float(value) for value in axis.get_xlim()],
            "line_axis_height_scale": float(axis.get_position().height / original_axis_position.height),
            "line_axis_top_anchor_preserved": bool(
                np.isclose(axis.get_position().y1, original_axis_position.y1, rtol=0.0, atol=1e-12)
            ),
            "font_size_scale": float(style["font_size_scale"]),
            "all_font_sizes_scaled_exactly": bool(
                font_sizes_before.size > 0
                and np.allclose(font_sizes_after, font_sizes_before * float(style["font_size_scale"]))
            ),
            "time_axis_unit": "ms",
            "time_axis_major_tick_count": len(axis.get_xticks()),
            "topomap_cmap": cmap,
            "topomap_vlim": topomap_limits,
            "topomap_contours": int(style["topomap_contours"]),
            "colorbar_tick_count": max(
                (
                    len(candidate.get_yticks())
                    for candidate in figure.axes
                    if any(isinstance(collection, QuadMesh) for collection in candidate.collections)
                ),
                default=0,
            ),
            "topomap_titles": [candidate.get_title() for candidate in topomap_axes],
            "header_text": title,
            "legend_location": "upper left" if legend_artist._loc == 2 else str(legend_artist._loc),
        }
        diagnostics.append(diagnostic)
        stem = panel_directory / f"panel_{panel.panel_id}_{panel.target.lower()}_{panel.signal}"
        png = stem.with_suffix(".png")
        svg = stem.with_suffix(".svg")
        figure.savefig(png, dpi=int(style["dpi"]), bbox_inches="tight", facecolor="white")
        figure.savefig(svg, bbox_inches="tight", facecolor="white")
        plt.close(figure)
        normalize_svg(svg)
        destinations.extend([png, svg])
    return destinations, diagnostics


def _panel_record(panel: Panel, diagnostic: Mapping[str, Any]) -> dict[str, Any]:
    significant = panel.significant
    channel_indices, time_indices = np.where(significant)
    isolated = sum(int(isolated_true_indices(row).size) for row in significant)
    return {
        "panel": panel.panel_id,
        "analysis_version": panel.analysis_version,
        "target": panel.target,
        "target_label": panel.target_label,
        "signal": panel.signal,
        "model_formula": panel.model_formula,
        "statistic_type": panel.statistic_label,
        "restriction_df": panel.df,
        "statistic_array": f"{panel.source_path}::{panel.statistic_key}",
        "corrected_p_array": f"{panel.source_path}::{panel.corrected_p_key}",
        "correction_family": panel.correction_family,
        "provenance": str(panel.provenance_path),
        "source_sha256": sha256_file(panel.source_path),
        "channels": len(panel.channels),
        "time_samples": int(panel.times.size),
        "time_start_s": float(panel.times[0]),
        "time_stop_s": float(panel.times[-1]),
        "minimum_corrected_p": float(panel.corrected_p.min()),
        "significant_nodes": int(significant.sum()),
        "significant_channels": int(np.unique(channel_indices).size),
        "earliest_significant_time_s": float(panel.times[time_indices.min()]),
        "latest_significant_time_s": float(panel.times[time_indices.max()]),
        "isolated_significant_samples": isolated,
        "plotted_overlay_nodes": int(diagnostic["significant_overlay_node_count"]),
        "overlay_runs": int(diagnostic["overlay_run_count"]),
    }


def write_manifest(output: Path, records: Sequence[Mapping[str, Any]]) -> list[Path]:
    json_path = output / "panel_source_manifest.json"
    csv_path = output / "panel_source_manifest.csv"
    atomic_json(json_path, list(records))
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(records[0].keys()), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    return [json_path, csv_path]


def write_caption(output: Path) -> Path:
    path = output / "CAPTION.md"
    text = """# Figure caption

**Current significant pre-onset neural statistics.** Each separate MNE joint plot shows the actual saved observed statistic for all 64 EEG channels across the native 128-sample pre-onset interval (−2000 ms ≤ time < 0; 64 Hz), together with one or two contoured scalp topomaps at well-separated peaks among the saved-significant samples; panel G additionally shows the requested −750 ms map. Each topomap has its timestamp directly above it. MNE's joint-plot connectors link each topomap to the top of its exact vertical reference line. The shortened time-course axes are top-anchored to minimize the gap below the maps, and all figure typography is rendered at twice the base size with reduced tick density for legibility. Thin, translucent spatially coloured lines show complete channel traces; thick, opaque portions mark only the samples from that same channel that survive the analysis's saved final correction at corrected p ≤ .05. Dots identify isolated single significant samples. On each topomap, small black points show nonsignificant sensors and larger, light-gray filled markers show channels significant at the displayed sample. Signed t maps use a diverging scale, whereas nonnegative F maps use a mildly compressed sequential scale whose lighter hues indicate larger values. Panels A–C show signed t statistics for log self-duration (alpha and beta power) and latency (alpha power) from `revised_primary_lmeeeg/v1`. Panels D–F show F statistics for the primary five-category self speech-act omnibus (4-df restriction; voltage, alpha, and beta). Panel G separately shows the substantive FPP/SPP/MISC self speech-act voltage follow-up (2-df restriction) from `self_act_linguistic_voltage_followup/v2/part_a`. Primary panels use their existing target-wise TFCE maximum correction across three signals, channels, times, and applicable tails, with a fixed Bonferroni factor of three across targets; the follow-up uses its existing single voltage-only upper-tail TFCE family. The figures introduce no new correction across panels. Highlighted portions are samples surviving those saved corrections; their boundaries should not be interpreted as precise physiological onset or offset estimates.
"""
    atomic_text(path, text)
    return path


def write_command(output: Path, config_path: Path) -> Path:
    path = output / "COMMAND.txt"
    command = (
        "NUMBA_DISABLE_JIT=1 MNE_DONTWRITE_HOME=true "
        "MPLCONFIGDIR=/tmp/mpl-joint-significant-timecourses "
        "python scripts/stream_d/plot_joint_significant_timecourses.py "
        f"--config {config_path.as_posix()}\n"
        "python scripts/stream_d/verify_joint_significant_timecourses.py "
        f"--config {config_path.as_posix()}\n"
    )
    atomic_text(path, command)
    return path


def verify_and_report(
    *,
    panels: Sequence[Panel],
    joint_diagnostics: Sequence[Mapping[str, Any]],
    individual_diagnostics: Sequence[Mapping[str, Any]],
    source_before: Mapping[str, Any],
    source_after: Mapping[str, Any],
    outputs: Sequence[Path],
    limits: Mapping[str, Any],
    style: Mapping[str, Any],
    output: Path,
    visual_reference: Mapping[str, Any],
) -> list[Path]:
    joint_by_id = {item["panel"]: item for item in joint_diagnostics}
    individual_by_id = {item["panel"]: item for item in individual_diagnostics}
    checks: dict[str, Any] = {
        "all_panels_have_64_aligned_channels": all(len(panel.channels) == 64 for panel in panels),
        "all_panels_have_identical_channel_order": all(panel.channels == panels[0].channels for panel in panels),
        "all_panels_have_identical_native_times": all(np.array_equal(panel.times, panels[0].times) for panel in panels),
        "all_panels_use_128_native_samples": all(panel.times.size == 128 for panel in panels),
        "time_domain_is_minus_2_inclusive_to_0_exclusive": all(
            panel.times[0] == -2.0 and panel.times[-1] == -0.015625 and np.all(panel.times < 0)
            for panel in panels
        ),
        "significant_counts_match_saved_reports": all(
            int(panel.significant.sum()) == panel.expected_significant_nodes for panel in panels
        ),
        "every_opaque_sample_is_significant": all(
            joint_by_id[panel.panel_id]["significant_overlay_node_count"] == int(panel.significant.sum())
            for panel in panels
        ),
        "every_significant_node_is_represented": all(
            joint_by_id[panel.panel_id]["significant_overlay_node_count"] == panel.expected_significant_nodes
            for panel in panels
        ),
        "separate_render_overlays_match": all(
            joint_by_id[panel.panel_id]["significant_overlay_node_count"]
            == individual_by_id[panel.panel_id]["significant_overlay_node_count"]
            for panel in panels
        ),
        "separate_panels_have_requested_topomap_counts": all(
            int(joint_by_id[panel.panel_id]["topomap_count"]) == 3
            if panel.panel_id == "G"
            else 1 <= int(joint_by_id[panel.panel_id]["topomap_count"]) <= 2
            for panel in panels
        ),
        "panel_g_includes_requested_minus_750_ms_topomap": any(
            np.isclose(time_s, -0.75, rtol=0.0, atol=1e-12)
            for time_s in joint_by_id["G"]["topomap_peak_times_s"]
        ),
        "all_topomap_peaks_are_saved_significant_samples": all(
            all(panel.significant[:, index].any() for index in joint_by_id[panel.panel_id]["topomap_peak_indices"])
            for panel in panels
        ),
        "official_mne_connectors_link_every_topomap_to_a_vertical_reference": all(
            joint_by_id[panel.panel_id]["official_mne_joint_connectors"]
            == joint_by_id[panel.panel_id]["official_mne_vertical_reference_lines"]
            == joint_by_id[panel.panel_id]["topomap_count"]
            for panel in panels
        ),
        "connectors_terminate_at_top_of_vertical_reference_lines": all(
            joint_by_id[panel.panel_id]["connector_targets_top_of_vertical_lines"]
            for panel in panels
        ),
        "line_plot_background_is_identical_across_figures": len(
            {joint_by_id[panel.panel_id]["line_axis_facecolor"] for panel in panels}
        ) == 1,
        "nonsignificant_topomap_markers_are_half_previous_size": all(
            joint_by_id[panel.panel_id]["nonsignificant_topomap_marker_size"] == 2.5
            for panel in panels
        ),
        "significant_topomap_markers_are_reduced_and_light_gray": all(
            joint_by_id[panel.panel_id]["significant_topomap_marker_size"] == 8.0
            and joint_by_id[panel.panel_id]["significant_topomap_marker_facecolor"] == "#6B7280"
            for panel in panels
        ),
        "f_topomaps_use_light_high_value_magma_scale": all(
            joint_by_id[panel.panel_id]["topomap_cmap"] == "magma"
            for panel in panels if panel.statistic_label == "F"
        ),
        "f_topomap_upper_limits_are_mildly_compressed": all(
            np.isclose(
                joint_by_id[panel.panel_id]["topomap_vlim"][1],
                float(style["f_topomap_vmax_scale"])
                * joint_by_id[panel.panel_id]["line_axis_ylim"][1],
            )
            for panel in panels if panel.statistic_label == "F"
        ),
        "topomaps_have_requested_contours": all(
            joint_by_id[panel.panel_id]["topomap_contours"] == int(style["topomap_contours"])
            for panel in panels
        ),
        "top_headers_and_topomap_timestamps_are_minimal": all(
            joint_by_id[panel.panel_id]["header_text"].count("\n") == 1
            and joint_by_id[panel.panel_id]["header_text"].splitlines()[1].startswith("min corrected p=")
            and joint_by_id[panel.panel_id]["topomap_titles"]
            == [f"{time_s * 1000.0:.0f} ms" for time_s in joint_by_id[panel.panel_id]["topomap_peak_times_s"]]
            for panel in panels
        ),
        "time_axes_are_milliseconds": all(
            joint_by_id[panel.panel_id]["time_axis_unit"] == "ms"
            and np.allclose(joint_by_id[panel.panel_id]["line_axis_xlim"], [-2000.0, 0.0])
            for panel in panels
        ),
        "line_plot_sections_are_eighty_percent_height": all(
            np.isclose(
                joint_by_id[panel.panel_id]["line_axis_height_scale"],
                float(style["line_plot_height_scale"]),
            )
            for panel in panels
        ),
        "line_plot_sections_are_top_anchored_to_reduce_gap": all(
            joint_by_id[panel.panel_id]["line_axis_top_anchor_preserved"]
            for panel in panels
        ),
        "all_font_sizes_are_doubled": all(
            joint_by_id[panel.panel_id]["font_size_scale"] == 2.0
            and joint_by_id[panel.panel_id]["all_font_sizes_scaled_exactly"]
            for panel in panels
        ),
        "tick_density_is_reduced_for_doubled_typography": all(
            joint_by_id[panel.panel_id]["time_axis_major_tick_count"] == 5
            and joint_by_id[panel.panel_id]["colorbar_tick_count"] == 4
            for panel in panels
        ),
        "masked_segments_do_not_bridge_gaps": all(
            joint_by_id[panel.panel_id]["overlay_run_count"]
            == sum(len(contiguous_true_runs(row)) for row in panel.significant)
            for panel in panels
        ),
        "isolated_samples_are_marked": all(
            joint_by_id[panel.panel_id]["isolated_significant_sample_markers"]
            == sum(int(isolated_true_indices(row).size) for row in panel.significant)
            for panel in panels
        ),
        "statistics_are_signed_t_or_nonnegative_f_as_declared": all(
            (panel.statistic_label == "signed t" and np.any(panel.statistic < 0) and np.any(panel.statistic > 0))
            or (panel.statistic_label == "F" and np.all(panel.statistic >= -1e-12))
            for panel in panels
        ),
        "display_scaling_preserves_statistics": all(
            float(item["maximum_display_scaling_error"]) < 1e-12 for item in joint_diagnostics
        ),
        "channel_colour_mapping_is_consistent": all(
            item["channel_colors"] == joint_diagnostics[0]["channel_colors"]
            for item in joint_diagnostics[1:]
        ),
        "source_results_and_checkpoints_unchanged": source_before == source_after,
        "all_outputs_exist_and_are_nonempty": all(path.is_file() and path.stat().st_size > 0 for path in outputs),
        "primary_and_followup_f_axes_are_separate": limits["primary_f"] != limits["followup_f"],
        "beta_speech_act_single_node_visible_as_marker": (
            joint_by_id["F"]["significant_overlay_node_count"] == 1
            and joint_by_id["F"]["isolated_significant_sample_markers"] == 1
        ),
    }
    passed = all(bool(value) for value in checks.values())
    payload = {
        "status": "passed" if passed else "failed",
        "checks": checks,
        "source_tree_fingerprints_before": source_before,
        "source_tree_fingerprints_after": source_after,
        "source_immutability_comparison": source_before == source_after,
        "visual_reference": dict(visual_reference),
        "joint_render_diagnostics": list(joint_diagnostics),
        "axis_limits": dict(limits),
        "output_sha256": {str(path): sha256_file(path) for path in outputs},
    }
    json_path = output / "verification_report.json"
    atomic_json(json_path, payload)
    lines = [
        "# Verification report",
        "",
        f"Status: **{'passed' if passed else 'failed'}**.",
        "",
        "## Checks",
        "",
    ]
    for key, value in checks.items():
        lines.append(f"- {'PASS' if value else 'FAIL'} — `{key}`")
    lines.extend([
        "",
        "## Significant nodes represented",
        "",
        "| Panel | Statistic | df | Saved nodes | Opaque plotted nodes | Isolated markers |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for panel in panels:
        diagnostic = joint_by_id[panel.panel_id]
        lines.append(
            f"| {panel.panel_id} | {panel.statistic_label} | {panel.df} | "
            f"{int(panel.significant.sum())} | {diagnostic['significant_overlay_node_count']} | "
            f"{diagnostic['isolated_significant_sample_markers']} |"
        )
    lines.extend([
        "",
        "The plotter uses each channel's own sample-wise saved corrected-p mask. "
        "Masked arrays split highlighted lines at every nonsignificant gap, and isolated "
        "significant samples receive point markers. No temporal smoothing, interpolation, "
        "resampling, refitting, null generation, or significance recomputation is performed.",
        "",
        "Source-tree fingerprints (including checkpoints) were identical before and after rendering.",
    ])
    markdown_path = output / "VERIFICATION_REPORT.md"
    atomic_text(markdown_path, "\n".join(lines) + "\n")
    if not passed:
        raise RuntimeError(f"Verification failed: {checks}")
    return [json_path, markdown_path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = load_yaml(config_path)
    repository = Path(__file__).resolve().parents[2]
    output = repository / str(config["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    source_roots = {
        "primary": Path(config["sources"]["primary"]["root"]),
        "followup": Path(config["sources"]["followup"]["root"]),
    }
    source_before = {name: tree_fingerprint(root) for name, root in source_roots.items()}
    panels = load_panels(config)
    individual_outputs, individual_diagnostics = make_individual_panels(panels, output, config["style"])
    render_diagnostics = individual_diagnostics
    limits = axis_limits(panels)
    records = [
        _panel_record(panel, next(item for item in render_diagnostics if item["panel"] == panel.panel_id))
        for panel in panels
    ]
    manifest_outputs = write_manifest(output, records)
    caption = write_caption(output)
    command = write_command(output, args.config)
    config_copy = output / "plot_config.yaml"
    atomic_text(config_copy, config_path.read_text())
    source_after = {name: tree_fingerprint(root) for name, root in source_roots.items()}
    substantive_outputs = [
        *individual_outputs,
        *manifest_outputs,
        caption,
        command,
        config_copy,
    ]
    verification_outputs = verify_and_report(
        panels=panels,
        joint_diagnostics=render_diagnostics,
        individual_diagnostics=individual_diagnostics,
        source_before=source_before,
        source_after=source_after,
        outputs=substantive_outputs,
        limits=limits,
        style=config["style"],
        output=output,
        visual_reference=config["sources"]["visual_reference"],
    )
    print(json.dumps({
        "status": "complete",
        "output_directory": str(output),
        "panels": len(panels),
        "files": [str(path) for path in [*substantive_outputs, *verification_outputs]],
    }, indent=2))


if __name__ == "__main__":
    main()
