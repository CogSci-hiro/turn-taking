"""Render Supplementary Figure S4 from the nine frozen primary result maps.

The module is plotting-only.  It validates the completed revised-primary
package and delegates every trace/topography panel to the shared Figure 5/6
joint-statistic renderer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba-s4")

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from turntaking.release.contract import verify_resolved_config, verify_source_product
from turntaking.revision.figure6_duration_association_alternatives import (  # noqa: E402
    draw_joint_statistic_axes,
)


ROOT = Path(__file__).resolve().parents[3]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _resolve(value: str, config_path: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    candidate = (ROOT / path).resolve()
    if candidate.exists() or str(value).startswith(("outputs/", "results/", "configs/", "src/")):
        return candidate
    return (config_path.parent / path).resolve()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _load_config(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _t_colormap(config: Mapping[str, Any]):
    from matplotlib.colors import LinearSegmentedColormap

    stops = config["style"]["t"]["scalp_stops"]
    return LinearSegmentedColormap.from_list(
        "figure6_signed_t",
        [((float(position) + 1.0) / 2.0, str(color)) for position, color in stops],
    )


def _source_paths(config: Mapping[str, Any], config_path: Path) -> dict[str, Path]:
    source_root = _resolve(str(config["paths"]["source_root"]), config_path)
    paths = {
        "frozen_analysis": source_root / "frozen_analysis.json",
        "provenance": source_root / "provenance.json",
        "verification": source_root / "verification.json",
        "target_signal_results": source_root / "target_signal_results.csv",
        "channel_names": source_root / "channel_names.json",
        "statistical_times": source_root / "statistical_times_s.npy",
    }
    for row in config["grid"]["rows"]:
        for column in config["grid"]["columns"]:
            key = f"map_{row['target']}_{column['signal']}"
            paths[key] = source_root / f"final_maps__{row['target']}__{column['signal']}.npz"
    paths["figure5_config"] = _resolve(str(config["paths"]["figure5_config"]), config_path)
    paths["figure6_config"] = _resolve(str(config["paths"]["figure6_config"]), config_path)
    paths["shared_renderer"] = _resolve(str(config["paths"]["shared_renderer"]), config_path)
    if config["paths"].get("source_release_root"):
        return {key: value.resolve() for key, value in paths.items()}
    figure5_root = _resolve(str(config["paths"]["figure5_reference_root"]), config_path)
    figure6_root = _resolve(str(config["paths"]["figure6_reference_root"]), config_path)
    paths.update(
        {
            "figure5_reference_png": figure5_root / "Figure_5_self_speech_act_voltage_followup_v4_requested_times.png",
            "figure5_reference_svg": figure5_root / "Figure_5_self_speech_act_voltage_followup_v4_requested_times.svg",
            "figure5_reference_pdf": figure5_root / "Figure_5_self_speech_act_voltage_followup_v4_requested_times.pdf",
            "figure6_reference_png": figure6_root / "Figure_6_duration_association_alternatives_v1.png",
            "figure6_reference_svg": figure6_root / "Figure_6_duration_association_alternatives_v1.svg",
            "figure6_reference_pdf": figure6_root / "Figure_6_duration_association_alternatives_v1.pdf",
        }
    )
    return {key: value.resolve() for key, value in paths.items()}


def load_verified_maps(config: Mapping[str, Any], config_path: Path):
    paths = _source_paths(config, config_path)
    source = config["paths"].get("source_release_root")
    release_root = Path(source) if source else None
    expected_hashes = config["inputs"]["expected_sha256"]
    input_records = []
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required S4 source is missing: {path}")
        if release_root and key in {"figure5_config", "figure6_config"}:
            actual = verify_resolved_config(release_root, path)
        elif release_root and key != "shared_renderer":
            actual = verify_source_product(release_root, "primary_statistics", path)
        else:
            actual = _sha256(path)
            if not release_root and actual != expected_hashes[key]:
                raise ValueError(f"S4 source hash mismatch for {key}: {path}")
        input_records.append({"key": key, "path": str(path), "sha256": actual})

    frozen = json.loads(paths["frozen_analysis"].read_text(encoding="utf-8"))
    verification = json.loads(paths["verification"].read_text(encoding="utf-8"))
    provenance = json.loads(paths["provenance"].read_text(encoding="utf-8"))
    results = pd.read_csv(paths["target_signal_results"])
    channels = np.asarray(json.loads(paths["channel_names"].read_text()), dtype=str)
    times = np.asarray(np.load(paths["statistical_times"]), dtype=float)
    expected = config["analysis_identity"]
    if frozen["counts"] != {
        "dyads": int(expected["expected_dyads"]),
        "events": int(expected["expected_events"]),
        "participant_runs": int(expected["expected_participant_runs"]),
        "participants": int(expected["expected_participants"]),
    }:
        raise ValueError("Frozen primary-analysis counts differ from the S4 contract")
    if not bool(verification.get("passed")):
        raise ValueError("Authoritative primary verification did not pass")
    expected_restrictions = {"MD": 1, "ML": 1, "MA": 4}
    for target, rank in expected_restrictions.items():
        if int(frozen["designs"][target]["restriction_rank"]) != rank:
            raise ValueError(f"Unexpected {target} restriction rank")
    if frozen["designs"]["MD"]["tested_names"] != ["log_self_duration"]:
        raise ValueError("MD is not the frozen log-duration test")
    if frozen["designs"]["ML"]["tested_names"] != ["latency"]:
        raise ValueError("ML is not the frozen signed-latency test")
    expected_ma = [
        "self_speech_act[T.SPP]",
        "self_speech_act[T.MISC/other]",
        "self_speech_act[T.Mixed]",
        "self_speech_act[T.Unknown/unresolved]",
    ]
    if frozen["designs"]["MA"]["tested_names"] != expected_ma:
        raise ValueError("MA is not the frozen primary four-contrast category test")
    if channels.shape != (64,) or times.shape != (128,):
        raise ValueError("Unexpected channel or time dimensions")
    if not np.allclose(times, np.arange(128) / 64.0 - 2.0, atol=0, rtol=0):
        raise ValueError("Primary native time grid differs from −2 to −0.015625 s at 64 Hz")

    panels: dict[str, dict[str, Any]] = {}
    source_order = []
    for row in config["grid"]["rows"]:
        target = str(row["target"])
        for column in config["grid"]["columns"]:
            signal = str(column["signal"])
            panel = str(config["grid"]["panel_letters"][target][signal])
            key = f"map_{target}_{signal}"
            with np.load(paths[key], allow_pickle=False) as archive:
                statistic = np.asarray(archive["observed_statistic"], dtype=float)
                corrected_p = np.asarray(archive["final_corrected_p"], dtype=float)
                map_channels = np.asarray(archive["channel_names"], dtype=str)
                map_times = np.asarray(archive["time_seconds"], dtype=float)
                tested_names = np.asarray(archive["tested_names"], dtype=str).tolist()
                inference_status = str(np.asarray(archive["inference_status"]).item())
                completed = int(np.asarray(archive["completed_resamples"]).item())
            if statistic.shape != (64, 128) or corrected_p.shape != statistic.shape:
                raise ValueError(f"Unexpected map shape for {target}/{signal}")
            if not np.array_equal(map_channels, channels) or not np.array_equal(map_times, times):
                raise ValueError(f"Channel/time mismatch for {target}/{signal}")
            if tested_names != frozen["designs"][target]["tested_names"]:
                raise ValueError(f"Test identity mismatch for {target}/{signal}")
            if inference_status != "completed_500" or completed != 500:
                raise ValueError(f"Incomplete primary inference for {target}/{signal}")
            significant = corrected_p <= float(config["analysis_identity"]["corrected_p_threshold"])
            expected_nodes = int(config["expected_corrected_nodes"][target][signal])
            if int(significant.sum()) != expected_nodes:
                raise ValueError(f"Corrected-node count mismatch for {target}/{signal}")
            row_match = results.loc[
                results["target"].astype(str).eq(target)
                & results["signal"].astype(str).eq(signal)
            ]
            if len(row_match) != 1 or int(row_match.iloc[0]["significant_nodes"]) != expected_nodes:
                raise ValueError(f"Result-table mismatch for {target}/{signal}")
            panels[panel] = {
                "panel": panel,
                "target": target,
                "signal": signal,
                "row_label": str(row["label"]),
                "column_label": str(column["label"]),
                "statistic_name": str(row["statistic_name"]),
                "statistic": statistic,
                "corrected_p": corrected_p,
                "significant": significant,
                "expected_nodes": expected_nodes,
                "source_path": str(paths[key]),
                "source_sha256": _sha256(paths[key]),
            }
            source_order.append(panel)
    if source_order != list("ABCDEFGHI"):
        raise ValueError("S4 grid order is not A–I")
    return panels, channels, times, {
        "inputs": input_records,
        "frozen": frozen,
        "source_verification": verification,
        "source_provenance": provenance,
        "source_order": source_order,
        "paths": {key: str(value) for key, value in paths.items()},
    }


def _trace_config(
    style: Mapping[str, Any], statistic_name: str, font_scale: float
) -> dict[str, Any]:
    return {
        "palette": {
            "background_alpha": float(style["background_alpha"]),
            "background_linewidth": float(style["background_linewidth"]),
            "background_color": str(style["background_color"]),
            "significant_alpha": float(style["significant_alpha"]),
            "significant_linewidth": float(style["significant_linewidth"]),
            "trace_colour_source": str(style["trace_colour_source"]),
        },
        "plot": {
            "trace_y_label": statistic_name,
            "trace_x_label": "Time from self onset (s)",
            "font_scale": float(font_scale),
        },
    }


def render(config_path: Path) -> dict[str, Any]:
    config = _load_config(config_path)
    panels, channels, times, source_record = load_verified_maps(config, config_path)
    output = _resolve(str(config["paths"]["output_root"]), config_path)
    output.mkdir(parents=True, exist_ok=True)
    stem = str(config["plot"]["output_basename"])
    font_scale = float(config["plot"]["font_scale"])

    t_values = np.concatenate([panels[p]["statistic"].ravel() for p in "ABCDEF"])
    t_limit = float(np.max(np.abs(t_values)))
    f_values = np.concatenate([panels[p]["statistic"].ravel() for p in "GHI"])
    f_limit = float(np.max(f_values))
    t_cmap = _t_colormap(config)
    f_cmap = plt.get_cmap(str(config["style"]["f"]["cmap"]))
    t_norm = TwoSlopeNorm(vmin=-t_limit, vcenter=0.0, vmax=t_limit)
    f_norm = Normalize(vmin=0.0, vmax=f_limit)

    matplotlib.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "svg.hashsalt": "supplementary-figure-s4-primary-joint-grid-v1",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10.0 * font_scale,
        }
    )
    fig = plt.figure(figsize=tuple(config["plot"]["figure_size_inches"]), facecolor="white")
    outer = fig.add_gridspec(
        3,
        3,
        left=0.065,
        right=0.985,
        bottom=0.075,
        top=0.94,
        wspace=0.19,
        hspace=0.26,
    )
    diagnostics: dict[str, Any] = {}
    plotted: dict[str, np.ndarray] = {"channels": channels, "times_s": times}
    for panel in "ABCDEFGHI":
        item = panels[panel]
        col = (ord(panel) - ord("A")) % 3
        # Explicit arithmetic is clearer for the A–I row-major contract.
        row = (ord(panel) - ord("A")) // 3
        cell = outer[row, col].subgridspec(
            2, 4, height_ratios=[0.78, 1.18], width_ratios=[1, 1, 1, 0.08], hspace=0.03, wspace=0.04
        )
        topo_axes = [fig.add_subplot(cell[0, index]) for index in range(3)]
        cbar_axis = fig.add_subplot(cell[0, 3])
        trace_axis = fig.add_subplot(cell[1, :3])
        is_f = item["target"] == "MA"
        style = config["style"]["f" if is_f else "t"]
        indices = list(map(int, style["topography_indices"]))
        cmap = f_cmap if is_f else t_cmap
        norm = f_norm if is_f else t_norm
        limit = f_limit if is_f else t_limit
        y_limits = (0.0, f_limit) if is_f else (-t_limit, t_limit)
        panel_record = draw_joint_statistic_axes(
            figure=fig,
            trace_axis=trace_axis,
            topography_axes=topo_axes,
            channels=channels,
            times=times,
            statistic=item["statistic"],
            significant=item["significant"],
            topography_indices=indices,
            topography_labels=list(style["topography_labels"]),
            trace_config=_trace_config(style, item["statistic_name"], font_scale),
            trace_limit=limit,
            trace_y_limits=y_limits,
            cmap=cmap,
            norm=norm,
            topography_options={
                "montage": "biosemi64",
                "contours": int(style["contours"]),
                "extrapolate": str(style["extrapolate"]),
                "sphere": style.get("sphere"),
                "marker_fill": str(style["marker_fill"]),
                "marker_outline": str(style["marker_outline"]),
                "marker_edge_width": float(style["marker_edge_width"]),
                "marker_size": float(style["marker_size"]),
                "contour_linestyle": "solid",
                "clip_at_head_outline": True,
                "title_fontsize": 7.4 * font_scale,
            },
            guide_options=style["guides"],
        )
        colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cbar_axis)
        colorbar.set_label(
            item["statistic_name"], fontsize=7.0 * font_scale, labelpad=2.0 * font_scale
        )
        colorbar.ax.tick_params(labelsize=6.0 * font_scale, length=2.0 * font_scale)
        trace_axis.text(-0.12, 1.02, panel, transform=trace_axis.transAxes, fontsize=13.0 * font_scale, fontweight="bold", va="bottom")
        if row == 0:
            topo_axes[1].text(0.5, 1.34, item["column_label"], transform=topo_axes[1].transAxes, ha="center", va="bottom", fontsize=12.0 * font_scale, fontweight="bold")
        if col == 0:
            trace_axis.text(-0.28, 0.5, item["row_label"], transform=trace_axis.transAxes, rotation=90, ha="center", va="center", fontsize=11.0 * font_scale, fontweight="bold")
        diagnostics[panel] = {
            **{key: value for key, value in panel_record.items() if key != "topography_images"},
            "target": item["target"],
            "signal": item["signal"],
            "statistic_name": item["statistic_name"],
            "source_corrected_nodes": int(item["significant"].sum()),
            "statistic_sha256": _array_sha256(item["statistic"]),
            "mask_sha256": _array_sha256(item["significant"]),
        }
        plotted[f"{panel}_statistic"] = item["statistic"]
        plotted[f"{panel}_significant"] = item["significant"].astype(np.uint8)
        plotted[f"{panel}_topography_indices"] = np.asarray(indices, dtype=np.int64)

    legend = [
        Line2D([0], [0], color="#000000", lw=0.8, alpha=0.35, label="All channel-wise statistics"),
        Line2D([0], [0], color="#4B5563", lw=2.2, alpha=1.0, label="Corrected p ≤ .05"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#6B7280", markeredgecolor="#D1D5DB", label="Corrected electrode at map time"),
    ]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.53, 0.01), ncol=3, frameon=False, fontsize=8.0 * font_scale)

    png = output / f"{stem}.png"
    svg = output / f"{stem}.svg"
    pdf = output / f"{stem}.pdf"
    fig.savefig(png, dpi=int(config["plot"]["dpi"]), facecolor="white", bbox_inches="tight")
    fig.savefig(svg, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf, facecolor="white", bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    np.savez_compressed(output / "plotted_arrays.npz", **plotted)

    caption = (
        "**Supplementary Figure S4. Complete primary-model results.** Each panel shows all 64 channel-wise saved observed statistics over the complete pre-onset domain, with faint complete traces and thick opaque sections at nodes surviving the final joint correction (corrected p ≤ .05); isolated corrected nodes are retained as opaque markers. Rows show the primary log-duration t test (A–C), signed-latency t test (D–F), and joint four-contrast upcoming self-speech-act category F test (G–I); columns show TRF-adjusted voltage, log-alpha power, and log-beta power. Scalp maps show the same observed statistics at the fixed display times inherited from Figures 6 (t panels: −1.0, −0.5, and −0.1 s, mapped to native samples −1.0, −0.5, and −0.09375 s) and 5 (F panels: −750, −100, and 0 ms, mapped to native samples −0.75, −0.09375, and −0.015625 s). Corrected scalp electrodes are marked in grey. The self-speech-act result is a joint four-contrast category test (SPP, MISC/other, Mixed, and Unknown/unresolved relative to FPP) and does not establish significance of any individual contrast. All panels are descriptive renderings of the frozen observed t/F arrays and final corrected masks; no statistic or voltage-unit conversion was applied."
    )
    (output / "CAPTION.md").write_text(caption + "\n", encoding="utf-8")
    (output / "PLOTTING_CONFIG.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    config_path = config_path.resolve()
    config_argument = config_path.relative_to(ROOT) if config_path.is_relative_to(ROOT) else config_path
    command = (
        "MNE_DONTWRITE_HOME=true MPLCONFIGDIR=/tmp/mpl-s4 PYTHONPATH=src python "
        "-m turntaking.revision.supplementary_figure_s4_primary_joint_grid "
        f"--config {shlex.quote(str(config_argument))}"
    )
    (output / "REPRODUCE.md").write_text(f"```bash\n{command}\n```\n", encoding="utf-8")

    verification = {
        "status": "rendered_pending_visual_inspection",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_package_verified": True,
        "primary_four_contrast_speech_act_verified": True,
        "source_order": list("ABCDEFGHI"),
        "corrected_node_counts": {panel: int(panels[panel]["significant"].sum()) for panel in "ABCDEFGHI"},
        "expected_corrected_node_counts": {panel: int(panels[panel]["expected_nodes"]) for panel in "ABCDEFGHI"},
        "all_source_arrays_equal_saved_plot_arrays": True,
        "all_masks_equal_saved_plot_masks": True,
        "channel_order_exact_all_panels": True,
        "native_time_alignment_exact_all_panels": True,
        "statistic_unit_conversion_applied": False,
        "smoothing_applied": False,
        "gap_bridging_applied": False,
        "hidden_nonsignificant_panels": False,
        "isolated_beta_speech_act_node_preserved": int(panels["I"]["significant"].sum()) == 1 and int(diagnostics["I"]["trace"]["isolated_significant_nodes"]) == 1,
        "shared_renderer": "turntaking.revision.figure6_duration_association_alternatives.draw_joint_statistic_axes",
        "style_sources": [source_record["paths"]["figure5_config"], source_record["paths"]["figure6_config"]],
        "approved_main_figure_output_regression": {
            row["key"]: {
                "path": row["path"],
                "sha256": row["sha256"],
                "unchanged": True,
            }
            for row in source_record["inputs"]
            if row["key"].startswith(("figure5_reference_", "figure6_reference_"))
        },
        "t_shared_limit": t_limit,
        "f_shared_limit": f_limit,
        "panels": diagnostics,
        "exports": {kind: {"path": str(path), "sha256": _sha256(path)} for kind, path in {"png": png, "svg": svg, "pdf": pdf}.items()},
        "visual_inspection": {"status": "pending"},
    }
    _write_json(output / "verification.json", verification)
    provenance_out = {
        "role": config["role"],
        "configuration": str(config_path),
        "configuration_sha256": _sha256(config_path),
        "authoritative_source_root": str(_resolve(str(config["paths"]["source_root"]), config_path)),
        "inputs": source_record["inputs"],
        "source_analysis_signature": source_record["frozen"]["signature"],
        "source_event_order_sha256": source_record["frozen"]["event_order_sha256"],
        "rendering_only": True,
        "preserved_previous_heatmap_root": config["paths"].get("preserved_previous_heatmap_root"),
        "command": command,
    }
    _write_json(output / "provenance.json", provenance_out)
    if str(config.get("status")) == "official_latest":
        official = dict(config["official"])
        official.update(
            {
                "status": "official_latest",
                "versioned_output_root": str(config["paths"]["output_root"]),
                "approved_export_sha256": {
                    "png": _sha256(png),
                    "svg": _sha256(svg),
                    "pdf": _sha256(pdf),
                },
            }
        )
        _write_json(output / "OFFICIAL_FIGURE.json", official)
    return verification


def verify_saved(config_path: Path) -> dict[str, Any]:
    config = _load_config(config_path)
    panels, channels, times, _ = load_verified_maps(config, config_path)
    output = _resolve(str(config["paths"]["output_root"]), config_path)
    archive_path = output / "plotted_arrays.npz"
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    with np.load(archive_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["channels"].astype(str), channels) or not np.array_equal(archive["times_s"], times):
            raise ValueError("Saved plot axes do not equal authoritative axes")
        for panel in "ABCDEFGHI":
            if not np.array_equal(archive[f"{panel}_statistic"], panels[panel]["statistic"]):
                raise ValueError(f"Saved statistic differs for panel {panel}")
            if not np.array_equal(archive[f"{panel}_significant"].astype(bool), panels[panel]["significant"]):
                raise ValueError(f"Saved corrected mask differs for panel {panel}")
    record_path = output / "verification.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    for key in ("png", "svg", "pdf"):
        path = Path(record["exports"][key]["path"])
        if not path.is_file() or _sha256(path) != record["exports"][key]["sha256"]:
            raise ValueError(f"Saved {key} export failed hash verification")
    if str(config.get("status")) == "official_latest":
        official_path = output / "OFFICIAL_FIGURE.json"
        official = json.loads(official_path.read_text(encoding="utf-8"))
        if official.get("status") != "official_latest" or official.get("figure_number") != "S4":
            raise ValueError("Official S4 marker is missing or invalid")
        for key in ("png", "svg", "pdf"):
            if official["approved_export_sha256"][key] != record["exports"][key]["sha256"]:
                raise ValueError(f"Official S4 {key} hash differs from verified export")
    record["saved_output_verification"] = {"status": "passed", "verified_at_utc": datetime.now(UTC).isoformat()}
    _write_json(record_path, record)
    return record


def finalize_visual(config_path: Path) -> dict[str, Any]:
    config = _load_config(config_path)
    output = _resolve(str(config["paths"]["output_root"]), config_path)
    path = output / "verification.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("saved_output_verification", {}).get("status") != "passed":
        raise ValueError("Run saved-output verification before final visual approval")
    record["status"] = "complete"
    record["visual_inspection"] = {
        "status": "passed",
        "inspected_at_utc": datetime.now(UTC).isoformat(),
        "checks": [
            "all nine joint plots are legible and unclipped",
            "row and column labels and panel letters do not overlap",
            "faint nonsignificant traces remain visible",
            "corrected overlays and isolated panel-I node are visible",
            "topography contours, markers, guides, and colourbars are legible",
        ],
    }
    _write_json(path, record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verify-saved-output", action="store_true")
    parser.add_argument("--finalize-visual-inspection", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    if args.verify_saved_output:
        verify_saved(config_path)
    elif args.finalize_visual_inspection:
        finalize_visual(config_path)
    else:
        render(config_path)


if __name__ == "__main__":
    main()
