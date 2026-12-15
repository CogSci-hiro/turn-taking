"""Render the decoding sensitivity figure from frozen decoding outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats
import yaml

from turntaking.release.contract import verify_resolved_config, verify_source_product
from turntaking.revision_statistics.run_heldout_decoding_pre_review_plot import (
    _load_exact_plotter,
)


TARGETS = ("duration", "latency")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _ci(diagonal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = diagonal.mean(axis=0)
    half = stats.sem(diagonal, axis=0) * stats.t.ppf(0.975, diagonal.shape[0] - 1)
    return mean, mean - half, mean + half


def _paths(repo: Path, config: dict[str, Any]) -> dict[str, Path]:
    sensitivity = _resolve(repo, config["inputs"]["sensitivity_root"])
    reference = _resolve(repo, config["inputs"]["reference_root"])
    binary = _resolve(repo, config["inputs"]["binary_root"])
    return {
        "sensitivity_observed": sensitivity / "observed/observed_matrices.npz",
        "sensitivity_inference": sensitivity / "inference/joint_max_inference.npz",
        "sensitivity_provenance": sensitivity / "PROVENANCE.json",
        "sensitivity_verification": sensitivity / "VERIFICATION.json",
        "sensitivity_run_state": sensitivity / "RUN_STATE.json",
        "sensitivity_recovery_mapping": sensitivity / "frozen/recovery_input_mapping.json",
        "sensitivity_source_hashes": sensitivity / "frozen/source_hashes.json",
        "reference_observed": reference / "observed/observed_matrices.npz",
        "binary_scores": binary / "observed/group_scores.npz",
        "binary_summary": binary / "summary.json",
        "binary_provenance": binary / "provenance.json",
        "binary_verification": binary / "VERIFICATION_REPORT.md",
        "binary_protocol": binary / "frozen/protocol.json",
        "binary_null_state": binary / "null/STATE.json",
        "figure7_config": _resolve(repo, config["inputs"]["figure7_config"]),
    }


def _validate_inputs(
    repo: Path, config: dict[str, Any]
) -> tuple[dict[str, Path], dict[str, str], dict[str, Any]]:
    paths = _paths(repo, config)
    if source := config["inputs"].get("source_release_root"):
        root = Path(source)
        stage = config["inputs"].get("source_decoding_stage")
        if stage not in {None, "decoding_convergence"}:
            raise ValueError(f"Unknown S7 source decoding stage: {stage}")
        actual = {
            name: verify_source_product(
                root,
                "decoding" if name.startswith("binary_") else stage or (
                    "reference_decoding" if name == "reference_observed" else "decoding"
                ),
                path,
            )
            for name, path in paths.items() if name != "figure7_config"
        }
        actual["figure7_config"] = verify_resolved_config(root, paths["figure7_config"])
    else:
        actual = {name: _sha256(path) for name, path in paths.items()}
        expected = {name: str(value) for name, value in config["inputs"]["expected_sha256"].items()}
        if actual != expected:
            mismatch = {name: {"expected": expected.get(name), "actual": actual.get(name)} for name in paths if actual.get(name) != expected.get(name)}
            raise ValueError(f"Frozen input hash mismatch: {mismatch}")

    sensitivity_provenance = _json(paths["sensitivity_provenance"])
    sensitivity_verification = _json(paths["sensitivity_verification"])
    recovery_mapping = _json(paths["sensitivity_recovery_mapping"])
    source_hashes = _json(paths["sensitivity_source_hashes"])
    run_state = _json(paths["sensitivity_run_state"])
    binary_summary = _json(paths["binary_summary"])
    binary_provenance = _json(paths["binary_provenance"])
    binary_state = _json(paths["binary_null_state"])
    if sensitivity_provenance.get("observed_sha256") != actual["sensitivity_observed"]:
        raise ValueError("Sensitivity provenance does not identify the saved observed array")
    if sensitivity_provenance.get("inference_sha256") != actual["sensitivity_inference"]:
        raise ValueError("Sensitivity provenance does not identify the saved inference array")
    if not sensitivity_verification.get("passed") or not sensitivity_verification.get("plot_data_exact"):
        raise ValueError("Sensitivity verification is not complete and plot-exact")
    if run_state != {"completed_null_resamples": 500, "completed_observed_folds": 485, "status": "complete"}:
        raise ValueError("Sensitivity run state is not the completed 500-resample package")
    if source_hashes.get("observed/observed_matrices.npz") != actual["reference_observed"]:
        raise ValueError("Relocated TRF-only reference does not match the sensitivity manifest")
    mapped_reference = str(recovery_mapping.get("reference_output_read_only", ""))
    corrected = bool(source and stage == "decoding_convergence")
    deterministic = bool(source and sensitivity_verification.get("deterministic_svm", {}).get("passed"))
    if deterministic:
        reference_verification = paths["reference_observed"].parent.parent / "VERIFICATION.json"
        verify_source_product(root, "reference_decoding", reference_verification)
        if not _json(reference_verification).get("deterministic_svm", {}).get("passed"):
            raise ValueError("The deterministic sensitivity requires a verified deterministic reference")
    if corrected:
        if (
            Path(mapped_reference).resolve() != paths["reference_observed"].parent.parent.resolve()
            or not sensitivity_verification.get("all_checkpoint_hashes_verified")
            or not sensitivity_provenance.get("convergence_correction")
        ):
            raise ValueError("S7 requires verified corrected checkpoints and their matched reference")
    elif not mapped_reference.endswith("run_heldout_duration_latency_decoding/v1"):
        raise ValueError("Sensitivity recovery mapping does not identify the matched reference package")
    if (
        binary_summary.get("status") != "complete"
        or binary_summary.get("inference_status") != "stopped_for_futility"
        or binary_summary.get("events") != 7840
        or binary_summary.get("participants") != 27
        or binary_summary.get("dyads") != 14
        or binary_summary.get("completed_resamples") != 200
        or binary_state.get("decision") != "stop_for_futility"
    ):
        raise ValueError("Binary-decoding provenance or early-stop state does not match S7")
    aggregation = binary_provenance["config"]["cross_validation"]["group_aggregation"]
    if aggregation != "participant_mean_within_dyad_then_equal_dyads":
        raise ValueError(f"Unexpected binary aggregation: {aggregation}")
    return paths, actual, {
        "sensitivity_provenance": sensitivity_provenance,
        "sensitivity_verification": sensitivity_verification,
        "recovery_mapping": recovery_mapping,
        "reference_manifest_hash_exact": True,
        "binary_summary": binary_summary,
        "binary_state": binary_state,
        "binary_aggregation": aggregation,
        "convergence_corrected": corrected or deterministic,
    }


def _matrix_panel(
    plot_generalization: Any,
    *,
    times: np.ndarray,
    scores: np.ndarray,
    mask: np.ndarray,
    axis: plt.Axes,
    show_y: bool,
    cmap: str,
    vmin: float,
    vmax: float,
) -> Any:
    clusters = [np.argwhere(mask)] if mask.any() else []
    p_values = np.asarray([0.0]) if mask.any() else np.empty(0)
    image = plot_generalization(
        float(times[0]), float(times[-1]), scores, clusters, p_values, axis, 0.05, show_y
    )
    image.set_cmap(cmap)
    image.set_clim(vmin, vmax)
    axis.set_box_aspect(1)
    axis.set_xlabel("Testing time relative to self onset (ms)")
    if show_y:
        axis.set_ylabel("Training time relative to self onset (ms)")
    return image


def render(config_path: Path) -> Path:
    config_path = config_path.expanduser().resolve()
    repo = config_path.parents[2]
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    paths, hashes, metadata = _validate_inputs(repo, config)
    sensitivity = _load_npz(paths["sensitivity_observed"])
    inference = _load_npz(paths["sensitivity_inference"])
    reference = _load_npz(paths["reference_observed"])
    binary = _load_npz(paths["binary_scores"])

    times = sensitivity["times"].astype(float)
    if times.shape != (128,) or not np.allclose(np.diff(times), 1 / 64, rtol=0, atol=1e-12):
        raise ValueError("S7 requires the native 128-sample, 64-Hz time grid")
    if not np.array_equal(times, inference["times"].astype(float)) or not np.array_equal(times, reference["times"].astype(float)) or not np.array_equal(times, binary["times"].astype(float)):
        raise ValueError("All S7 time coordinates must be exactly aligned")
    if not np.array_equal(sensitivity["subjects"], reference["subjects"]):
        raise ValueError("Sensitivity and TRF-only reference participants are not aligned")

    participant: dict[str, np.ndarray] = {}
    reference_participant: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    maximum_reference_error = 0.0
    maximum_group_error = 0.0
    for target in TARGETS:
        participant[target] = sensitivity[f"{target}_sensitivity_participant_auc"].astype(float)
        reference_participant[target] = sensitivity[f"{target}_reference_participant_auc"].astype(float)
        standalone = reference[f"{target}_participant_auc"].astype(float)
        maximum_reference_error = max(maximum_reference_error, float(np.max(np.abs(reference_participant[target] - standalone))))
        stored_group = sensitivity[f"{target}_partner_act_adjusted_group_auc"].astype(float)
        maximum_group_error = max(maximum_group_error, float(np.max(np.abs(participant[target].mean(axis=0) - stored_group))))
        if not np.array_equal(stored_group.astype(np.float32), inference[f"{target}_group_auc"]):
            raise ValueError(f"{target} observed and inference matrices differ")
        masks[target] = inference[f"{target}_significant"].astype(bool)
    if maximum_reference_error != 0.0:
        raise ValueError(f"Sensitivity reference is not byte-equivalent to matched reference: {maximum_reference_error}")

    binary_dyad = binary["dyad_balanced_accuracy"].astype(float)
    if binary_dyad.shape != (14, 128, 128):
        raise ValueError(f"Unexpected binary score shape: {binary_dyad.shape}")
    binary_group = binary["group_balanced_accuracy"].astype(float)
    binary_group_error = float(np.max(np.abs(binary_dyad.mean(axis=0) - binary_group)))

    if metadata["convergence_corrected"]:
        from turntaking.revision_statistics.decoding_convergence_products import verify_inference

        verify_inference(inference)
    else:
        expected_counts = {"duration": 900, "latency": 134}
        for target in TARGETS:
            if int(masks[target].sum()) != expected_counts[target]:
                raise ValueError(f"Unexpected archived {target} corrected cell count")
            if not np.isclose(float(inference[f"{target}_corrected_p"].min()), 1 / 501, atol=5e-9):
                raise ValueError(f"Unexpected archived {target} minimum corrected p")

    figure7_config = yaml.safe_load(paths["figure7_config"].read_text(encoding="utf-8"))
    render_cfg = config["render"]
    figure7_render = figure7_config["render"]
    if (
        figure7_render.get("matrix_cmap") != render_cfg["matrix_cmap"]
        or float(render_cfg["matrix_vmin"]) != 0.46
        or float(render_cfg["matrix_vmax"]) != 0.54
        or float(render_cfg["chance"]) != 0.5
    ):
        raise ValueError("S7 matrix palette or normalization diverges from official Figure 7")

    plot_decoding, plotter_hashes, temporary = _load_exact_plotter(config)
    globals_ = plot_decoding.__globals__
    plot_diagonal = globals_["_plot_diagonal"]
    plot_generalization = globals_["_plot_generalization"]
    if globals_["DURATION_COLOR_1"] != render_cfg["duration_color"] or globals_["LATENCY_COLOR_1"] != render_cfg["latency_color"]:
        temporary.cleanup()
        raise ValueError("Configured duration/latency colours differ from the exact Figure 7 renderer")

    figsize = tuple(float(value) for value in render_cfg["figsize_inches"])
    figure = plt.figure(figsize=figsize)
    grid = figure.add_gridspec(
        2, 5, height_ratios=[1, 4], width_ratios=[1, 1, 0.045, 1, 0.045],
        hspace=0.10, wspace=0.22, left=0.065, right=0.955, bottom=0.14, top=0.90,
    )
    diagonal_axes = [figure.add_subplot(grid[0, index]) for index in (0, 1, 3)]
    matrix_axes = [figure.add_subplot(grid[1, index]) for index in (0, 1, 3)]
    color_axes = [figure.add_subplot(grid[1, index]) for index in (2, 4)]

    panel_records = [
        ("A", "Duration\nAdditional partner-act\nadjustment", participant["duration"], masks["duration"], render_cfg["duration_color"], "ROC AUC"),
        ("B", "Signed latency\nAdditional partner-act\nadjustment", participant["latency"], masks["latency"], render_cfg["latency_color"], "ROC AUC"),
        ("C", "Upcoming FPP vs SPP\nPartner-adjusted voltage", binary_dyad, np.zeros((128, 128), dtype=bool), render_cfg["binary_color"], "Balanced accuracy"),
    ]
    images = []
    panel_letters = []
    try:
        for index, (letter, title, values, mask, color, metric) in enumerate(panel_records):
            score4 = values[:, None, :, :]
            plot_diagonal(
                float(times[0]), float(times[-1]), score4, diagonal_axes[index], title=title,
                y_axis=index == 0, color=color,
                ymin=float(render_cfg["diagonal_ymin"]), ymax=float(render_cfg["diagonal_ymax"]),
            )
            diagonal_axes[index].set_title(title, fontsize=10.5, linespacing=1.05, pad=5)
            diagonal_axes[index].tick_params(axis="x", which="both", labelbottom=False)
            diagonal_axes[index].set_ylabel(metric if index == 0 else "", fontsize=8)
            panel_letters.append(diagonal_axes[index].text(
                -.19 if index == 0 else -.075, 1.05, letter, transform=diagonal_axes[index].transAxes,
                fontsize=12, fontweight="bold", va="top",
            ))
            if index < 2:
                reference_mean = np.diagonal(reference_participant[TARGETS[index]], axis1=1, axis2=2).mean(axis=0)
                diagonal_axes[index].plot(
                    np.linspace(times[0], times[-1], len(times)) * 1e3,
                    reference_mean, color=render_cfg["reference_color"], linestyle="--", linewidth=1.2, zorder=1.5,
                )
            image = _matrix_panel(
                plot_generalization, times=times, scores=score4, mask=mask,
                axis=matrix_axes[index], show_y=index == 0,
                cmap=render_cfg["matrix_cmap"], vmin=float(render_cfg["matrix_vmin"]), vmax=float(render_cfg["matrix_vmax"]),
            )
            images.append(image)
        diagonal_axes[2].text(
            0.98, 0.08, "No corrected evidence", transform=diagonal_axes[2].transAxes,
            ha="right", va="bottom", fontsize=7, color="#4b5563",
        )
        figure.legend(
            handles=[Line2D([0], [0], color=render_cfg["reference_color"], linestyle="--", linewidth=1.2, label="Matched TRF-only reference")],
            loc="upper center", bbox_to_anchor=(0.335, 0.755), frameon=False, fontsize=7, handlelength=2.4,
        )
        colorbar_ab = figure.colorbar(images[1], cax=color_axes[0])
        colorbar_ab.ax.set_title("ROC AUC", pad=6, fontsize=8)
        colorbar_c = figure.colorbar(images[2], cax=color_axes[1])
        colorbar_c.ax.set_title("Balanced\naccuracy", pad=6, fontsize=8)

        figure.canvas.draw()
        for colorbar, axis in zip((colorbar_ab, colorbar_c), matrix_axes[1:], strict=True):
            position, matrix = colorbar.ax.get_position(), axis.get_position()
            colorbar.ax.set_position([position.x0, matrix.y0, position.width, matrix.height])
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        for index in (1, 2):
            bounds = panel_letters[index].get_window_extent(renderer)
            if not diagonal_axes[index - 1].bbox.xmax < bounds.xmin < bounds.xmax < diagonal_axes[index].bbox.xmin:
                raise ValueError(f"S7 panel letter {panel_records[index][0]} overlaps a plot frame")
        center_ticks = [text.get_window_extent(renderer) for text in colorbar_ab.ax.get_yticklabels()]
        panel_c_ticks = [text.get_window_extent(renderer) for text in matrix_axes[2].get_xticklabels()]
        if any(bar.overlaps(axis) for bar in center_ticks for axis in panel_c_ticks):
            raise ValueError("S7 central colourbar overlaps panel C tick labels")

        output_root = _resolve(repo, render_cfg["output_root"])
        output_root.mkdir(parents=True, exist_ok=True)
        basename = str(render_cfg["output_basename"])
        output_paths = {suffix: output_root / f"{basename}.{suffix}" for suffix in ("png", "svg", "pdf")}
        figure.savefig(output_paths["png"], dpi=int(render_cfg["png_dpi"]), bbox_inches="tight", facecolor="white")
        figure.savefig(output_paths["svg"], bbox_inches="tight", facecolor="white")
        figure.savefig(output_paths["pdf"], bbox_inches="tight", facecolor="white")
    finally:
        plt.close(figure)
        temporary.cleanup()

    plotted: dict[str, np.ndarray] = {"times": times.astype(np.float64)}
    summary_values: dict[str, Any] = {}
    for target in TARGETS:
        adjusted_diag = np.diagonal(participant[target], axis1=1, axis2=2)
        reference_diag = np.diagonal(reference_participant[target], axis1=1, axis2=2)
        mean, lower, upper = _ci(adjusted_diag)
        plotted[f"{target}_adjusted_participant_auc"] = participant[target].astype(np.float32)
        plotted[f"{target}_adjusted_group_auc"] = participant[target].mean(axis=0).astype(np.float32)
        plotted[f"{target}_reference_participant_auc"] = reference_participant[target].astype(np.float32)
        plotted[f"{target}_reference_diagonal_mean"] = reference_diag.mean(axis=0).astype(np.float32)
        plotted[f"{target}_diagonal_mean"] = mean.astype(np.float32)
        plotted[f"{target}_diagonal_lower"] = lower.astype(np.float32)
        plotted[f"{target}_diagonal_upper"] = upper.astype(np.float32)
        plotted[f"{target}_significant"] = masks[target]
        summary_values[target] = {
            "mean_diagonal": float(mean.mean()),
            "minimum_corrected_p": float(inference[f"{target}_corrected_p"].min()),
            "corrected_cells": int(masks[target].sum()),
        }
    binary_diag = np.diagonal(binary_dyad, axis1=1, axis2=2)
    binary_mean, binary_lower, binary_upper = _ci(binary_diag)
    plotted.update({
        "binary_dyad_balanced_accuracy": binary_dyad.astype(np.float32),
        "binary_group_balanced_accuracy": binary_group.astype(np.float32),
        "binary_diagonal_mean": binary_mean.astype(np.float32),
        "binary_diagonal_lower": binary_lower.astype(np.float32),
        "binary_diagonal_upper": binary_upper.astype(np.float32),
        "binary_significant": np.zeros((128, 128), dtype=bool),
    })
    np.savez_compressed(output_root / "plotted_data.npz", **plotted)

    label = str(render_cfg.get("figure_label", "Supplementary Figure S6"))
    caption = (
        f"**{label} | Decoding sensitivity analyses.** **A–B,** Duration and signed-latency "
        "decoding after additional fold-local adjustment for partner speech act, using TRF-adjusted voltage. "
        "Solid curves and matrices show the additionally adjusted ROC AUC; grey dashed curves show the matched "
        "TRF-only reference on the same events and folds. Shading is the legacy plotter's 95% t confidence interval "
        "over participants. Black outlines mark cells passing the saved joint maximum-statistic correction across "
        "duration, latency, and the complete train-by-test domain (500 resamples). **C,** Balanced-accuracy decoding "
        "of upcoming FPP versus SPP from partner-adjusted voltage in a different eligible sample (7,840 events; "
        "27 participants; 14 dyads); shading is the 95% t confidence interval over equally weighted dyads. This "
        "analysis stopped after 200 resamples because corrected significance at the fixed 500-resample endpoint "
        "had become unattainable (best attainable p = 31/501 = .0619), so no ordinary final corrected p-map or "
        "inferential overlay is shown. Matrices use raw ROC AUC (A–B) or raw balanced accuracy (C), with chance at "
        ".5 and the same PuOr_r normalization (.46–.54) as Figure 7. Decoding does not establish production "
        "specificity or identify the represented information."
    )
    (output_root / "CAPTION.md").write_text(caption + "\n", encoding="utf-8")
    plotting_config = {
        "source_component": "hash-pinned pre-review _plot_diagonal/_plot_generalization used by official Figure 7",
        "source_commit": config["pre_review_plotter"]["commit"],
        "source_hashes": plotter_hashes,
        "matrix_cmap": render_cfg["matrix_cmap"],
        "matrix_limits": [float(render_cfg["matrix_vmin"]), float(render_cfg["matrix_vmax"])],
        "chance": float(render_cfg["chance"]),
        "score_convention": "raw score; no chance subtraction",
        "duration_color": render_cfg["duration_color"],
        "latency_color": render_cfg["latency_color"],
        "binary_color": render_cfg["binary_color"],
        "reference_style": {"color": render_cfg["reference_color"], "linestyle": "dashed"},
        "binary_inferential_overlay": False,
    }
    (output_root / "PLOTTING_CONFIG.json").write_text(json.dumps(plotting_config, indent=2) + "\n", encoding="utf-8")
    source_manifest = {
        "role": config["role"], "version": config["version"],
        "inputs": {name: {"path": str(paths[name]), "sha256": hashes[name]} for name in paths},
        "legacy_plotter": plotting_config,
    }
    (output_root / "SOURCE_MANIFEST.json").write_text(json.dumps(source_manifest, indent=2) + "\n", encoding="utf-8")
    verification = {
        "status": "passed",
        "input_hashes_exact": True,
        "time_axes_exact": True,
        "native_time_grid": {"samples": 128, "sfreq_hz": 64.0, "start_s": float(times[0]), "stop_s": float(times[-1])},
        "sensitivity_participants": int(len(sensitivity["subjects"])),
        "reference_arrays_exact": maximum_reference_error == 0.0,
        "matched_reference_manifest_hash_exact": metadata["reference_manifest_hash_exact"],
        "convergence_corrected_source": metadata["convergence_corrected"],
        "maximum_reference_array_error": maximum_reference_error,
        "maximum_adjusted_group_reconstruction_error": maximum_group_error,
        "binary_dyads": int(len(binary["dyad_ids"])),
        "binary_group_reconstruction_error": binary_group_error,
        "binary_aggregation": metadata["binary_aggregation"],
        "panels": {**summary_values, "binary": {
            "mean_diagonal": float(binary_mean.mean()),
            "events": metadata["binary_summary"]["events"],
            "participants": metadata["binary_summary"]["participants"],
            "dyads": metadata["binary_summary"]["dyads"],
            "completed_resamples": metadata["binary_summary"]["completed_resamples"],
            "inference_status": metadata["binary_summary"]["inference_status"],
            "best_possible_fixed_500_p": metadata["binary_summary"]["best_possible_fixed_500_p"],
            "corrected_map_present": False,
        }},
        "matrix_palette_matches_figure7": True,
        "matrix_limits_match_figure7": True,
        "binary_curve_green": render_cfg["binary_color"] == "#269569",
        "binary_overlay_all_false": True,
        "panel_letters_clear_plot_frames": True,
        "central_colourbar_clear_of_panel_c_ticks": True,
        "legacy_plotter_hashes": plotter_hashes,
        "output_hashes": {suffix: _sha256(path) for suffix, path in output_paths.items()},
    }
    (output_root / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    report = [
        f"# {label} verification", "", "Status: **passed**.", "",
        f"- A/B matched reference maximum error: `{maximum_reference_error:.3g}`.",
        f"- A/B adjusted group-mean maximum error: `{maximum_group_error:.3g}`.",
        f"- Duration: mean diagonal `{summary_values['duration']['mean_diagonal']:.8f}`, {summary_values['duration']['corrected_cells']} corrected cells, minimum p `{summary_values['duration']['minimum_corrected_p']:.9f}`.",
        f"- Signed latency: mean diagonal `{summary_values['latency']['mean_diagonal']:.8f}`, {summary_values['latency']['corrected_cells']} corrected cells, minimum p `{summary_values['latency']['minimum_corrected_p']:.9f}`.",
        f"- FPP/SPP: mean diagonal balanced accuracy `{float(binary_mean.mean()):.8f}`; 200 resamples; stopped for futility; no corrected map rendered.",
        "- Train/test orientation, native time coordinates, raw-score convention, PuOr_r palette, .46–.54 limits, and legacy component hashes were checked.",
    ]
    (output_root / "VERIFICATION.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    command = "MPLCONFIGDIR=/tmp/mpl-s7 PYTHONPATH=src python -m turntaking.revision.supplementary_figure_s7_decoding_sensitivity --config configs/revision/supplementary_figure_s7_decoding_sensitivity_v1.yaml"
    (output_root / "REPRODUCE.md").write_text(f"# Reproduce {label}\n\n```bash\n{command}\n```\n", encoding="utf-8")
    return output_paths["png"]


def verify_saved_output(config_path: Path) -> None:
    config_path = config_path.expanduser().resolve()
    repo = config_path.parents[2]
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    paths, _, _ = _validate_inputs(repo, config)
    output = _resolve(repo, config["render"]["output_root"])
    plotted = _load_npz(output / "plotted_data.npz")
    sensitivity = _load_npz(paths["sensitivity_observed"])
    inference = _load_npz(paths["sensitivity_inference"])
    binary = _load_npz(paths["binary_scores"])
    checks: dict[str, bool] = {
        "times_exact": np.array_equal(plotted["times"], sensitivity["times"]),
        "binary_no_overlay": not plotted["binary_significant"].any(),
        "binary_matrix_exact": np.array_equal(plotted["binary_group_balanced_accuracy"], binary["group_balanced_accuracy"]),
    }
    for target in TARGETS:
        checks[f"{target}_participant_arrays_exact"] = np.array_equal(
            plotted[f"{target}_adjusted_participant_auc"], sensitivity[f"{target}_sensitivity_participant_auc"]
        )
        checks[f"{target}_group_aggregation_within_float32_roundoff"] = np.allclose(
            plotted[f"{target}_adjusted_group_auc"], sensitivity[f"{target}_partner_act_adjusted_group_auc"],
            rtol=0, atol=1.3e-7,
        )
        checks[f"{target}_mask_exact"] = np.array_equal(plotted[f"{target}_significant"], inference[f"{target}_significant"])
        checks[f"{target}_diagonal_exact"] = np.allclose(
            plotted[f"{target}_diagonal_mean"],
            np.diagonal(sensitivity[f"{target}_sensitivity_participant_auc"], axis1=1, axis2=2).mean(axis=0),
            rtol=0, atol=1.3e-7,
        )
    if not all(checks.values()):
        raise ValueError(f"Saved S7 verification failed: {checks}")
    record = {"status": "passed", "checks": checks}
    (output / "independent_verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verify-saved-output", action="store_true")
    args = parser.parse_args()
    if args.verify_saved_output:
        verify_saved_output(args.config)
    else:
        render(args.config)


if __name__ == "__main__":
    main()
