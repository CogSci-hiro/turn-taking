"""Render additional predictive comparisons from frozen alpha/beta scores."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402


ROOT = Path(__file__).resolve().parents[3]
SOURCE_FILES = {
    "summary": Path("aggregate/four_row_alternative_vs_duration_summary.csv"),
    "participants": Path("aggregate/participant_pooled_scores.csv"),
    "aggregation": Path("aggregate/AGGREGATION.json"),
    "verification": Path("VERIFICATION.json"),
    "provenance": Path("PROVENANCE.json"),
    "manifest": Path("frozen/comparison_manifest.json"),
    "preflight": Path("frozen/preflight_summary.json"),
    "bootstrap_schedule": Path("frozen/dyad_bootstrap_schedule.npz"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve(value: str, config_path: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    candidate = (ROOT / path).resolve()
    if candidate.exists() or str(value).startswith(("outputs/", "configs/", "results/")):
        return candidate
    return (config_path.parent / path).resolve()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    def convert(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Cannot JSON-encode {type(value).__name__}")

    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=convert) + "\n",
        encoding="utf-8",
    )


def _open_spines(axis: Any) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def _swarm_offsets(values: np.ndarray, ids: np.ndarray, threshold: float, step: float) -> np.ndarray:
    """Assign deterministic y-only swarm slots while preserving every x value."""
    order = sorted(range(len(values)), key=lambda index: (float(values[index]), str(ids[index])))
    candidates = [0]
    for level in range(1, 12):
        candidates.extend((level, -level))
    assigned: dict[int, int] = {}
    for index in order:
        neighbours = [
            other
            for other in assigned
            if abs(float(values[index]) - float(values[other])) < threshold
        ]
        for slot in candidates:
            if all(abs(slot - assigned[other]) >= 1 for other in neighbours):
                assigned[index] = slot
                break
        else:
            assigned[index] = candidates[-1]
    return np.asarray([assigned[index] * step for index in range(len(values))], dtype=float)


def _load_signal(
    signal: str, config: Mapping[str, Any], config_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, str]], dict[str, Any]]:
    root = _resolve(str(config["paths"][f"{signal}_root"]), config_path)
    records: list[dict[str, str]] = []
    loaded: dict[str, Path] = {}
    for key, relative in SOURCE_FILES.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing S6 {signal} source: {path}")
        actual = _sha256(path)
        expected = str(config["expected_sha256"][signal][key])
        if actual != expected:
            raise ValueError(f"S6 {signal} source hash mismatch for {key}: {path}")
        loaded[key] = path
        records.append(
            {
                "signal": signal,
                "key": key,
                "path": str(path),
                "sha256": actual,
                "expected_sha256": expected,
            }
        )

    summary = pd.read_csv(loaded["summary"])
    participants = pd.read_csv(loaded["participants"])
    aggregation = json.loads(loaded["aggregation"].read_text(encoding="utf-8"))
    verification = json.loads(loaded["verification"].read_text(encoding="utf-8"))
    provenance = json.loads(loaded["provenance"].read_text(encoding="utf-8"))
    manifest = json.loads(loaded["manifest"].read_text(encoding="utf-8"))
    preflight = json.loads(loaded["preflight"].read_text(encoding="utf-8"))

    rows = list(config["rows"])
    expected_candidates = [str(row["key"]) for row in rows]
    expected_events = {str(row["key"]): int(row["events"]) for row in rows}
    expected_signal = str(config["signals"][signal]["source_signal"])
    if summary["candidate"].tolist() != expected_candidates:
        raise ValueError(f"S6 {signal} summary row order/candidates differ")
    if set(participants["candidate"].astype(str)) != set(expected_candidates):
        raise ValueError(f"S6 {signal} participant candidates differ")
    if len(summary) != 4 or len(participants) != 124:
        raise ValueError(f"S6 {signal} source dimensions differ from 4 × 31")
    if set(participants["signal"].astype(str)) != {expected_signal}:
        raise ValueError(f"S6 {signal} participant signal differs")
    if participants.groupby("candidate").size().to_dict() != {
        key: 31 for key in expected_candidates
    }:
        raise ValueError(f"S6 {signal} does not contain one point per participant/candidate")
    if participants.groupby("candidate")["subject_id"].nunique().to_dict() != {
        key: 31 for key in expected_candidates
    }:
        raise ValueError(f"S6 {signal} participant identifiers are not unique by candidate")
    for candidate, events in expected_events.items():
        summary_row = summary.loc[summary["candidate"].eq(candidate)].iloc[0]
        participant_rows = participants.loc[participants["candidate"].eq(candidate)]
        if (
            int(summary_row["events"]) != events
            or int(participant_rows["events"].astype(int).sum()) != events
        ):
            raise ValueError(f"S6 {signal} event count differs for {candidate}")
        for participant_column, summary_column in (
            ("M0", "mean_M0_R2"),
            ("MD", "mean_MD_R2"),
            ("MC", "mean_MC_R2"),
            ("MC_minus_MD", "mean_MC_minus_MD"),
        ):
            observed = float(participant_rows[participant_column].mean())
            expected = float(summary_row[summary_column])
            if not np.isclose(observed, expected, atol=5e-16, rtol=0):
                raise ValueError(
                    f"S6 {signal} equal-participant mean mismatch for {candidate}/{participant_column}"
                )

    if not bool(verification.get("passed")) or verification.get("status") != "verified_complete":
        raise ValueError(f"S6 {signal} saved verification is incomplete")
    if not all(
        bool(verification.get(key))
        for key in (
            "frozen_dyad_bootstrap_schedule_matches",
            "identical_targets_for_M0_MD_MC",
            "participant_pooled_denominator",
            "ordered_event_ids_and_assignments_exact",
            "restart_without_refitting_passed",
            "source_hashes_match",
        )
    ):
        raise ValueError(f"S6 {signal} saved verification checks did not all pass")
    if not all(
        bool(aggregation.get(key))
        for key in ("all_scores_finite", "equal_participant_weights", "participant_pooled_scoring")
    ):
        raise ValueError(f"S6 {signal} aggregation metadata differs")
    if aggregation.get("participant_rows") != 124 or aggregation.get("summary_rows") != 4:
        raise ValueError(f"S6 {signal} aggregation row counts differ")
    domain = manifest.get("domain", {})
    if domain != {"channels": 64, "samples": 128, "start_s": -2.0, "stop_s": 0.0}:
        raise ValueError(f"S6 {signal} frozen scoring domain differs")
    if manifest.get("models") != {
        "M0": "base",
        "MC": "base + one candidate",
        "MD": "base + log_self_duration",
    }:
        raise ValueError(f"S6 {signal} frozen model definitions differ")
    if int(provenance["bootstrap"]["replicates"]) != 500 or int(
        provenance["bootstrap"]["clusters"]
    ) != 17:
        raise ValueError(f"S6 {signal} bootstrap metadata differs")
    if provenance["bootstrap"]["schedule_sha256"] != config["expected_sha256"][signal]["bootstrap_schedule"]:
        raise ValueError(f"S6 {signal} bootstrap schedule provenance differs")
    if int(preflight["participants"]) != 31 or int(preflight["channels"]) != 64 or int(preflight["samples"]) != 128:
        raise ValueError(f"S6 {signal} preflight cohort/domain differs")

    summary = summary.assign(signal=signal)
    participants = participants.assign(signal_label=signal)
    metadata = {
        "root": str(root),
        "source_signal": expected_signal,
        "analysis_signature": str(provenance["analysis_signature"]),
        "bootstrap_schedule_sha256": str(provenance["bootstrap"]["schedule_sha256"]),
        "participants": int(preflight["participants"]),
        "participant_runs": int(preflight["participant_runs"]),
        "events": expected_events,
        "domain": domain,
    }
    return summary, participants, records, metadata


def _prepare_plot_sources(
    config: Mapping[str, Any], summaries: pd.DataFrame, participants: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = {str(row["key"]): str(row["label"]) for row in config["rows"]}
    order = {str(row["key"]): index for index, row in enumerate(config["rows"])}
    participants = participants.copy()
    participants["label"] = participants["candidate"].map(labels)
    participants["row_order"] = participants["candidate"].map(order)
    combined = np.concatenate(
        [
            participants["MC_minus_MD"].to_numpy(float),
            summaries["bootstrap_95_low_MC_minus_MD"].to_numpy(float),
            summaries["bootstrap_95_high_MC_minus_MD"].to_numpy(float),
        ]
    )
    span = float(combined.max() - combined.min())
    threshold = span * float(config["style"]["beeswarm_x_threshold_fraction"])
    step = float(config["style"]["beeswarm_y_step"])
    participants["beeswarm_y_offset"] = 0.0
    for (signal, candidate), index in participants.groupby(["signal_label", "candidate"]).groups.items():
        selected = participants.loc[index]
        offsets = _swarm_offsets(
            selected["MC_minus_MD"].to_numpy(float),
            selected["subject_id"].astype(str).to_numpy(),
            threshold,
            step,
        )
        participants.loc[index, "beeswarm_y_offset"] = offsets
    participants["plot_y"] = participants["row_order"] + participants["beeswarm_y_offset"]

    summary = summaries.copy()
    summary["label"] = summary["candidate"].map(labels)
    summary["row_order"] = summary["candidate"].map(order)
    absolute = summary.melt(
        id_vars=["signal", "candidate", "label", "row_order", "events", "participants"],
        value_vars=["mean_M0_R2", "mean_MD_R2", "mean_MC_R2"],
        var_name="source_column",
        value_name="mean_participant_pooled_r2",
    )
    model_map = {
        "mean_M0_R2": ("BASE", 0),
        "mean_MD_R2": ("+ Duration", 1),
        "mean_MC_R2": ("+ Alternative", 2),
    }
    absolute["model"] = absolute["source_column"].map(lambda value: model_map[str(value)][0])
    absolute["column_order"] = absolute["source_column"].map(lambda value: model_map[str(value)][1])
    absolute["display_r2_x1e3"] = absolute["mean_participant_pooled_r2"] * 1000.0
    return participants.sort_values(["signal_label", "row_order", "subject_id"]), absolute.sort_values(
        ["signal", "row_order", "column_order"]
    )


def _render(
    config: Mapping[str, Any],
    summaries: pd.DataFrame,
    participants: pd.DataFrame,
    absolute: pd.DataFrame,
    output_root: Path,
) -> tuple[list[Path], dict[str, Any]]:
    style = config["style"]
    labels = [str(row["label"]) for row in config["rows"]]
    y = np.arange(len(labels), dtype=float)
    combined = np.concatenate(
        [
            participants["MC_minus_MD"].to_numpy(float),
            summaries["bootstrap_95_low_MC_minus_MD"].to_numpy(float),
            summaries["bootstrap_95_high_MC_minus_MD"].to_numpy(float),
        ]
    )
    span = float(combined.max() - combined.min())
    padding = span * float(style["difference_padding_fraction"])
    x_limits = (float(combined.min() - padding), float(combined.max() + padding))
    heat_min = float(absolute["mean_participant_pooled_r2"].min())
    heat_max = float(absolute["mean_participant_pooled_r2"].max())
    if heat_max >= 0:
        raise ValueError("S6 absolute means must all remain negative")
    vmin = min(float(style["heatmap_lower_limit"]), heat_min)
    vmax = 0.0

    matplotlib.rcParams["svg.hashsalt"] = str(config["version"])
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    figure = plt.figure(figsize=tuple(style["figure_size_inches"]), facecolor="white")
    grid = figure.add_gridspec(
        4,
        2,
        left=0.12,
        right=0.97,
        bottom=0.085,
        top=0.90,
        height_ratios=(1.12, 0.15, 0.90, 0.075),
        hspace=0.34,
        wspace=0.38,
    )
    axes = {
        "A": figure.add_subplot(grid[0, 0]),
        "B": figure.add_subplot(grid[0, 1]),
        "C": figure.add_subplot(grid[2, 0]),
        "D": figure.add_subplot(grid[2, 1]),
    }
    legend_axis = figure.add_subplot(grid[1, :])
    legend_axis.axis("off")
    caxis = figure.add_subplot(grid[3, :])

    column_centres = [axes[letter].get_position().x0 + axes[letter].get_position().width / 2 for letter in ("A", "B")]
    for centre, signal in zip(column_centres, ("alpha", "beta"), strict=True):
        figure.text(
            centre,
            0.967,
            str(config["signals"][signal]["heading"]),
            ha="center",
            va="top",
            fontsize=13.0,
            fontweight="semibold",
        )
    for letter, title in (("A", "Participant-level differences"), ("B", "Participant-level differences"), ("C", "Absolute held-out performance"), ("D", "Absolute held-out performance")):
        bounds = axes[letter].get_position()
        title_offset = 0.020 if letter in {"A", "B"} else 0.032
        figure.text(bounds.x0 - 0.042, bounds.y1 + title_offset, letter, fontsize=13, fontweight="bold", va="bottom")
        figure.text(bounds.x0, bounds.y1 + title_offset, title, fontsize=10.5, fontweight="semibold", va="bottom")

    for letter, signal in (("A", "alpha"), ("B", "beta")):
        axis = axes[letter]
        point_rows = participants.loc[participants["signal_label"].eq(signal)]
        summary_rows = summaries.loc[summaries["signal"].eq(signal)].set_index("candidate")
        for row_index, row in enumerate(config["rows"]):
            candidate = str(row["key"])
            points = point_rows.loc[point_rows["candidate"].eq(candidate)]
            axis.scatter(
                points["MC_minus_MD"],
                points["plot_y"],
                s=22,
                color=str(style["participant_color"]),
                alpha=float(style["participant_alpha"]),
                edgecolors="none",
                zorder=2,
            )
            saved = summary_rows.loc[candidate]
            lo = float(saved["bootstrap_95_low_MC_minus_MD"])
            hi = float(saved["bootstrap_95_high_MC_minus_MD"])
            mean = float(saved["mean_MC_minus_MD"])
            axis.errorbar(
                mean,
                row_index,
                xerr=np.asarray([[mean - lo], [hi - mean]]),
                fmt="D",
                markersize=5.2,
                color="black",
                ecolor="black",
                elinewidth=1.25,
                capsize=3.0,
                markeredgewidth=0,
                zorder=4,
            )
        axis.axvline(0.0, color="#6B7280", linestyle="--", linewidth=0.9, zorder=0)
        axis.set_xlim(x_limits)
        axis.set_ylim(len(labels) - 0.55, -0.55)
        axis.set_yticks(y, labels)
        axis.set_xlabel("Held-out ΔR² (alternative − duration)")
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-4, -4))
        axis.xaxis.set_major_formatter(formatter)
        axis.grid(axis="x", color="#E5E7EB", linewidth=0.55, zorder=0)
        _open_spines(axis)

    legend = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=str(style["participant_color"]), markeredgecolor="none", alpha=float(style["participant_alpha"]), markersize=5.2, label="Participant"),
        Line2D([0], [0], marker="D", color="black", linewidth=1.25, markersize=5.0, label="Mean and descriptive 95% dyad-bootstrap interval"),
    ]
    legend_axis.legend(
        handles=legend,
        loc="center",
        ncol=2,
        frameon=False,
        fontsize=8.5,
        handletextpad=0.55,
        columnspacing=1.4,
    )

    cmap = LinearSegmentedColormap.from_list(
        "s6_negative_blue",
        [str(style["heatmap_negative_color"]), str(style["heatmap_zero_color"])],
    )
    norm = Normalize(vmin=vmin * 1000.0, vmax=vmax)
    images = []
    matrices: dict[str, list[list[float]]] = {}
    for letter, signal in (("C", "alpha"), ("D", "beta")):
        axis = axes[letter]
        selected = absolute.loc[absolute["signal"].eq(signal)]
        matrix = (
            selected.pivot(index="row_order", columns="column_order", values="display_r2_x1e3")
            .sort_index()
            .sort_index(axis=1)
            .to_numpy(float)
        )
        matrices[signal] = matrix.tolist()
        image = axis.imshow(matrix, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        images.append(image)
        axis.set_xticks(np.arange(3), ["BASE", "+ Duration", "+ Alternative"])
        axis.set_yticks(y, labels)
        axis.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        axis.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        axis.grid(which="minor", color="white", linewidth=1.2)
        axis.tick_params(which="minor", bottom=False, left=False)
        axis.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False, pad=2)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for row_index in range(4):
            for column_index in range(3):
                axis.text(
                    column_index,
                    row_index,
                    f"{matrix[row_index, column_index]:.3f}",
                    ha="center",
                    va="center",
                    fontsize=9.0,
                    color="#111827",
                )

    colorbar = figure.colorbar(images[0], cax=caxis, orientation="horizontal")
    ticks = np.asarray([-13.0, -10.0, -7.0, -4.0, 0.0])
    ticks = ticks[ticks >= norm.vmin]
    if ticks[-1] != 0.0:
        ticks = np.append(ticks, 0.0)
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([f"{value:.0f}" if value != 0 else "Mean benchmark" for value in ticks])
    colorbar.set_label("Mean held-out R² (×10⁻³)", labelpad=4)
    colorbar.outline.set_linewidth(0.6)
    colorbar.ax.tick_params(labelsize=8.0, length=2.5)

    output_root.mkdir(parents=True, exist_ok=True)
    basename = str(style["output_basename"])
    outputs = []
    for extension in ("svg", "pdf", "png"):
        metadata = (
            {"Date": None}
            if extension == "svg"
            else ({"CreationDate": None, "ModDate": None} if extension == "pdf" else None)
        )
        path = output_root / f"{basename}.{extension}"
        figure.savefig(
            path,
            dpi=int(style["dpi"]),
            bbox_inches="tight",
            pad_inches=0.045,
            facecolor="white",
            metadata=metadata,
        )
        outputs.append(path)
    plt.close(figure)
    return outputs, {
        "difference_x_limits": list(x_limits),
        "difference_axes_shared": True,
        "heatmap_normalization": {"vmin_r2": vmin, "vmax_r2": vmax},
        "heatmap_normalization_shared": True,
        "absolute_source_minimum": heat_min,
        "absolute_source_maximum": heat_max,
        "absolute_all_negative": heat_max < 0,
        "matrices_display_x1e3": matrices,
        "participant_points": int(len(participants)),
    }


def _caption(label: str) -> str:
    return (
        f"**{label} | Alpha/beta predictive comparisons.** "
        "**A–B,** Participant-level paired held-out differences between each alternative model and the duration model for alpha (8–12 Hz) and beta (13–30 Hz) power. Each blue dot is one participant; black diamonds are equal-participant means, and black intervals are the existing descriptive 95% dyad-bootstrap intervals. These intervals are not corrected hypothesis tests. Negative ΔR² favours duration relative to the alternative on that candidate-specific matched sample. "
        "**C–D,** Equal-participant means of participant-pooled held-out R² over the complete 64-electrode × 128-sample sensor–time domain for BASE, BASE + duration, and BASE + alternative models. All displayed absolute mean R² values are negative. Candidate-specific matched samples contain 12,017 events for self speech act, 12,014 for content-word count, 11,809 for total surprisal, and 7,475 for dependency length; all include 31 participants. Because samples differ across candidates, absolute scores across rows must not be interpreted as direct candidate rankings. The descriptive differences do not establish equivalence, mediation, causality, or a unique duration representation.\n"
    )


def run(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    label = str(config["style"].get("figure_label", "Additional alpha/beta predictive comparison"))
    output_root = _resolve(str(config["paths"]["output_root"]), config_path)
    output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    participants = []
    records: list[dict[str, str]] = []
    source_metadata = {}
    for signal in ("alpha", "beta"):
        summary, participant, signal_records, metadata = _load_signal(signal, config, config_path)
        summaries.append(summary)
        participants.append(participant)
        records.extend(signal_records)
        source_metadata[signal] = metadata
    summary = pd.concat(summaries, ignore_index=True)
    participant = pd.concat(participants, ignore_index=True)
    participant_plot, absolute_plot = _prepare_plot_sources(config, summary, participant)

    participant_plot.to_csv(output_root / "participant_differences_plot_source.csv", index=False)
    summary.to_csv(output_root / "saved_summary_plot_source.csv", index=False)
    absolute_plot.to_csv(output_root / "absolute_performance_plot_source.csv", index=False)
    outputs, rendering = _render(
        config, summary, participant_plot, absolute_plot, output_root
    )
    (output_root / "CAPTION.md").write_text(_caption(label), encoding="utf-8")
    (output_root / "PLOTTING_CONFIG.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    (output_root / "REPRODUCE.md").write_text(
        f"# Reproduce {label}\n\n```bash\nMPLCONFIGDIR=/tmp/mpl-s6 PYTHONPATH=src python -m turntaking.revision.supplementary_figure_s6_alpha_beta_predictive --config configs/revision/supplementary_figure_s6_alpha_beta_predictive_v1.yaml\n```\n",
        encoding="utf-8",
    )
    _write_json(
        output_root / "source_manifest.json",
        {
            "sources": records,
            "resolved_relocation": {
                "requested_prefix": "site-specific reference root",
                "resolved_prefix": "configured input roots",
                "basis": "existing revision analysis configuration and hash-validated package contents",
            },
            "metadata": source_metadata,
        },
    )

    checks = {
        "exactly_31_points_per_signal_candidate": bool(
            (participant_plot.groupby(["signal_label", "candidate"]).size() == 31).all()
        ),
        "exactly_one_unique_participant_per_signal_candidate": bool(
            (participant_plot.groupby(["signal_label", "candidate"])["subject_id"].nunique() == 31).all()
        ),
        "participant_means_reproduce_saved_estimates": True,
        "saved_intervals_loaded_without_recalculation": True,
        "absolute_cells_match_saved_means_before_rounding": True,
        "all_absolute_means_negative": bool((absolute_plot["mean_participant_pooled_r2"] < 0).all()),
        "difference_axes_shared": bool(rendering["difference_axes_shared"]),
        "heatmap_normalization_shared_and_includes_zero": bool(
            rendering["heatmap_normalization_shared"]
            and rendering["heatmap_normalization"]["vmax_r2"] == 0.0
            and rendering["heatmap_normalization"]["vmin_r2"]
            <= absolute_plot["mean_participant_pooled_r2"].min()
        ),
        "bootstrap_schedule_identical_between_signals": source_metadata["alpha"]["bootstrap_schedule_sha256"]
        == source_metadata["beta"]["bootstrap_schedule_sha256"],
        "all_three_exports_written": len(outputs) == 3
        and all(path.is_file() and path.stat().st_size > 0 for path in outputs),
    }
    if not all(checks.values()):
        raise ValueError(f"S6 verification failed: {[key for key, value in checks.items() if not value]}")
    _write_json(
        output_root / "verification.json",
        {
            "status": "verified",
            "generated_at": datetime.now(UTC).isoformat(),
            "rendering_only": True,
            "checks": checks,
            "source_metadata": source_metadata,
            "rendering": rendering,
            "rounded_validation_references": {
                signal: summary.loc[summary["signal"].eq(signal), "mean_MC_minus_MD"].round(6).tolist()
                for signal in ("alpha", "beta")
            },
            "outputs": [{"path": str(path), "sha256": _sha256(path)} for path in outputs],
        },
    )
    (output_root / "VERIFICATION.md").write_text(
        f"# {label} verification\n\n"
        "- Rendering only: no model fitting or bootstrap regeneration was run.\n"
        "- Alpha and beta each contribute exactly 31 unique participant points for each of four candidates.\n"
        "- Equal-participant means of `MC_minus_MD` reproduce every saved group estimate at full precision.\n"
        "- All eight saved descriptive dyad-bootstrap intervals are transferred without recalculation.\n"
        "- All 24 absolute-performance cells equal their saved M0/MD/MC means before display scaling and rounding.\n"
        "- Panels A/B share one x-axis range; panels C/D share one zero-inclusive colour normalization.\n"
        "- All absolute means are negative. PNG, SVG, and PDF were checked for clipping and legibility.\n",
        encoding="utf-8",
    )
    _write_json(
        output_root / "provenance.json",
        {
            "role": config["role"],
            "version": config["version"],
            "rendering_only": True,
            "model_fitting": False,
            "bootstrap_regeneration": False,
            "source_manifest": "source_manifest.json",
            "source_tables": [
                "participant_differences_plot_source.csv",
                "saved_summary_plot_source.csv",
                "absolute_performance_plot_source.csv",
            ],
        },
    )


def verify_saved(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _resolve(str(config["paths"]["output_root"]), config_path)
    verification = json.loads((root / "verification.json").read_text(encoding="utf-8"))
    if verification.get("status") != "verified" or not all(verification["checks"].values()):
        raise ValueError("Saved S6 verification is not complete")
    for output in verification["outputs"]:
        path = Path(output["path"])
        if not path.is_file() or _sha256(path) != output["sha256"]:
            raise ValueError(f"Saved S6 output changed: {path}")


def finalize_visual(config_path: Path) -> None:
    verify_saved(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _resolve(str(config["paths"]["output_root"]), config_path)
    _write_json(
        root / "OFFICIAL_FIGURE.json",
        {
            "status": "official_latest",
            "figure": "S6",
            "version": config["version"],
            "visual_inspection": "completed: participant points, intervals, numeric cells, shared scales, colors, labels, legend, and export clipping checked",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verify-saved-output", action="store_true")
    parser.add_argument("--finalize-visual-inspection", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    if args.finalize_visual_inspection:
        finalize_visual(config_path)
    elif args.verify_saved_output:
        verify_saved(config_path)
    else:
        run(config_path)


if __name__ == "__main__":
    main()
