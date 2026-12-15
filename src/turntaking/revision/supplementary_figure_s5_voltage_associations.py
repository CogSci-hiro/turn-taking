"""Render revised Supplementary Figure S5 from frozen saved results only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba-s5")

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402

from turntaking.release.contract import verify_resolved_config, verify_source_product
from turntaking.revision.figure5_self_speech_act_voltage_followup import (  # noqa: E402
    load_verified_bundle,
)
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
    digest.update(json.dumps(array.shape).encode())
    digest.update(array.view(np.uint8))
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


def _load_sources(config: Mapping[str, Any], config_path: Path):
    source_keys = (
        "figure5_config",
        "predictive_summary",
        "predictive_verification",
        "predictive_protocol",
        "matched_results",
        "matched_verification",
        "matched_provenance",
    )
    paths = {key: _resolve(str(config["paths"][key]), config_path) for key in source_keys}
    records = []
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing Supplementary Figure S5 source: {path}")
        if source := config["paths"].get("source_release_root"):
            root = Path(source)
            if key == "figure5_config":
                actual = expected = verify_resolved_config(root, path)
            else:
                stage = "speech_act_followup" if key.startswith("predictive_") else "statistics"
                actual = expected = verify_source_product(root, stage, path)
        else:
            actual = _sha256(path)
            expected = config["expected_sha256"].get(key)
            if expected is not None and actual != expected:
                raise ValueError(f"Source hash mismatch for {key}: {path}")
        records.append({"key": key, "path": str(path), "sha256": actual, "expected_sha256": expected})

    figure5_config = yaml.safe_load(paths["figure5_config"].read_text(encoding="utf-8"))
    bundle, part_a_verification = load_verified_bundle(figure5_config, paths["figure5_config"])
    matched = pd.read_csv(paths["matched_results"])
    predictive = pd.read_csv(paths["predictive_summary"])
    matched_verification = json.loads(paths["matched_verification"].read_text(encoding="utf-8"))
    predictive_verification = json.loads(paths["predictive_verification"].read_text(encoding="utf-8"))
    predictive_protocol = json.loads(paths["predictive_protocol"].read_text(encoding="utf-8"))

    rows = list(config["rows"])
    keys = [str(row["key"]) for row in rows]
    labels = [str(row["label"]) for row in rows]
    expected_tests = {"candidate_coefficient", "self_SPP_and_MISC_other_vs_FPP"}
    if set(matched["test"].astype(str)) != expected_tests or len(matched) != 12:
        raise ValueError("Matched result table is not the frozen 6 x 2 planned-test table")
    if set(matched["alternative"].astype(str)) != set(keys):
        raise ValueError("Matched result alternatives differ from the six plotted rows")
    if set(predictive["candidate"].astype(str)) != set(keys) or len(predictive) != 6:
        raise ValueError("Predictive summary differs from the six plotted rows")
    if not bool(predictive_verification.get("passed")):
        raise ValueError("Predictive aggregate verification did not pass")
    if not bool(matched_verification.get("all_500_resamples")):
        raise ValueError("Matched association package is not complete at 500 resamples")
    if int(predictive_protocol["bootstrap_resamples"]) != 2000:
        raise ValueError("Predictive intervals are not the frozen 2,000-resample bootstrap")

    b_rows = []
    c_rows = []
    for row, label in zip(rows, labels, strict=True):
        key = str(row["key"])
        candidate = matched.loc[
            matched["alternative"].eq(key) & matched["test"].eq("candidate_coefficient")
        ]
        self_act = matched.loc[
            matched["alternative"].eq(key)
            & matched["test"].eq("self_SPP_and_MISC_other_vs_FPP")
        ]
        predictive_row = predictive.loc[predictive["candidate"].eq(key)]
        if len(candidate) != 1 or len(self_act) != 1 or len(predictive_row) != 1:
            raise ValueError(f"Source row is not unique for {key}")
        candidate = candidate.iloc[0]
        self_act = self_act.iloc[0]
        prediction = predictive_row.iloc[0]
        event_counts = {
            int(candidate["events"]),
            int(self_act["events"]),
            int(prediction["events"]),
        }
        if len(event_counts) != 1:
            raise ValueError(f"Matched event count mismatch for {key}")
        b_rows.extend(
            [
                {
                    "candidate": key,
                    "label": label,
                    "series": "Alternative",
                    "minimum_final_corrected_p": float(candidate["minimum_final_bonferroni_12_p"]),
                    "events": int(candidate["events"]),
                    "field_corrected_p": float(candidate["minimum_field_corrected_p"]),
                },
                {
                    "candidate": key,
                    "label": label,
                    "series": "Self act",
                    "minimum_final_corrected_p": float(self_act["minimum_final_bonferroni_12_p"]),
                    "events": int(self_act["events"]),
                    "field_corrected_p": float(self_act["minimum_field_corrected_p"]),
                },
            ]
        )
        c_rows.extend(
            [
                {
                    "candidate": key,
                    "label": label,
                    "series": "Alternative",
                    "estimate_delta_r2": float(prediction["mean_MX_minus_M0"]),
                    "bootstrap_95_low": float(prediction["bootstrap_95_low_MX_minus_M0"]),
                    "bootstrap_95_high": float(prediction["bootstrap_95_high_MX_minus_M0"]),
                    "events": int(prediction["events"]),
                    "participants": int(prediction["participants"]),
                },
                {
                    "candidate": key,
                    "label": label,
                    "series": "Self act",
                    "estimate_delta_r2": float(prediction["mean_MA_minus_M0"]),
                    "bootstrap_95_low": float(prediction["bootstrap_95_low_MA_minus_M0"]),
                    "bootstrap_95_high": float(prediction["bootstrap_95_high_MA_minus_M0"]),
                    "events": int(prediction["events"]),
                    "participants": int(prediction["participants"]),
                },
            ]
        )
    panel_b = pd.DataFrame(b_rows)
    panel_c = pd.DataFrame(c_rows)
    panel_c["interval_includes_zero"] = (
        panel_c["bootstrap_95_low"].le(0.0) & panel_c["bootstrap_95_high"].ge(0.0)
    )

    rounded_reference = {
        "log_self_duration": (0.718563, 0.047904),
        "content_word_count": (0.886228, 0.047904),
        "total_surprisal": (0.239521, 0.047904),
        "mean_surprisal": (0.143713, 0.047904),
        "first_word_surprisal": (0.383234, 0.047904),
        "mean_dependency_length": (1.000000, 0.095808),
    }
    for key, (alternative, self_value) in rounded_reference.items():
        selected = panel_b.loc[panel_b["candidate"].eq(key)]
        values = dict(zip(selected["series"], selected["minimum_final_corrected_p"], strict=True))
        if round(values["Alternative"], 6) != alternative or round(values["Self act"], 6) != self_value:
            raise ValueError(f"Matched final-p validation reference differs for {key}")

    return bundle, part_a_verification, panel_b, panel_c, records


def _render(
    config: Mapping[str, Any],
    bundle: Mapping[str, Any],
    panel_b: pd.DataFrame,
    panel_c: pd.DataFrame,
    output_root: Path,
) -> tuple[list[Path], dict[str, Any]]:
    style = config["style"]
    blue = str(style["alternative_color"])
    purple = str(style["self_act_color"])
    colors = {"Alternative": blue, "Self act": purple}
    matplotlib.rcParams["svg.hashsalt"] = str(config["version"])
    matplotlib.rcParams["contour.negative_linestyle"] = "solid"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 11.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    figure = plt.figure(figsize=tuple(style["figure_size_inches"]), facecolor="white")
    outer = figure.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.965,
        bottom=0.09,
        top=0.94,
        width_ratios=(1.45, 1.0),
        height_ratios=(1.2, 0.92),
        hspace=0.43,
        wspace=0.38,
    )
    a_grid = outer[0, 0].subgridspec(
        3, 4, height_ratios=(0.13, 0.82, 1.18), width_ratios=(1, 1, 1, 0.065), hspace=0.10, wspace=0.15
    )
    topo_axes = [figure.add_subplot(a_grid[1, index]) for index in range(3)]
    trace_axis = figure.add_subplot(a_grid[2, :3])
    caxis = figure.add_subplot(a_grid[1:, 3])
    b_axis = figure.add_subplot(outer[0, 1])
    c_axis = figure.add_subplot(outer[1, :])

    a_bounds = outer[0, 0].get_position(figure)
    b_bounds = outer[0, 1].get_position(figure)
    c_bounds = outer[1, :].get_position(figure)
    for letter, title, bounds in (
        ("A", config["panel_a"]["title"], a_bounds),
        ("B", "Matched association tests", b_bounds),
        ("C", "Held-out prediction on matched samples", c_bounds),
    ):
        figure.text(bounds.x0 - 0.035, bounds.y1 + 0.025, letter, fontsize=13, fontweight="bold", va="bottom")
        figure.text(bounds.x0, bounds.y1 + 0.025, str(title), fontsize=11, fontweight="semibold", va="bottom")
    figure.text(a_bounds.x0, a_bounds.y1 + 0.004, str(config["panel_a"]["subtitle"]), fontsize=8.5, color="#4B5563", va="bottom")
    figure.text(b_bounds.x0, b_bounds.y1 + 0.004, "Field + 12-test correction", fontsize=8.5, color="#4B5563", va="bottom")

    times = np.asarray(bundle["times"], dtype=float)
    statistic = np.asarray(bundle["statistic"], dtype=float)
    significant = np.asarray(bundle["significant"], dtype=bool)
    indices = list(map(int, config["panel_a"]["expected_native_indices"]))
    expected_times = np.asarray(config["panel_a"]["requested_times_s"], dtype=float)
    if not np.array_equal(times[indices], expected_times):
        raise ValueError("Panel A native topography indices/times differ")
    cmap = matplotlib.colormaps["inferno"]
    norm = Normalize(vmin=0.0, vmax=float(bundle["statistic_maximum"]))
    trace_limit = float(bundle["statistic_maximum"]) * 1.04
    a_record = draw_joint_statistic_axes(
        figure=figure,
        trace_axis=trace_axis,
        topography_axes=topo_axes,
        channels=list(map(str, bundle["channels"])),
        times=times,
        statistic=statistic,
        significant=significant,
        topography_indices=indices,
        topography_labels=list(config["panel_a"]["labels"]),
        trace_config={
            "palette": {
                "trace_colour_source": "shared_topography_colormap",
                "background_alpha": 0.12,
                "background_linewidth": 0.7,
                "significant_alpha": 1.0,
                "significant_linewidth": 2.2,
            },
            "plot": {"trace_y_label": config["panel_a"]["y_label"], "trace_x_label": config["panel_a"]["x_label"]},
        },
        trace_limit=trace_limit,
        trace_y_limits=(0.0, trace_limit),
        cmap=cmap,
        norm=norm,
        topography_options={
            "montage": "biosemi64",
            "sphere": None,
            "contours": int(config["panel_a"]["contours"]),
            "extrapolate": "head",
            "marker_fill": "#6B7280",
            "marker_outline": "#D1D5DB",
            "marker_edge_width": 0.65,
            "marker_size": 6.0,
            "contour_linestyle": "solid",
            "clip_at_head_outline": True,
            "title_fontsize": 8.0,
        },
        guide_options={"color": "#9CA3AF", "linewidth": 0.8, "alpha": 0.75},
    )
    a_record.pop("topography_images", None)
    mappable = ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    colorbar = figure.colorbar(mappable, cax=caxis, orientation="vertical")
    colorbar.set_label("F value", fontsize=8.5, labelpad=3)
    colorbar.ax.tick_params(labelsize=7.5)

    y = np.arange(len(config["rows"]), dtype=float)
    offsets = {"Alternative": -0.12, "Self act": 0.12}
    for series in ("Alternative", "Self act"):
        subset = panel_b.loc[panel_b["series"].eq(series)]
        b_axis.scatter(
            subset["minimum_final_corrected_p"], y + offsets[series], s=43, color=colors[series], edgecolor="white", linewidth=0.6, label=series, zorder=3
        )
    b_axis.set_xscale("log")
    ticks = list(map(float, style["p_ticks"]))
    b_axis.set_xticks(ticks, [".02", ".05", ".1", ".2", ".5", "1"])
    b_axis.set_xlim(*map(float, style["p_limits"]))
    b_axis.axvline(0.05, color="#6B7280", linestyle="--", linewidth=0.9, zorder=0)
    b_axis.set_yticks(y, [str(row["label"]) for row in config["rows"]])
    b_axis.set_ylim(len(y) - 0.55, -0.55)
    b_axis.set_xlabel("Minimum corrected p (log scale)")
    b_axis.grid(axis="x", color="#E5E7EB", linewidth=0.6, zorder=0)
    _open_spines(b_axis)
    b_axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.63, 0.0), fontsize=8.3, handletextpad=0.4)

    c_offsets = {"Alternative": -0.13, "Self act": 0.13}
    for series in ("Alternative", "Self act"):
        subset = panel_c.loc[panel_c["series"].eq(series)]
        x = subset["estimate_delta_r2"].to_numpy(float)
        lo = subset["bootstrap_95_low"].to_numpy(float)
        hi = subset["bootstrap_95_high"].to_numpy(float)
        c_axis.errorbar(
            x,
            y + c_offsets[series],
            xerr=np.vstack([x - lo, hi - x]),
            fmt="o",
            markersize=5.2,
            color=colors[series],
            ecolor=colors[series],
            elinewidth=1.35,
            capsize=2.5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            label=series,
            zorder=3,
        )
    c_axis.axvline(0.0, color="#6B7280", linestyle="--", linewidth=0.9, zorder=0)
    c_axis.set_yticks(y, [str(row["label"]) for row in config["rows"]])
    c_axis.set_ylim(len(y) - 0.55, -0.55)
    c_axis.set_xlabel("Held-out ΔR² relative to BASE")
    c_axis.ticklabel_format(axis="x", style="sci", scilimits=(-3, -3), useMathText=True)
    c_axis.grid(axis="x", color="#E5E7EB", linewidth=0.6, zorder=0)
    _open_spines(c_axis)
    c_axis.legend(frameon=False, loc="lower right", fontsize=8.3, handletextpad=0.4)

    output_root.mkdir(parents=True, exist_ok=True)
    basename = str(style["output_basename"])
    outputs = []
    for extension in ("svg", "pdf", "png"):
        metadata = {"Date": None} if extension == "svg" else ({"CreationDate": None, "ModDate": None} if extension == "pdf" else None)
        path = output_root / f"{basename}.{extension}"
        figure.savefig(path, dpi=int(style["dpi"]), bbox_inches="tight", pad_inches=0.045, facecolor="white", metadata=metadata)
        outputs.append(path)
    plt.close(figure)
    return outputs, {
        "panel_a": a_record,
        "panel_a_statistic_sha256": _array_sha256(statistic),
        "panel_a_significant_mask_sha256": _array_sha256(significant),
        "panel_a_topography_indices": indices,
        "panel_a_topography_times_s": times[indices].tolist(),
        "panel_b_final_p_sha256": _array_sha256(panel_b["minimum_final_corrected_p"].to_numpy(float)),
        "panel_c_values_sha256": _array_sha256(panel_c[["estimate_delta_r2", "bootstrap_95_low", "bootstrap_95_high"]].to_numpy(float)),
        "panel_c_intervals_all_include_zero": bool(panel_c["interval_includes_zero"].all()),
        "panel_c_intervals_excluding_zero": panel_c.loc[~panel_c["interval_includes_zero"], ["candidate", "series", "bootstrap_95_low", "bootstrap_95_high"]].to_dict("records"),
    }


def _caption(panel_c: pd.DataFrame) -> str:
    exclusions = panel_c.loc[~panel_c["interval_includes_zero"]]
    interval_sentence = (
        "All displayed intervals include zero."
        if exclusions.empty
        else "All intervals include zero except the saved self-act-minus-BASE interval on the dependency-length matched sample; this source-level exception is descriptive and conflicts with the originally supplied no-exclusion expectation."
    )
    return (
        "**Supplementary Figure S5 | Voltage associations with self speech act and alternative explanations.** "
        "**A,** Substantive 2-df joint test of SPP and MISC/other relative to FPP in TRF-adjusted pre-onset voltage (12,017 events; 31 participants; 17 dyads). Faint curves show the saved channel-wise observed F values; thick opaque sections and scalp markers identify nodes with final corrected p ≤ .05 under the 500-resample upper-tail TFCE maximum correction. Mixed and Unknown/unresolved were retained in the model but were not part of the restriction. "
        "**B,** Minimum final corrected p values for separate alternative and matched self-act additions to BASE, using correction across each electrode–time field and all 12 planned tests. The six rows use their respective matched complete-case samples. Panel A and Panel B therefore use different correction families; repeated matched self-act tests are not independent replications, and differences in significance or minimum p are not formal predictor comparisons. "
        "**C,** Saved participant-pooled held-out ΔR² estimates relative to BASE with descriptive 95% intervals from 2,000 dyad-bootstrap resamples. Samples differ across alternatives. "
        + interval_sentence
        + " Panel C is descriptive and does not support inferential comparisons between predictors.\n"
    )


def run(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output_root = _resolve(str(config["paths"]["output_root"]), config_path)
    output_root.mkdir(parents=True, exist_ok=True)
    bundle, part_a, panel_b, panel_c, source_records = _load_sources(config, config_path)
    panel_b.to_csv(output_root / "panel_b_plot_source.csv", index=False)
    panel_c.to_csv(output_root / "panel_c_plot_source.csv", index=False)
    outputs, rendering = _render(config, bundle, panel_b, panel_c, output_root)
    (output_root / "CAPTION.md").write_text(_caption(panel_c), encoding="utf-8")
    (output_root / "PLOTTING_CONFIG.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (output_root / "REPRODUCE.md").write_text(
        "# Reproduce Supplementary Figure S5\n\n```bash\nMNE_DONTWRITE_HOME=true NUMBA_CACHE_DIR=/tmp/numba-s5 MPLCONFIGDIR=/tmp/mpl-s5 PYTHONPATH=src python -m turntaking.revision.supplementary_figure_s5_voltage_associations --config configs/revision/supplementary_figure_s5_voltage_associations_v1.yaml\n```\n",
        encoding="utf-8",
    )
    _write_json(output_root / "source_manifest.json", {"sources": source_records})
    checks = {
        "part_a_all_source_checks_passed": bool(all(part_a["checks"].values())),
        "part_a_2df_834_nodes": int(np.asarray(bundle["significant"]).sum()) == 834,
        "part_a_minimum_corrected_p": bool(np.isclose(np.asarray(bundle["corrected_p"]).min(), 0.003992015968063872, atol=1e-15, rtol=0)),
        "part_a_native_topographies_exact": rendering["panel_a_topography_indices"] == [80, 119, 127] and rendering["panel_a_topography_times_s"] == [-0.75, -0.140625, -0.015625],
        "matched_source_rows_complete": len(panel_b) == 12 and panel_b["minimum_final_corrected_p"].notna().all(),
        "predictive_source_rows_complete": len(panel_c) == 12 and panel_c[["estimate_delta_r2", "bootstrap_95_low", "bootstrap_95_high"]].notna().all().all(),
        "three_exports_written": len(outputs) == 3 and all(path.is_file() and path.stat().st_size > 0 for path in outputs),
        "rendered_hashes_match_loaded_arrays": rendering["panel_a_statistic_sha256"] == part_a["arrays"]["statistic_sha256"] and rendering["panel_a_significant_mask_sha256"] == part_a["arrays"]["significant_mask_sha256"],
    }
    if not all(checks.values()):
        raise ValueError(f"S5 verification failed: {[key for key, value in checks.items() if not value]}")
    _write_json(
        output_root / "verification.json",
        {
            "status": "verified",
            "generated_at": datetime.now(UTC).isoformat(),
            "checks": checks,
            "part_a": part_a,
            "rendering": rendering,
            "source_discrepancy": {
                "requested_claim": "no displayed model showed an interval excluding zero relative to BASE",
                "saved_source_supports_claim": bool(panel_c["interval_includes_zero"].all()),
                "saved_exceptions": rendering["panel_c_intervals_excluding_zero"],
                "handling": "rendered saved values unchanged and disclosed the discrepancy; no arrays or intervals were altered",
            },
            "outputs": [{"path": str(path), "sha256": _sha256(path)} for path in outputs],
        },
    )
    _write_json(
        output_root / "provenance.json",
        {
            "role": config["role"],
            "version": config["version"],
            "rendering_only": True,
            "model_fitting": False,
            "resampling": False,
            "source_manifest": "source_manifest.json",
            "shared_joint_renderer": "turntaking.revision.figure6_duration_association_alternatives.draw_joint_statistic_axes",
        },
    )


def verify_saved(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _resolve(str(config["paths"]["output_root"]), config_path)
    verification = json.loads((root / "verification.json").read_text(encoding="utf-8"))
    if verification.get("status") != "verified" or not all(verification["checks"].values()):
        raise ValueError("Saved S5 verification is not complete")
    for output in verification["outputs"]:
        path = Path(output["path"])
        if not path.is_file() or _sha256(path) != output["sha256"]:
            raise ValueError(f"Saved S5 output changed: {path}")


def finalize_visual(config_path: Path) -> None:
    verify_saved(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _resolve(str(config["paths"]["output_root"]), config_path)
    _write_json(
        root / "OFFICIAL_FIGURE.json",
        {
            "status": "official_latest",
            "figure": "S5",
            "version": config["version"],
            "visual_inspection": "completed: labels, colors, tails, topographies, connectors, legends, and export clipping checked",
            "source_discrepancy_disclosed": True,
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
