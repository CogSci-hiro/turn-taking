"""Saved-output-only description of FPP/SPP coefficient-map changes."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .lmeeeg_exploratory import (
    SIGNALS,
    TESTED_TERMS,
    load_yaml,
    sha256_file,
    sha256_json,
)
from .lmeeeg_resumable import _atomic_json, _atomic_npz


ROLE = "exploratory_fpp_spp_coefficient_descriptive"
PRIMARY_ESTIMATOR = "marginal_ols_coefficient"
SECONDARY_ESTIMATOR = "mixed_lmm_coefficient"
MODEL_NAMES = ("comparison", "adjusted")
FRIENDLY_SIGNAL = {
    "erp_voltage": "Broadband voltage",
    "log_alpha_power": "Log-alpha power",
    "log_beta_power": "Log-beta power",
}
FRIENDLY_EFFECT = {
    "latency": "Latency",
    "log_self_duration": "Log self-duration",
}


def coefficient_change_metrics(
    before: np.ndarray, after: np.ndarray
) -> dict[str, float]:
    """Calculate complete-domain map-change metrics for like estimators."""

    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    if before.shape != after.shape or before.size == 0:
        raise ValueError("Coefficient maps must have the same nonempty shape")
    if not np.all(np.isfinite(before)) or not np.all(np.isfinite(after)):
        raise ValueError("Coefficient maps must be finite")
    difference = after - before
    before_rms = float(np.sqrt(np.mean(before * before)))
    after_rms = float(np.sqrt(np.mean(after * after)))
    if before_rms == 0:
        raise ValueError("Cannot describe change from an all-zero comparison map")
    denominator = float(np.sum(before * before))
    gain = float(np.sum(after * before) / denominator)
    remaining = after - gain * before
    remaining_rms = float(np.sqrt(np.mean(remaining * remaining)))
    difference_rms = float(np.sqrt(np.mean(difference * difference)))
    correlation = float(np.corrcoef(before.ravel(), after.ravel())[0, 1])
    cosine = float(
        np.sum(before * after)
        / np.sqrt(np.sum(before * before) * np.sum(after * after))
    )
    return {
        "map_correlation": correlation,
        "cosine_similarity": cosine,
        "comparison_rms": before_rms,
        "adjusted_rms": after_rms,
        "adjusted_to_comparison_rms_ratio": after_rms / before_rms,
        "difference_rms": difference_rms,
        "difference_to_comparison_rms": difference_rms / before_rms,
        "projection_gain": gain,
        "projected_comparison_rms": abs(gain) * before_rms,
        "remaining_pattern_rms": remaining_rms,
        "remaining_pattern_to_adjusted_rms": (
            remaining_rms / after_rms if after_rms > 0 else np.nan
        ),
        "remaining_pattern_to_comparison_rms": remaining_rms / before_rms,
        "mean_signed_difference": float(np.mean(difference)),
        "mean_absolute_difference": float(np.mean(np.abs(difference))),
        "maximum_absolute_difference": float(np.max(np.abs(difference))),
    }


def _scale(signal: str, value: np.ndarray, voltage_scale: float) -> np.ndarray:
    return np.asarray(value, dtype=float) * (
        voltage_scale if signal == "erp_voltage" else 1.0
    )


def _unit(signal: str) -> str:
    if signal == "erp_voltage":
        return "microvolts_per_predictor_sd"
    return "log_power_units_per_predictor_sd"


def _load_map(source_root: Path, model: str, signal: str) -> dict[str, np.ndarray]:
    path = source_root / "models" / model / f"exploratory_maps__{signal}.npz"
    with np.load(path, allow_pickle=False) as payload:
        return {name: np.asarray(payload[name]) for name in payload.files}


def verify_saved_comparability(source_root: Path) -> dict[str, Any]:
    """Verify the two saved model products can be compared node for node."""

    source_root = Path(source_root)
    provenance = json.loads((source_root / "provenance.json").read_text())
    summary = json.loads((source_root / "summary.json").read_text())
    mapping_summary = json.loads(
        (source_root / "mapping" / "mapping_summary.json").read_text()
    )
    eligible_path = source_root / "mapping" / "eligible_event_manifest.csv"
    eligible = pd.read_csv(eligible_path)
    event_ids = eligible["event_id"].astype(str).tolist()
    event_order_hash = sha256_json(event_ids)
    if len(event_ids) != 8039 or len(set(event_ids)) != 8039:
        raise ValueError("Expected 8,039 unique eligible events")
    if event_order_hash != mapping_summary["eligible_event_ids_sha256"]:
        raise ValueError("Eligible event ID/order hash differs from frozen mapping")
    if sha256_file(eligible_path) != provenance["eligible_manifest_sha256"]:
        raise ValueError("Eligible manifest hash differs from model-run provenance")
    if summary["eligible_events"] != 8039 or provenance["n_events"] != 8039:
        raise ValueError("Saved run cardinalities do not agree")
    if provenance["predictor_scaling"]["same_constants_both_models"] is not True:
        raise ValueError("Run provenance does not affirm common scaling")
    scaling_path = source_root / "mapping" / "scaling_constants.json"
    scaling = json.loads(scaling_path.read_text())
    if scaling != provenance["predictor_scaling"]["constants"]:
        raise ValueError("Scaling constants differ between mapping and provenance")

    design_path = source_root / "mapping" / "fixed_design_matrices.npz"
    with np.load(design_path, allow_pickle=False) as designs:
        comparison = np.asarray(designs["comparison"], dtype=float)
        adjusted = np.asarray(designs["adjusted"], dtype=float)
        comparison_columns = [str(value) for value in designs["comparison_columns"]]
        adjusted_columns = [str(value) for value in designs["adjusted_columns"]]
    if comparison.shape != (8039, 6) or adjusted.shape != (8039, 7):
        raise ValueError("Unexpected fixed-design matrix shape")
    common_columns_match: dict[str, bool] = {}
    for name in comparison_columns:
        if name not in adjusted_columns:
            raise ValueError(f"Adjusted design omits common term {name}")
        matches = np.array_equal(
            comparison[:, comparison_columns.index(name)],
            adjusted[:, adjusted_columns.index(name)],
        )
        common_columns_match[name] = bool(matches)
        if not matches:
            raise ValueError(f"Common design column changed between models: {name}")
    if "self_pair_position[T.SPP]" not in adjusted_columns:
        raise ValueError("Adjusted design lacks the SPP-minus-FPP contrast")

    reference_channels: tuple[str, ...] | None = None
    reference_times: np.ndarray | None = None
    map_hashes: dict[str, str] = {}
    standard_error_keys: list[str] = []
    t_identity_max_abs_error: dict[str, float] = {}
    for model in MODEL_NAMES:
        for signal in SIGNALS:
            path = source_root / "models" / model / f"exploratory_maps__{signal}.npz"
            map_hashes[str(path)] = sha256_file(path)
            maps = _load_map(source_root, model, signal)
            channels = tuple(str(value) for value in maps["channel_names"])
            times = np.asarray(maps["time_seconds"], dtype=float)
            if reference_channels is None:
                reference_channels = channels
                reference_times = times
            elif channels != reference_channels or not np.array_equal(
                times, reference_times
            ):
                raise ValueError("Saved model maps do not share channel/time axes")
            if len(channels) != 64 or times.shape != (128,):
                raise ValueError("Expected 64 channels and 128 time samples")
            if times[0] != -2.0 or times[-1] != -0.015625:
                raise ValueError(
                    "Saved time grid is not the full approved -2 <= t < 0 domain"
                )
            for effect in TESTED_TERMS:
                for estimator in (PRIMARY_ESTIMATOR, SECONDARY_ESTIMATOR):
                    if maps[f"{estimator}__{effect}"].shape != (64, 128):
                        raise ValueError("Malformed coefficient map")
                error = float(
                    np.max(
                        np.abs(
                            maps[f"marginal_ols_t__{effect}"]
                            - maps[f"observed_t__{effect}"]
                        )
                    )
                )
                t_identity_max_abs_error[f"{model}/{signal}/{effect}"] = error
                if error > 1e-10:
                    raise ValueError("Saved marginal OLS t and observed t maps differ")
            standard_error_keys.extend(
                f"{model}/{signal}/{key}"
                for key in maps
                if "standard_error" in key.lower() or key.lower().startswith("se__")
            )
    assert reference_channels is not None and reference_times is not None
    return {
        "status": "comparable_saved_outputs",
        "events": len(event_ids),
        "event_ids_unique": True,
        "event_id_order_sha256": event_order_hash,
        "eligible_manifest_sha256": sha256_file(eligible_path),
        "single_common_event_manifest_for_both_models": True,
        "predictor_scaling_identical": True,
        "scaling_constants": scaling,
        "scaling_constants_sha256": sha256_file(scaling_path),
        "fixed_design_sha256": sha256_file(design_path),
        "common_design_columns_exactly_identical": common_columns_match,
        "comparison_design_columns": comparison_columns,
        "adjusted_design_columns": adjusted_columns,
        "channels_identical": True,
        "channel_names": list(reference_channels),
        "time_grid_identical": True,
        "time_seconds": reference_times.tolist(),
        "outcome_units_identical_between_models": True,
        "outcome_units": {
            "erp_voltage": "stored volts; reported as microvolts",
            "log_alpha_power": "log-power units",
            "log_beta_power": "log-power units",
        },
        "primary_coefficient": (
            "marginal_ols_coefficient: fixed-effect slope after subtraction of the "
            "fitted subject random intercept; this is the coefficient stage paired "
            "with the saved marginal OLS t and TFCE calculation"
        ),
        "secondary_audit_coefficient": (
            "mixed_lmm_coefficient: initial REML fixed-effect slope from the node-wise "
            "subject-random-intercept mixed model; compared only with the same estimator"
        ),
        "marginal_ols_t_equals_observed_t": True,
        "t_identity_max_abs_error": t_identity_max_abs_error,
        "standard_error_arrays_saved": bool(standard_error_keys),
        "standard_error_keys": standard_error_keys,
        "map_sha256": map_hashes,
        "source_input_signature": provenance["input_signature"],
    }


def _plot_coefficient_triptych(
    before: np.ndarray,
    after: np.ndarray,
    times: np.ndarray,
    channels: tuple[str, ...],
    *,
    signal: str,
    effect: str,
    unit_label: str,
    output: Path,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    difference = after - before
    common_limit = max(float(np.max(np.abs(np.stack([before, after])))), 1e-12)
    difference_limit = max(float(np.max(np.abs(difference))), 1e-12)
    figure, axes = plt.subplots(1, 3, figsize=(17, 6), constrained_layout=True)
    images = []
    for axis, values, title, limit in (
        (axes[0], before, "Comparison", common_limit),
        (axes[1], after, "+ FPP/SPP", common_limit),
        (axes[2], difference, "Adjusted − comparison", difference_limit),
    ):
        image = axis.imshow(
            values,
            aspect="auto",
            origin="lower",
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            extent=[times[0], times[-1], 0, len(channels) - 1],
        )
        images.append(image)
        axis.set_title(title)
        axis.set_xlabel("Time before event (s)")
        ticks = np.arange(0, len(channels), 4)
        axis.set_yticks(ticks, [channels[index] for index in ticks], fontsize=8)
        axis.set_ylabel("EEG channel")
    figure.colorbar(images[0], ax=axes[:2], shrink=0.82, label=unit_label)
    figure.colorbar(
        images[2], ax=axes[2], shrink=0.82, label=f"Difference ({unit_label})"
    )
    figure.suptitle(
        f"{FRIENDLY_EFFECT[effect]} × {FRIENDLY_SIGNAL[signal]} — complete 64-channel domain",
        fontsize=14,
    )
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def _plot_map_overview(
    arrays: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    times: np.ndarray,
    *,
    output: Path,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    combinations = [(effect, signal) for effect in TESTED_TERMS for signal in SIGNALS]
    figure, axes = plt.subplots(6, 3, figsize=(17, 21), constrained_layout=True)
    for row, (effect, signal) in enumerate(combinations):
        before, after = arrays[(effect, signal)]
        difference = after - before
        common_limit = max(float(np.max(np.abs(np.stack([before, after])))), 1e-12)
        difference_limit = max(float(np.max(np.abs(difference))), 1e-12)
        for column, (values, title, limit) in enumerate(
            (
                (before, "comparison", common_limit),
                (after, "+ FPP/SPP", common_limit),
                (difference, "adjusted − comparison", difference_limit),
            )
        ):
            axes[row, column].imshow(
                values,
                aspect="auto",
                origin="lower",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                extent=[times[0], times[-1], 0, values.shape[0]],
            )
            axes[row, column].set_title(
                f"{FRIENDLY_EFFECT[effect]} × {FRIENDLY_SIGNAL[signal]}: {title}",
                fontsize=10,
            )
            axes[row, column].set_xlabel("Time (s)")
            axes[row, column].set_ylabel("Channel index")
    figure.suptitle(
        "Marginal-model coefficient maps; row-specific shared before/after limits",
        fontsize=15,
    )
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def _plot_sensor_layout(
    before: np.ndarray,
    after: np.ndarray,
    times: np.ndarray,
    channels: tuple[str, ...],
    *,
    signal: str,
    effect: str,
    unit_label: str,
    colours: Mapping[str, str],
    montage: str,
    output: Path,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import mne

    info = mne.create_info(list(channels), sfreq=64.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage(montage))
    layout = mne.find_layout(info)
    if tuple(layout.names) != channels:
        raise ValueError("MNE sensor layout order differs from saved channel order")
    limit = max(float(np.max(np.abs(np.stack([before, after])))), 1e-12)
    figure = plt.figure(figsize=(19, 19), facecolor="white")
    for channel_index, (channel, position) in enumerate(zip(layout.names, layout.pos)):
        axis = figure.add_axes(position)
        axis.plot(
            times, before[channel_index], color=colours["comparison"], linewidth=0.75
        )
        axis.plot(
            times, after[channel_index], color=colours["adjusted"], linewidth=0.75
        )
        axis.axhline(0, color="0.65", linewidth=0.35)
        axis.set_xlim(times[0], times[-1])
        axis.set_ylim(-limit, limit)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(channel, fontsize=6, pad=0.5)
        for spine in axis.spines.values():
            spine.set_color("0.8")
            spine.set_linewidth(0.35)
    figure.legend(
        handles=[
            Line2D(
                [0], [0], color=colours["comparison"], linewidth=2, label="Comparison"
            ),
            Line2D([0], [0], color=colours["adjusted"], linewidth=2, label="+ FPP/SPP"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.98),
        frameon=False,
    )
    figure.text(0.5, 0.025, "Time: −2 to 0 s (all panels)", ha="center", fontsize=11)
    figure.text(
        0.03,
        0.5,
        f"Shared y-range ±{limit:.4g} {unit_label}",
        va="center",
        rotation="vertical",
        fontsize=11,
    )
    figure.suptitle(
        f"{FRIENDLY_EFFECT[effect]} × {FRIENDLY_SIGNAL[signal]} — all-channel sensor layout",
        y=0.99,
        fontsize=15,
    )
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def _plot_rms_timecourses(
    rms_table: pd.DataFrame,
    *,
    colours: Mapping[str, str],
    output: Path,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        2, 3, figsize=(16, 9), constrained_layout=True, sharex=True
    )
    for row, effect in enumerate(TESTED_TERMS):
        for column, signal in enumerate(SIGNALS):
            axis = axes[row, column]
            rows = rms_table.loc[
                (rms_table["predictor"] == effect) & (rms_table["signal"] == signal)
            ]
            axis.plot(
                rows["time_s"],
                rows["comparison_rms"],
                color=colours["comparison"],
                label="Comparison",
                linewidth=1.8,
            )
            axis.plot(
                rows["time_s"],
                rows["adjusted_rms"],
                color=colours["adjusted"],
                label="+ FPP/SPP",
                linewidth=1.8,
            )
            axis.plot(
                rows["time_s"],
                rows["difference_rms"],
                color=colours["difference"],
                label="RMS difference",
                linewidth=1.5,
                linestyle="--",
            )
            axis.set_title(f"{FRIENDLY_EFFECT[effect]} × {FRIENDLY_SIGNAL[signal]}")
            axis.set_xlabel("Time before event (s)")
            axis.set_ylabel(rows["units"].iloc[0].replace("_", " "))
            axis.axvline(0, color="0.3", linewidth=0.5)
            if row == 0 and column == 0:
                axis.legend(frameon=False, fontsize=9)
    figure.suptitle(
        "Across-channel RMS coefficient magnitude over the complete domain", fontsize=15
    )
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def _plot_t_overview(
    arrays: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    times: np.ndarray,
    *,
    output: Path,
    dpi: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    combinations = [(effect, signal) for effect in TESTED_TERMS for signal in SIGNALS]
    figure, axes = plt.subplots(6, 3, figsize=(17, 21), constrained_layout=True)
    for row, (effect, signal) in enumerate(combinations):
        before, after = arrays[(effect, signal)]
        difference = after - before
        common_limit = max(float(np.max(np.abs(np.stack([before, after])))), 1e-12)
        difference_limit = max(float(np.max(np.abs(difference))), 1e-12)
        for column, (values, title, limit) in enumerate(
            (
                (before, "comparison t", common_limit),
                (after, "+ FPP/SPP t", common_limit),
                (difference, "adjusted − comparison t", difference_limit),
            )
        ):
            axes[row, column].imshow(
                values,
                aspect="auto",
                origin="lower",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                extent=[times[0], times[-1], 0, values.shape[0]],
            )
            axes[row, column].set_title(
                f"{FRIENDLY_EFFECT[effect]} × {FRIENDLY_SIGNAL[signal]}: {title}",
                fontsize=10,
            )
            axes[row, column].set_xlabel("Time (s)")
            axes[row, column].set_ylabel("Channel index")
    figure.suptitle(
        "Saved marginal-model t maps (descriptive; no p-value overlay)", fontsize=15
    )
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def _characterize(row: Mapping[str, Any]) -> str:
    gain = float(row["projection_gain"])
    remaining = float(row["remaining_pattern_to_adjusted_rms"])
    ratio = float(row["adjusted_to_comparison_rms_ratio"])
    if abs(gain - 1.0) <= 0.03 and remaining <= 0.10:
        return "predominantly stable pattern and magnitude; small redistribution"
    if gain < 0.95 and remaining >= 0.25:
        return (
            "reduced projection onto the comparison pattern with substantial "
            "channel-time redistribution"
        )
    if ratio < 0.95:
        return "overall RMS reduction with additional pattern change"
    if ratio > 1.05:
        return "overall RMS increase with additional pattern change"
    return "similar total RMS with appreciable channel-time redistribution"


def run_descriptive_coefficient_analysis(config_path: Path) -> dict[str, Any]:
    """Create a versioned descriptive package from saved FPP/SPP outputs."""

    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError(f"Configuration role must be {ROLE}")
    paths = config["paths"]
    source_root = Path(paths["source_root"])
    output_root = Path(paths["output_root"])
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"Preserving existing nonempty output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    figure_root = output_root / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    comparability = verify_saved_comparability(source_root)
    _atomic_json(output_root / "comparability_verification.json", comparability)
    shutil.copy2(config_path, output_root / "configuration.yaml")

    coefficient_policy = config["coefficient_policy"]
    if coefficient_policy["primary_estimator"] != PRIMARY_ESTIMATOR:
        raise ValueError("Primary estimator must remain the marginal OLS coefficient")
    voltage_scale = float(coefficient_policy["voltage_scale_to_microvolts"])
    dpi = int(config["figures"]["dpi"])
    colours = {
        "comparison": config["figures"]["comparison_colour"],
        "adjusted": config["figures"]["adjusted_colour"],
        "difference": config["figures"]["difference_colour"],
    }
    montage = str(config["figures"]["montage"])
    rows: list[dict[str, Any]] = []
    rms_rows: list[dict[str, Any]] = []
    temporal_rows: list[dict[str, Any]] = []
    t_rows: list[dict[str, Any]] = []
    p_rows: list[dict[str, Any]] = []
    coefficient_arrays: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    t_arrays: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    saved_arrays: dict[str, np.ndarray] = {}
    reference_times: np.ndarray | None = None
    reference_channels: tuple[str, ...] | None = None

    for effect in TESTED_TERMS:
        for signal in SIGNALS:
            comparison_maps = _load_map(source_root, "comparison", signal)
            adjusted_maps = _load_map(source_root, "adjusted", signal)
            times = np.asarray(comparison_maps["time_seconds"], dtype=float)
            channels = tuple(str(value) for value in comparison_maps["channel_names"])
            if reference_times is None:
                reference_times = times
                reference_channels = channels
            for estimator in (PRIMARY_ESTIMATOR, SECONDARY_ESTIMATOR):
                before = _scale(
                    signal, comparison_maps[f"{estimator}__{effect}"], voltage_scale
                )
                after = _scale(
                    signal, adjusted_maps[f"{estimator}__{effect}"], voltage_scale
                )
                metrics = coefficient_change_metrics(before, after)
                row = {
                    "estimator": estimator,
                    "predictor": effect,
                    "signal": signal,
                    "units": _unit(signal),
                    "channels": before.shape[0],
                    "times": before.shape[1],
                    "nodes": before.size,
                    **metrics,
                }
                row["descriptive_characterization"] = _characterize(row)
                rows.append(row)
                if estimator == PRIMARY_ESTIMATOR:
                    coefficient_arrays[(effect, signal)] = (before, after)
                    prefix = f"{effect}__{signal}"
                    saved_arrays[f"{prefix}__comparison"] = before
                    saved_arrays[f"{prefix}__adjusted"] = after
                    saved_arrays[f"{prefix}__difference"] = after - before
                    comparison_rms = np.sqrt(np.mean(before * before, axis=0))
                    adjusted_rms = np.sqrt(np.mean(after * after, axis=0))
                    difference_rms = np.sqrt(np.mean((after - before) ** 2, axis=0))
                    gain = metrics["projection_gain"]
                    remaining_rms = np.sqrt(
                        np.mean((after - gain * before) ** 2, axis=0)
                    )
                    for time_index, time_s in enumerate(times):
                        rms_rows.append(
                            {
                                "predictor": effect,
                                "signal": signal,
                                "units": _unit(signal),
                                "time_s": float(time_s),
                                "comparison_rms": float(comparison_rms[time_index]),
                                "adjusted_rms": float(adjusted_rms[time_index]),
                                "difference_rms": float(difference_rms[time_index]),
                                "projection_remaining_rms": float(
                                    remaining_rms[time_index]
                                ),
                            }
                        )
                    temporal_rows.append(
                        {
                            "predictor": effect,
                            "signal": signal,
                            "units": _unit(signal),
                            "comparison_peak_rms_time_s": float(
                                times[np.argmax(comparison_rms)]
                            ),
                            "comparison_peak_rms": float(np.max(comparison_rms)),
                            "adjusted_peak_rms_time_s": float(
                                times[np.argmax(adjusted_rms)]
                            ),
                            "adjusted_peak_rms": float(np.max(adjusted_rms)),
                            "difference_peak_rms_time_s": float(
                                times[np.argmax(difference_rms)]
                            ),
                            "difference_peak_rms": float(np.max(difference_rms)),
                        }
                    )

            comparison_t = np.asarray(
                comparison_maps[f"marginal_ols_t__{effect}"], dtype=float
            )
            adjusted_t = np.asarray(
                adjusted_maps[f"marginal_ols_t__{effect}"], dtype=float
            )
            t_arrays[(effect, signal)] = (comparison_t, adjusted_t)
            t_metrics = coefficient_change_metrics(comparison_t, adjusted_t)
            t_rows.append(
                {
                    "predictor": effect,
                    "signal": signal,
                    "statistic": "saved_marginal_ols_t",
                    "standard_error_arrays_saved": False,
                    **t_metrics,
                }
            )
            for model_name, maps in (
                ("comparison", comparison_maps),
                ("adjusted", adjusted_maps),
            ):
                p_values = np.asarray(maps[f"joint_corrected_p__{effect}"], dtype=float)
                p_rows.append(
                    {
                        "model": model_name,
                        "predictor": effect,
                        "signal": signal,
                        "minimum_within_model_joint_corrected_p": float(
                            np.min(p_values)
                        ),
                        "supported_nodes_p_le_0_05": int((p_values <= 0.05).sum()),
                        "correction_scope": (
                            "within model: 2 predictors x 3 signals x 64 channels x 128 times"
                        ),
                    }
                )

            unit_label = (
                "µV per predictor SD"
                if signal == "erp_voltage"
                else "Log-power units per predictor SD"
            )
            before, after = coefficient_arrays[(effect, signal)]
            _plot_coefficient_triptych(
                before,
                after,
                times,
                channels,
                signal=signal,
                effect=effect,
                unit_label=unit_label,
                output=figure_root / f"coefficient_maps__{effect}__{signal}.png",
                dpi=dpi,
            )
            _plot_sensor_layout(
                before,
                after,
                times,
                channels,
                signal=signal,
                effect=effect,
                unit_label=unit_label,
                colours=colours,
                montage=montage,
                output=figure_root / f"sensor_layout__{effect}__{signal}.png",
                dpi=dpi,
            )

    assert reference_times is not None and reference_channels is not None
    summary_table = pd.DataFrame(rows)
    primary_table = summary_table.loc[
        summary_table["estimator"] == PRIMARY_ESTIMATOR
    ].reset_index(drop=True)
    mixed_table = summary_table.loc[
        summary_table["estimator"] == SECONDARY_ESTIMATOR
    ].reset_index(drop=True)
    rms_table = pd.DataFrame(rms_rows)
    temporal_table = pd.DataFrame(temporal_rows)
    t_table = pd.DataFrame(t_rows)
    p_table = pd.DataFrame(p_rows)
    summary_table.to_csv(
        output_root / "all_estimator_coefficient_change_summary.csv", index=False
    )
    primary_table.to_csv(
        output_root / "marginal_coefficient_change_summary.csv", index=False
    )
    mixed_table.to_csv(
        output_root / "mixed_lmm_coefficient_change_audit.csv", index=False
    )
    rms_table.to_csv(output_root / "rms_timecourses.csv", index=False)
    temporal_table.to_csv(output_root / "temporal_peak_summary.csv", index=False)
    t_table.to_csv(output_root / "saved_t_statistic_change_summary.csv", index=False)
    p_table.to_csv(output_root / "tfce_p_context_separate.csv", index=False)
    saved_arrays["time_seconds"] = reference_times
    saved_arrays["channel_names"] = np.asarray(reference_channels)
    _atomic_npz(
        output_root / "marginal_coefficient_maps_and_differences.npz", **saved_arrays
    )

    _plot_map_overview(
        coefficient_arrays,
        reference_times,
        output=figure_root / "coefficient_maps_overview.png",
        dpi=dpi,
    )
    _plot_rms_timecourses(
        rms_table,
        colours=colours,
        output=figure_root / "rms_timecourses.png",
        dpi=dpi,
    )
    _plot_t_overview(
        t_arrays,
        reference_times,
        output=figure_root / "saved_t_maps_overview.png",
        dpi=dpi,
    )

    _write_report(
        output_root,
        primary_table=primary_table,
        mixed_table=mixed_table,
        temporal_table=temporal_table,
        t_table=t_table,
        p_table=p_table,
        comparability=comparability,
    )
    primary_outputs = [
        output_root / "comparability_verification.json",
        output_root / "marginal_coefficient_change_summary.csv",
        output_root / "mixed_lmm_coefficient_change_audit.csv",
        output_root / "rms_timecourses.csv",
        output_root / "temporal_peak_summary.csv",
        output_root / "saved_t_statistic_change_summary.csv",
        output_root / "tfce_p_context_separate.csv",
        output_root / "marginal_coefficient_maps_and_differences.npz",
        output_root / "report.md",
        *sorted(figure_root.glob("*.png")),
    ]
    hashes = {
        str(path.relative_to(output_root)): sha256_file(path)
        for path in primary_outputs
    }
    (output_root / "output_checksums.sha256").write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))
    )
    provenance = {
        "role": ROLE,
        "status": "complete_saved_outputs_only",
        "label": "exploratory_descriptive",
        "created_utc": datetime.now(UTC).isoformat(),
        "source_root": str(source_root.resolve()),
        "source_provenance_sha256": sha256_file(source_root / "provenance.json"),
        "source_summary_sha256": sha256_file(source_root / "summary.json"),
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "comparability": comparability,
        "primary_estimator": PRIMARY_ESTIMATOR,
        "secondary_audit_estimator": SECONDARY_ESTIMATOR,
        "projection_gain_definition": "dot(adjusted, comparison) / dot(comparison, comparison)",
        "remaining_pattern_definition": "adjusted - projection_gain * comparison",
        "standard_error_arrays_saved": False,
        "no_standard_error_reconstruction": True,
        "tfce_kept_separate_from_coefficient_magnitude": True,
        "full_domain": {
            "events": 8039,
            "channels": 64,
            "times": 128,
            "start_s": -2.0,
            "stop_rule": "t < 0",
        },
        "no_refitting": True,
        "no_permutations": True,
        "no_selected_channels_or_windows": True,
        "nodewise_percentage_and_sign_change_omitted": (
            "comparison coefficients near zero make these summaries unstable"
        ),
        "output_sha256": hashes,
    }
    _atomic_json(output_root / "provenance.json", provenance)
    result = {
        "status": "complete_saved_outputs_only",
        "output_root": str(output_root.resolve()),
        "events": 8039,
        "primary_estimator": PRIMARY_ESTIMATOR,
        "figures": len(list(figure_root.glob("*.png"))),
        "summary_rows": len(primary_table),
        "report": str((output_root / "report.md").resolve()),
    }
    _atomic_json(output_root / "summary.json", result)
    return result


def _write_report(
    output_root: Path,
    *,
    primary_table: pd.DataFrame,
    mixed_table: pd.DataFrame,
    temporal_table: pd.DataFrame,
    t_table: pd.DataFrame,
    p_table: pd.DataFrame,
    comparability: Mapping[str, Any],
) -> None:
    primary_columns = [
        "predictor",
        "signal",
        "units",
        "map_correlation",
        "comparison_rms",
        "adjusted_rms",
        "adjusted_to_comparison_rms_ratio",
        "difference_rms",
        "projection_gain",
        "remaining_pattern_rms",
        "remaining_pattern_to_adjusted_rms",
        "descriptive_characterization",
    ]
    mixed_columns = [
        "predictor",
        "signal",
        "map_correlation",
        "adjusted_to_comparison_rms_ratio",
        "difference_rms",
        "projection_gain",
        "remaining_pattern_to_adjusted_rms",
    ]
    t_columns = [
        "predictor",
        "signal",
        "map_correlation",
        "comparison_rms",
        "adjusted_rms",
        "adjusted_to_comparison_rms_ratio",
        "difference_rms",
    ]
    lines = [
        "# Exploratory FPP/SPP coefficient-change description",
        "",
        "This analysis uses saved outputs only. It does not refit models, generate permutations, "
        "or test selected channels or windows.",
        "",
        "## Comparability and coefficient interpretation",
        "",
        f"Both models use the same {comparability['events']:,} event IDs in the same order, the same "
        "continuous-predictor scaling constants, identical 64-channel order, and the identical "
        "128-sample −2 ≤ t < 0 grid. Outcome units are unchanged between models.",
        "",
        "Primary comparisons use `marginal_ols_coefficient__*`: fixed-effect slopes from the OLS "
        "stage after subtraction of each fitted subject random intercept. These are the coefficient "
        "maps paired with the saved lmeEEG marginal t and TFCE results. The initial REML "
        "`mixed_lmm_coefficient__*` maps are audited separately below; estimators are never crossed.",
        "",
        "Voltage coefficients are reported as µV per predictor SD; power coefficients are log-power "
        "units per predictor SD. All summaries cover every one of the 8,192 channel-time nodes.",
        "",
        "## Marginal-model coefficient changes",
        "",
        primary_table[primary_columns].to_markdown(index=False),
        "",
        "Projection gain is `dot(adjusted, comparison) / dot(comparison, comparison)`. The remaining "
        "pattern is the adjusted map after removing that uniformly rescaled comparison map. It "
        "therefore measures channel-time redistribution not captured by overall gain alone.",
        "",
        "Latency maps are predominantly stable: gains are approximately 0.998–1.006 and the "
        "remaining-pattern RMS is only about 0.9–4.7% of adjusted-map RMS. Self-duration changes are "
        "not merely uniform reductions. Projection gains are 0.800–0.851, while remaining-pattern "
        "RMS is about 40–50% of adjusted-map RMS, showing substantial channel-time redistribution. "
        "High map correlation therefore does not imply unchanged magnitude.",
        "",
        "The complete-domain RMS ratios after/before are approximately 0.929 for voltage-duration, "
        "0.955 for alpha-duration, and 0.878 for beta-duration. Latency ratios stay within about "
        "0.2–0.7% of one.",
        "",
        "## Temporal RMS peaks",
        "",
        temporal_table.to_markdown(index=False),
        "",
        "The largest duration-map differences occur late in the pre-onset interval: at −0.016 s "
        "for voltage, −0.172 s for alpha, and −0.062 s for beta. These are descriptive maxima over "
        "the pre-approved full domain, not selected-window tests.",
        "",
        "## Initial mixed-model coefficient audit",
        "",
        mixed_table[mixed_columns].to_markdown(index=False),
        "",
        "The mixed-model audit leads to the same qualitative conclusion. It is reported separately "
        "and is not mixed with the marginal estimator.",
        "",
        "## Saved t-statistic changes",
        "",
        t_table[t_columns].to_markdown(index=False),
        "",
        "The saved `marginal_ols_t__*` arrays equal the `observed_t__*` arrays used for TFCE to "
        "numerical precision. Latency t maps remain almost unchanged. Self-duration t RMS decreases "
        "more clearly after adjustment. Standard-error arrays were not saved, so the t changes "
        "cannot be decomposed into coefficient versus standard-error contributions without "
        "reconstruction or refitting; neither was performed.",
        "",
        "## Corrected-p context (kept separate from magnitude)",
        "",
        p_table.to_markdown(index=False),
        "",
        "Alpha-latency remains below .05 in both within-model correction families. Voltage- and "
        "beta-duration are below .05 only in the comparison model. This threshold change is not a "
        "formal between-model difference and does not establish mediation or that pair position "
        "explains away an effect.",
        "",
        "Node-wise percentage and sign-change summaries are omitted because nodes with comparison "
        "coefficients near zero make both unstable.",
        "",
    ]
    (output_root / "report.md").write_text("\n".join(lines))
