"""Checkpointed execution of the approved 31-participant exploratory lmeEEG run."""

from __future__ import annotations

import json
import os
import platform
import resource
import shutil
import tempfile
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .lmeeeg_exploratory import (
    FIXED_TERMS,
    FORMULA,
    ROLE,
    SIGNALS,
    TESTED_TERMS,
    _prepare_tfce_adjacency,
    _require_mapping,
    _time_indices,
    build_spatial_adjacency,
    load_input_bundle,
    load_yaml,
    mne_two_sided_tfce,
    runtime_audit,
    scale_continuous_predictors,
    sha256_file,
    sha256_json,
    shared_within_subject_schedules,
    validate_approved_settings,
)
from .lmeeeg_preliminary import fit_preliminary_lmeeeg


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".npy", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        np.save(temporary, array)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".npz", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        np.savez(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _peak_rss_gib() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() != "Darwin":
        value *= 1024.0
    return value / 1024.0**3


def _directory_size_gib(root: Path) -> float:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file()) / 1024.0**3


def _acquire_lock(path: Path) -> None:
    if path.exists():
        try:
            pid = int(json.loads(path.read_text())["pid"])
            os.kill(pid, 0)
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            path.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"Another resumable lmeEEG process is active (PID {pid})")
    _atomic_json(path, {"pid": os.getpid(), "started_at": datetime.now(UTC).isoformat()})


def _preflight(output_root: Path, execution: Mapping[str, Any]) -> dict[str, float]:
    import psutil

    output_root.parent.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(output_root.parent)
    memory = psutil.virtual_memory()
    snapshot = {
        "free_disk_gib": disk.free / 1024.0**3,
        "available_memory_gib": memory.available / 1024.0**3,
        "total_memory_gib": memory.total / 1024.0**3,
    }
    minimum_disk = float(execution.get("minimum_free_disk_gib", 8.0))
    minimum_memory = float(execution.get("minimum_available_memory_gib", 7.16))
    if snapshot["free_disk_gib"] < minimum_disk:
        raise RuntimeError(
            f"Free disk {snapshot['free_disk_gib']:.2f} GiB is below {minimum_disk:.2f} GiB"
        )
    if snapshot["available_memory_gib"] < minimum_memory:
        raise RuntimeError(
            f"Available memory {snapshot['available_memory_gib']:.2f} GiB is below "
            f"{minimum_memory:.2f} GiB"
        )
    return snapshot


def _write_fit_checkpoint(
    root: Path,
    *,
    signal: str,
    channel_index: int,
    fit: Any,
    signature: str,
    elapsed_seconds: float,
) -> None:
    stem = root / signal / f"channel_{channel_index:02d}"
    arrays_path = stem.with_suffix(".npz")
    diagnostics_path = stem.with_suffix(".diagnostics.csv")
    metadata_path = stem.with_suffix(".json")
    names = tuple(fit.design_spec.fixed_column_names)
    arrays: dict[str, np.ndarray] = {
        "fixed_names": np.asarray(names),
        "fixed_maps": np.stack([fit.fixed_effects_maps[name][0] for name in names]),
        "ols_betas": np.stack([fit.ols_betas[name][0] for name in names]),
        "ols_t_values": np.stack([fit.ols_t_values[name][0] for name in names]),
        "random_effect_variance": fit.random_effect_variance_map[0],
        "residual_variance": fit.residual_variance_map[0],
        "ols_residual_variance": fit.ols_residual_variance[0],
        "marginal_eeg": fit.marginal_eeg[:, 0, :].astype(np.float32),
    }
    _atomic_npz(arrays_path, **arrays)
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = diagnostics_path.with_suffix(diagnostics_path.suffix + ".tmp")
    fit.feature_diagnostics.to_csv(temporary, index=False)
    os.replace(temporary, diagnostics_path)
    _atomic_json(
        metadata_path,
        {
            "signal": signal,
            "channel_index": channel_index,
            "signature": signature,
            "arrays_sha256": sha256_file(arrays_path),
            "diagnostics_sha256": sha256_file(diagnostics_path),
            "n_features": fit.convergence_summary.n_features,
            "n_failed": fit.convergence_summary.n_failed,
            "n_original_failures": int((~fit.feature_diagnostics["original_converged"]).sum()),
            "n_retry_successes": int(fit.feature_diagnostics["retry_succeeded"].sum()),
            "elapsed_seconds": elapsed_seconds,
            "peak_rss_gib": _peak_rss_gib(),
            "backend_metadata": fit.backend_metadata,
        },
    )


def _valid_fit_checkpoint(
    root: Path,
    *,
    signal: str,
    channel_index: int,
    signature: str,
    n_events: int,
    n_times: int,
) -> bool:
    stem = root / signal / f"channel_{channel_index:02d}"
    arrays_path = stem.with_suffix(".npz")
    diagnostics_path = stem.with_suffix(".diagnostics.csv")
    metadata_path = stem.with_suffix(".json")
    if not (arrays_path.is_file() and diagnostics_path.is_file() and metadata_path.is_file()):
        return False
    try:
        metadata = json.loads(metadata_path.read_text())
        if metadata["signature"] != signature or int(metadata["n_failed"]) != 0:
            return False
        if metadata["arrays_sha256"] != sha256_file(arrays_path):
            return False
        if metadata["diagnostics_sha256"] != sha256_file(diagnostics_path):
            return False
        with np.load(arrays_path, allow_pickle=False) as stored:
            return stored["marginal_eeg"].shape == (n_events, n_times)
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return False


def _load_signal_checkpoints(
    root: Path,
    signal: str,
    *,
    n_events: int,
    n_channels: int,
    n_times: int,
) -> tuple[np.ndarray, dict[str, np.ndarray], pd.DataFrame]:
    marginal = np.empty((n_events, n_channels, n_times), dtype=np.float32)
    fixed: dict[str, np.ndarray] = {}
    ols_beta: dict[str, np.ndarray] = {}
    ols_t: dict[str, np.ndarray] = {}
    random_variance = np.empty((n_channels, n_times))
    residual_variance = np.empty((n_channels, n_times))
    ols_residual_variance = np.empty((n_channels, n_times))
    diagnostics: list[pd.DataFrame] = []
    for channel_index in range(n_channels):
        stem = root / signal / f"channel_{channel_index:02d}"
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as stored:
            names = tuple(str(value) for value in stored["fixed_names"])
            for prefix, destination in (
                ("fixed_maps", fixed), ("ols_betas", ols_beta), ("ols_t_values", ols_t)
            ):
                for name, values in zip(names, stored[prefix]):
                    destination.setdefault(name, np.empty((n_channels, n_times)))[channel_index] = values
            marginal[:, channel_index] = stored["marginal_eeg"]
            random_variance[channel_index] = stored["random_effect_variance"]
            residual_variance[channel_index] = stored["residual_variance"]
            ols_residual_variance[channel_index] = stored["ols_residual_variance"]
        table = pd.read_csv(stem.with_suffix(".diagnostics.csv"))
        table["channel"] = channel_index
        table.insert(0, "signal", signal)
        diagnostics.append(table)
    maps: dict[str, np.ndarray] = {
        "random_intercept_variance": random_variance,
        "residual_variance": residual_variance,
        "marginal_ols_residual_variance": ols_residual_variance,
    }
    maps.update({f"mixed_lmm_coefficient__{name}": value for name, value in fixed.items()})
    maps.update({f"marginal_ols_coefficient__{name}": value for name, value in ols_beta.items()})
    maps.update({f"marginal_ols_t__{name}": value for name, value in ols_t.items()})
    return marginal, maps, pd.concat(diagnostics, ignore_index=True)


def prepare_effect_arrays(
    marginal_eeg: np.ndarray,
    design_matrix: np.ndarray,
    column_names: list[str],
    effect: str,
    *,
    node_chunk: int = 512,
) -> dict[str, Any]:
    """Residualize one effect and marginalized EEG using bounded memory."""

    effect_index = column_names.index(effect)
    reduced = [index for index in range(len(column_names)) if index != effect_index]
    x_reduced = design_matrix[:, reduced]
    x_pinv = np.linalg.pinv(x_reduced)
    effect_values = design_matrix[:, effect_index]
    effect_residualized = effect_values - x_reduced @ (x_pinv @ effect_values)
    effect_ss = float(effect_residualized @ effect_residualized)
    if np.isclose(effect_ss, 0):
        raise ValueError(f"No residualized variation for {effect}")
    n_events, n_channels, n_times = marginal_eeg.shape
    y = marginal_eeg.reshape(n_events, n_channels * n_times)
    residualized = np.empty(y.shape, dtype=np.float64)
    for start in range(0, y.shape[1], node_chunk):
        stop = min(start + node_chunk, y.shape[1])
        block = y[:, start:stop]
        residualized[:, start:stop] = block - x_reduced @ (x_pinv @ block)
    degrees_of_freedom = int(n_events - np.linalg.matrix_rank(design_matrix))
    return {
        "y_residualized": residualized,
        "effect_residualized": effect_residualized,
        "effect_sum_squares": effect_ss,
        "degrees_of_freedom": degrees_of_freedom,
    }


def batched_permuted_t_statistics(
    y_residualized: np.ndarray,
    effect_residualized: np.ndarray,
    effect_sum_squares: float,
    degrees_of_freedom: int,
    schedules: np.ndarray,
) -> np.ndarray:
    """Compute installed-lmeEEG row-permutation t maps without materializing cubes."""

    schedules = np.asarray(schedules, dtype=np.int64)
    weights = np.empty((len(schedules), len(effect_residualized)), dtype=np.float64)
    for row_index, permutation in enumerate(schedules):
        weights[row_index, permutation] = effect_residualized
    cross_products = weights @ y_residualized
    beta = cross_products / effect_sum_squares
    y_sum_squares = np.sum(y_residualized * y_residualized, axis=0)
    residual_ss = np.maximum(
        y_sum_squares[None, :] - cross_products * cross_products / effect_sum_squares,
        0.0,
    )
    standard_error = np.sqrt(
        (residual_ss / degrees_of_freedom) / effect_sum_squares
    )
    return np.divide(
        beta,
        standard_error,
        out=np.zeros_like(beta),
        where=standard_error > 0,
    )


def _result_rows(
    signal: str,
    maps: Mapping[str, np.ndarray],
    channel_names: tuple[str, ...],
    times: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for effect in TESTED_TERMS:
        p = maps[f"joint_corrected_p__{effect}"]
        location = np.unravel_index(int(np.argmin(p)), p.shape)
        detected = p <= 0.05
        detected_channels = np.flatnonzero(detected.any(axis=1))
        detected_times = np.flatnonzero(detected.any(axis=0))
        rows.append(
            {
                "label": "exploratory",
                "predictor": effect,
                "signal": signal,
                "minimum_joint_corrected_p": float(p[location]),
                "minimum_p_channel": channel_names[location[0]],
                "minimum_p_time_s": float(times[location[1]]),
                "minimum_p_observed_t": float(maps[f"observed_t__{effect}"][location]),
                "minimum_p_coefficient": float(
                    maps[f"marginal_ols_coefficient__{effect}"][location]
                ),
                "detected_nodes_p_le_0_05": int(detected.sum()),
                "detected_channel_count": int(len(detected_channels)),
                "detected_channels": ";".join(channel_names[index] for index in detected_channels),
                "detected_time_start_s": (
                    float(times[detected_times[0]]) if len(detected_times) else np.nan
                ),
                "detected_time_stop_s": (
                    float(times[detected_times[-1]]) if len(detected_times) else np.nan
                ),
            }
        )
    return rows


def _plot_results(output_root: Path, rows: pd.DataFrame, signal_maps: Mapping[str, Mapping[str, np.ndarray]], times: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(6, 2, figsize=(13, 18), constrained_layout=True)
    for row_index, (signal, effect) in enumerate(
        (signal, effect) for effect in TESTED_TERMS for signal in SIGNALS
    ):
        maps = signal_maps[signal]
        t_values = maps[f"observed_t__{effect}"]
        p_values = maps[f"joint_corrected_p__{effect}"]
        limit = max(float(np.nanmax(np.abs(t_values))), 1e-6)
        axes[row_index, 0].imshow(
            t_values, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit,
            extent=[times[0], times[-1], 0, t_values.shape[0]],
        )
        axes[row_index, 1].imshow(
            -np.log10(p_values), aspect="auto", origin="lower", cmap="viridis", vmin=0,
            extent=[times[0], times[-1], 0, p_values.shape[0]],
        )
        axes[row_index, 0].set_title(f"{effect} × {signal}: t")
        axes[row_index, 1].set_title(f"{effect} × {signal}: −log10 joint p")
        for axis in axes[row_index]:
            axis.set_xlabel("Time before event (s)")
            axis.set_ylabel("Channel index")
    figure.suptitle("Exploratory subject-intercept lmeEEG; joint TFCE family", fontsize=15)
    figure.savefig(output_root / "exploratory_joint_tfce_overview.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ordered = rows.sort_values(["predictor", "signal"])
    axis.barh(
        ordered["predictor"] + " × " + ordered["signal"],
        -np.log10(ordered["minimum_joint_corrected_p"]),
    )
    axis.axvline(-np.log10(0.05), color="red", linestyle="--", linewidth=1)
    axis.set_xlabel("−log10 minimum joint corrected p")
    axis.set_title("Exploratory results (not a final testing domain)")
    figure.savefig(output_root / "exploratory_minimum_p_summary.png", dpi=160)
    plt.close(figure)


def run_resumable_exploratory_analysis(config_path: Path) -> dict[str, Any]:
    """Run or resume the exact approved cohort analysis."""

    started = time.monotonic()
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError(f"Configuration role must be {ROLE}")
    execution = _require_mapping(config.get("execution"), "execution")
    if execution.get("mode") != "cohort_resumable":
        raise ValueError("execution.mode must be cohort_resumable")
    output_root = Path(execution["output_dir"])
    preflight = _preflight(output_root, execution)
    output_root.mkdir(parents=True, exist_ok=True)
    lock = output_root / ".active.lock"
    _acquire_lock(lock)
    try:
        manifest_path = Path(execution["input_manifest"])
        bundle = load_input_bundle(manifest_path, require_analysis_ready=True)
        validate_approved_settings(bundle, config)
        if len(bundle.channel_names) != 64:
            raise ValueError(f"Expected 64 channels, got {len(bundle.channel_names)}")
        scaled_metadata, scaling = scale_continuous_predictors(bundle.metadata)
        variable_types = {term: "numeric" for term in FIXED_TERMS}
        variable_types["subject_id"] = "group"
        from lmeeeg.core.design import build_design_spec

        design = build_design_spec(scaled_metadata, FORMULA, variable_types)
        input_signature = sha256_json(
            {
                "config_sha256": sha256_file(config_path),
                "manifest_sha256": sha256_file(manifest_path),
                "input_hashes": bundle.input_hashes,
                "event_ids_sha256": sha256_json(list(bundle.event_ids)),
            }
        )
        state_path = output_root / "run_state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get("input_signature") != input_signature:
                raise RuntimeError("Existing checkpoint signature differs from current inputs")
            if state.get("status") == "complete":
                return json.loads((output_root / "provenance.json").read_text())
        else:
            state = {
                "status": "running",
                "started_at": datetime.now(UTC).isoformat(),
                "input_signature": input_signature,
                "preflight": preflight,
                "completed_fit_channels": [],
                "completed_null_families": [],
            }
            _atomic_json(state_path, state)
            shutil.copy2(config_path, output_root / "configuration.yaml")
            shutil.copy2(manifest_path, output_root / "input_manifest.yaml")

        inference = _require_mapping(config.get("inference"), "inference")
        if int(inference["n_resamples"]) != 1000:
            raise ValueError("Approved exploratory cohort requires 1,000 resamples")
        if inference.get("correction_family") != "joint_2_predictors_3_signals_channels_times":
            raise ValueError("Correction family is not the approved joint family")
        n_resamples = 1000
        schedules = shared_within_subject_schedules(
            scaled_metadata["subject_id"], n_resamples=n_resamples, seed=int(inference["seed"])
        )
        schedule_path = output_root / "shared_permutation_schedule.npz"
        if schedule_path.exists():
            with np.load(schedule_path, allow_pickle=False) as stored:
                if not np.array_equal(stored["indices"], schedules):
                    raise RuntimeError("Saved shared permutation schedule differs")
        else:
            _atomic_npz(schedule_path, indices=schedules)

        spatial, adjacency_metadata = build_spatial_adjacency(
            bundle.channel_names, _require_mapping(config.get("adjacency"), "adjacency")
        )
        time_masks = _require_mapping(config.get("statistical_time_masks"), "statistical_time_masks")
        time_indices = {
            signal: _time_indices(bundle.epoch_time_seconds, time_masks[signal]) for signal in SIGNALS
        }
        for signal, indices in time_indices.items():
            if len(indices) != 128:
                raise ValueError(f"{signal} statistical domain has {len(indices)} not 128 samples")
        if any(not np.array_equal(time_indices[SIGNALS[0]], time_indices[s]) for s in SIGNALS[1:]):
            raise ValueError("Statistical time domains are not identical")
        indices = time_indices[SIGNALS[0]]
        times = bundle.epoch_time_seconds[indices]
        prepared_adjacency = _prepare_tfce_adjacency(
            spatial, n_channels=64, n_times=len(indices)
        )
        threshold_spec = _require_mapping(inference.get("tfce_threshold"), "tfce_threshold")
        threshold = {"start": float(threshold_spec["start"]), "step": float(threshold_spec["step"])}
        retries = tuple(_require_mapping(config.get("model"), "model").get("optimizer_retries", ("powell", "cg")))
        checkpoints = output_root / "checkpoints" / "observed_fits"
        all_diagnostics: list[pd.DataFrame] = []
        signal_maps: dict[str, dict[str, np.ndarray]] = {}
        family_null_paths: dict[tuple[str, str], Path] = {}
        null_chunk = int(execution.get("null_checkpoint_chunk", 10))

        for signal_index, signal in enumerate(SIGNALS):
            fit_signature = sha256_json(
                {"input": input_signature, "signal": signal, "times": indices.tolist(), "retries": retries}
            )
            for channel_index in range(64):
                if _valid_fit_checkpoint(
                    checkpoints, signal=signal, channel_index=channel_index,
                    signature=fit_signature, n_events=len(bundle.metadata), n_times=128,
                ):
                    continue
                fit_started = time.monotonic()
                eeg = bundle.adjusted[signal_index, :, channel_index : channel_index + 1, :][..., indices]
                if not np.all(np.isfinite(eeg)):
                    raise RuntimeError(f"Nonfinite adjusted data at {signal}/channel {channel_index}")
                fit = fit_preliminary_lmeeeg(
                    eeg,
                    scaled_metadata,
                    grouping_terms=("subject_id",),
                    optimizer_retries=retries,
                )
                _write_fit_checkpoint(
                    checkpoints, signal=signal, channel_index=channel_index, fit=fit,
                    signature=fit_signature, elapsed_seconds=time.monotonic() - fit_started,
                )
                if fit.convergence_summary.n_failed:
                    state["status"] = "observed_fit_failure"
                    state["failed_signal"] = signal
                    state["failed_channel_index"] = channel_index
                    _atomic_json(state_path, state)
                    raise RuntimeError(f"Unresolved observed fits at {signal}/channel {channel_index}")
                key = f"{signal}/channel_{channel_index:02d}"
                if key not in state["completed_fit_channels"]:
                    state["completed_fit_channels"].append(key)
                state["peak_rss_gib"] = _peak_rss_gib()
                state["updated_at"] = datetime.now(UTC).isoformat()
                _atomic_json(state_path, state)

            marginal, maps, diagnostics = _load_signal_checkpoints(
                checkpoints, signal, n_events=len(bundle.metadata), n_channels=64, n_times=128
            )
            if not diagnostics["converged"].astype(bool).all():
                raise RuntimeError(f"Checkpointed observed fit includes unresolved {signal} nodes")
            all_diagnostics.append(diagnostics)
            maps["channel_names"] = np.asarray(bundle.channel_names)
            maps["time_seconds"] = times
            for effect in TESTED_TERMS:
                prepared = prepare_effect_arrays(
                    marginal, design.fixed_design_matrix, design.fixed_column_names, effect
                )
                from lmeeeg.backends.correction._regression import compute_effect_t_statistics

                observed_t = compute_effect_t_statistics(**prepared).reshape(64, 128)
                observed_tfce = mne_two_sided_tfce(
                    observed_t, prepared_adjacency=prepared_adjacency, threshold=threshold
                )
                maps[f"observed_t__{effect}"] = observed_t
                maps[f"observed_tfce__{effect}"] = observed_tfce
                family_path = output_root / "checkpoints" / "null_maxima" / f"{signal}__{effect}.npy"
                family_null_paths[(signal, effect)] = family_path
                if family_path.exists():
                    maxima = np.load(family_path)
                    if maxima.shape != (n_resamples,):
                        raise RuntimeError(f"Malformed null checkpoint {family_path}")
                else:
                    maxima = np.full(n_resamples, np.nan)
                missing = np.flatnonzero(~np.isfinite(maxima))
                start_at = int(missing[0]) if len(missing) else n_resamples
                if len(missing) and not np.array_equal(missing, np.arange(start_at, n_resamples)):
                    raise RuntimeError(f"Null checkpoint has a non-contiguous gap: {family_path}")
                for start_index in range(start_at, n_resamples, null_chunk):
                    stop_index = min(start_index + null_chunk, n_resamples)
                    t_batch = batched_permuted_t_statistics(
                        schedules=schedules[start_index:stop_index], **prepared
                    )
                    for within, statistic in enumerate(t_batch):
                        tfce = mne_two_sided_tfce(
                            statistic.reshape(64, 128),
                            prepared_adjacency=prepared_adjacency,
                            threshold=threshold,
                        )
                        maxima[start_index + within] = float(np.max(np.abs(tfce)))
                    _atomic_npy(family_path, maxima)
                    state["updated_at"] = datetime.now(UTC).isoformat()
                    state["null_progress"] = {
                        "signal": signal, "effect": effect, "completed": stop_index
                    }
                    state["peak_rss_gib"] = _peak_rss_gib()
                    _atomic_json(state_path, state)
                family_key = f"{signal}/{effect}"
                if family_key not in state["completed_null_families"]:
                    state["completed_null_families"].append(family_key)
                del prepared
            signal_maps[signal] = maps
            del marginal

        joint_null = np.max(
            np.stack([np.load(family_null_paths[(signal, effect)]) for signal in SIGNALS for effect in TESTED_TERMS]),
            axis=0,
        )
        _atomic_npy(output_root / "joint_null_maxima.npy", joint_null)
        summary_rows: list[dict[str, Any]] = []
        for signal in SIGNALS:
            maps = signal_maps[signal]
            for effect in TESTED_TERMS:
                tfce = maps[f"observed_tfce__{effect}"]
                maps[f"joint_corrected_p__{effect}"] = (
                    1 + np.sum(joint_null[:, None, None] >= np.abs(tfce)[None], axis=0)
                ) / (n_resamples + 1)
            _atomic_npz(output_root / f"exploratory_maps__{signal}.npz", **maps)
            summary_rows.extend(_result_rows(signal, maps, bundle.channel_names, times))

        diagnostics = pd.concat(all_diagnostics, ignore_index=True)
        diagnostics.to_csv(output_root / "fit_diagnostics.csv", index=False)
        result_table = pd.DataFrame(summary_rows)
        result_table.to_csv(output_root / "exploratory_result_summary.csv", index=False)
        retained = (
            bundle.metadata.groupby(["dyad_id", "subject_id"], dropna=False)
            .size().rename("retained_events").reset_index()
        )
        retained.to_csv(output_root / "retained_event_counts.csv", index=False)
        _plot_results(output_root, result_table, signal_maps, times)

        elapsed = time.monotonic() - started
        provenance = {
            "role": ROLE,
            "status": "complete_exploratory",
            "label": "exploratory",
            "input_signature": input_signature,
            "input_manifest": str(manifest_path.resolve()),
            "input_hashes": bundle.input_hashes,
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "formula": FORMULA,
            "estimation": "REML",
            "random_effects": "subject_id random intercept only",
            "dyad_metadata_retained_not_modelled": True,
            "predictor_scaling": {
                "method": "fixed global centring and population-SD scaling across retained events",
                "constants": {name: asdict(value) for name, value in scaling.items()},
            },
            "signals": list(SIGNALS),
            "tested_terms": list(TESTED_TERMS),
            "nodes_per_family": 64 * 128,
            "n_events": len(bundle.metadata),
            "n_subjects": int(bundle.metadata["subject_id"].nunique()),
            "n_resamples": n_resamples,
            "seed": int(inference["seed"]),
            "shared_schedule_sha256": sha256_file(schedule_path),
            "null_construction": (
                "Within-subject row permutation of reduced-model residualized marginalized EEG; "
                "the LMM is not refit per resample, matching the implemented lmeEEG procedure."
            ),
            "tfce": {
                "two_sided": True,
                "threshold": threshold,
                "adjacency": adjacency_metadata,
                "correction_scope": "joint across 2 predictors × 3 signals × 64 channels × 128 times",
                "monte_carlo_minimum_p": 1 / 1001,
            },
            "optimizer_policy": {
                "primary": "lbfgs",
                "bounded_failed_node_retries": list(retries),
                "model_and_estimation_unchanged": True,
            },
            "runtime": {
                "elapsed_seconds": elapsed,
                "peak_rss_gib": _peak_rss_gib(),
                "output_storage_gib": _directory_size_gib(output_root),
                "preflight": preflight,
                "software": runtime_audit(),
            },
            "limitations": [
                "Exploratory analysis; provisional corrected p-values.",
                "Subject random intercept only; dyad and random slopes are not modelled.",
                "Within-subject row shuffles do not preserve run, epoch-overlap, or serial dependence.",
                "No map may be used to choose a final domain or a selected-window follow-up test.",
            ],
        }
        _atomic_json(output_root / "provenance.json", provenance)
        summary = {
            "status": "complete_exploratory",
            "label": "exploratory",
            "participants": int(bundle.metadata["subject_id"].nunique()),
            "retained_events": len(bundle.metadata),
            "signals": 3,
            "tested_predictors": 2,
            "channels": 64,
            "tested_times": 128,
            "resamples": 1000,
            "unresolved_fit_nodes": int((~diagnostics["converged"].astype(bool)).sum()),
            "original_optimizer_failures": int((~diagnostics["original_converged"].astype(bool)).sum()),
            "retry_successes": int(diagnostics["retry_succeeded"].astype(bool).sum()),
            "minimum_joint_corrected_p": float(result_table["minimum_joint_corrected_p"].min()),
            "elapsed_seconds": elapsed,
            "peak_rss_gib": _peak_rss_gib(),
            "output_storage_gib": _directory_size_gib(output_root),
        }
        _atomic_json(output_root / "summary.json", summary)
        lines = [
            "# Exploratory Stream D lmeEEG results",
            "",
            "These results are **exploratory** and do not define a final testing domain.",
            "",
            result_table.to_markdown(index=False),
            "",
            "Joint two-sided TFCE correction spans both predictors, all three signals, all 64 channels, and all 128 tested times.",
            "",
        ]
        (output_root / "report.md").write_text("\n".join(lines))
        state.update(
            {
                "status": "complete",
                "completed_at": datetime.now(UTC).isoformat(),
                "elapsed_seconds": elapsed,
                "peak_rss_gib": _peak_rss_gib(),
            }
        )
        _atomic_json(state_path, state)
        return provenance
    except Exception as error:
        if (output_root / "run_state.json").exists():
            state = json.loads((output_root / "run_state.json").read_text())
            if state.get("status") not in {"observed_fit_failure", "complete"}:
                state["status"] = "interrupted_or_failed_resumable"
            state["last_error"] = f"{type(error).__name__}: {error}"
            state["updated_at"] = datetime.now(UTC).isoformat()
            state["peak_rss_gib"] = _peak_rss_gib()
            _atomic_json(output_root / "run_state.json", state)
        raise
    finally:
        lock.unlink(missing_ok=True)
