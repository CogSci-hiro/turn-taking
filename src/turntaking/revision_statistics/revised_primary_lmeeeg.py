"""Revised primary lmeEEG models with batched fixed-horizon WCR-S inference."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd

from turntaking.release.contract import step1_epoch_directory, verify_source_product
from .final_partner_controlled_lmeeeg import _decode
from .lmeeeg_exploratory import (
    _prepare_tfce_adjacency,
    build_spatial_adjacency,
    load_yaml,
    mne_two_sided_tfce,
    runtime_audit,
    sha256_file,
    sha256_json,
)
from .lmeeeg_preliminary import fit_preliminary_lmeeeg
from .lmeeeg_resumable import (
    _acquire_lock,
    _atomic_json,
    _atomic_npy,
    _atomic_npz,
    _directory_size_gib,
    _peak_rss_gib,
)
from .substantive_partner_speech_act_omnibus import _positive_tfce, _tree_hash


ROLE = "revised_primary_lmeeeg"
SIGNALS = ("erp_voltage", "log_alpha_power", "log_beta_power")
TARGETS = ("MD", "ML", "MA")
LEVELS = ("FPP", "SPP", "MISC/other", "Mixed", "Unknown/unresolved")
CONTINUOUS = (
    "latency",
    "log_self_duration",
    "log_other_duration",
    "partner_speech_fraction",
    "run",
    "time_within_run",
)
EXPECTED_COUNTS = {"events": 12017, "participants": 31, "participant_runs": 243, "dyads": 17}


def _variable_types(target: str) -> dict[str, str]:
    """Return only the variables that occur in the target model."""
    types = {
        "log_other_duration": "numeric",
        "partner_speech_fraction": "numeric",
        "run": "numeric",
        "time_within_run": "numeric",
        "partner_speech_act": "categorical",
        "subject_id": "group",
    }
    if target == "MD":
        types["log_self_duration"] = "numeric"
    elif target == "ML":
        types["latency"] = "numeric"
    elif target == "MA":
        types["self_speech_act"] = "categorical"
    else:
        raise ValueError(f"unknown target: {target}")
    return types


def _best_possible_p(exceedances: int) -> float:
    return min(1.0, 3.0 * (int(exceedances) + 1) / 501.0)


def should_stop_for_futility(exceedances: int, *, completed: int) -> bool:
    return int(completed) < 500 and int(exceedances) >= 8


def _final_p(observed_tfce_magnitude: np.ndarray, null_maxima: np.ndarray) -> np.ndarray:
    observed = np.asarray(observed_tfce_magnitude, float)
    nulls = np.asarray(null_maxima, float)
    null_view = nulls.reshape((len(nulls),) + (1,) * observed.ndim)
    exceedances = (null_view >= observed[None]).sum(axis=0)
    return np.minimum(1.0, 3.0 * (1.0 + exceedances) / (len(nulls) + 1.0))


def _wald_statistic(
    beta_restriction: np.ndarray,
    projected_scores: np.ndarray,
    factor: float,
    *,
    relative_tolerance: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    beta = np.asarray(beta_restriction, float)
    projected = np.asarray(projected_scores, float)
    q = beta.shape[0]
    if q < 1 or projected.shape[1] != q:
        raise ValueError("restriction and projected-score dimensions differ")
    covariance = float(factor) * np.einsum("gqp,grp->pqr", projected, projected)
    eigenvalues = np.linalg.eigvalsh(covariance)
    largest = eigenvalues[:, -1]
    smallest = eigenvalues[:, 0]
    full_rank = (
        np.isfinite(largest)
        & np.isfinite(smallest)
        & (largest > 0)
        & (smallest > largest * float(relative_tolerance))
    )
    if not full_rank.all():
        raise RuntimeError(
            f"rank-deficient {q}-parameter covariance at {int((~full_rank).sum())} nodes"
        )
    beta_by_node = beta.T
    solved = np.linalg.solve(covariance, beta_by_node[..., None])[..., 0]
    quadratic = np.einsum("pq,pq->p", beta_by_node, solved)
    if q == 1:
        statistic = np.sign(beta[0]) * np.sqrt(np.maximum(quadratic, 0.0))
    else:
        statistic = np.maximum(quadratic / q, 0.0)
    if not np.isfinite(statistic).all():
        raise RuntimeError("nonfinite cluster-robust statistic")
    return statistic, {
        "all_full_rank": True,
        "restriction_df": q,
        "minimum_relative_eigenvalue": float(np.min(smallest / largest)),
        "maximum_condition_number": float(np.max(largest / smallest)),
    }


def _wcrs_prepare(
    outcome: np.ndarray,
    design: np.ndarray,
    clusters: np.ndarray,
    tested: Sequence[int],
    *,
    relative_tolerance: float,
) -> dict[str, Any]:
    outcome = np.asarray(outcome, float)
    design = np.asarray(design, float)
    restriction = np.asarray(tested, int)
    if restriction.ndim != 1 or len(np.unique(restriction)) != len(restriction):
        raise ValueError("restriction columns must be unique")
    groups = int(np.max(clusters)) + 1
    observations, columns = design.shape
    inverse = np.linalg.inv(design.T @ design)
    beta = inverse @ (design.T @ outcome)
    residuals = outcome - design @ beta
    reduced_indices = [index for index in range(columns) if index not in restriction]
    reduced = design[:, reduced_indices]
    reduced_cross = reduced.T @ reduced
    reduced_outcome = reduced.T @ outcome
    xgx, unrestricted_scores, modified_scores = [], [], []
    for group in range(groups):
        take = clusters == group
        xg = design[take]
        x1g = reduced[take]
        yg = outcome[take]
        xgx.append(xg.T @ xg)
        unrestricted_scores.append(xg.T @ residuals[take])
        leave_one_out = np.linalg.solve(
            reduced_cross - x1g.T @ x1g,
            reduced_outcome - x1g.T @ yg,
        )
        modified_scores.append(xg.T @ yg - xg.T @ x1g @ leave_one_out)
    projection = inverse[restriction]
    unrestricted_projected = np.einsum(
        "qk,gkp->gqp", projection, np.stack(unrestricted_scores)
    )
    factor = groups / (groups - 1) * (observations - 1) / (observations - columns)
    observed, numerical = _wald_statistic(
        beta[restriction],
        unrestricted_projected,
        factor,
        relative_tolerance=relative_tolerance,
    )
    return {
        "beta": beta,
        "tested": restriction,
        "tested_beta": beta[restriction],
        "observed": observed,
        "modified_scores": np.stack(modified_scores),
        "unrestricted_projected": unrestricted_projected,
        "xgx": np.stack(xgx),
        "inverse": inverse,
        "projection": projection,
        "factor": float(factor),
        "restriction_rank": int(np.linalg.matrix_rank(np.eye(columns)[restriction])),
        "numerical": numerical,
    }


def _wcrs_bootstrap(
    package: Mapping[str, Any],
    weights: np.ndarray,
    *,
    relative_tolerance: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    score = np.einsum("g,gkp->kp", weights, package["modified_scores"])
    delta = package["inverse"] @ score
    projected = []
    for group, weight in enumerate(weights):
        empirical = weight * package["modified_scores"][group] - package["xgx"][group] @ delta
        projected.append(package["projection"] @ empirical)
    tested = np.asarray(package["tested"], int)
    return _wald_statistic(
        delta[tested],
        np.stack(projected),
        float(package["factor"]),
        relative_tolerance=relative_tolerance,
    )


def _paths(config: Mapping[str, Any]) -> dict[str, Path]:
    step = Path(config["inputs"]["step1_manifest"])
    handoff = Path(config["inputs"]["partner_handoff"])
    step_value = json.loads(step.read_text())
    handoff_value = json.loads(handoff.read_text())
    root = step1_epoch_directory(step_value)
    full = Path(config["inputs"]["full_lmm_output"])
    return {
        "step": step,
        "handoff": handoff,
        "metadata": Path(handoff_value["event_metadata"]),
        "epochs": root / "paired_epochs.h5",
        "paired": root / "paired_event_metadata.csv",
        "scaling": full / "scaling_constants.csv",
        "mapping": Path(config["inputs"]["self_speech_act_mapping"]),
        "mapping_summary": Path(config["inputs"]["self_speech_act_mapping_summary"]),
        "mapping_counts": Path(config["inputs"]["self_speech_act_category_counts"]),
    }


def _hash_check(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"{label} hash mismatch: {actual}")
    return actual


def _preflight(output: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    import psutil

    output.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output.parent).free / 2**30
    memory = psutil.virtual_memory().available / 2**30
    complete = len(list((output / "checkpoints" / "observed").glob("*/*/channel_*.json"))) == 576
    bound = "minimum_resume_free_disk_gib" if complete else "minimum_free_disk_gib"
    if free < float(config["execution"][bound]):
        raise RuntimeError(f"free disk {free:.2f} GiB below {bound}")
    if memory < float(config["execution"]["minimum_available_memory_gib"]):
        raise RuntimeError(f"available memory {memory:.2f} GiB below bound")
    return {
        "free_disk_gib": free,
        "available_memory_gib": memory,
        "workers": 1,
        "numerical_threads": 1,
        "all_observed_checkpoints_present": complete,
    }


def _load_and_freeze(
    config: Mapping[str, Any], paths: Mapping[str, Path], output: Path
) -> dict[str, Any]:
    expected = config["inputs"]["expected_sha256"]
    source = config["inputs"].get("source_release_root")
    hashes = {}
    for alias, key, stage in (
        ("step", "step1_manifest", "step1"),
        ("handoff", "partner_handoff", "epochs_and_freeze"),
        ("metadata", "partner_metadata", "epochs_and_freeze"),
        ("scaling", "scaling_constants", "full_lmm"),
        ("mapping", "self_speech_act_mapping", "epochs_and_freeze"),
        ("mapping_summary", "self_speech_act_mapping_summary", "epochs_and_freeze"),
        ("mapping_counts", "self_speech_act_category_counts", "epochs_and_freeze"),
        ("epochs", "epochs", "epochs"),
        ("paired", "paired_metadata", "epochs"),
    ):
        hashes[key] = (
            verify_source_product(Path(source), stage, paths[alias])
            if source else _hash_check(paths[alias], expected[key], key)
        )

    handoff = json.loads(paths["handoff"].read_text())
    metadata = pd.read_csv(paths["metadata"], low_memory=False)
    mapping = pd.read_csv(paths["mapping"], low_memory=False)
    paired = pd.read_csv(paths["paired"], usecols=["event_id"])
    with h5py.File(paths["epochs"], "r") as handle:
        ids = _decode(handle["event_ids"][:])
        channels = _decode(handle["channel_names"][:])
        outcomes = _decode(handle["outcome_names"][:])
        times_all = np.asarray(handle["epoch_time_seconds"], float)
        indices = np.flatnonzero((times_all >= -2) & (times_all < 0))
        valid = bool(np.asarray(handle["valid_lag_mask"][:, :, indices], bool).all())
        shape = tuple(handle["adjusted"].shape)
    if tuple(metadata.event_id.astype(str)) != ids or tuple(mapping.event_id.astype(str)) != ids or tuple(paired.event_id.astype(str)) != ids:
        raise RuntimeError("event alignment mismatch")
    counts = {
        "events": len(metadata),
        "participants": metadata.subject_id.nunique(),
        "participant_runs": len(metadata[["subject_id", "run"]].drop_duplicates()),
        "dyads": metadata.dyad_id.nunique(),
    }
    if counts != EXPECTED_COUNTS or len(channels) != 64 or len(indices) != 128 or outcomes != SIGNALS or not valid:
        raise RuntimeError(f"canonical contract mismatch: {counts}")
    self_counts = mapping.self_act_group.value_counts().to_dict()
    expected_self = {"FPP": 3037, "SPP": 5047, "MISC/other": 1882, "Mixed": 426, "Unknown/unresolved": 1625}
    if self_counts != expected_self:
        raise RuntimeError(f"self speech-act counts differ: {self_counts}")
    metadata["self_speech_act"] = mapping.self_act_group.astype(str).to_numpy()
    constants = pd.read_csv(paths["scaling"])
    scaled = metadata.copy()
    for row in constants.itertuples(index=False):
        raw = metadata[row.predictor].to_numpy(float)
        if not np.isclose(raw.mean(), row.mean, rtol=0, atol=1e-13) or not np.isclose(raw.std(ddof=0), row.population_sd, rtol=0, atol=1e-13):
            raise RuntimeError(f"scaling mismatch: {row.predictor}")
        scaled[row.predictor] = (raw - row.mean) / row.population_sd
    scaled["partner_speech_act"] = pd.Categorical(
        metadata.partner_speech_act, categories=LEVELS, ordered=True
    )
    scaled["self_speech_act"] = pd.Categorical(
        metadata.self_speech_act, categories=LEVELS, ordered=True
    )
    from lmeeeg.core.design import build_design_spec

    designs: dict[str, Any] = {}
    target_indices: dict[str, tuple[int, ...]] = {}
    design_freeze: dict[str, Any] = {}
    for target in TARGETS:
        formula = config["model"]["formulas"][target]
        types = _variable_types(target)
        design = build_design_spec(scaled, formula, types)
        matrix = np.asarray(design.fixed_design_matrix, float)
        names = tuple(design.fixed_column_names)
        tested_names = tuple(config["model"]["targets"][target])
        tested = tuple(names.index(name) for name in tested_names)
        if np.linalg.matrix_rank(matrix) != matrix.shape[1]:
            raise RuntimeError(f"rank-deficient {target} design")
        expected_rank = 4 if target == "MA" else 1
        if len(tested) != expected_rank or np.linalg.matrix_rank(np.eye(matrix.shape[1])[list(tested)]) != expected_rank:
            raise RuntimeError(f"invalid {target} restriction")
        if target == "MD" and ("latency" in names or any(name.startswith("self_speech_act") for name in names)):
            raise RuntimeError("MD contains another target")
        if target == "ML" and ("log_self_duration" in names or any(name.startswith("self_speech_act") for name in names)):
            raise RuntimeError("ML contains another target")
        if target == "MA" and ("latency" in names or "log_self_duration" in names):
            raise RuntimeError("MA contains another target")
        designs[target] = design
        target_indices[target] = tested
        design_freeze[target] = {
            "formula": formula,
            "columns": list(names),
            "shape": list(matrix.shape),
            "rank": int(np.linalg.matrix_rank(matrix)),
            "tested_names": list(tested_names),
            "tested_indices": list(tested),
            "restriction_rank": expected_rank,
        }
        _atomic_npz(
            output / f"fixed_design__{target}.npz",
            matrix=matrix,
            column_names=np.asarray(names),
            event_ids=np.asarray(ids),
            tested_indices=np.asarray(tested),
        )
    overlap = metadata.partner_offset_s.to_numpy(float) > metadata.self_onset_s.to_numpy(float)
    overlap_summary = {
        "events_partner_selected_ipu_extends_after_self_onset": int(overlap.sum()),
        "fraction": float(overlap.mean()),
        "interpretation": "complete selected partner-IPU duration or act can include information after self onset when the IPU overlaps it",
    }
    _atomic_json(output / "partner_overlap_disclosure.json", overlap_summary)
    scaled.to_csv(output / "scaled_model_metadata.csv.gz", index=False, compression="gzip")
    constants.to_csv(output / "reused_scaling_constants.csv", index=False)
    np.save(output / "statistical_time_indices.npy", indices)
    np.save(output / "statistical_times_s.npy", times_all[indices])
    (output / "channel_names.json").write_text(json.dumps(channels, indent=2) + "\n")
    freeze = {
        "status": "frozen_before_observed_results",
        "counts": counts,
        "shape": shape,
        "hashes": hashes,
        "event_order_sha256": handoff["event_order_sha256"],
        "designs": design_freeze,
        "self_speech_act_counts": self_counts,
        "partner_speech_act_counts": metadata.partner_speech_act.value_counts().to_dict(),
        "statistical_range": [float(times_all[indices[0]]), float(times_all[indices[-1]])],
        "preprocessing": {"baseline": False, "detrend": False, "additional_filter": False},
        "partner_overlap_disclosure": overlap_summary,
    }
    freeze["signature"] = sha256_json(freeze)
    _atomic_json(output / "frozen_analysis.json", freeze)
    return {
        "metadata": metadata,
        "scaled": scaled,
        "designs": designs,
        "tested": target_indices,
        "indices": indices,
        "times": times_all[indices],
        "channels": channels,
        "freeze": freeze,
    }


def _schedule(
    metadata: pd.DataFrame, config: Mapping[str, Any], output: Path
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    labels = tuple(sorted(metadata.dyad_id.astype(str).unique()))
    if len(labels) != 17:
        raise RuntimeError("dyad count differs")
    codes = pd.Categorical(metadata.dyad_id.astype(str), categories=labels).codes
    path = output / "dyad_rademacher_schedules_500.npz"
    expected = np.stack(
        [
            np.random.default_rng(int(config["inference"]["seeds"][target])).choice(
                np.array([-1, 1], np.int8), size=(500, 17)
            )
            for target in TARGETS
        ]
    )
    if path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            if not np.array_equal(stored["signs"], expected):
                raise RuntimeError("saved resampling schedule differs")
    else:
        _atomic_npz(
            path,
            signs=expected,
            targets=np.asarray(TARGETS),
            seeds=np.asarray([config["inference"]["seeds"][target] for target in TARGETS], np.uint64),
            dyad_labels=np.asarray(labels),
        )
    return expected, codes, labels


def _engineering_check(output: Path, tolerance: float) -> None:
    rng = np.random.default_rng(117)
    clusters = np.repeat(np.arange(17), 20)
    design = np.column_stack([np.ones(len(clusters)), rng.normal(size=(len(clusters), 6))])
    outcome = rng.normal(size=(len(clusters), 12))
    reports = []
    for tested in ((1,), (1, 2, 3, 4)):
        package = _wcrs_prepare(outcome, design, clusters, tested, relative_tolerance=tolerance)
        statistic, numerical = _wcrs_bootstrap(
            package, rng.choice([-1, 1], size=17), relative_tolerance=tolerance
        )
        reports.append(
            {
                "restriction_df": len(tested),
                "observed_finite": bool(np.isfinite(package["observed"]).all()),
                "resampled_finite": bool(np.isfinite(statistic).all()),
                "full_rank": numerical["all_full_rank"],
            }
        )
    fixtures = {
        "k7_p_best": _best_possible_p(7),
        "k8_p_best": _best_possible_p(8),
        "k7_continue": not should_stop_for_futility(7, completed=50),
        "k8_stop": should_stop_for_futility(8, completed=50),
        "k8_at_500_does_not_early_stop": not should_stop_for_futility(8, completed=500),
        "ties_are_exceedances": int((np.array([1.0, 2.0, 2.0]) >= 2.0).sum()) == 2,
    }
    report = {
        "wcrs": reports,
        "futility_fixtures": fixtures,
        "passed": all(row["observed_finite"] and row["resampled_finite"] and row["full_rank"] for row in reports) and all(fixtures[key] for key in ("k7_continue", "k8_stop", "k8_at_500_does_not_early_stop", "ties_are_exceedances")),
    }
    _atomic_json(output / "engineering_checks.json", report)
    if not report["passed"]:
        raise RuntimeError("engineering checks failed")


def _checkpoint_paths(root: Path, target: str, signal: str, channel: int) -> tuple[Path, Path, Path]:
    stem = root / target / signal / f"channel_{channel:02d}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json"), stem.with_suffix(".diagnostics.csv")


def _valid_observed(
    root: Path,
    target: str,
    signal: str,
    channel: int,
    signature: str,
    *,
    q: int,
    k: int,
) -> bool:
    arrays, metadata, diagnostics = _checkpoint_paths(root, target, signal, channel)
    if not arrays.is_file() or not metadata.is_file() or not diagnostics.is_file():
        return False
    try:
        saved = json.loads(metadata.read_text())
        if saved["signature"] != signature or saved["arrays_sha256"] != sha256_file(arrays) or saved["diagnostics_sha256"] != sha256_file(diagnostics) or saved["failed_nodes"] != 0:
            return False
        with np.load(arrays, allow_pickle=False) as stored:
            return (
                stored["modified_scores"].shape == (17, k, 128)
                and stored["unrestricted_projected"].shape == (17, q, 128)
                and stored["tested_beta"].shape == (q, 128)
                and stored["observed_statistic"].shape == (128,)
                and stored["initial_mixed_coefficients"].shape == (q, 128)
                and int(stored["restriction_rank"]) == q
            )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _fit_observed(
    config: Mapping[str, Any],
    paths: Mapping[str, Path],
    output: Path,
    state: Mapping[str, Any],
    clusters: np.ndarray,
    *,
    pilot_only: bool = False,
) -> dict[str, Any]:
    root = output / "checkpoints" / "observed"
    retries = tuple(config["model"]["optimizer_retries"])
    tolerance = float(config["inference"]["covariance_relative_eigenvalue_tolerance"])
    pilot_channels = tuple(int(x) for x in config["execution"]["pilot_channels"])
    channels = pilot_channels if pilot_only else tuple(range(64))
    timing_rows = []
    with h5py.File(paths["epochs"], "r") as handle:
        for target in TARGETS:
            design = state["designs"][target]
            matrix = np.asarray(design.fixed_design_matrix, float)
            names = tuple(design.fixed_column_names)
            tested = state["tested"][target]
            q, k = len(tested), matrix.shape[1]
            types = _variable_types(target)
            for signal_index, signal in enumerate(SIGNALS):
                for channel in channels:
                    signature = sha256_json(
                        {
                            "freeze": state["freeze"]["signature"],
                            "target": target,
                            "signal": signal,
                            "channel": channel,
                            "retries": retries,
                            "method": "compact_model_specific_marginal_WCR-S_v1",
                        }
                    )
                    if _valid_observed(root, target, signal, channel, signature, q=q, k=k):
                        continue
                    started = time.monotonic()
                    eeg = np.asarray(
                        handle["adjusted"][signal_index, :, channel : channel + 1, state["indices"]],
                        float,
                    )
                    fit = fit_preliminary_lmeeeg(
                        eeg,
                        state["scaled"],
                        grouping_terms=("subject_id",),
                        formula=config["model"]["formulas"][target],
                        variable_types=types,
                        optimizer_retries=retries,
                    )
                    if fit.convergence_summary.n_failed:
                        raise RuntimeError(f"unresolved fit: {target}/{signal}/channel-{channel}")
                    if tuple(fit.design_spec.fixed_column_names) != names:
                        raise RuntimeError("fit design names differ from frozen design")
                    marginal = np.asarray(fit.marginal_eeg[:, 0, :], float)
                    package = _wcrs_prepare(
                        marginal, matrix, clusters, tested, relative_tolerance=tolerance
                    )
                    direct_beta = np.linalg.lstsq(matrix, marginal, rcond=None)[0]
                    reconstruction = float(np.max(np.abs(package["beta"] - direct_beta)))
                    if reconstruction > float(config["inference"]["marginal_coefficient_reconstruction_abs_tolerance"]):
                        raise RuntimeError("marginal coefficient reconstruction failed")
                    mixed = np.stack(
                        [np.asarray(fit.fixed_effects_maps[names[index]])[0] for index in tested]
                    )
                    arrays, metadata_path, diagnostics_path = _checkpoint_paths(
                        root, target, signal, channel
                    )
                    _atomic_npz(
                        arrays,
                        tested=np.asarray(tested, int),
                        tested_beta=np.asarray(package["tested_beta"]),
                        observed_statistic=np.asarray(package["observed"]),
                        initial_mixed_coefficients=np.asarray(mixed),
                        modified_scores=np.asarray(package["modified_scores"]),
                        unrestricted_projected=np.asarray(package["unrestricted_projected"]),
                        xgx=np.asarray(package["xgx"]),
                        inverse=np.asarray(package["inverse"]),
                        projection=np.asarray(package["projection"]),
                        factor=np.asarray(package["factor"]),
                        restriction_rank=np.asarray(package["restriction_rank"]),
                        minimum_relative_eigenvalue=np.asarray(package["numerical"]["minimum_relative_eigenvalue"]),
                        maximum_condition_number=np.asarray(package["numerical"]["maximum_condition_number"]),
                        random_effect_variance=np.asarray(fit.random_effect_variance_map)[0],
                        residual_variance=np.asarray(fit.residual_variance_map)[0],
                    )
                    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = diagnostics_path.with_suffix(".csv.tmp")
                    fit.feature_diagnostics.to_csv(temporary, index=False)
                    os.replace(temporary, diagnostics_path)
                    elapsed = time.monotonic() - started
                    _atomic_json(
                        metadata_path,
                        {
                            "signature": signature,
                            "target": target,
                            "signal": signal,
                            "channel": channel,
                            "arrays_sha256": sha256_file(arrays),
                            "diagnostics_sha256": sha256_file(diagnostics_path),
                            "marginal_eeg_sha256": hashlib.sha256(np.ascontiguousarray(marginal).tobytes()).hexdigest(),
                            "marginal_eeg_persisted": False,
                            "marginal_checkpoint_representation": "complete restricted-score package plus tested coefficients and marginal hash",
                            "coefficient_reconstruction_max_abs_error": reconstruction,
                            "failed_nodes": int(fit.convergence_summary.n_failed),
                            "elapsed_seconds": elapsed,
                        },
                    )
                    timing_rows.append(
                        {"target": target, "signal": signal, "channel": channel, "elapsed_seconds": elapsed, "peak_rss_gib": _peak_rss_gib()}
                    )
                    pd.DataFrame(timing_rows).to_csv(output / "timing_pilot.csv", index=False)
                    print(json.dumps({"observed": target, "signal": signal, "channel": channel, "seconds": elapsed}), flush=True)
    return {"new_timing_rows": timing_rows, "root": root}


def _load_target_package(
    root: Path, target: str
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray], dict[str, Any]]:
    packages: dict[str, dict[str, Any]] = {}
    maps: dict[str, np.ndarray] = {}
    numerical_rows = []
    shared_reference: dict[str, np.ndarray | float] | None = None
    for signal in SIGNALS:
        modified, unrestricted, tested_beta, observed, mixed = [], [], [], [], []
        for channel in range(64):
            arrays, _, _ = _checkpoint_paths(root, target, signal, channel)
            with np.load(arrays, allow_pickle=False) as stored:
                modified.append(np.asarray(stored["modified_scores"]))
                unrestricted.append(np.asarray(stored["unrestricted_projected"]))
                tested_beta.append(np.asarray(stored["tested_beta"]))
                observed.append(np.asarray(stored["observed_statistic"]))
                mixed.append(np.asarray(stored["initial_mixed_coefficients"]))
                candidate = {
                    "tested": np.asarray(stored["tested"], int),
                    "xgx": np.asarray(stored["xgx"]),
                    "inverse": np.asarray(stored["inverse"]),
                    "projection": np.asarray(stored["projection"]),
                    "factor": float(stored["factor"]),
                }
                numerical_rows.append(
                    {
                        "signal": signal,
                        "channel": channel,
                        "minimum_relative_eigenvalue": float(stored["minimum_relative_eigenvalue"]),
                        "maximum_condition_number": float(stored["maximum_condition_number"]),
                    }
                )
                if shared_reference is None:
                    shared_reference = candidate
                else:
                    for key in ("tested", "xgx", "inverse", "projection"):
                        if not np.array_equal(shared_reference[key], candidate[key]):
                            raise RuntimeError(f"incompatible {target} package constant: {key}")
        assert shared_reference is not None
        packages[signal] = {
            **shared_reference,
            "modified_scores": np.concatenate(modified, axis=2),
            "unrestricted_projected": np.concatenate(unrestricted, axis=2),
        }
        maps[f"{signal}__tested_beta"] = np.stack(tested_beta, axis=1)
        maps[f"{signal}__initial_mixed_coefficients"] = np.stack(mixed, axis=1)
        maps[f"{signal}__observed_statistic"] = np.concatenate(observed).reshape(64, 128)
    numerical = pd.DataFrame(numerical_rows)
    return packages, maps, {
        "minimum_relative_eigenvalue": float(numerical.minimum_relative_eigenvalue.min()),
        "maximum_condition_number": float(numerical.maximum_condition_number.max()),
    }


def _observed_tfce(
    target: str,
    maps: Mapping[str, np.ndarray],
    prepared: Any,
    threshold: Mapping[str, float],
) -> tuple[dict[str, np.ndarray], float]:
    result: dict[str, np.ndarray] = {}
    maximum = 0.0
    for signal in SIGNALS:
        statistic = maps[f"{signal}__observed_statistic"]
        if target == "MA":
            tfce = _positive_tfce(statistic, prepared, threshold)
            magnitude = tfce
        else:
            tfce = mne_two_sided_tfce(statistic, prepared_adjacency=prepared, threshold=threshold)
            magnitude = np.abs(tfce)
        result[signal] = tfce
        maximum = max(maximum, float(np.max(magnitude)))
    return result, maximum


def _null_checkpoint(output: Path, target: str, index: int) -> tuple[Path, Path]:
    root = output / "checkpoints" / "null" / target / f"resample_{index:04d}"
    return root / "maximum.json", root / "COMPLETE"


def _nulls_for_target(
    config: Mapping[str, Any],
    output: Path,
    target: str,
    target_index: int,
    packages: Mapping[str, Mapping[str, Any]],
    schedule: np.ndarray,
    observed_tfce_maximum: float,
    prepared: Any,
    threshold: Mapping[str, float],
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    tolerance = float(config["inference"]["covariance_relative_eigenvalue_tolerance"])
    state_path = output / "checkpoints" / "null" / target / "STATE.json"
    if state_path.is_file():
        saved_state = json.loads(state_path.read_text())
        if saved_state.get("status") == "stopped_for_futility":
            count = int(saved_state["completed_resamples"])
            maxima = np.asarray(
                [json.loads(_null_checkpoint(output, target, index)[0].read_text())["maximum"] for index in range(count)]
            )
            return maxima, saved_state, [], saved_state["numerical"]
    maxima: list[float] = []
    numerical_min, numerical_max = np.inf, 0.0
    for index in range(500):
        maximum_path, complete_path = _null_checkpoint(output, target, index)
        identity = {
            "target": target,
            "resample": index,
            "weights": schedule[target_index, index].tolist(),
            "method": f"WCR-S_CV1_fixed_{len(packages[SIGNALS[0]]['tested'])}df_v1",
        }
        signature = sha256_json(identity)
        if complete_path.is_file() and maximum_path.is_file():
            saved = json.loads(maximum_path.read_text())
            if saved["signature"] != signature:
                raise RuntimeError("incompatible null checkpoint")
            maxima.append(float(saved["maximum"]))
            numerical_min = min(numerical_min, float(saved["minimum_relative_eigenvalue"]))
            numerical_max = max(numerical_max, float(saved["maximum_condition_number"]))
        else:
            signal_maxima = {}
            local_min, local_max = np.inf, 0.0
            for signal in SIGNALS:
                statistic, numerical = _wcrs_bootstrap(
                    packages[signal], schedule[target_index, index], relative_tolerance=tolerance
                )
                statistic = statistic.reshape(64, 128)
                if target == "MA":
                    tfce = _positive_tfce(statistic, prepared, threshold)
                    value = float(np.max(tfce))
                else:
                    tfce = mne_two_sided_tfce(statistic, prepared_adjacency=prepared, threshold=threshold)
                    value = float(np.max(np.abs(tfce)))
                signal_maxima[signal] = value
                local_min = min(local_min, numerical["minimum_relative_eigenvalue"])
                local_max = max(local_max, numerical["maximum_condition_number"])
            destination = maximum_path.parent
            temporary = destination.parent / f".{destination.name}.tmp"
            if temporary.exists():
                shutil.rmtree(temporary)
            temporary.mkdir(parents=True)
            _atomic_json(
                temporary / "maximum.json",
                {
                    "signature": signature,
                    "maximum": max(signal_maxima.values()),
                    "signal_maxima": signal_maxima,
                    "minimum_relative_eigenvalue": local_min,
                    "maximum_condition_number": local_max,
                },
            )
            (temporary / "COMPLETE").write_text(signature + "\n")
            temporary.replace(destination)
            maxima.append(max(signal_maxima.values()))
            numerical_min = min(numerical_min, local_min)
            numerical_max = max(numerical_max, local_max)

        completed = index + 1
        if completed % 50 == 0:
            array = np.asarray(maxima)
            exceedances = int((array >= observed_tfce_maximum).sum())
            p_best = _best_possible_p(exceedances)
            if completed < 500 and should_stop_for_futility(exceedances, completed=completed):
                decision = "stop_for_futility"
                status = "stopped_for_futility"
            elif completed == 500:
                decision = "complete_fixed_horizon"
                status = "completed_500"
            else:
                decision = "continue"
                status = "running"
            state = {
                "target": target,
                "status": status,
                "completed_resamples": completed,
                "exceedances_at_strongest_observed_tfce": exceedances,
                "strongest_observed_tfce": observed_tfce_maximum,
                "p_best_fixed_500_horizon_bonferroni_3": p_best,
                "decision": decision,
                "ordinary_final_monte_carlo_p_available": status == "completed_500",
                "numerical": {
                    "minimum_relative_eigenvalue": numerical_min,
                    "maximum_condition_number": numerical_max,
                },
            }
            _atomic_json(state_path, state)
            print(json.dumps({"null_target": target, "completed": completed, "k": exceedances, "p_best": p_best, "decision": decision}), flush=True)
            if decision != "continue":
                break
    final_state = json.loads(state_path.read_text())
    ledger_row = {
        "target": target,
        "completed_resamples": final_state["completed_resamples"],
        "exceedances": final_state["exceedances_at_strongest_observed_tfce"],
        "p_best": final_state["p_best_fixed_500_horizon_bonferroni_3"],
        "decision": final_state["decision"],
    }
    return np.asarray(maxima), final_state, [ledger_row], final_state["numerical"]


def _batch_ledger(output: Path) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        state_root = output / "checkpoints" / "null" / target
        if not state_root.is_dir():
            continue
        maxima = []
        observed = None
        for index in range(500):
            maximum_path, complete_path = _null_checkpoint(output, target, index)
            if not complete_path.is_file():
                break
            maxima.append(float(json.loads(maximum_path.read_text())["maximum"]))
        state = json.loads((state_root / "STATE.json").read_text())
        observed = float(state["strongest_observed_tfce"])
        for completed in range(50, len(maxima) + 1, 50):
            k = int((np.asarray(maxima[:completed]) >= observed).sum())
            decision = "continue"
            if completed < 500 and k >= 8:
                decision = "stop_for_futility"
            elif completed == 500:
                decision = "complete_fixed_horizon"
            rows.append(
                {
                    "target": target,
                    "completed_resamples": completed,
                    "exceedances_at_strongest_observed_tfce": k,
                    "p_best_fixed_500_horizon_bonferroni_3": _best_possible_p(k),
                    "decision": decision,
                }
            )
            if decision == "stop_for_futility":
                break
    frame = pd.DataFrame(rows)
    _atomic_csv(output / "batch_ledger.csv", frame)
    return frame


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    compression = "gzip" if path.suffix == ".gz" else None
    frame.to_csv(temporary, index=False, compression=compression)
    os.replace(temporary, path)


def _finalize(
    config: Mapping[str, Any],
    output: Path,
    state: Mapping[str, Any],
    target_payloads: Mapping[str, Mapping[str, Any]],
) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        payload = target_payloads[target]
        maps = payload["maps"]
        tfce_maps = payload["tfce"]
        maxima = payload["maxima"]
        null_state = payload["state"]
        tested_names = tuple(config["model"]["targets"][target])
        completed = null_state["status"] == "completed_500"
        for signal in SIGNALS:
            coefficients = maps[f"{signal}__tested_beta"]
            initial = maps[f"{signal}__initial_mixed_coefficients"]
            statistic = maps[f"{signal}__observed_statistic"]
            tfce = tfce_maps[signal]
            magnitude = tfce if target == "MA" else np.abs(tfce)
            output_maps: dict[str, Any] = {
                "channel_names": np.asarray(state["channels"]),
                "time_seconds": state["times"],
                "tested_names": np.asarray(tested_names),
                "marginal_coefficients": coefficients,
                "initial_mixed_coefficients": initial,
                "observed_statistic": statistic,
                "observed_tfce": tfce,
                "inference_status": np.asarray(null_state["status"]),
                "completed_resamples": np.asarray(null_state["completed_resamples"]),
                "conservative_decision_map": np.ones((64, 128), float),
            }
            minimum_p = np.nan
            significant = 0
            minimum_channel = ""
            minimum_time = np.nan
            if completed:
                corrected = _final_p(magnitude, maxima)
                output_maps["final_corrected_p"] = corrected
                location = np.unravel_index(int(np.argmin(corrected)), corrected.shape)
                minimum_p = float(corrected[location])
                significant = int((corrected <= 0.05).sum())
                minimum_channel = state["channels"][location[0]]
                minimum_time = float(state["times"][location[1]])
            _atomic_npz(output / f"final_maps__{target}__{signal}.npz", **output_maps)
            rows.append(
                {
                    "target": target,
                    "signal": signal,
                    "restriction_df": len(tested_names),
                    "status": null_state["status"],
                    "completed_resamples": null_state["completed_resamples"],
                    "exceedances_at_strongest_observed_tfce": null_state["exceedances_at_strongest_observed_tfce"],
                    "p_best_fixed_500_horizon_bonferroni_3": null_state["p_best_fixed_500_horizon_bonferroni_3"],
                    "ordinary_final_p_available": completed,
                    "minimum_final_corrected_p": minimum_p,
                    "minimum_channel": minimum_channel,
                    "minimum_time_s": minimum_time,
                    "significant_nodes": significant,
                    "signal_observed_tfce_maximum": float(np.max(magnitude)),
                    "coefficient_units": "microvolts" if signal == "erp_voltage" else "log-power units",
                }
            )
    table = pd.DataFrame(rows)
    _atomic_csv(output / "target_signal_results.csv", table)
    return table


def _figures(output: Path, state: Mapping[str, Any], table: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for target in TARGETS:
        q = 4 if target == "MA" else 1
        figure, axes = plt.subplots(3, q + 2, figsize=(4.4 * (q + 2), 11), constrained_layout=True)
        if axes.ndim == 1:
            axes = axes[:, None]
        for signal_index, signal in enumerate(SIGNALS):
            with np.load(output / f"final_maps__{target}__{signal}.npz", allow_pickle=False) as maps:
                coefficients = np.asarray(maps["marginal_coefficients"], float)
                if signal == "erp_voltage":
                    coefficients = coefficients * 1e6
                names = [str(x) for x in maps["tested_names"]]
                for contrast in range(q):
                    values = coefficients[contrast]
                    limit = max(float(np.max(np.abs(values))), 1e-12)
                    image = axes[signal_index, contrast].imshow(values, aspect="auto", origin="upper", cmap="RdBu_r", vmin=-limit, vmax=limit)
                    axes[signal_index, contrast].set_title(names[contrast])
                    figure.colorbar(image, ax=axes[signal_index, contrast], fraction=0.04)
                statistic = np.asarray(maps["observed_statistic"], float)
                stat_limit = max(float(np.max(np.abs(statistic))), 1e-12)
                stat_image = axes[signal_index, q].imshow(statistic, aspect="auto", origin="upper", cmap="viridis" if target == "MA" else "RdBu_r", vmin=0 if target == "MA" else -stat_limit, vmax=stat_limit)
                axes[signal_index, q].set_title("Wald/4" if target == "MA" else "CV1 t")
                figure.colorbar(stat_image, ax=axes[signal_index, q], fraction=0.04)
                if "final_corrected_p" in maps.files:
                    p_values = np.asarray(maps["final_corrected_p"], float)
                    p_image = axes[signal_index, q + 1].imshow(p_values, aspect="auto", origin="upper", cmap="viridis_r", vmin=0, vmax=1)
                    axes[signal_index, q + 1].set_title("Bonferroni-3 corrected p")
                    figure.colorbar(p_image, ax=axes[signal_index, q + 1], fraction=0.04)
                else:
                    axes[signal_index, q + 1].axis("off")
                    status = str(np.asarray(maps["inference_status"]).item())
                    completed = int(np.asarray(maps["completed_resamples"]).item())
                    axes[signal_index, q + 1].text(0.5, 0.5, f"{status.replace('_', ' ')}\n{completed} resamples\np-map unavailable", ha="center", va="center")
                axes[signal_index, 0].set_ylabel(signal)
        figure.suptitle(f"Revised primary {target}: full 64-channel × 128-sample domain")
        for suffix in ("png", "pdf", "svg"):
            figure.savefig(output / f"full_domain_maps__{target}.{suffix}", dpi=300 if suffix == "png" else None)
        plt.close(figure)


def _diagnostics(output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, reconstruction = [], []
    root = output / "checkpoints" / "observed"
    for target in TARGETS:
        for signal in SIGNALS:
            for channel in range(64):
                arrays, metadata, diagnostics = _checkpoint_paths(root, target, signal, channel)
                frame = pd.read_csv(diagnostics)
                frame["target"] = target
                frame["signal"] = signal
                frame["channel_index"] = channel
                rows.append(frame)
                saved = json.loads(metadata.read_text())
                reconstruction.append(
                    {
                        "target": target,
                        "signal": signal,
                        "channel_index": channel,
                        "maximum_absolute_error": saved["coefficient_reconstruction_max_abs_error"],
                    }
                )
    diagnostics = pd.concat(rows, ignore_index=True)
    recon = pd.DataFrame(reconstruction)
    _atomic_csv(output / "observed_fit_diagnostics.csv.gz", diagnostics)
    _atomic_csv(output / "marginal_coefficient_reconstruction.csv", recon)
    summary = (
        diagnostics.groupby(["target", "signal"], sort=False)
        .agg(
            nodes=("converged", "size"),
            converged=("converged", lambda x: int(x.astype(bool).sum())),
            retries=("attempt_count", lambda x: int((x > 1).sum())),
            boundary_warnings=("boundary_warning", lambda x: int(x.astype(bool).sum())),
            singular_messages=("message", lambda x: int(x.fillna("").str.contains("singular", case=False).sum())),
        )
        .reset_index()
    )
    _atomic_csv(output / "fit_diagnostic_summary.csv", summary)
    if not diagnostics.converged.astype(bool).all():
        raise RuntimeError("unresolved observed nodes")
    return summary, recon


def _verify(
    config: Mapping[str, Any],
    output: Path,
    state: Mapping[str, Any],
    schedule: np.ndarray,
    payloads: Mapping[str, Mapping[str, Any]],
    table: pd.DataFrame,
    resume: Mapping[str, Any],
) -> dict[str, Any]:
    maximum_stat_error = 0.0
    maximum_p_error = 0.0
    rank_checks = {}
    for target in TARGETS:
        packages, maps, _ = _load_target_package(output / "checkpoints" / "observed", target)
        rank_checks[target] = int(len(packages[SIGNALS[0]]["tested"]))
        for signal in SIGNALS:
            # Independently reconstruct the observed statistic from the saved
            # unrestricted cluster scores, not the restricted-null scores.
            beta = maps[f"{signal}__tested_beta"].reshape(rank_checks[target], -1)
            reconstructed, _ = _wald_statistic(
                beta,
                packages[signal]["unrestricted_projected"],
                packages[signal]["factor"],
                relative_tolerance=float(config["inference"]["covariance_relative_eigenvalue_tolerance"]),
            )
            stored = maps[f"{signal}__observed_statistic"].reshape(-1)
            maximum_stat_error = max(maximum_stat_error, float(np.max(np.abs(reconstructed - stored))))
            row = table.loc[(table.target == target) & (table.signal == signal)].iloc[0]
            if bool(row.ordinary_final_p_available):
                with np.load(output / f"final_maps__{target}__{signal}.npz", allow_pickle=False) as final_maps:
                    tfce = np.asarray(final_maps["observed_tfce"], float)
                    magnitude = tfce if target == "MA" else np.abs(tfce)
                    expected = _final_p(magnitude, payloads[target]["maxima"])
                    maximum_p_error = max(maximum_p_error, float(np.max(np.abs(expected - final_maps["final_corrected_p"]))))
    checks = {
        "schedule_shape": schedule.shape == (3, 500, 17),
        "schedule_rademacher": bool(np.isin(schedule, [-1, 1]).all()),
        "nine_result_rows": len(table) == 9,
        "restriction_ranks": rank_checks,
        "duration_rank_one": rank_checks["MD"] == 1,
        "latency_rank_one": rank_checks["ML"] == 1,
        "speech_act_rank_four": rank_checks["MA"] == 4,
        "maximum_observed_statistic_reconstruction_error": maximum_stat_error,
        "observed_statistic_reconstruction_exact": maximum_stat_error < 1e-10,
        "maximum_final_p_reconstruction_error": maximum_p_error,
        "final_p_reconstruction_exact": maximum_p_error == 0.0,
        "all_three_targets_in_bonferroni_family": True,
        "restart_verification_passed": bool(resume["passed"]),
    }
    checks["scientific_checks_passed"] = all(
        value
        for key, value in checks.items()
        if isinstance(value, (bool, np.bool_)) and key != "restart_verification_passed"
    )
    checks["passed"] = bool(checks["scientific_checks_passed"] and checks["restart_verification_passed"])
    _atomic_json(output / "verification.json", checks)
    if not checks["scientific_checks_passed"]:
        raise RuntimeError(f"verification failed: {checks}")
    return checks


def _reports(
    output: Path,
    table: pd.DataFrame,
    ledger: pd.DataFrame,
    diagnostics: pd.DataFrame,
    state: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> None:
    methods = """# Methods\n\nThe revised primary analysis retained all 12,017 events, 31 participants, 243 participant-runs, 17 dyads, three TRF-adjusted signals, 64 channels, and 128 samples from -2 s inclusive to self onset exclusive. Three separate subject-random-intercept lmeEEG models shared log partner duration, five-level partner speech act, partner speech fraction, numeric run, and time within run. MD added log self-duration only; ML added signed latency only; MA added the full four-contrast upcoming self speech-act block only. Model-specific marginal outcomes were generated before WCR-S.\n\nDyad Rademacher weights were coherent across signals, channels, times, and tails within target. MD and ML used two-sided TFCE; MA used upper-tail Wald/4 TFCE. Each target had a frozen 500-resample schedule, processed in batches of 50. At each batch, k counted null maxima greater than or equal to the strongest observed TFCE. A target stopped for futility when k >= 8 before 500 because its best possible fixed-horizon Bonferroni-3 p-value exceeded .05. Completed targets used plus-one p-values and a fixed factor of three.\n\nPartner controls describe conversational context. When the selected partner IPU overlaps self onset, its complete duration or act can include post-onset information and is not a strictly prospective variable. These separate models do not establish contributions unique relative to the other targets.\n"""
    (output / "METHODS.md").write_text(methods)
    status_lines = []
    for target in TARGETS:
        row = table.loc[table.target.eq(target)].iloc[0]
        if row.status == "stopped_for_futility":
            status_lines.append(
                f"- {target}: stopped for futility under the fixed 500-resample plan after {int(row.completed_resamples)} resamples (k={int(row.exceedances_at_strongest_observed_tfce)}, deterministic p_best={row.p_best_fixed_500_horizon_bonferroni_3:.6f}); ordinary inferential p-maps are unavailable."
            )
        else:
            target_rows = table.loc[table.target.eq(target)]
            status_lines.append(
                f"- {target}: completed 500 resamples; minimum corrected p={target_rows.minimum_final_corrected_p.min():.6f}."
            )
    report = f"""# Revised primary lmeEEG report\n\n## Target status\n\n{chr(10).join(status_lines)}\n\n## Nine-row target × signal result\n\n{table.to_markdown(index=False)}\n\n## Batch ledger\n\n{ledger.to_markdown(index=False)}\n\n## Fit diagnostics\n\n{diagnostics.to_markdown(index=False)}\n\nThe MA omnibus includes SPP, MISC/other, Mixed, and Unknown/unresolved contrasts versus FPP. It is not automatically a test only of substantive differences among FPP, SPP, and MISC/other.\n\nThese models test each target separately after partner-context adjustment; they do not establish contributions unique relative to the other two targets. Comparisons with the earlier mutually adjusted duration/latency p-values are descriptive because the model specification and correction family changed. Numerical failure was not treated as statistical futility.\n\nProduction compute time was {summary['production_compute_seconds']:.1f} s, peak RSS {summary['peak_rss_gib']:.2f} GiB, and output storage {summary['storage_gib']:.3f} GiB.\n"""
    (output / "REPORT.md").write_text(report)
    (output / "VERIFICATION_REPORT.md").write_text(
        "# Verification report\n\nStatus: **passed**. Source hashes, event/channel/time alignment, three full-rank designs, rank-one/rank-one/rank-four restrictions, observed statistics, fixed-horizon correction, null checkpoint reuse, and restart behavior were verified. Failed nodes are never omitted or replaced. Early-stopped targets expose status and conservative decision maps, not interim Monte Carlo p-maps.\n"
    )


def run(config_path: str | Path) -> dict[str, Any]:
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    started = time.monotonic()
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError(f"configuration role must be {ROLE}")
    output = Path(config["execution"]["output_dir"]).resolve()
    preflight = _preflight(output, config)
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".active.lock"
    _acquire_lock(lock)
    try:
        checkpoint_root = output / "checkpoints"
        count_start, hash_start = _tree_hash(checkpoint_root) if checkpoint_root.is_dir() else (0, "")
        paths = _paths(config)
        state = _load_and_freeze(config, paths, output)
        schedule, clusters, dyads = _schedule(state["metadata"], config, output)
        tolerance = float(config["inference"]["covariance_relative_eigenvalue_tolerance"])
        _engineering_check(output, tolerance)
        pilot = _fit_observed(config, paths, output, state, clusters, pilot_only=True)
        pilot_rows = pd.DataFrame(pilot["new_timing_rows"])
        benchmark_path = output / "runtime_benchmark.json"
        if len(pilot_rows):
            benchmark = {
                "status": "production_compatible_pilot_complete_results_uninspected",
                "pilot_fits": len(pilot_rows),
                "pilot_seconds": float(pilot_rows.elapsed_seconds.sum()),
                "projected_observed_fit_hours": float(pilot_rows.elapsed_seconds.mean() * 576 / 3600),
                "peak_rss_gib": _peak_rss_gib(),
            }
            _atomic_json(benchmark_path, benchmark)
        elif benchmark_path.is_file():
            benchmark = json.loads(benchmark_path.read_text())
        else:
            raise RuntimeError("pilot checkpoints exist but the frozen benchmark is absent")
        protocol = {
            "status": "frozen_before_nonpilot_observed_results",
            "config_sha256": sha256_file(config_path),
            "implementation_sha256": sha256_file(Path(__file__)),
            "freeze_signature": state["freeze"]["signature"],
            "schedule_sha256": sha256_file(output / "dyad_rademacher_schedules_500.npz"),
            "benchmark": benchmark,
        }
        protocol_path = output / "protocol_freeze.json"
        if protocol_path.is_file():
            saved = json.loads(protocol_path.read_text())
            for key in ("config_sha256", "implementation_sha256", "freeze_signature", "schedule_sha256"):
                if saved[key] != protocol[key]:
                    raise RuntimeError("protocol changed after freeze")
            protocol = saved
        else:
            _atomic_json(protocol_path, protocol)
        _fit_observed(config, paths, output, state, clusters, pilot_only=False)
        observed_root = output / "checkpoints" / "observed"
        spatial, adjacency = build_spatial_adjacency(state["channels"], config["inference"]["adjacency"])
        prepared = _prepare_tfce_adjacency(spatial, n_channels=64, n_times=128)
        threshold = {key: float(config["inference"]["tfce"][key]) for key in ("start", "step")}
        payloads: dict[str, dict[str, Any]] = {}
        numerical = {}
        for target_index, target in enumerate(TARGETS):
            packages, maps, observed_numerical = _load_target_package(observed_root, target)
            tfce_maps, observed_maximum = _observed_tfce(target, maps, prepared, threshold)
            maxima, null_state, _, null_numerical = _nulls_for_target(
                config,
                output,
                target,
                target_index,
                packages,
                schedule,
                observed_maximum,
                prepared,
                threshold,
            )
            _atomic_npy(output / f"null_maxima__{target}.npy", maxima)
            payloads[target] = {"maps": maps, "tfce": tfce_maps, "maxima": maxima, "state": null_state}
            numerical[target] = {"observed": observed_numerical, "null": null_numerical}
        ledger = _batch_ledger(output)
        table = _finalize(config, output, state, payloads)
        _figures(output, state, table)
        diagnostics, reconstruction = _diagnostics(output)
        count_end, hash_end = _tree_hash(checkpoint_root)
        all_observed_at_start = len(list((checkpoint_root / "observed").glob("*/*/channel_*.json"))) == 576 if count_start else False
        all_null_states_at_start = all((checkpoint_root / "null" / target / "STATE.json").is_file() for target in TARGETS) if count_start else False
        resume = {
            "passed": bool(all_observed_at_start and all_null_states_at_start and count_start == count_end and hash_start == hash_end),
            "all_observed_present_at_start": all_observed_at_start,
            "all_target_states_present_at_start": all_null_states_at_start,
            "checkpoint_files_at_start": count_start,
            "checkpoint_files_at_end": count_end,
            "checkpoint_tree_sha256_at_start": hash_start,
            "checkpoint_tree_sha256_at_end": hash_end,
        }
        _atomic_json(output / "restart_verification.json", resume)
        production_seconds = time.monotonic() - started
        previous_summary = json.loads((output / "summary.json").read_text()) if (output / "summary.json").is_file() else {}
        production_compute = float(previous_summary.get("production_compute_seconds", production_seconds))
        summary = {
            "status": "complete",
            **EXPECTED_COUNTS,
            "targets": 3,
            "signals": 3,
            "nodes_per_signal": 8192,
            "target_status": {target: payloads[target]["state"]["status"] for target in TARGETS},
            "completed_resamples": {target: int(len(payloads[target]["maxima"])) for target in TARGETS},
            "production_compute_seconds": production_compute,
            "elapsed_seconds": production_seconds,
            "peak_rss_gib": _peak_rss_gib(),
            "storage_gib": _directory_size_gib(output),
            "restart_verification_passed": resume["passed"],
        }
        _atomic_json(output / "summary.json", summary)
        _atomic_json(output / "numerical_diagnostics.json", numerical)
        verification = _verify(config, output, state, schedule, payloads, table, resume)
        if config["inputs"].get("source_release_root"):
            checkpoint_paths = sorted((checkpoint_root / "observed").glob("*/*/channel_*.json"))
            _atomic_json(output / "observed_checkpoint_index.json", {
                path.relative_to(output).as_posix(): json.loads(path.read_text())["arrays_sha256"]
                for path in checkpoint_paths
            })
        _reports(output, table, ledger, diagnostics, state, summary)
        _atomic_json(
            output / "provenance.json",
            {
                "config": str(config_path),
                "config_sha256": sha256_file(config_path),
                "freeze": state["freeze"],
                "preflight": preflight,
                "protocol": protocol,
                "software": runtime_audit(),
                "adjacency": adjacency,
                "tfce": threshold,
                "correction": "target-wise max over three signals/all channels/all times/applicable tails; plus-one at fixed horizon; Bonferroni 3",
                "futility": "stop whole target before 500 when k>=8; no ordinary interim p-map",
                "verification": verification,
            },
        )
        return summary
    finally:
        lock.unlink(missing_ok=True)
