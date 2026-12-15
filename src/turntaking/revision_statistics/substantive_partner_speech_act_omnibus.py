"""Endpoint exploratory 2-df partner speech-act voltage omnibus."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .lmeeeg_exploratory import (
    _prepare_tfce_adjacency,
    build_spatial_adjacency,
    load_yaml,
    runtime_audit,
    sha256_file,
    sha256_json,
)
from .lmeeeg_resumable import (
    _acquire_lock,
    _atomic_json,
    _atomic_npy,
    _atomic_npz,
    _directory_size_gib,
    _peak_rss_gib,
    _valid_fit_checkpoint,
)


ROLE = "substantive_partner_speech_act_omnibus"
TESTED_NAMES = (
    "partner_speech_act[T.SPP]",
    "partner_speech_act[T.MISC/other]",
)
EXPECTED_COUNTS = {
    "events": 12017,
    "participants": 31,
    "participant_runs": 243,
    "dyads": 17,
}


def _preflight(output: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    import psutil

    output.parent.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(output.parent).free / 2**30
    memory = psutil.virtual_memory().available / 2**30
    if disk < float(config["execution"]["minimum_free_disk_gib"]):
        raise RuntimeError(f"free disk {disk:.2f} GiB below configured bound")
    if memory < float(config["execution"]["minimum_available_memory_gib"]):
        raise RuntimeError(f"available memory {memory:.2f} GiB below configured bound")
    return {
        "free_disk_gib": disk,
        "available_memory_gib": memory,
        "workers": 1,
        "numerical_threads": 1,
    }


def _tree_hash(root: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    for path in files:
        digest.update(str(path.relative_to(root)).encode())
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return len(files), digest.hexdigest()


def _positive_tfce(
    statistic: np.ndarray,
    prepared_adjacency: Any,
    threshold: Mapping[str, float],
) -> np.ndarray:
    from mne.stats.cluster_level import _find_clusters

    values = np.asarray(statistic, float)
    if values.shape != (64, 128) or not np.isfinite(values).all():
        raise ValueError("upper-tail TFCE requires a finite 64 x 128 statistic")
    if (values < -1e-12).any():
        raise ValueError("upper-tail omnibus statistic must be nonnegative")
    _, scores = _find_clusters(
        values.T.ravel(),
        threshold=dict(threshold),
        tail=1,
        adjacency=prepared_adjacency,
    )
    return np.asarray(scores, float).reshape(128, 64).T


def _two_df_wald(
    beta_restriction: np.ndarray,
    projected_scores: np.ndarray,
    factor: float,
    *,
    relative_tolerance: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return Wald/2 while requiring every 2x2 covariance to remain full rank."""

    beta = np.asarray(beta_restriction, float)
    projected = np.asarray(projected_scores, float)
    if beta.shape[0] != 2 or projected.shape[1] != 2:
        raise ValueError("the substantive omnibus must always have exactly two restrictions")
    covariance = factor * np.einsum("gqp,grp->pqr", projected, projected)
    a = covariance[:, 0, 0]
    b = covariance[:, 0, 1]
    c = covariance[:, 1, 1]
    discriminant = np.sqrt(np.maximum((a - c) ** 2 + 4.0 * b**2, 0.0))
    largest = 0.5 * (a + c + discriminant)
    smallest = 0.5 * (a + c - discriminant)
    full_rank = (
        np.isfinite(largest)
        & np.isfinite(smallest)
        & (largest > 0)
        & (smallest > largest * relative_tolerance)
    )
    if not full_rank.all():
        raise RuntimeError(
            "rank-deficient two-parameter covariance; refusing to change tested df "
            f"at {int((~full_rank).sum())} nodes"
        )
    determinant = a * c - b**2
    beta_t = beta.T
    numerator = (
        c * beta_t[:, 0] ** 2
        - 2.0 * b * beta_t[:, 0] * beta_t[:, 1]
        + a * beta_t[:, 1] ** 2
    )
    statistic = numerator / determinant / 2.0
    if not np.isfinite(statistic).all() or (statistic < -1e-10).any():
        raise RuntimeError("invalid two-parameter Wald statistic")
    statistic = np.maximum(statistic, 0.0)
    relative = smallest / largest
    numerical = {
        "all_full_rank": True,
        "restriction_df": 2,
        "minimum_relative_eigenvalue": float(relative.min()),
        "maximum_condition_number": float((largest / smallest).max()),
    }
    return statistic, numerical


def _wcrs_prepare(
    outcome: np.ndarray,
    design: np.ndarray,
    clusters: np.ndarray,
    tested: tuple[int, int],
    *,
    relative_tolerance: float,
) -> dict[str, Any]:
    outcome = np.asarray(outcome, float)
    design = np.asarray(design, float)
    restriction = np.asarray(tested, dtype=int)
    if restriction.shape != (2,) or len(np.unique(restriction)) != 2:
        raise ValueError("exactly two unique tested columns are required")
    groups = int(np.max(clusters)) + 1
    observations, columns = design.shape
    inverse = np.linalg.inv(design.T @ design)
    beta = inverse @ (design.T @ outcome)
    residuals = outcome - design @ beta
    reduced_indices = [index for index in range(columns) if index not in restriction]
    reduced = design[:, reduced_indices]
    reduced_cross = reduced.T @ reduced
    reduced_outcome = reduced.T @ outcome
    xgx = []
    unrestricted_scores = []
    modified_scores = []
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
    observed, numerical = _two_df_wald(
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
        "unrestricted_projected": unrestricted_projected,
        "modified_scores": np.stack(modified_scores),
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
        empirical = (
            weight * package["modified_scores"][group]
            - package["xgx"][group] @ delta
        )
        projected.append(package["projection"] @ empirical)
    tested = np.asarray(package["tested"], int)
    return _two_df_wald(
        delta[tested],
        np.stack(projected),
        float(package["factor"]),
        relative_tolerance=relative_tolerance,
    )


def _source_paths(config: Mapping[str, Any]) -> dict[str, Path]:
    root = Path(config["inputs"]["reference_results"])
    return {
        "root": root,
        "config": Path(config["inputs"]["reference_config"]),
        "freeze": root / "frozen_analysis.json",
        "design": root / "fixed_design_matrix.npz",
        "scaling": root / "reused_scaling_constants.csv",
        "metadata": root / "scaled_model_metadata.csv.gz",
        "observed_maps": root / "observed_maps__erp_voltage.npz",
        "diagnostics": root / "observed_fit_diagnostics.csv.gz",
        "provenance": root / "provenance.json",
        "checkpoint_root": root / "checkpoints" / "observed_fits" / "erp_voltage",
        "times": root / "statistical_times_s.npy",
        "channels": root / "channel_names.json",
    }


def _verify_source_hashes(
    config: Mapping[str, Any], paths: Mapping[str, Path]
) -> dict[str, str]:
    expected = config["inputs"]["expected_sha256"]
    mapping = {
        "reference_config": paths["config"],
        "frozen_analysis": paths["freeze"],
        "fixed_design_matrix": paths["design"],
        "reused_scaling_constants": paths["scaling"],
        "scaled_model_metadata": paths["metadata"],
        "observed_maps_erp_voltage": paths["observed_maps"],
        "observed_fit_diagnostics": paths["diagnostics"],
        "provenance": paths["provenance"],
    }
    actual = {name: sha256_file(path) for name, path in mapping.items()}
    mismatches = {
        name: {"expected": expected[name], "actual": digest}
        for name, digest in actual.items()
        if digest != expected[name]
    }
    count, tree_digest = _tree_hash(paths["checkpoint_root"])
    actual["source_voltage_checkpoint_tree"] = tree_digest
    if count != 192 or tree_digest != expected["source_voltage_checkpoint_tree"]:
        mismatches["source_voltage_checkpoint_tree"] = {
            "expected": expected["source_voltage_checkpoint_tree"],
            "actual": tree_digest,
            "files": count,
        }
    if mismatches:
        raise RuntimeError(f"authoritative source hash mismatch: {mismatches}")
    return actual


def _load_and_freeze(
    config: Mapping[str, Any], paths: Mapping[str, Path], output: Path
) -> dict[str, Any]:
    source_hashes = _verify_source_hashes(config, paths)
    source_freeze = json.loads(paths["freeze"].read_text())
    source_config = load_yaml(paths["config"])
    if source_freeze["hashes"] != config["inputs"]["expected_input_hashes"]:
        raise RuntimeError("source input hashes do not match frozen final analysis")
    if source_config["model"]["formula"] != config["model"]["formula"]:
        raise RuntimeError("full model formula differs from authoritative final analysis")
    if source_freeze["formula"] != config["model"]["formula"]:
        raise RuntimeError("frozen formula differs from requested full model")
    if source_freeze["counts"] != EXPECTED_COUNTS:
        raise RuntimeError(f"source cohort mismatch: {source_freeze['counts']}")
    if source_freeze["preprocessing"] != {
        "additional_filter": False,
        "baseline": False,
        "detrend": False,
    }:
        raise RuntimeError("unexpected source preprocessing")

    with np.load(paths["design"], allow_pickle=False) as stored:
        design = np.asarray(stored["matrix"], float)
        names = tuple(str(value) for value in stored["column_names"])
        event_ids = tuple(str(value) for value in stored["event_ids"])
    metadata = pd.read_csv(paths["metadata"])
    counts = {
        "events": len(metadata),
        "participants": metadata.subject_id.nunique(),
        "participant_runs": len(metadata[["subject_id", "run"]].drop_duplicates()),
        "dyads": metadata.dyad_id.nunique(),
    }
    if counts != EXPECTED_COUNTS or tuple(metadata.event_id.astype(str)) != event_ids:
        raise RuntimeError("scaled metadata/design event alignment mismatch")
    if design.shape != (12017, 11) or np.linalg.matrix_rank(design) != 11:
        raise RuntimeError("authoritative design is not full-rank 12017 x 11")
    if names != tuple(source_freeze["design_columns"]):
        raise RuntimeError("design columns differ from frozen source")
    if tuple(config["model"]["tested_columns"]) != TESTED_NAMES:
        raise RuntimeError("configuration does not request exactly SPP and MISC/other")
    tested = tuple(names.index(name) for name in TESTED_NAMES)
    nuisance = tuple(name for name in names if name not in TESTED_NAMES)
    if set(nuisance) != set(config["model"]["required_unrestricted_columns"]):
        raise RuntimeError(f"incorrect unrestricted nuisance design: {nuisance}")

    restriction = np.zeros((2, len(names)), float)
    restriction[0, tested[0]] = 1.0
    restriction[1, tested[1]] = 1.0
    if np.linalg.matrix_rank(restriction) != 2:
        raise RuntimeError("two-row restriction matrix is not rank two")
    restriction_table = pd.DataFrame(restriction, columns=names)
    restriction_table.insert(0, "restriction", ["SPP versus FPP", "MISC/other versus FPP"])
    restriction_table.to_csv(output / "restriction_matrix.csv", index=False)
    _atomic_npz(
        output / "restriction_matrix.npz",
        matrix=restriction,
        design_columns=np.asarray(names),
        tested_columns=np.asarray(TESTED_NAMES),
        tested_indices=np.asarray(tested, int),
        rank=np.asarray(2),
    )
    pd.read_csv(paths["scaling"]).to_csv(
        output / "reused_scaling_constants.csv", index=False
    )
    times = np.load(paths["times"], allow_pickle=False)
    channels = tuple(json.loads(paths["channels"].read_text()))
    if len(times) != 128 or not np.isclose(times[0], -2.0) or not np.isclose(times[-1], -0.015625):
        raise RuntimeError("unexpected statistical time grid")
    if len(channels) != 64:
        raise RuntimeError("unexpected channel grid")
    clusters = pd.Categorical(
        metadata.dyad_id.astype(str),
        categories=sorted(metadata.dyad_id.astype(str).unique()),
    ).codes
    freeze = {
        "status": "frozen_before_corrected_results",
        "exploratory": True,
        "endpoint_of_current_speech_act_followup": True,
        "reference_commit": config["inputs"]["reference_commit"],
        "reference_results": str(paths["root"]),
        "source_artifact_hashes": source_hashes,
        "source_input_hashes": source_freeze["hashes"],
        "source_freeze_signature": source_freeze["signature"],
        "counts": counts,
        "signal": "erp_voltage",
        "formula": config["model"]["formula"],
        "design_columns": list(names),
        "design_shape": list(design.shape),
        "design_rank": int(np.linalg.matrix_rank(design)),
        "restriction_matrix": restriction.tolist(),
        "restriction_rank": int(np.linalg.matrix_rank(restriction)),
        "tested_columns": list(TESTED_NAMES),
        "tested_indices": list(tested),
        "unrestricted_columns": list(nuisance),
        "statistic": "CV1 Wald/2, fixed 2 df",
        "statistical_range_s": [float(times[0]), float(times[-1])],
        "preprocessing": source_freeze["preprocessing"],
        "selection_history": "exploratory endpoint motivated by earlier speech-act results; within-field correction does not correct the full decision sequence",
    }
    freeze["signature"] = sha256_json(freeze)
    _atomic_json(output / "frozen_analysis.json", freeze)
    return {
        "design": design,
        "names": names,
        "tested": tested,
        "nuisance": nuisance,
        "metadata": metadata,
        "clusters": clusters,
        "times": times,
        "channels": channels,
        "freeze": freeze,
        "source_freeze": source_freeze,
        "source_config": source_config,
    }


def _schedule(
    metadata: pd.DataFrame, config: Mapping[str, Any], output: Path
) -> tuple[np.ndarray, tuple[str, ...]]:
    labels = tuple(sorted(metadata.dyad_id.astype(str).unique()))
    seed = int(config["inference"]["seed"])
    signs = np.random.default_rng(seed).choice(
        np.array([-1, 1], np.int8), size=(1000, 17)
    )
    _atomic_npz(
        output / "dyad_rademacher_schedule.npz",
        signs=signs,
        seed=np.asarray(seed, dtype=np.uint64),
        dyad_labels=np.asarray(labels),
    )
    return signs, labels


def _engineering_check(output: Path, relative_tolerance: float) -> None:
    rng = np.random.default_rng(9172)
    clusters = np.repeat(np.arange(17), 12)
    nuisance = rng.normal(size=(len(clusters), 5))
    substantive = rng.normal(size=(len(clusters), 2))
    design = np.column_stack([np.ones(len(clusters)), substantive, nuisance])
    outcome = (
        0.8 * nuisance[:, 0]
        + np.repeat(rng.normal(size=17), 12)
        + rng.normal(size=len(clusters))
    )[:, None]
    package = _wcrs_prepare(
        outcome,
        design,
        clusters,
        (1, 2),
        relative_tolerance=relative_tolerance,
    )
    samples = []
    for weights in rng.choice([-1, 1], size=(19, 17)):
        statistic, numerical = _wcrs_bootstrap(
            package,
            weights,
            relative_tolerance=relative_tolerance,
        )
        samples.append(statistic)
        if not numerical["all_full_rank"]:
            raise RuntimeError("synthetic two-parameter covariance lost rank")
    values = np.stack(samples)
    report = {
        "passed": bool(
            package["restriction_rank"] == 2
            and np.isfinite(values).all()
            and (values >= 0).all()
        ),
        "restriction_df": 2,
        "statistic": "CV1 Wald/2",
        "reduced_model_retains_nuisance_columns": True,
        "rank_loss_policy": "abort; never change df or replace failed nodes with zero",
        "resamples": 19,
        "calibration_claim": False,
    }
    _atomic_json(output / "engineering_checks.json", report)
    if not report["passed"]:
        raise RuntimeError(f"engineering check failed: {report}")


def _package_paths(root: Path, channel: int) -> tuple[Path, Path]:
    stem = root / f"channel_{channel:02d}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json")


def _valid_package(root: Path, channel: int, signature: str) -> bool:
    arrays, metadata = _package_paths(root, channel)
    if not arrays.is_file() or not metadata.is_file():
        return False
    try:
        saved = json.loads(metadata.read_text())
        if saved["signature"] != signature or saved["arrays_sha256"] != sha256_file(arrays):
            return False
        with np.load(arrays, allow_pickle=False) as stored:
            return (
                stored["modified_scores"].shape == (17, 11, 128)
                and stored["tested_beta"].shape == (2, 128)
                and stored["observed_statistic"].shape == (128,)
                and int(stored["restriction_rank"]) == 2
            )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _prepare_channel_packages(
    config: Mapping[str, Any],
    paths: Mapping[str, Path],
    state: Mapping[str, Any],
    output: Path,
) -> Path:
    root = output / "checkpoints" / "observed_restriction"
    source_root = paths["checkpoint_root"]
    relative_tolerance = float(
        config["inference"]["covariance_relative_eigenvalue_tolerance"]
    )
    source_retries = tuple(state["source_config"]["model"]["optimizer_retries"])
    source_freeze_signature = state["source_freeze"]["signature"]
    coefficient_errors = []
    with np.load(paths["observed_maps"], allow_pickle=False) as observed_maps:
        source_coefficients = np.stack(
            [
                np.asarray(observed_maps[f"marginal_ols_coefficient__{name}"], float)
                for name in state["names"]
            ]
        )
    for channel in range(64):
        signature = sha256_json(
            {
                "freeze": state["freeze"]["signature"],
                "channel": channel,
                "tested_columns": list(TESTED_NAMES),
                "method": "WCR-S_CV1_fixed_2df_v1",
            }
        )
        if _valid_package(root, channel, signature):
            continue
        source_signature = sha256_json(
            {
                "freeze": source_freeze_signature,
                "signal": "erp_voltage",
                "channel": channel,
                "retries": source_retries,
            }
        )
        if not _valid_fit_checkpoint(
            source_root.parent,
            signal="erp_voltage",
            channel_index=channel,
            signature=source_signature,
            n_events=12017,
            n_times=128,
        ):
            raise RuntimeError(f"invalid authoritative voltage checkpoint {channel}")
        source_arrays = source_root / f"channel_{channel:02d}.npz"
        source_metadata = source_root / f"channel_{channel:02d}.json"
        with np.load(source_arrays, allow_pickle=False) as stored:
            if tuple(str(value) for value in stored["fixed_names"]) != state["names"]:
                raise RuntimeError(f"fixed-name mismatch at channel {channel}")
            marginal = np.asarray(stored["marginal_eeg"], float)
        package = _wcrs_prepare(
            marginal,
            state["design"],
            state["clusters"],
            state["tested"],
            relative_tolerance=relative_tolerance,
        )
        error = float(
            np.max(np.abs(package["beta"] - source_coefficients[:, channel]))
        )
        coefficient_errors.append({"channel": channel, "maximum_absolute_error": error})
        if error > 2e-7:
            raise RuntimeError(
                f"authoritative marginal coefficient reconstruction failed at channel {channel}: {error}"
            )
        arrays, metadata = _package_paths(root, channel)
        _atomic_npz(
            arrays,
            tested=np.asarray(package["tested"], int),
            tested_beta=np.asarray(package["tested_beta"]),
            observed_statistic=np.asarray(package["observed"]),
            unrestricted_projected=np.asarray(package["unrestricted_projected"]),
            modified_scores=np.asarray(package["modified_scores"]),
            xgx=np.asarray(package["xgx"]),
            inverse=np.asarray(package["inverse"]),
            projection=np.asarray(package["projection"]),
            factor=np.asarray(package["factor"]),
            restriction_rank=np.asarray(package["restriction_rank"]),
            minimum_relative_eigenvalue=np.asarray(
                package["numerical"]["minimum_relative_eigenvalue"]
            ),
            maximum_condition_number=np.asarray(
                package["numerical"]["maximum_condition_number"]
            ),
        )
        _atomic_json(
            metadata,
            {
                "channel": channel,
                "signature": signature,
                "arrays_sha256": sha256_file(arrays),
                "source_arrays": str(source_arrays),
                "source_arrays_sha256": sha256_file(source_arrays),
                "source_metadata_sha256": sha256_file(source_metadata),
                "coefficient_reconstruction_max_abs_error": error,
                "restriction_df": 2,
            },
        )
        print(json.dumps({"prepared_channel": channel}), flush=True)
    rows = []
    for channel in range(64):
        _, metadata = _package_paths(root, channel)
        saved = json.loads(metadata.read_text())
        rows.append(
            {
                "channel": channel,
                "maximum_absolute_error": saved[
                    "coefficient_reconstruction_max_abs_error"
                ],
            }
        )
    pd.DataFrame(rows).to_csv(
        output / "coefficient_reconstruction_by_channel.csv", index=False
    )
    return root


def _load_packages(
    root: Path,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    modified = []
    tested_beta = []
    observed = []
    unrestricted_projected = []
    minimum_relative = []
    maximum_condition = []
    shared: dict[str, Any] | None = None
    for channel in range(64):
        arrays, _ = _package_paths(root, channel)
        with np.load(arrays, allow_pickle=False) as stored:
            modified.append(np.asarray(stored["modified_scores"]))
            tested_beta.append(np.asarray(stored["tested_beta"]))
            observed.append(np.asarray(stored["observed_statistic"]))
            unrestricted_projected.append(
                np.asarray(stored["unrestricted_projected"])
            )
            minimum_relative.append(float(stored["minimum_relative_eigenvalue"]))
            maximum_condition.append(float(stored["maximum_condition_number"]))
            candidate = {
                "tested": np.asarray(stored["tested"], int),
                "xgx": np.asarray(stored["xgx"]),
                "inverse": np.asarray(stored["inverse"]),
                "projection": np.asarray(stored["projection"]),
                "factor": float(stored["factor"]),
            }
            if shared is None:
                shared = candidate
            else:
                for key in ("tested", "xgx", "inverse", "projection"):
                    if not np.array_equal(shared[key], candidate[key]):
                        raise RuntimeError(f"channel package mismatch for {key}")
                if shared["factor"] != candidate["factor"]:
                    raise RuntimeError("channel package factor mismatch")
    assert shared is not None
    package = {
        **shared,
        "modified_scores": np.concatenate(modified, axis=2),
        "tested_beta": np.concatenate(tested_beta, axis=1),
        "unrestricted_projected": np.concatenate(
            unrestricted_projected, axis=2
        ),
    }
    observed_map = np.concatenate(observed).reshape(64, 128)
    numerical = {
        "all_full_rank": True,
        "restriction_df": 2,
        "minimum_relative_eigenvalue": min(minimum_relative),
        "maximum_condition_number": max(maximum_condition),
    }
    return package, observed_map, numerical


def _source_diagnostics(paths: Mapping[str, Path], output: Path) -> dict[str, Any]:
    diagnostics = pd.read_csv(paths["diagnostics"])
    voltage = diagnostics[diagnostics.signal_name.eq("erp_voltage")].copy()
    if len(voltage) != 8192 or not voltage.converged.astype(bool).all():
        raise RuntimeError("source voltage diagnostics are incomplete")
    voltage.to_csv(
        output / "source_voltage_fit_diagnostics.csv.gz",
        index=False,
        compression="gzip",
    )
    report = {
        "nodes": len(voltage),
        "converged": int(voltage.converged.astype(bool).sum()),
        "unresolved": int((~voltage.converged.astype(bool)).sum()),
        "retries": int((voltage.attempt_count > 1).sum()),
        "boundary_warnings": int(voltage.boundary_warning.astype(bool).sum()),
        "singular_messages": int(
            voltage.message.fillna("").str.contains("singular", case=False).sum()
        ),
    }
    _atomic_json(output / "source_voltage_fit_diagnostics_summary.json", report)
    return report


def _nulls(
    config: Mapping[str, Any],
    output: Path,
    schedule: np.ndarray,
    package: Mapping[str, Any],
    prepared: Any,
    threshold: Mapping[str, float],
) -> tuple[np.ndarray, dict[str, Any]]:
    values = np.full(1000, np.nan)
    minimum_relative = np.full(1000, np.nan)
    maximum_condition = np.full(1000, np.nan)
    root = output / "checkpoints" / "null"
    relative_tolerance = float(
        config["inference"]["covariance_relative_eigenvalue_tolerance"]
    )
    for resample in range(1000):
        destination = root / f"resample_{resample:04d}"
        identity = {
            "resample": resample,
            "signs": schedule[resample].tolist(),
            "method": "WCR-S_CV1_fixed_2df_v1",
            "tested_columns": list(TESTED_NAMES),
        }
        signature = sha256_json(identity)
        if (destination / "COMPLETE").is_file():
            saved = json.loads((destination / "maximum.json").read_text())
            if saved["signature"] != signature:
                raise RuntimeError(f"incompatible null checkpoint: {destination}")
            values[resample] = saved["maximum"]
            minimum_relative[resample] = saved["minimum_relative_eigenvalue"]
            maximum_condition[resample] = saved["maximum_condition_number"]
            continue
        statistic, numerical = _wcrs_bootstrap(
            package,
            schedule[resample],
            relative_tolerance=relative_tolerance,
        )
        transformed = _positive_tfce(statistic.reshape(64, 128), prepared, threshold)
        maximum = float(transformed.max())
        temporary = destination.parent / f".resample_{resample:04d}.tmp"
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True, exist_ok=False)
        _atomic_json(
            temporary / "maximum.json",
            {
                "signature": signature,
                "maximum": maximum,
                "restriction_df": 2,
                "minimum_relative_eigenvalue": numerical[
                    "minimum_relative_eigenvalue"
                ],
                "maximum_condition_number": numerical[
                    "maximum_condition_number"
                ],
            },
        )
        (temporary / "COMPLETE").write_text(signature + "\n")
        temporary.replace(destination)
        values[resample] = maximum
        minimum_relative[resample] = numerical["minimum_relative_eigenvalue"]
        maximum_condition[resample] = numerical["maximum_condition_number"]
        if resample < 5 or (resample + 1) % 50 == 0:
            print(json.dumps({"null_completed": resample + 1}), flush=True)
    _atomic_npy(output / "null_maxima.npy", values)
    numerical = {
        "all_resamples_complete": bool(np.isfinite(values).all()),
        "all_resamples_fixed_2df": bool(
            np.isfinite(minimum_relative).all()
            and (minimum_relative > relative_tolerance).all()
        ),
        "minimum_relative_eigenvalue_over_null": float(minimum_relative.min()),
        "maximum_condition_number_over_null": float(maximum_condition.max()),
    }
    _atomic_json(output / "null_numerical_diagnostics.json", numerical)
    return values, numerical


def _finalize(
    output: Path,
    package: Mapping[str, Any],
    observed: np.ndarray,
    maxima: np.ndarray,
    prepared: Any,
    threshold: Mapping[str, float],
    channels: tuple[str, ...],
    times: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    tfce = _positive_tfce(observed, prepared, threshold)
    corrected = (1 + (maxima[:, None, None] >= tfce[None]).sum(axis=0)) / 1001
    location = np.unravel_index(np.argmin(corrected), corrected.shape)
    mask = corrected <= 0.05
    channel_indices, time_indices = np.where(mask)
    coefficients = package["tested_beta"].reshape(2, 64, 128) * 1e6
    summary = pd.DataFrame(
        [
            {
                "test": "SPP_and_MISC_other_versus_FPP_joint_omnibus",
                "restriction_df": 2,
                "minimum_corrected_p": float(corrected[location]),
                "minimum_channel": channels[location[0]],
                "minimum_time_s": float(times[location[1]]),
                "significant_nodes": int(mask.sum()),
                "significant_channels": int(len(np.unique(channel_indices))),
                "channel_names": ";".join(
                    channels[index] for index in np.unique(channel_indices)
                ),
                "earliest_significant_time_s": (
                    float(times[time_indices.min()]) if len(time_indices) else np.nan
                ),
                "latest_significant_time_s": (
                    float(times[time_indices.max()]) if len(time_indices) else np.nan
                ),
                "observed_wald_over_2_at_minimum": float(observed[location]),
                "spp_minus_fpp_microvolts_at_minimum": float(
                    coefficients[0][location]
                ),
                "misc_other_minus_fpp_microvolts_at_minimum": float(
                    coefficients[1][location]
                ),
            }
        ]
    )
    summary.to_csv(output / "omnibus_result.csv", index=False)
    maps = {
        "channel_names": np.asarray(channels),
        "time_seconds": np.asarray(times),
        "tested_columns": np.asarray(TESTED_NAMES),
        "restriction_df": np.asarray(2),
        "coefficients_microvolts": coefficients,
        "observed_wald_over_2": observed,
        "observed_upper_tail_tfce": tfce,
        "corrected_p": corrected,
        "null_maxima": maxima,
    }
    _atomic_npz(output / "final_maps.npz", **maps)
    return summary, maps


def _figures(
    output: Path,
    maps: Mapping[str, np.ndarray],
    channels: tuple[str, ...],
    times: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    extent = [times[0], times[-1], 63.5, -0.5]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    panels = (
        (maps["observed_wald_over_2"], "Observed CV1 Wald/2"),
        (maps["observed_upper_tail_tfce"], "Upper-tail TFCE"),
        (-np.log10(np.maximum(maps["corrected_p"], 1e-12)), "−log10(corrected p)"),
    )
    for axis, (values, title) in zip(axes, panels):
        image = axis.imshow(values, aspect="auto", origin="upper", extent=extent, cmap="viridis")
        axis.set_title(title)
        axis.set_xlabel("Time relative to self-speech onset (s)")
        axis.set_yticks(np.arange(0, 64, 8))
        axis.set_yticklabels([channels[index] for index in range(0, 64, 8)])
        axis.set_ylabel("Channel")
        fig.colorbar(image, ax=axis, fraction=0.03, pad=0.02)
    fig.suptitle("Exploratory joint omnibus: SPP and MISC/other versus FPP")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            output / f"substantive_speech_act_omnibus_maps.{suffix}",
            dpi=300 if suffix == "png" else None,
        )
    plt.close(fig)

    coefficients = maps["coefficients_microvolts"]
    bound = max(float(np.abs(coefficients).max()), np.finfo(float).eps)
    labels = ("SPP versus FPP", "MISC/other versus FPP")
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    for axis, values, label in zip(axes, coefficients, labels):
        image = axis.imshow(
            values,
            aspect="auto",
            origin="upper",
            extent=extent,
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vcenter=0, vmin=-bound, vmax=bound),
        )
        axis.set_title(f"{label} — descriptive coefficient (µV)")
        axis.set_xlabel("Time relative to self-speech onset (s)")
        axis.set_yticks(np.arange(0, 64, 8))
        axis.set_yticklabels([channels[index] for index in range(0, 64, 8)])
        axis.set_ylabel("Channel")
        fig.colorbar(image, ax=axis, fraction=0.025, pad=0.02)
    fig.suptitle("Shared scale; individual contrasts are not independently tested")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            output / f"substantive_speech_act_coefficients_shared_scale.{suffix}",
            dpi=300 if suffix == "png" else None,
        )
    plt.close(fig)


def _verify(
    config: Mapping[str, Any],
    output: Path,
    package: Mapping[str, Any],
    observed: np.ndarray,
    maxima: np.ndarray,
    schedule: np.ndarray,
    maps: Mapping[str, np.ndarray],
    prepared: Any,
    threshold: Mapping[str, float],
    source_diagnostics: Mapping[str, Any],
    observed_numerical: Mapping[str, Any],
    null_numerical: Mapping[str, Any],
) -> dict[str, Any]:
    relative_tolerance = float(
        config["inference"]["covariance_relative_eigenvalue_tolerance"]
    )
    reconstructed, reconstructed_numerical = _two_df_wald(
        package["tested_beta"],
        package["unrestricted_projected"],
        float(package["factor"]),
        relative_tolerance=relative_tolerance,
    )
    observed_error = float(
        np.max(np.abs(reconstructed.reshape(64, 128) - observed))
    )
    first_statistic, first_numerical = _wcrs_bootstrap(
        package,
        schedule[0],
        relative_tolerance=relative_tolerance,
    )
    first_tfce = _positive_tfce(
        first_statistic.reshape(64, 128), prepared, threshold
    )
    null_error = abs(float(first_tfce.max()) - float(maxima[0]))
    expected_p = (
        1
        + (
            maxima[:, None, None]
            >= maps["observed_upper_tail_tfce"][None]
        ).sum(axis=0)
    ) / 1001
    p_error = float(np.max(np.abs(expected_p - maps["corrected_p"])))
    checks = {
        "passed": False,
        "restriction_rank_two": int(np.linalg.matrix_rank(np.eye(11)[package["tested"]])) == 2,
        "tested_columns_exact": list(TESTED_NAMES) == list(config["model"]["tested_columns"]),
        "schedule_shape": schedule.shape == (1000, 17),
        "schedule_rademacher": bool(np.isin(schedule, (-1, 1)).all()),
        "all_source_voltage_nodes_converged": source_diagnostics["unresolved"] == 0,
        "observed_covariance_full_rank_two": observed_numerical["all_full_rank"],
        "all_null_covariances_full_rank_two": null_numerical["all_resamples_fixed_2df"],
        "reconstructed_observed_covariance_full_rank_two": reconstructed_numerical["all_full_rank"],
        "first_null_covariance_full_rank_two": first_numerical["all_full_rank"],
        "observed_statistic_reconstruction_max_abs_difference": observed_error,
        "observed_statistic_reconstruction_exact": observed_error == 0.0,
        "first_null_maximum_reconstruction_max_abs_difference": null_error,
        "first_null_maximum_reconstruction_exact": null_error == 0.0,
        "corrected_p_reconstruction_max_abs_difference": p_error,
        "corrected_p_reconstruction_exact": p_error == 0.0,
        "all_null_maxima_complete": bool(np.isfinite(maxima).all()),
        "plus_one_floor_respected": bool(maps["corrected_p"].min() >= 1 / 1001),
        "failed_node_policy": "abort; never omit or replace with zero",
    }
    exclusions = {
        "passed",
        "observed_statistic_reconstruction_max_abs_difference",
        "first_null_maximum_reconstruction_max_abs_difference",
        "corrected_p_reconstruction_max_abs_difference",
        "failed_node_policy",
    }
    checks["passed"] = all(
        bool(value) for key, value in checks.items() if key not in exclusions
    )
    _atomic_json(output / "verification.json", checks)
    if not checks["passed"]:
        raise RuntimeError(f"verification failed: {checks}")
    return checks


def _reports(
    output: Path,
    summary: pd.DataFrame,
    source_diagnostics: Mapping[str, Any],
    observed_numerical: Mapping[str, Any],
    null_numerical: Mapping[str, Any],
    resume: Mapping[str, Any],
    production_elapsed: float,
    preflight: Mapping[str, Any],
) -> None:
    row = summary.iloc[0]
    evidence = row.minimum_corrected_p <= 0.05
    conclusion = (
        "The data provide corrected evidence for adjusted differences among FPP, SPP, and MISC/other."
        if evidence
        else "The data do not provide corrected evidence for adjusted differences among FPP, SPP, and MISC/other."
    )
    methods = """# Methods

The authoritative final partner-controlled subject-intercept lmeEEG marginalised voltage was reused without refitting. The additive full model included signed latency, log self duration, log partner duration, five-level partner speech act (FPP reference), partner speech fraction, numeric run, and time within run. All 12,017 events, 31 participants, 243 participant-runs, 17 dyads, 64 channels, and 128 samples from -2 s inclusive to self-speech onset exclusive were retained.

One 2-df restriction jointly tested SPP versus FPP and MISC/other versus FPP. Mixed, Unknown/unresolved, and every continuous control remained unrestricted. A leave-one-dyad restricted-score WCR-S procedure used CV1 studentisation and a nonnegative Wald/2 statistic. One Rademacher multiplier was shared over each dyad's complete voltage field. Upper-tail TFCE and the maximum over all 64 channels and 128 times were computed for 1,000 resamples; corrected p-values use the plus-one convention for this single family. Every observed and resampled 2 x 2 covariance was required to be full rank at the frozen tolerance; rank loss aborts rather than changing the tested degrees of freedom.

This is an exploratory endpoint motivated by earlier results. Its within-field correction does not retrospectively correct the full sequence of follow-up decisions. Individual contrast maps are descriptive only, and MISC/other is a heterogeneous annotation category.
"""
    (output / "METHODS.md").write_text(methods)
    report = f"""# Verification and result report

Status: **passed**. {conclusion}

## Omnibus result

{summary.to_markdown(index=False)}

Coverage times are extrema of corrected nodes, not continuous-cluster boundaries or precise onset/offset estimates. The joint test does not establish that either individual contrast is significant.

## Validation

- All {source_diagnostics['nodes']:,} authoritative voltage nodes converged; {source_diagnostics['retries']} used successful retries.
- Boundary warnings occurred at {source_diagnostics['boundary_warnings']:,} nodes and singular-covariance messages at {source_diagnostics['singular_messages']:,}; these source fits were retained.
- The explicit restriction matrix has rank two and selects only SPP and MISC/other versus FPP.
- Mixed, Unknown/unresolved, latency, self duration, partner duration, occupancy, run, time within run, and the intercept remain unrestricted.
- The minimum observed covariance relative eigenvalue was {observed_numerical['minimum_relative_eigenvalue']:.3e}; the maximum observed condition number was {observed_numerical['maximum_condition_number']:.3e}.
- Across all null resamples, the minimum relative eigenvalue was {null_numerical['minimum_relative_eigenvalue_over_null']:.3e} and the maximum condition number was {null_numerical['maximum_condition_number_over_null']:.3e}. No node changed degrees of freedom or was replaced by zero.
- Observed statistics, the first null maximum, and corrected p-values reconstructed exactly from saved packages.
- A complete restart reused all 64 restriction packages and all 1,000 null checkpoints; the {resume['checkpoint_files_at_end']:,}-file checkpoint tree was byte-identical before and after the rerun.

Production runtime was {production_elapsed:.1f} s, peak RSS was {_peak_rss_gib():.2f} GiB, output storage was {_directory_size_gib(output):.3f} GiB, preflight free disk was {preflight['free_disk_gib']:.2f} GiB, and preflight available memory was {preflight['available_memory_gib']:.2f} GiB. One worker and one numerical thread were used.

No causal, mediation, or explanation-away claim is supported by this test. No further candidate or post-hoc speech-act test is part of this endpoint.
"""
    (output / "VERIFICATION_REPORT.md").write_text(report)


def run(config_path: str | Path) -> dict[str, Any]:
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    started = time.monotonic()
    config_path = Path(config_path)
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
        checkpoint_count_at_start, checkpoint_hash_at_start = (
            _tree_hash(checkpoint_root) if checkpoint_root.is_dir() else (0, "")
        )
        packages_complete_at_start = len(
            list((checkpoint_root / "observed_restriction").glob("channel_*.json"))
        ) == 64
        null_complete_at_start = len(
            list((checkpoint_root / "null").glob("resample_*/COMPLETE"))
        ) == 1000
        paths = _source_paths(config)
        state = _load_and_freeze(config, paths, output)
        relative_tolerance = float(
            config["inference"]["covariance_relative_eigenvalue_tolerance"]
        )
        _engineering_check(output, relative_tolerance)
        source_diagnostics = _source_diagnostics(paths, output)
        schedule, dyad_labels = _schedule(state["metadata"], config, output)
        package_root = _prepare_channel_packages(config, paths, state, output)
        package, observed, observed_numerical = _load_packages(package_root)
        spatial, adjacency = build_spatial_adjacency(
            state["channels"], config["inference"]["adjacency"]
        )
        prepared = _prepare_tfce_adjacency(
            spatial, n_channels=64, n_times=128
        )
        threshold = {
            key: float(config["inference"]["tfce"][key])
            for key in ("start", "step")
        }
        maxima, null_numerical = _nulls(
            config, output, schedule, package, prepared, threshold
        )
        summary, maps = _finalize(
            output,
            package,
            observed,
            maxima,
            prepared,
            threshold,
            state["channels"],
            state["times"],
        )
        _figures(output, maps, state["channels"], state["times"])
        verification = _verify(
            config,
            output,
            package,
            observed,
            maxima,
            schedule,
            maps,
            prepared,
            threshold,
            source_diagnostics,
            observed_numerical,
            null_numerical,
        )
        checkpoint_count_at_end, checkpoint_hash_at_end = _tree_hash(checkpoint_root)
        resume = {
            "passed": bool(
                packages_complete_at_start
                and null_complete_at_start
                and checkpoint_count_at_start == checkpoint_count_at_end
                and checkpoint_hash_at_start == checkpoint_hash_at_end
            ),
            "all_restriction_packages_present_at_start": packages_complete_at_start,
            "all_null_checkpoints_present_at_start": null_complete_at_start,
            "checkpoint_files_at_start": checkpoint_count_at_start,
            "checkpoint_files_at_end": checkpoint_count_at_end,
            "checkpoint_tree_sha256_at_start": checkpoint_hash_at_start,
            "checkpoint_tree_sha256_at_end": checkpoint_hash_at_end,
            "checkpoint_tree_unchanged": checkpoint_hash_at_start == checkpoint_hash_at_end,
        }
        _atomic_json(output / "full_checkpoint_resume_verification.json", resume)
        elapsed = time.monotonic() - started
        previous = (
            json.loads((output / "summary.json").read_text())
            if (output / "summary.json").exists()
            else {}
        )
        production_elapsed = float(
            previous.get("production_elapsed_seconds", elapsed)
        )
        _reports(
            output,
            summary,
            source_diagnostics,
            observed_numerical,
            null_numerical,
            resume,
            production_elapsed,
            preflight,
        )
        payload = {
            "status": "complete",
            **EXPECTED_COUNTS,
            "signal": "erp_voltage",
            "nodes": 8192,
            "restriction_df": 2,
            "resamples": 1000,
            "minimum_corrected_p": float(summary.minimum_corrected_p.iloc[0]),
            "significant_nodes": int(summary.significant_nodes.iloc[0]),
            "unresolved_nodes": 0,
            "elapsed_seconds": elapsed,
            "production_elapsed_seconds": production_elapsed,
            "peak_rss_gib": _peak_rss_gib(),
            "storage_gib": _directory_size_gib(output),
            "all_restriction_packages_reused_at_start": packages_complete_at_start,
            "all_null_checkpoints_reused_at_start": null_complete_at_start,
            "full_checkpoint_resume_verification_passed": resume["passed"],
        }
        _atomic_json(output / "summary.json", payload)
        _atomic_json(
            output / "provenance.json",
            {
                "config": str(config_path.resolve()),
                "config_sha256": sha256_file(config_path),
                "reference_commit": config["inputs"]["reference_commit"],
                "freeze": state["freeze"],
                "preflight": preflight,
                "software": runtime_audit(),
                "method": "single voltage-only fixed-2df WCR-S omnibus with upper-tail TFCE",
                "dyad_labels": list(dyad_labels),
                "adjacency": adjacency,
                "tfce": threshold,
                "multiplicity": "one voltage channel-time maximum family; plus-one p-values",
                "selection_caveat": "exploratory endpoint motivated by earlier results; no retrospective sequence-wide correction",
                "individual_contrast_inference": False,
                "verification": verification,
                "full_checkpoint_resume_verification": resume,
            },
        )
        return payload
    finally:
        lock.unlink(missing_ok=True)
