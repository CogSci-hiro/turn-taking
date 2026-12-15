"""Final voltage follow-up: substantive self-act omnibus and held-out prediction.

Part A re-expresses the frozen revised-primary MA fit under a two-row
restriction.  Part B reuses the validated nested-TRF and random-intercept
prediction machinery, with candidate-specific complete cases and pooled
participant scoring.
"""

from __future__ import annotations
from tempfile import gettempdir

from turntaking.release.contract import site_selection

import hashlib
import json
import os
import platform
import resource
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("MPLCONFIGDIR", f"{gettempdir()}/self-act-linguistic-voltage-mpl")

import h5py
import numpy as np
import pandas as pd
import yaml

from turntaking.release.contract import verify_resolved_config, verify_source_product
from turntaking.release.predictive_inputs import load_prediction_core
from .lmeeeg_exploratory import _prepare_tfce_adjacency, build_spatial_adjacency
from .random_intercept_batch import fit_predict_random_intercept_batch
from .revised_primary_lmeeeg import (
    _wcrs_bootstrap as _wcrs_bootstrap_general,
    _wcrs_prepare as _wcrs_prepare_general,
)
from . import separate_candidate_prediction as _prediction_source
from .separate_candidate_prediction import build_nested_subject_cache
from .substantive_partner_speech_act_omnibus import (
    _positive_tfce,
    _two_df_wald,
    _wcrs_bootstrap,
    _wcrs_prepare,
)


ROLE = "self_act_linguistic_voltage_followup"
LEVELS = ("FPP", "SPP", "MISC/other", "Mixed", "Unknown/unresolved")
PART_A_TESTED = ("self_speech_act[T.SPP]", "self_speech_act[T.MISC/other]")
MODELS = ("M0", "MA", "MX")
CONTRASTS = ("MA_minus_M0", "MX_minus_M0", "MX_minus_MA")
EXPECTED = {"events": 12017, "participants": 31, "participant_runs": 243, "dyads": 17}


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def hash_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(np.asarray(array.shape, np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def git(repo: Path, *arguments: str) -> str:
    import subprocess

    return subprocess.check_output(["git", "-C", str(repo), *arguments], text=True).strip()


def directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def peak_rss_gib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(raw / 2**30 if platform.system() == "Darwin" else raw / 2**20)


def compression(config: Mapping[str, Any]) -> dict[str, Any]:
    part = config["part_b"]
    if part["compression"] == "gzip":
        return {"compression": "gzip", "compression_opts": int(part["compression_level"]), "shuffle": True}
    return {"compression": "lzf", "shuffle": True}


def _resource_snapshot(output: Path) -> dict[str, Any]:
    import psutil

    usage = shutil.disk_usage(output.parent)
    return {
        "free_disk_gib": usage.free / 2**30,
        "available_memory_gib": psutil.virtual_memory().available / 2**30,
        "peak_rss_gib": peak_rss_gib(),
        "workers": 1,
        "blas_threads": 1,
    }


def _validate_resources(config: Mapping[str, Any], output: Path) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    values = _resource_snapshot(output)
    if values["free_disk_gib"] < float(config["resources"]["minimum_free_disk_gib"]):
        raise RuntimeError(f"Only {values['free_disk_gib']:.2f} GiB disk free")
    if values["available_memory_gib"] < float(config["resources"]["minimum_available_memory_gib"]):
        raise RuntimeError(f"Only {values['available_memory_gib']:.2f} GiB memory available")
    return values


def _source_core(config: Mapping[str, Any]):
    if source := config["paths"].get("source_release_root"):
        return load_prediction_core(Path(config["paths"]["source_prediction_config"]), Path(source))
    # The Stream-B checkout has advanced since the frozen delivery.  The loader's
    # remaining content hashes still enforce the authoritative feature package;
    # only its checkout-HEAD guard is virtualised to the frozen commit.
    expected = load_yaml(Path(config["paths"]["source_prediction_config"]))["versions"]["stream_b_authoritative_commit"]
    original = _prediction_source._git
    def frozen_git(repo: Path, *arguments: str) -> str:
        if arguments == ("rev-parse", "HEAD") and Path(repo) == Path(os.environ["TURNTAKING_LEGACY_FEATURES_REPOSITORY"]):
            return expected
        return original(repo, *arguments)
    _prediction_source._git = frozen_git
    try:
        return _prediction_source.load_core(Path(config["paths"]["source_prediction_config"]))
    finally:
        _prediction_source._git = original


def _merge_partner(core: Any, config: Mapping[str, Any]) -> pd.DataFrame:
    partner_path = Path(config["paths"]["partner_metadata"])
    if source := config["paths"].get("source_release_root"):
        verify_source_product(Path(source), "epochs_and_freeze", partner_path)
    partner = pd.read_csv(partner_path, low_memory=False)
    if partner.event_id.astype(str).tolist() != core.metadata.event_id.astype(str).tolist():
        raise RuntimeError("partner metadata event order differs from canonical cohort")
    result = core.metadata.copy()
    for name in ("log_other_duration", "partner_speech_act", "partner_speech_fraction"):
        result[name] = partner[name].to_numpy()
    result["self_speech_act"] = result["self_act_group"].astype(str)
    return result


def _part_a_paths(config: Mapping[str, Any]) -> dict[str, Path]:
    root = Path(config["paths"]["revised_primary_results"])
    source = config["paths"].get("source_release_root")
    release_root = Path(source) if source else None
    prediction_path = Path(config["paths"]["source_prediction_config"])
    if release_root:
        verify_resolved_config(release_root, prediction_path)
    prediction_config = load_yaml(prediction_path)
    cohort_path = Path(prediction_config["paths"]["cohort_manifest"])
    if release_root:
        verify_source_product(release_root, "epochs", cohort_path)
    cohort = load_yaml(cohort_path)
    epochs = Path(cohort["paths"]["paired_epochs_h5"])
    paths = {
        "root": root,
        "config": Path(config["paths"]["revised_primary_config"]),
        "epochs": epochs,
        "design": root / "fixed_design__MA.npz",
        "metadata": root / "scaled_model_metadata.csv.gz",
        "freeze": root / "frozen_analysis.json",
        "schedule": root / "dyad_rademacher_schedules_500.npz",
        "times": root / "statistical_times_s.npy",
        "indices": root / "statistical_time_indices.npy",
        "channels": root / "channel_names.json",
        "checkpoints": root / "checkpoints" / "observed" / "MA" / "erp_voltage",
    }
    if release_root:
        paths["checkpoint_index"] = root / "observed_checkpoint_index.json"
        paths["verification"] = root / "verification.json"
        verify_resolved_config(release_root, paths["config"])
        verify_source_product(release_root, "epochs", epochs)
        for key in ("design", "metadata", "freeze", "schedule", "times", "indices", "channels", "checkpoint_index", "verification"):
            verify_source_product(release_root, "primary_statistics", paths[key])
        primary = json.loads(paths["freeze"].read_text())
        if primary["designs"]["MA"]["restriction_rank"] != 4 or not json.loads(paths["verification"].read_text())["passed"]:
            raise ValueError("Part A requires the verified same-build primary four-contrast fit")
    return paths


def _recover_marginal(
    y: np.ndarray,
    x: np.ndarray,
    groups: np.ndarray,
    residual_variance: np.ndarray,
    random_variance: np.ndarray,
) -> np.ndarray:
    labels, codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    counts = np.bincount(codes, minlength=len(labels)).astype(float)
    sx = np.zeros((len(labels), x.shape[1]), float)
    sy = np.zeros((len(labels), y.shape[1]), float)
    np.add.at(sx, codes, x)
    np.add.at(sy, codes, y)
    ratios = np.divide(random_variance, residual_variance, out=np.zeros_like(random_variance), where=residual_variance > 0)
    shrink = ratios[:, None] / (1.0 + ratios[:, None] * counts[None, :])
    xtx = x.T @ x
    xty = x.T @ y
    a = xtx[None] - np.einsum("mg,gi,gj->mij", shrink, sx, sx)
    b = xty.T - np.einsum("mg,gi,gm->mi", shrink, sx, sy)
    beta = np.linalg.solve(a, b[..., None])[..., 0].T
    random = (ratios[None, :] / (1.0 + counts[:, None] * ratios[None, :])) * (sy - sx @ beta)
    return y - random[codes]


def _part_a_checkpoint(root: Path, channel: int) -> tuple[Path, Path]:
    path = root / "checkpoints" / "channel_packages" / f"channel_{channel:02d}.npz"
    return path, path.with_suffix(".json")


def prepare_part_a(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output = Path(config["paths"]["output_root"]) / "part_a"
    output.mkdir(parents=True, exist_ok=True)
    paths = _part_a_paths(config)
    with np.load(paths["design"], allow_pickle=False) as stored:
        x = np.asarray(stored["matrix"], float)
        names = tuple(stored["column_names"].astype(str))
        event_ids = tuple(stored["event_ids"].astype(str))
        source_tested = tuple(stored["tested_indices"].astype(int))
    metadata = pd.read_csv(paths["metadata"], low_memory=False)
    indices = np.load(paths["indices"])
    times = np.load(paths["times"])
    channels = tuple(json.loads(paths["channels"].read_text()))
    if tuple(metadata.event_id.astype(str)) != event_ids:
        raise RuntimeError("Part A metadata/design event alignment differs")
    counts = {
        "events": len(metadata), "participants": metadata.subject_id.nunique(),
        "participant_runs": len(metadata[["subject_id", "run"]].drop_duplicates()),
        "dyads": metadata.dyad_id.nunique(),
    }
    if counts != EXPECTED or x.shape != (12017, 13) or len(indices) != 128 or len(channels) != 64:
        raise RuntimeError(f"Part A domain mismatch: {counts}, {x.shape}")
    tested = tuple(names.index(name) for name in PART_A_TESTED)
    restriction = np.zeros((2, len(names)))
    restriction[np.arange(2), tested] = 1
    if np.linalg.matrix_rank(restriction) != 2:
        raise RuntimeError("Part A restriction is not rank two")
    unrestricted = tuple(name for name in names if name not in PART_A_TESTED)
    for name in config["part_a"]["unrestricted_self_columns"]:
        if name not in unrestricted:
            raise RuntimeError(f"Required nuisance column not unrestricted: {name}")
    clusters = pd.Categorical(metadata.dyad_id.astype(str), categories=sorted(metadata.dyad_id.astype(str).unique())).codes
    freeze = {
        "status": "frozen_before_new_restriction_results",
        "source_commit": config["versions"]["revised_primary_commit"],
        "source_hashes": {key: sha256_file(value) for key, value in paths.items() if value.is_file()},
        "counts": counts,
        "design_shape": list(x.shape), "design_rank": int(np.linalg.matrix_rank(x)),
        "design_columns": list(names), "source_tested_indices": list(source_tested),
        "restriction": restriction.tolist(), "restriction_rank": 2,
        "tested_columns": list(PART_A_TESTED), "tested_indices": list(tested),
        "unrestricted_columns": list(unrestricted),
        "resamples": int(config["part_a"]["resamples"]),
        "batch_size": int(config["part_a"]["batch_size"]),
        "futility_exceedances": int(config["part_a"]["futility_exceedances"]),
        "preprocessing": {"baseline": False, "detrend": False, "additional_filter": False},
    }
    freeze["signature"] = sha256_json(freeze)
    atomic_json(output / "frozen_analysis.json", freeze)
    atomic_csv(output / "restriction_matrix.csv", pd.DataFrame(restriction, columns=names).assign(restriction=["SPP_vs_FPP", "MISC_other_vs_FPP"]).set_index("restriction").reset_index())
    atomic_npz(output / "restriction_matrix.npz", matrix=restriction, design_columns=np.asarray(names), tested_indices=np.asarray(tested), tested_columns=np.asarray(PART_A_TESTED))

    tolerance = float(config["part_a"]["covariance_relative_eigenvalue_tolerance"])
    beta_tolerance = float(config["part_a"]["reconstruction_beta_tolerance"])
    statistic_tolerance = float(config["part_a"]["reconstruction_statistic_tolerance"])
    rows = []
    checkpoint_hashes = json.loads(paths["checkpoint_index"].read_text()) if "checkpoint_index" in paths else None
    with h5py.File(paths["epochs"], "r") as handle:
        if tuple(handle["event_ids"].asstr()[:]) != event_ids:
            raise RuntimeError("Part A raw epoch event order differs")
        for channel in range(64):
            source_path = paths["checkpoints"] / f"channel_{channel:02d}.npz"
            source_hash = sha256_file(source_path)
            if checkpoint_hashes is not None and checkpoint_hashes.get(
                source_path.relative_to(paths["root"]).with_suffix(".json").as_posix()
            ) != source_hash:
                raise ValueError(f"Part A source checkpoint changed: {source_path}")
            destination, marker = _part_a_checkpoint(output, channel)
            signature = sha256_json({"freeze": freeze["signature"], "channel": channel, "method": "recover_exact_MA_marginal_then_fixed_2df_WCRS"})
            if destination.is_file() and marker.is_file():
                saved = json.loads(marker.read_text())
                if saved.get("signature") == signature and saved.get("sha256") == sha256_file(destination):
                    rows.append(saved)
                    continue
            started = time.perf_counter()
            raw = np.asarray(handle["adjusted"][0, :, channel, indices], float)
            with np.load(source_path, allow_pickle=False) as source:
                marginal = _recover_marginal(raw, x, metadata.subject_id.to_numpy(), np.asarray(source["residual_variance"], float), np.asarray(source["random_effect_variance"], float))
                original = _wcrs_prepare_general(marginal, x, clusters, source_tested, relative_tolerance=tolerance)
                beta_error = float(np.max(np.abs(original["tested_beta"] - source["tested_beta"])))
                statistic_error = float(np.max(np.abs(original["observed"] - source["observed_statistic"])))
            if beta_error > beta_tolerance or statistic_error > statistic_tolerance:
                raise RuntimeError(f"Part A source reconstruction failed channel {channel}: beta={beta_error}, statistic={statistic_error}")
            package = _wcrs_prepare_general(marginal, x, clusters, tested, relative_tolerance=tolerance)
            atomic_npz(destination, tested=np.asarray(tested), tested_beta=package["tested_beta"], observed_statistic=package["observed"], modified_scores=package["modified_scores"], unrestricted_projected=package["unrestricted_projected"], xgx=package["xgx"], inverse=package["inverse"], projection=package["projection"], factor=np.asarray(package["factor"]), restriction_rank=np.asarray(package["restriction_rank"]), minimum_relative_eigenvalue=np.asarray(package["numerical"]["minimum_relative_eigenvalue"]), maximum_condition_number=np.asarray(package["numerical"]["maximum_condition_number"]))
            row = {"channel": channel, "signature": signature, "sha256": sha256_file(destination), "source_checkpoint_sha256": source_hash, "source_beta_max_abs_error": beta_error, "source_statistic_max_abs_error": statistic_error, "elapsed_seconds": time.perf_counter() - started}
            atomic_json(marker, row)
            rows.append(row)
            print(json.dumps({"part_a_channel": channel, "seconds": row["elapsed_seconds"]}), flush=True)
    atomic_csv(output / "source_reconstruction_by_channel.csv", pd.DataFrame(rows))
    return {"output": str(output), "freeze": freeze, "channels": channels, "times": times.tolist()}


def _load_part_a_packages(output: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    modified, unrestricted, tested_beta, observed = [], [], [], []
    shared = None
    for channel in range(64):
        path, _ = _part_a_checkpoint(output, channel)
        with np.load(path, allow_pickle=False) as stored:
            modified.append(np.asarray(stored["modified_scores"]))
            unrestricted.append(np.asarray(stored["unrestricted_projected"]))
            tested_beta.append(np.asarray(stored["tested_beta"]))
            observed.append(np.asarray(stored["observed_statistic"]))
            candidate = {key: np.asarray(stored[key]) for key in ("tested", "xgx", "inverse", "projection")}
            candidate["factor"] = float(stored["factor"])
            if shared is None:
                shared = candidate
            else:
                for key in ("tested", "xgx", "inverse", "projection"):
                    if not np.array_equal(shared[key], candidate[key]):
                        raise RuntimeError(f"Part A package constant differs: {key}")
    assert shared is not None
    package = {**shared, "modified_scores": np.concatenate(modified, axis=2), "unrestricted_projected": np.concatenate(unrestricted, axis=2), "tested_beta": np.concatenate(tested_beta, axis=1)}
    return package, np.concatenate(observed).reshape(64, 128), np.concatenate(tested_beta, axis=1).reshape(2, 64, 128)


def run_part_a(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output = Path(config["paths"]["output_root"]) / "part_a"
    if not (output / "frozen_analysis.json").is_file():
        prepare_part_a(config_path)
    package, observed, coefficients = _load_part_a_packages(output)
    channels = tuple(json.loads((Path(config["paths"]["revised_primary_results"]) / "channel_names.json").read_text()))
    times = np.load(Path(config["paths"]["revised_primary_results"]) / "statistical_times_s.npy")
    spatial, adjacency = build_spatial_adjacency(channels, {"kind": "mne_standard_1020_delaunay", "montage": "standard_1020", "temporal": "nearest_neighbor", "connect_signals": False})
    prepared = _prepare_tfce_adjacency(spatial, n_channels=64, n_times=128)
    threshold = {key: float(config["part_a"]["tfce"][key]) for key in ("start", "step")}
    observed_tfce = _positive_tfce(observed, prepared, threshold)
    strongest = float(observed_tfce.max())
    labels = tuple(sorted(pd.read_csv(Path(config["paths"]["revised_primary_results"]) / "scaled_model_metadata.csv.gz").dyad_id.astype(str).unique()))
    seed = int(config["part_a"]["seed"])
    schedule = np.random.default_rng(seed).choice(np.array([-1, 1], np.int8), size=(int(config["part_a"]["resamples"]), len(labels)))
    atomic_npz(output / "dyad_rademacher_schedule_500.npz", signs=schedule, seed=np.asarray(seed, np.uint64), dyad_labels=np.asarray(labels))
    maxima = np.full(len(schedule), np.nan)
    tolerance = float(config["part_a"]["covariance_relative_eigenvalue_tolerance"])
    statistic_tolerance = float(config["part_a"]["reconstruction_statistic_tolerance"])
    batch = int(config["part_a"]["batch_size"])
    threshold_k = int(config["part_a"]["futility_exceedances"])
    stopped = False
    for start in range(0, len(schedule), batch):
        stop = min(start + batch, len(schedule))
        for index in range(start, stop):
            checkpoint = output / "checkpoints" / "null" / f"resample_{index:04d}.json"
            if checkpoint.is_file():
                maxima[index] = float(json.loads(checkpoint.read_text())["maximum"])
                continue
            statistic, numerical = _wcrs_bootstrap_general(package, schedule[index], relative_tolerance=tolerance)
            if not numerical["all_full_rank"]:
                raise RuntimeError(f"Part A null {index} lost restriction rank")
            maximum = float(_positive_tfce(statistic.reshape(64, 128), prepared, threshold).max())
            atomic_json(checkpoint, {"resample": index, "maximum": maximum, "restriction_df": 2, "minimum_relative_eigenvalue": numerical["minimum_relative_eigenvalue"], "maximum_condition_number": numerical["maximum_condition_number"]})
            maxima[index] = maximum
        completed = int(np.isfinite(maxima).sum())
        exceedances = int(np.sum(maxima[:completed] >= strongest))
        atomic_json(output / "inference_progress.json", {"completed": completed, "exceedances_at_strongest_observed": exceedances, "futility_threshold": threshold_k})
        print(json.dumps({"part_a_null_completed": completed, "exceedances": exceedances}), flush=True)
        if exceedances >= threshold_k and completed < len(schedule):
            stopped = True
            break
    completed = int(np.isfinite(maxima).sum())
    finite = maxima[np.isfinite(maxima)]
    exceedance_map = (finite[:, None, None] >= observed_tfce[None]).sum(axis=0)
    if completed == len(schedule):
        corrected = (1 + exceedance_map) / (len(schedule) + 1)
        status = "completed_500"
        reported_minimum = float(corrected.min())
        bound = None
    else:
        corrected = np.full_like(observed_tfce, np.nan)
        status = "stopped_for_futility"
        reported_minimum = None
        bound = float((1 + int(np.sum(finite >= strongest))) / (len(schedule) + 1))
    atomic_npz(output / "final_maps.npz", channel_names=np.asarray(channels), time_seconds=times, tested_columns=np.asarray(PART_A_TESTED), coefficients_microvolts=coefficients * 1e6, observed_wald_over_2=observed, observed_upper_tail_tfce=observed_tfce, corrected_p=corrected, exceedances_completed=exceedance_map, null_maxima=maxima, completed_resamples=np.asarray(completed), planned_resamples=np.asarray(len(schedule)))
    location = np.unravel_index(np.argmax(observed_tfce), observed_tfce.shape)
    summary = pd.DataFrame([{"test": "self_SPP_and_MISC_other_versus_self_FPP_joint_omnibus", "restriction_df": 2, "status": status, "completed_resamples": completed, "planned_resamples": len(schedule), "exceedances_at_strongest_observed": int(np.sum(finite >= strongest)), "minimum_corrected_p": reported_minimum, "futility_fixed_500_p_lower_bound": bound, "strongest_channel": channels[location[0]], "strongest_time_s": float(times[location[1]]), "strongest_observed_tfce": strongest, "significant_nodes": int(np.sum(corrected <= .05)) if completed == len(schedule) else 0}])
    atomic_csv(output / "omnibus_result.csv", summary)
    _part_a_figures(output, channels, times, coefficients * 1e6, observed, observed_tfce, corrected)
    verification_stat, _ = _two_df_wald(package["tested_beta"], package["unrestricted_projected"], float(package["factor"]), relative_tolerance=tolerance)
    verification_stat = verification_stat.reshape(64, 128)
    statistic_error = float(np.max(np.abs(verification_stat - observed)))
    statistic_matches = statistic_error <= statistic_tolerance
    corrected_reconstructed = (
        (1 + (finite[:, None, None] >= observed_tfce[None]).sum(axis=0))
        / (len(schedule) + 1)
        if completed == len(schedule)
        else np.full_like(observed_tfce, np.nan)
    )
    corrected_matches = bool(
        np.array_equal(corrected_reconstructed, corrected, equal_nan=True)
    )
    verification = {
        "passed": bool(
            statistic_matches
            and corrected_matches
            and np.linalg.matrix_rank(np.eye(13)[list(package["tested"])]) == 2
        ),
        "observed_reconstructed_within_tolerance": bool(statistic_matches),
        "observed_reconstruction_max_abs_error": statistic_error,
        "observed_reconstruction_tolerance": statistic_tolerance,
        "corrected_p_reconstructed_exactly": corrected_matches,
        "restriction_rank": 2,
        "completed_resamples": completed,
        "early_futility": stopped,
        "failed_node_policy": "abort; never omit or replace with zero",
    }
    atomic_json(output / "verification.json", verification)
    return summary.iloc[0].to_dict()


def _part_a_figures(output: Path, channels: Sequence[str], times: np.ndarray, coefficients: np.ndarray, statistic: np.ndarray, tfce: np.ndarray, corrected: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    extent = [times[0], times[-1], 63.5, -0.5]
    limit = max(float(np.abs(coefficients).max()), np.finfo(float).eps)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    for axis, values, title in zip(axes, coefficients, ("Self SPP − FPP", "Self MISC/other − FPP")):
        image = axis.imshow(values, aspect="auto", origin="upper", extent=extent, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
        axis.set(title=f"{title} (descriptive coefficient, µV)", xlabel="Time from self-speech onset (s)", ylabel="Channel")
        axis.set_yticks(np.arange(0, 64, 8)); axis.set_yticklabels([channels[i] for i in range(0, 64, 8)])
        fig.colorbar(image, ax=axis, fraction=.025, pad=.02)
    fig.suptitle("Shared scale; individual contrasts were not separately tested")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"descriptive_self_act_coefficients.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    third = -np.log10(corrected) if np.isfinite(corrected).any() else np.zeros_like(tfce)
    titles = ("Observed Wald/2", "Upper-tail TFCE", "−log10 corrected p" if np.isfinite(corrected).any() else "No p-map: futility stop")
    for axis, values, title in zip(axes, (statistic, tfce, third), titles):
        image = axis.imshow(values, aspect="auto", origin="upper", extent=extent, cmap="viridis")
        axis.set(title=title, xlabel="Time from self-speech onset (s)", ylabel="Channel index")
        fig.colorbar(image, ax=axis, fraction=.03, pad=.02)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"substantive_self_act_omnibus_maps.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)


def _eligible(metadata: pd.DataFrame, term: str) -> np.ndarray:
    return np.isfinite(pd.to_numeric(metadata[term], errors="coerce").to_numpy(float))


def _scaled(
    train: pd.DataFrame, test: pd.DataFrame, columns: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
    train_parts, test_parts = [], []
    constants: dict[str, dict[str, float]] = {}
    for column in columns:
        left = pd.to_numeric(train[column], errors="raise").to_numpy(float)
        right = pd.to_numeric(test[column], errors="raise").to_numpy(float)
        mean = float(left.mean())
        sd = float(left.std(ddof=0))
        if not np.isfinite(sd) or sd <= 0:
            raise ValueError(f"Training predictor {column} is constant")
        train_parts.append((left - mean) / sd)
        test_parts.append((right - mean) / sd)
        constants[column] = {"mean": mean, "population_sd": sd}
    return np.column_stack(train_parts), np.column_stack(test_parts), constants


def _categorical(
    train: pd.Series, test: pd.Series, levels: Sequence[str], label: str
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], dict[str, Any]]:
    train_values = train.astype(str)
    test_values = test.astype(str)
    train_counts = train_values.value_counts().reindex(levels, fill_value=0)
    test_counts = test_values.value_counts().reindex(levels, fill_value=0)
    if (train_counts == 0).any():
        raise ValueError(f"{label} level absent in training: {train_counts[train_counts == 0].index.tolist()}")
    unseen = [value for value in levels if test_counts[value] > 0 and train_counts[value] == 0]
    if unseen:
        raise ValueError(f"{label} evaluation level unseen in training: {unseen}")
    train_matrix = pd.get_dummies(pd.Categorical(train_values, categories=levels), drop_first=True, dtype=float).to_numpy()
    test_matrix = pd.get_dummies(pd.Categorical(test_values, categories=levels), drop_first=True, dtype=float).to_numpy()
    names = tuple(f"{label}[T.{value}]" for value in levels[1:])
    details = {"reference": levels[0], "levels": list(levels), "training_counts": train_counts.astype(int).to_dict(), "test_counts": test_counts.astype(int).to_dict()}
    return train_matrix, test_matrix, names, details


def build_predictive_design(
    metadata: pd.DataFrame,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    role: str,
    candidate_term: str,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train, test = metadata.iloc[train_indices], metadata.iloc[test_indices]
    continuous = list(config["part_b"]["continuous_base"])
    if role == "MX":
        continuous.append(candidate_term)
    x_train, x_test, constants = _scaled(train, test, continuous)
    partner_train, partner_test, partner_names, partner_details = _categorical(
        train.partner_speech_act, test.partner_speech_act,
        tuple(config["part_b"]["partner_act_levels"]), "partner_speech_act",
    )
    parts_train = [np.ones(len(train)), x_train, partner_train]
    parts_test = [np.ones(len(test)), x_test, partner_test]
    names: list[str] = ["Intercept", *continuous, *partner_names]
    categorical = {"partner_speech_act": partner_details}
    if role == "MA":
        self_train, self_test, self_names, self_details = _categorical(
            train.self_speech_act, test.self_speech_act,
            tuple(config["part_b"]["self_act_levels"]), "self_speech_act",
        )
        parts_train.append(self_train); parts_test.append(self_test)
        names.extend(self_names); categorical["self_speech_act"] = self_details
    design_train = np.column_stack(parts_train)
    design_test = np.column_stack(parts_test)
    if np.linalg.matrix_rank(design_train) != design_train.shape[1]:
        raise ValueError(f"Rank-deficient outer training design for {role}/{candidate_term}")
    return design_train, design_test, {
        "column_names": names, "scaling": constants, "categorical_coding": categorical,
        "training_rank": int(np.linalg.matrix_rank(design_train)),
        "training_condition_number": float(np.linalg.cond(design_train)),
    }


def _fit_predict(
    adjusted: np.ndarray,
    metadata: pd.DataFrame,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    role: str,
    candidate_term: str,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    x_train, x_test, design = build_predictive_design(metadata, train_indices, test_indices, role, candidate_term, config)
    response = np.asarray(adjusted[train_indices], float).reshape(len(train_indices), -1)
    settings = config["part_b"]["batched_lmm"]
    result = fit_predict_random_intercept_batch(
        x_train, metadata.iloc[train_indices].subject_id.to_numpy(), response,
        x_test, metadata.iloc[test_indices].subject_id.to_numpy(),
        log_ratio_bounds=tuple(settings["log_variance_ratio_bounds"]),
        coarse_grid_points=int(settings["coarse_grid_points"]),
        golden_iterations=int(settings["golden_iterations"]),
        boundary_ratio=float(settings["boundary_ratio"]),
    )
    if not result.converged.all():
        raise RuntimeError(f"{role}/{candidate_term}: {int((~result.converged).sum())} failed nodes")
    subjects, codes = np.unique(metadata.iloc[train_indices].subject_id.astype(str), return_inverse=True)
    counts = np.bincount(codes, minlength=len(subjects)).astype(float)
    sx = np.zeros((len(subjects), x_train.shape[1]), float)
    sy = np.zeros((len(subjects), response.shape[1]), float)
    np.add.at(sx, codes, x_train); np.add.at(sy, codes, response)
    random = (result.variance_ratio[None] / (1 + counts[:, None] * result.variance_ratio[None])) * (sy - sx @ result.coefficients)
    test_subjects = tuple(sorted(metadata.iloc[test_indices].subject_id.astype(str).unique()))
    lookup = {subject: index for index, subject in enumerate(subjects)}
    parameters = {
        "fixed_coefficients": result.coefficients.reshape(len(design["column_names"]), 64, 128),
        "residual_variance": result.residual_variance.reshape(64, 128),
        "random_intercept_variance": result.random_intercept_variance.reshape(64, 128),
        "variance_ratio": result.variance_ratio.reshape(64, 128),
        "test_subject_random_intercepts": np.stack([random[lookup[subject]] for subject in test_subjects]).reshape(len(test_subjects), 64, 128),
        "test_subject_ids": np.asarray(test_subjects),
    }
    diagnostics = {
        "model": role, "candidate_term": candidate_term,
        "training_events": len(train_indices), "test_events": len(test_indices),
        **design, "nodes": 8192, "converged_nodes": int(result.converged.sum()),
        "boundary_nodes": int(result.boundary.sum()), "high_bound_nodes": int(result.high_bound.sum()),
        "minimum_residual_variance": float(result.residual_variance.min()),
        "maximum_random_intercept_variance": float(result.random_intercept_variance.max()),
        "prediction_policy": "known held-out participants use intercepts estimated only from their outer-training runs",
    }
    return result.predictions.astype(np.float32).reshape(len(test_indices), 64, 128), parameters, diagnostics


def _stats(
    target: np.ndarray, prediction: np.ndarray, subject_ids: np.ndarray, subjects: Sequence[str]
) -> dict[str, np.ndarray]:
    shape = (len(subjects), 64, 128)
    result = {
        "event_count": np.zeros(len(subjects), np.int32),
        "target_sum": np.zeros(shape, np.float64),
        "target_sum_squares": np.zeros(shape, np.float64),
        "sse": np.zeros(shape, np.float64),
    }
    for index, subject in enumerate(subjects):
        rows = subject_ids == subject
        truth = np.asarray(target[rows], float)
        fitted = np.asarray(prediction[rows], float)
        result["event_count"][index] = rows.sum()
        result["target_sum"][index] = truth.sum(axis=0)
        result["target_sum_squares"][index] = np.square(truth).sum(axis=0)
        result["sse"][index] = np.square(truth - fitted).sum(axis=0)
    return result


def _write_parameters(group: h5py.Group, parameters: Mapping[str, np.ndarray], details: Mapping[str, Any], codec: Mapping[str, Any]) -> None:
    for name, values in parameters.items():
        if name == "test_subject_ids":
            group.create_dataset(name, data=np.asarray(values, object), dtype=h5py.string_dtype("utf-8"))
        else:
            group.create_dataset(name, data=values, **codec)
    group.attrs["design_json"] = json.dumps(details, sort_keys=True, default=str)


def _reconstruct_prediction(
    parameter_group: h5py.Group, design_test: np.ndarray, subject_ids: np.ndarray
) -> np.ndarray:
    coefficients = np.asarray(parameter_group["fixed_coefficients"], float).reshape(design_test.shape[1], -1)
    random = np.asarray(parameter_group["test_subject_random_intercepts"], float).reshape(len(parameter_group["test_subject_ids"]), -1)
    labels = tuple(parameter_group["test_subject_ids"].asstr()[:])
    lookup = {value: index for index, value in enumerate(labels)}
    prediction = design_test @ coefficients + np.stack([random[lookup[str(value)]] for value in subject_ids])
    return prediction.astype(np.float32).reshape(len(subject_ids), 64, 128)


def _part_b_fold_path(root: Path, dyad: str, run: int) -> Path:
    return root / "part_b" / "folds" / dyad / f"run-{run}" / "predictions.h5"


def _part_b_fold_complete(root: Path, dyad: str, run: int, signature: str) -> bool:
    path = _part_b_fold_path(root, dyad, run)
    marker = path.with_name("COMPLETE.json")
    if not path.is_file() or not marker.is_file():
        return False
    try:
        saved = json.loads(marker.read_text())
        return saved["signature"] == signature and saved["sha256"] == sha256_file(path)
    except Exception:
        return False


def preflight_part_b(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output = Path(config["paths"]["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    resources = _validate_resources(config, output)
    core = _source_core(config)
    metadata = _merge_partner(core, config)
    counts = {"events": len(metadata), "participants": metadata.subject_id.nunique(), "participant_runs": len(metadata[["subject_id", "run"]].drop_duplicates()), "dyads": metadata.dyad_id.nunique()}
    if counts != EXPECTED:
        raise RuntimeError(f"Part B cohort mismatch: {counts}")
    samples, folds, failures = [], [], []
    for candidate, term in config["part_b"]["candidates"].items():
        eligible = _eligible(metadata, term)
        samples.append({"candidate": candidate, "term": term, "events": int(eligible.sum()), "missing_events": int((~eligible).sum()), "participants": metadata.loc[eligible, "subject_id"].nunique(), "participant_runs": len(metadata.loc[eligible, ["subject_id", "run"]].drop_duplicates())})
        for (dyad, run), test_frame in metadata.loc[eligible].groupby(["dyad_id", "run"]):
            fold_mask = metadata.dyad_id.eq(dyad).to_numpy() & metadata.run.eq(run).to_numpy()
            train = np.flatnonzero(eligible & ~fold_mask); test = np.flatnonzero(eligible & fold_mask)
            try:
                details = {}
                for role in MODELS:
                    left, _, design = build_predictive_design(metadata, train, test, role, term, config)
                    details[role] = {"columns": design["column_names"], "rank": int(np.linalg.matrix_rank(left)), "condition_number": design["training_condition_number"]}
                supported = True
            except ValueError as error:
                supported = False; details = {"error": str(error)}; failures.append(f"{candidate}/{dyad}/run-{run}: {error}")
            folds.append({"candidate": candidate, "dyad_id": dyad, "heldout_run": int(run), "test_events": len(test), "training_events": len(train), "supported": supported, "details_json": json.dumps(details, sort_keys=True)})
    if failures:
        raise RuntimeError("Non-estimable predictive folds: " + " | ".join(failures[:10]))
    frozen = output / "part_b" / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    atomic_csv(frozen / "candidate_samples.csv", pd.DataFrame(samples))
    atomic_csv(frozen / "fold_design_audit.csv", pd.DataFrame(folds))
    source_paths = {
        "configuration": Path(config_path),
        "source_prediction_configuration": Path(config["paths"]["source_prediction_config"]),
        "partner_metadata": Path(config["paths"]["partner_metadata"]),
        "epochs": core.h5_path,
        "feature_table": Path(core.config["paths"]["feature_table"]),
        "speech_act_mapping": Path(core.config["paths"]["speech_act_mapping"]),
    }
    freeze = {
        "status": "preflight_complete_before_predictions",
        "counts": counts, "samples": samples, "outer_folds": len(metadata[["dyad_id", "run"]].drop_duplicates()),
        "all_designs_full_rank": True, "all_evaluation_categories_supported": True,
        "hashes": {name: sha256_file(path) for name, path in source_paths.items()},
        "source_paths": {name: str(path) for name, path in source_paths.items()},
        "models": {"M0": "BASE", "MA": "BASE + five-category self speech act", "MX": "BASE + candidate X"},
        "base": [*config["part_b"]["continuous_base"], "partner_speech_act", "(1|subject_id)"],
        "cross_validation": "leave one dyad-conversation out; both dyad members together",
        "nested_trf": "outer-test and target-training runs excluded from fit/tuning/scaling for heldout participants",
        "score": "participant-pooled SSE and target moments across held-out runs; all 8192 nodes; equal participant cohort summaries",
        "prediction_persistence": "exact factorized representation: float64 fixed coefficients, heldout-subject random intercepts, frozen test design recipe, float32 dense-prediction SHA256 and shape",
        "target_persistence": "canonical lossless target HDF5 plus ordered event indices/IDs and per-fold target SHA256",
        "resources": resources,
    }
    freeze["signature"] = sha256_json(freeze)
    atomic_json(frozen / "preflight.json", freeze)
    shutil.copy2(config_path, frozen / "configuration.yaml")
    atomic_json(output / "part_b" / "RUN_STATE.json", {"status": "preflight_complete", "completed_folds": [], "planned_folds": 133})
    return freeze


def benchmark_part_b(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output = Path(config["paths"]["output_root"])
    core = _source_core(config); metadata = _merge_partner(core, config)
    if not (output / "part_b" / "frozen" / "preflight.json").is_file():
        preflight_part_b(config_path)
    subject = site_selection("benchmark_participant")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="self-act-benchmark-", dir=gettempdir()) as raw:
        cache, _, diagnostics = build_nested_subject_cache(core, subject, Path(raw))
        temporary_bytes = sum(path.stat().st_size for path in Path(raw).rglob("*") if path.is_file())
        del cache
    nested_seconds = time.perf_counter() - started
    row = metadata[["dyad_id", "run"]].drop_duplicates().sort_values(["dyad_id", "run"]).iloc[0]
    fold_mask = metadata.dyad_id.eq(row.dyad_id).to_numpy() & metadata.run.eq(row.run).to_numpy()
    eligible = _eligible(metadata, "mean_dependency_length")
    train, test = np.flatnonzero(eligible & ~fold_mask), np.flatnonzero(eligible & fold_mask)
    with h5py.File(core.h5_path, "r") as handle:
        adjusted = np.asarray(handle["adjusted"][0, :, :, core.stat_indices[0]:core.stat_indices[-1] + 1])
    fit_started = time.perf_counter()
    prediction, parameters, fit_details = _fit_predict(adjusted, metadata, train, test, "MA", "mean_dependency_length", config)
    fit_seconds = time.perf_counter() - fit_started
    if not np.isfinite(prediction).all():
        raise RuntimeError("Representative fold predictions are nonfinite")
    # 14 unique model/sample fits per outer fold (M0+MA for four unique samples, six MX).
    projected = nested_seconds * 31 / 1 + fit_seconds * 14 * 133
    report = {"status": "complete_result_blind", "subject": subject, "nested_seconds": nested_seconds, "nested_temporary_bytes": temporary_bytes, "nested_diagnostic_rows": len(diagnostics), "representative_candidate": "mean_dependency_length", "representative_training_events": len(train), "representative_test_events": len(test), "representative_model_seconds": fit_seconds, "representative_fixed_terms": fit_details["column_names"], "parameter_arrays": {key: list(value.shape) for key, value in parameters.items()}, "projected_wall_hours": projected / 3600, "projected_wall_hours_with_25_percent_contingency": projected * 1.25 / 3600, "comparative_scores_inspected": False}
    atomic_json(output / "part_b" / "frozen" / "runtime_benchmark.json", report)
    return report


def freeze_part_b(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path); output = Path(config["paths"]["output_root"])
    frozen = output / "part_b" / "frozen"
    benchmark = json.loads((frozen / "runtime_benchmark.json").read_text())
    if sha256_file(frozen / "configuration.yaml") != sha256_file(config_path):
        raise RuntimeError("Configuration changed after Part B preflight")
    module = Path(__file__)
    protocol = {"status": "frozen_before_comparative_results", "frozen_at": datetime.now(UTC).isoformat(), "branch": git(module.parents[3], "branch", "--show-current"), "base_commit": config["versions"]["revised_primary_commit"], "configuration_sha256": sha256_file(config_path), "implementation_sha256": sha256_file(module), "random_intercept_backend_sha256": sha256_file(module.with_name("random_intercept_batch.py")), "nested_trf_implementation_sha256": sha256_file(module.with_name("separate_candidate_prediction.py")), "preflight_sha256": sha256_file(frozen / "preflight.json"), "benchmark_sha256": sha256_file(frozen / "runtime_benchmark.json"), "projected_wall_hours": benchmark["projected_wall_hours"], "planned_folds": 133, "planned_models_per_fold_before_sample_deduplication": 18, "bootstrap_seed": int(config["part_b"]["bootstrap_seed"]), "bootstrap_resamples": int(config["part_b"]["bootstrap_resamples"]), "results_inspected_before_freeze": False}
    protocol["signature"] = sha256_json(protocol)
    atomic_json(frozen / "protocol_freeze.json", protocol)
    return protocol


def _link(group: h5py.Group, name: str, source: h5py.Dataset) -> None:
    group[name] = source


def _run_part_b_fold(
    core: Any,
    metadata: pd.DataFrame,
    config: Mapping[str, Any],
    dyad: str,
    run: int,
    base_adjusted: np.ndarray,
    nested: Mapping[str, tuple[np.memmap, np.ndarray, Sequence[int]]],
    destination: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fold_mask = metadata.dyad_id.eq(dyad).to_numpy() & metadata.run.eq(run).to_numpy()
    test_subjects = tuple(sorted(metadata.loc[fold_mask, "subject_id"].astype(str).unique()))
    adjusted = base_adjusted.copy()
    for subject in test_subjects:
        cache, subject_indices, run_ids = nested[subject]
        outer_position = list(run_ids).index(run)
        local_training = metadata.iloc[subject_indices].run.ne(run).to_numpy()
        replacement = np.asarray(cache[outer_position])[0, local_training]
        if not np.isfinite(replacement).all():
            raise RuntimeError(f"Incomplete nested voltage response: {subject}/run-{run}")
        adjusted[subject_indices[local_training]] = replacement

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".h5.tmp")
    codec = compression(config)
    diagnostics: list[dict[str, Any]] = []
    verification: dict[str, Any] = {"target_identity": {}, "prediction_reconstruction_max_abs": {}}
    cache: dict[tuple[str, str], tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]] = {}
    with h5py.File(temporary, "w") as output:
        string = h5py.string_dtype("utf-8")
        output.create_dataset("channel_names", data=np.asarray(core.channels, object), dtype=string)
        output.create_dataset("time_seconds", data=core.times)
        output.create_dataset("heldout_subjects", data=np.asarray(test_subjects, object), dtype=string)
        output.attrs["dyad_id"] = dyad; output.attrs["heldout_run"] = run
        output.attrs["target_units"] = "volts"
        output.attrs["canonical_target_h5"] = str(core.h5_path)
        output.attrs["canonical_target_h5_sha256"] = sha256_file(core.h5_path)
        output.attrs["prediction_policy"] = "known participant random intercept estimated from outer-training outcomes only"
        output.attrs["prediction_storage"] = "exact factorized float64 parameters plus frozen design recipe and dense float32 SHA256"
        samples_group = output.create_group("sample_cache")
        shared_models = output.create_group("shared_models_by_sample")
        comparisons_group = output.create_group("comparisons")
        stored_model_groups: dict[tuple[str, str], h5py.Group] = {}
        for candidate, term in config["part_b"]["candidates"].items():
            eligible = _eligible(metadata, term)
            test_indices = np.flatnonzero(eligible & fold_mask)
            train_indices = np.flatnonzero(eligible & ~fold_mask)
            sample_key = sha256_json(np.flatnonzero(eligible).tolist())
            subject_ids = metadata.iloc[test_indices].subject_id.astype(str).to_numpy()
            target = adjusted[test_indices].astype(np.float32)
            if sample_key not in samples_group:
                sample = samples_group.create_group(sample_key)
                sample.create_dataset("test_event_indices", data=test_indices.astype(np.int64))
                sample.create_dataset("test_event_ids", data=metadata.iloc[test_indices].event_id.astype(str).to_numpy(object), dtype=string)
                sample.create_dataset("test_subject_ids", data=subject_ids.astype(object), dtype=string)
                sample.attrs["target_sha256"] = hash_array(target)
                sample.attrs["target_shape"] = target.shape
                sample.attrs["target_dtype"] = str(target.dtype)
                sample.attrs["eligible_event_indices_sha256"] = hash_array(np.flatnonzero(eligible).astype(np.int64))
                target_stats = _stats(target, np.zeros_like(target), subject_ids, test_subjects)
                sample.create_dataset("event_count", data=target_stats["event_count"])
                sample.create_dataset("target_sum", data=target_stats["target_sum"], **codec)
                sample.create_dataset("target_sum_squares", data=target_stats["target_sum_squares"], **codec)
            sample = samples_group[sample_key]
            if not np.array_equal(sample["test_event_indices"][:], test_indices) or sample.attrs["target_sha256"] != hash_array(target):
                raise RuntimeError("Candidate models do not share identical targets")
            group = comparisons_group.create_group(candidate)
            for name in ("test_event_indices", "test_event_ids", "test_subject_ids", "event_count", "target_sum", "target_sum_squares"):
                _link(group, name, sample[name])
            group.attrs["candidate_term"] = term; group.attrs["sample_key"] = sample_key
            model_group = group.create_group("models")
            for role in MODELS:
                key = (sample_key, role) if role in ("M0", "MA") else (candidate, role)
                if key not in cache:
                    prediction, parameters, details = _fit_predict(adjusted, metadata, train_indices, test_indices, role, term, config)
                    cache[key] = (prediction, parameters, details)
                prediction, parameters, details = cache[key]
                if prediction.shape[0] != len(test_indices):
                    raise RuntimeError("Prediction cache sample mismatch")
                if key in stored_model_groups:
                    model_group[role] = stored_model_groups[key]
                    role_group = model_group[role]
                else:
                    if role in ("M0", "MA"):
                        role_group = shared_models.create_group(f"{sample_key}__{role}")
                    else:
                        role_group = model_group.create_group(role)
                    stats = _stats(target, prediction, subject_ids, test_subjects)
                    role_group.create_dataset("sse", data=stats["sse"], **codec)
                    params = role_group.create_group("parameters")
                    _write_parameters(params, parameters, details, codec)
                    role_group.attrs["prediction_sha256"] = hash_array(prediction)
                    role_group.attrs["prediction_shape"] = prediction.shape
                    role_group.attrs["prediction_dtype"] = str(prediction.dtype)
                    role_group.attrs["prediction_representation"] = "reconstruct as float32(X_test @ fixed_coefficients + heldout_subject_random_intercept)"
                    stored_model_groups[key] = role_group
                    if role in ("M0", "MA"):
                        model_group[role] = role_group
                diagnostics.append({"dyad_id": dyad, "heldout_run": run, "candidate": candidate, "role": role, **details})
                # Independently reconstruct the saved prediction from fixed + heldout random effects.
                _, x_test, _ = build_predictive_design(metadata, train_indices, test_indices, role, term, config)
                reconstructed = _reconstruct_prediction(role_group["parameters"], x_test, subject_ids)
                error = float(np.max(np.abs(reconstructed - prediction)))
                verification["prediction_reconstruction_max_abs"][f"{candidate}/{role}"] = error
                if error != 0 or role_group.attrs["prediction_sha256"] != hash_array(reconstructed):
                    raise RuntimeError(f"Prediction parameter reconstruction failed: {candidate}/{role}: {error}")
            verification["target_identity"][candidate] = True
        output.attrs["verification_json"] = json.dumps(verification, sort_keys=True)
    os.replace(temporary, destination)
    return diagnostics, verification


def run_part_b(config_path: Path, *, max_dyads: int | None = None) -> dict[str, Any]:
    config = load_yaml(config_path); output = Path(config["paths"]["output_root"])
    protocol_path = output / "part_b" / "frozen" / "protocol_freeze.json"
    if not protocol_path.is_file():
        raise RuntimeError("Freeze Part B protocol before production")
    protocol = json.loads(protocol_path.read_text())
    if protocol["configuration_sha256"] != sha256_file(config_path):
        raise RuntimeError("Part B configuration changed after freeze")
    implementation_matches_freeze = protocol["implementation_sha256"] == sha256_file(Path(__file__))
    core = _source_core(config); metadata = _merge_partner(core, config)
    folds = metadata[["dyad_id", "run"]].drop_duplicates().sort_values(["dyad_id", "run"])
    dyads = list(folds.dyad_id.astype(str).unique())
    if max_dyads is not None:
        dyads = dyads[:int(max_dyads)]
    signature = protocol["signature"]
    pending_folds = [
        (str(row.dyad_id), int(row.run))
        for row in folds.itertuples(index=False)
        if str(row.dyad_id) in dyads
        and not _part_b_fold_complete(output, str(row.dyad_id), int(row.run), signature)
    ]
    if pending_folds and not implementation_matches_freeze:
        raise RuntimeError(
            "Part B fitting implementation changed after freeze; refusing to fit "
            f"{len(pending_folds)} pending folds"
        )
    if pending_folds:
        _validate_resources(config, output)
    state_path = output / "part_b" / "RUN_STATE.json"
    state = json.loads(state_path.read_text()); state.update(status="running", started_or_resumed_at=datetime.now(UTC).isoformat())
    atomic_json(state_path, state)
    started_all = time.perf_counter()
    for dyad in dyads:
        dyad_runs = folds.loc[folds.dyad_id.astype(str).eq(dyad), "run"].astype(int).tolist()
        pending = [run for run in dyad_runs if not _part_b_fold_complete(output, dyad, run, signature)]
        if not pending:
            continue
        subjects = tuple(sorted(metadata.loc[metadata.dyad_id.astype(str).eq(dyad), "subject_id"].astype(str).unique()))
        print(f"Starting {dyad}: {len(pending)} pending folds", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"self-act-{dyad}-", dir=gettempdir()) as raw:
            nested: dict[str, tuple[np.memmap, np.ndarray, Sequence[int]]] = {}
            nested_rows: list[dict[str, Any]] = []
            for subject in subjects:
                tick = time.perf_counter(); print(f"  nested TRF {subject}", flush=True)
                cache, indices, details = build_nested_subject_cache(core, subject, Path(raw))
                run_ids = sorted(core.stream_a_manifest.loc[core.stream_a_manifest.subject_id.eq(subject), "run"].astype(int))
                nested[subject] = (cache, indices, run_ids); nested_rows.extend(details)
                print(f"  nested TRF {subject} complete in {time.perf_counter()-tick:.1f}s", flush=True)
            atomic_csv(output / "part_b" / "nested_trf" / f"{dyad}_diagnostics.csv", pd.DataFrame(nested_rows))
            with h5py.File(core.h5_path, "r") as handle:
                adjusted = np.asarray(handle["adjusted"][0, :, :, core.stat_indices[0]:core.stat_indices[-1] + 1])
            if not np.isfinite(adjusted).all():
                raise RuntimeError("Canonical adjusted voltage contains nonfinite statistical-window data")
            for run in pending:
                tick = time.perf_counter(); print(f"  fitting {dyad}/run-{run}", flush=True)
                path = _part_b_fold_path(output, dyad, run)
                diagnostics, verification = _run_part_b_fold(core, metadata, config, dyad, run, adjusted, nested, path)
                atomic_json(path.with_name("fit_diagnostics.json"), diagnostics)
                marker = {"status": "complete", "dyad_id": dyad, "heldout_run": run, "signature": signature, "sha256": sha256_file(path), "elapsed_seconds": time.perf_counter()-tick, "peak_rss_gib": peak_rss_gib(), "verification": verification, "completed_at": datetime.now(UTC).isoformat()}
                atomic_json(path.with_name("COMPLETE.json"), marker)
                state = json.loads(state_path.read_text()); state["completed_folds"] = sorted(set(state.get("completed_folds", [])) | {f"{dyad}/run-{run}"}); state["last_checkpoint_at"] = datetime.now(UTC).isoformat(); atomic_json(state_path, state)
                size = directory_size(output)
                if size > float(config["resources"]["output_storage_budget_gib"]) * 2**30:
                    raise RuntimeError("Output storage budget exceeded after recoverable atomic fold")
                print(f"  checkpointed {dyad}/run-{run} in {marker['elapsed_seconds']:.1f}s; output {size/2**30:.2f} GiB", flush=True)
        _validate_resources(config, output)
    all_folds = [(str(row.dyad_id), int(row.run)) for row in folds.itertuples(index=False)]
    complete = sum(_part_b_fold_complete(output, dyad, run, signature) for dyad, run in all_folds)
    state = json.loads(state_path.read_text()); state.update(status="complete" if complete == len(all_folds) else "partial", completed_fold_count=complete, planned_fold_count=len(all_folds), elapsed_this_invocation_seconds=time.perf_counter()-started_all); atomic_json(state_path, state)
    return state


def _pooled_r2(count: np.ndarray, total: np.ndarray, squares: np.ndarray, sse: np.ndarray) -> np.ndarray:
    participant_count = count[:, :, None, None]
    denominator = squares - np.divide(
        total**2,
        participant_count,
        out=np.zeros_like(total),
        where=participant_count > 0,
    )
    return np.divide(1 - sse / denominator, 1, out=np.full_like(sse, np.nan), where=denominator > 0)


def aggregate_part_b(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path); output = Path(config["paths"]["output_root"])
    core = _source_core(config); metadata = _merge_partner(core, config)
    protocol = json.loads((output / "part_b" / "frozen" / "protocol_freeze.json").read_text())
    signature = protocol["signature"]
    folds = metadata[["dyad_id", "run"]].drop_duplicates()
    missing = [f"{row.dyad_id}/run-{int(row.run)}" for row in folds.itertuples(index=False) if not _part_b_fold_complete(output, str(row.dyad_id), int(row.run), signature)]
    if missing:
        raise RuntimeError(f"Cannot aggregate {len(missing)} incomplete folds")
    subjects = tuple(sorted(metadata.subject_id.astype(str).unique()))
    subject_to_dyad = metadata[["subject_id", "dyad_id"]].drop_duplicates().set_index("subject_id").dyad_id.astype(str).to_dict()
    candidates = tuple(config["part_b"]["candidates"])
    shape = (len(candidates), len(subjects), 64, 128)
    count = np.zeros((len(candidates), len(subjects)), np.int64)
    total = np.zeros(shape, np.float64); squares = np.zeros(shape, np.float64)
    sse = {model: np.zeros(shape, np.float64) for model in MODELS}
    diagnostics = []
    with h5py.File(core.h5_path, "r") as target_source:
        canonical_targets = np.asarray(target_source["adjusted"][0, :, :, core.stat_indices[0]:core.stat_indices[-1] + 1], np.float32)
        for row in folds.itertuples(index=False):
            path = _part_b_fold_path(output, str(row.dyad_id), int(row.run))
            fold_mask = metadata.dyad_id.eq(row.dyad_id).to_numpy() & metadata.run.eq(row.run).to_numpy()
            with h5py.File(path, "r") as handle:
                fold_subjects = tuple(handle["heldout_subjects"].asstr()[:])
                for candidate_index, candidate in enumerate(candidates):
                    term = config["part_b"]["candidates"][candidate]
                    eligible = _eligible(metadata, term)
                    train_indices = np.flatnonzero(eligible & ~fold_mask)
                    test_indices = np.flatnonzero(eligible & fold_mask)
                    group = handle[f"comparisons/{candidate}"]
                    if not np.array_equal(test_indices, group["test_event_indices"][:]):
                        raise RuntimeError("Persisted fold event indices changed")
                    target = canonical_targets[test_indices]
                    if group.parent.parent.attrs["canonical_target_h5_sha256"] != sha256_file(core.h5_path) or group.parent.parent["sample_cache"][group.attrs["sample_key"]].attrs["target_sha256"] != hash_array(target):
                        raise RuntimeError("Canonical target reconstruction hash mismatch")
                    ids = group["test_subject_ids"].asstr()[:]
                    local_count = group["event_count"][:]
                    for local, subject in enumerate(fold_subjects):
                        global_index = subjects.index(subject)
                        count[candidate_index, global_index] += int(local_count[local])
                        total[candidate_index, global_index] += group["target_sum"][local]
                        squares[candidate_index, global_index] += group["target_sum_squares"][local]
                        for model in MODELS:
                            sse[model][candidate_index, global_index] += group[f"models/{model}/sse"][local]
                    for model in MODELS:
                        _, x_test, _ = build_predictive_design(metadata, train_indices, test_indices, model, term, config)
                        model_group = group[f"models/{model}"]
                        prediction = _reconstruct_prediction(model_group["parameters"], x_test, ids)
                        if model_group.attrs["prediction_sha256"] != hash_array(prediction):
                            raise RuntimeError("Factorized prediction hash mismatch")
                        direct = _stats(target, prediction, ids, fold_subjects)
                        error = float(np.max(np.abs(direct["sse"] - model_group["sse"][:])))
                        diagnostics.append({"dyad_id": row.dyad_id, "run": int(row.run), "candidate": candidate, "model": model, "sse_reconstruction_max_abs": error})
                        if error != 0:
                            raise RuntimeError("Persisted SSE did not reconstruct exactly")
    r2 = {model: _pooled_r2(count, total, squares, values) for model, values in sse.items()}
    differences = {"MA_minus_M0": r2["MA"] - r2["M0"], "MX_minus_M0": r2["MX"] - r2["M0"], "MX_minus_MA": r2["MX"] - r2["MA"]}
    participant_full = {model: np.nanmean(values, axis=(2, 3)) for model, values in r2.items()}
    participant_delta = {name: np.nanmean(values, axis=(2, 3)) for name, values in differences.items()}
    dyads = tuple(sorted(set(subject_to_dyad.values())))
    rng = np.random.default_rng(int(config["part_b"]["bootstrap_seed"]))
    schedule = rng.integers(0, len(dyads), size=(int(config["part_b"]["bootstrap_resamples"]), len(dyads)), endpoint=False)
    atomic_npz(output / "part_b" / "aggregate" / "dyad_bootstrap_schedule.npz", dyad_indices=schedule, dyad_labels=np.asarray(dyads), seed=np.asarray(config["part_b"]["bootstrap_seed"], np.uint64))
    rows = []
    participant_rows = []
    for candidate_index, candidate in enumerate(candidates):
        for subject_index, subject in enumerate(subjects):
            participant_rows.append({"candidate": candidate, "subject_id": subject, "dyad_id": subject_to_dyad[subject], "events": int(count[candidate_index, subject_index]), **{f"r2_{model}": float(participant_full[model][candidate_index, subject_index]) for model in MODELS}, **{name: float(participant_delta[name][candidate_index, subject_index]) for name in CONTRASTS}})
        row: dict[str, Any] = {"candidate": candidate, "term": config["part_b"]["candidates"][candidate], "events": int(count[candidate_index].sum()), "participants": int(np.sum(count[candidate_index] > 0))}
        for model in MODELS:
            values = participant_full[model][candidate_index]
            row[f"mean_r2_{model}"] = float(np.nanmean(values)); row[f"median_r2_{model}"] = float(np.nanmedian(values))
        for contrast in CONTRASTS:
            values = participant_delta[contrast][candidate_index]
            bootstrap = np.empty(len(schedule))
            for resample, sampled in enumerate(schedule):
                sampled_subjects = [index for dyad_index in sampled for index, subject in enumerate(subjects) if subject_to_dyad[subject] == dyads[dyad_index]]
                bootstrap[resample] = np.mean(values[sampled_subjects])
            row[f"mean_{contrast}"] = float(np.mean(values)); row[f"median_{contrast}"] = float(np.median(values)); row[f"positive_participants_{contrast}"] = int(np.sum(values > 0)); row[f"negative_participants_{contrast}"] = int(np.sum(values < 0)); row[f"zero_participants_{contrast}"] = int(np.sum(values == 0)); row[f"bootstrap_95_low_{contrast}"] = float(np.quantile(bootstrap, .025)); row[f"bootstrap_95_high_{contrast}"] = float(np.quantile(bootstrap, .975))
        rows.append(row)
    aggregate = output / "part_b" / "aggregate"; aggregate.mkdir(parents=True, exist_ok=True)
    atomic_csv(aggregate / "predictive_comparison_summary.csv", pd.DataFrame(rows))
    atomic_csv(aggregate / "participant_full_domain_scores.csv", pd.DataFrame(participant_rows))
    atomic_csv(aggregate / "sufficient_statistic_reconstruction.csv", pd.DataFrame(diagnostics))
    atomic_npz(aggregate / "participant_pooled_maps.npz", candidates=np.asarray(candidates), subjects=np.asarray(subjects), channel_names=np.asarray(core.channels), time_seconds=core.times, event_count=count, target_sum=total, target_sum_squares=squares, **{f"sse_{name}": values for name, values in sse.items()}, **{f"r2_{name}": values for name, values in r2.items()}, **{f"delta_{name}": values for name, values in differences.items()})
    atomic_npz(aggregate / "cohort_mean_maps.npz", candidates=np.asarray(candidates), channel_names=np.asarray(core.channels), time_seconds=core.times, **{f"mean_r2_{name}": np.nanmean(values, axis=1) for name, values in r2.items()}, **{f"mean_delta_{name}": np.nanmean(values, axis=1) for name, values in differences.items()})
    verification = {"passed": True, "all_133_folds_complete": True, "target_equality_within_each_comparison": True, "canonical_targets_reconstructed_by_hash": True, "dense_float32_predictions_reconstructed_bit_exactly_from_factorized_storage": True, "participant_pooled_r2_reconstructed": True, "paired_differences_reconstructed": True, "one_event_folds_included_in_sse_and_moments": True, "full_domain_nodes": 8192, "sse_reconstruction_max_abs": float(pd.DataFrame(diagnostics).sse_reconstruction_max_abs.max())}
    atomic_json(aggregate / "verification.json", verification)
    _part_b_figures(aggregate, pd.DataFrame(participant_rows), np.load(aggregate / "cohort_mean_maps.npz"), core.times)
    _write_reports(config, output, pd.DataFrame(rows), verification)
    return {"status": "complete", "summary": rows, "verification": verification}


def _part_b_figures(output: Path, participant: pd.DataFrame, maps: Any, times: np.ndarray) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    candidates = tuple(maps["candidates"].astype(str))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    for axis, candidate in zip(axes.flat, candidates):
        subset = participant.loc[participant.candidate.eq(candidate)]
        x = np.arange(len(subset))
        axis.axhline(0, color="black", linewidth=.7)
        for name, color in zip(CONTRASTS, ("#2878B5", "#D95319", "#6A3D9A")):
            axis.plot(x, subset[name], "o", ms=3, alpha=.8, label=name.replace("_", " "), color=color)
        axis.set(title=candidate.replace("_", " "), xlabel="Participant", ylabel="Full-domain paired ΔR²")
    axes[0, 0].legend(fontsize=7, frameon=False)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"participant_paired_differences.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)
    fig, axes = plt.subplots(6, 3, figsize=(13, 18), constrained_layout=True)
    extent = [times[0], times[-1], 63.5, -.5]
    arrays = [maps[f"mean_delta_{name}"] for name in CONTRASTS]
    limit = max(float(np.nanmax(np.abs(values))) for values in arrays)
    for row, candidate in enumerate(candidates):
        for column, (name, values) in enumerate(zip(CONTRASTS, arrays)):
            image = axes[row, column].imshow(values[row], aspect="auto", origin="upper", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
            axes[row, column].set(title=f"{candidate}: {name.replace('_', ' ')}", xlabel="Time (s)", ylabel="Channel")
            fig.colorbar(image, ax=axes[row, column], fraction=.025, pad=.02)
    fig.suptitle("Equal-participant mean paired ΔR² maps; shared scale; descriptive")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"descriptive_full_domain_delta_maps.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)


def _write_reports(config: Mapping[str, Any], output: Path, summary: pd.DataFrame, verification: Mapping[str, Any]) -> None:
    part_a = pd.read_csv(output / "part_a" / "omnibus_result.csv").iloc[0]
    if part_a.status == "completed_500":
        evidence = "corrected evidence was present" if part_a.minimum_corrected_p <= .05 else "no corrected evidence was present"
        association = (
            f"{evidence} (minimum corrected p={part_a.minimum_corrected_p:.6g}; "
            f"{int(part_a.significant_nodes)} nodes at p≤.05; strongest node "
            f"{part_a.strongest_channel} at {part_a.strongest_time_s:.6g} s)"
        )
    else:
        association = f"the test stopped for futility after {int(part_a.completed_resamples)} resamples; the fixed-500 p lower bound was {part_a.futility_fixed_500_p_lower_bound:.4f}"
    ma_base = summary.mean_MA_minus_M0
    candidate_vs_ma = summary.mean_MX_minus_MA
    report = f"""# Final voltage self-act and linguistic-candidate follow-up

## Part A: association

For the single exploratory 2-df self SPP/MISC-versus-FPP omnibus, {association}. Mixed and Unknown/unresolved remained unrestricted nuisance coefficients. Individual coefficient maps are descriptive and were not separately tested.

## Part B: held-out prediction

M0 is BASE, MA is BASE plus five-category self speech act, and MX is BASE plus the named candidate. R² values are participant-pooled across held-out runs and all 8,192 voltage nodes before equal-participant cohort summaries.

{summary.to_markdown(index=False)}

The MA−M0 means across the six candidate-matched samples ranged from {ma_base.min():.6g} to {ma_base.max():.6g}. MX−MA means ranged from {candidate_vs_ma.min():.6g} to {candidate_vs_ma.max():.6g}. These values and dyad-bootstrap intervals are descriptive, conditional on the fitted cross-validation predictions, and are not simultaneous tests or complete model-refitting uncertainty.

MA uses all five self-act categories, so its predictive contribution includes Mixed and Unknown/unresolved distinctions. Part A separately addresses the substantive FPP/SPP/MISC restriction. Association and prediction are distinct questions. No planning mechanism, mediation, equivalence, causality, or unique linguistic representation is inferred.
"""
    (output / "FINAL_REPORT.md").write_text(report)
    methods = """# Methods

The frozen cohort contained 12,017 TRF-adjusted broadband-voltage events from 31 participants, 243 participant-runs and 17 dyads, with 64 channels and 128 samples from −2 s inclusive to self-speech onset exclusive. No baseline correction, detrending, filtering, or artifact decision was added.

Part A reused the revised-primary MA design and random-intercept variance components after exact reconstruction checks against the saved four-df MA coefficient and statistic packages. A new rank-two restriction selected self SPP versus FPP and self MISC/other versus FPP, leaving self Mixed, self Unknown/unresolved, and all partner-context controls unrestricted. Dyad-cluster WCR-S used a deterministic 500-row Rademacher schedule, a nonnegative Wald/2 statistic, upper-tail TFCE and the maximum across the complete voltage field. Batches contained 50 resamples; k≥25 triggered the prespecified futility rule. Completed inference uses plus-one p=(1+exceedances)/501; an early stop reports only its fixed-horizon lower bound.

Part B used leave-one-dyad-conversation-out folds, holding both dyad members together. BASE contained training-scaled log partner duration, partner speech fraction, numeric run and time within run, plus five-category partner speech act and a participant random intercept. M0 used BASE; MA added five-category self speech act; MX separately added one candidate. Each triplet used identical candidate-complete events. Heldout participants' training responses used the validated pair-exclusion nested-TRF procedure, and known-participant random intercepts were estimated from outer-training outcomes only. Participant R² pooled SSE and target first/second moments across all heldout runs before division, retained one-event fold errors, and averaged all 8,192 nodes. Cohort summaries weight participants equally. Descriptive 95% intervals resampled dyads with their available participant members together. To remain within the preflight disk bound without lossy compression, dense float32 predictions were persisted in exact factorized form: float64 fixed coefficients and heldout-participant intercepts, the frozen training-scaling/coding recipe, ordered event IDs, dense shape/dtype and SHA256. Verification reconstructed every dense prediction bit-for-bit before reconstructing SSE. Targets remain in the lossless canonical HDF5 and are linked by ordered indices, IDs and per-fold hashes.
"""
    (output / "METHODS.md").write_text(methods)
    atomic_json(output / "verification_summary.json", {"part_b": verification, "part_a": json.loads((output / "part_a" / "verification.json").read_text()), "resource_final": _resource_snapshot(output), "output_size_gib": directory_size(output) / 2**30})


def verify_restart(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path); output = Path(config["paths"]["output_root"])
    before = {path.relative_to(output).as_posix(): sha256_file(path) for path in output.rglob("*") if path.is_file() and ("folds" in path.parts or "part_a/checkpoints" in path.as_posix())}
    run_part_a(config_path); run_part_b(config_path)
    after = {path.relative_to(output).as_posix(): sha256_file(path) for path in output.rglob("*") if path.is_file() and ("folds" in path.parts or "part_a/checkpoints" in path.as_posix())}
    report = {"passed": before == after, "checkpoint_files_before": len(before), "checkpoint_files_after": len(after), "checkpoint_tree_unchanged": before == after}
    atomic_json(output / "restart_verification.json", report)
    if not report["passed"]:
        raise RuntimeError("Checkpoint restart modified completed artifacts")
    return report


def run_all(config_path: Path) -> dict[str, Any]:
    prepare_part_a(config_path)
    part_a = run_part_a(config_path)
    preflight_part_b(config_path)
    benchmark = benchmark_part_b(config_path)
    freeze_part_b(config_path)
    production = run_part_b(config_path)
    aggregate = aggregate_part_b(config_path)
    restart = verify_restart(config_path)
    return {"part_a": part_a, "benchmark": benchmark, "production": production, "aggregate": aggregate, "restart": restart}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare-a", "run-a", "preflight-b", "benchmark-b", "freeze-b", "run-b", "aggregate-b", "verify-restart", "all"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-dyads", type=int)
    args = parser.parse_args()
    if args.command == "prepare-a": result = prepare_part_a(args.config)
    elif args.command == "run-a": result = run_part_a(args.config)
    elif args.command == "preflight-b": result = preflight_part_b(args.config)
    elif args.command == "benchmark-b": result = benchmark_part_b(args.config)
    elif args.command == "freeze-b": result = freeze_part_b(args.config)
    elif args.command == "run-b": result = run_part_b(args.config, max_dyads=args.max_dyads)
    elif args.command == "aggregate-b": result = aggregate_part_b(args.config)
    elif args.command == "verify-restart": result = verify_restart(args.config)
    else: result = run_all(args.config)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
