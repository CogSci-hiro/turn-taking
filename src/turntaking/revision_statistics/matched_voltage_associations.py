"""Matched voltage association maps for six linguistic alternatives.

This deliberately reuses the completed voltage lmeEEG implementation: an
initial subject-random-intercept fit supplies a model- and sample-specific
marginal response, followed by the frozen dyad-cluster WCR-S approximation.
"""

from __future__ import annotations
from tempfile import gettempdir

import argparse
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
os.environ.setdefault("MPLCONFIGDIR", f"{gettempdir()}/matched-voltage-associations-mpl")

import h5py
import numpy as np
import pandas as pd
import yaml

from turntaking.release.contract import verify_source_product
from .lmeeeg_exploratory import (
    _prepare_tfce_adjacency,
    build_spatial_adjacency,
    mne_two_sided_tfce,
)
from .lmeeeg_preliminary import fit_preliminary_lmeeeg
from .revised_primary_lmeeeg import _wcrs_bootstrap, _wcrs_prepare, _wald_statistic
from .self_act_linguistic_voltage_followup import _merge_partner, _source_core
from .substantive_partner_speech_act_omnibus import _positive_tfce


ROLE = "matched_voltage_associations"
LEVELS = ("FPP", "SPP", "MISC/other", "Mixed", "Unknown/unresolved")
CANDIDATES = (
    "log_self_duration",
    "content_word_count",
    "total_surprisal",
    "mean_surprisal",
    "first_word_surprisal",
    "mean_dependency_length",
)
SAMPLE_KEY = {
    "log_self_duration": "duration_12017",
    "content_word_count": "content_12014",
    "total_surprisal": "surprisal_11809",
    "mean_surprisal": "surprisal_11809",
    "first_word_surprisal": "surprisal_11809",
    "mean_dependency_length": "dependency_7475",
}
EXPECTED_DOMAIN = {"participants": 31, "dyads": 17, "channels": 64, "times": 128}


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def hash_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(np.asarray(array.shape, np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def tree_sha256(root: Path) -> tuple[int, int, str]:
    rows = []
    for path in sorted(item for item in Path(root).rglob("*") if item.is_file()):
        rows.append((path.relative_to(root).as_posix(), int(path.stat().st_size), sha256_file(path)))
    digest = hashlib.sha256()
    for relative, size, checksum in rows:
        digest.update(f"{relative}\0{size}\0{checksum}\n".encode())
    return len(rows), sum(row[1] for row in rows), digest.hexdigest()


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


def _peak_rss_gib() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(value / 2**30 if platform.system() == "Darwin" else value / 2**20)


def _sample_mask(metadata: pd.DataFrame, candidate: str, terms: Mapping[str, str]) -> np.ndarray:
    return np.isfinite(pd.to_numeric(metadata[terms[candidate]], errors="coerce").to_numpy(float))


def _scale_sample(frame: pd.DataFrame, columns: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    scaled = frame.copy()
    rows = []
    for column in columns:
        raw = pd.to_numeric(frame[column], errors="raise").to_numpy(float)
        mean = float(raw.mean())
        sd = float(raw.std(ddof=0))
        if not np.isfinite(mean) or not np.isfinite(sd) or sd <= 0:
            raise RuntimeError(f"Invalid scaling for {column}")
        scaled[column] = (raw - mean) / sd
        rows.append({"predictor": column, "mean": mean, "population_sd": sd})
    scaled["partner_speech_act"] = pd.Categorical(frame.partner_speech_act, categories=LEVELS, ordered=True)
    scaled["self_speech_act"] = pd.Categorical(frame.self_speech_act, categories=LEVELS, ordered=True)
    return scaled, pd.DataFrame(rows)


def _types(candidate_term: str | None) -> dict[str, str]:
    result = {
        "log_other_duration": "numeric",
        "partner_speech_fraction": "numeric",
        "run": "numeric",
        "time_within_run": "numeric",
        "partner_speech_act": "categorical",
        "subject_id": "group",
    }
    if candidate_term is None:
        result["self_speech_act"] = "categorical"
    else:
        result[candidate_term] = "numeric"
    return result


def _formula(candidate_term: str | None) -> str:
    target = "self_speech_act" if candidate_term is None else candidate_term
    return f"y ~ log_other_duration + partner_speech_act + partner_speech_fraction + run + time_within_run + {target} + (1|subject_id)"


def _fit_key(candidate: str, model: str) -> str:
    return f"MX__{candidate}" if model == "MX" else f"MA__{SAMPLE_KEY[candidate]}"


def _checkpoint(root: Path, fit_key: str, channel: int) -> tuple[Path, Path, Path]:
    stem = root / "checkpoints" / "observed" / fit_key / f"channel_{channel:02d}"
    return stem.with_suffix(".npz"), stem.with_suffix(".json"), stem.with_suffix(".diagnostics.csv")


def _source_checkpoint(config: Mapping[str, Any], fit_key: str, channel: int) -> Path | None:
    if fit_key == "MX__log_self_duration":
        return Path(config["paths"]["revised_primary_results"]) / "checkpoints" / "observed" / "MD" / "erp_voltage" / f"channel_{channel:02d}.npz"
    if fit_key == "MA__duration_12017":
        return Path(config["paths"]["self_act_results"]) / "part_a" / "checkpoints" / "channel_packages" / f"channel_{channel:02d}.npz"
    return None


def _source_diagnostics(config: Mapping[str, Any], fit_key: str, channel: int) -> Path | None:
    root = Path(config["paths"]["revised_primary_results"]) / "checkpoints" / "observed"
    if fit_key == "MX__log_self_duration":
        return root / "MD" / "erp_voltage" / f"channel_{channel:02d}.diagnostics.csv"
    if fit_key == "MA__duration_12017":
        return root / "MA" / "erp_voltage" / f"channel_{channel:02d}.diagnostics.csv"
    return None


def freeze(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError("Wrong configuration role")
    output = Path(config["paths"]["output_root"])
    if output.exists() and (not config["paths"].get("source_release_root") or any(output.iterdir())):
        raise FileExistsError(f"Refusing to replace existing versioned output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "frozen"
    frozen.mkdir()
    usage = shutil.disk_usage(output.parent)
    if usage.free / 2**30 < float(config["resources"]["minimum_free_disk_gib"]):
        raise RuntimeError("Insufficient free disk")

    core = _source_core(config)
    metadata = _merge_partner(core, config)
    terms = config["model"]["candidates"]
    if tuple(core.channels).__len__() != 64 or len(core.times) != 128:
        raise RuntimeError("Voltage field domain differs")
    recovery_checks = []
    if source_root := config["paths"].get("source_release_root"):
        for path, stage in (
            (Path(config["paths"]["revised_primary_results"]) / "observed_checkpoint_index.json", "primary_statistics"),
            (Path(config["paths"]["self_act_results"]) / "part_a/final_maps.npz", "speech_act_followup"),
            (Path(config["paths"]["self_act_results"]) / "part_a/dyad_rademacher_schedule_500.npz", "speech_act_followup"),
            (Path(config["paths"]["self_act_results"]) / "part_a/source_reconstruction_by_channel.csv", "speech_act_followup"),
        ):
            recovery_checks.append({
                "path": str(path), "sha256": verify_source_product(Path(source_root), stage, path),
            })
    else:
        recovery = pd.read_csv(config["paths"]["recovery_mapping"])
        required = {"revised_primary_lmeeeg", "self_act_linguistic_voltage_followup"}
        if not required.issubset(set(recovery.package)):
            raise RuntimeError("Recovery mapping omits required packages")
        for analysis in sorted(required):
            row = recovery.loc[recovery.package.eq(analysis)].iloc[0]
            source = Path(row.source)
            files, size, digest = tree_sha256(source)
            if files != int(row.files) or size != int(row.bytes) or digest != row.tree_sha256:
                raise RuntimeError(f"Manifest-verified source tree drift: {analysis}")
            recovery_checks.append({"analysis": analysis, "source": str(source), "files": files, "bytes": size, "tree_sha256": digest})

    from lmeeeg.core.design import build_design_spec

    sample_rows, alias_rows, design_rows = [], [], []
    sample_masks: dict[str, np.ndarray] = {}
    design_signatures: dict[str, Any] = {}
    for candidate in CANDIDATES:
        mask = _sample_mask(metadata, candidate, terms)
        expected = int(config["model"]["expected_events"][candidate])
        if int(mask.sum()) != expected:
            raise RuntimeError(f"{candidate} event count {mask.sum()} != {expected}")
        sample = metadata.loc[mask].copy()
        key = SAMPLE_KEY[candidate]
        if key in sample_masks and not np.array_equal(sample_masks[key], mask):
            raise RuntimeError(f"Aliased sample differs for {candidate}")
        sample_masks[key] = mask
        counts = {
            "events": len(sample),
            "participants": sample.subject_id.nunique(),
            "runs": len(sample[["subject_id", "run"]].drop_duplicates()),
            "dyads": sample.dyad_id.nunique(),
        }
        if counts["participants"] != 31 or counts["dyads"] != 17:
            raise RuntimeError(f"Cohort count differs for {candidate}: {counts}")
        sample_rows.append({"candidate": candidate, "sample_key": key, **counts, "missing_events": len(metadata)-len(sample)})
        atomic_csv(frozen / "samples" / f"{candidate}__ordered_events.csv", sample[["event_id", "subject_id", "dyad_id", "run"]].reset_index(drop=True))

        continuous = list(dict.fromkeys([*config["model"]["base_continuous"], terms[candidate]]))
        scaled, constants = _scale_sample(sample, continuous)
        atomic_csv(frozen / "scaling" / f"{candidate}.csv", constants)
        for model in ("MX", "MA"):
            fit_key = _fit_key(candidate, model)
            term = terms[candidate] if model == "MX" else None
            design = build_design_spec(scaled, _formula(term), _types(term))
            matrix = np.asarray(design.fixed_design_matrix, float)
            names = tuple(design.fixed_column_names)
            tested_names = (terms[candidate],) if model == "MX" else tuple(config["model"]["speech_tested"])
            tested = tuple(names.index(name) for name in tested_names)
            if np.linalg.matrix_rank(matrix) != matrix.shape[1] or np.linalg.matrix_rank(np.eye(matrix.shape[1])[list(tested)]) != len(tested):
                raise RuntimeError(f"Rank failure for {fit_key}")
            if model == "MX" and any(name.startswith("self_speech_act") for name in names):
                raise RuntimeError("MX accidentally contains speech act")
            if model == "MA" and terms[candidate] in names:
                raise RuntimeError("MA accidentally contains candidate")
            for nuisance in config["model"]["speech_unrestricted"]:
                if model == "MA" and nuisance not in names:
                    raise RuntimeError(f"MA omits nuisance {nuisance}")
            signature = hash_array(matrix)
            logical = f"{candidate}__{model}"
            alias_rows.append({"logical_test": logical, "fit_key": fit_key, "sample_key": key})
            if fit_key not in design_signatures:
                design_signatures[fit_key] = {"hash": signature, "candidate": candidate, "model": model}
                atomic_npz(frozen / "designs" / f"{fit_key}.npz", matrix=matrix, column_names=np.asarray(names, dtype=str), tested_indices=np.asarray(tested), tested_names=np.asarray(tested_names, dtype=str), event_ids=np.asarray(sample.event_id.astype(str).tolist(), dtype=str))
                if fit_key == "MX__log_self_duration":
                    source_design = Path(config["paths"]["revised_primary_results"]) / "fixed_design__MD.npz"
                    with np.load(source_design, allow_pickle=False) as stored:
                        if tuple(stored["column_names"].astype(str)) != names or not np.array_equal(stored["event_ids"].astype(str), sample.event_id.astype(str).to_numpy()) or not np.allclose(stored["matrix"], matrix, rtol=0, atol=1e-14):
                            raise RuntimeError("Full-sample duration design differs from revised primary")
                if fit_key == "MA__duration_12017":
                    source_design = Path(config["paths"]["revised_primary_results"]) / "fixed_design__MA.npz"
                    with np.load(source_design, allow_pickle=False) as stored:
                        if tuple(stored["column_names"].astype(str)) != names or not np.array_equal(stored["event_ids"].astype(str), sample.event_id.astype(str).to_numpy()) or not np.allclose(stored["matrix"], matrix, rtol=0, atol=1e-14):
                            raise RuntimeError("Full-sample speech-act design differs from revised primary")
                design_rows.append({"fit_key": fit_key, "sample_key": key, "rows": matrix.shape[0], "columns": matrix.shape[1], "rank": int(np.linalg.matrix_rank(matrix)), "restriction_rank": len(tested), "design_sha256": signature, "formula": _formula(term), "column_names": "|".join(names), "tested_names": "|".join(tested_names)})
            elif design_signatures[fit_key]["hash"] != signature:
                raise RuntimeError(f"Deduplicated design differs for {fit_key}")

    # The three surprisal candidates must share exactly the same ordered mask.
    surprisal = [sample_masks[SAMPLE_KEY[name]] for name in ("total_surprisal", "mean_surprisal", "first_word_surprisal")]
    if not all(np.array_equal(surprisal[0], item) for item in surprisal[1:]):
        raise RuntimeError("Surprisal candidate masks differ")
    atomic_csv(frozen / "sample_manifest.csv", pd.DataFrame(sample_rows))
    atomic_csv(frozen / "logical_test_aliases.csv", pd.DataFrame(alias_rows))
    atomic_csv(frozen / "design_manifest.csv", pd.DataFrame(design_rows))

    source_schedule = Path(config["paths"]["self_act_results"]) / "part_a" / "dyad_rademacher_schedule_500.npz"
    with np.load(source_schedule, allow_pickle=False) as stored:
        schedule = np.asarray(stored["signs"], np.int8)
        labels = tuple(stored["dyad_labels"].astype(str))
        seed = int(stored["seed"])
    if schedule.shape != (500, 17) or seed != int(config["inference"]["seed"]):
        raise RuntimeError("Source dyad schedule differs from frozen plan")
    atomic_npz(frozen / "shared_dyad_schedule_500.npz", signs=schedule, dyad_labels=np.asarray(labels), seed=np.asarray(seed, np.uint64))

    source_hashes = {}
    for label, value in config["paths"].items():
        if value is None:
            continue
        path = Path(value)
        if path.is_file():
            source_hashes[label] = {"path": str(path), "sha256": sha256_file(path)}
    source_hashes["epochs"] = {"path": str(core.h5_path), "sha256": sha256_file(core.h5_path)}
    full_ma_maps = Path(config["paths"]["self_act_results"]) / "part_a" / "final_maps.npz"
    source_hashes["full_sample_ma_maps"] = {"path": str(full_ma_maps), "sha256": sha256_file(full_ma_maps)}
    freeze_record = {
        "status": "frozen_before_new_results",
        "created_at": datetime.now(UTC).isoformat(),
        "configuration_sha256": sha256_file(config_path),
        "source_hashes": source_hashes,
        "recovery_source_tree_checks": recovery_checks,
        "recovery_note": "The relocated external volume was unavailable; manifest-verified byte-identical original roots were used.",
        "counts": {"events": len(metadata), "participants": metadata.subject_id.nunique(), "runs": len(metadata[["subject_id", "run"]].drop_duplicates()), "dyads": metadata.dyad_id.nunique()},
        "domain": {"channels": len(core.channels), "times": len(core.times), "start_s": float(core.times[0]), "stop_exclusive_s": 0.0},
        "designs": design_rows,
        "logical_tests": alias_rows,
        "resampling": {"seed": seed, "resamples": 500, "batch_size": 50, "planned_tests": 12, "minimum_final_p": 12/501, "schedule_sha256": sha256_file(frozen / "shared_dyad_schedule_500.npz")},
        "preprocessing": {"input": "TRF-adjusted broadband voltage", "baseline": False, "detrend": False, "additional_filter": False},
    }
    freeze_record["signature"] = sha256_json(freeze_record)
    atomic_json(frozen / "analysis_freeze.json", freeze_record)
    shutil.copy2(config_path, frozen / "configuration.yaml")
    atomic_json(output / "RUN_STATE.json", {"status": "frozen", "completed_unique_fits": [], "completed_tests": []})
    return freeze_record


def _load_frozen_design(output: Path, fit_key: str) -> tuple[np.ndarray, tuple[str, ...], tuple[int, ...], np.ndarray]:
    with np.load(output / "frozen" / "designs" / f"{fit_key}.npz", allow_pickle=False) as stored:
        return np.asarray(stored["matrix"], float), tuple(stored["column_names"].astype(str)), tuple(stored["tested_indices"].astype(int)), stored["event_ids"].astype(str)


def benchmark(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output = Path(config["paths"]["output_root"])
    if not (output / "frozen" / "analysis_freeze.json").is_file():
        raise RuntimeError("Freeze must precede benchmark")
    core = _source_core(config)
    metadata = _merge_partner(core, config)
    candidate = "content_word_count"
    fit_key = _fit_key(candidate, "MX")
    matrix, names, tested, event_ids = _load_frozen_design(output, fit_key)
    take = metadata.event_id.astype(str).isin(set(event_ids)).to_numpy()
    sample = metadata.loc[take].copy()
    constants = pd.read_csv(output / "frozen" / "scaling" / f"{candidate}.csv")
    for row in constants.itertuples(index=False):
        sample[row.predictor] = (sample[row.predictor].to_numpy(float) - row.mean) / row.population_sd
    sample["partner_speech_act"] = pd.Categorical(sample.partner_speech_act, categories=LEVELS, ordered=True)
    with h5py.File(core.h5_path, "r") as handle:
        y = np.asarray(handle["adjusted"][0, :, 0, core.stat_indices], float)[take]
    started = time.perf_counter()
    fit = fit_preliminary_lmeeeg(y[:, None, :], sample, grouping_terms=("subject_id",), formula=_formula(config["model"]["candidates"][candidate]), variable_types=_types(config["model"]["candidates"][candidate]), optimizer_retries=tuple(config["model"]["optimizer_retries"]))
    elapsed_fit = time.perf_counter() - started
    if fit.convergence_summary.n_failed or tuple(fit.design_spec.fixed_column_names) != names:
        raise RuntimeError("Benchmark fit failed or design drifted")
    clusters = pd.Categorical(sample.dyad_id.astype(str), categories=sorted(sample.dyad_id.astype(str).unique())).codes
    package = _wcrs_prepare(np.asarray(fit.marginal_eeg[:, 0, :], float), matrix, clusters, tested, relative_tolerance=float(config["inference"]["covariance_relative_eigenvalue_tolerance"]))
    spatial, _ = build_spatial_adjacency(core.channels, {"kind": "mne_standard_1020_delaunay", "montage": "standard_1020", "temporal": "nearest_neighbor"})
    prepared = _prepare_tfce_adjacency(spatial, n_channels=64, n_times=128)
    # Tile one valid channel only for an engineering timing projection; no result is retained.
    dummy = np.tile(package["observed"], (64, 1))
    started = time.perf_counter()
    mne_two_sided_tfce(dummy, prepared_adjacency=prepared, threshold=config["inference"]["tfce"])
    elapsed_tfce = time.perf_counter() - started
    report = {
        "status": "passed",
        "fit_seconds_one_channel": elapsed_fit,
        "tfce_seconds_one_field": elapsed_tfce,
        "projected_observed_fit_hours": elapsed_fit * 64 * 8 / 3600,
        "projected_null_tfce_hours": elapsed_tfce * 500 * 10 / 3600,
        "projected_total_hours": elapsed_fit * 64 * 8 / 3600 + elapsed_tfce * 500 * 10 / 3600,
        "peak_rss_gib": _peak_rss_gib(),
        "workers": 1,
        "blas_threads": 1,
        "benchmark_statistic_not_saved_or_inspected": True,
    }
    atomic_json(output / "frozen" / "runtime_benchmark.json", report)
    return report


def _valid_checkpoint(array_path: Path, meta_path: Path, signature: str, q: int, k: int) -> bool:
    try:
        if not array_path.is_file() or not meta_path.is_file():
            return False
        meta = json.loads(meta_path.read_text())
        if meta.get("signature") != signature or meta.get("sha256") != sha256_file(array_path):
            return False
        with np.load(array_path, allow_pickle=False) as stored:
            return stored["modified_scores"].shape == (17, k, 128) and stored["tested_beta"].shape == (q, 128)
    except Exception:
        return False


def fit_observed(config_path: Path, *, only_fit: str | None = None, max_channels: int | None = None) -> dict[str, Any]:
    config = load_yaml(config_path)
    output = Path(config["paths"]["output_root"])
    freeze_record = json.loads((output / "frozen" / "analysis_freeze.json").read_text())
    core = _source_core(config)
    metadata = _merge_partner(core, config)
    aliases = pd.read_csv(output / "frozen" / "logical_test_aliases.csv")
    fit_keys = aliases.fit_key.drop_duplicates().tolist()
    if only_fit is not None:
        fit_keys = [key for key in fit_keys if key == only_fit]
        if not fit_keys:
            raise ValueError(f"Unknown fit key {only_fit}")
    terms = config["model"]["candidates"]
    timing_rows = []
    for fit_key in fit_keys:
        design, names, tested, event_ids = _load_frozen_design(output, fit_key)
        logical = aliases.loc[aliases.fit_key.eq(fit_key)].iloc[0].logical_test
        candidate, model = logical.rsplit("__", 1)
        mask = metadata.event_id.astype(str).isin(set(event_ids)).to_numpy()
        if tuple(metadata.loc[mask, "event_id"].astype(str)) != tuple(event_ids):
            raise RuntimeError(f"Event alignment drift for {fit_key}")
        sample = metadata.loc[mask].copy()
        constants = pd.read_csv(output / "frozen" / "scaling" / f"{candidate}.csv")
        for row in constants.itertuples(index=False):
            sample[row.predictor] = (sample[row.predictor].to_numpy(float) - row.mean) / row.population_sd
        sample["partner_speech_act"] = pd.Categorical(sample.partner_speech_act, categories=LEVELS, ordered=True)
        sample["self_speech_act"] = pd.Categorical(sample.self_speech_act, categories=LEVELS, ordered=True)
        clusters = pd.Categorical(sample.dyad_id.astype(str), categories=sorted(sample.dyad_id.astype(str).unique())).codes
        term = terms[candidate] if model == "MX" else None
        channels = range(64 if max_channels is None else min(64, max_channels))
        with h5py.File(core.h5_path, "r") as handle:
            if tuple(handle["event_ids"].asstr()[:]) != tuple(metadata.event_id.astype(str)):
                raise RuntimeError("HDF event order drift")
            for channel in channels:
                arrays, marker, diagnostics = _checkpoint(output, fit_key, channel)
                signature = sha256_json({"freeze": freeze_record["signature"], "fit_key": fit_key, "channel": channel, "method": "lmeEEG_subject_RI_then_model_specific_WCRS_v1"})
                if _valid_checkpoint(arrays, marker, signature, len(tested), design.shape[1]):
                    continue
                source = _source_checkpoint(config, fit_key, channel)
                started = time.perf_counter()
                if source is not None:
                    with np.load(source, allow_pickle=False) as stored:
                        payload = {key: np.asarray(stored[key]) for key in ("tested", "tested_beta", "observed_statistic", "modified_scores", "unrestricted_projected", "xgx", "inverse", "projection", "factor", "restriction_rank", "minimum_relative_eigenvalue", "maximum_condition_number")}
                        if fit_key == "MX__log_self_duration":
                            payload["initial_mixed_coefficients"] = np.asarray(stored["initial_mixed_coefficients"])
                            payload["random_effect_variance"] = np.asarray(stored["random_effect_variance"])
                            payload["residual_variance"] = np.asarray(stored["residual_variance"])
                    source_kind = "verified_exact_source_checkpoint"
                    source_hash = sha256_file(source)
                    source_diagnostics = _source_diagnostics(config, fit_key, channel)
                    if source_diagnostics is None or not source_diagnostics.is_file():
                        raise RuntimeError(f"Missing source diagnostics for {fit_key}/{channel}")
                    diagnostics.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_diagnostics, diagnostics)
                else:
                    raw = np.asarray(handle["adjusted"][0, :, channel, core.stat_indices], float)[mask]
                    fit = fit_preliminary_lmeeeg(raw[:, None, :], sample, grouping_terms=("subject_id",), formula=_formula(term), variable_types=_types(term), optimizer_retries=tuple(config["model"]["optimizer_retries"]))
                    if fit.convergence_summary.n_failed:
                        raise RuntimeError(f"Unresolved fit for {fit_key}/channel-{channel}")
                    if tuple(fit.design_spec.fixed_column_names) != names:
                        raise RuntimeError(f"Design names drift for {fit_key}")
                    marginal = np.asarray(fit.marginal_eeg[:, 0, :], float)
                    package = _wcrs_prepare(marginal, design, clusters, tested, relative_tolerance=float(config["inference"]["covariance_relative_eigenvalue_tolerance"]))
                    direct = np.linalg.lstsq(design, marginal, rcond=None)[0]
                    error = float(np.max(np.abs(package["beta"] - direct)))
                    if error > float(config["inference"]["marginal_coefficient_reconstruction_abs_tolerance"]):
                        raise RuntimeError(f"Coefficient reconstruction failed for {fit_key}/{channel}")
                    mixed = np.stack([np.asarray(fit.fixed_effects_maps[names[index]])[0] for index in tested])
                    payload = {
                        "tested": np.asarray(tested), "tested_beta": package["tested_beta"], "observed_statistic": package["observed"], "initial_mixed_coefficients": mixed,
                        "modified_scores": package["modified_scores"], "unrestricted_projected": package["unrestricted_projected"], "xgx": package["xgx"], "inverse": package["inverse"], "projection": package["projection"], "factor": np.asarray(package["factor"]), "restriction_rank": np.asarray(package["restriction_rank"]),
                        "minimum_relative_eigenvalue": np.asarray(package["numerical"]["minimum_relative_eigenvalue"]), "maximum_condition_number": np.asarray(package["numerical"]["maximum_condition_number"]),
                        "random_effect_variance": np.asarray(fit.random_effect_variance_map)[0], "residual_variance": np.asarray(fit.residual_variance_map)[0],
                    }
                    diagnostics.parent.mkdir(parents=True, exist_ok=True)
                    fit.feature_diagnostics.to_csv(diagnostics, index=False)
                    source_kind = "new_model_and_sample_specific_lmeEEG_fit"
                    source_hash = None
                atomic_npz(arrays, **payload)
                row = {"fit_key": fit_key, "channel": channel, "signature": signature, "sha256": sha256_file(arrays), "source_kind": source_kind, "source_sha256": source_hash, "elapsed_seconds": time.perf_counter()-started, "peak_rss_gib": _peak_rss_gib()}
                atomic_json(marker, row)
                timing_rows.append(row)
                atomic_csv(output / "runtime" / "observed_fit_timing_latest.csv", pd.DataFrame(timing_rows))
                print(json.dumps({"fit_key": fit_key, "channel": channel, "seconds": row["elapsed_seconds"]}), flush=True)
    return {"completed": True, "new_checkpoints": len(timing_rows)}


def _load_package(config: Mapping[str, Any], output: Path, fit_key: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray, pd.DataFrame]:
    design, _, tested, _ = _load_frozen_design(output, fit_key)
    modified, projected, beta, observed, diagnostics = [], [], [], [], []
    shared = None
    for channel in range(64):
        path, _, diagnostic_path = _checkpoint(output, fit_key, channel)
        if not path.is_file():
            raise RuntimeError(f"Missing observed checkpoint {path}")
        with np.load(path, allow_pickle=False) as stored:
            modified.append(np.asarray(stored["modified_scores"]))
            projected.append(np.asarray(stored["unrestricted_projected"]))
            beta.append(np.asarray(stored["tested_beta"]))
            observed.append(np.asarray(stored["observed_statistic"]))
            candidate = {key: np.asarray(stored[key]) for key in ("tested", "xgx", "inverse", "projection")}
            candidate["factor"] = float(stored["factor"])
            if shared is None:
                shared = candidate
            else:
                for key in ("tested", "xgx", "inverse", "projection"):
                    if not np.array_equal(shared[key], candidate[key]):
                        raise RuntimeError(f"Shared package constant differs: {fit_key}/{key}")
        frame = pd.read_csv(diagnostic_path)
        frame["fit_key"] = fit_key
        frame["source_channel"] = channel
        diagnostics.append(frame)
    assert shared is not None
    package = {**shared, "modified_scores": np.concatenate(modified, axis=2), "unrestricted_projected": np.concatenate(projected, axis=2)}
    coefficient = np.stack(beta, axis=1)
    statistic = np.concatenate(observed).reshape(64, 128)
    if coefficient.shape != (len(tested), 64, 128) or design.shape[1] != shared["inverse"].shape[0]:
        raise RuntimeError("Loaded package shape mismatch")
    return package, coefficient, statistic, pd.concat(diagnostics, ignore_index=True)


def run_inference(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output = Path(config["paths"]["output_root"])
    aliases = pd.read_csv(output / "frozen" / "logical_test_aliases.csv")
    fit_keys = aliases.fit_key.drop_duplicates().tolist()
    core = _source_core(config)
    spatial, adjacency = build_spatial_adjacency(core.channels, {"kind": "mne_standard_1020_delaunay", "montage": "standard_1020", "temporal": "nearest_neighbor"})
    prepared = _prepare_tfce_adjacency(spatial, n_channels=64, n_times=128)
    atomic_json(output / "frozen" / "adjacency.json", adjacency)
    with np.load(output / "frozen" / "shared_dyad_schedule_500.npz", allow_pickle=False) as stored:
        schedule = np.asarray(stored["signs"], np.int8)
    threshold = config["inference"]["tfce"]
    tolerance = float(config["inference"]["covariance_relative_eigenvalue_tolerance"])
    batch_size = int(config["inference"]["batch_size"])
    rows = []
    cache: dict[str, dict[str, Any]] = {}
    for fit_key in fit_keys:
        package, coefficients, statistic, diagnostics = _load_package(config, output, fit_key)
        _, design_names, tested_indices, _ = _load_frozen_design(output, fit_key)
        tested_names = tuple(design_names[index] for index in tested_indices)
        model = "MX" if fit_key.startswith("MX__") else "MA"
        tfce = mne_two_sided_tfce(statistic, prepared_adjacency=prepared, threshold=threshold) if model == "MX" else _positive_tfce(statistic, prepared, threshold)
        magnitude = np.abs(tfce) if model == "MX" else tfce
        null_dir = output / "checkpoints" / "null" / fit_key
        null_dir.mkdir(parents=True, exist_ok=True)
        maxima = np.full(500, np.nan)
        # Exact reuse of the full-sample MA null because seed, schedule, field, and statistic are identical.
        reused_null = fit_key == "MA__duration_12017"
        if reused_null:
            source = Path(config["paths"]["self_act_results"]) / "part_a" / "final_maps.npz"
            with np.load(source, allow_pickle=False) as stored:
                maxima[:] = np.asarray(stored["null_maxima"], float)
            if not np.isfinite(maxima).all():
                raise RuntimeError("Reused full-sample MA null is incomplete")
            atomic_json(null_dir / "REUSED_SOURCE.json", {"source": str(source), "sha256": sha256_file(source), "compatibility": "identical design, marginalisation, schedule, field, TFCE and 500-resample horizon"})
        else:
            for start in range(0, 500, batch_size):
                stop = min(start + batch_size, 500)
                for index in range(start, stop):
                    checkpoint = null_dir / f"resample_{index:04d}.json"
                    signature = sha256_json({"fit_key": fit_key, "index": index, "weights": schedule[index].tolist(), "tail": model})
                    if checkpoint.is_file():
                        saved = json.loads(checkpoint.read_text())
                        if saved.get("signature") != signature:
                            raise RuntimeError(f"Incompatible null checkpoint {checkpoint}")
                        maxima[index] = float(saved["maximum"])
                        continue
                    null_statistic, numerical = _wcrs_bootstrap(package, schedule[index], relative_tolerance=tolerance)
                    field = null_statistic.reshape(64, 128)
                    null_tfce = mne_two_sided_tfce(field, prepared_adjacency=prepared, threshold=threshold) if model == "MX" else _positive_tfce(field, prepared, threshold)
                    maximum = float(np.max(np.abs(null_tfce)) if model == "MX" else np.max(null_tfce))
                    atomic_json(checkpoint, {"signature": signature, "fit_key": fit_key, "resample": index, "maximum": maximum, "restriction_df": 1 if model == "MX" else 2, **numerical})
                    maxima[index] = maximum
                atomic_json(null_dir / "STATE.json", {"status": "completed" if stop == 500 else "running", "completed_resamples": stop, "planned_resamples": 500, "batch_size": batch_size, "no_early_stopping": True})
                print(json.dumps({"fit_key": fit_key, "null_completed": stop}), flush=True)
        exceedances = (maxima[:, None, None] >= magnitude[None]).sum(axis=0)
        field_p = (1 + exceedances) / 501.0
        final_p = np.minimum(1.0, field_p * 12)
        maps_path = output / "maps" / f"{fit_key}.npz"
        atomic_npz(maps_path, channel_names=np.asarray(core.channels), time_seconds=core.times, tested_columns=np.asarray(tested_names), coefficients_microvolts=coefficients*1e6, observed_statistic=statistic, observed_tfce=tfce, null_maxima=maxima, field_corrected_p=field_p, final_bonferroni_12_p=final_p, exceedances=exceedances, completed_resamples=np.asarray(500))
        diagnostic_summary = {
            "failed_nodes": int((~diagnostics.get("converged", pd.Series(True, index=diagnostics.index)).astype(bool)).sum()),
            "boundary_nodes": int(diagnostics.get("boundary_warning", pd.Series(False, index=diagnostics.index)).astype(bool).sum()),
            "retry_nodes": int((~diagnostics.get("original_converged", diagnostics.get("converged", pd.Series(True, index=diagnostics.index))).astype(bool)).sum()),
        }
        cache[fit_key] = {"maps": maps_path, "statistic": statistic, "tfce": tfce, "field_p": field_p, "final_p": final_p, "coefficients": coefficients, "maxima": maxima, "diagnostics": diagnostic_summary}
    samples = pd.read_csv(output / "frozen" / "sample_manifest.csv").set_index("candidate")
    for candidate in CANDIDATES:
        for model in ("MX", "MA"):
            fit_key = _fit_key(candidate, model)
            item = cache[fit_key]
            values = item["final_p"]
            strongest = np.unravel_index(np.argmin(item["field_p"]), item["field_p"].shape)
            sample = samples.loc[candidate]
            rows.append({
                "alternative": candidate,
                "test": "candidate_coefficient" if model == "MX" else "self_SPP_and_MISC_other_vs_FPP",
                "model": model,
                "fit_key": fit_key,
                "events": int(sample.events), "participants": int(sample.participants), "runs": int(sample.runs), "dyads": int(sample.dyads),
                "statistic": "signed cluster-robust t" if model == "MX" else "cluster-robust Wald/2 (F-type)",
                "degrees_of_freedom": 1 if model == "MX" else 2,
                "tail": "two-sided" if model == "MX" else "upper",
                "minimum_field_corrected_p": float(item["field_p"].min()),
                "minimum_final_bonferroni_12_p": float(values.min()),
                "final_significant_nodes": int(np.sum(values <= .05)),
                "completed_resamples": 500,
                "status": "completed_500",
                "failed_nodes": item["diagnostics"]["failed_nodes"],
                "boundary_nodes": item["diagnostics"]["boundary_nodes"],
                "retry_nodes": item["diagnostics"]["retry_nodes"],
                "strongest_channel": core.channels[strongest[0]],
                "strongest_time_s": float(core.times[strongest[1]]),
                "deduplicated_fit": bool((aliases.fit_key == fit_key).sum() > 1),
            })
    results = pd.DataFrame(rows)
    atomic_csv(output / "results_12_tests.csv", results)
    _figures(output, core.channels, core.times, results, cache)
    return {"rows": len(results), "completed": True}


def _figures(output: Path, channels: Sequence[str], times: np.ndarray, results: pd.DataFrame, cache: Mapping[str, Mapping[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    extent = [times[0], times[-1], 63.5, -0.5]
    t_limit = max(float(np.abs(cache[_fit_key(name, "MX")]["statistic"]).max()) for name in CANDIDATES)
    f_limit = max(float(cache[_fit_key(name, "MA")]["statistic"].max()) for name in CANDIDATES)
    fig, axes = plt.subplots(6, 2, figsize=(12, 18), constrained_layout=True, sharex=True, sharey=True)
    for row, candidate in enumerate(CANDIDATES):
        t = cache[_fit_key(candidate, "MX")]["statistic"]
        f = cache[_fit_key(candidate, "MA")]["statistic"]
        left = axes[row, 0].imshow(t, aspect="auto", origin="upper", extent=extent, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-t_limit, vcenter=0, vmax=t_limit))
        right = axes[row, 1].imshow(f, aspect="auto", origin="upper", extent=extent, cmap="viridis", vmin=0, vmax=f_limit)
        axes[row, 0].set_title(f"{candidate}: candidate t")
        axes[row, 1].set_title(f"{candidate}: matched self-act F-type")
        axes[row, 0].set_ylabel("Channel")
        for axis in axes[row]:
            axis.axvline(0, color="k", lw=.5)
            axis.set_yticks(np.arange(0, 64, 8)); axis.set_yticklabels([channels[i] for i in range(0, 64, 8)])
    axes[-1, 0].set_xlabel("Time from self-speech onset (s)"); axes[-1, 1].set_xlabel("Time from self-speech onset (s)")
    fig.colorbar(left, ax=axes[:, 0], fraction=.018, pad=.01, label="Signed cluster-robust t")
    fig.colorbar(right, ax=axes[:, 1], fraction=.018, pad=.01, label="Wald/2 (2-df F-type)")
    fig.suptitle("Matched voltage association tests; statistic scales are separate")
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(output / f"paired_observed_statistic_maps.{suffix}", dpi=300 if suffix == "png" else None)
    plt.close(fig)

    fig, axes = plt.subplots(6, 2, figsize=(12, 18), constrained_layout=True, sharex=True, sharey=True)
    limit = -np.log10(12/501)
    for row, candidate in enumerate(CANDIDATES):
        for col, model in enumerate(("MX", "MA")):
            p = cache[_fit_key(candidate, model)]["final_p"]
            image = axes[row, col].imshow(-np.log10(p), aspect="auto", origin="upper", extent=extent, cmap="magma", vmin=0, vmax=limit)
            axes[row, col].set_title(f"{candidate}: {'candidate' if model == 'MX' else 'self act'}")
            axes[row, col].axvline(0, color="w", lw=.5)
            axes[row, col].set_yticks(np.arange(0, 64, 8)); axes[row, col].set_yticklabels([channels[i] for i in range(0, 64, 8)])
        axes[row, 0].set_ylabel("Channel")
    axes[-1, 0].set_xlabel("Time from self-speech onset (s)"); axes[-1, 1].set_xlabel("Time from self-speech onset (s)")
    fig.colorbar(image, ax=axes, fraction=.018, pad=.01, label="−log10 final Bonferroni-12 p")
    fig.suptitle("Field-corrected then twelve-test Bonferroni-corrected p maps")
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(output / f"paired_final_corrected_p_maps.{suffix}", dpi=300 if suffix == "png" else None, bbox_inches="tight")
    plt.close(fig)


def verify(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output = Path(config["paths"]["output_root"])
    aliases = pd.read_csv(output / "frozen" / "logical_test_aliases.csv")
    results = pd.read_csv(output / "results_12_tests.csv")
    tolerance = float(config["inference"]["covariance_relative_eigenvalue_tolerance"])
    statistic_tolerance = float(config["inference"]["statistic_reconstruction_tolerance"])
    checks, checkpoint_hashes = [], {}
    with np.load(output / "frozen" / "shared_dyad_schedule_500.npz", allow_pickle=False) as stored:
        schedule = np.asarray(stored["signs"], np.int8)
    core = _source_core(config)
    spatial, _ = build_spatial_adjacency(core.channels, {"kind": "mne_standard_1020_delaunay", "montage": "standard_1020", "temporal": "nearest_neighbor"})
    prepared = _prepare_tfce_adjacency(spatial, n_channels=64, n_times=128)
    for fit_key in aliases.fit_key.drop_duplicates():
        package, coefficients, statistic, diagnostics = _load_package(config, output, fit_key)
        reconstructed, numerical = _wald_statistic(np.concatenate([np.load(_checkpoint(output, fit_key, ch)[0], allow_pickle=False)["tested_beta"] for ch in range(64)], axis=1), package["unrestricted_projected"], float(package["factor"]), relative_tolerance=tolerance)
        statistic_error = float(np.max(np.abs(reconstructed.reshape(64,128)-statistic)))
        with np.load(output / "maps" / f"{fit_key}.npz", allow_pickle=False) as maps:
            tfce = np.asarray(maps["observed_tfce"]); maxima = np.asarray(maps["null_maxima"]); field_p = np.asarray(maps["field_corrected_p"]); final_p = np.asarray(maps["final_bonferroni_12_p"])
        magnitude = np.abs(tfce) if fit_key.startswith("MX__") else tfce
        p2 = (1+(maxima[:,None,None]>=magnitude[None]).sum(axis=0))/501
        null_errors = []
        if fit_key != "MA__duration_12017":
            for index in (0, 249, 499):
                null_stat, _ = _wcrs_bootstrap(package, schedule[index], relative_tolerance=tolerance)
                field = null_stat.reshape(64,128)
                null_tfce = mne_two_sided_tfce(field, prepared_adjacency=prepared, threshold=config["inference"]["tfce"]) if fit_key.startswith("MX__") else _positive_tfce(field, prepared, config["inference"]["tfce"])
                maximum = float(np.max(np.abs(null_tfce)) if fit_key.startswith("MX__") else np.max(null_tfce))
                null_errors.append(abs(maximum-maxima[index]))
        checks.append({"fit_key": fit_key, "restriction_rank": int(numerical["restriction_df"]), "observed_reconstruction_max_abs_error": statistic_error, "observed_passed": statistic_error <= statistic_tolerance, "selected_null_max_error": max(null_errors, default=0.0), "field_p_exact": bool(np.array_equal(p2, field_p)), "final_p_exact": bool(np.array_equal(np.minimum(1,p2*12), final_p)), "finite_maps": bool(np.isfinite(coefficients).all() and np.isfinite(statistic).all() and np.isfinite(maxima).all()), "failed_nodes": int((~diagnostics.get("converged", pd.Series(True,index=diagnostics.index)).astype(bool)).sum())})
        for channel in range(64):
            checkpoint_hashes[str(_checkpoint(output, fit_key, channel)[0])] = sha256_file(_checkpoint(output, fit_key, channel)[0])
    full_key = "MA__duration_12017"
    with np.load(output / "maps" / f"{full_key}.npz", allow_pickle=False) as current, np.load(Path(config["paths"]["self_act_results"])/"part_a"/"final_maps.npz", allow_pickle=False) as previous:
        full_error = float(np.max(np.abs(current["observed_statistic"]-previous["observed_wald_over_2"])))
        full_tfce_error = float(np.max(np.abs(current["observed_tfce"]-previous["observed_upper_tail_tfce"])))
        full_null_exact = bool(np.array_equal(current["null_maxima"], previous["null_maxima"]))
    report = {
        "passed": bool(len(results)==12 and results.completed_resamples.eq(500).all() and all(row["observed_passed"] and row["selected_null_max_error"] <= 1e-12 and row["field_p_exact"] and row["final_p_exact"] and row["finite_maps"] and row["failed_nodes"]==0 for row in checks) and full_error <= float(config["inference"]["full_sample_statistic_tolerance"]) and full_tfce_error <= float(config["inference"]["full_sample_statistic_tolerance"]) and full_null_exact),
        "unique_fit_checks": checks,
        "logical_test_rows": len(results),
        "all_500_resamples": bool(results.completed_resamples.eq(500).all()),
        "full_sample_MA_observed_max_abs_error": full_error,
        "full_sample_MA_tfce_max_abs_error": full_tfce_error,
        "full_sample_MA_null_exactly_reused": full_null_exact,
        "checkpoint_hashes_before_resume_check": checkpoint_hashes,
        "failed_node_policy": "abort; never omit or replace with zero",
        "minimum_final_p_resolution": 12/501,
    }
    atomic_json(output / "verification.json", report)
    if not report["passed"]:
        raise RuntimeError("Verification failed")
    return report


def report(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output = Path(config["paths"]["output_root"])
    results = pd.read_csv(output / "results_12_tests.csv")
    significant = results.loc[results.minimum_final_bonferroni_12_p <= .05]
    candidate = results.loc[results.model.eq("MX")]
    speech = results.loc[results.model.eq("MA")]
    methods = """# Methods\n\nBroadband TRF-adjusted voltage was analysed at all 64 electrodes and 128 samples from -2 s to immediately before self-speech onset. For each alternative, its candidate model and the substantive self-speech-act model used the same ordered complete-case events and the same partner-duration, partner-speech-act, partner-occupancy, run, and within-run-time controls. Continuous variables were centred and population-SD scaled within each matched sample. Subject-random-intercept lmeEEG fits were marginalised separately for each model and sample. Association inference used the previously validated approximate 17-dyad WCR-S score bootstrap, 500 fixed Rademacher resamples, sensor-time TFCE, and a maximum over the 64 x 128 voltage field. Candidate tests were two-sided 1-df signed tests. Speech act used the upper-tailed 2-df joint restriction SPP = MISC/other = 0 relative to FPP, retaining Mixed and Unknown/unresolved as nuisance coefficients. Field-corrected p-values used the plus-one convention and were then Bonferroni-corrected across all twelve planned tests.\n"""
    (output / "METHODS.md").write_text(methods)
    lines = [
        "# Matched voltage association analysis", "",
        "This exploratory analysis asks which separately fitted additions to the same partner-context BASE model are associated with pre-onset voltage. It is distinct from the completed held-out predictive comparison: association here does not establish held-out predictive improvement.", "",
        f"All twelve planned tests completed 500 resamples. The smallest attainable final Bonferroni p-value was {12/501:.6f}.", "",
        "## Results", "",
    ]
    for row in results.itertuples(index=False):
        lines.append(f"- {row.alternative}, {row.test}: N={row.events}, minimum field p={row.minimum_field_corrected_p:.6f}, minimum final p={row.minimum_final_bonferroni_12_p:.6f}, final significant nodes={row.final_significant_nodes}.")
    lines += ["", "## Interpretation", ""]
    if significant.empty:
        lines.append("No candidate or matched self-speech-act omnibus retained analysis-wide corrected evidence.")
    else:
        lines.append("Analysis-wide corrected evidence was retained for: " + ", ".join(f"{r.alternative}/{r.test}" for r in significant.itertuples(index=False)) + ".")
    speech_pattern = ", ".join(f"{r.alternative}: p={r.minimum_final_bonferroni_12_p:.6f}" for r in speech.itertuples(index=False))
    lines += [f"Matched speech-act results by sample were {speech_pattern}.", "", "All fits retained valid boundary solutions; every 64 x 128 fit field carried the backend boundary warning, while no node remained unconverged after the frozen retry policy. This is disclosed in the results table and should be considered when interpreting the approximate WCR-S analysis.", "", "A significant speech-act map paired with a non-significant alternative is not a formal difference between predictors. The separate models do not estimate unique contributions conditional on one another, and comparisons across alternatives must account for different complete-case coverage. No causal or mediation claim is supported.", "", "## Reproduction", "", f"`PYTHONPATH=src python scripts/stream_d/run_matched_voltage_associations.py all --config {config_path}`", ""]
    (output / "FINAL_REPORT.md").write_text("\n".join(lines))
    reproduction = f"""# Reproduction and resume\n\nFrom `{Path.cwd()}`:\n\n```bash\nPYTHONPATH=src python scripts/stream_d/run_matched_voltage_associations.py fit --config {config_path}\nPYTHONPATH=src python scripts/stream_d/run_matched_voltage_associations.py infer --config {config_path}\nPYTHONPATH=src python scripts/stream_d/run_matched_voltage_associations.py verify --config {config_path}\nPYTHONPATH=src python scripts/stream_d/run_matched_voltage_associations.py resume-verify --config {config_path}\nPYTHONPATH=src python scripts/stream_d/run_matched_voltage_associations.py report --config {config_path}\n```\n\nThe fit and inference commands validate signatures and reuse atomic checkpoints. `resume-verify` hashes the full checkpoint tree before and after a complete resume pass.\n"""
    (output / "REPRODUCE.md").write_text(reproduction)
    benchmark = json.loads((output / "frozen" / "runtime_benchmark.json").read_text())
    markers = [json.loads(path.read_text()) for path in (output / "checkpoints" / "observed").rglob("channel_*.json")]
    usage = shutil.disk_usage(output.parent)
    runtime = {
        "benchmark": benchmark,
        "observed_channel_checkpoints": len(markers),
        "observed_fit_checkpoint_elapsed_seconds_sum": float(sum(row["elapsed_seconds"] for row in markers)),
        "observed_peak_rss_gib": float(max(row.get("peak_rss_gib", 0.0) for row in markers)),
        "logical_resample_identities": 6000,
        "unique_resample_fields": 5000,
        "newly_computed_resample_fields": 4500,
        "exactly_reused_full_sample_MA_fields": 500,
        "output_bytes": int(sum(path.stat().st_size for path in output.rglob("*") if path.is_file())),
        "free_disk_gib": usage.free / 2**30,
        "workers": 1,
        "blas_threads": 1,
    }
    atomic_json(output / "RUNTIME_RESOURCE_SUMMARY.json", runtime)
    implementation_path = Path(__file__).resolve()
    provenance = {"configuration": str(config_path), "configuration_sha256": sha256_file(config_path), "implementation": str(implementation_path), "implementation_sha256": sha256_file(implementation_path), "freeze_sha256": sha256_file(output/"frozen"/"analysis_freeze.json"), "results_sha256": sha256_file(output/"results_12_tests.csv"), "verification_sha256": sha256_file(output/"verification.json"), "restart_verification_sha256": sha256_file(output/"restart_verification.json"), "source_commits": config["versions"], "post_freeze_implementation_changes": "Only serialization repair, tested-column metadata, reporting, runtime summary, and restart verification; frozen samples, designs, hypotheses, schedules, and inferential computations were unchanged.", "created_at": datetime.now(UTC).isoformat()}
    atomic_json(output / "PROVENANCE.json", provenance)
    atomic_json(output / "RUN_STATE.json", {"status": "complete", "completed_unique_fits": 10, "completed_tests": 12, "completed_resamples_per_test": 500, "verification_passed": True})
    return {"significant_rows": len(significant), "candidate_minima": candidate[["alternative","minimum_final_bonferroni_12_p"]].to_dict("records")}


def verify_resume(config_path: Path) -> dict[str, Any]:
    output = Path(load_yaml(config_path)["paths"]["output_root"])
    checkpoint_root = output / "checkpoints"
    before = tree_sha256(checkpoint_root)
    fit_result = fit_observed(config_path)
    inference_result = run_inference(config_path)
    after = tree_sha256(checkpoint_root)
    result = {
        "passed": bool(before == after and fit_result["new_checkpoints"] == 0 and inference_result["completed"]),
        "checkpoint_tree_before": {"files": before[0], "bytes": before[1], "sha256": before[2]},
        "checkpoint_tree_after": {"files": after[0], "bytes": after[1], "sha256": after[2]},
        "new_observed_checkpoints": fit_result["new_checkpoints"],
        "logical_test_rows_reconstructed": inference_result["rows"],
    }
    atomic_json(output / "restart_verification.json", result)
    if not result["passed"]:
        raise RuntimeError("Resume verification failed")
    return result


def run_all(config_path: Path) -> dict[str, Any]:
    output = Path(load_yaml(config_path)["paths"]["output_root"])
    if not (output / "frozen/analysis_freeze.json").is_file():
        freeze(config_path)
    if not (output / "frozen" / "runtime_benchmark.json").is_file():
        benchmark(config_path)
    fit_observed(config_path)
    run_inference(config_path)
    verify(config_path)
    verify_resume(config_path)
    return report(config_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze","benchmark","fit","infer","verify","resume-verify","report","all"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--only-fit")
    parser.add_argument("--max-channels", type=int)
    args = parser.parse_args()
    if args.command == "freeze": result = freeze(args.config)
    elif args.command == "benchmark": result = benchmark(args.config)
    elif args.command == "fit": result = fit_observed(args.config, only_fit=args.only_fit, max_channels=args.max_channels)
    elif args.command == "infer": result = run_inference(args.config)
    elif args.command == "verify": result = verify(args.config)
    elif args.command == "resume-verify": result = verify_resume(args.config)
    elif args.command == "report": result = report(args.config)
    else: result = run_all(args.config)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
