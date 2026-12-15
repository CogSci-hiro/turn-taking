"""Matched partner-speech-act sensitivity for run-held-out decoding.

The completed reference analysis is immutable.  This adapter reads its frozen
event/fold definitions, fold-specific nested-TRF voltage, observed decisions,
and circular-shift schedule.  Partner speech-act effects are estimated only in
each decoder training fold, separately at every channel/time sample.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from datetime import UTC, datetime
from functools import lru_cache, partial
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Mapping

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from scipy import stats

from turntaking.release.contract import verify_source_product
from . import run_heldout_duration_latency_decoding as reference
from turntaking.viz._style import DURATION_COLOR_1, LATENCY_COLOR_1
from turntaking.viz.components.decoding import _plot_diagonal as _legacy_plot_diagonal
from turntaking.viz.components.decoding import _plot_generalization as _legacy_plot_generalization

TARGETS = ("duration", "latency")
N_TIMES = 128
N_CHANNELS = 64
ALGORITHM = "fold_local_partner_act_ols_run_heldout_svm_v1"


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in {path}")
    return value


def _repo() -> Path:
    return Path(__file__).resolve().parents[3]


def _resolve(value: str | Path) -> Path:
    p = Path(value)
    return p.resolve() if p.is_absolute() else (_repo() / p).resolve()


def _root(config: Mapping[str, Any]) -> Path:
    return _resolve(config["paths"]["output_root"])


def _ref(config: Mapping[str, Any]) -> Path:
    return _resolve(config["paths"]["reference_output"])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def _atomic_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(_repo()), *args], text=True).strip()


def _software() -> dict[str, str]:
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}


@lru_cache(maxsize=8)
def _cached_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _rows(config: Mapping[str, Any], subject: str, target: str) -> pd.DataFrame:
    ref = _ref(config)
    assignments = _cached_csv(str(ref / "frozen" / "target_assignments.csv"))
    metadata = _cached_csv(str(ref / "frozen" / "matched_event_metadata.csv"))[["event_id", "subject_id", "dyad_id", "run", "self_onset_s"]]
    partner = _cached_csv(str(_resolve(config["paths"]["partner_metadata"])))[["event_id", "partner_speech_act"]]
    rows = assignments.query("subject_id == @subject and target == @target").merge(metadata, on=["event_id", "subject_id"], validate="one_to_one")
    rows = rows.merge(partner, on="event_id", validate="one_to_one")
    return rows.sort_values(["run", "self_onset_s", "event_id"]).reset_index(drop=True)


def _source_preproc(config: Mapping[str, Any], subject: str, run: int) -> Path:
    return _ref(config) / "checkpoints" / "preprocessing" / "folds" / subject / f"outer-run-{run:02d}.npz"


def _source_observed(config: Mapping[str, Any], subject: str, target: str, run: int) -> Path:
    return _ref(config) / "checkpoints" / "observed" / subject / target / f"outer-run-{run:02d}.npz"


def _observed_path(root: Path, subject: str, target: str, run: int) -> Path:
    return root / "checkpoints" / "observed" / subject / target / f"outer-run-{run:02d}.npz"


def _null_path(root: Path, subject: str, target: str, start: int, stop: int) -> Path:
    return root / "checkpoints" / "null" / subject / target / f"resamples-{start:03d}-{stop - 1:03d}.npz"


def _eligibility(config: Mapping[str, Any]) -> pd.DataFrame:
    return pd.read_csv(_ref(config) / "frozen" / "fold_eligibility.csv")


def _subjects(config: Mapping[str, Any]) -> list[str]:
    spec = json.loads((_ref(config) / "frozen" / "specification.json").read_text())
    return list(spec["eligible_participants"])


def fit_partner_act_adjustment(train_x: np.ndarray, train_categories: np.ndarray, levels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return overall training mean and level deviations for saturated OLS."""
    if train_x.ndim != 3 or train_x.shape[1:] != (N_CHANNELS, N_TIMES):
        raise ValueError("Expected events x 64 channels x 128 times")
    overall = train_x.mean(axis=0, dtype=np.float64)
    deviations = np.empty((len(levels), N_CHANNELS, N_TIMES), dtype=np.float64)
    for i, level in enumerate(levels):
        mask = train_categories == level
        if not mask.any():
            deviations[i] = np.nan
        else:
            deviations[i] = train_x[mask].mean(axis=0, dtype=np.float64) - overall
    return overall, deviations


def apply_partner_act_adjustment(x: np.ndarray, categories: np.ndarray, levels: list[str], deviations: np.ndarray) -> np.ndarray:
    lookup = {level: i for i, level in enumerate(levels)}
    indices = np.asarray([lookup.get(str(v), -1) for v in categories], dtype=int)
    if np.any(indices < 0) or np.any(~np.isfinite(deviations[indices])):
        raise ValueError("Cannot apply adjustment for absent or unknown category")
    return x.astype(np.float64, copy=False) - deviations[indices]


def freeze(config_path: Path, config: Mapping[str, Any]) -> Path:
    root, ref = _root(config), _ref(config)
    root.mkdir(parents=True, exist_ok=True)
    if _sha256(_resolve(config["paths"]["partner_metadata"])) != config["authoritative"]["partner_metadata_sha256"]:
        raise RuntimeError("Partner metadata hash mismatch")
    required = [ref / "VERIFICATION.json", ref / "PROVENANCE.json", ref / "observed" / "observed_matrices.npz", ref / "inference" / "joint_max_inference.npz", ref / "frozen" / "target_assignments.csv", ref / "frozen" / "fold_eligibility.csv", ref / "frozen" / "null_schedule.npz", ref / "frozen" / "null_schedule_rows.csv"]
    if source := config["paths"].get("source_release_root"):
        for path in [*required, ref / "frozen/specification.json"]:
            verify_source_product(Path(source), "reference_decoding", path)
    if any(not p.is_file() for p in required):
        raise FileNotFoundError([str(p) for p in required if not p.is_file()])
    verification = json.loads((ref / "VERIFICATION.json").read_text())
    if not verification.get("passed") or verification.get("null_schedule_resamples") != 500:
        raise RuntimeError("Reference package is not verified and complete")
    source_hashes = {str(p.relative_to(ref)): _sha256(p) for p in required}
    source_hashes["partner_metadata"] = _sha256(_resolve(config["paths"]["partner_metadata"]))
    spec_path = root / "frozen/specification.json"
    if source and spec_path.is_file():
        existing = json.loads(spec_path.read_text())
        if (
            existing.get("configuration_sha256") != _sha256(config_path)
            or json.loads((root / "frozen/source_hashes.json").read_text()) != source_hashes
        ):
            raise RuntimeError("Same-build sensitivity inputs changed after protocol freeze")
        return spec_path
    categories = list(config["authoritative"]["categories"])
    partner = pd.read_csv(_resolve(config["paths"]["partner_metadata"]), usecols=["event_id", "partner_speech_act"])
    if len(partner) != 12017 or partner.event_id.duplicated().any() or set(partner.partner_speech_act) != set(categories):
        raise RuntimeError("Partner metadata cardinality/categories mismatch")
    eligibility = _eligibility(config)
    audit_rows = []
    for q in eligibility.itertuples(index=False):
        rows = _rows(config, q.subject_id, q.target)
        train = rows.run.ne(q.run)
        test = ~train
        available = set(rows.loc[train, "partner_speech_act"])
        supported = rows.loc[test, "partner_speech_act"].isin(available)
        labels = rows.loc[test].loc[supported, "label"]
        audit_rows.append({
            "subject_id": q.subject_id, "target": q.target, "run": int(q.run),
            "original_scorable": bool(q.scorable_auc), "training_events": int(train.sum()), "test_events": int(test.sum()),
            **{f"training_{level}": int(((rows.partner_speech_act == level) & train).sum()) for level in categories},
            "unsupported_test_events": int((~supported).sum()),
            "unsupported_categories": "|".join(sorted(set(rows.loc[test].loc[~supported, "partner_speech_act"]))),
            "matched_test_events": int(supported.sum()), "matched_scorable": labels.nunique() == 2,
        })
    audit = pd.DataFrame(audit_rows)
    _atomic_csv(root / "frozen" / "fold_category_support.csv", audit)
    if int(audit.unsupported_test_events.sum()) != 0:
        raise RuntimeError("Unexpected support change; matched-reference implementation is required")
    _atomic_json(root / "frozen" / "source_hashes.json", source_hashes)
    _atomic_json(root / "frozen" / "recovery_input_mapping.json", {
        "reference_output_read_only": str(ref), "partner_metadata_read_only": str(_resolve(config["paths"]["partner_metadata"])),
        "reference_preprocessing_pattern": str(ref / "checkpoints/preprocessing/folds/{subject}/outer-run-{run:02d}.npz"),
        "reference_observed_pattern": str(ref / "checkpoints/observed/{subject}/{target}/outer-run-{run:02d}.npz"),
        "copied_large_arrays": False,
    })
    spec = {
        "algorithm": ALGORITHM, "created_at": datetime.now(UTC).isoformat(), "configuration": str(config_path),
        "reference_commit": config["authoritative"]["reference_commit"], "partner_metadata_commit": config["authoritative"]["partner_metadata_commit"],
        "participants": len(_subjects(config)), "participant_runs": 243, "parent_events": 12017,
        "scorable_folds": int(eligibility.scorable_auc.sum()), "categories": categories,
        "support_result": {"unsupported_test_events": 0, "changed_folds": 0},
        "reference_reused_without_refit": True, "fresh_sensitivity_null_resamples": 500,
        "no_100ms_threshold": True, "software": _software(),
    }
    if source:
        spec["configuration_sha256"] = _sha256(config_path)
    _atomic_json(root / "frozen" / "specification.json", spec)
    _atomic_json(root / "RUN_STATE.json", {"status": "frozen", "completed_observed_folds": 0, "planned_observed_folds": int(eligibility.scorable_auc.sum()), "completed_null_resamples": 0})
    return root / "frozen" / "specification.json"


def _fold_arrays(config: Mapping[str, Any], subject: str, target: str, outer_run: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = _rows(config, subject, target)
    pre = _load_npz(_source_preproc(config, subject, outer_run))
    lookup = {e: i for i, e in enumerate(pre["event_ids"].astype(str))}
    indices = np.asarray([lookup[e] for e in rows.event_id.astype(str)], int)
    x = pre["adjusted_epochs"][indices].astype(np.float64)
    test = rows.run.to_numpy(int) == int(outer_run)
    y = rows.label.to_numpy(np.int8)
    cats = rows.partner_speech_act.astype(str).to_numpy()
    return rows, x[~test], y[~test], cats[~test], x[test], y[test], cats[test]


def _observed_fold(config_path: Path, config: Mapping[str, Any], subject: str, target: str, outer_run: int) -> Path:
    root = _root(config)
    path = _observed_path(root, subject, target, outer_run)
    levels = list(config["authoritative"]["categories"])
    solver = config.get("_solver_policy")
    signature = _json_hash({"algorithm": ALGORITHM, "observed_checkpoint_precision": "float64_category_parameters_v1", "config": _sha256(config_path), "preprocessing": _sha256(_source_preproc(config, subject, outer_run)), "reference_observed": _sha256(_source_observed(config, subject, target, outer_run)), "partner": config["authoritative"]["partner_metadata_sha256"], **reference.solver_identity(solver)})
    if path.is_file():
        try:
            if str(_load_npz(path)["signature"]) == signature:
                return path
        except Exception:
            pass
        if solver:
            raise ValueError(f"Deterministic sensitivity checkpoint identity or content differs at {path}")
    rows, train_x, train_y, train_cat, test_x, test_y, test_cat = _fold_arrays(config, subject, target, outer_run)
    overall, deviations = fit_partner_act_adjustment(train_x, train_cat, levels)
    adjusted_train = apply_partner_act_adjustment(train_x, train_cat, levels, deviations)
    adjusted_test = apply_partner_act_adjustment(test_x, test_cat, levels, deviations)
    decoded = reference._decode(adjusted_train, train_y, adjusted_test, test_y, save_details=True, solver=solver)
    test_mask = rows.run.eq(outer_run)
    _atomic_npz(path, signature=np.asarray(signature), subject=np.asarray(subject), target=np.asarray(target), outer_run=np.asarray(outer_run),
        train_event_ids=rows.loc[~test_mask, "event_id"].astype(str).to_numpy(dtype="U"), train_labels=train_y,
        test_event_ids=rows.loc[test_mask, "event_id"].astype(str).to_numpy(dtype="U"), test_labels=test_y,
        train_categories=train_cat.astype("U"), test_categories=test_cat.astype("U"), category_levels=np.asarray(levels, dtype="U"),
        training_overall_mean=overall.astype(np.float64), category_deviations=deviations.astype(np.float64),
        reference_observed_path=np.asarray(str(_source_observed(config, subject, target, outer_run))), **decoded)
    return path


def _compile_observed(config: Mapping[str, Any]) -> Path:
    root, ref = _root(config), _ref(config)
    eligibility = _eligibility(config)
    ref_obs = _load_npz(ref / "observed" / "observed_matrices.npz")
    arrays: dict[str, Any] = {"subjects": ref_obs["subjects"], "times": ref_obs["times"]}
    table = []
    for target in TARGETS:
        sensitivity = []
        for subject in _subjects(config):
            runs = eligibility.query("subject_id == @subject and target == @target and scorable_auc").run.astype(int).tolist()
            mats = [_load_npz(_observed_path(root, subject, target, run))["scores"].astype(float) for run in runs]
            pmat = np.mean(mats, axis=0)
            sensitivity.append(pmat)
        sensitivity = np.stack(sensitivity)
        reference_participant = ref_obs[f"{target}_participant_auc"].astype(float)
        difference = sensitivity - reference_participant
        arrays[f"{target}_reference_participant_auc"] = reference_participant.astype(np.float32)
        arrays[f"{target}_sensitivity_participant_auc"] = sensitivity.astype(np.float32)
        arrays[f"{target}_difference_participant_auc"] = difference.astype(np.float32)
        for version, value in (("reference", reference_participant), ("partner_act_adjusted", sensitivity), ("paired_change", difference)):
            arrays[f"{target}_{version}_group_auc"] = value.mean(axis=0).astype(np.float32)
            table.append({"target": target, "version": version, "participants": len(value), "valid_runs": int(eligibility.query("target == @target and scorable_auc").shape[0]), "mean_diagonal_auc": float(np.diag(value.mean(axis=0)).mean()), "mean_full_matrix_auc": float(value.mean())})
    out = root / "observed" / "observed_matrices.npz"
    _atomic_npz(out, **arrays)
    _atomic_csv(root / "tables" / "observed_summaries.csv", pd.DataFrame(table))
    return out


def observed(config_path: Path, config: Mapping[str, Any], subject_only: str | None = None, target_only: str | None = None) -> Path:
    root = _root(config)
    if not (root / "frozen" / "specification.json").is_file():
        freeze(config_path, config)
    eligibility = _eligibility(config)
    subjects = [subject_only] if subject_only else _subjects(config)
    targets = [target_only] if target_only else list(TARGETS)
    for subject in subjects:
        for target in targets:
            for run in eligibility.query("subject_id == @subject and target == @target and scorable_auc").run.astype(int):
                _observed_fold(config_path, config, subject, target, int(run))
                print(json.dumps({"observed": f"{subject}/{target}/run-{run}"}), flush=True)
    done = len(list((root / "checkpoints" / "observed").glob("sub-*/*/outer-run-*.npz")))
    planned = int(eligibility.scorable_auc.sum())
    _atomic_json(root / "RUN_STATE.json", {"status": "observed_complete" if done == planned else "observed_running", "completed_observed_folds": done, "planned_observed_folds": planned, "completed_null_resamples": 0})
    return _compile_observed(config) if done == planned else root / "RUN_STATE.json"


def _shifted_labels(config: Mapping[str, Any], subject: str, target: str, start: int, stop: int, rows: pd.DataFrame) -> np.ndarray:
    ref = _ref(config)
    schedule_rows = pd.read_csv(ref / "frozen" / "null_schedule_rows.csv")
    schedule = _load_npz(ref / "frozen" / "null_schedule.npz")
    out = np.empty((stop - start, len(rows)), np.int8)
    event_lookup = {e: i for i, e in enumerate(rows.event_id.astype(str))}
    selected = schedule_rows.query("subject_id == @subject and target == @target")
    for local, resample in enumerate(range(start, stop)):
        labels = rows.label.to_numpy(np.int8).copy()
        for idx, record in selected.iterrows():
            indices = np.asarray([event_lookup[e] for e in str(record.ordered_event_ids).split("|")], int)
            labels[indices] = np.roll(labels[indices], int(schedule["offsets"][resample, idx]))
        out[local] = labels
    return out


def _participant_null(config_path: Path, config: Mapping[str, Any], subject: str, target: str, start: int, stop: int) -> Path:
    root = _root(config)
    path = _null_path(root, subject, target, start, stop)
    solver = config.get("_solver_policy")
    signature = _json_hash({"algorithm": ALGORITHM, "freeze": _sha256(root / "frozen" / "specification.json"), "schedule": _sha256(_ref(config) / "frozen" / "null_schedule.npz"), "subject": subject, "target": target, "start": start, "stop": stop, **reference.solver_identity(solver)})
    if path.is_file():
        try:
            if str(_load_npz(path)["signature"]) == signature:
                return path
        except Exception:
            pass
        if solver:
            raise ValueError(f"Deterministic sensitivity null checkpoint identity or content differs at {path}")
    rows = _rows(config, subject, target)
    label_batch = _shifted_labels(config, subject, target, start, stop, rows)
    runs = _eligibility(config).query("subject_id == @subject and target == @target and scorable_auc").run.astype(int).tolist()
    levels = list(config["authoritative"]["categories"])
    sums = np.zeros((stop - start, N_TIMES, N_TIMES), np.float64)
    started = time.perf_counter()
    diagnostics = reference.empty_diagnostics((len(runs), stop - start, N_TIMES), solver)
    for run_index, run in enumerate(runs):
        _, train_x, _, train_cat, test_x, _, test_cat = _fold_arrays(config, subject, target, run)
        _, deviations = fit_partner_act_adjustment(train_x, train_cat, levels)
        train_x = apply_partner_act_adjustment(train_x, train_cat, levels, deviations)
        test_x = apply_partner_act_adjustment(test_x, test_cat, levels, deviations)
        test = rows.run.to_numpy(int) == run
        for local in range(stop - start):
            result = reference._decode(train_x, label_batch[local, ~test], test_x, label_batch[local, test], save_details=False, solver=solver)
            sums[local] += result["scores"]
            for name in diagnostics:
                diagnostics[name][run_index, local] = result[name]
    _atomic_npz(path, signature=np.asarray(signature), subject=np.asarray(subject), target=np.asarray(target), resample_indices=np.arange(start, stop, dtype=np.int16), participant_auc=(sums / len(runs)).astype(np.float32), valid_runs=np.asarray(runs, np.int16), elapsed_seconds=np.asarray(time.perf_counter() - started), **diagnostics)
    return path


def _group_null(config: Mapping[str, Any], start: int, stop: int) -> Path:
    root = _root(config)
    groups = {}
    for target in TARGETS:
        groups[target] = np.mean([_load_npz(_null_path(root, s, target, start, stop))["participant_auc"].astype(float) for s in _subjects(config)], axis=0)
    maxima = np.maximum(np.max(groups["duration"] - .5, axis=(1, 2)), np.max(groups["latency"] - .5, axis=(1, 2)))
    path = root / "null" / "group_batches" / f"resamples-{start:03d}-{stop - 1:03d}.npz"
    _atomic_npz(path, resample_indices=np.arange(start, stop, dtype=np.int16), duration_group_auc=groups["duration"].astype(np.float32), latency_group_auc=groups["latency"].astype(np.float32), joint_maximum_above_chance=maxima)
    return path


def _compile_inference(config: Mapping[str, Any]) -> Path:
    root = _root(config)
    maximum, batch = int(config["null"]["maximum_resamples"]), int(config["null"]["batch_size"])
    maxima = np.concatenate([_load_npz(root / "null" / "group_batches" / f"resamples-{s:03d}-{min(s+batch,maximum)-1:03d}.npz")["joint_maximum_above_chance"].astype(float) for s in range(0, maximum, batch)])
    observed = _load_npz(root / "observed" / "observed_matrices.npz")
    payload: dict[str, Any] = {"times": observed["times"], "null_joint_maximum_above_chance": maxima}
    rows = []
    for target in TARGETS:
        auc = observed[f"{target}_partner_act_adjusted_group_auc"].astype(float)
        statistic = auc - .5
        p = (1 + np.sum(maxima[:, None, None] >= statistic[None], axis=0)) / (len(maxima) + 1)
        sig = p < .05
        payload.update({f"{target}_group_auc": auc.astype(np.float32), f"{target}_statistic_above_chance": statistic.astype(np.float32), f"{target}_corrected_p": p.astype(np.float32), f"{target}_significant": sig})
        coords = np.argwhere(sig)
        rows.append({"target": target, "participants": len(observed["subjects"]), "valid_runs": int(_eligibility(config).query("target == @target and scorable_auc").shape[0]), "mean_diagonal_auc": float(np.diag(auc).mean()), "mean_full_matrix_auc": float(auc.mean()), "minimum_corrected_p": float(p.min()), "significant_cells": int(sig.sum()), "significant_train_time_min_s": float(observed["times"][coords[:,0]].min()) if len(coords) else np.nan, "significant_train_time_max_s": float(observed["times"][coords[:,0]].max()) if len(coords) else np.nan, "significant_test_time_min_s": float(observed["times"][coords[:,1]].min()) if len(coords) else np.nan, "significant_test_time_max_s": float(observed["times"][coords[:,1]].max()) if len(coords) else np.nan})
    path = root / "inference" / "joint_max_inference.npz"
    _atomic_npz(path, **payload)
    _atomic_npz(root / "null" / "null_maxima.npz", maxima=maxima)
    _atomic_csv(root / "tables" / "omnibus_results.csv", pd.DataFrame(rows))
    return path


def _null_worker_limit(config: Mapping[str, Any]) -> int:
    configured = int(config["resources"]["workers"])
    workers = min(configured, int(os.environ.get("TURNTAKING_PARTNER_ACT_WORKERS", configured)))
    if workers < 1:
        raise ValueError("The partner-act null needs at least one worker")
    return workers


def _null_batch_checkpoints(
    config_path: Path,
    config: Mapping[str, Any],
    jobs: Sequence[tuple[str, str]],
    start: int,
    stop: int,
    executor: ProcessPoolExecutor | None,
) -> Iterator[Path]:
    fit = partial(_participant_null, config_path, config, start=start, stop=stop)
    if executor is None:
        for subject, target in jobs:
            yield fit(subject, target)
        return

    futures = [executor.submit(fit, subject, target) for subject, target in jobs]
    try:
        for future in as_completed(futures):
            yield future.result()
    finally:
        for future in futures:
            future.cancel()


def null(config_path: Path, config: Mapping[str, Any], subject_only: str | None = None, target_only: str | None = None, batch_start: int | None = None) -> Path:
    root = _root(config)
    if not (root / "observed" / "observed_matrices.npz").is_file():
        observed(config_path, config)
    maximum, batch = int(config["null"]["maximum_resamples"]), int(config["null"]["batch_size"])
    starts = [batch_start] if batch_start is not None else list(range(0, maximum, batch))
    if any(start < 0 or start >= maximum or start % batch for start in starts):
        raise ValueError("Invalid batch start")
    subjects = _subjects(config)
    jobs = list(product([subject_only] if subject_only else subjects, [target_only] if target_only else TARGETS))
    workers = 1 if subject_only or target_only else min(len(jobs), _null_worker_limit(config))
    # Keep one writer per participant, target and batch. Only the parent aggregates.
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) if workers > 1 else nullcontext()
    with pool as executor:
        for start in starts:
            stop = min(start + batch, maximum)
            for path in _null_batch_checkpoints(config_path, config, jobs, start, stop, executor):
                print(json.dumps({"null": f"{path.parent.parent.name}/{path.parent.name}/{start}-{stop-1}"}), flush=True)
            if all(_null_path(root, s, t, start, stop).is_file() for s in subjects for t in TARGETS):
                _group_null(config, start, stop)
    group_files = list((root / "null" / "group_batches").glob("resamples-*.npz"))
    completed = sum(len(_load_npz(p)["resample_indices"]) for p in group_files)
    _atomic_json(root / "RUN_STATE.json", {"status": "null_complete" if completed == maximum else "null_running", "completed_observed_folds": int(_eligibility(config).scorable_auc.sum()), "completed_null_resamples": completed, "planned_null_resamples": maximum})
    return _compile_inference(config) if completed == maximum else root / "RUN_STATE.json"


def _bootstrap(config: Mapping[str, Any]) -> Path:
    root = _root(config)
    obs = _load_npz(root / "observed" / "observed_matrices.npz")
    metadata = pd.read_csv(_ref(config) / "frozen" / "matched_event_metadata.csv", usecols=["subject_id", "dyad_id"]).drop_duplicates()
    subjects = obs["subjects"].astype(str).tolist()
    subject_index = {s:i for i,s in enumerate(subjects)}
    clusters = [[subject_index[s] for s in group.subject_id if s in subject_index] for _, group in metadata.groupby("dyad_id", sort=True)]
    clusters = [c for c in clusters if c]
    rng = np.random.default_rng(int(config["bootstrap"]["seed"]))
    schedule = rng.integers(0, len(clusters), size=(int(config["bootstrap"]["resamples"]), len(clusters)), dtype=np.int16)
    payload: dict[str, Any] = {"dyad_schedule": schedule, "subjects": np.asarray(subjects, dtype="U")}
    table=[]
    for target in TARGETS:
        diff = obs[f"{target}_difference_participant_auc"].astype(float)
        diag = np.diagonal(diff, axis1=1, axis2=2).mean(axis=1)
        full = diff.mean(axis=(1,2))
        for name, values in (("mean_diagonal_auc_change", diag), ("mean_full_matrix_auc_change", full)):
            boot=np.empty(len(schedule))
            for i, draws in enumerate(schedule):
                indices=np.concatenate([np.asarray(clusters[j],int) for j in draws])
                boot[i]=values[indices].mean()
            payload[f"{target}_{name}"]=boot.astype(np.float32)
            low, high=np.quantile(boot,[.025,.975])
            table.append({"target":target,"estimand":name,"estimate":float(values.mean()),"ci_2.5":float(low),"ci_97.5":float(high),"resamples":len(boot),"clusters":len(clusters),"participants":len(values)})
    path=root/"bootstrap"/"paired_change_dyad_bootstrap.npz"
    _atomic_npz(path,**payload)
    _atomic_csv(root/"tables"/"paired_change_bootstrap.csv",pd.DataFrame(table))
    return path


def benchmark(config_path: Path, config: Mapping[str, Any]) -> Path:
    root=_root(config)
    if not (root/"frozen/specification.json").is_file(): freeze(config_path,config)
    subject=str(config["resources"]["benchmark_subject"]); run=int(config["resources"]["benchmark_outer_run"])
    started=time.perf_counter(); _observed_fold(config_path,config,subject,"duration",run); observed_seconds=time.perf_counter()-started
    rows=_rows(config,subject,"duration"); labels=_shifted_labels(config,subject,"duration",0,int(config["resources"]["benchmark_null_resamples"]),rows)
    _,train_x,_,train_cat,test_x,_,test_cat=_fold_arrays(config,subject,"duration",run)
    _,dev=fit_partner_act_adjustment(train_x,train_cat,list(config["authoritative"]["categories"])); train_x=apply_partner_act_adjustment(train_x,train_cat,list(config["authoritative"]["categories"]),dev); test_x=apply_partner_act_adjustment(test_x,test_cat,list(config["authoritative"]["categories"]),dev)
    test=rows.run.to_numpy(int)==run; started=time.perf_counter()
    for lab in labels:
        reference._decode(train_x, lab[~test], test_x, lab[test], save_details=False, solver=config.get("_solver_policy"))
    null_seconds=time.perf_counter()-started; per=null_seconds/len(labels); folds=int(_eligibility(config).scorable_auc.sum()); maximum=int(config["null"]["maximum_resamples"])
    result={"subject":subject,"outer_run":run,"observed_fold_seconds":observed_seconds,"null_seconds":null_seconds,"estimated_seconds_per_classifier_fold":per,"planned_observed_folds":folds,"planned_null_classifier_folds":folds*maximum,"projected_null_single_worker_hours":per*folds*maximum/3600,"projected_null_configured_workers_hours":per*folds*maximum/3600/int(config["resources"]["workers"]),"free_disk_gib":shutil.disk_usage(root).free/1024**3,"peak_rss_raw":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"measured_at":datetime.now(UTC).isoformat()}
    _atomic_json(root/"benchmark/benchmark.json",result); return root/"benchmark/benchmark.json"


def smoke(config_path: Path, config: Mapping[str, Any]) -> Path:
    root=_root(config)
    freeze(config_path,config)
    rng=np.random.default_rng(1); x=rng.normal(size=(45,N_CHANNELS,N_TIMES)); cats=np.repeat(np.asarray(config["authoritative"]["categories"]),9)
    overall,dev=fit_partner_act_adjustment(x,cats,list(config["authoritative"]["categories"])); adj=apply_partner_act_adjustment(x,cats,list(config["authoritative"]["categories"]),dev)
    direct=np.empty_like(adj)
    for c in range(N_CHANNELS):
        design=np.column_stack([np.ones(len(cats))]+[(cats==level).astype(float) for level in list(config["authoritative"]["categories"])[1:]])
        for t in range(N_TIMES):
            fitted=design@np.linalg.lstsq(design,x[:,c,t],rcond=None)[0]
            direct[:,c,t]=x[:,c,t]-fitted+overall[c,t]
    error=float(np.max(np.abs(adj-direct)))
    checks={"saturated_ols_parity_error":error,"category_adjusted_training_means_equal":float(max(np.max(np.abs(adj[cats==level].mean(0)-overall)) for level in config["authoritative"]["categories"])),"all_folds_have_test_support":int(pd.read_csv(root/"frozen/fold_category_support.csv").unsupported_test_events.sum())==0,"passed":error<float(config["verification"]["transform_atol"])}
    _atomic_json(root/"SMOKE_TEST.json",checks)
    if not checks["passed"]: raise RuntimeError(checks)
    return root/"SMOKE_TEST.json"


def _plot(config: Mapping[str, Any]) -> list[Path]:
    root=_root(config); obs=_load_npz(root/"observed/observed_matrices.npz"); sensinf=_load_npz(root/"inference/joint_max_inference.npz"); refinf=_load_npz(_ref(config)/"inference/joint_max_inference.npz"); times=obs["times"].astype(float)*1000
    figures=[]
    plot_payload: dict[str, Any] = {"times": obs["times"]}
    for target in TARGETS:
        mats=[obs[f"{target}_reference_group_auc"].astype(float),obs[f"{target}_partner_act_adjusted_group_auc"].astype(float),obs[f"{target}_paired_change_group_auc"].astype(float)]
        parts=[obs[f"{target}_reference_participant_auc"].astype(float),obs[f"{target}_sensitivity_participant_auc"].astype(float),obs[f"{target}_difference_participant_auc"].astype(float)]
        plot_payload[f"{target}_reference_group_auc"] = mats[0].astype(np.float32)
        plot_payload[f"{target}_sensitivity_group_auc"] = mats[1].astype(np.float32)
        plot_payload[f"{target}_difference_group_auc"] = mats[2].astype(np.float32)
        plot_payload[f"{target}_reference_significant"] = refinf[f"{target}_significant"].astype(bool)
        plot_payload[f"{target}_sensitivity_significant"] = sensinf[f"{target}_significant"].astype(bool)
        lim=max(.04,max(float(np.max(np.abs(m-.5))) for m in mats[:2])); lim=math.ceil(lim*100)/100; dlim=max(.005,float(np.max(np.abs(mats[2])))); dlim=math.ceil(dlim*1000)/1000
        fig,axes=plt.subplots(2,3,figsize=(10.8,5.2),gridspec_kw={"height_ratios":[1,4],"wspace":.30,"hspace":.08})
        titles=["Reference","Partner-act adjusted","Adjusted − reference"]
        base_colour = DURATION_COLOR_1 if target == "duration" else LATENCY_COLOR_1
        # Preserve the pre-review diagonal display range for direct visual
        # comparability; participant uncertainty remains pointwise and may not
        # determine the axis limits.
        common_ymax=.65
        matrix_images=[]
        for j,(m,p,title) in enumerate(zip(mats,parts,titles)):
            # The pre-review component expects subjects x CV-splits x train x test.
            # Difference values are represented as 0.5 + delta so its exact
            # chance-centred rendering can be reused; tick labels are restored
            # to delta units immediately afterwards.
            legacy_scores=(p if j < 2 else .5+p)[:,None,:,:]
            ymin,ymax=(.45,common_ymax) if j < 2 else (.5-max(.01,dlim),.5+max(.01,dlim))
            _legacy_plot_diagonal(obs["times"],legacy_scores,axes[0,j],title=title,y_axis=(j==0),color=(base_colour if j<2 else "#555555"),ymin=ymin,ymax=ymax)
            axes[0,j].tick_params(axis="x",which="both",labelbottom=False)
            mask=(refinf if j==0 else sensinf)[f"{target}_significant"].astype(bool) if j<2 else np.zeros((N_TIMES,N_TIMES),bool)
            clusters=[np.argwhere(mask)] if mask.any() else []
            p_values=np.asarray([0.0]) if mask.any() else np.asarray([],float)
            im=_legacy_plot_generalization(obs["times"],legacy_scores,clusters,p_values,axes[1,j],.05,y_axis=(j==0),lim=(lim if j<2 else dlim))
            matrix_images.append(im)
            axes[1,j].set_xlabel("Testing time (ms)")
            if j==0:
                axes[1,j].set_ylabel("Training time (ms)")
                axes[0,j].set_ylabel("AUC")
            if j==2:
                delta_formatter=FuncFormatter(lambda value, _position: f"{value-.5:.3f}")
                # The matrix colour scale covers mean differences. The diagonal
                # also displays the full pointwise interval.
                interval_extent = np.max(np.abs(axes[0,j].dataLim.intervaly - .5))
                diagonal_limit = math.ceil(1000 * max(.01, dlim, 1.05 * interval_extent)) / 1000
                axes[0,j].set_ylim(.5 - diagonal_limit, .5 + diagonal_limit)
                axes[0,j].set_yticks([.5 - diagonal_limit, .5, .5 + diagonal_limit])
                axes[0,j].yaxis.set_major_formatter(delta_formatter)
                axes[0,j].yaxis.tick_right()
                axes[0,j].yaxis.set_label_position("right")
                axes[0,j].set_ylabel("Δ AUC")
        fig.suptitle(f"{target.capitalize()} decoding: partner speech-act sensitivity")
        fig.subplots_adjust(left=.08,right=.92,bottom=.12,top=.88)
        fig.colorbar(matrix_images[1],ax=axes[1,:2],fraction=.025,pad=.02,label="AUC")
        difference_bar=fig.colorbar(matrix_images[2],ax=axes[1,2],fraction=.05,pad=.02,label="Δ AUC")
        difference_bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value-.5:.3f}"))
        for suffix,kwargs in (("svg",{}),("pdf",{}),("png",{"dpi":300})):
            path=root/"figures"/f"{target}_partner_act_sensitivity_temporal_generalisation.{suffix}"; path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path,bbox_inches="tight",**kwargs); figures.append(path)
        plt.close(fig)
    _atomic_npz(root/"figures"/"plotted_data.npz", **plot_payload)
    return figures


def _verify(config_path: Path, config: Mapping[str, Any], *, checkpoint_restart=None) -> dict[str, Any]:
    root=_root(config); obs=_load_npz(root/"observed/observed_matrices.npz"); inf=_load_npz(root/"inference/joint_max_inference.npz"); eligibility=_eligibility(config)
    max_auc=max_agg=0.; alignment=True; support=True
    decisions_exact = True
    category_parameters_exact = True
    for target in TARGETS:
        participants=[]
        for subject in _subjects(config):
            mats=[]
            for run in eligibility.query("subject_id == @subject and target == @target and scorable_auc").run.astype(int):
                z = _load_npz(_observed_path(root, subject, target, run))
                rows, train_x, train_y, train_cat, test_x, test_y, test_cat = _fold_arrays(config, subject, target, run)
                levels = z["category_levels"].astype(str).tolist()
                adjusted = apply_partner_act_adjustment(test_x, test_cat, levels, z["category_deviations"].astype(float))
                decisions = np.empty_like(z["decisions"], dtype=float)
                test_mask = rows.run.eq(run)
                alignment &= (
                    np.array_equal(z["train_event_ids"], rows.loc[~test_mask, "event_id"].to_numpy(dtype="U"))
                    and np.array_equal(z["test_event_ids"], rows.loc[test_mask, "event_id"].to_numpy(dtype="U"))
                    and np.array_equal(z["train_labels"], train_y)
                    and np.array_equal(z["train_categories"], train_cat)
                    and levels == list(config["authoritative"]["categories"])
                )
                grand_mean = train_x.mean(axis=0)
                expected_deviations = np.full((len(levels), *grand_mean.shape), np.nan)
                for level_index, level in enumerate(levels):
                    selected = train_cat == level
                    if selected.any():
                        expected_deviations[level_index] = train_x[selected].mean(axis=0) - grand_mean
                category_parameters_exact &= np.array_equal(grand_mean, z["training_overall_mean"])
                category_parameters_exact &= np.array_equal(expected_deviations, z["category_deviations"], equal_nan=True)
                for tt in range(N_TIMES): decisions[:,tt]=np.einsum("ect,c->et",(adjusted-z["scaler_mean"][tt][None,:,None])/z["scaler_scale"][tt][None,:,None],z["coefficients"][tt])+z["intercepts"][tt]
                reconstructed=np.stack([reference._auc_from_decisions(test_y,decisions[:,tt]) for tt in range(N_TIMES)])
                decisions_exact &= np.array_equal(decisions.astype(np.float32), z["decisions"])
                used = {str(v) for v in np.concatenate([z["train_categories"].astype(str), z["test_categories"].astype(str)])}
                used_indices = [levels.index(level) for level in used]
                max_auc=max(max_auc,float(np.max(np.abs(reconstructed-z["scores"])))); alignment &= np.array_equal(z["test_labels"],test_y) and np.array_equal(z["test_categories"].astype(str),test_cat); support &= np.isfinite(z["category_deviations"][used_indices]).all(); mats.append(reconstructed)
            participants.append(np.mean(mats,axis=0))
        participants=np.stack(participants); max_agg=max(max_agg,float(np.max(np.abs(participants-obs[f"{target}_sensitivity_participant_auc"]))),float(np.max(np.abs(participants.mean(0)-obs[f"{target}_partner_act_adjusted_group_auc"]))))
    maxima=inf["null_joint_maximum_above_chance"].astype(float); max_p=0.; max_null_group=0.; max_null_maximum=0.; reconstructed_maxima=[]
    maximum=int(config["null"]["maximum_resamples"]); batch=int(config["null"]["batch_size"])
    for start in range(0,maximum,batch):
        stop=min(start+batch,maximum)
        group=_load_npz(root/"null"/"group_batches"/f"resamples-{start:03d}-{stop-1:03d}.npz")
        reconstructed={}
        for target in TARGETS:
            reconstructed[target]=np.mean([_load_npz(_null_path(root,subject,target,start,stop))["participant_auc"].astype(float) for subject in _subjects(config)],axis=0)
            max_null_group=max(max_null_group,float(np.max(np.abs(reconstructed[target]-group[f"{target}_group_auc"]))))
        batch_max=np.maximum(np.max(reconstructed["duration"]-.5,axis=(1,2)),np.max(reconstructed["latency"]-.5,axis=(1,2)))
        max_null_maximum=max(max_null_maximum,float(np.max(np.abs(batch_max-group["joint_maximum_above_chance"]))))
        reconstructed_maxima.append(batch_max)
    max_null_maximum=max(max_null_maximum,float(np.max(np.abs(np.concatenate(reconstructed_maxima)-maxima))))
    for target in TARGETS:
        stat=obs[f"{target}_partner_act_adjusted_group_auc"].astype(float)-.5; p=(1+np.sum(maxima[:,None,None]>=stat[None],axis=0))/(len(maxima)+1); max_p=max(max_p,float(np.max(np.abs(p-inf[f"{target}_corrected_p"]))))
    example_subject=_subjects(config)[0]; example_target="duration"; example_run=int(eligibility.query("subject_id == @example_subject and target == @example_target and scorable_auc").run.iloc[0])
    observed_file = _observed_path(root, example_subject, example_target, example_run)
    null_file = _null_path(root, example_subject, example_target, 0, batch)
    observed_before, null_before = _sha256(observed_file), _sha256(null_file)
    if checkpoint_restart is None:
        _observed_fold(config_path, config, example_subject, example_target, example_run)
        _participant_null(config_path, config, example_subject, example_target, 0, batch)
    else:
        checkpoint_restart(observed_file)
        checkpoint_restart(null_file)
    observed_after, null_after = _sha256(observed_file), _sha256(null_file)
    plotted=_load_npz(root/"figures/plotted_data.npz"); plot_data_exact=True
    for target in TARGETS:
        plot_data_exact &= np.array_equal(plotted[f"{target}_reference_group_auc"],obs[f"{target}_reference_group_auc"])
        plot_data_exact &= np.array_equal(plotted[f"{target}_sensitivity_group_auc"],obs[f"{target}_partner_act_adjusted_group_auc"])
        plot_data_exact &= np.array_equal(plotted[f"{target}_difference_group_auc"],obs[f"{target}_paired_change_group_auc"])
        plot_data_exact &= np.array_equal(plotted[f"{target}_sensitivity_significant"],inf[f"{target}_significant"])
    checks={"event_label_category_alignment":bool(alignment),"all_test_categories_supported_by_training":bool(support),"unsupported_test_events":int(pd.read_csv(root/"frozen/fold_category_support.csv").unsupported_test_events.sum()),"maximum_auc_reconstruction_error":max_auc,"maximum_participant_or_group_aggregation_error":max_agg,"maximum_null_group_aggregation_error":max_null_group,"maximum_null_maximum_reconstruction_error":max_null_maximum,"maximum_corrected_p_reconstruction_error":max_p,"null_resamples":len(maxima),"plot_data_exact":bool(plot_data_exact),"observed_checkpoint_byte_stable_restart":observed_before==observed_after,"null_checkpoint_byte_stable_restart":null_before==null_after,"reference_observed_hash_unchanged":_sha256(_ref(config)/"observed/observed_matrices.npz")==json.loads((root/"frozen/source_hashes.json").read_text())["observed/observed_matrices.npz"],"null_schedule_hash_unchanged":_sha256(_ref(config)/"frozen/null_schedule.npz")==json.loads((root/"frozen/source_hashes.json").read_text())["frozen/null_schedule.npz"]}
    checks["decisions_match_saved_float32"] = bool(decisions_exact)
    checks["training_category_parameters_exact"] = bool(category_parameters_exact)
    checks["passed"]=bool(alignment and support and decisions_exact and category_parameters_exact and checks["unsupported_test_events"]==0 and max_auc<=float(config["verification"]["auc_atol"]) and max_agg<=float(config["verification"]["aggregation_atol"]) and max_null_group<=float(config["verification"]["aggregation_atol"]) and max_null_maximum<=1e-12 and max_p<=1e-7 and len(maxima)==maximum and plot_data_exact and observed_before==observed_after and null_before==null_after and checks["reference_observed_hash_unchanged"] and checks["null_schedule_hash_unchanged"])
    return checks


def report(config_path: Path, config: Mapping[str, Any]) -> Path:
    root=_root(config)
    if not (root/"inference/joint_max_inference.npz").is_file(): null(config_path,config)
    _bootstrap(config); figures=_plot(config); verification=_verify(config_path,config)
    if solver := config.get("_solver_policy"):
        eligibility = _eligibility(config).query("scorable_auc")
        n_batches = len(range(0, int(config["null"]["maximum_resamples"]), int(config["null"]["batch_size"])))
        verification["deterministic_svm"] = reference.verify_new_fits(
            root, solver, N_TIMES, len(eligibility), eligibility.groupby(["subject_id", "target"]).ngroups * n_batches
        )
    _atomic_json(root/"VERIFICATION.json",verification)
    if not verification["passed"]: raise RuntimeError("Verification failed")
    observed=pd.read_csv(root/"tables/observed_summaries.csv"); results=pd.read_csv(root/"tables/omnibus_results.csv"); boot=pd.read_csv(root/"tables/paired_change_bootstrap.csv")
    rows=[]
    for target in TARGETS:
        r=observed.query("target == @target and version == 'reference'").iloc[0]; s=observed.query("target == @target and version == 'partner_act_adjusted'").iloc[0]; o=results.query("target == @target").iloc[0]; bd=boot.query("target == @target and estimand == 'mean_diagonal_auc_change'").iloc[0]; bf=boot.query("target == @target and estimand == 'mean_full_matrix_auc_change'").iloc[0]
        rows.append({"target":target,"reference_diagonal_auc":r.mean_diagonal_auc,"adjusted_diagonal_auc":s.mean_diagonal_auc,"diagonal_change":bd.estimate,"diagonal_change_ci":f"[{bd['ci_2.5']:.4f}, {bd['ci_97.5']:.4f}]","reference_full_auc":r.mean_full_matrix_auc,"adjusted_full_auc":s.mean_full_matrix_auc,"full_change":bf.estimate,"full_change_ci":f"[{bf['ci_2.5']:.4f}, {bf['ci_97.5']:.4f}]","adjusted_min_corrected_p":o.minimum_corrected_p,"adjusted_significant_cells":int(o.significant_cells)})
    comparison=pd.DataFrame(rows); _atomic_csv(root/"tables/final_comparison.csv",comparison)
    runtime={"benchmark":json.loads((root/"benchmark/benchmark.json").read_text()) if (root/"benchmark/benchmark.json").is_file() else {},"summed_null_participant_batch_seconds":sum(float(_load_npz(p)["elapsed_seconds"]) for p in (root/"checkpoints/null").glob("sub-*/*/resamples-*.npz")),"package_bytes":sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),"free_disk_gib":shutil.disk_usage(root).free/1024**3,"workers":_null_worker_limit(config),"peak_rss_raw":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}; _atomic_json(root/"RUNTIME_RESOURCE_SUMMARY.json",runtime)
    report_text="# Partner speech-act decoding sensitivity\n\n## Result\n\n"+comparison.to_markdown(index=False)+"\n\nThe adjusted decoder subtracts training-fold partner speech-act category deviations separately at every channel and time sample before training-only scaling. Every category occurring in a test fold was present in its corresponding training fold, so the reference and adjusted analyses use exactly the same events, labels, folds, and run-level AUC aggregation. Some participants contain fewer than all five annotation levels; coefficients for levels absent from that participant's training data were left undefined rather than treated as zero. The adjusted p-values use a fresh 500-resample, one-sided joint maximum across duration, latency, and both complete temporal-generalisation fields. Paired change intervals are descriptive 2,000-resample dyad-cluster bootstrap intervals and are not an additional field-wise hypothesis test.\n\nThis sensitivity asks whether duration/latency decoding remains after removing additive partner-act mean differences learned without test-run leakage. It does not remove nonlinear or interaction effects, establish mediation or causality, or imply that MISC/other has one conversational function.\n"
    path=root/"FINAL_REPORT.md"; path.write_text(report_text)
    (root/"METHODS.md").write_text("# Methods\n\nWithin each participant, target, and held-out-run fold, a saturated partner speech-act model was fit to training voltage only, separately for every channel and time point. Training category deviations from the training grand mean were subtracted from both training and supported test events. Every category occurring in a test fold was represented in its corresponding training fold, so no test events were excluded; annotation levels absent from a participant's training data remained explicitly undefined. The historical default LinearSVC, post-adjustment training-only channel scaling, exact labels and folds, run-wise ROC AUC scoring, equal-run participant aggregation, and equal-participant group aggregation were retained. The sensitivity null refit the complete adjusted decoder for the same 500 dyad-coordinated within-run circular-shift schedules and used one joint upper-tail maximum across both targets and all cells.\n")
    if solver:
        methods = root / "METHODS.md"
        methods.write_text(methods.read_text(encoding="utf-8").replace(
            "The historical default LinearSVC, post-adjustment",
            "The original LinearSVC objective, solver selection, C, tolerance, post-adjustment",
        ) + "\nAll LinearSVC fits used seed 20261214, a 100,000-iteration initial cap, and verified convergence.\n", encoding="utf-8")
    (root/"figures/CAPTION.md").write_text("**Partner speech-act sensitivity of run-held-out duration and signed-latency decoding.** Reference and partner-act-adjusted panels show equal-participant temporal-generalisation AUC; curves above show diagonal AUC with pointwise participant t intervals. Black outlines denote cells surviving the analysis-specific joint 500-resample maximum correction. Difference panels show adjusted minus reference AUC descriptively, centered at zero; no inferential outline is applied. Partner-act deviations were learned from decoder-training events only at each channel/time sample.\n")
    legacy_plotter=_repo()/"src/turntaking/viz/components/decoding.py"
    historical_path = "src/turntaking/viz/components/decoding.py"
    historical_commit = "374e2aa93e49815e7b12ac5fb1684966038f99e1"
    historical_source = subprocess.check_output(
        ["git", "-C", str(_resolve(config["paths"]["reference_worktree"])), "show",
         f"{historical_commit}:{historical_path}"],
    )
    plotter_hash = _sha256(legacy_plotter)
    _atomic_json(root / "PROVENANCE.json", {
        "analysis": ALGORITHM,
        "branch": _git("branch", "--show-current"),
        "configuration": str(config_path),
        "configuration_sha256": _sha256(config_path),
        "implementation": str(Path(__file__).resolve()),
        "implementation_sha256": _sha256(Path(__file__)),
        "reference_commit": config["authoritative"]["reference_commit"],
        "partner_metadata_commit": config["authoritative"]["partner_metadata_commit"],
        "legacy_plotter": {
            "path": str(legacy_plotter),
            "sha256": plotter_hash,
            "historical_path": historical_path,
            "historical_commit": historical_commit,
            "byte_identical_to_historical": plotter_hash == hashlib.sha256(historical_source).hexdigest(),
        },
        "observed_sha256": _sha256(root / "observed/observed_matrices.npz"),
        "inference_sha256": _sha256(root / "inference/joint_max_inference.npz"),
        "figures": [str(path) for path in figures],
        "verification": verification,
    })
    _atomic_json(root/"RUN_STATE.json",{"status":"complete","completed_observed_folds":int(_eligibility(config).scorable_auc.sum()),"completed_null_resamples":int(config["null"]["maximum_resamples"])})
    return path


def run(config_path: Path, stage: str="all", *, subject: str|None=None, target: str|None=None, batch_start: int|None=None) -> Path:
    config_path=Path(config_path).resolve(); config=_load_yaml(config_path)
    if config.get("role")!="decoding_partner_act_sensitivity": raise ValueError("Wrong configuration role")
    if source := config["paths"].get("source_release_root"):
        config["authoritative"]["partner_metadata_sha256"] = verify_source_product(
            Path(source), "epochs_and_freeze", _resolve(config["paths"]["partner_metadata"])
        )
    reference._activate_source_solver(config)
    if stage=="freeze": return freeze(config_path,config)
    if stage=="smoke": return smoke(config_path,config)
    if stage=="benchmark": return benchmark(config_path,config)
    if stage=="observed": return observed(config_path,config,subject,target)
    if stage=="null": return null(config_path,config,subject,target,batch_start)
    if stage=="report": return report(config_path,config)
    freeze(config_path,config); smoke(config_path,config); benchmark(config_path,config); observed(config_path,config); null(config_path,config); return report(config_path,config)
