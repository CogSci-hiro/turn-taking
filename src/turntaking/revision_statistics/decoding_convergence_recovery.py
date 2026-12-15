"""Audit and correct the run-held-out decoder fits with frozen input checkpoints."""

from __future__ import annotations

from turntaking.release.contract import site_selection

import argparse
import fcntl
import hashlib
import inspect
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from turntaking.release.contract import verify_source_product

from . import decoding_partner_act_sensitivity as partner
from . import run_heldout_duration_latency_decoding as reference
from .decoding_svm_convergence import SolverPolicy


REFERENCE_CONFIG = "upstream/decoder_labels/run_heldout_configuration.yaml"
PARTNER_CONFIG = "resolved_configs/configs/revision/decoding_partner_act_sensitivity_v1.yaml"
PILOT_DRAWS = (0, 249, 499)
TARGETS = reference.TARGETS
RECOVERY_ROOT = Path("analyses/decoding_svm_convergence/v1")
DIAGNOSTICS = {"fit_iterations": np.int32, "fit_iteration_limits": np.int32, "fit_attempts": np.uint8}


@dataclass(frozen=True)
class SourceAnalysis:
    name: str
    root: Path
    config_path: Path
    config: dict[str, Any]


@dataclass(frozen=True)
class Fold:
    rows: pd.DataFrame
    train: np.ndarray
    test: np.ndarray
    held_out: np.ndarray
    metadata: dict[str, np.ndarray]


def load_sources(release_root: Path) -> tuple[SourceAnalysis, SourceAnalysis]:
    sources = []
    for name, relative, stage in (
        ("reference", REFERENCE_CONFIG, "reference_decoding"),
        ("partner_act", PARTNER_CONFIG, "decoding"),
    ):
        path = (release_root / relative).resolve()
        config = reference._load_yaml(path)
        root = reference._root(config)
        provenance = root / "PROVENANCE.json"
        verify_source_product(release_root, stage, provenance)
        recorded = json.loads(provenance.read_text(encoding="utf-8"))
        if recorded["configuration_sha256"] != reference._sha256(path):
            raise ValueError(f"Configuration differs from the original {name} source receipt")
        for relative_product in ("observed/observed_matrices.npz", "inference/joint_max_inference.npz", "VERIFICATION.json"):
            verify_source_product(release_root, stage, root / relative_product)
        if not json.loads((root / "VERIFICATION.json").read_text(encoding="utf-8"))["passed"]:
            raise ValueError(f"The original {name} source computation did not pass its saved checks")
        if name == "partner_act":
            partner_path = partner._resolve(config["paths"]["partner_metadata"])
            config["authoritative"]["partner_metadata_sha256"] = verify_source_product(
                release_root, "epochs_and_freeze", partner_path
            )
        sources.append(SourceAnalysis(name, root, path, config))
    return sources[0], sources[1]


def load_fold(source: SourceAnalysis, subject: str, target: str, run: int) -> Fold:
    if source.name == "reference":
        rows = reference._subject_target_rows(source.root, subject, target)
        epochs = reference._load_npz(reference._preprocessing_path(source.root, subject, run))
        index = {event: i for i, event in enumerate(epochs["event_ids"].astype(str))}
        features = epochs["adjusted_epochs"][[index[e] for e in rows.event_id.astype(str)]].astype(np.float64)
        held_out = rows.run.eq(run).to_numpy()
        return Fold(rows, features[~held_out], features[held_out], held_out, {})
    rows, train, _, train_categories, test, _, test_categories = partner._fold_arrays(source.config, subject, target, run)
    levels = list(source.config["authoritative"]["categories"])
    overall, deviations = partner.fit_partner_act_adjustment(train, train_categories, levels)
    return Fold(
        rows,
        partner.apply_partner_act_adjustment(train, train_categories, levels, deviations),
        partner.apply_partner_act_adjustment(test, test_categories, levels, deviations),
        rows.run.eq(run).to_numpy(),
        {
            "train_categories": train_categories.astype("U"), "test_categories": test_categories.astype("U"),
            "category_levels": np.asarray(levels, dtype="U"), "training_overall_mean": overall,
            "category_deviations": deviations,
        },
    )


def shifted_labels(source: SourceAnalysis, subject: str, target: str, start: int, stop: int, rows: pd.DataFrame) -> np.ndarray:
    if source.name == "reference":
        return reference._shifted_label_batch(source.root, subject, target, start, stop, rows)
    return partner._shifted_labels(source.config, subject, target, start, stop, rows)


def _array_digest(array: np.ndarray) -> str:
    digest = hashlib.sha256(f"{array.dtype.str}:{array.shape}".encode())
    digest.update(np.ascontiguousarray(array).view(np.uint8))
    return digest.hexdigest()


def _legacy_log(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {
        key: {"observed": {}, "null": {}} for key in ("reference", "partner_act")
    }
    analysis = None
    warnings = 0
    affected_batches: set[int] = set()
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("localrule release_source_reference_decoding:"):
                analysis, warnings = "reference", 0
            elif line.startswith("localrule release_source_decoding:"):
                analysis, warnings = "partner_act", 0
            elif analysis is None:
                continue
            if "ConvergenceWarning: Liblinear failed to converge" in line:
                warnings += 1
            elif line.startswith('{"observed": "sub-'):
                key = json.loads(line)["observed"]
                if "/" not in key:
                    break  # The separate FPP/SPP decoder has started.
                if key in records[analysis]["observed"]:
                    raise ValueError(f"Duplicate legacy observed completion record for {analysis} {key}")
                records[analysis]["observed"][key] = warnings
                warnings = 0
            elif line.startswith('{"null": "sub-'):
                key = json.loads(line)["null"]
                start = int(key.rsplit("/", 1)[-1].split("-", 1)[0])
                if key in records[analysis]["null"]:
                    raise ValueError(f"Duplicate legacy null completion record for {analysis} {key}")
                if analysis == "partner_act" and warnings:
                    affected_batches.add(start)
                # Workers in the partner-act pool share stderr. A completion
                # after a warning cannot certify which worker fitted cleanly.
                records[analysis]["null"][key] = {
                    "warnings_since_previous_completion": warnings,
                    "worker_attribution_ambiguous": analysis == "partner_act" and start in affected_batches,
                }
                warnings = 0
    return records


def _check_legacy_audit_coverage(records: dict[str, Any], eligible: pd.DataFrame, maximum: int, batch: int) -> None:
    folds = {f"{r.subject_id}/{r.target}/run-{r.run}" for r in eligible.itertuples(index=False)}
    nulls = {
        f"{subject}/{target}/{start}-{min(start+batch, maximum)-1}"
        for subject, target in eligible.groupby(["subject_id", "target"]).groups
        for start in range(0, maximum, batch)
    }
    if set(records["observed"]) != folds or set(records["null"]) != nulls:
        raise ValueError("The legacy production log does not cover every planned observed and null checkpoint")


def _legacy_signature(source: SourceAnalysis, subject: str, target: str, run: int) -> str:
    if source.name == "reference":
        return reference._json_hash({
            "algorithm": reference.ALGORITHM,
            "preprocessing": reference._sha256(reference._preprocessing_path(source.root, subject, run)),
            "target_assignments": reference._sha256(source.root / "frozen/target_assignments.csv"),
            "target": target,
        })
    return partner._json_hash({
        "algorithm": partner.ALGORITHM, "observed_checkpoint_precision": "float64_category_parameters_v1",
        "config": reference._sha256(source.config_path),
        "preprocessing": reference._sha256(partner._source_preproc(source.config, subject, run)),
        "reference_observed": reference._sha256(partner._source_observed(source.config, subject, target, run)),
        "partner": source.config["authoritative"]["partner_metadata_sha256"],
    })


def _audit_observed(source: SourceAnalysis, eligible: pd.DataFrame, legacy: dict[str, int]) -> list[dict[str, Any]]:
    records = []
    compiled = reference._load_npz(source.root / "observed/observed_matrices.npz")
    by_run = {}
    for row in eligible.itertuples(index=False):
        subject, target, run = row.subject_id, row.target, int(row.run)
        path = reference._observed_path(source.root, subject, target, run)
        data = reference._load_npz(path)
        if str(data["signature"]) != _legacy_signature(source, subject, target, run):
            raise ValueError(f"Legacy observed signature differs at {path}")
        train_size = len(data["train_labels"])
        if train_size != row.training_events or data["scores"].shape != (128, 128):
            raise ValueError(f"Legacy observed checkpoint dimensions differ at {path}")
        warning_count = legacy[f"{subject}/{target}/run-{run}"]
        reason = "unseeded_dual" if train_size < 64 else "convergence_warning" if warning_count else "primal_no_warning"
        records.append({
            "subject": subject, "target": target, "run": run, "training_events": train_size,
            "warning_count": warning_count, "action": "reuse" if reason == "primal_no_warning" else "refit",
            "reason": reason, "path": path.relative_to(source.root).as_posix(), "sha256": reference._sha256(path),
        })
        by_run[subject, target, run] = data["scores"]
    for target in TARGETS:
        score_key = f"{target}_participant_auc" if source.name == "reference" else f"{target}_sensitivity_participant_auc"
        for index, subject in enumerate(compiled["subjects"].astype(str)):
            runs = eligible.loc[eligible.subject_id.eq(subject) & eligible.target.eq(target), "run"]
            scores = np.mean([by_run[subject, target, run] for run in runs], axis=0).astype(np.float32)
            np.testing.assert_array_equal(scores, compiled[score_key][index])
    return records


def _audit_null(source: SourceAnalysis, eligible: pd.DataFrame, legacy: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    maximum, batch = (int(source.config["null"][key]) for key in ("maximum_resamples", "batch_size"))
    compiled = reference._load_npz(source.root / "observed/observed_matrices.npz")
    freeze_hash = reference._sha256(source.root / "frozen/specification.json")
    schedule_root = source.root if source.name == "reference" else partner._ref(source.config)
    schedule_hash = reference._sha256(schedule_root / "frozen/null_schedule.npz")
    algorithm = reference.ALGORITHM if source.name == "reference" else partner.ALGORITHM
    for start in range(0, maximum, batch):
        stop = min(start + batch, maximum)
        groups = {}
        for target in TARGETS:
            matrices = []
            for subject in compiled["subjects"].astype(str):
                folds = eligible.loc[eligible.subject_id.eq(subject) & eligible.target.eq(target)]
                key = f"{subject}/{target}/{start}-{stop-1}"
                logs = legacy[key]
                path = reference._null_path(source.root, subject, target, start, stop)
                data = reference._load_npz(path)
                signature = reference._json_hash({
                    "algorithm": algorithm, "freeze": freeze_hash, "schedule": schedule_hash,
                    "subject": subject, "target": target, "start": start, "stop": stop,
                })
                if str(data["signature"]) != signature or data["participant_auc"].shape != (stop-start, 128, 128):
                    raise ValueError(f"Legacy null checkpoint identity differs at {path}")
                np.testing.assert_array_equal(data["valid_runs"], folds.run)
                np.testing.assert_array_equal(data["resample_indices"], np.arange(start, stop))
                if (folds.training_events < 64).any():
                    reason = "contains_unseeded_dual"
                elif logs["worker_attribution_ambiguous"]:
                    reason = "parallel_warning_could_not_be_attributed"
                elif logs["warnings_since_previous_completion"]:
                    reason = "convergence_warning"
                else:
                    reason = "primal_no_warning"
                records.append({
                    "subject": subject, "target": target, "start": start, "stop": stop, **logs,
                    "action": "reuse" if reason == "primal_no_warning" else "refit", "reason": reason,
                    "path": path.relative_to(source.root).as_posix(), "sha256": reference._sha256(path),
                    "fits": len(folds) * (stop-start) * reference.N_TIMES,
                    "original_seconds": float(data["elapsed_seconds"]),
                })
                matrices.append(data["participant_auc"].astype(float))
            groups[target] = np.mean(matrices, axis=0)
        group = reference._load_npz(source.root / f"null/group_batches/resamples-{start:03d}-{stop-1:03d}.npz")
        for target, scores in groups.items():
            np.testing.assert_array_equal(scores.astype(np.float32), group[f"{target}_group_auc"])
        maximums = np.maximum(*(np.max(groups[t] - .5, axis=(1, 2)) for t in TARGETS))
        np.testing.assert_array_equal(maximums, group["joint_maximum_above_chance"])
    return records


def audit(release_root: Path, log: Path, output: Path) -> None:
    sources = load_sources(release_root)
    ledger = _legacy_log(log)
    eligibility = pd.read_csv(sources[0].root / "frozen/fold_eligibility.csv")
    eligible = eligibility.loc[eligibility.scorable_auc]
    analyses = {}
    for source in sources:
        logs = ledger[source.name]
        _check_legacy_audit_coverage(logs, eligible, int(source.config["null"]["maximum_resamples"]), int(source.config["null"]["batch_size"]))
        observed = _audit_observed(source, eligible, logs["observed"])
        null = _audit_null(source, eligible, logs["null"])
        analyses[source.name] = {
            "source_root": str(source.root), "configuration_sha256": reference._sha256(source.config_path),
            "observed": observed, "null": null,
            "counts": {"observed": dict(Counter(r["action"] for r in observed)),
                       "null": dict(Counter(r["action"] for r in null)),
                       "null_reasons": dict(Counter(r["reason"] for r in null))},
        }
        print(json.dumps({"audit": source.name, **analyses[source.name]["counts"]}), flush=True)
    reference._atomic_json(output, {"status": "passed", "solver": asdict(SolverPolicy()), "legacy_log": str(log.resolve()),
                                   "legacy_log_sha256": reference._sha256(log), "analyses": analyses})


def pilot(release_root: Path, subject: str, output: Path, *, dry_run: bool) -> None:
    sources = load_sources(release_root)
    eligibility = pd.read_csv(sources[0].root / "frozen/fold_eligibility.csv")
    eligible = eligibility.query("subject_id == @subject and scorable_auc")
    if eligible.empty:
        raise ValueError(f"No scorable held-out folds for {subject}")
    policy = SolverPolicy()
    plan = {
        "subject": subject, "analyses": [source.name for source in sources], "solver": asdict(policy),
        "null_draw_indices_zero_based": list(PILOT_DRAWS),
        "folds_per_analysis": eligible[["target", "run", "training_events"]].to_dict("records"),
        "estimator_fits": len(sources) * len(eligible) * (1 + len(PILOT_DRAWS)) * reference.N_TIMES,
    }
    print(json.dumps({"pilot_plan": plan}), flush=True)
    if dry_run:
        return
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    records = []
    for source in sources:
        for row in eligible.itertuples(index=False):
            fold = load_fold(source, subject, row.target, int(row.run))
            samples = [(None, fold.rows.label.to_numpy(np.int8))]
            samples.extend((draw, shifted_labels(source, subject, row.target, draw, draw + 1, fold.rows)[0]) for draw in PILOT_DRAWS)
            for draw, labels in samples:
                before = time.monotonic()
                data = reference._decode(
                    fold.train, labels[~fold.held_out], fold.test, labels[fold.held_out],
                    save_details=True, solver=policy,
                )
                measured = {
                    "analysis": source.name, "target": row.target, "run": int(row.run), "draw": draw,
                    "dual": len(fold.train) < fold.train.shape[1],
                    "maximum_iterations": int(data["fit_iterations"].max()),
                    "retrying_models": int((data["fit_attempts"] > 1).sum()),
                    "arrays_sha256": {name: _array_digest(array) for name, array in data.items()},
                    "seconds": time.monotonic() - before,
                }
                records.append(measured)
            print(json.dumps({"pilot_fold": records[-1] | {"arrays_sha256": None}}), flush=True)
    reference._atomic_json(output, {"status": "passed", "plan": plan, "records": records, "seconds": time.monotonic() - started})


def _pilot_evidence(paths: tuple[Path, Path]) -> dict[str, Any]:
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    comparable = []
    for run in runs:
        if run["status"] != "passed" or run["plan"]["solver"] != json.loads(json.dumps(asdict(SolverPolicy()))):
            raise ValueError("The pilot did not pass under the production solver policy")
        comparable.append((run["plan"], [{k: v for k, v in record.items() if k != "seconds"} for record in run["records"]]))
    plan, records = comparable[0]
    if comparable[0] != comparable[1] or len(records) * reference.N_TIMES != plan["estimator_fits"]:
        raise ValueError("Independent pilots produced different numerical outputs or did not complete")
    return {
        "sha256": [reference._sha256(path) for path in paths],
        "fits_per_execution": plan["estimator_fits"],
        "maximum_iterations": max(row["maximum_iterations"] for row in records),
        "elapsed_seconds": [run["seconds"] for run in runs],
    }


def _fit_observed(source: SourceAnalysis, record: dict[str, Any]) -> dict[str, np.ndarray]:
    subject, target, run = (record[key] for key in ("subject", "target", "run"))
    fold = load_fold(source, subject, target, run)
    test = fold.held_out
    labels = fold.rows.label.to_numpy(np.int8)
    result = reference._decode(fold.train, labels[~test], fold.test, labels[test], save_details=True, solver=SolverPolicy())
    return {
        "outer_run": np.asarray(run),
        "train_event_ids": fold.rows.loc[~test, "event_id"].to_numpy(dtype="U"),
        "test_event_ids": fold.rows.loc[test, "event_id"].to_numpy(dtype="U"),
        "train_labels": labels[~test],
        "test_labels": labels[test],
        **fold.metadata,
        **result,
    }


def _fit_null(source: SourceAnalysis, record: dict[str, Any], runs: list[int]) -> dict[str, np.ndarray]:
    subject, target, start, stop = (record[key] for key in ("subject", "target", "start", "stop"))
    span = stop - start
    terms = np.zeros((span, reference.N_TIMES, reference.N_TIMES), dtype=np.float64)
    diagnostics = {name: np.empty((len(runs), span, reference.N_TIMES), dtype=dtype) for name, dtype in DIAGNOSTICS.items()}
    for index, run in enumerate(runs):
        fold = load_fold(source, subject, target, run)
        if index == 0:
            row_ids = fold.rows.event_id.to_numpy()
            label_batch = shifted_labels(source, subject, target, start, stop, fold.rows)
        else:
            np.testing.assert_array_equal(fold.rows.event_id, row_ids)
        test = fold.held_out
        for draw, labels in enumerate(label_batch):
            result = reference._decode(fold.train, labels[~test], fold.test, labels[test], save_details=False, solver=SolverPolicy())
            terms[draw] += result["scores"]
            for name in diagnostics:
                diagnostics[name][index, draw] = result[name]
    return {
        "resample_indices": np.arange(start, stop, dtype=np.int16),
        "participant_auc": (terms / len(runs)).astype(np.float32),
        "valid_runs": np.asarray(runs, np.int16),
        **diagnostics,
    }


def _validate_corrected(path: Path, signature: str, record: dict[str, Any], runs: list[int]) -> dict[str, Any]:
    data = reference._load_npz(path)
    if str(data["signature"]) != signature or any(str(data[k]) != record[k] for k in ("subject", "target")):
        raise ValueError(f"Corrected checkpoint identity differs at {path}")
    if "run" in record:
        if int(data["outer_run"]) != record["run"] or len(data["train_labels"]) != record["training_events"]:
            raise ValueError(f"Corrected fold membership differs at {path}")
        shape = (reference.N_TIMES,)
        auc = data["scores"]
    else:
        np.testing.assert_array_equal(data["valid_runs"], runs)
        np.testing.assert_array_equal(data["resample_indices"], np.arange(record["start"], record["stop"]))
        shape = (len(runs), record["stop"] - record["start"], reference.N_TIMES)
        auc = data["participant_auc"]
    iterations, limits, attempts = (data[key] for key in DIAGNOSTICS)
    caps = np.asarray(SolverPolicy().iteration_limits)
    if (
        any(data[name].shape != shape for name in DIAGNOSTICS)
        or not ((attempts >= 1) & (attempts <= len(caps))).all()
        or not np.array_equal(limits, caps[attempts.astype(int) - 1])
        or not ((iterations > 0) & (iterations < limits)).all()
        or auc.shape != (*shape[1:-1], reference.N_TIMES, reference.N_TIMES)
        or not np.isfinite(auc).all()
        or not ((auc >= 0) & (auc <= 1)).all()
    ):
        raise ValueError(f"Invalid corrected fit diagnostics or scores at {path}")
    return {
        "fits": int(iterations.size),
        "maximum_iterations": int(iterations.max()),
        "retrying_fits": int((attempts > 1).sum()),
        "seconds": float(data["elapsed_seconds"]),
        "sha256": reference._sha256(path),
    }


def _checkpoint(source: SourceAnalysis, root: Path, identity: str, record: dict[str, Any], runs: list[int]) -> dict[str, Any]:
    path = root / record["path"]
    if record["action"] == "reuse":
        original = source.root / record["path"]
        if reference._sha256(original) != record["sha256"]:
            raise ValueError(f"Audited original checkpoint changed at {original}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(original, path)
        if not path.samefile(original) and reference._sha256(path) != record["sha256"]:
            raise ValueError(f"Reused checkpoint changed at {path}")
        return {"sha256": record["sha256"], "resumed": True}
    signature = reference._json_hash({"recovery": identity, "legacy": record["sha256"], "path": record["path"]})
    resumed = path.exists()
    if not resumed:
        started = time.monotonic()
        with threadpool_limits(limits=1):
            result = _fit_observed(source, record) if "run" in record else _fit_null(source, record, runs)
        reference._atomic_npz(
            path, signature=np.asarray(signature), subject=np.asarray(record["subject"]), target=np.asarray(record["target"]),
            elapsed_seconds=np.asarray(time.monotonic() - started), **result,
        )
    return _validate_corrected(path, signature, record, runs) | {"resumed": resumed}


def _fit_identity(
    source: SourceAnalysis, plan: dict[str, Any], audit_path: Path, pilot_evidence: dict[str, Any]
) -> dict[str, Any]:
    paths = sorted(path for path in (source.root / "frozen").iterdir() if path.is_file())
    ref_root = source.root if source.name == "reference" else partner._ref(source.config)
    paths += sorted(path for path in (ref_root / "frozen").iterdir() if path.is_file() and path not in paths)
    paths += [
        reference._preprocessing_path(ref_root, subject, run)
        for subject, run in sorted({(row["subject"], row["run"]) for row in plan["observed"]})
    ]
    if source.name == "partner_act":
        paths.append(partner._resolve(source.config["paths"]["partner_metadata"]))
    fit_functions = (SolverPolicy, reference._decode, load_fold, shifted_labels, _fit_observed, _fit_null)
    return {
        "analysis": source.name,
        "audited_checkpoint_ledger_sha256": reference._sha256(audit_path),
        "frozen_configuration_sha256": reference._sha256(source.config_path),
        "pilot": pilot_evidence,
        "solver": asdict(SolverPolicy()),
        "software": reference._software(),
        "fit_engine_sha256": hashlib.sha256("".join(inspect.getsource(item) for item in fit_functions).encode()).hexdigest(),
        "frozen_input_sha256": {str(path): reference._sha256(path) for path in paths},
    }


def fit(
    release_root: Path, analysis: str, audit_path: Path, pilot_paths: tuple[Path, Path], workers: int, *, dry_run: bool
) -> None:
    source = next(item for item in load_sources(release_root) if item.name == analysis)
    audit_record = json.loads(audit_path.read_text(encoding="utf-8"))
    plan = audit_record["analyses"][analysis]
    if (
        audit_record["status"] != "passed"
        or plan["source_root"] != str(source.root)
        or plan["configuration_sha256"] != reference._sha256(source.config_path)
        or audit_record["solver"] != json.loads(json.dumps(asdict(SolverPolicy())))
    ):
        raise ValueError("Correction plan is not bound to this frozen source analysis and solver")
    pilot_evidence = _pilot_evidence(pilot_paths)
    if not 1 <= workers <= (1 if analysis == "reference" else partner._null_worker_limit(source.config)):
        raise ValueError("Requested worker count exceeds the original analysis resource bound")
    groups: dict[tuple[str, str], list[int]] = {}
    for row in plan["observed"]:
        groups.setdefault((row["subject"], row["target"]), []).append(row["run"])
    root = release_root / RECOVERY_ROOT / analysis
    checkpoints = [(row, groups[row["subject"], row["target"]]) for kind in ("observed", "null") for row in plan[kind]]
    for record, _ in checkpoints:
        path = Path(record["path"])
        if path.is_absolute() or path.parts[0] != "checkpoints" or ".." in path.parts or record["action"] not in {"reuse", "refit"}:
            raise ValueError(f"Invalid checkpoint declaration {record}")
    if len({record["path"] for record, _ in checkpoints}) != len(checkpoints):
        raise ValueError("Duplicate correction checkpoint")
    print(json.dumps({
        "correction_plan": analysis, **plan["counts"], "destination": str(root), "workers": workers,
        "blas_threads_per_worker": 1, "other_stages": [],
        "restarts_to_validate": sum((root / r["path"]).is_file() for r, _ in checkpoints if r["action"] == "refit"),
        "pilot": pilot_evidence,
    }), flush=True)
    if dry_run:
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = _fit_identity(source, plan, audit_path, pilot_evidence)
        identity_hash = reference._json_hash(identity)
        binding = root / "FIT_INPUTS.json"
        if binding.is_file():
            if reference._json_hash(json.loads(binding.read_text(encoding="utf-8"))) != identity_hash:
                # Tuple and JSON list values have the same canonical representation.
                raise ValueError(f"Corrected checkpoints are bound to different inputs at {binding}")
        else:
            reference._atomic_json(binding, identity)
        _fit_checkpoints(source, root, checkpoints, identity_hash, workers)


def _fit_checkpoints(
    source: SourceAnalysis, root: Path, checkpoints: list[tuple[dict[str, Any], list[int]]], identity: str, workers: int,
) -> None:
    done: dict[str, Any] = {}
    planned = Counter("observed" if "run" in r else "null" for r, _ in checkpoints if r["action"] == "refit")
    completed: Counter[str] = Counter()
    started = time.monotonic()

    def update(status: str) -> None:
        reference._atomic_json(root / "FIT_STATE.json", {
            "status": status, "analysis": source.name, "pid": os.getpid(), "workers": workers,
            "planned_refits": dict(planned), "completed_refits": dict(completed), "verified_checkpoints": len(done),
            "seconds_in_current_session": time.monotonic() - started, "updated_at_epoch": time.time(),
        })

    def accept(record: dict[str, Any], result: dict[str, Any]) -> None:
        done[record["path"]] = {"action": record["action"], **result}
        if record["action"] == "refit":
            completed["observed" if "run" in record else "null"] += 1
            print(json.dumps({"analysis": source.name, "checkpoint": record["path"], **result}), flush=True)
            update("running")

    update("running")
    try:
        pending = []
        for record, runs in checkpoints:
            if record["action"] == "reuse" or "run" in record or (root / record["path"]).is_file():
                accept(record, _checkpoint(source, root, identity, record, runs))
            else:
                pending.append((record, runs))
        update("running")
        # Process expensive batches first to keep the slowest batches from
        # determining the tail of the parallel run.
        pending.sort(key=lambda job: job[0]["original_seconds"], reverse=True)
        if workers == 1:
            for record, runs in pending:
                accept(record, _checkpoint(source, root, identity, record, runs))
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                futures = {pool.submit(_checkpoint, source, root, identity, record, runs): record for record, runs in pending}
                try:
                    for future in as_completed(futures):
                        accept(futures[future], future.result())
                finally:
                    for future in futures:
                        future.cancel()
        reference._atomic_json(root / "FITS.json", {
            "status": "passed", "binding_sha256": reference._sha256(root / "FIT_INPUTS.json"),
            "checkpoints": done, "refit_counts": dict(completed), "workers": workers,
            "wall_seconds_this_session": time.monotonic() - started,
        })
    except Exception:
        update("stopped")
        raise
    update("complete")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "pilot", "fit"))
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--legacy-log", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--analysis", choices=("reference", "partner_act"))
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--pilots", type=Path, nargs=2)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "audit":
        if args.legacy_log is None or args.output is None:
            parser.error("audit requires --legacy-log and --output")
        audit(args.release_root.resolve(), args.legacy_log, args.output)
    elif args.stage == "pilot":
        if args.output is None:
            parser.error("pilot requires --output")
        pilot(args.release_root.resolve(), args.subject, args.output, dry_run=args.dry_run)
    else:
        if args.analysis is None or args.audit is None or args.pilots is None:
            parser.error("fit requires --analysis, --audit and --pilots")
        fit(args.release_root.resolve(), args.analysis, args.audit, tuple(args.pilots), args.workers, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
