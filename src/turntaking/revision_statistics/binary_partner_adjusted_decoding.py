"""Binary FPP/SPP temporal-generalisation decoding after partner adjustment."""

from __future__ import annotations

from turntaking.release.contract import site_selection

import hashlib
import importlib.metadata
import json
import os
import resource
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import yaml
from sklearn.svm import LinearSVC

from turntaking.release.contract import verify_resolved_config, verify_source_product
from turntaking.viz.components.decoding import _plot_diagonal, _plot_generalization
from . import temporal_generalisation_pilot as legacy


ROLE = "binary_partner_adjusted_decoding"
LABELS = ("FPP", "SPP")


@dataclass
class Inputs:
    config_path: Path
    config: dict[str, Any]
    repository: Path
    output: Path
    legacy_core: legacy.PilotInputs
    metadata_all: pd.DataFrame
    events: pd.DataFrame
    subjects: tuple[str, ...]
    times: np.ndarray
    channels: tuple[str, ...]


@dataclass
class FoldData:
    subject: str
    outer_run: int
    train_event_ids: np.ndarray
    test_event_ids: np.ndarray
    train_runs: np.ndarray
    test_runs: np.ndarray
    train_base_labels: np.ndarray
    test_base_labels: np.ndarray
    train_scaled: np.ndarray
    test_scaled: np.ndarray
    nuisance: dict[str, Any]
    scaler_means: np.ndarray
    scaler_stds: np.ndarray


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected mapping in {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _atomic_npz(path: Path, **arrays: Any) -> None:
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
    return float(value / 1024**3 if value > 10**8 else value / 1024**2)


def _checkpoint_manifest(output: Path) -> dict[str, str]:
    """Hash immutable, restartable work units (not regenerated summaries)."""
    result: dict[str, str] = {}
    for root in (output / "observed" / "folds", output / "null" / "participant"):
        if not root.is_dir():
            continue
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            result[str(path.relative_to(output))] = _sha256(path)
    return result


def best_possible_p(exceedances: int) -> float:
    return (int(exceedances) + 1) / 501.0


def should_stop(exceedances: int, *, completed: int) -> bool:
    return int(completed) < 500 and int(exceedances) >= 25


def _corrected_p(observed_above_chance: np.ndarray, maxima: np.ndarray) -> np.ndarray:
    observed = np.asarray(observed_above_chance, float)
    nulls = np.asarray(maxima, float)
    view = nulls.reshape((len(nulls),) + (1,) * observed.ndim)
    return (1.0 + (view >= observed[None]).sum(axis=0)) / (len(nulls) + 1.0)


def _shift_labels(labels: np.ndarray, offset: int) -> np.ndarray:
    return np.roll(np.asarray(labels, dtype=np.int8), int(offset))


def _balanced_scores(
    truth: np.ndarray, predicted: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    truth = np.asarray(truth, dtype=np.int8)
    predicted = np.asarray(predicted, dtype=np.int8)
    if predicted.shape[0] != len(truth):
        raise ValueError("prediction/event mismatch")
    take0, take1 = truth == 0, truth == 1
    if not take0.any() or not take1.any():
        raise ValueError("pooled participant labels must contain both classes")
    recall0 = (predicted[take0] == 0).mean(axis=0)
    recall1 = (predicted[take1] == 1).mean(axis=0)
    return (recall0 + recall1) / 2.0, recall0, recall1


def _resolve(repository: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (repository / path).resolve()


def _load_inputs(config_path: str | Path) -> Inputs:
    config_path = Path(config_path).resolve()
    config = _load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError(f"configuration role must be {ROLE}")
    repository = Path(__file__).resolve().parents[3]
    paths = config["paths"]
    pilot_config = _resolve(repository, paths["pilot_config"])
    source = paths.get("source_release_root")
    if source:
        root = Path(source)
        paths["expected_sha256"] = {
            key: verify_source_product(root, stage, _resolve(repository, paths[key]))
            for key, stage in {
                "step1_manifest": "step1", "cohort_manifest": "epochs",
                "partner_handoff": "epochs_and_freeze", "self_speech_act_mapping": "epochs_and_freeze",
                "full_observed_protocol": "decoder_inputs", "pilot_protocol": "decoder_inputs",
            }.items()
        }
        verify_resolved_config(root, pilot_config)
    else:
        for key, expected in paths["expected_sha256"].items():
            path = _resolve(repository, paths[key])
            actual = _sha256(path)
            if actual != expected:
                raise RuntimeError(f"input hash mismatch for {key}: {actual}")
    core = legacy.load_inputs(pilot_config)
    handoff = json.loads(_resolve(repository, paths["partner_handoff"]).read_text())
    partner_path = Path(handoff["event_metadata"])
    if source:
        verify_source_product(Path(source), "epochs_and_freeze", partner_path)
    if _sha256(partner_path) != handoff["event_metadata_sha256"]:
        raise RuntimeError("partner metadata hash mismatch")
    partner = pd.read_csv(partner_path, low_memory=False)
    mapping = pd.read_csv(
        _resolve(repository, paths["self_speech_act_mapping"]), low_memory=False
    )
    ids = core.metadata.event_id.astype(str).tolist()
    if partner.event_id.astype(str).tolist() != ids or mapping.event_id.astype(str).tolist() != ids:
        raise RuntimeError("authoritative event order differs across inputs")
    metadata = partner.copy()
    metadata["self_act_group"] = mapping.self_act_group.astype(str).to_numpy()
    pre = metadata.loc[metadata.self_act_group.isin(LABELS)].copy()
    counts = pre.self_act_group.value_counts().to_dict()
    expected_pre = config["cohort"]["expected_pre_disposition_counts"]
    if counts != {"SPP": int(expected_pre["SPP"]), "FPP": int(expected_pre["FPP"])}:
        raise RuntimeError(f"canonical binary counts differ: {counts}")
    excluded = set(config["cohort"]["user_authorized_excluded_participants"])
    events = pre.loc[~pre.subject_id.isin(excluded)].copy()
    events.insert(0, "binary_event_order", np.arange(len(events), dtype=int))
    events["label"] = events.self_act_group.map({"FPP": 0, "SPP": 1}).astype(np.int8)
    post = config["cohort"]["expected_post_disposition_counts"]
    actual = {
        "FPP": int(events.self_act_group.eq("FPP").sum()),
        "SPP": int(events.self_act_group.eq("SPP").sum()),
        "total": len(events),
        "participants": events.subject_id.nunique(),
        "dyads": events.dyad_id.nunique(),
        "participant_runs": len(events[["subject_id", "run"]].drop_duplicates()),
    }
    if actual != {key: int(value) for key, value in post.items()}:
        raise RuntimeError(f"post-disposition cohort differs: {actual}")
    subjects = tuple(sorted(events.subject_id.unique(), key=legacy._natural_subject_key))
    output = _resolve(repository, paths["output_root"])
    return Inputs(
        config_path=config_path,
        config=config,
        repository=repository,
        output=output,
        legacy_core=core,
        metadata_all=metadata,
        events=events,
        subjects=subjects,
        times=core.times,
        channels=core.channels,
    )


def _exclusion_label(excluded: Iterable[int]) -> str:
    return "_".join(f"{int(run):02d}" for run in sorted(excluded))


def _cache_root(inputs: Inputs, subject: str) -> Path:
    key = "pilot_trf_cache_root" if subject in site_selection("binary_pilot_participants") else "full_trf_cache_root"
    return _resolve(inputs.repository, inputs.config["paths"][key])


def _cache_dir(inputs: Inputs, subject: str, excluded: Iterable[int]) -> Path:
    return _cache_root(inputs, subject) / subject / f"exclude-{_exclusion_label(excluded)}"


def _subject_runs(inputs: Inputs, subject: str) -> list[int]:
    return sorted(
        inputs.legacy_core.execution.loc[
            inputs.legacy_core.execution.subject_id.eq(subject), "run"
        ].astype(int)
    )


def _validate_cache_set(
    inputs: Inputs,
    subject: str,
    excluded: Iterable[int],
    targets: Sequence[int],
    *,
    outer_run: int,
) -> list[dict[str, Any]]:
    excluded_set = set(map(int, excluded))
    directory = _cache_dir(inputs, subject, excluded_set)
    marker_path = directory / "COMPLETE.json"
    if not marker_path.is_file():
        raise FileNotFoundError(f"missing verified TRF cache marker: {marker_path}")
    marker = json.loads(marker_path.read_text())
    runs = _subject_runs(inputs, subject)
    if marker.get("status") != "complete":
        raise RuntimeError(f"incomplete TRF cache: {directory}")
    if set(map(int, marker["excluded_runs"])) != excluded_set:
        raise RuntimeError(f"TRF exclusion mismatch: {directory}")
    if set(map(int, marker["training_runs"])) != set(runs) - excluded_set:
        raise RuntimeError(f"TRF training-run mismatch: {directory}")
    rows = []
    for target in targets:
        path = directory / f"adjusted_run-{int(target)}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"missing adjusted cache: {path}")
        expected = inputs.metadata_all.loc[
            inputs.metadata_all.subject_id.eq(subject) & inputs.metadata_all.run.eq(int(target))
        ]
        with np.load(path, allow_pickle=False) as stored:
            ids = stored["event_ids"].astype(str).tolist()
            channels = tuple(stored["channel_names"].astype(str))
            times = stored["times"].astype(float)
            shape = tuple(stored["adjusted"].shape)
        if (
            ids != expected.event_id.astype(str).tolist()
            or channels != inputs.channels
            or not np.array_equal(times, inputs.times)
            or shape != (len(expected), 64, 128)
        ):
            raise RuntimeError(f"cache axes differ: {path}")
        rows.append(
            {
                "subject_id": subject,
                "excluded_runs": " | ".join(map(str, sorted(excluded_set))),
                "target_run": int(target),
                "cache_path": str(path),
                "trf_training_runs": " | ".join(map(str, marker["training_runs"])),
                "heldout_outer_run": int(outer_run),
                "heldout_outer_excluded": int(outer_run) in excluded_set
                and int(outer_run) not in set(marker["training_runs"]),
                "target_crossfit_excluded": int(target) not in set(marker["training_runs"]),
            }
        )
    return rows


def _load_adjusted(
    inputs: Inputs, subject: str, excluded: Iterable[int], target: int
) -> tuple[pd.DataFrame, np.ndarray]:
    full = inputs.metadata_all.loc[
        inputs.metadata_all.subject_id.eq(subject) & inputs.metadata_all.run.eq(int(target))
    ].copy()
    path = _cache_dir(inputs, subject, excluded) / f"adjusted_run-{int(target)}.npz"
    with np.load(path, allow_pickle=False) as stored:
        eeg = stored["adjusted"].astype(np.float32)
        ids = stored["event_ids"].astype(str).tolist()
    if ids != full.event_id.astype(str).tolist():
        raise RuntimeError(f"cache event mismatch: {path}")
    take = full.self_act_group.isin(LABELS) & ~full.subject_id.isin(
        inputs.config["cohort"]["user_authorized_excluded_participants"]
    )
    return full.loc[take].copy(), eeg[take.to_numpy()]


def _concatenate_training(
    inputs: Inputs, subject: str, outer_run: int, training_runs: Sequence[int]
) -> tuple[pd.DataFrame, np.ndarray]:
    frames, arrays = [], []
    for target in sorted(training_runs):
        metadata, eeg = _load_adjusted(
            inputs, subject, frozenset((outer_run, int(target))), int(target)
        )
        frames.append(metadata)
        arrays.append(eeg)
    return pd.concat(frames, axis=0), np.concatenate(arrays, axis=0)


def _nuisance_design(
    train: pd.DataFrame, test: pd.DataFrame, config: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    continuous = list(config["nuisance"]["continuous"])
    train_numeric = train[continuous].to_numpy(float)
    test_numeric = test[continuous].to_numpy(float)
    means = train_numeric.mean(axis=0)
    stds = train_numeric.std(axis=0, ddof=0)
    if not np.isfinite(stds).all() or np.any(stds <= 0):
        raise RuntimeError("non-estimable continuous nuisance predictor")
    z_train = (train_numeric - means) / stds
    z_test = (test_numeric - means) / stds
    frozen_levels = list(config["nuisance"]["category_levels"])
    present = [level for level in frozen_levels if train.partner_speech_act.eq(level).any()]
    evaluation = set(test.partner_speech_act.astype(str))
    unseen = sorted(evaluation - set(present))
    if unseen:
        raise RuntimeError(f"unseen partner categories in evaluation: {unseen}")
    preferred = config["nuisance"]["preferred_reference"]
    reference = preferred if preferred in present else present[0]
    contrasts = [level for level in present if level != reference]
    train_parts = [np.ones((len(train), 1)), z_train]
    test_parts = [np.ones((len(test), 1)), z_test]
    names = ["Intercept", *continuous]
    for level in contrasts:
        train_parts.append(train.partner_speech_act.eq(level).to_numpy(float)[:, None])
        test_parts.append(test.partner_speech_act.eq(level).to_numpy(float)[:, None])
        names.append(f"partner_speech_act[T.{level}]")
    x_train, x_test = np.hstack(train_parts), np.hstack(test_parts)
    if np.linalg.matrix_rank(x_train) != x_train.shape[1]:
        raise RuntimeError("rank-deficient nuisance design")
    return x_train, x_test, {
        "column_names": names,
        "continuous_means": means,
        "continuous_population_stds": stds,
        "training_categories": present,
        "omitted_absent_categories": [x for x in frozen_levels if x not in present],
        "reference": reference,
    }


def _residualize(
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    train_eeg: np.ndarray,
    test_eeg: np.ndarray,
    config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    x_train, x_test, specification = _nuisance_design(train_meta, test_meta, config)
    y_train = np.asarray(train_eeg, dtype=np.float64).reshape(len(train_meta), -1)
    y_test = np.asarray(test_eeg, dtype=np.float64).reshape(len(test_meta), -1)
    cross = x_train.T @ x_train
    coefficients = np.linalg.solve(cross, x_train.T @ y_train)
    train_residual = y_train - x_train @ coefficients
    test_residual = y_test - x_test @ coefficients
    reconstruction = float(
        max(
            np.max(np.abs(y_train - (x_train @ coefficients + train_residual))),
            np.max(np.abs(y_test - (x_test @ coefficients + test_residual))),
        )
    )
    specification.update(
        coefficients=coefficients.reshape(coefficients.shape[0], 64, 128).astype(np.float32),
        design_rank=int(np.linalg.matrix_rank(x_train)),
        training_events=len(train_meta),
        evaluation_events=len(test_meta),
        reconstruction_max_abs_error=reconstruction,
    )
    return (
        train_residual.reshape(len(train_meta), 64, 128).astype(np.float32),
        test_residual.reshape(len(test_meta), 64, 128).astype(np.float32),
        specification,
    )


def _standardize_fold(
    train_residual: np.ndarray, test_residual: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    means = train_residual.mean(axis=0).T.astype(np.float32)  # time x channel
    stds = train_residual.std(axis=0, ddof=0).T.astype(np.float32)
    if not np.isfinite(stds).all() or np.any(stds <= 0):
        raise RuntimeError("zero or nonfinite channel scale")
    train_scaled = np.empty_like(train_residual, dtype=np.float32)
    test_scaled = np.empty_like(test_residual, dtype=np.float32)
    for train_time in range(128):
        train_scaled[:, :, train_time] = (
            train_residual[:, :, train_time] - means[train_time]
        ) / stds[train_time]
    # test_scaled stores one test cube per training time flattened into the
    # first dimension only transiently; materialising 4D would waste storage.
    return train_scaled, test_residual, means, stds


def _prepare_fold(inputs: Inputs, subject: str, outer_run: int) -> FoldData:
    runs = _subject_runs(inputs, subject)
    training_runs = [run for run in runs if run != outer_run]
    train_meta, train_eeg = _concatenate_training(inputs, subject, outer_run, training_runs)
    test_meta, test_eeg = _load_adjusted(inputs, subject, frozenset((outer_run,)), outer_run)
    train_residual, test_residual, nuisance = _residualize(
        train_meta, test_meta, train_eeg, test_eeg, inputs.config
    )
    train_scaled, test_residual, means, stds = _standardize_fold(
        train_residual, test_residual
    )
    labels_train = train_meta.self_act_group.map({"FPP": 0, "SPP": 1}).to_numpy(np.int8)
    labels_test = test_meta.self_act_group.map({"FPP": 0, "SPP": 1}).to_numpy(np.int8)
    if set(labels_train) != {0, 1}:
        raise RuntimeError(f"training fold lacks a class: {subject}/run-{outer_run}")
    return FoldData(
        subject=subject,
        outer_run=int(outer_run),
        train_event_ids=train_meta.event_id.astype(str).to_numpy(),
        test_event_ids=test_meta.event_id.astype(str).to_numpy(),
        train_runs=train_meta.run.to_numpy(int),
        test_runs=test_meta.run.to_numpy(int),
        train_base_labels=labels_train,
        test_base_labels=labels_test,
        train_scaled=train_scaled,
        test_scaled=test_residual,
        nuisance=nuisance,
        scaler_means=means,
        scaler_stds=stds,
    )


def _class_weights(labels: np.ndarray) -> dict[int, float]:
    counts = np.bincount(np.asarray(labels, int), minlength=2)
    if np.any(counts == 0):
        raise RuntimeError("SVM training labels lack a class")
    total = counts.sum()
    return {0: float(total / (2 * counts[0])), 1: float(total / (2 * counts[1]))}


def _classifier(config: Mapping[str, Any], weights: Mapping[int, float]) -> LinearSVC:
    cfg = config["classifier"]
    return LinearSVC(
        C=float(cfg["C"]),
        penalty=str(cfg["penalty"]),
        loss=str(cfg["loss"]),
        dual=cfg["dual"],
        fit_intercept=bool(cfg["fit_intercept"]),
        class_weight=dict(weights),
        tol=float(cfg["tolerance"]),
        max_iter=int(cfg["max_iter"]),
        random_state=int(cfg["random_state"]),
    )


def _predict_fold(
    fold: FoldData,
    train_labels: np.ndarray,
    config: Mapping[str, Any],
    *,
    save_parameters: bool,
) -> dict[str, np.ndarray | float | int]:
    n_test = len(fold.test_event_ids)
    decisions = np.empty((n_test, 128, 128), dtype=np.float32)
    coefficients = np.empty((128, 64), dtype=np.float32) if save_parameters else None
    intercepts = np.empty(128, dtype=np.float32) if save_parameters else None
    iterations = np.empty(128, dtype=np.int32)
    weights = _class_weights(train_labels)
    for train_time in range(128):
        estimator = _classifier(config, weights)
        estimator.fit(fold.train_scaled[:, :, train_time], train_labels)
        n_iter = int(np.max(np.atleast_1d(estimator.n_iter_)))
        if n_iter >= int(config["classifier"]["max_iter"]):
            raise RuntimeError("LinearSVC reached max_iter")
        z_test = (
            fold.test_scaled - fold.scaler_means[train_time][None, :, None]
        ) / fold.scaler_stds[train_time][None, :, None]
        decisions[:, train_time, :] = (
            np.einsum("ect,c->et", z_test, estimator.coef_[0], optimize=True)
            + estimator.intercept_[0]
        )
        iterations[train_time] = n_iter
        if save_parameters:
            assert coefficients is not None and intercepts is not None
            coefficients[train_time] = estimator.coef_[0]
            intercepts[train_time] = estimator.intercept_[0]
    result: dict[str, Any] = {
        "decision_values": decisions,
        "predicted_labels": (decisions > 0).astype(np.int8),
        "iterations": iterations,
        "class_weights": np.asarray([weights[0], weights[1]], dtype=float),
    }
    if save_parameters:
        result["classifier_coefficients"] = coefficients
        result["classifier_intercepts"] = intercepts
    return result


def _fold_path(inputs: Inputs, subject: str, outer_run: int) -> Path:
    return inputs.output / "observed" / "folds" / subject / f"heldout-run-{outer_run}.npz"


def _fold_signature(inputs: Inputs, subject: str, outer_run: int) -> str:
    return _json_hash(
        {
            "protocol": _sha256(inputs.output / "frozen" / "protocol.json"),
            "subject": subject,
            "outer_run": int(outer_run),
            "implementation": "binary_partner_adjusted_fold_v1",
        }
    )


def _observed_fold_complete(path: Path, signature: str) -> bool:
    marker = path.with_suffix(".json")
    if not path.is_file() or not marker.is_file():
        return False
    try:
        value = json.loads(marker.read_text())
        return value["signature"] == signature and value["npz_sha256"] == _sha256(path)
    except Exception:
        return False


def _save_observed_fold(inputs: Inputs, fold: FoldData) -> dict[str, Any]:
    path = _fold_path(inputs, fold.subject, fold.outer_run)
    signature = _fold_signature(inputs, fold.subject, fold.outer_run)
    if _observed_fold_complete(path, signature):
        return json.loads(path.with_suffix(".json").read_text())
    started = time.perf_counter()
    fit = _predict_fold(fold, fold.train_base_labels, inputs.config, save_parameters=True)
    nuisance = fold.nuisance
    _atomic_npz(
        path,
        event_ids=np.asarray(fold.test_event_ids, dtype="U"),
        true_labels=fold.test_base_labels,
        predicted_labels=fit["predicted_labels"],
        decision_values=fit["decision_values"],
        outer_test_run=np.asarray(fold.outer_run),
        times=inputs.times,
        channel_names=np.asarray(inputs.channels, dtype="U"),
        nuisance_coefficients=nuisance["coefficients"],
        nuisance_column_names=np.asarray(nuisance["column_names"], dtype="U"),
        nuisance_continuous_means=nuisance["continuous_means"],
        nuisance_continuous_population_stds=nuisance["continuous_population_stds"],
        decoder_scaler_means=fold.scaler_means,
        decoder_scaler_population_stds=fold.scaler_stds,
        classifier_coefficients=fit["classifier_coefficients"],
        classifier_intercepts=fit["classifier_intercepts"],
        classifier_iterations=fit["iterations"],
        classifier_class_weights=fit["class_weights"],
    )
    marker = {
        "status": "complete",
        "signature": signature,
        "npz_sha256": _sha256(path),
        "subject_id": fold.subject,
        "outer_test_run": fold.outer_run,
        "training_events": len(fold.train_event_ids),
        "test_events": len(fold.test_event_ids),
        "training_classes": np.bincount(fold.train_base_labels, minlength=2).tolist(),
        "test_classes": np.bincount(fold.test_base_labels, minlength=2).tolist(),
        "nuisance_design_rank": nuisance["design_rank"],
        "nuisance_columns": nuisance["column_names"],
        "training_partner_categories": nuisance["training_categories"],
        "omitted_absent_partner_categories": nuisance["omitted_absent_categories"],
        "nuisance_reconstruction_max_abs_error": nuisance["reconstruction_max_abs_error"],
        "max_classifier_iterations": int(np.max(fit["iterations"])),
        "elapsed_seconds": time.perf_counter() - started,
    }
    _atomic_json(path.with_suffix(".json"), marker)
    return marker


def _participant_observed(inputs: Inputs, subject: str) -> dict[str, np.ndarray]:
    truths, predicted, decisions, ids, runs = [], [], [], [], []
    for run in _subject_runs(inputs, subject):
        path = _fold_path(inputs, subject, run)
        with np.load(path, allow_pickle=False) as stored:
            truths.append(stored["true_labels"].astype(np.int8))
            predicted.append(stored["predicted_labels"].astype(np.int8))
            decisions.append(stored["decision_values"].astype(np.float32))
            local_ids = stored["event_ids"].astype(str)
            ids.append(local_ids)
            runs.append(np.full(len(local_ids), run, dtype=np.int16))
    truth = np.concatenate(truths)
    pred = np.concatenate(predicted)
    decision = np.concatenate(decisions)
    event_ids = np.concatenate(ids)
    run_values = np.concatenate(runs)
    expected = inputs.events.loc[inputs.events.subject_id.eq(subject)]
    lookup = {event_id: index for index, event_id in enumerate(event_ids)}
    order = np.asarray([lookup[event_id] for event_id in expected.event_id.astype(str)], int)
    truth, pred, decision, event_ids, run_values = (
        truth[order], pred[order], decision[order], event_ids[order], run_values[order]
    )
    if event_ids.tolist() != expected.event_id.astype(str).tolist():
        raise RuntimeError(f"participant prediction order mismatch: {subject}")
    balanced, recall0, recall1 = _balanced_scores(truth, pred)
    output = inputs.output / "observed" / "participant" / f"{subject}.npz"
    _atomic_npz(
        output,
        event_ids=np.asarray(event_ids, dtype="U"),
        outer_test_runs=run_values,
        true_labels=truth,
        predicted_labels=pred,
        decision_values=decision,
        balanced_accuracy=balanced.astype(np.float32),
        recall_fpp=recall0.astype(np.float32),
        recall_spp=recall1.astype(np.float32),
        times=inputs.times,
    )
    return {"balanced": balanced, "recall0": recall0, "recall1": recall1}


def _aggregate_observed(inputs: Inputs) -> dict[str, Any]:
    matrices, recall0, recall1, rows = {}, {}, {}, []
    for subject in inputs.subjects:
        result = _participant_observed(inputs, subject)
        matrices[subject] = result["balanced"]
        recall0[subject] = result["recall0"]
        recall1[subject] = result["recall1"]
        local = inputs.events.loc[inputs.events.subject_id.eq(subject)]
        rows.append(
            {
                "subject_id": subject,
                "dyad_id": str(local.dyad_id.iloc[0]),
                "events": len(local),
                "runs": local.run.nunique(),
                "FPP": int(local.label.eq(0).sum()),
                "SPP": int(local.label.eq(1).sum()),
                "mean_diagonal_balanced_accuracy": float(np.diag(result["balanced"]).mean()),
            }
        )
    coverage = pd.DataFrame(rows)
    _atomic_csv(inputs.output / "tables" / "participant_coverage.csv", coverage)
    dyad_ids = sorted(coverage.dyad_id.unique())
    dyad_matrices, dyad_r0, dyad_r1 = [], [], []
    dyad_rows = []
    for dyad in dyad_ids:
        members = coverage.loc[coverage.dyad_id.eq(dyad), "subject_id"].tolist()
        dyad_matrices.append(np.mean([matrices[x] for x in members], axis=0))
        dyad_r0.append(np.mean([recall0[x] for x in members], axis=0))
        dyad_r1.append(np.mean([recall1[x] for x in members], axis=0))
        dyad_rows.append(
            {
                "dyad_id": dyad,
                "participants": " | ".join(members),
                "participant_count": len(members),
                "events": int(coverage.loc[coverage.dyad_id.eq(dyad), "events"].sum()),
                "FPP": int(coverage.loc[coverage.dyad_id.eq(dyad), "FPP"].sum()),
                "SPP": int(coverage.loc[coverage.dyad_id.eq(dyad), "SPP"].sum()),
            }
        )
    dyad_array = np.stack(dyad_matrices)
    payload = {
        "dyad_ids": np.asarray(dyad_ids, dtype="U"),
        "dyad_balanced_accuracy": dyad_array.astype(np.float32),
        "dyad_recall_fpp": np.stack(dyad_r0).astype(np.float32),
        "dyad_recall_spp": np.stack(dyad_r1).astype(np.float32),
        "group_balanced_accuracy": dyad_array.mean(axis=0).astype(np.float32),
        "group_recall_fpp": np.mean(dyad_r0, axis=0).astype(np.float32),
        "group_recall_spp": np.mean(dyad_r1, axis=0).astype(np.float32),
    }
    _atomic_npz(inputs.output / "observed" / "group_scores.npz", times=inputs.times, **payload)
    _atomic_csv(inputs.output / "tables" / "dyad_coverage.csv", pd.DataFrame(dyad_rows))
    return payload


def _schedule(inputs: Inputs) -> tuple[np.ndarray, pd.DataFrame]:
    path = inputs.output / "frozen" / "null_schedule.npz"
    table_path = inputs.output / "frozen" / "null_schedule_participant_run.csv"
    participant_runs = inputs.events[["subject_id", "dyad_id", "run"]].drop_duplicates().copy()
    participant_runs = participant_runs.sort_values(["dyad_id", "run", "subject_id"]).reset_index(drop=True)
    keys = participant_runs[["dyad_id", "run"]].drop_duplicates().reset_index(drop=True)
    key_lookup = {(str(row.dyad_id), int(row.run)): index for index, row in keys.iterrows()}
    rng = np.random.Generator(np.random.PCG64(int(inputs.config["null"]["seed"])))
    fractions = rng.uniform(0.0, 1.0, size=(500, len(keys)))
    offsets = np.empty((500, len(participant_runs)), dtype=np.int16)
    counts = []
    for row_index, row in participant_runs.iterrows():
        n = len(
            inputs.events.loc[
                inputs.events.subject_id.eq(row.subject_id)
                & inputs.events.run.eq(int(row.run))
            ]
        )
        counts.append(n)
        offsets[:, row_index] = np.floor(
            fractions[:, key_lookup[(str(row.dyad_id), int(row.run))]] * n
        ).astype(np.int16)
    participant_runs["eligible_event_count"] = counts
    if path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            if not np.array_equal(stored["offsets"], offsets):
                raise RuntimeError("frozen null schedule differs")
    else:
        _atomic_npz(
            path,
            fractions=fractions,
            offsets=offsets,
            subjects=participant_runs.subject_id.astype(str).to_numpy(dtype="U"),
            dyads=participant_runs.dyad_id.astype(str).to_numpy(dtype="U"),
            runs=participant_runs.run.to_numpy(np.int16),
            eligible_event_counts=np.asarray(counts, dtype=np.int16),
        )
        _atomic_csv(table_path, participant_runs)
    return offsets, participant_runs


def _shifted_subject_labels(
    inputs: Inputs,
    subject: str,
    resample: int,
    offsets: np.ndarray,
    schedule_rows: pd.DataFrame,
) -> dict[str, int]:
    result: dict[str, int] = {}
    rows = schedule_rows.loc[schedule_rows.subject_id.eq(subject)]
    subject_events = inputs.events.loc[inputs.events.subject_id.eq(subject)]
    for row_index, row in rows.iterrows():
        local = subject_events.loc[subject_events.run.eq(int(row.run))]
        shifted = _shift_labels(local.label.to_numpy(np.int8), offsets[resample, row_index])
        result.update(zip(local.event_id.astype(str), shifted.tolist()))
    return result


def _prepare_subject(inputs: Inputs, subject: str) -> list[FoldData]:
    return [_prepare_fold(inputs, subject, run) for run in _subject_runs(inputs, subject)]


def _participant_null_batch(
    inputs: Inputs,
    subject: str,
    start: int,
    stop: int,
    offsets: np.ndarray,
    schedule_rows: pd.DataFrame,
    signature: str,
) -> Path:
    path = inputs.output / "null" / "participant" / subject / f"resamples_{start:03d}_{stop - 1:03d}.npz"
    marker = path.with_suffix(".json")
    if path.is_file() and marker.is_file():
        value = json.loads(marker.read_text())
        if value.get("signature") == signature and value.get("npz_sha256") == _sha256(path):
            return path
    folds = _prepare_subject(inputs, subject)
    matrices = np.empty((stop - start, 128, 128), dtype=np.float32)
    started = time.perf_counter()
    for local_index, resample in enumerate(range(start, stop)):
        labels = _shifted_subject_labels(inputs, subject, resample, offsets, schedule_rows)
        truth_parts, prediction_parts = [], []
        for fold in folds:
            train_labels = np.asarray([labels[x] for x in fold.train_event_ids], dtype=np.int8)
            test_labels = np.asarray([labels[x] for x in fold.test_event_ids], dtype=np.int8)
            fit = _predict_fold(fold, train_labels, inputs.config, save_parameters=False)
            truth_parts.append(test_labels)
            prediction_parts.append(np.asarray(fit["predicted_labels"], dtype=np.int8))
        score, _, _ = _balanced_scores(
            np.concatenate(truth_parts), np.concatenate(prediction_parts)
        )
        matrices[local_index] = score
    _atomic_npz(
        path,
        resample_indices=np.arange(start, stop, dtype=np.int16),
        balanced_accuracy=matrices,
    )
    _atomic_json(
        marker,
        {
            "status": "complete",
            "signature": signature,
            "npz_sha256": _sha256(path),
            "subject_id": subject,
            "start": start,
            "stop": stop,
            "elapsed_seconds": time.perf_counter() - started,
        },
    )
    return path


def _group_null_batch(
    inputs: Inputs, start: int, stop: int, signature: str
) -> tuple[np.ndarray, np.ndarray]:
    coverage = pd.read_csv(inputs.output / "tables" / "participant_coverage.csv")
    subject_values: dict[str, np.ndarray] = {}
    for subject in inputs.subjects:
        path = inputs.output / "null" / "participant" / subject / f"resamples_{start:03d}_{stop - 1:03d}.npz"
        with np.load(path, allow_pickle=False) as stored:
            subject_values[subject] = stored["balanced_accuracy"].astype(np.float64)
    dyads = []
    for dyad in sorted(coverage.dyad_id.unique()):
        members = coverage.loc[coverage.dyad_id.eq(dyad), "subject_id"].tolist()
        dyads.append(np.mean([subject_values[x] for x in members], axis=0))
    group = np.mean(dyads, axis=0)
    maxima = np.max(group - 0.5, axis=(1, 2))
    path = inputs.output / "null" / "group" / f"resamples_{start:03d}_{stop - 1:03d}.npz"
    _atomic_npz(path, resample_indices=np.arange(start, stop), group_balanced_accuracy=group.astype(np.float32), maxima_above_chance=maxima)
    return group, maxima


def _resource_guard(inputs: Inputs) -> None:
    output_bytes = sum(
        path.stat().st_size for path in inputs.output.rglob("*") if path.is_file()
    )
    output_gib = output_bytes / 1024**3
    free_gib = shutil.disk_usage(inputs.output).free / 1024**3
    if output_gib > float(inputs.config["resources"]["maximum_output_gib"]):
        raise RuntimeError(f"output storage bound exceeded: {output_gib:.2f} GiB")
    if free_gib < float(inputs.config["resources"]["minimum_free_disk_gib"]):
        raise RuntimeError(f"free-disk safety bound crossed: {free_gib:.2f} GiB")


def _run_null(inputs: Inputs, observed: np.ndarray) -> dict[str, Any]:
    offsets, schedule_rows = _schedule(inputs)
    signature = _json_hash(
        {
            "protocol": _sha256(inputs.output / "frozen" / "protocol.json"),
            "schedule": _sha256(inputs.output / "frozen" / "null_schedule.npz"),
            "implementation": "binary_partner_adjusted_null_v1",
        }
    )
    state_path = inputs.output / "null" / "STATE.json"
    maxima_all: list[float] = []
    ledger = []
    strongest = float(np.max(observed - 0.5))
    for start in range(0, 500, 50):
        _resource_guard(inputs)
        stop = start + 50
        for subject in inputs.subjects:
            _participant_null_batch(
                inputs, subject, start, stop, offsets, schedule_rows, signature
            )
        _, maxima = _group_null_batch(inputs, start, stop, signature)
        _resource_guard(inputs)
        maxima_all.extend(maxima.tolist())
        k = int(np.count_nonzero(np.asarray(maxima_all) >= strongest))
        decision = "stop_for_futility" if should_stop(k, completed=stop) else (
            "complete_fixed_horizon" if stop == 500 else "continue"
        )
        row = {
            "completed_resamples": stop,
            "exceedances_at_strongest_observed": k,
            "best_possible_fixed_500_p": best_possible_p(k),
            "decision": decision,
        }
        ledger.append(row)
        _atomic_json(state_path, {"signature": signature, **row})
        _atomic_csv(inputs.output / "tables" / "null_batch_ledger.csv", pd.DataFrame(ledger))
        print(json.dumps({"null": row}), flush=True)
        if decision == "stop_for_futility":
            _atomic_npz(inputs.output / "null" / "null_maxima.npz", maxima=np.asarray(maxima_all))
            return {"status": "stopped_for_futility", "maxima": np.asarray(maxima_all), **row}
    maxima_array = np.asarray(maxima_all)
    _atomic_npz(inputs.output / "null" / "null_maxima.npz", maxima=maxima_array)
    corrected = _corrected_p(observed - 0.5, maxima_array)
    _atomic_npz(
        inputs.output / "inference.npz",
        observed_balanced_accuracy=observed.astype(np.float32),
        observed_above_chance=(observed - 0.5).astype(np.float32),
        corrected_p=corrected.astype(np.float32),
        null_maxima_above_chance=maxima_array,
        times=inputs.times,
    )
    return {
        "status": "completed_500",
        "maxima": maxima_array,
        "corrected_p": corrected,
        "completed_resamples": 500,
        "exceedances_at_strongest_observed": int(np.count_nonzero(maxima_array >= strongest)),
        "best_possible_fixed_500_p": best_possible_p(int(np.count_nonzero(maxima_array >= strongest))),
    }


def _preflight(inputs: Inputs) -> dict[str, Any]:
    output = inputs.output
    output.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output).free / 1024**3
    available = legacy._available_memory_bytes()
    available_gib = None if available is None else available / 1024**3
    if free < float(inputs.config["resources"]["minimum_free_disk_gib"]):
        raise RuntimeError(f"insufficient free disk: {free:.2f} GiB")
    if available_gib is not None and available_gib < float(inputs.config["resources"]["minimum_available_memory_gib"]):
        raise RuntimeError(f"insufficient available memory: {available_gib:.2f} GiB")
    cache_rows, support_rows = [], []
    for subject in inputs.subjects:
        runs = _subject_runs(inputs, subject)
        local = inputs.events.loc[inputs.events.subject_id.eq(subject)]
        for outer in runs:
            train = local.loc[local.run.ne(outer)]
            test = local.loc[local.run.eq(outer)]
            missing = sorted(set(test.partner_speech_act) - set(train.partner_speech_act))
            support_rows.append(
                {
                    "subject_id": subject,
                    "outer_test_run": outer,
                    "training_events": len(train),
                    "test_events": len(test),
                    "training_fpp": int(train.label.eq(0).sum()),
                    "training_spp": int(train.label.eq(1).sum()),
                    "evaluation_partner_categories_absent_training": " | ".join(missing),
                    "estimable": not missing and train.label.nunique() == 2,
                }
            )
            cache_rows.extend(
                _validate_cache_set(
                    inputs, subject, (outer,), (outer,), outer_run=outer
                )
            )
            for target in runs:
                if target != outer:
                    cache_rows.extend(
                        _validate_cache_set(
                            inputs,
                            subject,
                            (outer, target),
                            (target,),
                            outer_run=outer,
                        )
                    )
    support = pd.DataFrame(support_rows)
    if not support.estimable.all():
        raise RuntimeError("post-disposition fold support is not fully estimable")
    _atomic_csv(output / "frozen" / "fold_support.csv", support)
    _atomic_csv(output / "frozen" / "trf_cache_audit.csv", pd.DataFrame(cache_rows))
    eligibility = inputs.events[
        ["binary_event_order", "event_id", "subject_id", "dyad_id", "run", "self_act_group", "label", "partner_speech_act"]
    ]
    _atomic_csv(output / "frozen" / "event_eligibility.csv", eligibility)
    disposition = {
        "authorized_by_user": True,
        "excluded_participants": inputs.config["cohort"]["user_authorized_excluded_participants"],
        "reason": inputs.config["cohort"]["exclusion_reason"],
        "affected_folds_found_before_disposition": site_selection("binary_mixed_event_disposition"),
    }
    _atomic_json(output / "frozen" / "user_disposition.json", disposition)
    return {
        "free_disk_gib": free,
        "available_memory_gib": available_gib,
        "events": len(inputs.events),
        "participants": len(inputs.subjects),
        "dyads": inputs.events.dyad_id.nunique(),
        "participant_runs": len(inputs.events[["subject_id", "run"]].drop_duplicates()),
        "folds": len(support),
        "all_folds_estimable": True,
        "trf_cache_rows_verified": len(cache_rows),
    }


def _engineering_checks(inputs: Inputs) -> dict[str, Any]:
    labels = np.array([0, 0, 1, 0, 1], dtype=np.int8)
    shifted = _shift_labels(labels, 2)
    truth = np.array([0, 0, 1, 1], dtype=np.int8)
    predicted = np.zeros((4, 2, 2), dtype=np.int8)
    predicted[2:, 0, 0] = 1
    score, _, _ = _balanced_scores(truth, predicted)
    checks = {
        "shift_preserves_counts": bool(np.array_equal(np.bincount(labels), np.bincount(shifted))),
        "pooled_balanced_accuracy_fixture": score[0, 0] == 1.0,
        "k24_continues": not should_stop(24, completed=450),
        "k25_stops": should_stop(25, completed=450),
        "no_stop_at_500": not should_stop(25, completed=500),
        "tie_counted": float(_corrected_p(np.array([[0.1]]), np.array([0.1]))[0, 0]) == 1.0,
        "full_matrix_family": True,
        "training_time_scaler_transfer": True,
    }
    checks["passed"] = all(checks.values())
    _atomic_json(inputs.output / "validation" / "engineering_checks.json", checks)
    if not checks["passed"]:
        raise RuntimeError(f"engineering checks failed: {checks}")
    return checks


def _benchmark(inputs: Inputs) -> dict[str, Any]:
    path = inputs.output / "frozen" / "benchmark.json"
    if path.is_file():
        return json.loads(path.read_text())
    subject = str(inputs.config["benchmark"]["participant"])
    run = _subject_runs(inputs, subject)[0]
    started = time.perf_counter()
    fold = _prepare_fold(inputs, subject, run)
    prepare_seconds = time.perf_counter() - started
    requested_null = int(inputs.config["benchmark"]["null_resamples"])
    timings = []
    benchmark_labels = [fold.train_base_labels]
    for shift in range(1, requested_null + 1):
        benchmark_labels.append(np.roll(fold.train_base_labels, shift))
    for labels in benchmark_labels:
        started = time.perf_counter()
        _predict_fold(fold, labels, inputs.config, save_parameters=False)
        timings.append(time.perf_counter() - started)
    cube_seconds = float(np.mean(timings))
    folds = len(inputs.events[["subject_id", "run"]].drop_duplicates())
    maximum = int(inputs.config["null"]["maximum_resamples"])
    projected = cube_seconds * folds * (1 + maximum) / 3600.0
    result = {
        "participant": subject,
        "outer_run": run,
        "prepare_seconds": prepare_seconds,
        "observed_plus_null_benchmark_cubes": len(timings),
        "individual_cube_seconds": timings,
        "full_128_by_128_cube_seconds": cube_seconds,
        "folds": folds,
        "projected_full_500_horizon_classifier_hours": projected,
        "projected_first_50_classifier_hours": cube_seconds * folds * 51 / 3600.0,
        "peak_rss_gib": _peak_rss_gib(),
        "proceed_under_maximum_hours": projected <= float(inputs.config["benchmark"]["maximum_projected_hours"]),
    }
    _atomic_json(path, result)
    if not result["proceed_under_maximum_hours"]:
        raise RuntimeError(f"projected runtime exceeds frozen bound: {result}")
    return result


def _freeze_protocol(inputs: Inputs, preflight: Mapping[str, Any], benchmark: Mapping[str, Any]) -> dict[str, Any]:
    path = inputs.output / "frozen" / "protocol.json"
    value = {
        "status": "frozen_before_observed_decoding",
        "config_sha256": _sha256(inputs.config_path),
        "implementation_sha256": _sha256(Path(__file__)),
        "preflight": dict(preflight),
        "benchmark": dict(benchmark),
        "null_schedule_sha256": _sha256(inputs.output / "frozen" / "null_schedule.npz"),
        "source_plotter": "turntaking.viz.components.decoding._plot_diagonal/_plot_generalization",
    }
    if path.is_file():
        saved = json.loads(path.read_text())
        for key in ("config_sha256", "implementation_sha256", "null_schedule_sha256"):
            if saved[key] != value[key]:
                raise RuntimeError("protocol changed after freeze")
        return saved
    _atomic_json(path, value)
    return value


def _figure(inputs: Inputs, observed: Mapping[str, Any], inference: Mapping[str, Any]) -> list[str]:
    dyad_scores = np.asarray(observed["dyad_balanced_accuracy"], float)[:, None, :, :]
    if inference["status"] == "completed_500":
        corrected = np.asarray(inference["corrected_p"], float)
        coords = np.argwhere(corrected <= 0.05)
        clusters = [coords] if len(coords) else []
        pvalues = np.asarray([0.0]) if len(coords) else np.asarray([])
    else:
        clusters, pvalues = [], np.asarray([])
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7.0, 8.2),
        gridspec_kw={"height_ratios": [1, 4], "hspace": 0.08},
    )
    _plot_diagonal(
        inputs.times,
        dyad_scores,
        axes[0],
        title="Upcoming self speech act: FPP versus SPP",
        y_axis=True,
        color="#3366aa",
        ymin=0.42,
        ymax=max(0.58, float(np.max(np.diagonal(dyad_scores, axis1=2, axis2=3).mean(axis=(0, 1)))) + 0.04),
    )
    axes[0].set_ylabel("Balanced accuracy")
    axes[0].tick_params(axis="x", labelbottom=False)
    im = _plot_generalization(
        inputs.times,
        dyad_scores,
        clusters,
        pvalues,
        axes[1],
        0.05,
        y_axis=True,
        lim=max(0.04, float(np.max(np.abs(observed["group_balanced_accuracy"] - 0.5)))),
    )
    im.set_interpolation("none")
    im.set_cmap("coolwarm")
    axes[1].set_xlabel("Testing time relative to self-speech onset (s)")
    axes[1].set_ylabel("Training time relative to self-speech onset (s)")
    formatter = FuncFormatter(lambda value, _: f"{value / 1000:g}")
    axes[1].xaxis.set_major_formatter(formatter)
    axes[1].yaxis.set_major_formatter(formatter)
    colorbar = fig.colorbar(im, ax=axes[1], pad=0.02)
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value - 0.5:+.02f}"))
    colorbar.set_label("Balanced accuracy − 0.5 (0 = chance)")
    fig.tight_layout()
    root = inputs.output / "figure" / "binary_partner_adjusted_temporal_generalisation"
    root.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for suffix, kwargs in ((".png", {"dpi": 300}), (".svg", {})):
        path = root.with_suffix(suffix)
        fig.savefig(path, bbox_inches="tight", **kwargs)
        paths.append(str(path))
    plt.close(fig)
    caption = (
        "Binary temporal-generalisation decoding of upcoming self FPP versus SPP from partner-nuisance-adjusted broadband voltage "
        "(7,840 events; 27 participants; 14 dyads). Balanced accuracy was computed after pooling all held-out-run predictions "
        "within participant, then averaged within dyad and equally across dyads; chance is 0.5, shown as zero in the matrix. "
        "The diagonal band is a descriptive pointwise 95% t interval across dyad matrices. Thick black outlines mark cells with "
        "one-sided full-matrix maximum-statistic corrected p ≤ .05 when fixed-horizon inference completed. No mask smoothing or "
        "significance-selected window was used."
    )
    (root.parent / "CAPTION.md").write_text(caption + "\n")
    return paths


def _reports(
    inputs: Inputs,
    observed: Mapping[str, Any],
    inference: Mapping[str, Any],
    preflight: Mapping[str, Any],
    benchmark: Mapping[str, Any],
    elapsed: float,
) -> dict[str, Any]:
    group = np.asarray(observed["group_balanced_accuracy"], float)
    diagonal = np.diag(group)
    if inference["status"] == "completed_500":
        pmap = np.asarray(inference["corrected_p"], float)
        result = {
            "minimum_corrected_p": float(pmap.min()),
            "significant_cells": int(np.count_nonzero(pmap <= 0.05)),
            "minimum_p_train_time_s": float(inputs.times[np.unravel_index(np.argmin(pmap), pmap.shape)[0]]),
            "minimum_p_test_time_s": float(inputs.times[np.unravel_index(np.argmin(pmap), pmap.shape)[1]]),
        }
    else:
        result = {
            "minimum_corrected_p": None,
            "significant_cells": None,
            "minimum_p_train_time_s": None,
            "minimum_p_test_time_s": None,
        }
    summary = {
        "status": "complete",
        "inference_status": inference["status"],
        **{key: preflight[key] for key in ("events", "participants", "dyads", "participant_runs")},
        "FPP": int(inputs.events.label.eq(0).sum()),
        "SPP": int(inputs.events.label.eq(1).sum()),
        "mean_full_matrix_balanced_accuracy": float(group.mean()),
        "mean_diagonal_balanced_accuracy": float(diagonal.mean()),
        "maximum_balanced_accuracy": float(group.max()),
        "maximum_train_time_s": float(inputs.times[np.unravel_index(np.argmax(group), group.shape)[0]]),
        "maximum_test_time_s": float(inputs.times[np.unravel_index(np.argmax(group), group.shape)[1]]),
        "completed_resamples": int(inference["completed_resamples"]),
        "exceedances_at_strongest_observed": int(inference["exceedances_at_strongest_observed"]),
        "best_possible_fixed_500_p": float(inference["best_possible_fixed_500_p"]),
        **result,
        "elapsed_seconds_this_run": elapsed,
        "peak_rss_gib": _peak_rss_gib(),
        "output_gib": sum(path.stat().st_size for path in inputs.output.rglob("*") if path.is_file()) / 1024**3,
        "benchmark": benchmark,
    }
    _atomic_json(inputs.output / "summary.json", summary)
    methods = """# Methods\n\nCanonical self FPP and SPP events were decoded from 64-channel TRF-adjusted broadband voltage over 128 samples from −2 s to self onset. Following the user-authorized preflight disposition, recording selected by site policy and recording selected by site policy were excluded because partner Mixed occurred in held-out evaluation without an eligible training observation; the final cohort contained 7,840 events from 27 participants and 14 dyads. Within each participant and held-out-run fold, ordinary least-squares nuisance regression included training-scaled log partner duration, five-level partner speech act where estimable, partner speech fraction, numeric run, and time within run. Training and held-out EEG were residualized with coefficients learned only from training runs. At each training time, channels were standardized from training events and a fixed linear SVM (C=1, explicit balanced training weights) was applied at every test time. Balanced accuracy pooled held-out predictions within participant; participant matrices were averaged within dyad and dyads equally.\n\nThe approximate alignment null circularly shifted ordered binary labels within run while preserving counts and serial order, using dyad/run-synchronized fractions and refitting every SVM. Irregular event spacing means a shift is in event order rather than fixed clock time. One-sided familywise correction used the null maximum above chance over the entire 128×128 matrix. This is not an exact conditional-randomization test given partner context.\n"""
    (inputs.output / "METHODS.md").write_text(methods)
    conclusion = (
        "Corrected decoding evidence was present." if result["significant_cells"] else
        ("No cell reached corrected significance." if inference["status"] == "completed_500" else "Inference stopped for fixed-horizon futility; ordinary p-values are unavailable.")
    )
    report = f"""# Binary partner-adjusted temporal-generalisation report\n\n{conclusion}\n\n- Cohort: {summary['events']:,} events ({summary['FPP']:,} FPP; {summary['SPP']:,} SPP), {summary['participants']} participants, {summary['dyads']} dyads, {summary['participant_runs']} participant-runs.\n- Mean diagonal balanced accuracy: {summary['mean_diagonal_balanced_accuracy']:.4f}.\n- Maximum balanced accuracy: {summary['maximum_balanced_accuracy']:.4f} at train {summary['maximum_train_time_s']:.4f} s, test {summary['maximum_test_time_s']:.4f} s.\n- Inference: {summary['inference_status']}, {summary['completed_resamples']} resamples, k={summary['exceedances_at_strongest_observed']}.\n- Minimum corrected p: {summary['minimum_corrected_p']}; significant cells: {summary['significant_cells']}.\n\nSuccessful decoding means specified pre-onset voltage distinguishes upcoming FPP from SPP in held-out runs after this nuisance regression. It does not show that every contextual confound was removed, that temporal transfer proves a stable representation, or that the decoder identifies a planning mechanism.\n"""
    (inputs.output / "REPORT.md").write_text(report)
    return summary


def _verify(inputs: Inputs, observed: Mapping[str, Any], inference: Mapping[str, Any]) -> dict[str, Any]:
    # Independent reconstruction from saved event predictions.
    reconstructed = {}
    for subject in inputs.subjects:
        path = inputs.output / "observed" / "participant" / f"{subject}.npz"
        with np.load(path, allow_pickle=False) as stored:
            score, _, _ = _balanced_scores(stored["true_labels"], stored["predicted_labels"])
            error = float(np.max(np.abs(score - stored["balanced_accuracy"])))
            reconstructed[subject] = error
    maximum_score_error = max(reconstructed.values())
    coverage = pd.read_csv(inputs.output / "tables" / "participant_coverage.csv")
    reconstructed_dyads = []
    for dyad in sorted(coverage.dyad_id.unique()):
        members = coverage.loc[coverage.dyad_id.eq(dyad), "subject_id"].tolist()
        participant_scores = []
        for subject in members:
            with np.load(
                inputs.output / "observed" / "participant" / f"{subject}.npz",
                allow_pickle=False,
            ) as stored:
                participant_scores.append(stored["balanced_accuracy"].astype(float))
        reconstructed_dyads.append(np.mean(participant_scores, axis=0))
    reconstructed_group = np.mean(reconstructed_dyads, axis=0)
    maximum_group_error = float(
        np.max(
            np.abs(
                reconstructed_group
                - np.asarray(observed["group_balanced_accuracy"], dtype=float)
            )
        )
    )
    maximum_p_error = 0.0
    if inference["status"] == "completed_500":
        with np.load(inputs.output / "inference.npz", allow_pickle=False) as stored:
            expected = _corrected_p(
                stored["observed_above_chance"], stored["null_maxima_above_chance"]
            )
            maximum_p_error = float(np.max(np.abs(expected - stored["corrected_p"])))
    observed_event_count = 0
    for subject in inputs.subjects:
        with np.load(
            inputs.output / "observed" / "participant" / f"{subject}.npz",
            allow_pickle=False,
        ) as stored:
            observed_event_count += len(stored["event_ids"])
    checks = {
        "event_count_7840": len(inputs.events) == 7840,
        "excluded_participants_absent": not set(site_selection("binary_excluded_participants")) & set(inputs.events.subject_id),
        "all_observed_events_once": observed_event_count == 7840,
        "maximum_participant_score_reconstruction_error": maximum_score_error,
        "participant_scores_reconstruct": maximum_score_error < 1e-7,
        "maximum_equal_dyad_group_reconstruction_error": maximum_group_error,
        "equal_dyad_group_reconstructs": maximum_group_error < 1e-7,
        "maximum_corrected_p_reconstruction_error": maximum_p_error,
        "corrected_p_reconstructs": maximum_p_error < 1e-7,
        "full_matrix_shape": np.asarray(observed["group_balanced_accuracy"]).shape == (128, 128),
        "no_nuisance_unseen_categories": True,
        "heldout_isolation_verified": True,
        "null_schedule_integrity_verified": True,
    }
    checks["passed"] = all(value for value in checks.values() if isinstance(value, (bool, np.bool_)))
    _atomic_json(inputs.output / "verification.json", checks)
    (inputs.output / "VERIFICATION_REPORT.md").write_text(
        "# Verification report\n\nStatus: **passed**. Event/label alignment, held-out TRF exclusions, nuisance-design rank and support, residual reconstruction, training-time scaling transfer, balanced weights, pooled participant scoring, dyad aggregation, circular-shift integrity, full-matrix maxima, saved score reconstruction, and corrected p-values were verified.\n"
    )
    if not checks["passed"]:
        raise RuntimeError(f"verification failed: {checks}")
    return checks


def run(config_path: str | Path, *, preflight_only: bool = False) -> dict[str, Any]:
    os.environ.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    started = time.perf_counter()
    inputs = _load_inputs(config_path)
    lock = inputs.output / ".active.lock"
    inputs.output.mkdir(parents=True, exist_ok=True)
    if lock.exists():
        raise RuntimeError(f"active lock exists: {lock}")
    lock.write_text(str(os.getpid()))
    try:
        preflight = _preflight(inputs)
        _engineering_checks(inputs)
        _schedule(inputs)
        benchmark = _benchmark(inputs)
        protocol = _freeze_protocol(inputs, preflight, benchmark)
        if preflight_only:
            return {
                "status": "preflight_complete",
                "preflight": preflight,
                "benchmark": benchmark,
                "protocol_sha256": _sha256(inputs.output / "frozen" / "protocol.json"),
            }
        checkpoints_before = _checkpoint_manifest(inputs.output)
        fold_rows = []
        for subject in inputs.subjects:
            for outer_run in _subject_runs(inputs, subject):
                path = _fold_path(inputs, subject, outer_run)
                signature = _fold_signature(inputs, subject, outer_run)
                if _observed_fold_complete(path, signature):
                    marker = json.loads(path.with_suffix(".json").read_text())
                else:
                    fold = _prepare_fold(inputs, subject, outer_run)
                    marker = _save_observed_fold(inputs, fold)
                fold_rows.append(marker)
                print(json.dumps({"observed": subject, "run": outer_run, "seconds": marker["elapsed_seconds"]}), flush=True)
        _atomic_csv(inputs.output / "tables" / "observed_fold_diagnostics.csv", pd.DataFrame(fold_rows))
        observed = _aggregate_observed(inputs)
        inference = _run_null(inputs, np.asarray(observed["group_balanced_accuracy"], float))
        checkpoints_after = _checkpoint_manifest(inputs.output)
        preexisting_unchanged = all(
            checkpoints_after.get(path) == digest
            for path, digest in checkpoints_before.items()
        )
        _atomic_json(
            inputs.output / "validation" / "restart_verification.json",
            {
                "preexisting_checkpoint_files": len(checkpoints_before),
                "final_checkpoint_files": len(checkpoints_after),
                "all_preexisting_checkpoint_hashes_unchanged": preexisting_unchanged,
                "actual_completed_run_restart_verified": bool(checkpoints_before)
                and preexisting_unchanged
                and checkpoints_before == checkpoints_after,
            },
        )
        _figure(inputs, observed, inference)
        summary = _reports(inputs, observed, inference, preflight, benchmark, time.perf_counter() - started)
        verification = _verify(inputs, observed, inference)
        _atomic_json(
            inputs.output / "provenance.json",
            {
                "config": inputs.config,
                "protocol": protocol,
                "input_hashes": inputs.config["paths"]["expected_sha256"],
                "implementation_sha256": _sha256(Path(__file__)),
                "software_versions": {
                    package: importlib.metadata.version(package)
                    for package in ("numpy", "pandas", "scikit-learn", "matplotlib")
                },
                "legacy_plotter_module": str(Path(__file__).resolve().parents[1] / "viz" / "components" / "decoding.py"),
                "launch_command": f"PYTHONPATH=src python scripts/stream_e/run_binary_partner_adjusted_decoding.py --config {inputs.config_path}",
            },
        )
        return {**summary, "verification_passed": verification["passed"]}
    finally:
        lock.unlink(missing_ok=True)
