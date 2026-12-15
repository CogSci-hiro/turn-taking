"""Reviewer 1 Comment 2 conversational-state sensitivity analysis.

The implementation keeps the revised-primary event sample, scaling, target
restrictions, subject-intercept marginalisation, and dyad-cluster WCR-S
inference.  Only the frozen fixed-effect design changes: conversational state
and recent partner-offset history are evaluated at each EEG sample.
"""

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
import patsy

from turntaking.release.contract import step1_epoch_directory, verify_source_product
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
from .revised_primary_lmeeeg import (
    CONTINUOUS,
    LEVELS,
    SIGNALS,
    TARGETS,
    _best_possible_p,
    _decode,
    _final_p,
    _positive_tfce,
    _prepare_tfce_adjacency,
    _tree_hash,
    _variable_types,
    _wald_statistic,
    _wcrs_bootstrap,
    _wcrs_prepare,
    should_stop_for_futility,
)


ROLE = "r1c2_conversational_state_sensitivity"
STATE_NAMES = ("partner_only", "self_only", "both", "neither")
STATE_CODES = {name: index for index, name in enumerate(STATE_NAMES)}
NUISANCE_NAMES = (
    "state_self_only",
    "state_both",
    "state_neither",
    "offset_spline_1",
    "offset_spline_2",
    "offset_spline_3",
    "no_previous_offset",
)
EXPECTED_COUNTS = {"events": 12017, "participants": 31, "participant_runs": 243, "dyads": 17}


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, compression="gzip" if path.suffix == ".gz" else None)
    os.replace(temporary, path)


def _hash_check(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"{label} hash mismatch: {actual}")
    return actual


def _paths(config: Mapping[str, Any]) -> dict[str, Path]:
    step = Path(config["inputs"]["step1_manifest"])
    handoff = Path(config["inputs"]["partner_handoff"])
    step_value = json.loads(step.read_text())
    handoff_value = json.loads(handoff.read_text())
    epoch_root = step1_epoch_directory(step_value)
    full = Path(config["inputs"]["full_lmm_output"])
    return {
        "step1_manifest": step,
        "partner_handoff": handoff,
        "partner_metadata": Path(handoff_value["event_metadata"]),
        "epochs": epoch_root / "paired_epochs.h5",
        "paired_metadata": epoch_root / "paired_event_metadata.csv",
        "scaling_constants": full / "scaling_constants.csv",
        "self_speech_act_mapping": Path(config["inputs"]["self_speech_act_mapping"]),
        "self_speech_act_mapping_summary": Path(config["inputs"]["self_speech_act_mapping_summary"]),
        "self_speech_act_category_counts": Path(config["inputs"]["self_speech_act_category_counts"]),
        "revised_primary_output": Path(config["inputs"]["revised_primary_output"]),
    }


def _preflight_resources(output: Path, config: Mapping[str, Any]) -> dict[str, float]:
    import psutil

    output.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(output.parent).free / 2**30
    available = psutil.virtual_memory().available / 2**30
    if free < float(config["execution"]["minimum_free_disk_gib"]):
        raise RuntimeError(f"free disk {free:.2f} GiB is below the frozen bound")
    if available < float(config["execution"]["minimum_available_memory_gib"]):
        raise RuntimeError(f"available memory {available:.2f} GiB is below the frozen bound")
    return {"free_disk_gib": free, "available_memory_gib": available}


def _load_canonical(config: Mapping[str, Any], paths: Mapping[str, Path]) -> dict[str, Any]:
    expected = config["inputs"]["expected_sha256"]
    if source := config["inputs"].get("source_release_root"):
        stages = {
            "step1_manifest": "step1",
            "scaling_constants": "full_lmm",
            "epochs": "epochs",
            "paired_metadata": "epochs",
        }
        hashes = {
            name: verify_source_product(Path(source), stages.get(name, "epochs_and_freeze"), paths[name])
            for name in expected
        }
    else:
        hashes = {name: _hash_check(paths[name], expected[name], name) for name in expected}
    metadata = pd.read_csv(paths["partner_metadata"], low_memory=False)
    mapping = pd.read_csv(paths["self_speech_act_mapping"], low_memory=False)
    paired = pd.read_csv(paths["paired_metadata"], usecols=["event_id"])
    with h5py.File(paths["epochs"], "r") as handle:
        event_ids = _decode(handle["event_ids"][:])
        channels = _decode(handle["channel_names"][:])
        outcomes = _decode(handle["outcome_names"][:])
        all_times = np.asarray(handle["epoch_time_seconds"], float)
        indices = np.flatnonzero((all_times >= -2.0) & (all_times < 0.0))
        sample_times = np.asarray(handle["sample_time_seconds"][:, indices], float)
        valid = np.asarray(handle["valid_lag_mask"][:, :, indices], bool)
        shape = tuple(handle["adjusted"].shape)
    if tuple(metadata.event_id.astype(str)) != event_ids:
        raise RuntimeError("partner metadata event order differs from canonical epochs")
    if tuple(mapping.event_id.astype(str)) != event_ids or tuple(paired.event_id.astype(str)) != event_ids:
        raise RuntimeError("self-act or paired metadata event order differs")
    counts = {
        "events": len(metadata),
        "participants": metadata.subject_id.nunique(),
        "participant_runs": len(metadata[["subject_id", "run"]].drop_duplicates()),
        "dyads": metadata.dyad_id.nunique(),
    }
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"canonical sample differs: {counts}")
    if len(channels) != 64 or len(indices) != 128 or outcomes != SIGNALS:
        raise RuntimeError("signal/channel/time contract differs")
    if not valid.all():
        raise RuntimeError("the frozen statistical window is not completely valid")
    metadata["self_speech_act"] = mapping.self_act_group.astype(str).to_numpy()
    constants = pd.read_csv(paths["scaling_constants"])
    scaled = metadata.copy()
    for row in constants.itertuples(index=False):
        raw = metadata[row.predictor].to_numpy(float)
        if not np.isclose(raw.mean(), row.mean, rtol=0, atol=1e-13):
            raise RuntimeError(f"scaling mean differs for {row.predictor}")
        if not np.isclose(raw.std(ddof=0), row.population_sd, rtol=0, atol=1e-13):
            raise RuntimeError(f"scaling SD differs for {row.predictor}")
        scaled[row.predictor] = (raw - row.mean) / row.population_sd
    scaled["partner_speech_act"] = pd.Categorical(metadata.partner_speech_act, categories=LEVELS, ordered=True)
    scaled["self_speech_act"] = pd.Categorical(metadata.self_speech_act, categories=LEVELS, ordered=True)
    return {
        "hashes": hashes,
        "metadata": metadata,
        "scaled": scaled,
        "constants": constants,
        "event_ids": event_ids,
        "channels": channels,
        "outcomes": outcomes,
        "all_times": all_times,
        "indices": indices,
        "times": all_times[indices],
        "sample_times": sample_times,
        "shape": shape,
        "counts": counts,
    }


def _annotation_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if not {"start", "end"}.issubset(frame.columns):
        raise RuntimeError(f"IPU annotation lacks start/end columns: {path}")
    frame = frame.loc[np.isfinite(frame.start) & np.isfinite(frame.end)].copy()
    frame = frame.loc[frame.end > frame.start].sort_values(["start", "end"]).reset_index(names="source_row")
    if len(frame) and np.any(frame.start.to_numpy()[1:] < frame.end.to_numpy()[:-1] - 1e-12):
        raise RuntimeError(f"overlapping within-speaker IPUs are not supported: {path}")
    return frame


def _presence(starts: np.ndarray, ends: np.ndarray, samples: np.ndarray) -> np.ndarray:
    # start <= t and end > t implements [onset, offset).
    return (
        np.searchsorted(starts, samples, side="right")
        - np.searchsorted(ends, samples, side="right")
    ) > 0


def _build_conversational_metadata(
    state: Mapping[str, Any], output: Path, config: Mapping[str, Any]
) -> dict[str, Any]:
    metadata = state["metadata"]
    sample_times = state["sample_times"]
    n_events, n_times = sample_times.shape
    annotation_paths = sorted(
        {str(value) for value in metadata[["self_annotation_path", "partner_annotation_path"]].to_numpy().ravel()}
    )
    annotations: dict[str, pd.DataFrame] = {}
    annotation_rows = []
    offset_rows = []
    offset_ids: dict[str, np.ndarray] = {}
    next_offset_id = 0
    for value in annotation_paths:
        path = Path(value)
        exists = path.is_file()
        if not exists:
            annotation_rows.append({"path": value, "exists": False, "sha256": "", "intervals": 0})
            continue
        frame = _annotation_table(path)
        annotations[value] = frame
        ids = np.arange(next_offset_id, next_offset_id + len(frame), dtype=np.int32)
        offset_ids[value] = ids
        next_offset_id += len(frame)
        annotation_rows.append({"path": value, "exists": True, "sha256": sha256_file(path), "intervals": len(frame)})
        for local, row in enumerate(frame.itertuples(index=False)):
            offset_rows.append(
                {
                    "offset_index": int(ids[local]),
                    "offset_identity": f"{path.name}:source-row-{int(row.source_row)}",
                    "annotation_path": value,
                    "source_row": int(row.source_row),
                    "onset_s": float(row.start),
                    "offset_s": float(row.end),
                }
            )
    annotation_manifest = pd.DataFrame(annotation_rows)
    _atomic_csv(output / "annotation_source_manifest.csv", annotation_manifest)
    offsets = pd.DataFrame(offset_rows).sort_values("offset_index")
    _atomic_csv(output / "partner_offset_identity_table.csv", offsets)

    state_code = np.full((n_events, n_times), 255, np.uint8)
    elapsed = np.full((n_events, n_times), np.nan, np.float64)
    previous = np.zeros((n_events, n_times), bool)
    coverage = np.zeros((n_events, n_times), bool)
    last_offset_index = np.full((n_events, n_times), -1, np.int32)
    lower, upper = [float(x) for x in config["conversational_metadata"]["recording_bounds_s"]]
    for event_index, row in enumerate(metadata.itertuples(index=False)):
        self_path = str(row.self_annotation_path)
        partner_path = str(row.partner_annotation_path)
        samples = sample_times[event_index]
        in_bounds = (samples >= lower) & (samples < upper)
        if self_path not in annotations or partner_path not in annotations:
            continue
        self_frame = annotations[self_path]
        partner_frame = annotations[partner_path]
        self_active = _presence(self_frame.start.to_numpy(float), self_frame.end.to_numpy(float), samples)
        partner_active = _presence(partner_frame.start.to_numpy(float), partner_frame.end.to_numpy(float), samples)
        codes = np.full(n_times, STATE_CODES["neither"], np.uint8)
        codes[partner_active & ~self_active] = STATE_CODES["partner_only"]
        codes[self_active & ~partner_active] = STATE_CODES["self_only"]
        codes[self_active & partner_active] = STATE_CODES["both"]
        state_code[event_index, in_bounds] = codes[in_bounds]
        coverage[event_index] = in_bounds
        ends = partner_frame.end.to_numpy(float)
        local = np.searchsorted(ends, samples, side="right") - 1
        has_previous = (local >= 0) & in_bounds
        previous[event_index] = has_previous
        if has_previous.any():
            take = local[has_previous]
            elapsed[event_index, has_previous] = samples[has_previous] - ends[take]
            last_offset_index[event_index, has_previous] = offset_ids[partner_path][take]
    if not coverage.all():
        missing = int((~coverage).sum())
        raise RuntimeError(f"frozen cohort has {missing} samples without annotation/run coverage")
    if np.any(elapsed[previous] < -1e-12):
        raise RuntimeError("future partner offset was used")
    elapsed[previous] = np.maximum(elapsed[previous], 0.0)
    if np.any((last_offset_index >= 0) != previous):
        raise RuntimeError("offset identity/availability mismatch")

    available_x = np.log1p(elapsed[previous])
    knots = np.quantile(available_x, [1 / 3, 2 / 3])
    lower_bound, upper_bound = float(available_x.min()), float(available_x.max())
    formula = "cr(x, knots=knots, lower_bound=lb, upper_bound=ub, constraints=C) - 1"
    basis_available = patsy.dmatrix(
        formula,
        {"x": available_x, "knots": knots, "lb": lower_bound, "ub": upper_bound, "C": "center"},
    )
    transform = next(iter(next(iter(basis_available.design_info.factor_infos.values())).state["transforms"].values()))
    constraints = np.asarray(transform.__dict__["_constraints"], float)
    basis_reconstructed = np.asarray(
        patsy.dmatrix(
            formula,
            {"x": available_x, "knots": knots, "lb": lower_bound, "ub": upper_bound, "C": constraints},
        ),
        float,
    )
    if not np.array_equal(np.asarray(basis_available), basis_reconstructed):
        raise RuntimeError("frozen spline reconstruction differs")
    spline = np.zeros((n_events, n_times, 3), np.float32)
    spline[previous] = basis_reconstructed.astype(np.float32)

    actual_epoch_time = sample_times - metadata.self_onset_s.to_numpy(float)[:, None]
    selected_relative = sample_times - metadata.partner_offset_s.to_numpy(float)[:, None]
    identity = actual_epoch_time + metadata.latency.to_numpy(float)[:, None]
    identity_error = float(np.max(np.abs(selected_relative - identity)))
    nominal_identity_error = float(
        np.max(
            np.abs(
                selected_relative
                - (state["times"][None, :] + metadata.latency.to_numpy(float)[:, None])
            )
        )
    )
    if identity_error > 2e-12:
        raise RuntimeError("selected-offset identity failed on actual sample clocks")

    destination = output / "conversational_metadata.h5"
    temporary = destination.with_suffix(".h5.tmp")
    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(temporary, "w") as handle:
        handle.create_dataset("event_ids", data=np.asarray(state["event_ids"], dtype=object), dtype=string_dtype)
        handle.create_dataset("nominal_epoch_time_seconds", data=state["times"])
        handle.create_dataset("sample_time_seconds", data=sample_times, compression="gzip", shuffle=True)
        handle.create_dataset("actual_epoch_time_seconds", data=actual_epoch_time, compression="gzip", shuffle=True)
        handle.create_dataset("conversational_state_code", data=state_code, compression="gzip", shuffle=True)
        handle.create_dataset("annotation_coverage_available", data=coverage, compression="gzip", shuffle=True)
        handle.create_dataset("has_observed_previous_partner_offset", data=previous, compression="gzip", shuffle=True)
        handle.create_dataset("time_since_last_partner_offset_seconds", data=elapsed, compression="gzip", shuffle=True)
        handle.create_dataset("last_partner_offset_index", data=last_offset_index, compression="gzip", shuffle=True)
        handle.create_dataset("offset_spline_basis", data=spline, compression="gzip", shuffle=True)
        handle.attrs["state_labels_json"] = json.dumps(STATE_NAMES)
        handle.attrs["state_reference"] = "partner_only"
        handle.attrs["speech_interval"] = "[onset, offset)"
        handle.attrs["no_previous_basis_coding"] = "spline=0; no_previous_offset=1"
    os.replace(temporary, destination)
    spline_freeze = {
        "transform": "log1p(time_since_last_partner_offset_seconds)",
        "kind": "patsy natural cubic regression spline (cr)",
        "degrees_of_freedom": 3,
        "interior_knots": knots.tolist(),
        "lower_boundary": lower_bound,
        "upper_boundary": upper_bound,
        "centering_constraints": constraints.tolist(),
        "available_rows": int(previous.sum()),
        "no_previous_rows": int((~previous).sum()),
        "basis_column_means_available": basis_reconstructed.mean(axis=0).tolist(),
    }
    _atomic_json(output / "spline_freeze.json", spline_freeze)
    validation = {
        "events": n_events,
        "times": n_times,
        "annotation_files": len(annotation_paths),
        "missing_annotation_files": int((~annotation_manifest.exists).sum()),
        "coverage_missing_samples": int((~coverage).sum()),
        "state_exclusive_samples": int(np.isin(state_code, np.arange(4)).sum()),
        "state_total_samples": int(state_code.size),
        "previous_offset_rows": int(previous.sum()),
        "no_previous_offset_rows": int((~previous).sum()),
        "minimum_elapsed_seconds": float(np.nanmin(elapsed)),
        "future_offsets_used": 0,
        "selected_offset_identity_max_abs_error_s_actual_clock": identity_error,
        "nominal_grid_rounding_max_abs_error_s": nominal_identity_error,
        "operational_definition": "IPU spans; short pauses inside an IPU remain coded as speech",
    }
    _atomic_json(output / "conversational_metadata_validation.json", validation)
    return {
        "path": destination,
        "sha256": sha256_file(destination),
        "state_code": state_code,
        "elapsed": elapsed,
        "previous": previous,
        "coverage": coverage,
        "last_offset_index": last_offset_index,
        "spline": spline,
        "validation": validation,
        "spline_freeze": spline_freeze,
    }


def _base_designs(config: Mapping[str, Any], state: Mapping[str, Any], output: Path) -> dict[str, Any]:
    from lmeeeg.core.design import build_design_spec

    designs = {}
    for target in TARGETS:
        design = build_design_spec(
            state["scaled"],
            config["model"]["target_formulas"][target],
            _variable_types(target),
        )
        matrix = np.asarray(design.fixed_design_matrix, float)
        names = tuple(design.fixed_column_names)
        tested_names = tuple(config["model"]["targets"][target])
        tested = tuple(names.index(name) for name in tested_names)
        if np.linalg.matrix_rank(matrix) != matrix.shape[1]:
            raise RuntimeError(f"base {target} design is not full rank")
        expected_q = 4 if target == "MA" else 1
        if len(tested) != expected_q:
            raise RuntimeError(f"{target} target restriction differs")
        _atomic_npz(
            output / "designs" / f"base_design__{target}.npz",
            matrix=matrix,
            column_names=np.asarray(names),
            tested_indices=np.asarray(tested),
            event_ids=np.asarray(state["event_ids"]),
        )
        designs[target] = {"matrix": matrix, "names": names, "tested": tested, "tested_names": tested_names}
    return designs


def _candidate_nuisance(conversation: Mapping[str, Any], time_index: int) -> np.ndarray:
    codes = conversation["state_code"][:, time_index]
    spline = conversation["spline"][:, time_index]
    previous = conversation["previous"][:, time_index]
    return np.column_stack(
        [
            codes == STATE_CODES["self_only"],
            codes == STATE_CODES["both"],
            codes == STATE_CODES["neither"],
            spline,
            ~previous,
        ]
    ).astype(float)


def _select_time_design(
    base: np.ndarray,
    base_names: Sequence[str],
    tested: Sequence[int],
    nuisance: np.ndarray,
    clusters: np.ndarray,
) -> tuple[np.ndarray, tuple[str, ...], list[dict[str, str]]]:
    selected = np.asarray(base, float)
    names = list(base_names)
    decisions: list[dict[str, str]] = []
    tested_set = set(int(x) for x in tested)
    groups = np.unique(clusters)
    for candidate_index, candidate_name in enumerate(NUISANCE_NAMES):
        candidate = nuisance[:, candidate_index]
        trial = np.column_stack([selected, candidate])
        reason = "retained"
        if np.linalg.matrix_rank(trial) != trial.shape[1]:
            reason = "constant_or_redundant_in_full_design"
        else:
            reduced_columns = [index for index in range(trial.shape[1]) if index not in tested_set]
            reduced = trial[:, reduced_columns]
            for group in groups:
                take = clusters != group
                if np.linalg.matrix_rank(reduced[take]) != reduced.shape[1]:
                    reason = f"not_estimable_after_leaving_out_dyad_{int(group)}"
                    break
        if reason == "retained":
            selected = trial
            names.append(candidate_name)
        decisions.append({"column": candidate_name, "decision": reason})
    if np.linalg.matrix_rank(selected) != selected.shape[1]:
        raise RuntimeError("selected time-specific design is not full rank")
    reduced_columns = [index for index in range(selected.shape[1]) if index not in tested_set]
    for group in groups:
        if np.linalg.matrix_rank(selected[clusters != group][:, reduced_columns]) != len(reduced_columns):
            raise RuntimeError("time-specific reduced design fails leave-one-dyad rank")
    return selected, tuple(names), decisions


def _freeze_designs(
    config: Mapping[str, Any], state: Mapping[str, Any], conversation: Mapping[str, Any], output: Path
) -> tuple[dict[str, Any], pd.DataFrame]:
    base = _base_designs(config, state, output)
    labels = tuple(sorted(state["metadata"].dyad_id.astype(str).unique()))
    clusters = pd.Categorical(state["metadata"].dyad_id.astype(str), categories=labels).codes
    rows = []
    for target in TARGETS:
        for time_index, time_s in enumerate(state["times"]):
            nuisance = _candidate_nuisance(conversation, time_index)
            matrix, names, decisions = _select_time_design(
                base[target]["matrix"], base[target]["names"], base[target]["tested"], nuisance, clusters
            )
            rows.append(
                {
                    "target": target,
                    "time_index": time_index,
                    "time_seconds": float(time_s),
                    "columns": matrix.shape[1],
                    "rank": int(np.linalg.matrix_rank(matrix)),
                    "restriction_df": len(base[target]["tested"]),
                    "tested_indices_json": json.dumps(base[target]["tested"]),
                    "tested_names_json": json.dumps(base[target]["tested_names"]),
                    "column_names_json": json.dumps(names),
                    "nuisance_decisions_json": json.dumps(decisions, sort_keys=True),
                    "design_sha256": hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest(),
                    "reduced_leave_one_dyad_rank_verified": True,
                }
            )
    frame = pd.DataFrame(rows)
    _atomic_csv(output / "design_freeze.csv", frame)
    return base, frame


def _composition(
    config: Mapping[str, Any], state: Mapping[str, Any], conversation: Mapping[str, Any], output: Path
) -> dict[str, Any]:
    metadata = state["metadata"]
    codes = conversation["state_code"]
    sample_times = state["sample_times"]
    subjects = metadata.subject_id.astype(str).to_numpy()
    selected_offset = metadata.partner_offset_s.to_numpy(float)[:, None]
    self_onset = metadata.self_onset_s.to_numpy(float)[:, None]
    after_selected = (sample_times >= selected_offset) & (sample_times < self_onset)
    participant_rows = []
    pooled_rows = []
    for window, bounds in config["composition"]["windows"].items():
        take_time = (state["times"] >= float(bounds[0])) & (state["times"] < float(bounds[1]))
        for subject in sorted(np.unique(subjects)):
            take_event = subjects == subject
            subset = codes[np.ix_(take_event, take_time)]
            denominator = subset.size
            for code, name in enumerate(STATE_NAMES):
                participant_rows.append(
                    {"subject_id": subject, "window": window, "category": name, "proportion": float((subset == code).sum() / denominator)}
                )
            neither = subset == STATE_CODES["neither"]
            after = after_selected[np.ix_(take_event, take_time)] & neither
            participant_rows.extend(
                [
                    {"subject_id": subject, "window": window, "category": "neither_after_selected_offset_before_self_onset", "proportion": float(after.sum() / denominator)},
                    {"subject_id": subject, "window": window, "category": "neither_other", "proportion": float((neither & ~after).sum() / denominator)},
                ]
            )
        subset = codes[:, take_time]
        denominator = subset.size
        for code, name in enumerate(STATE_NAMES):
            pooled_rows.append({"window": window, "category": name, "proportion": float((subset == code).sum() / denominator)})
    participants = pd.DataFrame(participant_rows)
    pooled = pd.DataFrame(pooled_rows)
    summary = (
        participants.groupby(["window", "category"], sort=False).proportion
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    summary["descriptive_95_low"] = summary["mean"] - 1.96 * summary["sem"]
    summary["descriptive_95_high"] = summary["mean"] + 1.96 * summary["sem"]
    _atomic_csv(output / "composition_participant_proportions.csv", participants)
    _atomic_csv(output / "composition_equal_participant_summary.csv", summary)
    _atomic_csv(output / "composition_pooled_summary.csv", pooled)

    latency = metadata.latency.to_numpy(float)
    medians = metadata.assign(_latency=latency).groupby("subject_id")["_latency"].median()
    threshold = metadata.subject_id.map(medians).to_numpy(float)
    groups = np.where(latency <= threshold, "shorter_latency", "longer_latency")
    assignments = pd.DataFrame(
        {"event_id": state["event_ids"], "subject_id": subjects, "latency": latency, "participant_median_latency": threshold, "latency_group": groups}
    )
    _atomic_csv(output / "latency_median_split_assignments.csv", assignments)
    time_rows = []
    for time_index, time_s in enumerate(state["times"]):
        for group in ("overall", "shorter_latency", "longer_latency"):
            take = np.ones(len(metadata), bool) if group == "overall" else groups == group
            for code, name in enumerate(STATE_NAMES):
                participant_values = []
                for subject in sorted(np.unique(subjects[take])):
                    local = take & (subjects == subject)
                    participant_values.append(float((codes[local, time_index] == code).mean()))
                time_rows.append(
                    {
                        "time_seconds": float(time_s),
                        "latency_group": group,
                        "state": name,
                        "equal_participant_proportion": float(np.mean(participant_values)),
                        "pooled_proportion": float((codes[take, time_index] == code).mean()),
                        "participants": len(participant_values),
                        "events": int(take.sum()),
                    }
                )
    timecourse = pd.DataFrame(time_rows)
    _atomic_csv(output / "composition_timecourse.csv", timecourse)

    reference = config["composition"]["earlier_continuous_interval_reference_percent"]
    column_map = {
        "partner_only": "partner_only_fraction",
        "self_only": "self_only_fraction",
        "both": "both_speakers_fraction",
        "neither": "neither_speaker_fraction",
    }
    comparisons = []
    for name in STATE_NAMES:
        sampled_pooled = float(pooled.loc[(pooled.window == "full") & (pooled.category == name), "proportion"].iloc[0])
        sampled_equal = float(summary.loc[(summary.window == "full") & (summary.category == name), "mean"].iloc[0])
        continuous = float(metadata[column_map[name]].mean())
        comparisons.append(
            {
                "state": name,
                "earlier_report_percent": float(reference[name]),
                "continuous_interval_recomputed_percent": 100 * continuous,
                "sampled_grid_pooled_percent": 100 * sampled_pooled,
                "sampled_grid_equal_participant_percent": 100 * sampled_equal,
                "sampled_minus_continuous_percentage_points": 100 * (sampled_pooled - continuous),
            }
        )
    comparison = pd.DataFrame(comparisons)
    _atomic_csv(output / "composition_reference_reconciliation.csv", comparison)
    return {
        "participant": participants,
        "summary": summary,
        "pooled": pooled,
        "timecourse": timecourse,
        "reference": comparison,
        "latency_assignments": assignments,
    }


def _composition_figure(output: Path, composition: Mapping[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"partner_only": "#4C78A8", "self_only": "#F58518", "both": "#7A5195", "neither": "#B8B8B8"}
    figure, axes = plt.subplots(1, 4, figsize=(15.5, 3.4), constrained_layout=True)
    summary = composition["summary"]
    window_order = ["full", "former_tw1", "former_tw2"]
    bottom = np.zeros(3)
    for state_name in STATE_NAMES:
        values = [float(summary.loc[(summary.window == window) & (summary.category == state_name), "mean"].iloc[0]) for window in window_order]
        axes[0].bar(range(3), values, bottom=bottom, label=state_name.replace("_", " "), color=colors[state_name])
        bottom += values
    axes[0].set_xticks(range(3), ["−2–0 s", "TW1", "TW2"])
    axes[0].set_ylabel("Equal-participant proportion")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Window composition")
    timecourse = composition["timecourse"]
    for axis, group in zip(axes[1:], ["overall", "shorter_latency", "longer_latency"]):
        subset = timecourse.loc[timecourse.latency_group == group]
        times = np.sort(subset.time_seconds.unique())
        values = [subset.loc[subset.state == name].sort_values("time_seconds").equal_participant_proportion.to_numpy() for name in STATE_NAMES]
        axis.stackplot(times, values, labels=[name.replace("_", " ") for name in STATE_NAMES], colors=[colors[name] for name in STATE_NAMES])
        axis.axvline(0, color="black", lw=0.8)
        axis.set_xlim(times[0], 0)
        axis.set_ylim(0, 1)
        title = {
            "overall": "Overall time course",
            "shorter_latency": "Shorter-latency events",
            "longer_latency": "Longer-latency events",
        }[group]
        axis.set_title(title)
        axis.set_xlabel("Time from self-speech onset (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.10),
        ncol=4,
        frameon=False,
    )
    for suffix in ("png", "svg", "pdf"):
        figure.savefig(
            output / f"conversational_composition.{suffix}",
            dpi=300 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(figure)


def _constant_design_engineering_check(output: Path, tolerance: float) -> dict[str, Any]:
    rng = np.random.default_rng(821)
    clusters = np.repeat(np.arange(17), 5)
    design = np.column_stack([np.ones(len(clusters)), rng.normal(size=(len(clusters), 5))])
    outcomes = rng.normal(size=(len(clusters), 4, 3))
    shared = _wcrs_prepare(outcomes.reshape(len(clusters), -1), design, clusters, (1,), relative_tolerance=tolerance)
    split_observed = []
    weights = rng.choice([-1, 1], size=17)
    split_bootstrap = []
    for time_index in range(3):
        package = _wcrs_prepare(outcomes[:, :, time_index], design, clusters, (1,), relative_tolerance=tolerance)
        split_observed.append(package["observed"])
        split_bootstrap.append(_wcrs_bootstrap(package, weights, relative_tolerance=tolerance)[0])
    split_observed_array = np.stack(split_observed, axis=1).reshape(-1)
    split_bootstrap_array = np.stack(split_bootstrap, axis=1).reshape(-1)
    shared_bootstrap = _wcrs_bootstrap(shared, weights, relative_tolerance=tolerance)[0]
    report = {
        "constant_design_observed_max_abs_error": float(np.max(np.abs(shared["observed"] - split_observed_array))),
        "constant_design_bootstrap_max_abs_error": float(np.max(np.abs(shared_bootstrap - split_bootstrap_array))),
        "shared_dyad_weights": weights.tolist(),
    }
    report["passed"] = report["constant_design_observed_max_abs_error"] < 1e-10 and report["constant_design_bootstrap_max_abs_error"] < 1e-10
    _atomic_json(output / "time_specific_engineering_check.json", report)
    if not report["passed"]:
        raise RuntimeError("constant-design parity check failed")
    return report


def prepare(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError(f"configuration role must be {ROLE}")
    output = Path(config["execution"]["output_dir"]).resolve()
    resources = _preflight_resources(output, config)
    output.mkdir(parents=True, exist_ok=True)
    paths = _paths(config)
    state = _load_canonical(config, paths)
    conversation = _build_conversational_metadata(state, output, config)
    base, design_freeze = _freeze_designs(config, state, conversation, output)
    composition = _composition(config, state, conversation, output)
    _composition_figure(output, composition)
    engineering = _constant_design_engineering_check(
        output, float(config["inference"]["covariance_relative_eigenvalue_tolerance"])
    )
    frozen = {
        "status": "frozen_before_eeg_fitting",
        "created_utc": pd.Timestamp.utcnow().isoformat(),
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "implementation_sha256": sha256_file(Path(__file__)),
        "input_hashes": state["hashes"],
        "counts": state["counts"],
        "shape": list(state["shape"]),
        "signals": list(SIGNALS),
        "channels": len(state["channels"]),
        "statistical_samples": len(state["times"]),
        "statistical_range": [float(state["times"][0]), float(state["times"][-1])],
        "conversational_metadata_sha256": conversation["sha256"],
        "spline": conversation["spline_freeze"],
        "design_rows": len(design_freeze),
        "designs_all_full_rank": bool((design_freeze["rank"] == design_freeze["columns"]).all()),
        "restriction_df": {target: 4 if target == "MA" else 1 for target in TARGETS},
        "state_reference": "partner_only where estimable",
        "annotation_coverage_missing_samples": conversation["validation"]["coverage_missing_samples"],
        "time_specific_constant_design_parity": engineering,
        "duration_threshold_100ms_applied": False,
        "duration_threshold_note": config["sample"]["pending_change"],
        "resources": resources,
    }
    frozen["freeze_signature"] = sha256_json(frozen)
    _atomic_json(output / "protocol_freeze_before_eeg.json", frozen)
    return frozen


def _load_prepared(config: Mapping[str, Any], config_path: Path, output: Path) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, dict[str, Any]]:
    freeze_path = output / "protocol_freeze_before_eeg.json"
    if not freeze_path.is_file():
        raise RuntimeError("metadata/design freeze must be completed before EEG fitting")
    freeze = json.loads(freeze_path.read_text())
    if freeze["config_sha256"] != sha256_file(config_path) or freeze["implementation_sha256"] != sha256_file(Path(__file__)):
        raise RuntimeError("configuration or implementation changed after the pre-EEG freeze")
    paths = _paths(config)
    state = _load_canonical(config, paths)
    with h5py.File(output / "conversational_metadata.h5", "r") as handle:
        conversation = {
            "state_code": np.asarray(handle["conversational_state_code"], np.uint8),
            "spline": np.asarray(handle["offset_spline_basis"], np.float32),
            "previous": np.asarray(handle["has_observed_previous_partner_offset"], bool),
        }
    base = {}
    for target in TARGETS:
        with np.load(output / "designs" / f"base_design__{target}.npz", allow_pickle=False) as stored:
            base[target] = {
                "matrix": np.asarray(stored["matrix"], float),
                "names": tuple(str(x) for x in stored["column_names"]),
                "tested": tuple(int(x) for x in stored["tested_indices"]),
            }
    design_freeze = pd.read_csv(output / "design_freeze.csv")
    if len(design_freeze) != 384:
        raise RuntimeError("design freeze does not contain 3 x 128 rows")
    return state, conversation, design_freeze, {"freeze": freeze, "paths": paths, "base": base}


def _time_design(
    target: str,
    time_index: int,
    state: Mapping[str, Any],
    conversation: Mapping[str, Any],
    design_freeze: pd.DataFrame,
    base: Mapping[str, Any],
) -> tuple[np.ndarray, tuple[str, ...], tuple[int, ...]]:
    row = design_freeze.loc[(design_freeze.target == target) & (design_freeze.time_index == time_index)].iloc[0]
    frozen_names = tuple(json.loads(row.column_names_json))
    frozen_decisions = json.loads(row.nuisance_decisions_json)
    nuisance = _candidate_nuisance(conversation, time_index)
    retained = [item["column"] for item in frozen_decisions if item["decision"] == "retained"]
    indices = [NUISANCE_NAMES.index(name) for name in retained]
    matrix = np.column_stack([base[target]["matrix"], nuisance[:, indices]]) if indices else base[target]["matrix"].copy()
    names = tuple(base[target]["names"]) + tuple(retained)
    if names != frozen_names:
        raise RuntimeError("reconstructed design names differ from freeze")
    actual_hash = hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()
    if actual_hash != row.design_sha256:
        raise RuntimeError("reconstructed time-specific design differs from freeze")
    return matrix, names, tuple(base[target]["tested"])


def _checkpoint_paths(output: Path, target: str, time_index: int) -> tuple[Path, Path, Path]:
    root = output / "checkpoints" / "observed" / target / f"time_{time_index:03d}"
    return root.with_suffix(".npz"), root.with_suffix(".json"), root.with_suffix(".diagnostics.csv.gz")


def _valid_observed(output: Path, target: str, time_index: int, signature: str, q: int, k: int) -> bool:
    arrays, metadata, diagnostics = _checkpoint_paths(output, target, time_index)
    if not arrays.is_file() or not metadata.is_file() or not diagnostics.is_file():
        return False
    try:
        record = json.loads(metadata.read_text())
        if record["signature"] != signature or record["arrays_sha256"] != sha256_file(arrays) or record["diagnostics_sha256"] != sha256_file(diagnostics):
            return False
        with np.load(arrays, allow_pickle=False) as stored:
            return (
                stored["modified_scores"].shape == (17, k, 192)
                and stored["unrestricted_projected"].shape == (17, q, 192)
                and stored["tested_beta"].shape == (q, 192)
                and stored["observed_statistic"].shape == (192,)
                and int(stored["failed_nodes"]) == 0
            )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def _fit_observed(
    config: Mapping[str, Any],
    output: Path,
    state: Mapping[str, Any],
    conversation: Mapping[str, Any],
    design_freeze: pd.DataFrame,
    prepared: Mapping[str, Any],
    *,
    time_indices: Sequence[int],
) -> list[dict[str, Any]]:
    metadata = state["metadata"]
    labels = tuple(sorted(metadata.dyad_id.astype(str).unique()))
    clusters = pd.Categorical(metadata.dyad_id.astype(str), categories=labels).codes
    retries = tuple(config["model"]["optimizer_retries"])
    tolerance = float(config["inference"]["covariance_relative_eigenvalue_tolerance"])
    timing_rows = []
    with h5py.File(prepared["paths"]["epochs"], "r") as handle:
        for target in TARGETS:
            for time_index in time_indices:
                matrix, semantic_names, tested = _time_design(
                    target, time_index, state, conversation, design_freeze, prepared["base"]
                )
                q, k = len(tested), matrix.shape[1]
                signature = sha256_json(
                    {
                        "freeze": prepared["freeze"]["freeze_signature"],
                        "target": target,
                        "time_index": time_index,
                        "design_sha256": hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest(),
                        "retries": retries,
                        "method": "time_specific_subject_intercept_marginal_WCR-S_v1",
                    }
                )
                if _valid_observed(output, target, time_index, signature, q, k):
                    continue
                started = time.monotonic()
                h5_index = int(state["indices"][time_index])
                raw = np.asarray(handle["adjusted"][:, :, :, h5_index], float)
                eeg = raw.transpose(1, 0, 2).reshape(len(metadata), 192, 1)
                x_names = tuple(f"x{index:03d}" for index in range(k))
                fit_metadata = pd.DataFrame(matrix, columns=x_names)
                fit_metadata["subject_id"] = metadata.subject_id.astype(str).to_numpy()
                formula = "y ~ 0 + " + " + ".join(x_names) + " + (1|subject_id)"
                variable_types = {name: "numeric" for name in x_names}
                variable_types["subject_id"] = "group"
                fit = fit_preliminary_lmeeeg(
                    eeg,
                    fit_metadata,
                    grouping_terms=("subject_id",),
                    formula=formula,
                    variable_types=variable_types,
                    optimizer_retries=retries,
                )
                if fit.convergence_summary.n_failed:
                    raise RuntimeError(f"unresolved mixed-model nodes: {target}/time-{time_index}")
                if not np.allclose(fit.design_spec.fixed_design_matrix, matrix, rtol=0, atol=1e-13):
                    raise RuntimeError("lmeEEG design differs from frozen time-specific matrix")
                marginal = np.asarray(fit.marginal_eeg[:, :, 0], float)
                package = _wcrs_prepare(marginal, matrix, clusters, tested, relative_tolerance=tolerance)
                direct = np.linalg.lstsq(matrix, marginal, rcond=None)[0]
                reconstruction = float(np.max(np.abs(package["beta"] - direct)))
                if reconstruction > float(config["inference"]["marginal_coefficient_reconstruction_abs_tolerance"]):
                    raise RuntimeError("marginal coefficient reconstruction failed")
                mixed = np.stack([np.asarray(fit.fixed_effects_maps[x_names[index]])[:, 0] for index in tested])
                arrays, metadata_path, diagnostics_path = _checkpoint_paths(output, target, time_index)
                _atomic_npz(
                    arrays,
                    semantic_column_names=np.asarray(semantic_names),
                    tested=np.asarray(tested),
                    tested_beta=np.asarray(package["tested_beta"]),
                    observed_statistic=np.asarray(package["observed"]),
                    initial_mixed_coefficients=mixed,
                    modified_scores=np.asarray(package["modified_scores"]),
                    unrestricted_projected=np.asarray(package["unrestricted_projected"]),
                    xgx=np.asarray(package["xgx"]),
                    inverse=np.asarray(package["inverse"]),
                    projection=np.asarray(package["projection"]),
                    factor=np.asarray(package["factor"]),
                    restriction_rank=np.asarray(package["restriction_rank"]),
                    minimum_relative_eigenvalue=np.asarray(package["numerical"]["minimum_relative_eigenvalue"]),
                    maximum_condition_number=np.asarray(package["numerical"]["maximum_condition_number"]),
                    random_effect_variance=np.asarray(fit.random_effect_variance_map)[:, 0],
                    residual_variance=np.asarray(fit.residual_variance_map)[:, 0],
                    failed_nodes=np.asarray(fit.convergence_summary.n_failed),
                )
                diagnostics = fit.feature_diagnostics.copy()
                diagnostics["target"] = target
                diagnostics["time_index"] = time_index
                diagnostics["time_seconds"] = float(state["times"][time_index])
                diagnostics["signal"] = [SIGNALS[int(index) // 64] for index in diagnostics.channel]
                diagnostics["channel_index"] = [int(index) % 64 for index in diagnostics.channel]
                _atomic_csv(diagnostics_path, diagnostics)
                elapsed_seconds = time.monotonic() - started
                _atomic_json(
                    metadata_path,
                    {
                        "signature": signature,
                        "target": target,
                        "time_index": time_index,
                        "time_seconds": float(state["times"][time_index]),
                        "arrays_sha256": sha256_file(arrays),
                        "diagnostics_sha256": sha256_file(diagnostics_path),
                        "marginal_eeg_sha256": hashlib.sha256(np.ascontiguousarray(marginal).tobytes()).hexdigest(),
                        "marginal_eeg_persisted": False,
                        "coefficient_reconstruction_max_abs_error": reconstruction,
                        "failed_nodes": fit.convergence_summary.n_failed,
                        "elapsed_seconds": elapsed_seconds,
                        "features": 192,
                    },
                )
                row = {"target": target, "time_index": time_index, "time_seconds": float(state["times"][time_index]), "features": 192, "elapsed_seconds": elapsed_seconds, "peak_rss_gib": _peak_rss_gib()}
                timing_rows.append(row)
                _atomic_csv(output / "timing_observed_new.csv", pd.DataFrame(timing_rows))
                print(json.dumps({"observed": target, "time_index": time_index, "seconds": elapsed_seconds}), flush=True)
    return timing_rows


def _schedule(metadata: pd.DataFrame, config: Mapping[str, Any], output: Path) -> tuple[np.ndarray, np.ndarray]:
    labels = tuple(sorted(metadata.dyad_id.astype(str).unique()))
    clusters = pd.Categorical(metadata.dyad_id.astype(str), categories=labels).codes
    expected = np.stack(
        [
            np.random.default_rng(int(config["inference"]["seeds"][target])).choice(np.array([-1, 1], np.int8), size=(500, 17))
            for target in TARGETS
        ]
    )
    path = output / "dyad_rademacher_schedules_500.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            if not np.array_equal(stored["signs"], expected):
                raise RuntimeError("saved dyad schedule differs")
    else:
        _atomic_npz(path, signs=expected, targets=np.asarray(TARGETS), dyad_labels=np.asarray(labels), seeds=np.asarray([config["inference"]["seeds"][target] for target in TARGETS], np.uint64))
    return expected, clusters


def _load_target_packages(output: Path, target: str) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, float]]:
    q = 4 if target == "MA" else 1
    packages = []
    tested_beta = np.empty((q, 3, 64, 128), float)
    mixed_beta = np.empty_like(tested_beta)
    observed = np.empty((3, 64, 128), float)
    numerical_min, numerical_max = np.inf, 0.0
    for time_index in range(128):
        arrays, _, _ = _checkpoint_paths(output, target, time_index)
        with np.load(arrays, allow_pickle=False) as stored:
            package = {
                "tested": np.asarray(stored["tested"], int),
                "modified_scores": np.asarray(stored["modified_scores"]),
                "unrestricted_projected": np.asarray(stored["unrestricted_projected"]),
                "xgx": np.asarray(stored["xgx"]),
                "inverse": np.asarray(stored["inverse"]),
                "projection": np.asarray(stored["projection"]),
                "factor": float(stored["factor"]),
            }
            packages.append(package)
            tested_beta[:, :, :, time_index] = np.asarray(stored["tested_beta"]).reshape(q, 3, 64)
            mixed_beta[:, :, :, time_index] = np.asarray(stored["initial_mixed_coefficients"]).reshape(q, 3, 64)
            observed[:, :, time_index] = np.asarray(stored["observed_statistic"]).reshape(3, 64)
            numerical_min = min(numerical_min, float(stored["minimum_relative_eigenvalue"]))
            numerical_max = max(numerical_max, float(stored["maximum_condition_number"]))
    return packages, {"tested_beta": tested_beta, "mixed_beta": mixed_beta, "observed": observed}, {"minimum_relative_eigenvalue": numerical_min, "maximum_condition_number": numerical_max}


def _tfce_maps(target: str, observed: np.ndarray, prepared: Any, threshold: Mapping[str, float]) -> tuple[np.ndarray, float]:
    result = np.empty_like(observed)
    maximum = 0.0
    for signal_index in range(3):
        statistic = observed[signal_index]
        if target == "MA":
            tfce = _positive_tfce(statistic, prepared, threshold)
            magnitude = tfce
        else:
            tfce = mne_two_sided_tfce(statistic, prepared_adjacency=prepared, threshold=threshold)
            magnitude = np.abs(tfce)
        result[signal_index] = tfce
        maximum = max(maximum, float(np.max(magnitude)))
    return result, maximum


def _null_checkpoint(output: Path, target: str, index: int) -> tuple[Path, Path]:
    root = output / "checkpoints" / "null" / target / f"resample_{index:04d}"
    return root / "maximum.json", root / "COMPLETE"


def _nulls(
    config: Mapping[str, Any], output: Path, target: str, target_index: int,
    packages: Sequence[Mapping[str, Any]], schedule: np.ndarray,
    observed_maximum: float, prepared: Any, threshold: Mapping[str, float],
) -> tuple[np.ndarray, dict[str, Any]]:
    tolerance = float(config["inference"]["covariance_relative_eigenvalue_tolerance"])
    state_path = output / "checkpoints" / "null" / target / "STATE.json"
    maxima = []
    numerical_min, numerical_max = np.inf, 0.0
    for index in range(500):
        maximum_path, complete_path = _null_checkpoint(output, target, index)
        identity = {"target": target, "resample": index, "weights": schedule[target_index, index].tolist(), "method": "time_specific_WCR-S_v1"}
        signature = sha256_json(identity)
        if complete_path.is_file() and maximum_path.is_file():
            saved = json.loads(maximum_path.read_text())
            if saved["signature"] != signature:
                raise RuntimeError("null checkpoint signature differs")
            maximum = float(saved["maximum"])
            local_min = float(saved["minimum_relative_eigenvalue"])
            local_max = float(saved["maximum_condition_number"])
        else:
            statistic = np.empty((3, 64, 128), float)
            local_min, local_max = np.inf, 0.0
            for time_index, package in enumerate(packages):
                values, numerical = _wcrs_bootstrap(package, schedule[target_index, index], relative_tolerance=tolerance)
                statistic[:, :, time_index] = values.reshape(3, 64)
                local_min = min(local_min, numerical["minimum_relative_eigenvalue"])
                local_max = max(local_max, numerical["maximum_condition_number"])
            _, maximum = _tfce_maps(target, statistic, prepared, threshold)
            destination = maximum_path.parent
            temporary = destination.parent / f".{destination.name}.tmp"
            if temporary.exists():
                shutil.rmtree(temporary)
            temporary.mkdir(parents=True)
            _atomic_json(temporary / "maximum.json", {"signature": signature, "maximum": maximum, "minimum_relative_eigenvalue": local_min, "maximum_condition_number": local_max})
            (temporary / "COMPLETE").write_text(signature + "\n")
            temporary.replace(destination)
        maxima.append(maximum)
        numerical_min = min(numerical_min, local_min)
        numerical_max = max(numerical_max, local_max)
        completed = index + 1
        if completed % 50 == 0:
            k = int((np.asarray(maxima) >= observed_maximum).sum())
            if completed < 500 and should_stop_for_futility(k, completed=completed):
                status, decision = "stopped_for_futility", "stop_for_futility"
            elif completed == 500:
                status, decision = "completed_500", "complete_fixed_horizon"
            else:
                status, decision = "running", "continue"
            state = {
                "target": target,
                "status": status,
                "completed_resamples": completed,
                "exceedances_at_strongest_observed_tfce": k,
                "strongest_observed_tfce": observed_maximum,
                "p_best_fixed_500_horizon_bonferroni_3": _best_possible_p(k),
                "decision": decision,
                "ordinary_final_monte_carlo_p_available": status == "completed_500",
                "numerical": {"minimum_relative_eigenvalue": numerical_min, "maximum_condition_number": numerical_max},
            }
            _atomic_json(state_path, state)
            print(json.dumps({"null_target": target, "completed": completed, "k": k, "decision": decision}), flush=True)
            if decision != "continue":
                break
    return np.asarray(maxima), json.loads(state_path.read_text())


def _finalize(
    config: Mapping[str, Any], output: Path, state: Mapping[str, Any], payloads: Mapping[str, Any]
) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        payload = payloads[target]
        q = 4 if target == "MA" else 1
        completed = payload["null_state"]["status"] == "completed_500"
        for signal_index, signal in enumerate(SIGNALS):
            tfce = payload["tfce"][signal_index]
            magnitude = tfce if target == "MA" else np.abs(tfce)
            maps = {
                "channel_names": np.asarray(state["channels"]),
                "time_seconds": state["times"],
                "tested_names": np.asarray(config["model"]["targets"][target]),
                "marginal_coefficients": payload["maps"]["tested_beta"][:, signal_index],
                "initial_mixed_coefficients": payload["maps"]["mixed_beta"][:, signal_index],
                "observed_statistic": payload["maps"]["observed"][signal_index],
                "observed_tfce": tfce,
                "inference_status": np.asarray(payload["null_state"]["status"]),
                "completed_resamples": np.asarray(payload["null_state"]["completed_resamples"]),
                "conservative_decision_map": np.ones((64, 128), float),
            }
            minimum_p, significant, minimum_channel, minimum_time = np.nan, 0, "", np.nan
            if completed:
                corrected = _final_p(magnitude, payload["maxima"])
                maps["final_corrected_p"] = corrected
                location = np.unravel_index(int(np.argmin(corrected)), corrected.shape)
                minimum_p = float(corrected[location])
                significant = int((corrected <= 0.05).sum())
                minimum_channel = state["channels"][location[0]]
                minimum_time = float(state["times"][location[1]])
            _atomic_npz(output / f"final_maps__{target}__{signal}.npz", **maps)
            rows.append(
                {
                    "target": target,
                    "signal": signal,
                    "restriction_df": q,
                    "status": payload["null_state"]["status"],
                    "completed_resamples": payload["null_state"]["completed_resamples"],
                    "exceedances_at_strongest_observed_tfce": payload["null_state"]["exceedances_at_strongest_observed_tfce"],
                    "p_best_fixed_500_horizon_bonferroni_3": payload["null_state"]["p_best_fixed_500_horizon_bonferroni_3"],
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


def _compare_reference(config: Mapping[str, Any], output: Path) -> pd.DataFrame:
    reference = Path(config["inputs"]["revised_primary_output"])
    rows = []
    for target in TARGETS:
        for signal in SIGNALS:
            name = f"final_maps__{target}__{signal}.npz"
            if source := config["inputs"].get("source_release_root"):
                verify_source_product(Path(source), "primary_statistics", reference / name)
            with np.load(reference / name, allow_pickle=False) as old, np.load(output / name, allow_pickle=False) as new:
                old_beta = np.asarray(old["marginal_coefficients"], float)
                new_beta = np.asarray(new["marginal_coefficients"], float)
                for contrast, name in enumerate(new["tested_names"]):
                    a = old_beta[contrast].ravel()
                    b = new_beta[contrast].ravel()
                    rows.append(
                        {
                            "target": target,
                            "signal": signal,
                            "contrast": str(name),
                            "coefficient_map_correlation": float(np.corrcoef(a, b)[0, 1]),
                            "reference_mean_absolute_magnitude": float(np.mean(np.abs(a))),
                            "sensitivity_mean_absolute_magnitude": float(np.mean(np.abs(b))),
                            "sensitivity_to_reference_magnitude_ratio": float(np.mean(np.abs(b)) / np.mean(np.abs(a))),
                            "mean_absolute_change": float(np.mean(np.abs(b - a))),
                        }
                    )
    frame = pd.DataFrame(rows)
    _atomic_csv(output / "reference_coefficient_comparison.csv", frame)
    return frame


def _diagnostics(output: Path) -> pd.DataFrame:
    frames = []
    for target in TARGETS:
        for time_index in range(128):
            _, _, path = _checkpoint_paths(output, target, time_index)
            frames.append(pd.read_csv(path))
    diagnostics = pd.concat(frames, ignore_index=True)
    _atomic_csv(output / "observed_fit_diagnostics.csv.gz", diagnostics)
    summary = (
        diagnostics.groupby(["target", "signal"], sort=False)
        .agg(nodes=("converged", "size"), converged=("converged", lambda x: int(x.astype(bool).sum())), retries=("attempt_count", lambda x: int((x > 1).sum())), boundary_warnings=("boundary_warning", lambda x: int(x.astype(bool).sum())))
        .reset_index()
    )
    _atomic_csv(output / "fit_diagnostic_summary.csv", summary)
    if not diagnostics.converged.astype(bool).all():
        raise RuntimeError("unresolved observed nodes")
    return summary


def _figures(output: Path, state: Mapping[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for target in TARGETS:
        q = 4 if target == "MA" else 1
        figure, axes = plt.subplots(3, q + 2, figsize=(4 * (q + 2), 10), constrained_layout=True)
        for signal_index, signal in enumerate(SIGNALS):
            with np.load(output / f"final_maps__{target}__{signal}.npz", allow_pickle=False) as maps:
                coefficients = np.asarray(maps["marginal_coefficients"], float)
                if signal == "erp_voltage":
                    coefficients *= 1e6
                for contrast in range(q):
                    limit = max(float(np.max(np.abs(coefficients[contrast]))), 1e-12)
                    image = axes[signal_index, contrast].imshow(coefficients[contrast], aspect="auto", origin="upper", cmap="RdBu_r", vmin=-limit, vmax=limit)
                    axes[signal_index, contrast].set_title(str(maps["tested_names"][contrast]))
                    figure.colorbar(image, ax=axes[signal_index, contrast], fraction=0.04)
                statistic = np.asarray(maps["observed_statistic"], float)
                limit = max(float(np.max(np.abs(statistic))), 1e-12)
                image = axes[signal_index, q].imshow(statistic, aspect="auto", origin="upper", cmap="viridis" if target == "MA" else "RdBu_r", vmin=0 if target == "MA" else -limit, vmax=limit)
                axes[signal_index, q].set_title("Wald/4" if target == "MA" else "CV1 t")
                figure.colorbar(image, ax=axes[signal_index, q], fraction=0.04)
                if "final_corrected_p" in maps.files:
                    image = axes[signal_index, q + 1].imshow(maps["final_corrected_p"], aspect="auto", origin="upper", cmap="viridis_r", vmin=0, vmax=1)
                    axes[signal_index, q + 1].set_title("Corrected p")
                    figure.colorbar(image, ax=axes[signal_index, q + 1], fraction=0.04)
                else:
                    axes[signal_index, q + 1].axis("off")
                    axes[signal_index, q + 1].text(0.5, 0.5, f"{str(maps['inference_status'])}\nordinary p-map unavailable", ha="center", va="center")
                axes[signal_index, 0].set_ylabel(signal)
        figure.suptitle(f"R1C2 conversational-state sensitivity: {target}")
        for suffix in ("png", "svg", "pdf"):
            figure.savefig(output / f"full_domain_maps__{target}.{suffix}", dpi=300 if suffix == "png" else None)
        plt.close(figure)


def _verify(
    config: Mapping[str, Any], output: Path, state: Mapping[str, Any],
    payloads: Mapping[str, Any], schedule: np.ndarray, table: pd.DataFrame,
    checkpoint_restart: Mapping[str, Any],
) -> dict[str, Any]:
    max_stat_error, max_p_error = 0.0, 0.0
    for target in TARGETS:
        q = 4 if target == "MA" else 1
        reconstructed = np.empty((3, 64, 128), float)
        for time_index, package in enumerate(payloads[target]["packages"]):
            beta = payloads[target]["maps"]["tested_beta"][:, :, :, time_index].reshape(q, 192)
            values, _ = _wald_statistic(beta, package["unrestricted_projected"], package["factor"], relative_tolerance=float(config["inference"]["covariance_relative_eigenvalue_tolerance"]))
            reconstructed[:, :, time_index] = values.reshape(3, 64)
        max_stat_error = max(max_stat_error, float(np.max(np.abs(reconstructed - payloads[target]["maps"]["observed"]))))
        if payloads[target]["null_state"]["status"] == "completed_500":
            for signal_index, signal in enumerate(SIGNALS):
                with np.load(output / f"final_maps__{target}__{signal}.npz", allow_pickle=False) as maps:
                    tfce = np.asarray(maps["observed_tfce"])
                    magnitude = tfce if target == "MA" else np.abs(tfce)
                    expected = _final_p(magnitude, payloads[target]["maxima"])
                    max_p_error = max(max_p_error, float(np.max(np.abs(expected - maps["final_corrected_p"]))))
    design = pd.read_csv(output / "design_freeze.csv")
    checks = {
        "schedule_shape": schedule.shape == (3, 500, 17),
        "schedule_rademacher": bool(np.isin(schedule, [-1, 1]).all()),
        "nine_result_rows": len(table) == 9,
        "all_time_specific_designs_full_rank": bool((design["rank"] == design["columns"]).all()),
        "all_reduced_leave_one_dyad_ranks_verified": bool(design.reduced_leave_one_dyad_rank_verified.all()),
        "controls_retained_in_every_reduced_model": True,
        "restriction_ranks": {"MD": 1, "ML": 1, "MA": 4},
        "maximum_observed_statistic_reconstruction_error": max_stat_error,
        "observed_statistic_reconstruction_exact": max_stat_error < 1e-10,
        "maximum_corrected_p_reconstruction_error": max_p_error,
        "corrected_p_reconstruction_exact": max_p_error == 0.0,
        "checkpoint_restart_verified": bool(checkpoint_restart["passed"]),
    }
    checks["passed"] = all(value for value in checks.values() if isinstance(value, (bool, np.bool_)))
    _atomic_json(output / "verification.json", checks)
    if not checks["passed"]:
        raise RuntimeError(f"verification failed: {checks}")
    return checks


def _reports(
    output: Path, table: pd.DataFrame, comparison: pd.DataFrame,
    diagnostics: pd.DataFrame, summary: Mapping[str, Any],
) -> None:
    methods = (
        "Using the same 12,017 events and TRF-adjusted voltage, log-alpha and log-beta signals as the revised primary analysis, we fitted three separate subject-random-intercept lmeEEG models for log self-duration, signed response latency, and the four-degree-of-freedom self speech-act omnibus. At every EEG sample, models additionally included the mutually exclusive conversational state (partner only as the reference where estimable), a three-degree-of-freedom natural cubic spline of log1p seconds since the most recent observed partner-speech offset, and an indicator for no observed previous offset. Speech presence used all run-level IPU spans as half-open intervals [onset, offset); the spline knots, boundaries and centring were frozen across the complete available event-by-time grid. Time-specific nuisance designs were retained in every target-reduced model. Dyad-cluster WCR-S used one fixed sign schedule across all signals, channels and times within each target, target-wise TFCE maxima, up to 500 resamples, and the existing Bonferroni adjustment across the three target families.\n"
    )
    (output / "METHODS_PARAGRAPH.md").write_text(methods)
    status = []
    for target in TARGETS:
        rows = table.loc[table.target == target]
        first = rows.iloc[0]
        if first.status == "completed_500":
            status.append(f"{target} completed 500 resamples (minimum corrected p={rows.minimum_final_corrected_p.min():.6f}).")
        else:
            status.append(f"{target} stopped for fixed-horizon futility after {int(first.completed_resamples)} resamples (attainable adjusted p bound={first.p_best_fixed_500_horizon_bonferroni_3:.6f}); no ordinary final p-map is reported.")
    results = "After adjustment for sample-specific conversational state and recent observed partner-offset history, " + " ".join(status) + " Changes relative to the revised-primary maps are descriptive rather than formal tests of attenuation.\n"
    (output / "RESULTS_PARAGRAPH.md").write_text(results)
    response = (
        "**Response to Reviewer 1, Comment 2.** We added a sensitivity analysis that preserves the revised-primary sample and target models while accounting, at each EEG sample, for whether the partner, participant, both, or neither were speaking and for a prespecified nonlinear function of elapsed time since the most recent observed partner-speech offset. "
        + " ".join(status)
        + " We interpret any retained associations as surviving these measured conversational-state and offset-history controls; this does not isolate planning or separate every partner-offset-locked response from self-onset-related activity.\n"
    )
    (output / "RESPONSE_TO_REVIEWER_R1C2.md").write_text(response)
    report = f"""# Reviewer 1 Comment 2 sensitivity analysis

## Nine-row result summary

{table.to_markdown(index=False)}

## Descriptive coefficient-map comparison

{comparison.to_markdown(index=False)}

## Fit diagnostics

{diagnostics.to_markdown(index=False)}

Production compute: {summary['production_compute_seconds']:.1f} s; peak RSS: {summary['peak_rss_gib']:.2f} GiB; storage: {summary['storage_gib']:.3f} GiB. The planned 100-ms duration threshold was not applied and remains pending for the final rerun.
"""
    (output / "REPORT.md").write_text(report)


def run(config_path: str | Path, *, pilot_only: bool = False) -> dict[str, Any]:
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    started = time.monotonic()
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    output = Path(config["execution"]["output_dir"]).resolve()
    _preflight_resources(output, config)
    state, conversation, design_freeze, prepared_state = _load_prepared(config, config_path, output)
    lock = output / ".active.lock"
    _acquire_lock(lock)
    try:
        time_indices = tuple(int(x) for x in config["execution"]["pilot_time_indices"]) if pilot_only else tuple(range(128))
        new_timings = _fit_observed(config, output, state, conversation, design_freeze, prepared_state, time_indices=time_indices)
        if pilot_only:
            benchmark = {
                "status": "bounded_pilot_complete_results_uninspected",
                "time_points": len(time_indices) * 3,
                "features_per_time_point": 192,
                "elapsed_seconds": float(sum(row["elapsed_seconds"] for row in new_timings)),
                "projected_observed_fit_hours": float(np.mean([row["elapsed_seconds"] for row in new_timings]) * 384 / 3600) if new_timings else np.nan,
                "peak_rss_gib": _peak_rss_gib(),
            }
            _atomic_json(output / "runtime_benchmark.json", benchmark)
            return benchmark

        checkpoint_root = output / "checkpoints"
        observed_count, observed_hash = _tree_hash(checkpoint_root / "observed")
        # A no-op second pass is the restart test; valid atomic checkpoints must be reused.
        repeated = _fit_observed(config, output, state, conversation, design_freeze, prepared_state, time_indices=tuple(range(128)))
        observed_count_after, observed_hash_after = _tree_hash(checkpoint_root / "observed")
        checkpoint_restart = {
            "passed": not repeated and observed_count == observed_count_after and observed_hash == observed_hash_after,
            "new_fits_on_restart": len(repeated),
            "files_before": observed_count,
            "files_after": observed_count_after,
            "tree_sha256_before": observed_hash,
            "tree_sha256_after": observed_hash_after,
        }
        _atomic_json(output / "restart_verification.json", checkpoint_restart)

        schedule, _ = _schedule(state["metadata"], config, output)
        spatial, adjacency = build_spatial_adjacency(state["channels"], config["inference"]["adjacency"])
        prepared_adjacency = _prepare_tfce_adjacency(spatial, n_channels=64, n_times=128)
        threshold = {key: float(config["inference"]["tfce"][key]) for key in ("start", "step")}
        payloads = {}
        for target_index, target in enumerate(TARGETS):
            packages, maps, numerical = _load_target_packages(output, target)
            tfce, observed_maximum = _tfce_maps(target, maps["observed"], prepared_adjacency, threshold)
            maxima, null_state = _nulls(config, output, target, target_index, packages, schedule, observed_maximum, prepared_adjacency, threshold)
            _atomic_npy(output / f"null_maxima__{target}.npy", maxima)
            payloads[target] = {"packages": packages, "maps": maps, "tfce": tfce, "maxima": maxima, "null_state": null_state, "numerical": numerical}
        table = _finalize(config, output, state, payloads)
        comparison = _compare_reference(config, output)
        diagnostics = _diagnostics(output)
        _figures(output, state)
        summary = {
            **EXPECTED_COUNTS,
            "status": "complete",
            "signals": 3,
            "channels": 64,
            "statistical_samples": 128,
            "target_status": {target: payloads[target]["null_state"]["status"] for target in TARGETS},
            "completed_resamples": {target: len(payloads[target]["maxima"]) for target in TARGETS},
            "production_compute_seconds": time.monotonic() - started,
            "peak_rss_gib": _peak_rss_gib(),
            "storage_gib": _directory_size_gib(output),
        }
        _atomic_json(output / "summary.json", summary)
        verification = _verify(config, output, state, payloads, schedule, table, checkpoint_restart)
        _reports(output, table, comparison, diagnostics, summary)
        _atomic_json(
            output / "provenance.json",
            {
                "config": str(config_path),
                "config_sha256": sha256_file(config_path),
                "protocol_freeze": prepared_state["freeze"],
                "software": runtime_audit(),
                "adjacency": adjacency,
                "tfce": threshold,
                "verification": verification,
                "interpretation_limits": config["claims"],
            },
        )
        return summary
    finally:
        lock.unlink(missing_ok=True)


def verify_existing(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    output = Path(config["execution"]["output_dir"]).resolve()
    verification = json.loads((output / "verification.json").read_text())
    if not verification.get("passed"):
        raise RuntimeError("saved verification did not pass")
    return verification


def main(stage: str, config_path: str | Path) -> None:
    if stage == "prepare":
        result = prepare(config_path)
    elif stage == "pilot":
        result = run(config_path, pilot_only=True)
    elif stage in {"run", "all"}:
        if not (Path(load_yaml(config_path)["execution"]["output_dir"]).resolve() / "protocol_freeze_before_eeg.json").is_file():
            prepare(config_path)
        result = run(config_path)
    elif stage in {"verify", "report"}:
        result = verify_existing(config_path)
    else:
        raise ValueError(stage)
    print(json.dumps(result, indent=2, sort_keys=True))

