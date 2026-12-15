"""Full-sample exploratory speech-act control on frozen Stream D epochs.

The five-level control is exhaustive by construction: every one of the 12,017
paired EEG events receives one and only one analysis category.  Unknown is a
missing-information category, not evidence that an act is absent.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .fpp_spp_coefficient_descriptive import coefficient_change_metrics
from .fpp_spp_control import _result_rows
from .lmeeeg_exploratory import (
    FIXED_TERMS,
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
from .lmeeeg_resumable import (
    _acquire_lock,
    _atomic_json,
    _atomic_npy,
    _atomic_npz,
    _directory_size_gib,
    _load_signal_checkpoints,
    _peak_rss_gib,
    _preflight,
    _valid_fit_checkpoint,
    _write_fit_checkpoint,
    batched_permuted_t_statistics,
    prepare_effect_arrays,
)


ROLE = "exploratory_full_speech_act_control_subject_intercept_lmeeeg"
ACT_TERM = "self_act_group"
ACT_LEVELS = ("FPP", "SPP", "MISC/other", "Mixed", "Unknown/unresolved")
MODEL_NAMES = ("comparison", "adjusted")
FORMULAS = {
    "comparison": "y ~ " + " + ".join(FIXED_TERMS) + " + (1|subject_id)",
    "adjusted": "y ~ " + " + ".join(FIXED_TERMS) + " + self_act_group + (1|subject_id)",
}


def _bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() == "true"


def _json_list(value: object) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    parsed = json.loads(value)
    return [str(item) for item in parsed]


def _analysis_groups(event_types: Sequence[str]) -> set[str]:
    groups: set[str] = set()
    for event_type in event_types:
        if event_type in {"FPP", "SPP"}:
            groups.add(event_type)
        elif event_type:
            groups.add("MISC/other")
    return groups


def classify_full_speech_act(row: Mapping[str, Any]) -> tuple[str, str, bool]:
    """Return exhaustive category, rationale, and reconstruction flag."""

    reason_value = row.get("audit_exclusion_reason")
    reason = "" if pd.isna(reason_value) else str(reason_value)
    event_types = _json_list(row.get("candidate_event_types_json"))
    groups = _analysis_groups(event_types)

    if not reason:
        pair = str(row.get("self_pair_position", ""))
        if pair not in {"FPP", "SPP"}:
            raise ValueError("Binary-eligible row lacks an authoritative FPP/SPP value")
        return pair, "original_unique_unambiguous_binary_assignment", False
    if reason == "multiple_annotations_agree_binary_position":
        if len(groups) != 1 or not groups.issubset({"FPP", "SPP"}):
            raise ValueError("Agreeing binary annotations do not have one binary group")
        return next(iter(groups)), "multiple_valid_annotations_unanimous_binary", False
    if reason in {
        "annotated_outside_fpp_spp_scheme",
        "multiple_annotations_outside_binary_scheme",
    }:
        if groups != {"MISC/other"}:
            raise ValueError("Outside-binary annotation unexpectedly crosses analysis groups")
        return "MISC/other", "explicit_outside_binary_annotation", False
    if reason in {
        "conflicting_fpp_spp_assignments",
        "multiple_annotations_mixed_binary_and_other",
    }:
        if len(groups) < 2:
            raise ValueError("Mixed source annotations do not cross analysis groups")
        return "Mixed", "distinct_top_level_groups_within_ipu", False
    if reason == "boundary_timing_mismatch_ipu_clock":
        reconstructable = _bool(row.get("clock_fragments_exactly_tile_frozen_ipu")) and _bool(
            row.get("clock_fragments_all_unlabelled_speech_intervals")
        )
        if not reconstructable or not groups:
            return "Unknown/unresolved", "unresolved_clock_or_fragment_correspondence", False
        if len(groups) == 1:
            return next(iter(groups)), "exact_contiguous_fragment_reconstruction", True
        return "Mixed", "exact_contiguous_fragments_cross_top_level_groups", True
    unknown_reasons = {
        "missing_annotation_file",
        "present_file_genuinely_unannotated",
        "boundary_containment_ipu_contains_action",
        "boundary_partial_overlap",
        "speaker_role_mapping_failure",
        "other_join_or_filter_failure",
    }
    if reason in unknown_reasons:
        return "Unknown/unresolved", reason, False
    raise ValueError(f"Unhandled event-loss reason: {reason!r}")


def _variable_types(model_name: str) -> dict[str, str]:
    types = {term: "numeric" for term in FIXED_TERMS}
    if model_name == "adjusted":
        types[ACT_TERM] = "categorical"
    types["subject_id"] = "group"
    return types


def _load_maps(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as payload:
        return {name: np.asarray(payload[name]) for name in payload.files}


def freeze_full_speech_act_mapping(config_path: Path) -> dict[str, Any]:
    """Freeze the exhaustive category and common fixed designs before EEG fitting."""

    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError(f"Configuration role must be {ROLE}")
    execution = _require_mapping(config.get("execution"), "execution")
    output_root = Path(execution["output_dir"])
    mapping_root = output_root / "mapping"
    if mapping_root.exists() and (
        not mapping_root.is_dir() or any(mapping_root.iterdir())
    ):
        raise FileExistsError(f"Frozen mapping already exists: {mapping_root}")
    # Snakemake creates the parent of the declared mapping outputs.
    mapping_root.mkdir(parents=True, exist_ok=True)

    audit_root = Path(execution["event_loss_audit_root"])
    ledger_path = audit_root / "event_reconciliation_12017.csv"
    ledger = pd.read_csv(ledger_path, low_memory=False)
    bundle = load_input_bundle(Path(execution["input_manifest"]), require_analysis_ready=True)
    validate_approved_settings(bundle, config)
    if len(ledger) != 12017 or ledger["event_id"].duplicated().any():
        raise ValueError("Event-loss ledger is not exactly 12,017 unique events")
    if tuple(ledger["event_id"].astype(str)) != tuple(bundle.event_ids):
        raise ValueError("Event-loss ledger does not preserve frozen EEG event order")
    if ledger["subject_id"].nunique() != 31:
        raise ValueError("Event-loss ledger does not retain all 31 participants")

    classified = [classify_full_speech_act(row) for row in ledger.to_dict("records")]
    mapping = ledger.copy()
    mapping[ACT_TERM] = [item[0] for item in classified]
    mapping["self_act_group_assignment_reason"] = [item[1] for item in classified]
    mapping["contiguous_fragment_reconstruction_applied"] = [item[2] for item in classified]
    mapping["self_act_group"] = pd.Categorical(
        mapping[ACT_TERM], categories=list(ACT_LEVELS), ordered=True
    )
    if mapping[ACT_TERM].isna().any() or len(mapping) != 12017:
        raise ValueError("Exhaustive category assignment failed")

    metadata = bundle.metadata.copy().reset_index(drop=True)
    metadata[ACT_TERM] = pd.Categorical(
        mapping[ACT_TERM], categories=list(ACT_LEVELS), ordered=True
    )
    scaled, scaling = scale_continuous_predictors(metadata)
    scaled[ACT_TERM] = metadata[ACT_TERM]
    from lmeeeg.core.design import build_design_spec

    designs = {
        name: build_design_spec(scaled, FORMULAS[name], _variable_types(name))
        for name in MODEL_NAMES
    }
    design_checks: dict[str, Any] = {}
    for name, design in designs.items():
        matrix = design.fixed_design_matrix
        rank = int(np.linalg.matrix_rank(matrix))
        if rank != matrix.shape[1]:
            raise ValueError(f"{name} fixed design is rank deficient ({rank}/{matrix.shape[1]})")
        design_checks[name] = {
            "shape": list(matrix.shape),
            "rank": rank,
            "columns": list(design.fixed_column_names),
        }
    expected_contrasts = {f"{ACT_TERM}[T.{level}]" for level in ACT_LEVELS[1:]}
    adjusted_columns = set(designs["adjusted"].fixed_column_names)
    if not expected_contrasts.issubset(adjusted_columns):
        raise ValueError("Adjusted design does not use FPP as the treatment reference")
    common = set(designs["comparison"].fixed_column_names)
    for column in common:
        before = designs["comparison"].fixed_design_matrix[:, list(designs["comparison"].fixed_column_names).index(column)]
        after = designs["adjusted"].fixed_design_matrix[:, list(designs["adjusted"].fixed_column_names).index(column)]
        if not np.array_equal(before, after):
            raise ValueError(f"Common fixed-design column changed: {column}")

    mapping.to_csv(mapping_root / "event_mapping_12017.csv", index=False)
    metadata.assign(**{ACT_TERM: mapping[ACT_TERM].astype(str)}).to_csv(
        mapping_root / "analysis_event_manifest_12017.csv", index=False
    )
    scaled.assign(**{ACT_TERM: mapping[ACT_TERM].astype(str)}).to_csv(
        mapping_root / "analysis_scaled_metadata_12017.csv", index=False
    )
    scaling_payload = {name: asdict(value) for name, value in scaling.items()}
    _atomic_json(mapping_root / "scaling_constants.json", scaling_payload)
    _atomic_npz(
        mapping_root / "fixed_design_matrices.npz",
        comparison=designs["comparison"].fixed_design_matrix,
        adjusted=designs["adjusted"].fixed_design_matrix,
        comparison_columns=np.asarray(designs["comparison"].fixed_column_names),
        adjusted_columns=np.asarray(designs["adjusted"].fixed_column_names),
    )

    category_counts = (
        mapping[ACT_TERM].value_counts(sort=False).rename_axis(ACT_TERM).reset_index(name="events")
    )
    category_counts.to_csv(mapping_root / "category_counts.csv", index=False)
    participant_counts = (
        mapping.groupby(["subject_id", ACT_TERM], observed=False)
        .size()
        .rename("events")
        .reset_index()
    )
    participant_counts.to_csv(mapping_root / "category_counts_by_participant.csv", index=False)
    participant_run_counts = (
        mapping.groupby(["subject_id", "run", ACT_TERM], observed=False)
        .size()
        .rename("events")
        .reset_index()
    )
    participant_run_counts.to_csv(mapping_root / "category_counts_by_participant_run.csv", index=False)
    variation = (
        mapping.groupby("subject_id")[ACT_TERM]
        .nunique()
        .rename("n_observed_self_act_groups")
        .reset_index()
    )
    variation.to_csv(mapping_root / "within_participant_variation.csv", index=False)
    unknown = mapping.loc[mapping[ACT_TERM] == "Unknown/unresolved"].copy()
    unknown_counts = (
        unknown.groupby("self_act_group_assignment_reason")
        .agg(
            events=("event_id", "size"),
            participants=("subject_id", "nunique"),
            participant_runs=("run", "size"),
        )
        .reset_index()
    )
    # Correct run coverage after aggregation rather than reporting row count.
    unknown_run_coverage = {
        str(reason): int(frame[["subject_id", "run"]].drop_duplicates().shape[0])
        for reason, frame in unknown.groupby("self_act_group_assignment_reason")
    }
    unknown_counts["participant_runs"] = unknown_counts[
        "self_act_group_assignment_reason"
    ].map(unknown_run_coverage)
    unknown_counts.to_csv(mapping_root / "unknown_reason_counts.csv", index=False)

    summary = {
        "status": "frozen_before_fitting",
        "created_utc": datetime.now(UTC).isoformat(),
        "events": int(len(mapping)),
        "unique_events": int(mapping["event_id"].nunique()),
        "participants": int(mapping["subject_id"].nunique()),
        "participant_runs": int(mapping[["subject_id", "run"]].drop_duplicates().shape[0]),
        "category_levels": list(ACT_LEVELS),
        "reference_level": "FPP",
        "category_counts": {
            str(getattr(row, ACT_TERM)): int(row.events)
            for row in category_counts.itertuples(index=False)
        },
        "unknown_reason_counts": {
            str(row.self_act_group_assignment_reason): int(row.events)
            for row in unknown_counts.itertuples(index=False)
        },
        "participants_with_one_observed_group": int((variation["n_observed_self_act_groups"] == 1).sum()),
        "participants_with_multiple_observed_groups": int((variation["n_observed_self_act_groups"] > 1).sum()),
        "fragment_reconstructions": int(mapping["contiguous_fragment_reconstruction_applied"].sum()),
        "event_id_order_sha256": sha256_json(mapping["event_id"].astype(str).tolist()),
        "event_loss_ledger": str(ledger_path.resolve()),
        "event_loss_ledger_sha256": sha256_file(ledger_path),
        "event_loss_audit_provenance_sha256": sha256_file(audit_root / "provenance.json"),
        "input_hashes": bundle.input_hashes,
        "scaling_constants": scaling_payload,
        "design_checks": design_checks,
        "unknown_interpretation": "preserves EEG observations but does not recover missing speech-act information",
    }
    _atomic_json(mapping_root / "mapping_summary.json", summary)
    shutil.copy2(config_path, output_root / "configuration.yaml")
    return summary


def _verify_comparison_reuse(
    comparison_root: Path,
    *,
    bundle: Any,
    metadata: pd.DataFrame,
    scaling_payload: Mapping[str, Any],
    schedules: np.ndarray,
    times: np.ndarray,
) -> dict[str, Any]:
    provenance = json.loads((comparison_root / "provenance.json").read_text())
    source_config = load_yaml(comparison_root / "configuration.yaml")
    source_schedule_path = comparison_root / "shared_permutation_schedule.npz"
    with np.load(source_schedule_path, allow_pickle=False) as payload:
        source_schedules = payload["indices"]
    current_software = runtime_audit()
    checks = {
        "events": provenance.get("n_events") == len(metadata) == 12017,
        "participants": provenance.get("n_subjects") == metadata["subject_id"].nunique() == 31,
        "input_hashes": provenance.get("input_hashes") == bundle.input_hashes,
        "formula": provenance.get("formula") == FORMULAS["comparison"],
        "estimation": provenance.get("estimation") == "REML",
        "random_effects": provenance.get("random_effects") == "subject_id random intercept only",
        "scaling": provenance.get("predictor_scaling", {}).get("constants") == scaling_payload,
        "n_resamples": provenance.get("n_resamples") == 1000,
        "seed": provenance.get("seed") == 20261001,
        "signals": provenance.get("signals") == list(SIGNALS),
        "tested_terms": provenance.get("tested_terms") == list(TESTED_TERMS),
        "optimizer": provenance.get("optimizer_policy", {}).get("primary") == "lbfgs",
        "optimizer_retries": provenance.get("optimizer_policy", {}).get("bounded_failed_node_retries") == ["powell", "cg"],
        "schedule_exact": np.array_equal(source_schedules, schedules),
        "schedule_sha256": sha256_file(source_schedule_path) == provenance.get("shared_schedule_sha256"),
        "source_config_signal": source_config.get("signals", {}).get("input_array") == "adjusted",
        "source_config_scaling": source_config.get("predictor_scaling", {}).get("ddof") == 0,
        "source_config_correction": source_config.get("inference", {}).get("correction_family") == "joint_2_predictors_3_signals_channels_times",
        "source_config_null": source_config.get("inference", {}).get("null_method") == "installed_lmeeeg_within_subject_reduced_residual_row_shuffle",
        "source_config_refit": source_config.get("inference", {}).get("lmm_refit_per_resample") is False,
        "software_provenance": provenance.get("runtime", {}).get("software")
        == current_software,
    }
    channel_names: tuple[str, ...] | None = None
    for signal in SIGNALS:
        maps = _load_maps(comparison_root / f"exploratory_maps__{signal}.npz")
        current_channels = tuple(str(value) for value in maps["channel_names"])
        checks[f"map_axes_{signal}"] = (
            maps["time_seconds"].shape == (128,)
            and np.array_equal(maps["time_seconds"], times)
            and len(current_channels) == 64
            and (channel_names is None or current_channels == channel_names)
        )
        channel_names = current_channels
    reusable = all(bool(value) for value in checks.values())
    return {
        "reusable": reusable,
        "checks": checks,
        "source_root": str(comparison_root.resolve()),
        "source_provenance_sha256": sha256_file(comparison_root / "provenance.json"),
        "source_configuration_sha256": sha256_file(comparison_root / "configuration.yaml"),
        "source_schedule_sha256": sha256_file(source_schedule_path),
        "source_runtime_software": provenance.get("runtime", {}).get("software"),
        "current_runtime_software": current_software,
    }


def _copy_reused_comparison(source: Path, output_root: Path) -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    target = output_root / "models" / "comparison"
    target.mkdir(parents=True, exist_ok=True)
    maps_by_signal: dict[str, dict[str, np.ndarray]] = {}
    for signal in SIGNALS:
        source_path = source / f"exploratory_maps__{signal}.npz"
        target_path = target / source_path.name
        shutil.copy2(source_path, target_path)
        maps_by_signal[signal] = _load_maps(target_path)
    shutil.copy2(source / "joint_null_maxima.npy", target / "joint_null_maxima.npy")
    for signal in SIGNALS:
        for effect in TESTED_TERMS:
            source_null = source / "checkpoints" / "null_maxima" / f"{signal}__{effect}.npy"
            target_null = output_root / "checkpoints" / "null_maxima" / "comparison" / source_null.name
            target_null.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_null, target_null)
    diagnostics = pd.read_csv(source / "fit_diagnostics.csv")
    diagnostics.insert(0, "model", "comparison")
    diagnostics.insert(1, "fit_origin", "reused_exact_full_sample_fit")
    return maps_by_signal, diagnostics


def _plot_side_by_side(
    output_root: Path,
    model_maps: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    times: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    combinations = [(effect, signal) for effect in TESTED_TERMS for signal in SIGNALS]
    fig, axes = plt.subplots(len(combinations), 3, figsize=(17, 20), constrained_layout=True)
    for row, (effect, signal) in enumerate(combinations):
        before = model_maps["comparison"][signal][f"marginal_ols_coefficient__{effect}"]
        after = model_maps["adjusted"][signal][f"marginal_ols_coefficient__{effect}"]
        difference = after - before
        shared_limit = max(float(np.max(np.abs(np.stack([before, after])))), 1e-12)
        diff_limit = max(float(np.max(np.abs(difference))), 1e-12)
        for column, (values, label, limit) in enumerate(
            ((before, "comparison", shared_limit), (after, "+ five-level self act", shared_limit), (difference, "adjusted - comparison", diff_limit))
        ):
            axes[row, column].imshow(values, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit, extent=[times[0], times[-1], 0, 64])
            axes[row, column].set(title=f"{effect} x {signal}: {label}", xlabel="Time before event (s)", ylabel="Channel index")
    fig.suptitle("Exploratory coefficient maps: identical 12,017-event sample", fontsize=15)
    fig.savefig(output_root / "coefficients_side_by_side.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(len(combinations), 2, figsize=(13, 20), constrained_layout=True)
    for row, (effect, signal) in enumerate(combinations):
        values = [model_maps[name][signal][f"observed_tfce__{effect}"] for name in MODEL_NAMES]
        limit = max(float(np.max(np.abs(np.stack(values)))), 1e-12)
        for column, model_name in enumerate(MODEL_NAMES):
            axes[row, column].imshow(values[column], aspect="auto", origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit, extent=[times[0], times[-1], 0, 64])
            p_values = model_maps[model_name][signal][f"joint_corrected_p__{effect}"]
            if np.any(p_values <= 0.05):
                axes[row, column].contour(times, np.arange(64), p_values <= 0.05, levels=[0.5], colors="black", linewidths=1.5)
            axes[row, column].set(title=f"{effect} x {signal}: {model_name}", xlabel="Time before event (s)", ylabel="Channel index")
    fig.suptitle("Exploratory TFCE; black contours mark p <= .05 within each model", fontsize=14)
    fig.savefig(output_root / "tfce_side_by_side.png", dpi=160)
    plt.close(fig)


def _coefficient_changes(
    output_root: Path,
    model_maps: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    for effect in TESTED_TERMS:
        for signal in SIGNALS:
            for estimator in ("marginal_ols_coefficient", "mixed_lmm_coefficient"):
                key = f"{estimator}__{effect}"
                before = model_maps["comparison"][signal][key]
                after = model_maps["adjusted"][signal][key]
                metrics = coefficient_change_metrics(before, after)
                rows.append({"label": "exploratory_descriptive_not_formal_between_model_test", "predictor": effect, "signal": signal, "estimator": estimator, **metrics})
                prefix = f"{signal}__{effect}__{estimator}"
                arrays[f"{prefix}__comparison"] = before
                arrays[f"{prefix}__adjusted"] = after
                arrays[f"{prefix}__difference"] = after - before
    table = pd.DataFrame(rows)
    table.to_csv(output_root / "descriptive_coefficient_changes.csv", index=False)
    _atomic_npz(output_root / "descriptive_coefficient_changes.npz", **arrays)
    return table


def _primary_checksums(output_root: Path) -> dict[str, str]:
    paths = [
        output_root / "configuration.yaml",
        output_root / "summary.json",
        output_root / "provenance.json",
        output_root / "predictor_signal_summary.csv",
        output_root / "descriptive_coefficient_changes.csv",
        output_root / "fit_diagnostics.csv",
        output_root / "coefficients_side_by_side.png",
        output_root / "tfce_side_by_side.png",
        output_root / "shared_permutation_schedule_across_models.npz",
        output_root / "mapping" / "event_mapping_12017.csv",
        output_root / "mapping" / "mapping_summary.json",
    ]
    for model_name in MODEL_NAMES:
        paths.append(output_root / "models" / model_name / "joint_null_maxima.npy")
        paths.extend(output_root / "models" / model_name / f"exploratory_maps__{signal}.npz" for signal in SIGNALS)
    return {str(path.relative_to(output_root)): sha256_file(path) for path in paths}


def run_full_speech_act_control(config_path: Path) -> dict[str, Any]:
    """Run or resume the full-sample adjusted model, reusing an exact comparison."""

    started = time.monotonic()
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError(f"Configuration role must be {ROLE}")
    execution = _require_mapping(config.get("execution"), "execution")
    if execution.get("mode") != "full_speech_act_control_resumable":
        raise ValueError("execution.mode must be full_speech_act_control_resumable")
    output_root = Path(execution["output_dir"])
    mapping_root = output_root / "mapping"
    mapping_path = mapping_root / "event_mapping_12017.csv"
    mapping_summary_path = mapping_root / "mapping_summary.json"
    if not mapping_path.is_file() or not mapping_summary_path.is_file():
        raise RuntimeError("Freeze the exhaustive event mapping before fitting")
    preflight = _preflight(output_root, execution)
    lock = output_root / ".active.lock"
    _acquire_lock(lock)
    try:
        mapping = pd.read_csv(mapping_path, low_memory=False)
        mapping[ACT_TERM] = pd.Categorical(mapping[ACT_TERM], categories=list(ACT_LEVELS), ordered=True)
        bundle = load_input_bundle(Path(execution["input_manifest"]), require_analysis_ready=True)
        validate_approved_settings(bundle, config)
        if tuple(mapping["event_id"].astype(str)) != tuple(bundle.event_ids):
            raise ValueError("Frozen mapping and EEG arrays differ in event identity/order")
        metadata = bundle.metadata.copy().reset_index(drop=True)
        metadata[ACT_TERM] = mapping[ACT_TERM]
        scaling_payload = json.loads((mapping_root / "scaling_constants.json").read_text())
        scaled, scaling = scale_continuous_predictors(metadata, constants=scaling_payload)
        scaled[ACT_TERM] = metadata[ACT_TERM]
        from lmeeeg.core.design import build_design_spec

        designs = {name: build_design_spec(scaled, FORMULAS[name], _variable_types(name)) for name in MODEL_NAMES}
        for name, design in designs.items():
            if np.linalg.matrix_rank(design.fixed_design_matrix) != design.fixed_design_matrix.shape[1]:
                raise ValueError(f"{name} fixed design is rank deficient at execution")

        inference = _require_mapping(config.get("inference"), "inference")
        if int(inference["n_resamples"]) != 1000 or int(inference["seed"]) != 20261001:
            raise ValueError("Approved run requires 1,000 resamples and frozen seed 20261001")
        schedules = shared_within_subject_schedules(metadata["subject_id"], n_resamples=1000, seed=20261001)
        schedule_path = output_root / "shared_permutation_schedule_across_models.npz"
        comparison_root = Path(execution["comparison_source_root"])

        time_masks = _require_mapping(config.get("statistical_time_masks"), "statistical_time_masks")
        time_indices = {signal: _time_indices(bundle.epoch_time_seconds, time_masks[signal]) for signal in SIGNALS}
        if any(len(value) != 128 for value in time_indices.values()):
            raise ValueError("Every statistical domain must contain 128 samples")
        indices = time_indices[SIGNALS[0]]
        if any(not np.array_equal(indices, time_indices[signal]) for signal in SIGNALS[1:]):
            raise ValueError("Statistical time indices differ by signal")
        times = bundle.epoch_time_seconds[indices]
        reuse = _verify_comparison_reuse(
            comparison_root,
            bundle=bundle,
            metadata=metadata,
            scaling_payload=scaling_payload,
            schedules=schedules,
            times=times,
        )
        _atomic_json(output_root / "comparison_reuse_verification.json", reuse)
        if not reuse["reusable"]:
            failed = [name for name, value in reuse["checks"].items() if not value]
            raise RuntimeError("Full-sample comparison is not exactly reusable: " + ", ".join(failed))
        source_schedule = comparison_root / "shared_permutation_schedule.npz"
        if schedule_path.exists():
            with np.load(schedule_path, allow_pickle=False) as payload:
                if not np.array_equal(payload["indices"], schedules):
                    raise RuntimeError("Stored shared schedule differs")
        else:
            shutil.copy2(source_schedule, schedule_path)

        input_signature = sha256_json({
            "config_sha256": sha256_file(config_path),
            "input_hashes": bundle.input_hashes,
            "mapping_sha256": sha256_file(mapping_path),
            "formulas": FORMULAS,
            "comparison_source_provenance": reuse["source_provenance_sha256"],
        })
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
                "comparison_reused": True,
                "completed_fit_channels": [],
                "completed_null_families": [],
            }
            _atomic_json(state_path, state)

        all_model_maps: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        comparison_maps, comparison_diagnostics = _copy_reused_comparison(comparison_root, output_root)
        all_model_maps["comparison"] = comparison_maps
        all_diagnostics = [comparison_diagnostics]

        spatial, adjacency_metadata = build_spatial_adjacency(bundle.channel_names, _require_mapping(config.get("adjacency"), "adjacency"))
        prepared_adjacency = _prepare_tfce_adjacency(spatial, n_channels=64, n_times=128)
        threshold_spec = _require_mapping(inference.get("tfce_threshold"), "tfce_threshold")
        threshold = {"start": float(threshold_spec["start"]), "step": float(threshold_spec["step"])}
        retries = tuple(_require_mapping(config.get("model"), "model").get("optimizer_retries", ("powell", "cg")))
        null_chunk = int(execution.get("null_checkpoint_chunk", 10))
        model_name = "adjusted"
        model_root = output_root / "models" / model_name
        model_root.mkdir(parents=True, exist_ok=True)
        checkpoints = output_root / "checkpoints" / "observed_fits" / model_name
        family_null_paths: dict[tuple[str, str], Path] = {}
        signal_maps: dict[str, dict[str, np.ndarray]] = {}
        for signal_index, signal in enumerate(SIGNALS):
            fit_signature = sha256_json({"input": input_signature, "model": model_name, "formula": FORMULAS[model_name], "signal": signal, "times": indices.tolist(), "retries": retries})
            for channel_index in range(64):
                if _valid_fit_checkpoint(checkpoints, signal=signal, channel_index=channel_index, signature=fit_signature, n_events=len(metadata), n_times=128):
                    continue
                fit_started = time.monotonic()
                eeg = bundle.adjusted[signal_index, :, channel_index : channel_index + 1, :][..., indices]
                if not np.all(np.isfinite(eeg)):
                    raise RuntimeError(f"Nonfinite adjusted data at {signal}/channel {channel_index}")
                fit = fit_preliminary_lmeeeg(
                    eeg,
                    scaled,
                    grouping_terms=("subject_id",),
                    formula=FORMULAS[model_name],
                    variable_types=_variable_types(model_name),
                    optimizer_retries=retries,
                )
                _write_fit_checkpoint(checkpoints, signal=signal, channel_index=channel_index, fit=fit, signature=fit_signature, elapsed_seconds=time.monotonic() - fit_started)
                if fit.convergence_summary.n_failed:
                    state.update(status="observed_fit_failure", failed_signal=signal, failed_channel_index=channel_index)
                    _atomic_json(state_path, state)
                    raise RuntimeError(f"Unresolved adjusted fit at {signal}/channel {channel_index}")
                key = f"adjusted/{signal}/channel_{channel_index:02d}"
                if key not in state["completed_fit_channels"]:
                    state["completed_fit_channels"].append(key)
                state.update(updated_at=datetime.now(UTC).isoformat(), peak_rss_gib=_peak_rss_gib())
                _atomic_json(state_path, state)

            marginal, maps, diagnostics = _load_signal_checkpoints(checkpoints, signal, n_events=len(metadata), n_channels=64, n_times=128)
            if not diagnostics["converged"].astype(bool).all():
                raise RuntimeError(f"Adjusted checkpoints contain unresolved nodes for {signal}")
            diagnostics.insert(0, "model", "adjusted")
            diagnostics.insert(1, "fit_origin", "new_full_sample_five_level_fit")
            all_diagnostics.append(diagnostics)
            maps["channel_names"] = np.asarray(bundle.channel_names)
            maps["time_seconds"] = times
            for effect in TESTED_TERMS:
                prepared = prepare_effect_arrays(marginal, designs[model_name].fixed_design_matrix, designs[model_name].fixed_column_names, effect)
                from lmeeeg.backends.correction._regression import compute_effect_t_statistics

                observed_t = compute_effect_t_statistics(**prepared).reshape(64, 128)
                observed_tfce = mne_two_sided_tfce(observed_t, prepared_adjacency=prepared_adjacency, threshold=threshold)
                maps[f"observed_t__{effect}"] = observed_t
                maps[f"observed_tfce__{effect}"] = observed_tfce
                family_path = output_root / "checkpoints" / "null_maxima" / "adjusted" / f"{signal}__{effect}.npy"
                family_null_paths[(signal, effect)] = family_path
                maxima = np.load(family_path) if family_path.exists() else np.full(1000, np.nan)
                if maxima.shape != (1000,):
                    raise RuntimeError(f"Malformed null checkpoint: {family_path}")
                missing = np.flatnonzero(~np.isfinite(maxima))
                start_at = int(missing[0]) if len(missing) else 1000
                if len(missing) and not np.array_equal(missing, np.arange(start_at, 1000)):
                    raise RuntimeError(f"Non-contiguous null checkpoint gap: {family_path}")
                for start_index in range(start_at, 1000, null_chunk):
                    stop_index = min(start_index + null_chunk, 1000)
                    t_batch = batched_permuted_t_statistics(schedules=schedules[start_index:stop_index], **prepared)
                    for within, statistic in enumerate(t_batch):
                        tfce = mne_two_sided_tfce(statistic.reshape(64, 128), prepared_adjacency=prepared_adjacency, threshold=threshold)
                        maxima[start_index + within] = float(np.max(np.abs(tfce)))
                    _atomic_npy(family_path, maxima)
                    state.update(updated_at=datetime.now(UTC).isoformat(), null_progress={"model": "adjusted", "signal": signal, "effect": effect, "completed": stop_index}, peak_rss_gib=_peak_rss_gib())
                    _atomic_json(state_path, state)
                family_key = f"adjusted/{signal}/{effect}"
                if family_key not in state["completed_null_families"]:
                    state["completed_null_families"].append(family_key)
                del prepared
            signal_maps[signal] = maps
            del marginal

        joint_null = np.max(np.stack([np.load(family_null_paths[(signal, effect)]) for signal in SIGNALS for effect in TESTED_TERMS]), axis=0)
        _atomic_npy(model_root / "joint_null_maxima.npy", joint_null)
        for signal in SIGNALS:
            maps = signal_maps[signal]
            for effect in TESTED_TERMS:
                tfce = maps[f"observed_tfce__{effect}"]
                maps[f"joint_corrected_p__{effect}"] = (1 + np.sum(joint_null[:, None, None] >= np.abs(tfce)[None], axis=0)) / 1001
            _atomic_npz(model_root / f"exploratory_maps__{signal}.npz", **maps)
        all_model_maps["adjusted"] = signal_maps

        diagnostics = pd.concat(all_diagnostics, ignore_index=True)
        diagnostics.to_csv(output_root / "fit_diagnostics.csv", index=False)
        result_rows: list[dict[str, Any]] = []
        for current_model in MODEL_NAMES:
            for signal in SIGNALS:
                result_rows.extend(_result_rows(current_model, signal, all_model_maps[current_model][signal], bundle.channel_names, times))
        result_table = pd.DataFrame(result_rows)
        result_table.to_csv(output_root / "predictor_signal_summary.csv", index=False)
        changes = _coefficient_changes(output_root, all_model_maps)
        _plot_side_by_side(output_root, all_model_maps, times)

        mapping_summary = json.loads(mapping_summary_path.read_text())
        elapsed = time.monotonic() - started
        provenance = {
            "role": ROLE,
            "status": "complete_exploratory_full_speech_act_control",
            "label": "exploratory",
            "input_signature": input_signature,
            "input_manifest": str(Path(execution["input_manifest"]).resolve()),
            "input_hashes": bundle.input_hashes,
            "mapping_summary_sha256": sha256_file(mapping_summary_path),
            "event_mapping_sha256": sha256_file(mapping_path),
            "mapping": mapping_summary,
            "formulas": FORMULAS,
            "estimation": "REML",
            "random_effects": "subject_id random intercept only",
            "comparison_reuse": reuse,
            "speech_act_control": {
                "term": ACT_TERM,
                "levels": list(ACT_LEVELS),
                "reference": "FPP",
                "contrasts_not_tested": True,
                "unknown_interpretation": "preserves observations but does not recover missing speech-act information",
            },
            "predictor_scaling": {"method": "fixed global centring and population-SD scaling once on all 12,017 events", "same_constants_both_models": True, "constants": {name: asdict(value) for name, value in scaling.items()}},
            "signals": list(SIGNALS),
            "tested_terms": list(TESTED_TERMS),
            "n_events": len(metadata),
            "n_subjects": int(metadata["subject_id"].nunique()),
            "n_participant_runs": int(metadata[["subject_id", "run"]].drop_duplicates().shape[0]),
            "n_resamples": 1000,
            "seed": 20261001,
            "shared_schedule_across_models": True,
            "shared_schedule_sha256": sha256_file(schedule_path),
            "correction_scope": "separate within each model; 2 predictors x 3 signals x 64 channels x 128 times",
            "correction_not_across_model_specifications": True,
            "null_construction": "Within-subject row permutation of reduced-model residualized marginalized EEG; no LMM refit per resample.",
            "tfce": {"two_sided": True, "threshold": threshold, "adjacency": adjacency_metadata, "monte_carlo_minimum_p": 1 / 1001},
            "runtime": {"elapsed_seconds": elapsed, "peak_rss_gib": _peak_rss_gib(), "output_storage_gib": _directory_size_gib(output_root), "preflight": preflight, "software": runtime_audit()},
            "limitations": [
                "Exploratory analysis with provisional corrected p-values.",
                "Unknown/unresolved preserves EEG observations but does not recover missing speech-act information.",
                "A threshold crossing or coefficient change is not a formal between-model difference and does not establish mediation.",
                "Subject random intercept only; dyad and random slopes are not modelled.",
                "Within-subject row shuffles do not preserve run, serial, or overlapping-epoch dependence.",
                "The full approved domain was used without selecting channels or times from previous maps.",
            ],
        }
        _atomic_json(output_root / "provenance.json", provenance)
        summary = {
            "status": provenance["status"],
            "label": "exploratory",
            "events": len(metadata),
            "participants": int(metadata["subject_id"].nunique()),
            "participant_runs": int(metadata[["subject_id", "run"]].drop_duplicates().shape[0]),
            "category_counts": mapping_summary["category_counts"],
            "comparison_reused_after_exact_verification": True,
            "adjusted_fit_channels": len(state["completed_fit_channels"]),
            "adjusted_null_families": len(state["completed_null_families"]),
            "unresolved_fit_nodes": int((~diagnostics["converged"].astype(bool)).sum()),
            "minimum_within_model_joint_corrected_p": float(result_table["minimum_within_model_joint_corrected_p"].min()),
            "elapsed_seconds": elapsed,
            "peak_rss_gib": _peak_rss_gib(),
            "output_storage_gib": _directory_size_gib(output_root),
        }
        _atomic_json(output_root / "summary.json", summary)
        primary_changes = changes.loc[changes["estimator"] == "marginal_ols_coefficient"]
        lines = [
            "# Exploratory full-sample speech-act control",
            "",
            "These results are **exploratory**.",
            "",
            f"All {len(metadata):,} EEG-eligible events from {metadata['subject_id'].nunique()} participants are retained in both models. The comparison fit was reused only after exact input, scaling, policy, schedule, channel, and time-grid checks passed.",
            "",
            "Unknown/unresolved is a missing-information control category. It preserves observations but does not recover speech-act information or establish absence of an act.",
            "",
            "## Category counts",
            "",
            pd.read_csv(mapping_root / "category_counts.csv").to_markdown(index=False),
            "",
            "## Unknown reasons",
            "",
            pd.read_csv(mapping_root / "unknown_reason_counts.csv").to_markdown(index=False),
            "",
            "## Predictor x signal results",
            "",
            result_table.to_markdown(index=False),
            "",
            "## Full-domain descriptive coefficient changes",
            "",
            primary_changes.to_markdown(index=False),
            "",
            "Correction is joint within each model across both tested predictors, all three signals, all 64 channels, and all 128 time samples; it is not correction across model specifications.",
            "",
            "Threshold crossings and coefficient-map changes are descriptive model comparisons, not formal between-model tests, mediation evidence, or proof that speech acts explain an effect.",
            "",
        ]
        (output_root / "report.md").write_text("\n".join(lines))
        state.update(status="complete", completed_at=datetime.now(UTC).isoformat(), elapsed_seconds=elapsed, peak_rss_gib=_peak_rss_gib())
        _atomic_json(state_path, state)
        checksums = _primary_checksums(output_root)
        (output_root / "primary_output_checksums.sha256").write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items())))
        return provenance
    except Exception as error:
        if (output_root / "run_state.json").exists():
            state = json.loads((output_root / "run_state.json").read_text())
            if state.get("status") not in {"observed_fit_failure", "complete"}:
                state["status"] = "interrupted_or_failed_resumable"
            state.update(last_error=f"{type(error).__name__}: {error}", updated_at=datetime.now(UTC).isoformat(), peak_rss_gib=_peak_rss_gib())
            _atomic_json(output_root / "run_state.json", state)
        raise
    finally:
        lock.unlink(missing_ok=True)


def verify_full_speech_act_control_outputs(config_path: Path) -> dict[str, Any]:
    """Independently verify the completed package and its exhaustive mapping."""

    config = load_yaml(Path(config_path).resolve())
    output_root = Path(_require_mapping(config.get("execution"), "execution")["output_dir"])
    state = json.loads((output_root / "run_state.json").read_text())
    summary = json.loads((output_root / "summary.json").read_text())
    provenance = json.loads((output_root / "provenance.json").read_text())
    mapping = pd.read_csv(output_root / "mapping" / "event_mapping_12017.csv", low_memory=False)
    mapping_summary = json.loads((output_root / "mapping" / "mapping_summary.json").read_text())
    if state.get("status") != "complete" or summary.get("status") != provenance.get("status"):
        raise ValueError("Analysis package is not consistently complete")
    if len(mapping) != 12017 or mapping["event_id"].nunique() != 12017 or mapping["subject_id"].nunique() != 31:
        raise ValueError("Exhaustive event/participant cardinality failed")
    if mapping[ACT_TERM].isna().any() or set(mapping[ACT_TERM]) != set(ACT_LEVELS):
        raise ValueError("Five-level event mapping is incomplete")
    if mapping[ACT_TERM].value_counts().to_dict() != mapping_summary["category_counts"]:
        raise ValueError("Category counts differ from frozen summary")
    with np.load(output_root / "mapping" / "fixed_design_matrices.npz", allow_pickle=False) as payload:
        design_checks = {}
        for model_name, width in (("comparison", 6), ("adjusted", 10)):
            matrix = payload[model_name]
            rank = int(np.linalg.matrix_rank(matrix))
            if matrix.shape != (12017, width) or rank != width:
                raise ValueError(f"Malformed or rank-deficient {model_name} design")
            design_checks[model_name] = {"shape": list(matrix.shape), "rank": rank}
    with np.load(output_root / "shared_permutation_schedule_across_models.npz", allow_pickle=False) as payload:
        schedules = payload["indices"]
    if schedules.shape != (1000, 12017):
        raise ValueError("Shared schedule has the wrong shape")
    subject_codes, _ = pd.factorize(mapping["subject_id"], sort=True)
    if not np.all(subject_codes[schedules] == subject_codes[None, :]):
        raise ValueError("Shared schedule crosses subjects")
    diagnostics = pd.read_csv(output_root / "fit_diagnostics.csv")
    if len(diagnostics) != 2 * 3 * 64 * 128 or not diagnostics["converged"].astype(bool).all():
        raise ValueError("Fit diagnostics are incomplete or unresolved")
    result = pd.read_csv(output_root / "predictor_signal_summary.csv")
    if len(result) != 12:
        raise ValueError("Predictor-by-signal summary does not have 12 rows")
    map_checks: dict[str, Any] = {}
    for model_name in MODEL_NAMES:
        joint = np.load(output_root / "models" / model_name / "joint_null_maxima.npy")
        if joint.shape != (1000,) or not np.all(np.isfinite(joint)):
            raise ValueError(f"Malformed {model_name} joint null")
        for signal in SIGNALS:
            maps = _load_maps(output_root / "models" / model_name / f"exploratory_maps__{signal}.npz")
            for effect in TESTED_TERMS:
                for prefix in ("observed_t", "observed_tfce", "joint_corrected_p"):
                    if maps[f"{prefix}__{effect}"].shape != (64, 128):
                        raise ValueError(f"Malformed map {model_name}/{signal}/{effect}/{prefix}")
                p_values = maps[f"joint_corrected_p__{effect}"]
                if not np.all(np.isfinite(p_values)) or np.min(p_values) < 1 / 1001 or np.max(p_values) > 1:
                    raise ValueError("Corrected p-values are invalid")
            map_checks[f"{model_name}/{signal}"] = True
    if not json.loads((output_root / "comparison_reuse_verification.json").read_text())["reusable"]:
        raise ValueError("Comparison reuse was not exactly verified")
    for figure in ("coefficients_side_by_side.png", "tfce_side_by_side.png"):
        if (output_root / figure).stat().st_size < 10_000:
            raise ValueError(f"Figure unexpectedly small: {figure}")
    verification = {
        "status": "verified_complete",
        "verified_utc": datetime.now(UTC).isoformat(),
        "events": 12017,
        "participants": 31,
        "participant_runs": int(mapping[["subject_id", "run"]].drop_duplicates().shape[0]),
        "category_counts": mapping_summary["category_counts"],
        "design_checks": design_checks,
        "shared_schedule_shape": list(schedules.shape),
        "shared_schedule_stays_within_subject": True,
        "comparison_reuse_exactly_verified": True,
        "fit_diagnostic_nodes": len(diagnostics),
        "unresolved_fit_nodes": 0,
        "map_checks": map_checks,
        "primary_output_checksums": _primary_checksums(output_root),
    }
    _atomic_json(output_root / "verification.json", verification)
    return verification
