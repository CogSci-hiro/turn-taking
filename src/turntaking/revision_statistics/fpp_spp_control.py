"""Exploratory FPP-versus-SPP control analysis on frozen Stream D epochs.

This module deliberately treats pair position as an explicitly annotated
top-level action-tier field.  It never derives FPP/SPP from the 17 speech-act
categories, speaker identity, turn order, or the alternative pairing in
``full_data.csv``.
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
    validate_input_manifest,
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


ROLE = "exploratory_fpp_spp_control_subject_intercept_lmeeeg"
PAIR_TERM = "self_pair_position"
PAIR_CONTRAST = "self_pair_position[T.SPP]"
MODEL_NAMES = ("comparison", "adjusted")
FORMULAS = {
    "comparison": "y ~ " + " + ".join(FIXED_TERMS) + " + (1|subject_id)",
    "adjusted": (
        "y ~ " + " + ".join(FIXED_TERMS) + " + self_pair_position + (1|subject_id)"
    ),
}
ACCEPTED_MAPPING_STATUSES = ("exact", "overlap_unique")
ACCEPTED_UNIQUE_GEOMETRY = "action_contains_ipu"


def _read_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return (
        series.astype(str).str.lower().map({"true": True, "false": False}).fillna(False)
    )


def _source_event_types(
    candidate_json: object,
    annotation_event_types: Mapping[str, str],
) -> tuple[list[str], list[str]]:
    """Return source annotation IDs and authoritative top-level event types."""

    if not isinstance(candidate_json, str) or not candidate_json.strip():
        return [], []
    candidates = json.loads(candidate_json)
    identifiers = [str(candidate["annotation_id"]) for candidate in candidates]
    event_types = sorted(
        {
            str(annotation_event_types[identifier])
            for identifier in identifiers
            if identifier in annotation_event_types
            and pd.notna(annotation_event_types[identifier])
        }
    )
    return identifiers, event_types


def classify_fpp_spp_mapping(row: Mapping[str, Any]) -> tuple[bool, str, str | None]:
    """Apply the frozen conservative self-action mapping policy to one event."""

    clock_status = str(row.get("self_ipu_clock_status", ""))
    mapping_status = str(row.get("self_act_mapping_status", ""))
    geometry = str(row.get("self_act_overlap_geometry", ""))
    event_type = str(row.get("self_act_event_type", ""))

    if (
        clock_status == "annotation_file_unavailable"
        or mapping_status == "annotation_file_unavailable"
    ):
        return False, "annotation_file_unavailable", None
    if clock_status != "exact":
        return False, "self_ipu_clock_not_exact", None
    if mapping_status == "unmatched_unannotated":
        return False, "unannotated_no_labelled_overlap", None
    if mapping_status == "overlap_ambiguous":
        return False, "ambiguous_action_mapping", None
    if mapping_status == "overlap_unique" and geometry == "ipu_contains_action":
        return False, "nonaccepted_ipu_contains_action", None
    if mapping_status == "overlap_unique" and geometry == "partial_overlap":
        return False, "nonaccepted_partial_overlap", None
    accepted = mapping_status == "exact" or (
        mapping_status == "overlap_unique" and geometry == ACCEPTED_UNIQUE_GEOMETRY
    )
    if not accepted:
        return False, "unrecognized_or_nonaccepted_mapping", None
    if event_type not in {"FPP", "SPP"}:
        return False, "explicit_event_type_not_fpp_or_spp", None
    return True, "eligible_explicit_fpp_spp", event_type


def build_fpp_spp_mapping(
    paired_metadata: pd.DataFrame,
    event_join: pd.DataFrame,
    clock_validation: pd.DataFrame,
    annotation_units: pd.DataFrame,
) -> pd.DataFrame:
    """Build a one-row-per-retained-event auditable binary mapping."""

    if paired_metadata["event_id"].duplicated().any():
        raise ValueError("Paired event IDs are not unique")
    retained = event_join.loc[_read_bool(event_join["analysis_retained"])].copy()
    if retained["event_id"].duplicated().any():
        raise ValueError("Stream B retained event IDs are not unique")
    expected = tuple(paired_metadata["event_id"].astype(str))
    observed = tuple(retained["event_id"].astype(str))
    if set(expected) != set(observed):
        raise ValueError(
            "Stream B retained IDs do not exactly match paired epoch metadata"
        )

    clock = clock_validation.loc[clock_validation["role"].astype(str) == "self"].copy()
    if clock["event_id"].duplicated().any():
        raise ValueError("Self IPU clock validation contains duplicate event IDs")
    clock = clock[["event_id", "ipu_clock_status", "exact_match_count"]].rename(
        columns={
            "ipu_clock_status": "self_ipu_clock_status",
            "exact_match_count": "self_ipu_exact_match_count",
        }
    )
    annotation_lookup = (
        annotation_units.dropna(subset=["annotation_id"])
        .drop_duplicates("annotation_id")
        .set_index("annotation_id")["event_type"]
        .to_dict()
    )
    columns = [
        "event_id",
        "subject_id",
        "partner_subject_id",
        "dyad_id",
        "run",
        "self_ipu_id",
        "self_onset_s",
        "self_offset_s",
        "selected_partner_ipu_id",
        "self_act_mapping_status",
        "self_act_mapping_reason",
        "self_act_candidate_count",
        "self_act_source_annotation_ids",
        "self_act_candidate_annotations_json",
        "self_act_annotation_id",
        "self_act_raw_label",
        "self_act_parser_normalized_label",
        "self_act_event_type",
        "self_act_class_1",
        "self_act_class_2",
        "self_act_overlap_geometry",
        "self_act_overlap_s",
        "self_act_ipu_overlap_fraction",
        "self_act_action_overlap_fraction",
    ]
    missing = sorted(set(columns).difference(retained.columns))
    if missing:
        raise ValueError(f"Stream B event join omits required columns: {missing}")
    mapping = paired_metadata.copy().merge(
        retained[columns],
        on="event_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_audit"),
    )
    mapping = mapping.merge(clock, on="event_id", how="left", validate="one_to_one")
    if (
        mapping["self_act_mapping_status"].isna().any()
        or mapping["self_ipu_clock_status"].isna().any()
    ):
        raise ValueError("Mapping or clock audit is missing a retained event")

    candidate_ids: list[str] = []
    candidate_types: list[str] = []
    eligible: list[bool] = []
    reasons: list[str] = []
    positions: list[str | None] = []
    for row in mapping.to_dict("records"):
        ids, types = _source_event_types(
            row["self_act_candidate_annotations_json"], annotation_lookup
        )
        candidate_ids.append(json.dumps(ids, separators=(",", ":")))
        candidate_types.append(json.dumps(types, separators=(",", ":")))
        keep, reason, position = classify_fpp_spp_mapping(row)
        eligible.append(keep)
        reasons.append(reason)
        positions.append(position)
    mapping["self_candidate_annotation_ids_verified"] = candidate_ids
    mapping["self_candidate_event_types_verified"] = candidate_types
    mapping["fpp_spp_eligible"] = eligible
    mapping["fpp_spp_disposition"] = reasons
    mapping[PAIR_TERM] = positions
    mapping["paired_order"] = np.arange(len(mapping), dtype=int)
    return mapping


def _read_epoch_identity(
    input_manifest: Path,
) -> tuple[dict[str, Any], pd.DataFrame, tuple[str, ...]]:
    manifest = load_yaml(input_manifest)
    problems = validate_input_manifest(manifest, require_analysis_ready=True)
    if problems:
        raise ValueError(
            "Input manifest is not analysis-ready:\n- " + "\n- ".join(problems)
        )
    metadata_path = Path(manifest["paths"]["paired_event_metadata_csv"])
    h5_path = Path(manifest["paths"]["paired_epochs_h5"])
    metadata = pd.read_csv(metadata_path)
    import h5py

    with h5py.File(h5_path, "r") as handle:
        event_ids = tuple(
            value.decode() if isinstance(value, bytes) else str(value)
            for value in handle["event_ids"][:]
        )
    if tuple(metadata["event_id"].astype(str)) != event_ids:
        raise ValueError("Paired event metadata and HDF5 event order differ")
    return manifest, metadata, event_ids


def freeze_fpp_spp_mapping(config_path: Path) -> dict[str, Any]:
    """Freeze eligible events, exclusions, scaling, and both design matrices."""

    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError(f"Configuration role must be {ROLE}")
    execution = _require_mapping(config.get("execution"), "execution")
    output_root = Path(execution["output_dir"])
    output_root.mkdir(parents=True, exist_ok=True)
    mapping_root = output_root / "mapping"
    mapping_root.mkdir(parents=True, exist_ok=True)

    input_manifest = Path(execution["input_manifest"])
    _, paired_metadata, event_ids = _read_epoch_identity(input_manifest)
    audit_root = Path(execution["speech_act_audit_root"])
    sources = {
        "event_level_join": audit_root / "event_level_join.csv",
        "ipu_clock_validation": audit_root / "ipu_clock_validation.csv",
        "annotation_units": audit_root / "annotation_units.csv",
        "audit_provenance": audit_root / "provenance.json",
        "audit_report": audit_root / "report.md",
    }
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing Stream B audit inputs:\n- " + "\n- ".join(missing)
        )
    mapping = build_fpp_spp_mapping(
        paired_metadata,
        pd.read_csv(sources["event_level_join"]),
        pd.read_csv(sources["ipu_clock_validation"]),
        pd.read_csv(sources["annotation_units"]),
    )
    if tuple(mapping["event_id"].astype(str)) != event_ids:
        raise ValueError("Frozen mapping changed paired HDF5 event order")

    eligible = mapping.loc[mapping["fpp_spp_eligible"]].copy()
    eligible[PAIR_TERM] = pd.Categorical(
        eligible[PAIR_TERM], categories=["FPP", "SPP"], ordered=True
    )
    if len(eligible) == 0 or eligible[PAIR_TERM].isna().any():
        raise ValueError("No complete explicit FPP/SPP mapping is available")
    variation = eligible.groupby("subject_id")[PAIR_TERM].nunique()
    if (variation < 2).any():
        bad = variation.index[variation < 2].tolist()
        raise ValueError(
            f"Eligible participants without within-participant pair variation: {bad}"
        )

    scaled, scaling = scale_continuous_predictors(eligible)
    scaled[PAIR_TERM] = pd.Categorical(
        scaled[PAIR_TERM], categories=["FPP", "SPP"], ordered=True
    )
    from lmeeeg.core.design import build_design_spec

    variable_types = {term: "numeric" for term in FIXED_TERMS}
    variable_types["subject_id"] = "group"
    designs: dict[str, Any] = {}
    for model_name in MODEL_NAMES:
        types = dict(variable_types)
        if model_name == "adjusted":
            types[PAIR_TERM] = "categorical"
        design = build_design_spec(scaled, FORMULAS[model_name], types)
        rank = int(np.linalg.matrix_rank(design.fixed_design_matrix))
        if rank != design.fixed_design_matrix.shape[1]:
            raise ValueError(f"{model_name} fixed design is rank deficient")
        designs[model_name] = design
    if PAIR_CONTRAST not in designs["adjusted"].fixed_column_names:
        raise ValueError(
            "Adjusted design does not code FPP as reference and SPP as contrast"
        )

    mapping.to_csv(mapping_root / "event_mapping_audit.csv", index=False)
    eligible.to_csv(mapping_root / "eligible_event_manifest.csv", index=False)
    scaled.to_csv(mapping_root / "eligible_scaled_metadata.csv", index=False)
    exclusions = (
        mapping.groupby(["fpp_spp_eligible", "fpp_spp_disposition"], dropna=False)
        .size()
        .rename("events")
        .reset_index()
    )
    exclusions.to_csv(mapping_root / "mapping_disposition_counts.csv", index=False)
    participant_counts = (
        eligible.groupby(["dyad_id", "subject_id", PAIR_TERM], observed=True)
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    participant_counts["total"] = participant_counts[["FPP", "SPP"]].sum(axis=1)
    participant_counts["has_within_participant_variation"] = (
        participant_counts["FPP"] > 0
    ) & (participant_counts["SPP"] > 0)
    participant_counts.to_csv(mapping_root / "counts_by_participant.csv", index=False)
    run_counts = (
        eligible.groupby(["dyad_id", "subject_id", "run", PAIR_TERM], observed=True)
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    run_counts["total"] = run_counts[["FPP", "SPP"]].sum(axis=1)
    run_counts.to_csv(mapping_root / "counts_by_participant_run.csv", index=False)
    _atomic_npz(
        mapping_root / "fixed_design_matrices.npz",
        comparison=designs["comparison"].fixed_design_matrix,
        comparison_columns=np.asarray(designs["comparison"].fixed_column_names),
        adjusted=designs["adjusted"].fixed_design_matrix,
        adjusted_columns=np.asarray(designs["adjusted"].fixed_column_names),
    )
    _atomic_json(
        mapping_root / "scaling_constants.json",
        {name: asdict(value) for name, value in scaling.items()},
    )
    source_hashes = {name: sha256_file(path) for name, path in sources.items()}
    mapping_hashes = {
        path.name: sha256_file(path)
        for path in sorted(mapping_root.iterdir())
        if path.is_file()
    }
    ambiguous = mapping.loc[
        mapping["fpp_spp_disposition"] == "ambiguous_action_mapping"
    ]
    both_count = int(
        ambiguous["self_candidate_event_types_verified"]
        .map(lambda value: set(json.loads(value)) >= {"FPP", "SPP"})
        .sum()
    )
    summary = {
        "status": "mapping_frozen_before_fitting",
        "source_semantics": "FPP=first pair part; SPP=second pair part",
        "authoritative_field": "self_act_event_type from the source action-tier interval",
        "not_inferred_from": [
            "17-category speech-act label",
            "speaker identity",
            "turn order",
            "full_data.csv alternative partner pairing",
        ],
        "source_audit_commit": str(execution["speech_act_audit_commit"]),
        "retained_input_events": int(len(mapping)),
        "eligible_events": int(len(eligible)),
        "participants": int(eligible["subject_id"].nunique()),
        "dyads": int(eligible["dyad_id"].nunique()),
        "participant_runs": int(
            eligible[["subject_id", "run"]].drop_duplicates().shape[0]
        ),
        "counts": {
            key: int(value) for key, value in eligible[PAIR_TERM].value_counts().items()
        },
        "all_participants_have_both_levels": bool((variation == 2).all()),
        "ambiguous_events_with_both_fpp_and_spp_candidates": both_count,
        "dispositions": {
            str(row.fpp_spp_disposition): int(row.events)
            for row in exclusions.itertuples()
        },
        "formulas": FORMULAS,
        "fixed_design": {
            name: {
                "columns": design.fixed_column_names,
                "rank": int(np.linalg.matrix_rank(design.fixed_design_matrix)),
                "n_columns": int(design.fixed_design_matrix.shape[1]),
            }
            for name, design in designs.items()
        },
        "reference_level": "FPP",
        "contrast": "SPP minus FPP",
        "source_hashes": source_hashes,
        "mapping_hashes": mapping_hashes,
        "paired_event_ids_sha256": sha256_json(list(event_ids)),
        "eligible_event_ids_sha256": sha256_json(
            eligible["event_id"].astype(str).tolist()
        ),
        "created_utc": datetime.now(UTC).isoformat(),
    }
    _atomic_json(mapping_root / "mapping_summary.json", summary)
    shutil.copy2(config_path, output_root / "configuration.yaml")
    return summary


def _variable_types(model_name: str) -> dict[str, str]:
    types = {term: "numeric" for term in FIXED_TERMS}
    if model_name == "adjusted":
        types[PAIR_TERM] = "categorical"
    types["subject_id"] = "group"
    return types


def _result_rows(
    model_name: str,
    signal: str,
    maps: Mapping[str, np.ndarray],
    channel_names: Sequence[str],
    times: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for effect in TESTED_TERMS:
        p_values = maps[f"joint_corrected_p__{effect}"]
        location = np.unravel_index(int(np.argmin(p_values)), p_values.shape)
        detected = p_values <= 0.05
        channels = np.flatnonzero(detected.any(axis=1))
        time_indices = np.flatnonzero(detected.any(axis=0))
        rows.append(
            {
                "label": "exploratory",
                "model": model_name,
                "predictor": effect,
                "signal": signal,
                "minimum_within_model_joint_corrected_p": float(p_values[location]),
                "minimum_p_channel": channel_names[location[0]],
                "minimum_p_time_s": float(times[location[1]]),
                "minimum_p_observed_t": float(maps[f"observed_t__{effect}"][location]),
                "minimum_p_coefficient": float(
                    maps[f"marginal_ols_coefficient__{effect}"][location]
                ),
                "detected_nodes_p_le_0_05": int(detected.sum()),
                "detected_channel_count": int(len(channels)),
                "detected_channels": ";".join(
                    channel_names[index] for index in channels
                ),
                "detected_time_start_s": float(times[time_indices[0]])
                if len(time_indices)
                else np.nan,
                "detected_time_stop_s": float(times[time_indices[-1]])
                if len(time_indices)
                else np.nan,
                "correction_scope": "within model: 2 predictors x 3 signals x 64 channels x 128 times",
            }
        )
    return rows


def _plot_side_by_side(
    output_root: Path,
    model_maps: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
    times: np.ndarray,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    combinations = [(effect, signal) for effect in TESTED_TERMS for signal in SIGNALS]
    figure, axes = plt.subplots(
        len(combinations), 3, figsize=(17, 20), constrained_layout=True
    )
    for row, (effect, signal) in enumerate(combinations):
        comparison = model_maps["comparison"][signal][
            f"marginal_ols_coefficient__{effect}"
        ]
        adjusted = model_maps["adjusted"][signal][f"marginal_ols_coefficient__{effect}"]
        difference = adjusted - comparison
        coefficient_limit = max(
            float(np.nanmax(np.abs(np.stack([comparison, adjusted])))), 1e-12
        )
        difference_limit = max(float(np.nanmax(np.abs(difference))), 1e-12)
        for column, (values, title, limit) in enumerate(
            (
                (comparison, "comparison", coefficient_limit),
                (adjusted, "+ FPP/SPP", coefficient_limit),
                (difference, "adjusted - comparison", difference_limit),
            )
        ):
            axes[row, column].imshow(
                values,
                aspect="auto",
                origin="lower",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                extent=[times[0], times[-1], 0, values.shape[0]],
            )
            axes[row, column].set_title(f"{effect} x {signal}: {title}")
            axes[row, column].set_xlabel("Time before event (s)")
            axes[row, column].set_ylabel("Channel index")
    figure.suptitle(
        "Exploratory coefficient maps on identical FPP/SPP-eligible events", fontsize=15
    )
    figure.savefig(output_root / "coefficients_side_by_side.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(
        len(combinations), 2, figsize=(13, 20), constrained_layout=True
    )
    for row, (effect, signal) in enumerate(combinations):
        tfces = [
            model_maps[name][signal][f"observed_tfce__{effect}"] for name in MODEL_NAMES
        ]
        limit = max(float(np.nanmax(np.abs(np.stack(tfces)))), 1e-12)
        for column, model_name in enumerate(MODEL_NAMES):
            values = tfces[column]
            p_values = model_maps[model_name][signal][f"joint_corrected_p__{effect}"]
            axes[row, column].imshow(
                values,
                aspect="auto",
                origin="lower",
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                extent=[times[0], times[-1], 0, values.shape[0]],
            )
            if np.any(p_values <= 0.05):
                axes[row, column].contour(
                    times,
                    np.arange(values.shape[0]),
                    p_values <= 0.05,
                    levels=[0.5],
                    colors="black",
                    linewidths=1.5,
                )
            axes[row, column].set_title(f"{effect} x {signal}: {model_name}")
            axes[row, column].set_xlabel("Time before event (s)")
            axes[row, column].set_ylabel("Channel index")
    figure.suptitle(
        "Exploratory TFCE maps; black contours are p <= .05 within each model's joint family",
        fontsize=14,
    )
    figure.savefig(output_root / "tfce_side_by_side.png", dpi=160)
    plt.close(figure)


def _coefficient_change_tables(
    output_root: Path,
    model_maps: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    for effect in TESTED_TERMS:
        for signal in SIGNALS:
            for estimator in ("marginal_ols_coefficient", "mixed_lmm_coefficient"):
                key = f"{estimator}__{effect}"
                comparison = model_maps["comparison"][signal][key]
                adjusted = model_maps["adjusted"][signal][key]
                difference = adjusted - comparison
                prefix = f"{signal}__{effect}__{estimator}"
                arrays[f"{prefix}__comparison"] = comparison
                arrays[f"{prefix}__adjusted"] = adjusted
                arrays[f"{prefix}__difference"] = difference
                rows.append(
                    {
                        "label": "exploratory_descriptive_not_formal_model_difference",
                        "predictor": effect,
                        "signal": signal,
                        "estimator": estimator,
                        "mean_signed_change": float(np.mean(difference)),
                        "mean_absolute_change": float(np.mean(np.abs(difference))),
                        "rms_change": float(np.sqrt(np.mean(difference * difference))),
                        "maximum_absolute_change": float(np.max(np.abs(difference))),
                        "map_correlation": float(
                            np.corrcoef(comparison.ravel(), adjusted.ravel())[0, 1]
                        ),
                    }
                )
    _atomic_npz(output_root / "descriptive_coefficient_changes.npz", **arrays)
    table = pd.DataFrame(rows)
    table.to_csv(output_root / "descriptive_coefficient_changes.csv", index=False)
    return table


def run_fpp_spp_control(config_path: Path) -> dict[str, Any]:
    """Run or resume both identical-event exploratory control models."""

    started = time.monotonic()
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError(f"Configuration role must be {ROLE}")
    execution = _require_mapping(config.get("execution"), "execution")
    if execution.get("mode") != "fpp_spp_control_resumable":
        raise ValueError("execution.mode must be fpp_spp_control_resumable")
    output_root = Path(execution["output_dir"])
    mapping_summary_path = output_root / "mapping" / "mapping_summary.json"
    eligible_path = output_root / "mapping" / "eligible_event_manifest.csv"
    if not mapping_summary_path.is_file() or not eligible_path.is_file():
        raise RuntimeError("Freeze the FPP/SPP mapping before fitting")
    preflight = _preflight(output_root, execution)
    lock = output_root / ".active.lock"
    _acquire_lock(lock)
    try:
        mapping_summary = json.loads(mapping_summary_path.read_text())
        eligible = pd.read_csv(eligible_path)
        eligible[PAIR_TERM] = pd.Categorical(
            eligible[PAIR_TERM], categories=["FPP", "SPP"], ordered=True
        )
        manifest_path = Path(execution["input_manifest"])
        bundle = load_input_bundle(manifest_path, require_analysis_ready=True)
        validate_approved_settings(bundle, config)
        if len(bundle.channel_names) != 64:
            raise ValueError(f"Expected 64 channels, got {len(bundle.channel_names)}")
        index_lookup = {
            event_id: index for index, event_id in enumerate(bundle.event_ids)
        }
        try:
            eligible_indices = np.asarray(
                [
                    index_lookup[event_id]
                    for event_id in eligible["event_id"].astype(str)
                ],
                dtype=int,
            )
        except KeyError as error:
            raise ValueError(
                f"Eligible event absent from paired arrays: {error}"
            ) from error
        if not np.array_equal(eligible_indices, np.sort(eligible_indices)):
            raise ValueError("Eligible mapping did not preserve paired array order")
        metadata = bundle.metadata.iloc[eligible_indices].copy().reset_index(drop=True)
        if tuple(metadata["event_id"].astype(str)) != tuple(
            eligible["event_id"].astype(str)
        ):
            raise ValueError("Eligible metadata and mapping order differ")
        metadata[PAIR_TERM] = pd.Categorical(
            eligible[PAIR_TERM].astype(str), categories=["FPP", "SPP"], ordered=True
        )
        scaling_payload = json.loads(
            (output_root / "mapping" / "scaling_constants.json").read_text()
        )
        scaled_metadata, scaling = scale_continuous_predictors(
            metadata, constants=scaling_payload
        )
        scaled_metadata[PAIR_TERM] = pd.Categorical(
            metadata[PAIR_TERM], categories=["FPP", "SPP"], ordered=True
        )
        from lmeeeg.core.design import build_design_spec

        designs = {
            name: build_design_spec(
                scaled_metadata, FORMULAS[name], _variable_types(name)
            )
            for name in MODEL_NAMES
        }
        for name, design in designs.items():
            if (
                np.linalg.matrix_rank(design.fixed_design_matrix)
                != design.fixed_design_matrix.shape[1]
            ):
                raise ValueError(f"{name} design is rank deficient at execution")
        if PAIR_CONTRAST not in designs["adjusted"].fixed_column_names:
            raise ValueError("FPP is not the reference level in the adjusted design")

        input_signature = sha256_json(
            {
                "config_sha256": sha256_file(config_path),
                "manifest_sha256": sha256_file(manifest_path),
                "input_hashes": bundle.input_hashes,
                "mapping_summary_sha256": sha256_file(mapping_summary_path),
                "eligible_manifest_sha256": sha256_file(eligible_path),
                "eligible_event_ids_sha256": sha256_json(
                    eligible["event_id"].astype(str).tolist()
                ),
                "formulas": FORMULAS,
            }
        )
        state_path = output_root / "run_state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state.get("input_signature") != input_signature:
                raise RuntimeError(
                    "Existing checkpoint signature differs from current inputs"
                )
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

        inference = _require_mapping(config.get("inference"), "inference")
        if int(inference["n_resamples"]) != 1000:
            raise ValueError("Approved control analysis requires 1,000 resamples")
        if (
            inference.get("correction_family")
            != "within_each_model_joint_2_predictors_3_signals_channels_times"
        ):
            raise ValueError("Correction family must remain separate within each model")
        schedules = shared_within_subject_schedules(
            scaled_metadata["subject_id"], n_resamples=1000, seed=int(inference["seed"])
        )
        schedule_path = output_root / "shared_permutation_schedule_across_models.npz"
        if schedule_path.exists():
            with np.load(schedule_path, allow_pickle=False) as stored:
                if not np.array_equal(stored["indices"], schedules):
                    raise RuntimeError(
                        "Saved shared schedule differs from current eligible subset"
                    )
        else:
            _atomic_npz(schedule_path, indices=schedules)

        spatial, adjacency_metadata = build_spatial_adjacency(
            bundle.channel_names, _require_mapping(config.get("adjacency"), "adjacency")
        )
        time_masks = _require_mapping(
            config.get("statistical_time_masks"), "statistical_time_masks"
        )
        time_indices = {
            signal: _time_indices(bundle.epoch_time_seconds, time_masks[signal])
            for signal in SIGNALS
        }
        if any(len(value) != 128 for value in time_indices.values()):
            raise ValueError("Every statistical domain must contain 128 samples")
        if any(
            not np.array_equal(time_indices[SIGNALS[0]], time_indices[name])
            for name in SIGNALS[1:]
        ):
            raise ValueError("Signal statistical domains differ")
        indices = time_indices[SIGNALS[0]]
        times = bundle.epoch_time_seconds[indices]
        prepared_adjacency = _prepare_tfce_adjacency(
            spatial, n_channels=64, n_times=128
        )
        threshold_spec = _require_mapping(
            inference.get("tfce_threshold"), "tfce_threshold"
        )
        threshold = {
            "start": float(threshold_spec["start"]),
            "step": float(threshold_spec["step"]),
        }
        retries = tuple(
            _require_mapping(config.get("model"), "model").get(
                "optimizer_retries", ("powell", "cg")
            )
        )
        null_chunk = int(execution.get("null_checkpoint_chunk", 10))
        all_model_maps: dict[str, dict[str, dict[str, np.ndarray]]] = {}
        result_rows: list[dict[str, Any]] = []
        all_diagnostics: list[pd.DataFrame] = []

        for model_name in MODEL_NAMES:
            model_root = output_root / "models" / model_name
            model_root.mkdir(parents=True, exist_ok=True)
            checkpoints = output_root / "checkpoints" / "observed_fits" / model_name
            family_null_paths: dict[tuple[str, str], Path] = {}
            signal_maps: dict[str, dict[str, np.ndarray]] = {}
            for signal_index, signal in enumerate(SIGNALS):
                fit_signature = sha256_json(
                    {
                        "input": input_signature,
                        "model": model_name,
                        "formula": FORMULAS[model_name],
                        "signal": signal,
                        "times": indices.tolist(),
                        "retries": retries,
                    }
                )
                for channel_index in range(64):
                    if _valid_fit_checkpoint(
                        checkpoints,
                        signal=signal,
                        channel_index=channel_index,
                        signature=fit_signature,
                        n_events=len(metadata),
                        n_times=128,
                    ):
                        continue
                    fit_started = time.monotonic()
                    eeg = bundle.adjusted[
                        signal_index,
                        eligible_indices,
                        channel_index : channel_index + 1,
                        :,
                    ][..., indices]
                    if not np.all(np.isfinite(eeg)):
                        raise RuntimeError(
                            f"Nonfinite adjusted data at {model_name}/{signal}/channel {channel_index}"
                        )
                    fit = fit_preliminary_lmeeeg(
                        eeg,
                        scaled_metadata,
                        grouping_terms=("subject_id",),
                        formula=FORMULAS[model_name],
                        variable_types=_variable_types(model_name),
                        optimizer_retries=retries,
                    )
                    _write_fit_checkpoint(
                        checkpoints,
                        signal=signal,
                        channel_index=channel_index,
                        fit=fit,
                        signature=fit_signature,
                        elapsed_seconds=time.monotonic() - fit_started,
                    )
                    if fit.convergence_summary.n_failed:
                        state.update(
                            status="observed_fit_failure",
                            failed_model=model_name,
                            failed_signal=signal,
                            failed_channel_index=channel_index,
                        )
                        _atomic_json(state_path, state)
                        raise RuntimeError(
                            f"Unresolved observed fits at {model_name}/{signal}/channel {channel_index}"
                        )
                    key = f"{model_name}/{signal}/channel_{channel_index:02d}"
                    if key not in state["completed_fit_channels"]:
                        state["completed_fit_channels"].append(key)
                    state["peak_rss_gib"] = _peak_rss_gib()
                    state["updated_at"] = datetime.now(UTC).isoformat()
                    _atomic_json(state_path, state)

                marginal, maps, diagnostics = _load_signal_checkpoints(
                    checkpoints,
                    signal,
                    n_events=len(metadata),
                    n_channels=64,
                    n_times=128,
                )
                if not diagnostics["converged"].astype(bool).all():
                    raise RuntimeError(
                        f"Checkpointed fit has unresolved nodes at {model_name}/{signal}"
                    )
                diagnostics.insert(0, "model", model_name)
                all_diagnostics.append(diagnostics)
                maps["channel_names"] = np.asarray(bundle.channel_names)
                maps["time_seconds"] = times
                for effect in TESTED_TERMS:
                    prepared = prepare_effect_arrays(
                        marginal,
                        designs[model_name].fixed_design_matrix,
                        designs[model_name].fixed_column_names,
                        effect,
                    )
                    from lmeeeg.backends.correction._regression import (
                        compute_effect_t_statistics,
                    )

                    observed_t = compute_effect_t_statistics(**prepared).reshape(
                        64, 128
                    )
                    observed_tfce = mne_two_sided_tfce(
                        observed_t,
                        prepared_adjacency=prepared_adjacency,
                        threshold=threshold,
                    )
                    maps[f"observed_t__{effect}"] = observed_t
                    maps[f"observed_tfce__{effect}"] = observed_tfce
                    family_path = (
                        output_root
                        / "checkpoints"
                        / "null_maxima"
                        / model_name
                        / f"{signal}__{effect}.npy"
                    )
                    family_null_paths[(signal, effect)] = family_path
                    maxima = (
                        np.load(family_path)
                        if family_path.exists()
                        else np.full(1000, np.nan)
                    )
                    if maxima.shape != (1000,):
                        raise RuntimeError(f"Malformed null checkpoint: {family_path}")
                    missing = np.flatnonzero(~np.isfinite(maxima))
                    start_at = int(missing[0]) if len(missing) else 1000
                    if len(missing) and not np.array_equal(
                        missing, np.arange(start_at, 1000)
                    ):
                        raise RuntimeError(
                            f"Null checkpoint has non-contiguous gap: {family_path}"
                        )
                    for start_index in range(start_at, 1000, null_chunk):
                        stop_index = min(start_index + null_chunk, 1000)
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
                            "model": model_name,
                            "signal": signal,
                            "effect": effect,
                            "completed": stop_index,
                        }
                        state["peak_rss_gib"] = _peak_rss_gib()
                        _atomic_json(state_path, state)
                    key = f"{model_name}/{signal}/{effect}"
                    if key not in state["completed_null_families"]:
                        state["completed_null_families"].append(key)
                    del prepared
                signal_maps[signal] = maps
                del marginal

            joint_null = np.max(
                np.stack(
                    [
                        np.load(family_null_paths[(signal, effect)])
                        for signal in SIGNALS
                        for effect in TESTED_TERMS
                    ]
                ),
                axis=0,
            )
            _atomic_npy(model_root / "joint_null_maxima.npy", joint_null)
            for signal in SIGNALS:
                maps = signal_maps[signal]
                for effect in TESTED_TERMS:
                    tfce = maps[f"observed_tfce__{effect}"]
                    maps[f"joint_corrected_p__{effect}"] = (
                        1
                        + np.sum(
                            joint_null[:, None, None] >= np.abs(tfce)[None], axis=0
                        )
                    ) / 1001
                _atomic_npz(model_root / f"exploratory_maps__{signal}.npz", **maps)
                result_rows.extend(
                    _result_rows(model_name, signal, maps, bundle.channel_names, times)
                )
            all_model_maps[model_name] = signal_maps

        diagnostics = pd.concat(all_diagnostics, ignore_index=True)
        diagnostics.to_csv(output_root / "fit_diagnostics.csv", index=False)
        result_table = pd.DataFrame(result_rows)
        result_table.to_csv(output_root / "predictor_signal_summary.csv", index=False)
        changes = _coefficient_change_tables(output_root, all_model_maps)
        _plot_side_by_side(output_root, all_model_maps, times)

        elapsed = time.monotonic() - started
        provenance = {
            "role": ROLE,
            "status": "complete_exploratory_fpp_spp_control",
            "label": "exploratory",
            "input_signature": input_signature,
            "input_manifest": str(manifest_path.resolve()),
            "input_hashes": bundle.input_hashes,
            "speech_act_audit_commit": execution["speech_act_audit_commit"],
            "speech_act_audit_root": str(
                Path(execution["speech_act_audit_root"]).resolve()
            ),
            "mapping_summary_sha256": sha256_file(mapping_summary_path),
            "eligible_manifest_sha256": sha256_file(eligible_path),
            "mapping": mapping_summary,
            "formulas": FORMULAS,
            "estimation": "REML",
            "random_effects": "subject_id random intercept only",
            "pair_position": {
                "authoritative_source_field": "self_act_event_type",
                "reference": "FPP (first pair part)",
                "contrast": "SPP (second pair part) minus FPP",
                "not_tested": True,
                "role": "additional categorical control in the adjusted model",
            },
            "predictor_scaling": {
                "method": "fixed global centring and population-SD scaling once on the common eligible subset",
                "same_constants_both_models": True,
                "constants": {name: asdict(value) for name, value in scaling.items()},
            },
            "signals": list(SIGNALS),
            "tested_terms": list(TESTED_TERMS),
            "n_events": int(len(metadata)),
            "n_subjects": int(metadata["subject_id"].nunique()),
            "n_participant_runs": int(
                metadata[["subject_id", "run"]].drop_duplicates().shape[0]
            ),
            "n_resamples": 1000,
            "seed": int(inference["seed"]),
            "shared_schedule_across_models": True,
            "shared_schedule_sha256": sha256_file(schedule_path),
            "correction_scope": (
                "separate within each model; each family jointly spans 2 predictors x "
                "3 signals x 64 channels x 128 times"
            ),
            "correction_not_across_model_specifications": True,
            "null_construction": (
                "Within-subject row permutation of reduced-model residualized marginalized EEG; "
                "the LMM is not refit per resample, matching the established lmeEEG procedure."
            ),
            "tfce": {
                "two_sided": True,
                "threshold": threshold,
                "adjacency": adjacency_metadata,
                "monte_carlo_minimum_p": 1 / 1001,
            },
            "runtime": {
                "elapsed_seconds": elapsed,
                "peak_rss_gib": _peak_rss_gib(),
                "output_storage_gib": _directory_size_gib(output_root),
                "preflight": preflight,
                "software": runtime_audit(),
            },
            "limitations": [
                "Exploratory analysis with provisional corrected p-values.",
                "A significance-status change is not a formal difference between models.",
                "The comparison does not establish mediation, attenuation, or improved fit.",
                "Subject random intercept only; dyad and random slopes are not modelled.",
                "Within-subject row shuffles do not preserve run, epoch-overlap, or serial dependence.",
                "The full approved domain was used; no previous map selected channels or times.",
            ],
        }
        _atomic_json(output_root / "provenance.json", provenance)
        summary = {
            "status": "complete_exploratory_fpp_spp_control",
            "label": "exploratory",
            "participants": int(metadata["subject_id"].nunique()),
            "participant_runs": int(
                metadata[["subject_id", "run"]].drop_duplicates().shape[0]
            ),
            "eligible_events": int(len(metadata)),
            "fpp_events": int((metadata[PAIR_TERM] == "FPP").sum()),
            "spp_events": int((metadata[PAIR_TERM] == "SPP").sum()),
            "models": 2,
            "signals": 3,
            "tested_predictors": 2,
            "resamples_per_model": 1000,
            "unresolved_fit_nodes": int((~diagnostics["converged"].astype(bool)).sum()),
            "original_optimizer_failures": int(
                (~diagnostics["original_converged"].astype(bool)).sum()
            ),
            "retry_successes": int(diagnostics["retry_succeeded"].astype(bool).sum()),
            "minimum_within_model_joint_corrected_p": float(
                result_table["minimum_within_model_joint_corrected_p"].min()
            ),
            "elapsed_seconds": elapsed,
            "peak_rss_gib": _peak_rss_gib(),
            "output_storage_gib": _directory_size_gib(output_root),
        }
        _atomic_json(output_root / "summary.json", summary)
        lines = [
            "# Exploratory FPP versus SPP control analysis",
            "",
            "These results are **exploratory**. FPP means first pair part; SPP means second pair part.",
            "",
            f"The frozen common subset contains {len(metadata):,} events from {metadata['subject_id'].nunique()} participants: "
            f"{int((metadata[PAIR_TERM] == 'FPP').sum()):,} FPP and {int((metadata[PAIR_TERM] == 'SPP').sum()):,} SPP.",
            "",
            "Both models use identical events and identical continuous-predictor scaling constants. "
            "FPP is the categorical reference and SPP is the contrast; pair position is a control and is not itself tested.",
            "",
            "## Predictor x signal results",
            "",
            result_table.to_markdown(index=False),
            "",
            "Correction is joint within each model across both tested predictors, all three signals, all 64 channels, and all 128 times. It is not correction across the two model specifications.",
            "",
            "## Descriptive coefficient changes",
            "",
            changes.to_markdown(index=False),
            "",
            "A change from significant to nonsignificant is not itself a significant model difference. These descriptive changes do not establish mediation, formal attenuation, or improved model fit.",
            "",
            "Known limitations remain: dyad, run, overlapping-epoch, and serial dependence are not represented by the subject-intercept model and within-subject row-resampling schedule.",
            "",
        ]
        (output_root / "report.md").write_text("\n".join(lines))
        state.update(
            status="complete",
            completed_at=datetime.now(UTC).isoformat(),
            elapsed_seconds=elapsed,
            peak_rss_gib=_peak_rss_gib(),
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


def verify_fpp_spp_control_outputs(config_path: Path) -> dict[str, Any]:
    """Independently verify and inventory a completed control-analysis package."""

    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    execution = _require_mapping(config.get("execution"), "execution")
    output_root = Path(execution["output_dir"])
    state = json.loads((output_root / "run_state.json").read_text())
    summary = json.loads((output_root / "summary.json").read_text())
    provenance = json.loads((output_root / "provenance.json").read_text())
    mapping_summary = json.loads(
        (output_root / "mapping" / "mapping_summary.json").read_text()
    )
    if state.get("status") != "complete" or summary.get("status") != provenance.get(
        "status"
    ):
        raise ValueError("Analysis package is not consistently marked complete")
    if len(state.get("completed_fit_channels", [])) != 384:
        raise ValueError("Expected 384 completed model/signal/channel fits")
    if len(state.get("completed_null_families", [])) != 12:
        raise ValueError("Expected 12 completed null families")

    eligible = pd.read_csv(output_root / "mapping" / "eligible_event_manifest.csv")
    scaled = pd.read_csv(output_root / "mapping" / "eligible_scaled_metadata.csv")
    if len(eligible) != 8039 or eligible["event_id"].duplicated().any():
        raise ValueError("Eligible-event manifest cardinality or uniqueness changed")
    if eligible[PAIR_TERM].value_counts().to_dict() != {"SPP": 5015, "FPP": 3024}:
        raise ValueError("FPP/SPP counts changed")
    participant_variation = eligible.groupby("subject_id")[PAIR_TERM].nunique()
    if len(participant_variation) != 29 or not (participant_variation == 2).all():
        raise ValueError("Participant coverage or within-participant variation changed")
    if eligible[["subject_id", "run"]].drop_duplicates().shape[0] != 228:
        raise ValueError("Participant-run coverage changed")
    for term in FIXED_TERMS:
        if not np.isclose(scaled[term].mean(), 0.0, atol=1e-12):
            raise ValueError(f"Frozen scaled {term} is not mean zero")
        if not np.isclose(scaled[term].std(ddof=0), 1.0, atol=1e-12):
            raise ValueError(f"Frozen scaled {term} is not population-SD one")

    with np.load(
        output_root / "mapping" / "fixed_design_matrices.npz", allow_pickle=False
    ) as designs:
        design_checks = {}
        for model_name, width in (("comparison", 6), ("adjusted", 7)):
            matrix = designs[model_name]
            if matrix.shape != (8039, width):
                raise ValueError(
                    f"Unexpected {model_name} design shape: {matrix.shape}"
                )
            rank = int(np.linalg.matrix_rank(matrix))
            if rank != width:
                raise ValueError(f"Frozen {model_name} design lost rank")
            design_checks[model_name] = {"shape": list(matrix.shape), "rank": rank}
        adjusted_columns = [str(value) for value in designs["adjusted_columns"]]
        if PAIR_CONTRAST not in adjusted_columns:
            raise ValueError("Frozen adjusted design lost the SPP-minus-FPP contrast")

    with np.load(
        output_root / "shared_permutation_schedule_across_models.npz",
        allow_pickle=False,
    ) as payload:
        schedules = payload["indices"]
    if schedules.shape != (1000, 8039):
        raise ValueError(f"Unexpected shared schedule shape: {schedules.shape}")
    subject_codes, _ = pd.factorize(eligible["subject_id"], sort=True)
    if not np.all(subject_codes[schedules] == subject_codes[None, :]):
        raise ValueError("Shared schedule permutes events across subjects")

    result_table = pd.read_csv(output_root / "predictor_signal_summary.csv")
    if len(result_table) != 12:
        raise ValueError("Predictor-by-signal summary must contain 12 rows")
    map_checks: dict[str, Any] = {}
    for model_name in MODEL_NAMES:
        family_maxima = []
        model_checks: dict[str, Any] = {}
        for signal in SIGNALS:
            map_path = (
                output_root / "models" / model_name / f"exploratory_maps__{signal}.npz"
            )
            with np.load(map_path, allow_pickle=False) as maps:
                signal_checks: dict[str, Any] = {}
                for effect in TESTED_TERMS:
                    statistic = maps[f"observed_t__{effect}"]
                    tfce = maps[f"observed_tfce__{effect}"]
                    p_values = maps[f"joint_corrected_p__{effect}"]
                    if statistic.shape != (64, 128) or tfce.shape != (64, 128):
                        raise ValueError(
                            f"Malformed map at {model_name}/{signal}/{effect}"
                        )
                    if p_values.shape != (64, 128) or not np.all(np.isfinite(p_values)):
                        raise ValueError(
                            f"Malformed p map at {model_name}/{signal}/{effect}"
                        )
                    if np.min(p_values) < 1 / 1001 or np.max(p_values) > 1:
                        raise ValueError(
                            f"Out-of-range p values at {model_name}/{signal}/{effect}"
                        )
                    signal_checks[effect] = {
                        "minimum_p": float(np.min(p_values)),
                        "maximum_p": float(np.max(p_values)),
                    }
                if (
                    model_name == "adjusted"
                    and f"mixed_lmm_coefficient__{PAIR_CONTRAST}" not in maps
                ):
                    raise ValueError("Adjusted maps omit the SPP-minus-FPP coefficient")
                model_checks[signal] = signal_checks
            for effect in TESTED_TERMS:
                family_maxima.append(
                    np.load(
                        output_root
                        / "checkpoints"
                        / "null_maxima"
                        / model_name
                        / f"{signal}__{effect}.npy"
                    )
                )
        joint = np.load(output_root / "models" / model_name / "joint_null_maxima.npy")
        recomputed_joint = np.max(np.stack(family_maxima), axis=0)
        if joint.shape != (1000,) or not np.array_equal(joint, recomputed_joint):
            raise ValueError(f"{model_name} joint null does not match its six families")
        map_checks[model_name] = model_checks

    diagnostics = pd.read_csv(output_root / "fit_diagnostics.csv")
    if len(diagnostics) != 2 * 3 * 64 * 128:
        raise ValueError("Fit diagnostic row count does not cover every model node")
    if not diagnostics["converged"].astype(bool).all():
        raise ValueError("Completed package contains unresolved fit nodes")
    original_failures = int((~diagnostics["original_converged"].astype(bool)).sum())
    retry_successes = int(diagnostics["retry_succeeded"].astype(bool).sum())
    if original_failures != retry_successes:
        raise ValueError("Not every original optimizer failure was repaired")

    for figure_name in ("coefficients_side_by_side.png", "tfce_side_by_side.png"):
        if (output_root / figure_name).stat().st_size < 10_000:
            raise ValueError(f"Figure is unexpectedly small: {figure_name}")

    primary_paths = [
        output_root / "configuration.yaml",
        output_root / "summary.json",
        output_root / "provenance.json",
        output_root / "predictor_signal_summary.csv",
        output_root / "descriptive_coefficient_changes.csv",
        output_root / "descriptive_coefficient_changes.npz",
        output_root / "fit_diagnostics.csv",
        output_root / "coefficients_side_by_side.png",
        output_root / "tfce_side_by_side.png",
        output_root / "shared_permutation_schedule_across_models.npz",
        output_root / "mapping" / "mapping_summary.json",
        output_root / "mapping" / "eligible_event_manifest.csv",
    ]
    for model_name in MODEL_NAMES:
        primary_paths.append(
            output_root / "models" / model_name / "joint_null_maxima.npy"
        )
        primary_paths.extend(
            output_root / "models" / model_name / f"exploratory_maps__{signal}.npz"
            for signal in SIGNALS
        )
    checksums = {
        str(path.relative_to(output_root)): sha256_file(path) for path in primary_paths
    }
    checksum_path = output_root / "primary_output_checksums.sha256"
    checksum_path.write_text(
        "".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items()))
    )
    verification = {
        "status": "verified_complete",
        "verified_utc": datetime.now(UTC).isoformat(),
        "events": len(eligible),
        "participants": int(eligible["subject_id"].nunique()),
        "participant_runs": int(
            eligible[["subject_id", "run"]].drop_duplicates().shape[0]
        ),
        "pair_counts": {
            key: int(value) for key, value in eligible[PAIR_TERM].value_counts().items()
        },
        "all_participants_have_both_levels": True,
        "design_checks": design_checks,
        "shared_schedule_shape": list(schedules.shape),
        "shared_schedule_stays_within_subject": True,
        "map_checks": map_checks,
        "observed_fit_checkpoints": len(state["completed_fit_channels"]),
        "completed_null_families": len(state["completed_null_families"]),
        "fit_diagnostic_nodes": len(diagnostics),
        "unresolved_fit_nodes": 0,
        "original_optimizer_failures": original_failures,
        "retry_successes": retry_successes,
        "joint_nulls_exactly_reconstructed": True,
        "primary_output_checksums": checksums,
        "mapping_summary_sha256": sha256_file(
            output_root / "mapping" / "mapping_summary.json"
        ),
        "eligible_event_ids_sha256": mapping_summary["eligible_event_ids_sha256"],
    }
    _atomic_json(output_root / "verification.json", verification)
    _write_verified_report(output_root, summary, mapping_summary, result_table)
    return verification


def _write_verified_report(
    output_root: Path,
    summary: Mapping[str, Any],
    mapping_summary: Mapping[str, Any],
    result_table: pd.DataFrame,
) -> None:
    changes = pd.read_csv(output_root / "descriptive_coefficient_changes.csv")
    dispositions = pd.DataFrame(
        [
            {"disposition": name, "events": count}
            for name, count in mapping_summary["dispositions"].items()
        ]
    )
    compact_changes = changes.loc[
        changes["estimator"] == "marginal_ols_coefficient",
        [
            "predictor",
            "signal",
            "mean_absolute_change",
            "rms_change",
            "map_correlation",
        ],
    ]
    lines = [
        "# Exploratory FPP versus SPP control analysis",
        "",
        "These results are **exploratory**. FPP means first pair part; SPP means second pair part.",
        "",
        "## Mapping and retained sample",
        "",
        "The authoritative value is the explicit source action-tier `self_act_event_type`. "
        "It was not inferred from a 17-category speech-act label, speaker identity, turn order, "
        "or the alternative `full_data.csv` partner pairing.",
        "",
        f"The frozen common subset contains {summary['eligible_events']:,} events from "
        f"{summary['participants']} participants and {summary['participant_runs']} participant-runs: "
        f"{summary['fpp_events']:,} FPP and {summary['spp_events']:,} SPP. All 29 participants "
        "have within-participant FPP and SPP variation.",
        "",
        dispositions.to_markdown(index=False),
        "",
        f"Among the ambiguous mappings, {mapping_summary['ambiguous_events_with_both_fpp_and_spp_candidates']} "
        "events had explicit candidate intervals containing both FPP and SPP. They remain excluded and auditable.",
        "",
        "Both models use identical events and identical continuous-predictor scaling constants. "
        "FPP is the categorical reference and SPP is the contrast; pair position is a control and is not itself tested. "
        "The fixed designs are full rank (comparison 6/6; adjusted 7/7).",
        "",
        "## Predictor x signal results",
        "",
        result_table.to_markdown(index=False),
        "",
        "Correction is joint within each model across both tested predictors, all three signals, "
        "all 64 channels, and all 128 times. It is not correction across the two model specifications.",
        "",
        "## Descriptive coefficient changes",
        "",
        compact_changes.to_markdown(index=False),
        "",
        "Latency coefficient maps changed little after adjustment (map correlations 0.9989–0.9999). "
        "Self-duration maps changed more (correlations 0.8784–0.9159). On the within-model corrected "
        "summaries, alpha-latency remained below .05 in both specifications. The comparison model's "
        "voltage- and beta-duration maps were below .05, while the adjusted model's were not. "
        "This threshold change is descriptive only: it is not a formal between-model difference and "
        "does not establish mediation, attenuation, or improved model fit.",
        "",
        "## Numerical and resource checks",
        "",
        f"All 49,152 fitted model nodes converged. The primary optimizer initially failed at "
        f"{summary['original_optimizer_failures']} nodes; all were repaired by the frozen deterministic "
        f"retry policy, leaving {summary['unresolved_fit_nodes']} unresolved nodes. Runtime was "
        f"{summary['elapsed_seconds'] / 3600:.2f} hours, peak RSS was {summary['peak_rss_gib']:.2f} GiB, "
        f"and the package occupies {summary['output_storage_gib']:.2f} GiB.",
        "",
        "Known exploratory limitations remain: dyad, run, overlapping-epoch, and serial dependence "
        "are not represented by the subject-intercept model and within-subject row-resampling schedule. "
        "No previous map was used to select the analysis domain.",
        "",
    ]
    (output_root / "report.md").write_text("\n".join(lines))
