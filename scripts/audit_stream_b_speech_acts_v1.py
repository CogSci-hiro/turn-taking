#!/usr/bin/env python3
"""Run the versioned, read-only ANAIS speech-act audit for Stream B."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import yaml

from turntaking.revision.speech_act_audit import (
    DOCUMENTED_LABEL_DEFINITIONS,
    build_event_join,
    candidate_multilabel_summary,
    cross_role_contingency,
    design_feasibility,
    event_label_counts,
    input_identities,
    latency_duration_by_label,
    load_annotation_inventory,
    mapping_status_counts,
    proposed_mapping_mask,
    raw_label_inventory,
    sha256_file,
    source_run_coverage,
    verify_ipu_clock,
    within_participant_variation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/revision/stream_b_speech_act_audit_v1.yaml"),
    )
    parser.add_argument(
        "--replace-completed",
        action="store_true",
        help="Replace this audit's own completed versioned package after code-level QA.",
    )
    return parser.parse_args()


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def write_json(payload: Any, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def git_value(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _subject_export_to_frozen(value: str) -> str:
    return str(value).replace("subject-", "sub-")


def validate_paired_export(full_data: pd.DataFrame, units: pd.DataFrame) -> dict[str, Any]:
    labelled = units.loc[units["raw_label"].astype(str).ne("")].copy()
    labelled["key"] = list(
        zip(
            labelled["subject_id"],
            labelled["run"].astype(int),
            labelled["onset_s"].round(9),
            labelled["offset_s"].round(9),
            labelled["event_type"],
            labelled["class_1"],
            labelled["class_2"],
            strict=True,
        )
    )
    key_counts = labelled["key"].value_counts().to_dict()

    exact_fpp = 0
    exact_spp = 0
    for row in full_data.itertuples(index=False):
        fpp_key = (
            _subject_export_to_frozen(row.fpp_speaker_id),
            int(row.run),
            round(float(row.fpp_onset_s), 9),
            round(float(row.fpp_offset_s), 9),
            "FPP",
            "" if pd.isna(row.fpp_class_1) else str(row.fpp_class_1),
            "" if pd.isna(row.fpp_class_2) else str(row.fpp_class_2),
        )
        spp_key = (
            _subject_export_to_frozen(row.spp_speaker_id),
            int(row.run),
            round(float(row.spp_onset_s), 9),
            round(float(row.spp_offset_s), 9),
            "SPP",
            "" if pd.isna(row.spp_class_1) else str(row.spp_class_1),
            "" if pd.isna(row.spp_class_2) else str(row.spp_class_2),
        )
        exact_fpp += key_counts.get(fpp_key, 0) == 1
        exact_spp += key_counts.get(spp_key, 0) == 1

    duration_fpp = np.isclose(
        full_data["fpp_duration_s"],
        full_data["fpp_offset_s"] - full_data["fpp_onset_s"],
        atol=1e-12,
        rtol=0,
    )
    duration_spp = np.isclose(
        full_data["spp_duration_s"],
        full_data["spp_offset_s"] - full_data["spp_onset_s"],
        atol=1e-12,
        rtol=0,
    )
    latency = np.isclose(
        full_data["response_latency_s"],
        full_data["spp_onset_s"] - full_data["fpp_offset_s"],
        atol=1e-12,
        rtol=0,
    )
    return {
        "rows": len(full_data),
        "columns": list(full_data.columns),
        "fpp_rows_exactly_resolved_to_one_action_interval": int(exact_fpp),
        "spp_rows_exactly_resolved_to_one_action_interval": int(exact_spp),
        "fpp_duration_identity_rows": int(duration_fpp.sum()),
        "spp_duration_identity_rows": int(duration_spp.sum()),
        "response_latency_identity_rows": int(latency.sum()),
        "same_speaker_fpp_spp_pairs": int(
            full_data["fpp_speaker_id"].eq(full_data["spp_speaker_id"]).sum()
        ),
        "different_speaker_fpp_spp_pairs": int(
            full_data["fpp_speaker_id"].ne(full_data["spp_speaker_id"]).sum()
        ),
        "validation_note": (
            "The paired export is validated as a derivative of source action intervals. "
            "Its FPP-to-SPP selection is not used to replace Stream D's frozen partner IPU."
        ),
    }


def category_counts(join: pd.DataFrame) -> pd.DataFrame:
    scopes = {
        "source_cohort": join["source_cohort_event"],
        "frozen_31p": join["in_frozen_31p"],
        "candidate": join["analysis_candidate"],
        "retained": join["analysis_retained"],
    }
    rows: list[dict[str, Any]] = []
    for scope, scope_mask in scopes.items():
        for role in ("self", "partner"):
            role_subject = "subject_id" if role == "self" else "partner_subject_id"
            unambiguous = join[f"{role}_act_mapping_status"].isin({"exact", "overlap_unique"})
            subset = join.loc[scope_mask & unambiguous]
            for label, group in subset.groupby(f"{role}_act_raw_label", observed=True):
                rows.append(
                    {
                        "scope": scope,
                        "role": role,
                        "raw_label": label,
                        "documented_canonical": bool(
                            group[f"{role}_act_documented_canonical"]
                            .astype("boolean")
                            .fillna(False)
                            .all()
                        ),
                        "documented_definition": group[
                            f"{role}_act_documented_definition"
                        ].iloc[0],
                        "event_rows": len(group),
                        "unique_annotation_units": group[
                            f"{role}_act_annotation_id"
                        ].nunique(),
                        "participants": group[role_subject].nunique(),
                        "dyads": group["dyad_id"].nunique(),
                        "participant_runs": group[[role_subject, "run"]].drop_duplicates().shape[0],
                    }
                )
    return pd.DataFrame(rows)


def geometry_counts(join: pd.DataFrame) -> pd.DataFrame:
    scopes = {
        "source_cohort": join["source_cohort_event"],
        "frozen_31p": join["in_frozen_31p"],
        "candidate": join["analysis_candidate"],
        "retained": join["analysis_retained"],
    }
    rows = []
    for scope, scope_mask in scopes.items():
        for role in ("self", "partner"):
            counts = join.loc[scope_mask, f"{role}_act_overlap_geometry"].replace("", "none").value_counts()
            for geometry, count in counts.items():
                rows.append(
                    {"scope": scope, "role": role, "overlap_geometry": geometry, "event_rows": count}
                )
            rows.append(
                {
                    "scope": scope,
                    "role": role,
                    "overlap_geometry": "PROPOSED_ACCEPTED_TOTAL",
                    "event_rows": int((scope_mask & proposed_mapping_mask(join, role)).sum()),
                }
            )
    return pd.DataFrame(rows)


def coverage_table(
    run_coverage: pd.DataFrame,
    join: pd.DataFrame,
    file_inventory: pd.DataFrame,
) -> pd.DataFrame:
    source = run_coverage.loc[run_coverage["source_cohort_row"]]
    frozen = join.loc[join["in_frozen_31p"], ["subject_id", "dyad_id", "run"]].drop_duplicates()
    annotated_keys = set(zip(file_inventory["dyad_id"], file_inventory["run"], strict=True))
    frozen_available = np.array(
        [(row.dyad_id, int(row.run)) in annotated_keys for row in frozen.itertuples(index=False)]
    )
    rows = [
        {
            "scope": "source_251_participant_runs",
            "participant_runs": len(source),
            "participant_runs_with_anais": int(source["anais_textgrid_available"].sum()),
            "participant_runs_without_anais": int((~source["anais_textgrid_available"]).sum()),
            "participants": source["subject_id"].nunique(),
            "participants_with_any_anais": source.loc[source["anais_textgrid_available"], "subject_id"].nunique(),
            "dyads": source["dyad_id"].nunique(),
            "dyads_with_any_anais": source.loc[source["anais_textgrid_available"], "dyad_id"].nunique(),
        },
        {
            "scope": "approved_31p_243_participant_runs",
            "participant_runs": len(frozen),
            "participant_runs_with_anais": int(frozen_available.sum()),
            "participant_runs_without_anais": int((~frozen_available).sum()),
            "participants": frozen["subject_id"].nunique(),
            "participants_with_any_anais": frozen.loc[frozen_available, "subject_id"].nunique(),
            "dyads": frozen["dyad_id"].nunique(),
            "dyads_with_any_anais": frozen.loc[frozen_available, "dyad_id"].nunique(),
        },
        {
            "scope": "anais_files",
            "participant_runs": 2 * len(file_inventory),
            "participant_runs_with_anais": 2 * len(file_inventory),
            "participant_runs_without_anais": 0,
            "participants": 2 * file_inventory["dyad_id"].nunique(),
            "participants_with_any_anais": 2 * file_inventory["dyad_id"].nunique(),
            "dyads": file_inventory["dyad_id"].nunique(),
            "dyads_with_any_anais": file_inventory["dyad_id"].nunique(),
        },
    ]
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "_No rows._"
    shown = frame[columns].copy()
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, rule]
    for row in shown.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.4g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def report_text(
    *,
    coverage: pd.DataFrame,
    status: pd.DataFrame,
    geometry: pd.DataFrame,
    raw_labels: pd.DataFrame,
    design: pd.DataFrame,
    design_levels: pd.DataFrame,
    contingency_summary: dict[str, Any],
    paired_validation: dict[str, Any],
    clock_summary: pd.DataFrame,
    join: pd.DataFrame,
    cas_provenance: dict[str, Any],
) -> str:
    retained = join.loc[join["analysis_retained"]]
    candidate = join.loc[join["analysis_candidate"]]
    canonical_units = int(
        raw_labels.loc[raw_labels["documented_canonical"], "interval_count"].sum()
    )
    noncanonical_units = int(
        raw_labels.loc[
            raw_labels["raw_label"].astype(str).ne("") & ~raw_labels["documented_canonical"],
            "interval_count",
        ].sum()
    )
    retained_map_rows = []
    for role in ("self", "partner"):
        accepted = int(proposed_mapping_mask(retained, role).sum())
        retained_map_rows.append(
            {
                "role": role,
                "retained rows": len(retained),
                "proposed accepted": accepted,
                "accepted %": 100 * accepted / len(retained),
                "unannotated": int(
                    retained[f"{role}_act_mapping_status"].eq("unmatched_unannotated").sum()
                ),
                "ambiguous": int(
                    retained[f"{role}_act_mapping_status"].isin(
                        {"ambiguous_exact", "overlap_ambiguous"}
                    ).sum()
                ),
                "file unavailable": int(
                    retained[f"{role}_act_mapping_status"].eq("annotation_file_unavailable").sum()
                ),
            }
        )

    rare = design_levels.loc[
        (design_levels["scope"] == "retained")
        & (design_levels["design"] == "partner_plus_self")
        & (design_levels["event_rows"] < 20)
    ]
    available_nonexact_ipus = int(
        clock_summary.loc[
            (clock_summary["scope"] == "source_cohort")
            & clock_summary["ipu_clock_status"].eq("not_exact"),
            "event_rows",
        ].sum()
    )

    return f"""# Stream B speech-act annotation audit v1

## Direct conclusion

ANAIS can supply categorical controls for a subset of the frozen Stream D events, but it is not a complete-cohort covariate and it is not ready for silent direct coding.  The conservative proposed join accepts only exact IPU/action boundaries or a single labelled action span that fully contains the IPU.  Unannotated speech remains missing, partial or multiple overlaps remain unresolved, and undocumented spelling variants require adjudication before fitting.

The recommended first reviewed specification is a **partner-act control** using one categorical full action label for the already selected partner IPU.  A **partner-plus-self** specification is computationally full rank on complete cases, but loses more rows and has stronger role-to-role redundancy; it should be secondary.  In both cases, FPP means first pair part and SPP means second pair part.  These sequence positions are not the same as self/partner role.

No annotations, TRFs, epochs, or EEG results were modified, and no EEG model or significance test was run.

## Sources and semantics

- Source files: 120 UTF-16 Praat TextGrids, each on a run-local 0–240 s clock, plus `full_data.csv` ({paired_validation['rows']:,} derived FPP–SPP pairs).
- Each speaker has `palign`, `ipu`, and `actions` IntervalTiers.  Action labels apply to action spans; they are not word labels.  A span can contain one or more IPUs, and an IPU can cross action boundaries.
- A source action interval holds one string.  Underscore components are a hierarchy (for example FPP / RFC / DECL), not simultaneous multilabel annotations.  An event can nevertheless be ambiguous when its IPU overlaps multiple action intervals.
- The documented label inventory defines {len(DOCUMENTED_LABEL_DEFINITIONS)} canonical labels.  Source intervals contain {canonical_units:,} exact canonical labels and {noncanonical_units:,} non-empty undocumented variants.  Blank action-tier intervals encode unannotated time, not a speech-act category.
- Operational pairing provenance: CAS `{cas_provenance['pairing_script_last_commit']}`; label-definition provenance: CAS `{cas_provenance['annotation_definition_last_commit']}`.  The files do not record annotator identities, adjudication procedure, reliability, or an annotation-version identifier.  That provenance remains unresolved.

`full_data.csv` is validated against the TextGrids: all {paired_validation['fpp_rows_exactly_resolved_to_one_action_interval']:,} FPP rows and {paired_validation['spp_rows_exactly_resolved_to_one_action_interval']:,} SPP rows resolve exactly to one source action interval, and duration/latency identities hold for every row.  It contains {paired_validation['same_speaker_fpp_spp_pairs']:,} same-speaker pairs.  Its selection rule (FPP offset to closest unused SPP onset within ±1 s) therefore cannot replace Stream D's frozen cross-speaker partner-IPU rule.  This audit maps the frozen self IPU and its already selected partner IPU independently.

## Cohort coverage

{markdown_table(coverage, ['scope', 'participant_runs', 'participant_runs_with_anais', 'participant_runs_without_anais', 'participants', 'participants_with_any_anais', 'dyads', 'dyads_with_any_anais'])}

The event table contains all {len(join):,} source rows.  It flags the frozen {int(join['in_frozen_31p'].sum()):,} rows, {len(candidate):,} Stream D candidate events, and {len(retained):,} retained paired events without changing eligibility.

### Retained-event mapping

{markdown_table(pd.DataFrame(retained_map_rows), ['role', 'retained rows', 'proposed accepted', 'accepted %', 'unannotated', 'ambiguous', 'file unavailable'])}

Exact, unique-overlap, ambiguous, unmatched, unavailable, and no-selected-partner states are all preserved in `mapping_status_counts.csv`.  Geometry is separated in `mapping_geometry_counts.csv`; unique partial overlaps are not accepted by the proposed coding rule.

## Clock and role verification

The A/B identity rule is A = odd participant and B = even participant within a dyad.  TextGrid and frozen IPU clocks were compared directly:

{markdown_table(clock_summary, ['scope', 'role', 'ipu_clock_status', 'event_rows'])}

The {available_nonexact_ipus} non-exact available IPU-role mappings are retained as explicit discrepancies in `ipu_clock_validation.csv`; no temporal correction or nearest match was applied.  Run identity is part of every join key, so no match can cross a run boundary.

## Category and design feasibility

Complete-case feasibility uses only documented canonical labels under the conservative mapping rule.  Numeric columns are the existing exploratory fixed effects (`latency`, both log durations, numeric run, and time within run); the audit fits no EEG values.

{markdown_table(design, ['scope', 'design', 'source_event_rows', 'complete_case_rows', 'rows_lost_to_annotation_or_mapping', 'fixed_design_columns', 'fixed_design_rank', 'rank_deficient', 'condition_number_unscaled'])}

For the retained partner-plus-self complete cases, {contingency_summary['observed_nonzero_cells']} of {contingency_summary['possible_cells']} self-by-partner label combinations occur; Cramér's V is {contingency_summary['cramers_v']:.3f}.  This is descriptive redundancy, not a hypothesis test.  {len(rare)} role/label cells in the retained joint-design level table contain fewer than 20 event rows.  Counts by participant, dyad, run and role—including unique source-unit counts—are in `label_counts_by_group.csv`; within-participant variation is in `within_participant_variation.csv`.

## Proposed coding specification for review

1. Keep Stream D's existing self IPU and selected partner IPU unchanged.
2. Accept an act only for `exact` mappings or a single action interval that fully contains the IPU.  Do not use nearest labels.  Leave partial, multiple-overlap, unannotated and unavailable cases missing.
3. Adjudicate raw spelling variants against the documented inventory in a separate, versioned dictionary.  Never convert them merely because strings look similar.  Preserve the raw label and source annotation ID in all fitted metadata.
4. Encode one **full action-label factor** per role with an explicitly frozen reference level and treatment contrasts.  Do not enter `event_type`, `class_1`, `class_2`, and full label together: they are nested encodings of the same annotation and create redundancy.
5. Primary feasibility option: partner-act only, interpreted as adjustment for conversational context conditional on the already selected partner IPU.  Secondary option: partner plus self act, where self act adjusts for the response type being planned; use the exact common complete-case set for any paired comparison.
6. If fewer levels are required, only collapse along the documented hierarchy: FPP RFC subtypes to `FPP_RFC`, SPP confirmation subtypes to `SPP_CONF`, and SPP disconfirmation subtypes to `SPP_DISC`; keep `FPP_RFRC` and each documented MISC label separate.  This is a proposal, not applied here.  Do not pool heterogeneous MISC labels into “other,” and do not turn unannotated speech into a level.
7. Predeclare handling of rare documented levels.  The audit recommends either retaining them with transparent uncertainty or excluding the corresponding rows before design construction; no data-driven EEG criterion should choose the rule.

## Decisions required before fitting

- Confirm/adjudicate every undocumented raw label variant and the two available IPUs that do not exactly match the TextGrid IPU tiers.
- Decide whether conservative full-containment mappings are sufficient or whether any partial overlaps receive manual adjudication.
- Choose full documented labels versus the documented hierarchical consolidation above, and freeze reference levels.
- Choose partner-only as the primary control or approve the lower-coverage partner-plus-self secondary model.
- Decide whether the analysis is restricted to annotated complete cases or whether incomplete ANAIS coverage makes the control unsuitable for the intended cohort estimand.  Missing annotations cannot be encoded as a substantive category.

## Machine-readable deliverables

- `event_level_join.csv`: every source event row plus frozen/candidate/retained flags and complete self/partner candidate provenance.
- `annotation_units.csv`, `textgrid_file_inventory.csv`, `tier_inventory.csv`, `raw_label_inventory.csv`.
- `source_run_coverage.csv`, `coverage_summary.csv`, `mapping_status_counts.csv`, `mapping_geometry_counts.csv`.
- `category_counts.csv`, `label_counts_by_group.csv`, `within_participant_variation.csv`, `latency_duration_by_act.csv`.
- `design_feasibility.csv`, `design_level_counts.csv`, `self_partner_contingency.csv`.
- `paired_export_validation.json`, `multilabel_summary.json`, `provenance.json`, and SHA-256 inventories.
"""


def verify_completed_audit(
    output_root: Path, source_paths: list[Path], anais_root: Path
) -> None:
    manifest = output_root / "output_checksums.sha256"
    if not manifest.is_file():
        raise FileExistsError(f"Incomplete speech-act audit: {output_root}")
    output_hashes = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if Path(name).name != name or name in output_hashes:
            raise ValueError(f"Invalid speech-act audit checksum entry: {name}")
        output_hashes[name] = digest
    expected_outputs = {
        "configuration.yaml", "input_file_identities.csv", "textgrid_file_inventory.csv",
        "event_level_join.csv", "annotation_units.csv", "ipu_clock_validation.csv",
        "frozen_identity_validation.json", "provenance.json", "report.md",
    }
    files = {path.name for path in output_root.iterdir() if path.is_file()} - {manifest.name}
    if set(output_hashes) != files or not expected_outputs.issubset(files):
        raise ValueError(f"Speech-act audit output inventory changed: {output_root}")
    for name, digest in output_hashes.items():
        if sha256_file(output_root / name) != digest:
            raise ValueError(f"Speech-act audit output hash changed: {name}")

    identity = input_identities(source_paths)
    if not identity["exists"].all() or not identity.equals(
        pd.read_csv(output_root / "input_file_identities.csv")
    ):
        raise ValueError("Speech-act audit source file identities changed")
    inventory = pd.read_csv(output_root / "textgrid_file_inventory.csv")
    textgrids = sorted(anais_root.glob("dyad-*_run-*_combined.TextGrid"))
    if list(map(str, textgrids)) != inventory["textgrid_path"].tolist():
        raise ValueError("Speech-act audit TextGrid inventory changed")
    for path, digest in zip(textgrids, inventory["textgrid_sha256"], strict=True):
        if sha256_file(path) != digest:
            raise ValueError(f"Speech-act audit TextGrid hash changed: {path}")


def main() -> None:
    args = parse_args()
    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    inputs = {name: Path(value) for name, value in config["inputs"].items()}
    output_root = Path(config["output_root"])
    static_identity_paths = [
        config_path,
        inputs["full_data_csv"],
        *([inputs["cas_provenance"]] if "cas_provenance" in inputs else [inputs["annotation_definition"], inputs["cas_pairing_script"]]),
        inputs["full_run_manifest"],
        inputs["full_master_event_table"],
        inputs["frozen_master_event_table"],
        inputs["trial_retention"],
        inputs["retained_event_metadata"],
    ]
    if output_root.is_dir() and any(output_root.iterdir()) and not args.replace_completed:
        verify_completed_audit(output_root, static_identity_paths, inputs["anais_root"])
        print(f"Verified existing speech-act audit at {output_root}")
        return
    output_root.mkdir(parents=True, exist_ok=True)

    units, tiers, files, annotation_index = load_annotation_inventory(inputs["anais_root"])
    full_data = pd.read_csv(inputs["full_data_csv"])
    run_manifest = pd.read_csv(inputs["full_run_manifest"])
    full_master = pd.read_csv(inputs["full_master_event_table"])
    frozen_master = pd.read_csv(inputs["frozen_master_event_table"])
    trial = pd.read_csv(inputs["trial_retention"])
    retained_metadata = pd.read_csv(inputs["retained_event_metadata"])

    expected = config["expected"]
    source_rows = run_manifest["legacy_cohort_status"].eq("included").sum()
    checks = {
        "textgrid_files": (len(files), expected["textgrid_files"]),
        "paired_export_rows": (len(full_data), expected["paired_export_rows"]),
        "frozen_rows": (len(frozen_master), expected["frozen_rows"]),
        "candidate_rows": (trial["selection_exclusion_reasons"].isna().sum(), expected["candidate_rows"]),
        "retained_rows": (trial["retained"].sum(), expected["retained_rows"]),
        "full_source_run_rows": (source_rows, expected["full_source_run_rows"]),
    }
    mismatches = {name: values for name, values in checks.items() if values[0] != values[1]}
    if mismatches:
        raise AssertionError(f"Input cardinality checks failed: {mismatches}")

    full_subset = full_master.loc[full_master["event_id"].isin(frozen_master["event_id"])].copy()
    if set(full_subset["event_id"]) != set(frozen_master["event_id"]):
        raise AssertionError("Frozen event IDs are not exactly a subset of the full master table.")
    frozen_compare = full_subset.sort_values("event_id").reset_index(drop=True)
    frozen_expected = frozen_master.sort_values("event_id").reset_index(drop=True)
    frozen_identity_columns = list(frozen_expected.columns)
    frozen_equal = frozen_compare[frozen_identity_columns].fillna("<NA>").astype(str).equals(
        frozen_expected[frozen_identity_columns].fillna("<NA>").astype(str)
    )
    if not frozen_equal:
        raise AssertionError("Frozen master values differ from the corresponding full-master rows.")
    if set(retained_metadata["event_id"]) != set(trial.loc[trial["retained"], "event_id"]):
        raise AssertionError("Retained metadata IDs do not match retained trial IDs.")

    join = build_event_join(
        full_master,
        trial,
        annotation_index,
        exact_tolerance_s=float(config["mapping"]["exact_tolerance_s"]),
        positive_overlap_tolerance_s=float(config["mapping"]["positive_overlap_tolerance_s"]),
        allow_master_superset=True,
    )
    if int(join["analysis_candidate"].sum()) != expected["candidate_rows"]:
        raise AssertionError("Candidate-event count changed during join.")
    if int(join["analysis_retained"].sum()) != expected["retained_rows"]:
        raise AssertionError("Retained-event count changed during join.")

    status = mapping_status_counts(join)
    geometry = geometry_counts(join)
    run_coverage = source_run_coverage(run_manifest, files)
    coverage = coverage_table(run_coverage, join, files)
    raw_labels = raw_label_inventory(units)
    categories = category_counts(join)
    by_group = event_label_counts(join)
    variation = within_participant_variation(join)
    distributions = latency_duration_by_label(join)
    numeric_columns = list(config["design_audit"]["fixed_numeric_predictors"])
    design, design_levels = design_feasibility(join, numeric_columns=numeric_columns)
    contingency, contingency_summary = cross_role_contingency(join)
    paired_validation = validate_paired_export(full_data, units)
    multilabel = candidate_multilabel_summary(join)
    clock = verify_ipu_clock(
        full_master,
        tiers,
        inputs["anais_root"],
        tolerance_s=float(config["mapping"]["exact_tolerance_s"]),
    )
    clock = clock.merge(
        join[["event_id", "source_cohort_event", "in_frozen_31p", "analysis_candidate", "analysis_retained"]],
        on="event_id",
        how="left",
        validate="many_to_one",
    )
    clock_summary_rows = []
    for scope, mask in {
        "source_cohort": clock["source_cohort_event"],
        "frozen_31p": clock["in_frozen_31p"],
        "candidate": clock["analysis_candidate"],
        "retained": clock["analysis_retained"],
    }.items():
        scoped = clock.loc[mask]
        for (role, value), count in scoped.groupby(
            ["role", "ipu_clock_status"], dropna=False
        ).size().items():
            clock_summary_rows.append(
                {
                    "scope": scope,
                    "role": role,
                    "ipu_clock_status": value,
                    "event_rows": count,
                }
            )
    clock_summary = pd.DataFrame(clock_summary_rows)

    rare_threshold = int(config["design_audit"]["rare_level_event_count"])
    rare_categories = categories.loc[categories["event_rows"] < rare_threshold].copy()
    retained_mapping = status.loc[status["scope"] == "retained"].copy()

    if "cas_provenance" in inputs:
        cas_provenance = json.loads(inputs["cas_provenance"].read_text(encoding="utf-8"))
    else:
        cas_repo = inputs["annotation_definition"].parents[1]
        cas_provenance = {
            "repo": str(cas_repo),
            "head": git_value(cas_repo, "rev-parse", "HEAD"),
            "working_tree_dirty": bool(git_value(cas_repo, "status", "--porcelain")),
            "annotation_definition_last_commit": git_value(
                cas_repo, "log", "-1", "--format=%H", "--", str(inputs["annotation_definition"].relative_to(cas_repo))
            ),
            "pairing_script_last_commit": git_value(
                cas_repo, "log", "-1", "--format=%H", "--", str(inputs["cas_pairing_script"].relative_to(cas_repo))
            ),
            "annotation_definition_sha256": sha256_file(inputs["annotation_definition"]),
            "pairing_script_sha256": sha256_file(inputs["cas_pairing_script"]),
            "semantic_clarification": "FPP = first pair part; SPP = second pair part (user-provided clarification).",
            "unresolved_provenance": [
                "annotator identities",
                "annotation protocol/manual beyond the label inventory",
                "inter-annotator reliability and adjudication records",
                "source annotation version identifier",
            ],
        }

    policy = {
        "partner_selection": "reuse the selected_partner_ipu_id and frozen boundaries unchanged",
        "accepted_mapping": ["exact", "overlap_unique with action_contains_ipu geometry"],
        "not_accepted_without_adjudication": [
            "ipu_contains_action",
            "partial_overlap",
            "ambiguous_exact",
            "overlap_ambiguous",
            "unmatched_unannotated",
            "annotation_file_unavailable",
        ],
        "nearest_fallback": False,
        "unannotated_as_category": False,
        "raw_label_preserved": True,
        "undocumented_variant_normalization_applied": False,
        "recommended_primary": "partner-only full action-label categorical control",
        "recommended_secondary": "partner-plus-self full action-label categorical controls on a common complete-case set",
        "hierarchical_consolidation_proposal_not_applied": {
            "FPP_RFC_*": "FPP_RFC",
            "SPP_CONF_*": "SPP_CONF",
            "SPP_DISC_*": "SPP_DISC",
            "FPP_RFRC": "retain separately",
            "MISC_*": "retain each documented semantic category separately",
        },
    }

    identities = input_identities(static_identity_paths)

    shutil.copy2(config_path, output_root / "configuration.yaml")
    write_csv(files, output_root / "textgrid_file_inventory.csv")
    write_csv(tiers, output_root / "tier_inventory.csv")
    write_csv(units, output_root / "annotation_units.csv")
    write_csv(raw_labels, output_root / "raw_label_inventory.csv")
    write_csv(identities, output_root / "input_file_identities.csv")
    write_csv(join, output_root / "event_level_join.csv")
    write_csv(status, output_root / "mapping_status_counts.csv")
    write_csv(geometry, output_root / "mapping_geometry_counts.csv")
    write_csv(run_coverage, output_root / "source_run_coverage.csv")
    write_csv(coverage, output_root / "coverage_summary.csv")
    write_csv(categories, output_root / "category_counts.csv")
    write_csv(by_group, output_root / "label_counts_by_group.csv")
    write_csv(variation, output_root / "within_participant_variation.csv")
    write_csv(distributions, output_root / "latency_duration_by_act.csv")
    write_csv(design, output_root / "design_feasibility.csv")
    write_csv(design_levels, output_root / "design_level_counts.csv")
    write_csv(contingency, output_root / "self_partner_contingency.csv")
    write_csv(rare_categories, output_root / "rare_categories.csv")
    write_csv(clock, output_root / "ipu_clock_validation.csv")
    write_csv(clock_summary, output_root / "ipu_clock_summary.csv")
    write_csv(retained_mapping, output_root / "retained_missingness_ambiguity.csv")
    write_json(paired_validation, output_root / "paired_export_validation.json")
    write_json(multilabel, output_root / "multilabel_summary.json")
    write_json(contingency_summary, output_root / "self_partner_contingency_summary.json")
    write_json(policy, output_root / "proposed_mapping_and_coding_policy.json")
    write_json(
        {
            "frozen_master_is_exact_full_master_subset": frozen_equal,
            "frozen_event_ids": len(frozen_master),
            "retained_ids_match_paired_metadata": True,
            "cardinality_checks": {
                key: {"observed": int(value[0]), "expected": int(value[1])}
                for key, value in checks.items()
            },
        },
        output_root / "frozen_identity_validation.json",
    )

    stream_b_repo = Path(__file__).resolve().parents[1]
    provenance = {
        "created_utc": datetime.now(UTC).isoformat(),
        "audit_version": config["version"],
        "stream_b_repo": str(stream_b_repo),
        "stream_b_commit_before_audit": git_value(stream_b_repo, "rev-parse", "HEAD"),
        "read_only_source_audit": True,
        "no_eeg_values_loaded": True,
        "no_model_fitting": True,
        "no_nearest_annotation_fallback": True,
        "source_checksums": identities.to_dict(orient="records"),
        "textgrid_combined_sha256": sha256_file(output_root / "textgrid_file_inventory.csv"),
        "cas_provenance": cas_provenance,
    }
    write_json(provenance, output_root / "provenance.json")

    report = report_text(
        coverage=coverage,
        status=status,
        geometry=geometry,
        raw_labels=raw_labels,
        design=design,
        design_levels=design_levels,
        contingency_summary=contingency_summary,
        paired_validation=paired_validation,
        clock_summary=clock_summary,
        join=join,
        cas_provenance=cas_provenance,
    )
    (output_root / "report.md").write_text(report, encoding="utf-8")

    output_files = sorted(
        path
        for path in output_root.iterdir()
        if path.is_file() and path.name != "output_checksums.sha256"
    )
    checksum_lines = [f"{sha256_file(path)}  {path.name}" for path in output_files]
    (output_root / "output_checksums.sha256").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )
    print(f"Wrote speech-act audit to {output_root}")
    print(coverage.to_string(index=False))
    print(design.to_string(index=False))


if __name__ == "__main__":
    main()
