#!/usr/bin/env python3
"""Rebuild TURN behavioural transition membership and export aggregate counts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import operator
from pathlib import Path

import numpy as np
import pandas as pd

from turntaking.release.contract import sha256_file
from turntaking.revision.behavioral_histograms_log_duration import (
    load_yaml,
    reconstruct_reference_events,
)
from turntaking.revision.prepare import _build_events


ROOT = Path(__file__).resolve().parents[2]
FIGURE_CONFIG = ROOT / "configs/revision/behavioral_histograms_log_duration_v1.yaml"
SECTION1_CONFIG = ROOT / "configs/revision/section1.yaml"
MODEL_SPEC = ROOT / "configs/revision/behavioural_models_v1.yaml"
COMPARE = {">": operator.gt, ">=": operator.ge}


def event_table(path: Path, **options) -> pd.DataFrame:
    frame = pd.read_csv(path, **options)
    if frame["event_id"].isna().any() or frame["event_id"].eq("").any():
        raise ValueError(f"Missing event ID in {path.name}")
    return frame.set_index("event_id", verify_integrity=True)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_inputs(args, figure: dict) -> tuple[dict[str, Path], dict[str, str]]:
    v1 = args.figure_root / "v1"
    v2 = args.figure_root / Path(figure["paths"]["output_root"]).name
    files = {
        "master_event_table": args.manifest_root / "section1_master_event_table.csv",
        "run_manifest": args.manifest_root / "section1_run_manifest.csv",
        "saved_behavioral_event_table": v1 / "source_events_and_eligibility.csv",
        "figure3_ledger": v2 / "source_events_and_eligibility.csv",
        "ipu_manifest": v1 / "source_file_manifest.csv",
        "self_speech_act_mapping": args.speech_act_mapping,
        "figure_v1_provenance": v1 / "provenance.json",
        "figure3_provenance": v2 / "provenance.json",
        "figure_config": FIGURE_CONFIG,
        "section1_config": SECTION1_CONFIG,
        "model_specification": MODEL_SPEC,
    }
    original = json.loads(files["figure_v1_provenance"].read_text(encoding="utf-8"))
    official = json.loads(files["figure3_provenance"].read_text(encoding="utf-8"))
    expected = figure["authoritative_hashes"] | {
        "ipu_manifest": original["artifact_sha256"]["source_file_manifest.csv"],
        "figure3_ledger": official["artifact_sha256"]["source_events_and_eligibility.csv"],
        "figure_config": official["configuration_sha256"],
    }
    hashes = {key: sha256_file(path) for key, path in files.items()}
    for key in hashes.keys() & expected.keys():
        require(hashes[key] == expected[key], f"Authoritative input hash changed for {key}")
    return files, hashes


def rebind_ipus(runs: pd.DataFrame, manifest: Path, root: Path) -> pd.DataFrame:
    sources = pd.read_csv(manifest)
    filenames = sources["path"].map(lambda value: Path(value).name)
    require(filenames.is_unique, "Ambiguous relocated IPU filenames")
    paths = dict(zip(filenames, sources["sha256"], strict=True))
    included = runs["legacy_cohort_status"].eq("included")
    selected = runs.loc[included].copy()
    required = {
        Path(value).name
        for column in ("annotation_path", "partner_annotation_path")
        for value in selected[column]
    }
    require(required == paths.keys(), "Raw IPU manifest does not cover the legacy run cohort")
    for name in sorted(required):
        require(sha256_file(root / name) == paths[name], f"Relocated IPU hash mismatch for {name}")
    for column in ("annotation_path", "partner_annotation_path"):
        selected[column] = selected[column].map(lambda value: str(root / Path(value).name))
    return selected


def verify_figure(
    broad: pd.DataFrame, prior: pd.DataFrame, official: pd.DataFrame, mapping: pd.DataFrame, sample: dict
) -> tuple[pd.Series, pd.Series, pd.Series]:
    grouping = ["subject_id", "dyad_id", "run"]
    keys = grouping + ["self_ipu_id", "selected_partner_ipu_id_4s", "partner_candidate_count_4s", "tie_count_4s"]
    for reference in (prior, official):
        require(broad.index.equals(reference.index), "Figure input membership or order changed")
        require(
            broad[keys].fillna("").equals(reference[keys].fillna("")),
            "Figure source or partner identities differ",
        )
        for name in ("self_duration", "log_self_duration", "latency_4s"):
            require(
                np.allclose(broad[name], reference[name], rtol=0, atol=1e-10, equal_nan=True),
                f"Figure source {name} differs",
            )
    require(mapping.index.isin(broad.index).all(), "A frozen EEG mapping ID is absent from the source cohort")
    require(
        broad.loc[mapping.index, grouping].equals(mapping[grouping]),
        "Frozen EEG mapping and source participant/run identities disagree",
    )
    low, high = sample["displayed_latency_window_seconds"]
    inner_low, inner_high = sample["duration_panel_latency_window_seconds"]
    latency_display = broad["latency_4s"].between(low, high, inclusive="neither")
    duration_display = broad["self_duration"].between(0, sample["maximum_self_duration_seconds"], inclusive="neither")
    display = latency_display & duration_display
    inner = broad["latency_4s"].between(inner_low, inner_high, inclusive="neither")
    eligible = display & inner
    grey = display & ~inner
    for reference in (prior, official):
        require(eligible.equals(reference["duration_panel_eligible"]), "Figure 3A eligibility IDs differ")
        require(display.equals(reference["latency_panel_eligible"]), "Figure 3B eligibility IDs differ")
    require(
        inner.equals(official["strict_inclusion_window"]) and display.equals(official["displayable_under_legacy_bounds"]),
        "Official Figure 3 window masks differ",
    )
    speech_act = mapping["self_act_group"].reindex(broad.index)
    require(speech_act.notna().equals(official["in_frozen_included_mapping"]), "SELF mapping membership differs")
    require(inner.loc[mapping.index].all(), "A frozen EEG mapping ID is outside the Figure 3 inclusion window")
    group = pd.Series("omitted", index=broad.index)
    group.loc[grey] = "Excluded trials"
    group.loc[eligible] = "Other/unaligned included"
    for category in ("FPP", "SPP"):
        group.loc[eligible & speech_act.eq(category)] = category
    require(group.equals(official["histogram_group"]), "Official Figure 3 category masks differ")
    require(eligible.sum() == sample["reference_duration_histogram_total"], "Figure 3A count changed")
    require(display.sum() == sample["reference_latency_histogram_total"], "Figure 3B count changed")
    return eligible, grey, latency_display


def checked_model_terms(events: pd.DataFrame, columns: dict) -> pd.DataFrame:
    valid = {}
    for term, definition in columns.items():
        if term == "participant":
            continue
        values = pd.to_numeric(events[definition["source"]])
        available = np.isfinite(values)
        if definition["transform"] == "natural_log":
            raw = pd.to_numeric(events[definition["raw"]])
            positive = np.isfinite(raw) & raw.gt(0)
            require(available.equals(positive), f"Invalid saved log domain for {term}")
            require(
                np.allclose(values[positive], np.log(raw[positive]), rtol=0, atol=1e-10),
                f"Saved {term} does not match the natural log of seconds",
            )
        else:
            require(definition["transform"] == "identity", f"Unsupported transform for {term}")
        valid[term] = available
    return pd.DataFrame(valid)


def count_row(stage: str, table: pd.DataFrame, *, policy: str = "", model: str = "") -> dict:
    payload = "".join(f"{event_id}\n" for event_id in sorted(table.index)).encode("utf-8")
    return {
        "stage": stage,
        "policy": policy,
        "model": model,
        "events": len(table),
        "participants": table["subject_id"].nunique(),
        "dyads": table["dyad_id"].nunique(),
        "participant_runs": len(table[["subject_id", "run"]].drop_duplicates()),
        "event_ids_sha256": hashlib.sha256(payload).hexdigest(),
    }


def field_quality(table: pd.DataFrame) -> dict:
    result = {}
    for field in ("self_duration", "other_duration", "latency", "log_self_duration", "log_other_duration"):
        values = pd.to_numeric(table[field])
        result[field] = {
            "missing": int(values.isna().sum()),
            "nonfinite_nonmissing": int((~np.isfinite(values) & values.notna()).sum()),
        }
        if field in ("self_duration", "other_duration"):
            result[field]["nonpositive"] = int((np.isfinite(values) & values.le(0)).sum())
    return result


def audit(args) -> tuple[list[dict], dict]:
    spec, figure, section1 = (load_yaml(path) for path in (MODEL_SPEC, FIGURE_CONFIG, SECTION1_CONFIG))
    files, hashes = verify_inputs(args, figure)
    runs = pd.read_csv(files["run_manifest"])
    master = event_table(files["master_event_table"], dtype=str, keep_default_na=False)
    included_runs = rebind_ipus(runs, files["ipu_manifest"], args.ipu_root)
    legacy = master.loc[master[["subject_id", "run"]].apply(tuple, axis=1).isin(
        set(zip(included_runs["subject_id"], included_runs["run"].astype(str), strict=True))
    )]
    section1["paths"]["annotation_root"] = str(args.ipu_root)
    index = {(row["subject_id"], row["run"]): row for row in included_runs.to_dict("records")}
    narrow = pd.DataFrame(_build_events(section1, index)).set_index("event_id", verify_integrity=True)
    fields = master.columns.difference(["self_annotation_path", "partner_annotation_path"])
    require(narrow[fields].equals(legacy[fields]), "Narrow transition reconstruction differs from the master table")

    broad_source = master.replace("", np.nan).reset_index()
    broad_source["run"] = pd.to_numeric(broad_source["run"])
    resolved_runs = runs.copy()
    resolved_runs.loc[included_runs.index] = included_runs
    rebuilt, ipu_files, _ = reconstruct_reference_events(broad_source, resolved_runs, figure)
    broad = rebuilt.set_index("event_id", verify_integrity=True)
    require(broad.index.equals(legacy.index), "Broad and narrow source populations differ")
    prior = event_table(files["saved_behavioral_event_table"])
    official = event_table(files["figure3_ledger"])
    mapping = event_table(files["self_speech_act_mapping"], low_memory=False)
    fig_eligible, fig_grey, fig_lat_window = verify_figure(broad, prior, official, mapping, figure["sample"])
    fig_display = fig_eligible | fig_grey

    cohort = spec["cohort"]
    require(cohort["legacy_cohort_status"] == figure["sample"]["cohort_status"], "Legacy run cohort definitions disagree")
    require(spec["columns"]["participant"] == "subject_id", "Participant grouping differs from the run manifest")
    matched = legacy["eligibility_status"].eq(cohort["transition_status"])
    latency = pd.to_numeric(legacy["latency"])
    self_duration = pd.to_numeric(legacy["self_duration"])
    low, high = cohort["signed_latency_open_interval_seconds"]
    open_window = matched & latency.between(low, high, inclusive="neither")
    complete = checked_model_terms(master, spec["columns"]).loc[legacy.index]
    require(fig_eligible.index[fig_eligible].isin(legacy.index[open_window]).all(), "Figure 3 eligible rows leave the matched open window")
    rows = [
        count_row("section1_master", master),
        count_row("outside_legacy_runs", master.loc[~master.index.isin(legacy.index)]),
        count_row("legacy_behavioural_source", legacy),
        count_row("narrow_unmatched", legacy.loc[~matched]),
        count_row("narrow_matched", legacy.loc[matched]),
        count_row("matched_outside_open_latency", legacy.loc[matched & ~open_window]),
        count_row("matched_open_latency", legacy.loc[open_window]),
        count_row("figure3_duration_eligible", broad.loc[fig_eligible]),
        count_row("figure3_grey_excluded", broad.loc[fig_grey]),
        count_row("figure3_latency_display", broad.loc[fig_display]),
        count_row("figure3_omitted", broad.loc[~fig_display]),
        count_row("figure3_omitted_latency", broad.loc[~fig_lat_window]),
        count_row("figure3_omitted_duration_within_display_latency", broad.loc[fig_lat_window & ~fig_display]),
        count_row("matched_open_latency_outside_figure3_duration", legacy.loc[open_window & ~fig_eligible]),
        count_row("eeg_mapping_reference_only", mapping),
    ]
    model_exclusions = {}
    for label, cutoff in cohort["self_duration_cutoff"]["alternatives"].items():
        passes = COMPARE[cutoff["operator"]]
        threshold = cutoff["seconds"]
        rows.extend([
            count_row("figure3_duration_eligible", broad.loc[fig_eligible & passes(broad["self_duration"], threshold)], policy=label),
            count_row("figure3_grey_excluded", broad.loc[fig_grey & passes(broad["self_duration"], threshold)], policy=label),
        ])
        common = open_window & passes(self_duration, threshold)
        model_exclusions[label] = {}
        for name, model in spec["models"].items():
            usable = complete[[model["outcome"], model["predictor"]]].all(axis=1)
            selected = common & usable
            rows.append(count_row("model_eligible", legacy.loc[selected], policy=label, model=name))
            model_exclusions[label][name] = {
                "removed_for_self_duration_cutoff": int((open_window & ~common).sum()),
                "removed_for_missing_or_invalid_terms_after_cutoff": int((common & ~usable).sum()),
                "negative_latency_retained": int((selected & latency.lt(0)).sum()),
            }
    receipt = {
        "input_sha256": hashes,
        "verified_ipu_files": len(ipu_files),
        "run_manifest_slots": len(runs),
        "quality": {
            "master": field_quality(master),
            "legacy_behavioural_source": field_quality(legacy),
            "model_open_latency": field_quality(legacy.loc[open_window]),
        },
        "model_window_exact_self_duration_boundary": {
            "10_ms": int((open_window & self_duration.eq(0.01)).sum()),
            "100_ms": int((open_window & self_duration.eq(0.1)).sum()),
        },
        "model_exclusions": model_exclusions,
    }
    return rows, receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-root", required=True, type=Path)
    parser.add_argument("--ipu-root", required=True, type=Path)
    parser.add_argument("--figure-root", required=True, type=Path)
    parser.add_argument("--speech-act-mapping", required=True, type=Path)
    parser.add_argument("--counts-output", required=True, type=Path)
    args = parser.parse_args()
    rows, receipt = audit(args)
    with args.counts_output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
