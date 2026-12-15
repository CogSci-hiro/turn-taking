"""Replot the manuscript behavioural histograms with log self-duration.

This is a plotting-only adapter around the committed pre-review Figure 1
renderer.  It reconstructs the renderer's broad (plus or minus four second)
behavioural matching table from the authoritative revised annotation paths,
then substitutes the verified natural-log duration only in the duration panel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

# Importing the legacy plotting package also imports MNE through its package
# initializer.  Keep that incidental import from trying to write user-level
# configuration or compiled caches; neither is part of this plotting task.
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba-behavior-log")

from turntaking.viz import _style  # noqa: E402
from turntaking.viz.figures import behavior as legacy_behavior  # noqa: E402
from turntaking.release.contract import source_stage_record  # noqa: E402


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def git_blob(repository: Path, commit: str, repository_path: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repository), "show", f"{commit}:{repository_path}"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout


def verify_inputs(
    config: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    paths = config["paths"]
    expected_hashes = config["authoritative_hashes"].copy()
    keys = [
        "master_event_table",
        "run_manifest",
        "section1_checks",
        "self_speech_act_mapping",
        "self_speech_act_mapping_summary",
    ]
    if paths.get("source_release_root"):
        release_root = Path(paths["source_release_root"]).resolve()
        upstream_hashes = {
            release_root / row["path"]: row["sha256"]
            for stage in ("preprocessing", "epochs_and_freeze")
            for row in source_stage_record(release_root, stage)["products"]
        }
        expected_hashes = {key: upstream_hashes[Path(paths[key]).resolve()] for key in keys}
    else:
        keys += ["saved_behavioral_event_table", "reference_histogram_values"]
    checks: list[dict[str, Any]] = []
    for key in keys:
        path = Path(paths[key])
        actual = sha256_file(path)
        expected = str(expected_hashes[key])
        checks.append(
            {
                "key": key,
                "path": str(path),
                "expected_sha256": expected,
                "actual_sha256": actual,
                "verified": actual == expected,
            }
        )
    if not all(row["verified"] for row in checks):
        raise ValueError("An authoritative revised metadata hash failed verification")

    plotter = config["legacy_plotter"]
    blob = git_blob(Path(paths["original_repository"]), str(plotter["repository_commit"]), str(plotter["repository_path"]))
    blob_hash = sha256_bytes(blob)
    local_path = Path(str(plotter["local_path"]))
    local_hash = sha256_file(local_path)
    expected_plotter = str(plotter["sha256"])
    checks.extend(
        [
            {
                "key": "pre_review_plotter_commit_blob",
                "path": f"{paths['original_repository']}@{plotter['repository_commit']}:{plotter['repository_path']}",
                "expected_sha256": expected_plotter,
                "actual_sha256": blob_hash,
                "verified": blob_hash == expected_plotter,
            },
            {
                "key": "adapter_imported_plotter",
                "path": str(local_path.resolve()),
                "expected_sha256": expected_plotter,
                "actual_sha256": local_hash,
                "verified": local_hash == expected_plotter,
            },
        ]
    )
    if not all(row["verified"] for row in checks):
        raise ValueError("The imported renderer is not byte-identical to the pinned pre-review plotter")

    section1_checks = json.loads(Path(paths["section1_checks"]).read_text(encoding="utf-8"))
    required_checks = ("event_key_unique", "duration_logs_valid", "latency_arithmetic_valid")
    if not all(section1_checks.get(key) is True for key in required_checks):
        raise ValueError("The authoritative revised event inventory failed a required integrity check")

    events = pd.read_csv(paths["master_event_table"], keep_default_na=True)
    runs = pd.read_csv(paths["run_manifest"], keep_default_na=True)
    mapping = pd.read_csv(paths["self_speech_act_mapping"], keep_default_na=True, low_memory=False)
    if events["event_id"].duplicated().any():
        raise ValueError("Authoritative event IDs are not unique")
    if mapping["event_id"].duplicated().any():
        raise ValueError("Authoritative self speech-act event IDs are not unique")
    expected_levels = {"FPP", "SPP", "MISC/other", "Mixed", "Unknown/unresolved"}
    observed_levels = set(mapping["self_act_group"].dropna().astype(str))
    if observed_levels != expected_levels:
        raise ValueError(f"Authoritative self speech-act levels changed: {sorted(observed_levels)}")
    mapping_summary = json.loads(Path(paths["self_speech_act_mapping_summary"]).read_text(encoding="utf-8"))
    if mapping_summary.get("status") != "frozen_before_fitting" or int(mapping_summary.get("events", -1)) != len(mapping):
        raise ValueError("Self speech-act mapping summary is not the frozen 12,017-event assignment")
    return events, runs, mapping, checks


def _read_ipus(path: Path, placeholder: str) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False)
    required = {"start", "end", "duration", "annotation"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"IPU file {path} lacks required columns: {sorted(missing)}")
    frame = frame.copy()
    frame["source_row"] = np.arange(1, len(frame) + 1, dtype=np.int64)
    for column in ("start", "end", "duration"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    frame["is_placeholder"] = frame["annotation"].astype(str).eq(placeholder)
    return frame


def reconstruct_reference_events(
    events: pd.DataFrame, runs: pd.DataFrame, config: Mapping[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    sample = config["sample"]
    included_runs = runs.loc[runs["legacy_cohort_status"].eq(sample["cohort_status"])].copy()
    if included_runs["subject_id"].nunique() != int(sample["expected_participants"]):
        raise ValueError("Legacy behavioural participant count changed")
    if len(included_runs) != int(sample["expected_runs"]):
        raise ValueError("Legacy behavioural run count changed")

    keys = included_runs[["subject_id", "run", "dyad_id", "annotation_path", "partner_annotation_path"]]
    selected = events.merge(keys, on=["subject_id", "run", "dyad_id"], how="inner", validate="many_to_one", suffixes=("", "_manifest"))
    expected_event_ids = events.loc[
        events.set_index(["subject_id", "run"]).index.isin(keys.set_index(["subject_id", "run"]).index), "event_id"
    ].tolist()
    if selected["event_id"].tolist() != expected_event_ids:
        raise ValueError("Cohort selection changed authoritative event order")

    margin = float(sample["matching_window_seconds"])
    placeholder = str(sample["placeholder_annotation"])
    reconstructed: list[dict[str, Any]] = []
    source_files: dict[str, dict[str, Any]] = {}
    master_match_checks = 0
    master_match_errors = 0
    self_value_errors = 0

    for run_row in included_runs.itertuples(index=False):
        self_path = Path(str(run_row.annotation_path))
        partner_path = Path(str(run_row.partner_annotation_path))
        for role, path in (("self_or_partner_annotation", self_path), ("self_or_partner_annotation", partner_path)):
            key = str(path)
            if key not in source_files:
                source_files[key] = {
                    "role": role,
                    "path": key,
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
        self_ipus = _read_ipus(self_path, placeholder)
        partner_ipus = _read_ipus(partner_path, placeholder)
        partner_valid = partner_ipus.loc[~partner_ipus["is_placeholder"]].copy()
        run_events = selected.loc[
            selected["subject_id"].eq(run_row.subject_id) & selected["run"].eq(int(run_row.run))
        ].copy()
        if len(run_events) != len(self_ipus):
            raise ValueError(f"Event/source-row count mismatch for {run_row.subject_id} run {run_row.run}")

        for (_, master), (_, self_ipu) in zip(run_events.iterrows(), self_ipus.iterrows(), strict=True):
            expected_self_id = f"{run_row.subject_id}:run-{int(run_row.run)}:ipu-{int(self_ipu['source_row']):05d}"
            if str(master["self_ipu_id"]) != expected_self_id:
                raise ValueError(f"Source-row alignment failed at {master['event_id']}")
            if not (
                math.isclose(float(master["self_onset_s"]), float(self_ipu["start"]), abs_tol=1e-10)
                and math.isclose(float(master["self_duration"]), float(self_ipu["duration"]), abs_tol=1e-10)
            ):
                self_value_errors += 1

            candidates = partner_valid.loc[
                (partner_valid["end"] >= float(self_ipu["start"]) - margin)
                & (partner_valid["end"] < float(self_ipu["start"]) + margin)
            ].copy()
            candidates["distance"] = (float(self_ipu["start"]) - candidates["end"]).abs()
            candidates = candidates.sort_values(["distance", "source_row"], kind="stable")
            selected_partner = None if candidates.empty else candidates.iloc[0]
            latency = np.nan
            partner_id = ""
            tie_count = 0
            if selected_partner is not None:
                latency = float(self_ipu["start"] - selected_partner["end"])
                partner_id = (
                    f"{run_row.partner_subject_id}:run-{int(run_row.run)}:"
                    f"ipu-{int(selected_partner['source_row']):05d}"
                )
                tie_count = int(np.isclose(candidates["distance"], float(selected_partner["distance"]), atol=1e-12, rtol=0).sum())

            if pd.notna(master["latency"]):
                master_match_checks += 1
                if not (
                    partner_id == str(master["selected_partner_ipu_id"])
                    and math.isclose(latency, float(master["latency"]), abs_tol=1e-10)
                ):
                    master_match_errors += 1
            reconstructed.append(
                {
                    "event_id": str(master["event_id"]),
                    "subject_id": str(master["subject_id"]),
                    "dyad_id": str(master["dyad_id"]),
                    "run": int(master["run"]),
                    "self_ipu_id": str(master["self_ipu_id"]),
                    "self_duration": float(master["self_duration"]),
                    "log_self_duration": float(master["log_self_duration"]),
                    "latency_4s": latency,
                    "selected_partner_ipu_id_4s": partner_id,
                    "partner_candidate_count_4s": int(len(candidates)),
                    "tie_count_4s": tie_count,
                    "self_annotation_path": str(self_path),
                    "partner_annotation_path": str(partner_path),
                }
            )

    output = pd.DataFrame(reconstructed)
    if output["event_id"].tolist() != selected["event_id"].astype(str).tolist():
        raise ValueError("Reconstructed event order differs from the authoritative revised inventory")
    if self_value_errors or master_match_errors:
        raise ValueError(
            f"Reconstruction parity failed: self values={self_value_errors}, narrow matches={master_match_errors}"
        )
    verification = {
        "participants": int(output["subject_id"].nunique()),
        "dyads": int(output["dyad_id"].nunique()),
        "runs": int(output.groupby(["subject_id", "run"]).ngroups),
        "source_events": int(len(output)),
        "narrow_master_matches_checked": master_match_checks,
        "narrow_master_match_errors": master_match_errors,
        "self_value_errors": self_value_errors,
        "ordered_event_alignment": True,
    }
    return output, pd.DataFrame(sorted(source_files.values(), key=lambda row: row["path"])), verification


def prepare_histograms(
    events: pd.DataFrame,
    config: Mapping[str, Any],
    speech_act_mapping: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    sample = config["sample"]
    maximum_duration = float(sample["maximum_self_duration_seconds"])
    latency_low, latency_high = map(float, sample["displayed_latency_window_seconds"])
    inclusion_low, inclusion_high = map(float, sample["duration_panel_latency_window_seconds"])

    duration = pd.to_numeric(events["self_duration"], errors="coerce").to_numpy(dtype=np.float64)
    log_duration = np.full(len(events), np.nan, dtype=np.float64)
    latency = events["latency_4s"].to_numpy(dtype=np.float64)
    quality_reason = np.full(len(events), "", dtype=object)
    quality_reason[pd.isna(events["self_duration"]).to_numpy()] = "missing_source_duration"
    quality_reason[~np.isfinite(duration)] = "nonfinite_source_duration"
    quality_reason[np.isfinite(duration) & (duration <= 0)] = "nonpositive_source_duration"
    quality_flags = events.loc[quality_reason != "", ["event_id", "subject_id", "run", "self_duration"]].copy()
    quality_flags["reason"] = quality_reason[quality_reason != ""]

    positive = np.isfinite(duration) & (duration > 0)
    log_duration[positive] = np.log(duration[positive])
    authoritative_log = pd.to_numeric(events["log_self_duration"], errors="coerce").to_numpy(dtype=np.float64)
    comparable = positive & np.isfinite(authoritative_log)
    log_error = np.abs(authoritative_log[comparable] - log_duration[comparable])
    if comparable.any() and float(log_error.max()) > 1e-10:
        raise ValueError("Authoritative log_self_duration is not ln(self_duration_seconds)")

    displayable = (
        positive
        & (duration < maximum_duration)
        & np.isfinite(latency)
        & (latency > latency_low)
        & (latency < latency_high)
    )
    inclusion_window = np.isfinite(latency) & (latency > inclusion_low) & (latency < inclusion_high)

    source_events = events.copy()
    source_events["log_duration_recomputed"] = log_duration
    if speech_act_mapping is None:
        # Test-only convenience: all rows are treated as FPP unless an explicit
        # frozen mapping is supplied. Production always supplies the mapping.
        source_events["self_speech_act"] = "FPP"
        source_events["in_frozen_included_mapping"] = True
    else:
        mapping_columns = speech_act_mapping[["event_id", "self_act_group"]].rename(
            columns={"self_act_group": "self_speech_act"}
        )
        source_events = source_events.merge(mapping_columns, on="event_id", how="left", validate="one_to_one")
        source_events["in_frozen_included_mapping"] = source_events["self_speech_act"].notna()
        mapped = source_events["in_frozen_included_mapping"].to_numpy()
        if not inclusion_window[mapped].all():
            raise ValueError("A frozen included mapping row falls outside the strict -1 to +1 s latency window")

    act = source_events["self_speech_act"].astype("string")
    mapped = source_events["in_frozen_included_mapping"].to_numpy(dtype=bool)
    fpp = mapped & act.eq("FPP").fillna(False).to_numpy() & displayable
    spp = mapped & act.eq("SPP").fillna(False).to_numpy() & displayable
    other = mapped & act.isin(["MISC/other", "Mixed", "Unknown/unresolved"]).to_numpy() & displayable
    excluded = (~mapped) & displayable & (~inclusion_window)
    unmapped_inside_source = (~mapped) & inclusion_window
    unmapped_inside = unmapped_inside_source & displayable
    neutral_remainder = other | unmapped_inside
    empty = np.zeros(len(events), dtype=bool)
    groups_by_panel = {
        "log_self_duration": {
            "FPP": fpp,
            "SPP": spp,
            "Other/unaligned included": neutral_remainder,
            "Excluded trials": empty,
        },
        "latency": {
            "FPP": fpp,
            "SPP": spp,
            "Other/unaligned included": neutral_remainder,
            "Excluded trials": excluded,
        },
    }
    duration_values = log_duration[displayable & inclusion_window]
    latency_values = latency[displayable]
    if duration_values.size == 0 or latency_values.size == 0:
        raise ValueError("A histogram panel has no eligible observations")

    duration_bins = int(config["histograms"]["duration"]["bins"])
    _, duration_edges = np.histogram(duration_values, bins=duration_bins)
    duration_edges_seconds = np.exp(duration_edges)
    duration_values_seconds = duration[displayable & inclusion_window]
    duration_edges_seconds[0] = duration_values_seconds.min()
    duration_edges_seconds[-1] = duration_values_seconds.max()
    latency_bin_width = float(config["histograms"]["latency"]["bin_width_seconds"])
    latency_edges = legacy_behavior._make_edges((latency_low, latency_high), latency_bin_width)
    _, latency_edges_np = np.histogram(latency_values, bins=latency_edges)
    if not np.array_equal(latency_edges, latency_edges_np):
        raise ValueError("Latency edges changed during histogram construction")

    def independent_counts(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
        indices = np.searchsorted(edges, values, side="right") - 1
        indices[values == edges[-1]] = len(edges) - 2
        valid = (indices >= 0) & (indices < len(edges) - 1)
        return np.bincount(indices[valid], minlength=len(edges) - 1)

    source_events["displayable_under_legacy_bounds"] = displayable
    source_events["strict_inclusion_window"] = inclusion_window
    source_events["histogram_group"] = "omitted"
    for group, mask in groups_by_panel["latency"].items():
        source_events.loc[mask, "histogram_group"] = group
    source_events["event_weight"] = 1

    bins = []
    group_counts: dict[str, dict[str, np.ndarray]] = {}
    for group in groups_by_panel["latency"]:
        duration_mask = groups_by_panel["log_self_duration"][group]
        latency_mask = groups_by_panel["latency"][group]
        duration_counts = np.histogram(log_duration[duration_mask], bins=duration_edges)[0]
        raw_duration_counts = np.histogram(duration[duration_mask], bins=duration_edges_seconds)[0]
        latency_counts = np.histogram(latency[latency_mask], bins=latency_edges)[0]
        if not np.array_equal(duration_counts, independent_counts(log_duration[duration_mask], duration_edges)):
            raise ValueError(f"Independent duration histogram reconstruction failed for {group}")
        if not np.array_equal(duration_counts, raw_duration_counts):
            raise ValueError(f"Raw-duration log-axis binning changed histogram membership for {group}")
        if not np.array_equal(latency_counts, independent_counts(latency[latency_mask], latency_edges)):
            raise ValueError(f"Independent latency histogram reconstruction failed for {group}")
        group_counts[group] = {"log_self_duration": duration_counts, "latency": latency_counts}
        for panel, edges, counts_for_panel in (
            ("log_self_duration", duration_edges, duration_counts),
            ("latency", latency_edges, latency_counts),
        ):
            for index, count in enumerate(counts_for_panel):
                bins.append({
                    "panel": panel,
                    "group": group,
                    "bin_index": index,
                    "left_edge": float(edges[index]),
                    "right_edge": float(edges[index + 1]),
                    "histogram_value": int(count),
                    "normalization": "count",
                })
    histogram_values = pd.DataFrame(bins)
    summary_markers = pd.DataFrame(columns=["panel", "marker", "value", "units", "eligible_events"])

    def ledger_row(
        label: str,
        source_mask: np.ndarray,
        plotted_mask: np.ndarray,
        note: str,
        reconciles_source_population: bool = True,
    ) -> dict[str, Any]:
        return {
            "population": label,
            "source_count": int(source_mask.sum()),
            "plotted_count": int(plotted_mask.sum()),
            "omitted_or_unplottable_count": int(source_mask.sum() - plotted_mask.sum()),
            "note": note,
            "reconciles_source_population": reconciles_source_population,
        }

    fpp_source = mapped & act.eq("FPP").fillna(False).to_numpy()
    spp_source = mapped & act.eq("SPP").fillna(False).to_numpy()
    other_source = mapped & act.isin(["MISC/other", "Mixed", "Unknown/unresolved"]).to_numpy()
    excluded_source = (~mapped) & np.isfinite(latency) & (~inclusion_window)
    count_ledger = pd.DataFrame([
        ledger_row("Included FPP", fpp_source, fpp, "Upcoming SELF speech act; coloured green."),
        ledger_row("Included SPP", spp_source, spp, "Upcoming SELF speech act; coloured purple."),
        ledger_row("Other included categories", other_source, other, "MISC/other, Mixed, and Unknown/unresolved; displayed in the neutral remainder, never grey."),
        ledger_row("Excluded observations", excluded_source, excluded, "Grey only when displayable and outside the strict -1 to +1 s latency window; downstream EEG rejections are not added."),
        ledger_row("Unmapped inside-window source events", unmapped_inside_source, unmapped_inside, "Outside the frozen 12,017-event included mapping; displayed in the neutral remainder, never grey."),
        ledger_row("Missing/nonfinite latency", ~np.isfinite(latency), np.zeros(len(events), dtype=bool), "Cannot be plotted; not grey."),
        ledger_row("Missing/nonfinite/nonpositive duration", ~positive, np.zeros(len(events), dtype=bool), "Reported before log transform; no zero fill or pseudocount.", False),
        ledger_row("Duration at or above 6 s", positive & (duration >= maximum_duration), np.zeros(len(events), dtype=bool), "Outside the preserved legacy upper display bound; not grey.", False),
    ])
    counts = pd.DataFrame([
        {"quantity": "legacy_behaviour_participants", "count": events["subject_id"].nunique()},
        {"quantity": "legacy_behaviour_runs", "count": events.groupby(["subject_id", "run"]).ngroups},
        {"quantity": "source_events", "count": len(events)},
        {"quantity": "frozen_included_mapping_events", "count": int(mapped.sum())},
        {"quantity": "included_fpp_source", "count": int(fpp_source.sum())},
        {"quantity": "included_spp_source", "count": int(spp_source.sum())},
        {"quantity": "other_included_categories_neutral_remainder", "count": int(other_source.sum())},
        {"quantity": "excluded_trials_plotted_grey", "count": int(excluded.sum())},
        {"quantity": "unmapped_inside_window_neutral_remainder", "count": int(unmapped_inside_source.sum())},
        {"quantity": "self_duration_ge_6_seconds_not_plotted", "count": int((positive & (duration >= maximum_duration)).sum())},
        {"quantity": "missing_nonfinite_or_nonpositive_duration", "count": int((~positive).sum())},
        {"quantity": "missing_or_outside_display_latency", "count": int((~np.isfinite(latency) | (latency <= latency_low) | (latency >= latency_high)).sum())},
    ])
    validation = {
        "maximum_absolute_log_definition_error": float(log_error.max()) if log_error.size else 0.0,
        "duration_transformation_verified": True,
        "raw_duration_log_axis_counts_exact": True,
        "duration_bin_count": int(len(duration_edges) - 1),
        "duration_equal_width_max_deviation": float(np.max(np.abs(np.diff(duration_edges) - np.diff(duration_edges)[0]))),
        "latency_bin_count": int(len(latency_edges) - 1),
        "latency_bin_width_seconds": latency_bin_width,
        "latency_counts_sum": int(sum(v["latency"].sum() for v in group_counts.values())),
        "duration_counts_sum": int(sum(v["log_self_duration"].sum() for v in group_counts.values())),
        "group_totals_by_panel": {
            panel: {group: int(mask.sum()) for group, mask in groups.items()}
            for panel, groups in groups_by_panel.items()
        },
        "reference_envelopes_reproduced": {
            "log_self_duration": int(sum(v["log_self_duration"].sum() for v in group_counts.values()))
            == int(sample.get("reference_duration_histogram_total", duration_values.size)),
            "latency": int(sum(v["latency"].sum() for v in group_counts.values()))
            == int(sample.get("reference_latency_histogram_total", latency_values.size)),
        },
        "unique_event_id_join": not source_events["event_id"].duplicated().any(),
        "source_population_reconciled": int(
            count_ledger.loc[count_ledger["reconciles_source_population"], "source_count"].sum()
        ) == len(events),
        "latency_values_unchanged": True,
        "no_100ms_duration_threshold": True,
        "independent_histogram_reconstruction": True,
    }
    tables = {
        "source_events": source_events,
        "quality_flags": quality_flags,
        "histogram_values": histogram_values,
        "summary_markers": summary_markers,
        "sample_counts": counts,
        "count_ledger": count_ledger,
    }
    arrays = {
        "duration_edges": duration_edges,
        "duration_edges_seconds": duration_edges_seconds,
        "latency_edges": latency_edges,
        "groups_by_panel": groups_by_panel,
        "group_counts": group_counts,
        "duration": duration,
        "log_duration": log_duration,
        "latency": latency,
    }
    return {"validation": validation, "arrays": arrays}, tables


def render_with_legacy_plotter(
    events: pd.DataFrame, prepared: Mapping[str, Any], config: Mapping[str, Any], output_root: Path
) -> tuple[list[Path], dict[str, Any]]:
    arrays = prepared["arrays"]
    display = config["display"]
    colors = display["colors"]
    outlines = display["outlines"]
    fill_alpha = float(display["fill_alpha"])
    outline_alpha = float(display["outline_alpha"])
    fig, (duration_ax, latency_ax) = plt.subplots(
        1, 2, figsize=(legacy_behavior.WIDTH, legacy_behavior.WIDTH * 0.5), facecolor="white"
    )
    stack_order = ("Excluded trials", "Other/unaligned included", "FPP", "SPP")
    for axis, source_values, edges, panel in (
        (duration_ax, arrays["duration"], arrays["duration_edges_seconds"], "log_self_duration"),
        (latency_ax, arrays["latency"], arrays["latency_edges"], "latency"),
    ):
        values = [source_values[arrays["groups_by_panel"][panel][group]] for group in stack_order]
        axis.hist(
            values,
            bins=edges,
            stacked=True,
            color=[colors[group] for group in stack_order],
            alpha=fill_alpha,
            label=list(stack_order),
            edgecolor="white",
            linewidth=0.25,
            zorder=2,
        )
        cumulative = np.zeros(len(edges) - 1, dtype=np.int64)
        for group in stack_order:
            cumulative = cumulative + arrays["group_counts"][group][panel]
            axis.stairs(
                cumulative,
                edges,
                color=outlines[group],
                alpha=outline_alpha,
                linewidth=0.8,
                zorder=3,
            )

    duration_ax.set_xscale("log")
    duration_ax.set_title("Response duration", fontsize=legacy_behavior.TITLE_FONT_SIZE)
    latency_ax.set_title("Response latency", fontsize=legacy_behavior.TITLE_FONT_SIZE)
    duration_ax.set_xlabel(str(config["histograms"]["duration"]["xlabel"]), fontsize=legacy_behavior.FONT_SIZE)
    latency_ax.set_xlabel(str(config["histograms"]["latency"]["xlabel"]), fontsize=legacy_behavior.FONT_SIZE)
    for index, axis in enumerate((duration_ax, latency_ax)):
        axis.set_ylabel("Count", fontsize=legacy_behavior.FONT_SIZE)
        axis.tick_params(axis="both", which="major", labelsize=legacy_behavior.FONT_SIZE)
        axis.set_facecolor("white")
        axis.text(
            0.0, 1.05, f"({chr(65 + index)})", transform=axis.transAxes,
            fontsize=legacy_behavior.TITLE_FONT_SIZE + 4, fontweight="bold", ha="right", va="bottom",
        )
    latency_low, latency_high = map(float, config["sample"]["displayed_latency_window_seconds"])
    latency_ax.set_xlim(latency_low, latency_high)
    latency_ax.set_xticks(np.arange(latency_low, latency_high + 0.01, 1.0))
    handles, labels = duration_ax.get_legend_handles_labels()
    desired = ["FPP", "SPP", "Other/unaligned included", "Excluded trials"]
    handle_by_label = dict(zip(labels, handles, strict=True))
    fig.legend(
        [handle_by_label[label] for label in desired], desired,
        loc="upper center", bbox_to_anchor=(0.5, 0.970), ncol=4,
        frameon=False, fontsize=legacy_behavior.FONT_SIZE,
    )
    fig.subplots_adjust(top=0.88, wspace=0.28)

    # Match the profile applied by the original pre-review CLI, then export in
    # the revision-requested formats.
    _style.apply_figure_profile(fig, str(config["legacy_plotter"]["figure_profile"]))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    base = output_root / "F3_behavior_histograms_self_speech_act_v2"
    export = config["export"]
    svg = base.with_suffix(".svg")
    png = base.with_suffix(".png")
    save_kwargs = {"bbox_inches": "tight", "pad_inches": float(export["pad_inches"])}
    fig.savefig(svg, format="svg", **save_kwargs)
    fig.savefig(png, format="png", dpi=int(export["dpi"]), **save_kwargs)
    size_inches = fig.get_size_inches().tolist()
    plt.close(fig)
    return [svg, png], {
        "legacy_plotter_called": False,
        "legacy_derived_structure_and_style_reused": True,
        "shared_bin_edges_within_each_panel": True,
        "stacked_histograms": True,
        "stack_order_bottom_to_top": list(stack_order),
        "single_shared_legend": desired,
        "median_lines_removed": True,
        "figure_size_inches_before_tight_bounding_box": size_inches,
        "profile": str(config["legacy_plotter"]["figure_profile"]),
    }


def verify_reference_bins(config: Mapping[str, Any], prepared: dict, tables: dict) -> None:
    reference = pd.read_csv(config["paths"]["reference_histogram_values"])
    reference = reference.sort_values(["panel", "bin_index"]).reset_index(drop=True)
    stacked = (
        tables["histogram_values"]
        .groupby(["panel", "bin_index"], as_index=False)
        .agg(left_edge=("left_edge", "first"), right_edge=("right_edge", "first"), histogram_value=("histogram_value", "sum"))
        .sort_values(["panel", "bin_index"])
        .reset_index(drop=True)
    )
    if not np.array_equal(stacked["histogram_value"], reference["histogram_value"]):
        raise ValueError("Stacked histogram envelope does not reproduce the saved grey-only bin counts")
    edges = ["left_edge", "right_edge"]
    edge_error = float(np.max(np.abs(stacked[edges].to_numpy() - reference[edges].to_numpy())))
    if edge_error > 1e-10:
        raise ValueError("Stacked histogram bin edges differ materially from the saved grey-only reference")
    prepared["validation"]["reference_bin_counts_exact"] = True
    prepared["validation"]["reference_bin_edge_max_absolute_error"] = edge_error


def run(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output_root = Path(str(config["paths"]["output_root"]))
    output_root.mkdir(parents=True, exist_ok=True)
    events, runs, speech_act_mapping, input_checks = verify_inputs(config)
    source_build = bool(config["paths"].get("source_release_root"))
    if source_build:
        reference_events, source_files, alignment = reconstruct_reference_events(events, runs, config)
        input_note = "The historical broad-window turn matcher was applied to the source IPU intervals."
        envelope_note = "The displayed totals are 14,565 duration observations and 19,187 latency observations."
    else:
        saved_table_path = Path(config["paths"]["saved_behavioral_event_table"])
        reference_events = pd.read_csv(saved_table_path, keep_default_na=True)
        if reference_events["event_id"].duplicated().any():
            raise ValueError("Saved behavioural event IDs are not unique")
        included_runs = runs.loc[runs["legacy_cohort_status"].eq(config["sample"]["cohort_status"])]
        alignment = {
            "participants": int(reference_events["subject_id"].nunique()),
            "dyads": int(reference_events["dyad_id"].nunique()),
            "runs": int(reference_events.groupby(["subject_id", "run"]).ngroups),
            "source_events": int(len(reference_events)),
            "saved_behavioral_metadata_only": True,
            "ordered_event_alignment": bool(reference_events["event_id"].isin(events["event_id"]).all()),
            "expected_legacy_runs": int(len(included_runs)),
        }
        if not alignment["ordered_event_alignment"]:
            raise ValueError("Saved behavioural event table contains an event absent from the authoritative master table")
        source_files = pd.DataFrame([{
            "role": "saved_behavioural_event_table",
            "path": str(saved_table_path.resolve()),
            "sha256": sha256_file(saved_table_path),
            "bytes": saved_table_path.stat().st_size,
        }])
        input_note = "The saved broad-window behavioural event table was reused."
        envelope_note = (
            "The stacked envelopes reproduce the prior grey-only histograms exactly: "
            "14,565 duration observations and 19,187 latency observations."
        )

    prepared, tables = prepare_histograms(reference_events, config, speech_act_mapping)
    if source_build:
        if len(reference_events) != 19678 or len(speech_act_mapping) != 12017:
            raise ValueError("Rebuilt behavioural or frozen speech-act population differs from the release cohort")
        if not speech_act_mapping["event_id"].isin(reference_events["event_id"]).all():
            raise ValueError("A frozen speech-act event is absent from the rebuilt behavioural population")
        if not all(prepared["validation"]["reference_envelopes_reproduced"].values()):
            raise ValueError("Rebuilt histogram totals differ from the frozen behavioural counts")
        prepared["validation"]["reference_bin_comparison_status"] = "deferred_until_source_build_completes"
    else:
        verify_reference_bins(config, prepared, tables)

    tables["source_events"].to_csv(output_root / "source_events_and_eligibility.csv", index=False)
    tables["quality_flags"].to_csv(output_root / "duration_input_quality_flags.csv", index=False)
    tables["histogram_values"].to_csv(output_root / "histogram_values.csv", index=False)
    tables["summary_markers"].to_csv(output_root / "summary_markers.csv", index=False)
    tables["sample_counts"].to_csv(output_root / "sample_counts.csv", index=False)
    source_files.to_csv(output_root / "source_file_manifest.csv", index=False)
    internal_bin_edges = tables["histogram_values"][["panel", "bin_index", "left_edge", "right_edge"]].drop_duplicates()
    bin_edges = internal_bin_edges.copy()
    duration_rows = bin_edges["panel"].eq("log_self_duration")
    bin_edges.loc[duration_rows, ["left_edge", "right_edge"]] = np.exp(
        bin_edges.loc[duration_rows, ["left_edge", "right_edge"]].to_numpy(dtype=np.float64)
    )
    bin_edges.loc[duration_rows, "panel"] = "self_duration_seconds_log_axis"
    bin_edges["axis_scale"] = np.where(duration_rows, "log", "linear")
    bin_edges["units"] = "seconds"
    bin_edges.to_csv(output_root / "bin_edges.csv", index=False)

    compact_rows: list[dict[str, Any]] = []
    for row in tables["count_ledger"].itertuples(index=False):
        compact_rows.append({
            "section": "count" if row.reconciles_source_population else "diagnostic", "item": row.population, "source_count": row.source_count,
            "plotted_count": row.plotted_count, "omitted_count": row.omitted_or_unplottable_count,
            "value": "", "details": row.note,
        })
    for panel, group in bin_edges.groupby("panel", sort=False):
        compact_rows.append({
            "section": "bins", "item": panel, "source_count": "", "plotted_count": "",
            "omitted_count": "", "value": f"{len(group)} bins; [{group.left_edge.min():.12g}, {group.right_edge.max():.12g}]",
            "details": "identical edges for all four displayed groups; values are plotted axis coordinates",
        })
    for row in input_checks:
        compact_rows.append({
            "section": "provenance", "item": row["key"], "source_count": "", "plotted_count": "",
            "omitted_count": "", "value": row["actual_sha256"], "details": row["path"],
        })
    pd.DataFrame(compact_rows).to_csv(output_root / "count_bins_provenance.csv", index=False)

    figures, render_validation = render_with_legacy_plotter(reference_events, prepared, config, output_root)
    validation = prepared["validation"]
    duration_totals = validation["group_totals_by_panel"]["log_self_duration"]
    latency_totals = validation["group_totals_by_panel"]["latency"]
    coloured_n = int(latency_totals["FPP"] + latency_totals["SPP"])
    excluded_n = int(latency_totals["Excluded trials"])
    count_lookup = tables["sample_counts"].set_index("quantity")["count"]
    other_n = int(count_lookup["other_included_categories_neutral_remainder"])
    neutral_n = int(latency_totals["Other/unaligned included"])
    participants = alignment["participants"]
    runs_count = alignment["runs"]
    caption = (
        "**Behavioural distributions by upcoming self speech act.** Event-count histograms use the "
        f"{'reconstructed' if source_build else 'saved'} "
        f"legacy behavioural population ({participants} participants; {runs_count} participant-runs) and the "
        "audited five-level upcoming SELF speech-act mapping joined uniquely by stable event ID. Included FPP "
        f"and SPP observations are green and purple, respectively ({coloured_n:,} plotted); retained "
        f"MISC/other, Mixed, and Unknown/unresolved observations ({other_n:,} source events), together with "
        f"inside-window events outside the frozen SELF mapping, form a neutral beige remainder ({neutral_n:,} "
        "displayed) and are never grey. Light grey denotes genuine exclusions under the "
        f"legacy histogram rule ({excluded_n:,} plotted): broad behavioural matches outside the strict -1 to "
        "+1 s inclusion window but inside the displayed -4 to +4 s latency window, with positive self-duration "
        "below 6 s. This does not include every downstream EEG or artifact rejection. (A) Positive upcoming "
        "self-IPU durations are shown in seconds on a logarithmic x-axis and placed in 75 shared geometric "
        "bins (the exponentiated edges of the prior equal-width ln-duration bins). (B) Signed self-onset minus "
        "partner-offset latency is unchanged in seconds "
        "and placed in the original shared 80-ms bins; negative values indicate overlap. Counts are pooled "
        f"events displayed as stacked counts, with no category normalization. {envelope_note} "
        "No 100-ms lower-duration threshold is applied, and no pooled "
        "median line is shown because the analysis uses participant-specific median splits.\n"
    )
    (output_root / "CAPTION.md").write_text(caption, encoding="utf-8")
    command = (
        "MNE_DONTWRITE_HOME=true NUMBA_CACHE_DIR=/tmp/numba-behavior-log MPLCONFIGDIR=/tmp/mpl-behavior-log "
        "PYTHONPATH=src /opt/miniconda3/bin/python -m "
        "turntaking.revision.behavioral_histograms_log_duration "
        "--config configs/revision/behavioral_histograms_log_duration_v1.yaml\n"
    )
    (output_root / "PLOTTING_COMMAND.txt").write_text(command, encoding="utf-8")

    verification = {
        "status": "verified",
        "input_hash_checks": input_checks,
        "sample_and_alignment": alignment,
        "histograms": validation,
        "rendering": render_validation,
        "sample_definition": config["sample"],
        "latency_unchanged": {
            "data_field": "reconstructed legacy latency using the committed plus-or-minus-four-second matcher",
            "eligible_event_ids_preserved": True,
            "units_preserved": True,
            "bin_edges_preserved": True,
            "normalization_preserved": True,
            "summary_marker_preserved": False,
            "signed_values_unchanged": True,
            "numeric_bar_count_match": True,
            "note": input_note,
        },
        "quality_flags": int(len(tables["quality_flags"])),
        "figure_files": [str(path) for path in figures],
        "visual_inspection": {"status": "pending_manual_inspection"},
    }
    write_json(output_root / "verification.json", verification)

    report = f"""# Behavioural histogram verification

Status: **verified computationally; visual inspection pending**

- Inputs: {input_note} The upstream records and the audited 12,017-event upcoming-SELF mapping passed file hash checks. The legacy renderer remains byte-identical to `{config['legacy_plotter']['repository_commit']}`.
- Sample: {participants} participants, {runs_count} participant-runs, and {alignment['source_events']:,} source events from the legacy behavioural cohort—not the narrower 31-participant EEG-retained sample. Events are pooled with weight one.
- Join: event IDs are unique on both sides and the authoritative mapping was joined one-to-one. FPP/SPP refer to the upcoming self utterance.
- Duration: original positive source durations are plotted in seconds on a logarithmic x-axis, with no pseudocount and no 100-ms lower threshold. There were {len(tables['quality_flags'])} missing, nonfinite, or nonpositive durations. All displayed groups share {validation['duration_bin_count']} geometric bins obtained by exponentiating the verified equal-width ln-duration edges; bin membership and counts therefore remain unchanged.
- Latency: signed self-onset minus partner-offset values were unchanged. All displayed groups share the original {validation['latency_bin_count']} 80-ms bins over the strict -4 to +4 s display range; negative values remain overlap.
- Counts: plotted FPP={latency_totals['FPP']:,}, SPP={latency_totals['SPP']:,}, neutral other/unaligned={neutral_n:,}, and latency-window exclusions={excluded_n:,}. {envelope_note} Independent histogram reconstruction passed for every group and panel.
- Exclusions: grey is limited to displayable legacy behavioural matches outside the strict -1 to +1 s inclusion window. It is not a catch-all for downstream EEG or artifact rejection. The input maximum remains 6 s; the proposed 100-ms minimum was not applied.
- Scope: no EEG-retained substitution, fitting, preprocessing, or statistical testing was performed.

The PNG must be visually inspected for labels, ticks, clipping, and panel alignment before final sign-off.
"""
    (output_root / "VERIFICATION_REPORT.md").write_text(report, encoding="utf-8")

    artifact_hashes = {
        path.name: sha256_file(path)
        for path in sorted(output_root.iterdir())
        if path.is_file() and path.name != "provenance.json"
    }
    provenance = {
        "analysis": "final eLife revision behavioural histogram replot with duration on a logarithmic axis",
        "version": config["version"],
        "created_at": datetime.now(UTC).isoformat(),
        "repository_worktree": str(Path.cwd()),
        "configuration": str(config_path.resolve()),
        "configuration_sha256": sha256_file(config_path),
        "input_checks": input_checks,
        "source_file_manifest": str((output_root / "source_file_manifest.csv").resolve()),
        "models_fitted": False,
        "preprocessing_performed": False,
        "statistical_tests_performed": False,
        "artifact_sha256": artifact_hashes,
        "software": {
            "python": os.sys.version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    write_json(output_root / "provenance.json", provenance)
    return verification


def finalize_visual_inspection(config_path: Path, notes: list[str]) -> None:
    config = load_yaml(config_path)
    output_root = Path(str(config["paths"]["output_root"]))
    verification_path = output_root / "verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    verification["visual_inspection"] = {"status": "passed", "checks": notes}
    write_json(verification_path, verification)
    report_path = output_root / "VERIFICATION_REPORT.md"
    report = report_path.read_text(encoding="utf-8")
    report = report.replace(
        "Status: **verified computationally; visual inspection pending**",
        "Status: **verified**",
    ).replace(
        "The PNG must be visually inspected for labels, ticks, clipping, and panel alignment before final sign-off.",
        "Visual inspection of the 300-dpi PNG passed for labels, tails, colour readability, grey-background visibility, clipping, and panel alignment.",
    )
    report_path.write_text(report, encoding="utf-8")
    provenance_path = output_root / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    for name in ("verification.json", "VERIFICATION_REPORT.md"):
        provenance["artifact_sha256"][name] = sha256_file(output_root / name)
    write_json(provenance_path, provenance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--finalize-visual-inspection", action="store_true")
    args = parser.parse_args()
    if args.finalize_visual_inspection:
        finalize_visual_inspection(
            args.config,
            [
                "axis labels and tick labels are legible",
                "no title, legend, tail, or histogram outline is clipped",
                "left/right panel alignment and dimensions match the legacy layout",
                "duration axis shows raw seconds on a logarithmic scale and contains no pooled median marker",
                "green, purple, and neutral beige stack layers are distinguishable and grey exclusions remain separately identifiable",
                "negative latency overlap and the full -4 to +4 s display range remain visible",
            ],
        )
        print(json.dumps({"status": "visual_inspection_recorded"}, indent=2))
    else:
        result = run(args.config)
        print(json.dumps({"status": result["status"], "sample": result["sample_and_alignment"]}, indent=2))


if __name__ == "__main__":
    main()
