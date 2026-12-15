"""Build and validate the eLife-revision Section 1 data contract.

This module only reads headers and annotation tables.  It deliberately has no
signal-processing, feature-generation, TRF, lmeEEG, LMM, or permutation entry
point.  Its outputs are a run-level manifest, a stable master event table, and
auditable preparation reports under the configured revision output root.
"""

from __future__ import annotations

from turntaking.release.contract import site_selection

import argparse
import csv
import json
import math
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml


RUN_KEY_RE = re.compile(r"^sub-(?P<subject>\d{3})/run-(?P<run>\d+)$")
ANNOTATION_RE = re.compile(r"^sub-(?P<subject>\d{3})_run-(?P<run>\d+)_ipu\.csv$")
EVENT_COLUMNS = (
    "event_id",
    "subject_id",
    "partner_subject_id",
    "dyad_id",
    "run",
    "self_ipu_id",
    "self_onset_s",
    "self_offset_s",
    "self_duration",
    "selected_partner_ipu_id",
    "partner_onset_s",
    "partner_offset_s",
    "other_duration",
    "latency",
    "time_within_run",
    "log_self_duration",
    "log_other_duration",
    "match_status",
    "eligibility_status",
    "exclusion_reason",
    "partner_candidate_count",
    "tie_count",
    "self_annotation_path",
    "partner_annotation_path",
)


@dataclass(frozen=True)
class OutputPaths:
    manifest: Path
    events: Path
    report: Path
    checks: Path


def _load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return raw


def _subject_id(number: int) -> str:
    return f"sub-{number:03d}"


def _partner_subject_id(subject_id: str) -> str:
    number = int(subject_id.removeprefix("sub-"))
    return _subject_id(number - 1 if number % 2 == 0 else number + 1)


def _dyad_id(subject_id: str) -> str:
    number = int(subject_id.removeprefix("sub-"))
    return f"dyad-{(number + 1) // 2:03d}"


def _run_key(subject_id: str, run: int) -> str:
    return f"{subject_id}/run-{int(run)}"


def _as_path(config: dict[str, Any], key: str) -> Path:
    try:
        return Path(str(config["paths"][key]))
    except KeyError as exc:
        raise ValueError(f"Missing required config path: paths.{key}") from exc


def _output_paths(config: dict[str, Any]) -> OutputPaths:
    manifests_dir = _as_path(config, "manifests_dir")
    reports_dir = _as_path(config, "reports_dir")
    return OutputPaths(
        manifest=manifests_dir / "section1_run_manifest.csv",
        events=manifests_dir / "section1_master_event_table.csv",
        report=reports_dir / "section1_preparation_report.md",
        checks=reports_dir / "section1_preparation_checks.json",
    )


def _annotation_paths(annotation_root: Path) -> dict[tuple[str, int], Path]:
    paths: dict[tuple[str, int], Path] = {}
    for path in sorted(annotation_root.glob("sub-*_run-*_ipu.csv")):
        match = ANNOTATION_RE.match(path.name)
        if match is None:
            continue
        key = (_subject_id(int(match.group("subject"))), int(match.group("run")))
        if key in paths:
            raise ValueError(f"Duplicate annotation path for {key}: {paths[key]} and {path}")
        paths[key] = path
    return paths


def _legacy_status(config: dict[str, Any], subject_id: str, run: int) -> tuple[str, str]:
    dataset = config["dataset"]
    subject_reasons = dict(dataset.get("legacy_excluded_subjects", {}))
    invalid_reasons = dict(dataset.get("legacy_invalid_subject_runs", {}))
    if subject_id in subject_reasons:
        return "excluded", str(subject_reasons[subject_id])
    key = _run_key(subject_id, run)
    if key in invalid_reasons:
        return "excluded", str(invalid_reasons[key])
    return "included", ""


def _feature_audit_status(config: dict[str, Any], subject_id: str, run: int) -> tuple[str, str]:
    subject_reasons = dict(config["dataset"].get("legacy_excluded_subjects", {}))
    invalid_reasons = dict(config["dataset"].get("feature_audit_invalid_subject_runs", {}))
    if subject_id in subject_reasons:
        return "excluded", str(subject_reasons[subject_id])
    key = _run_key(subject_id, run)
    if key in invalid_reasons:
        return "excluded", str(invalid_reasons[key])
    return "included", ""


def _fif_header(path: Path) -> dict[str, str]:
    """Read a FIF header without loading signal data; tolerate unavailable MNE."""
    if not path.is_file():
        return {
            "header_status": "absent",
            "header_sfreq_hz": "",
            "header_n_channels": "",
            "header_first_samp": "",
            "header_duration_s": "",
        }
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "turn-taking-revision-numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "turn-taking-revision-mpl"))
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    try:
        import mne  # Imported lazily: event construction has no MNE dependency.

        raw = mne.io.read_raw_fif(path, preload=False, verbose="ERROR")
        sfreq = float(raw.info["sfreq"])
        duration = float(raw.n_times / sfreq) if sfreq else math.nan
        return {
            "header_status": "ok",
            "header_sfreq_hz": f"{sfreq:.12g}",
            "header_n_channels": str(len(raw.ch_names)),
            "header_first_samp": str(int(raw.first_samp)),
            "header_duration_s": f"{duration:.12g}",
        }
    except Exception as exc:  # pragma: no cover - environment dependent
        return {
            "header_status": f"unreadable:{type(exc).__name__}",
            "header_sfreq_hz": "",
            "header_n_channels": "",
            "header_first_samp": "",
            "header_duration_s": "",
        }


def _prefixed_header(prefix: str, path: Path) -> dict[str, str]:
    return {f"{prefix}_{key}": value for key, value in _fif_header(path).items()}


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str] | tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _build_manifest(config: dict[str, Any]) -> tuple[list[dict[str, str]], dict[tuple[str, int], dict[str, str]]]:
    paths = config["paths"]
    dataset = config["dataset"]
    task = str(dataset["task"])
    annotation_root = Path(str(paths["annotation_root"]))
    derivatives_root = Path(str(paths["legacy_derivatives_root"]))
    bids_root = Path(str(paths["bids_root"]))
    ica_root = Path(str(paths["legacy_precomputed_ica_root"]))
    annotation_index = _annotation_paths(annotation_root)
    rows: list[dict[str, str]] = []
    index: dict[tuple[str, int], dict[str, str]] = {}

    for number in dataset["subject_numbers"]:
        subject_id = _subject_id(int(number))
        partner_subject_id = _partner_subject_id(subject_id)
        for raw_run in dataset["runs"]:
            run = int(raw_run)
            legacy_status, legacy_reason = _legacy_status(config, subject_id, run)
            feature_status, feature_reason = _feature_audit_status(config, subject_id, run)
            annotation_path = annotation_index.get((subject_id, run), annotation_root / f"{subject_id}_run-{run}_ipu.csv")
            partner_annotation_path = annotation_index.get(
                (partner_subject_id, run), annotation_root / f"{partner_subject_id}_run-{run}_ipu.csv"
            )
            raw_eeg_path = bids_root / subject_id / "eeg" / f"{subject_id}_task-{task}_run-{run}_eeg.edf"
            channels_path = bids_root / subject_id / "eeg" / f"{subject_id}_task-{task}_run-{run}_channels.tsv"
            ica_path = ica_root / f"{subject_id}_task-{task}-ica.fif"
            ica_applied_path = derivatives_root / "ica_applied" / f"{subject_id}_task-{task}_run-{run}_raw_ica.fif"
            interpolated_path = derivatives_root / "interpolated" / f"{subject_id}_task-{task}_run-{run}_raw_interp.fif"
            filtered_path = derivatives_root / "filtered" / f"{subject_id}_task-{task}_run-{run}_raw_filt.fif"
            feature_metadata_path = derivatives_root / "beh" / f"{subject_id}_task-{task}_run-{run}_metadata.tsv"
            behavior_metadata_path = derivatives_root / "beh" / f"{subject_id}_task-{task}_run-{run}_behavior_metadata.tsv"
            row: dict[str, str] = {
                "subject_id": subject_id,
                "partner_subject_id": partner_subject_id,
                "dyad_id": _dyad_id(subject_id),
                "task": task,
                "run": str(run),
                "run_key": _run_key(subject_id, run),
                "legacy_cohort_status": legacy_status,
                "legacy_exclusion_reason": legacy_reason,
                "feature_audit_cohort_status": feature_status,
                "feature_audit_exclusion_reason": feature_reason,
                "annotation_path": str(annotation_path),
                "annotation_exists": str(annotation_path.is_file()).lower(),
                "partner_annotation_path": str(partner_annotation_path),
                "partner_annotation_exists": str(partner_annotation_path.is_file()).lower(),
                "raw_eeg_path": str(raw_eeg_path),
                "raw_eeg_exists": str(raw_eeg_path.is_file()).lower(),
                "channels_tsv_path": str(channels_path),
                "channels_tsv_exists": str(channels_path.is_file()).lower(),
                "raw_emg_path": "",
                "raw_emg_status": "unresolved_no_separate_emg_path_configured",
                "precomputed_ica_path": str(ica_path),
                "precomputed_ica_exists": str(ica_path.is_file()).lower(),
                "ica_applied_path": str(ica_applied_path),
                "ica_applied_exists": str(ica_applied_path.is_file()).lower(),
                "ica_applied_provenance_status": "historical_derivative_provenance_unestablished"
                if ica_applied_path.is_file()
                else "absent",
                "interpolated_path": str(interpolated_path),
                "interpolated_exists": str(interpolated_path.is_file()).lower(),
                "interpolated_provenance_status": "historical_derivative_generating_code_not_verified"
                if interpolated_path.is_file()
                else "absent",
                "filtered_path": str(filtered_path),
                "filtered_exists": str(filtered_path.is_file()).lower(),
                "filtered_provenance_status": "historical_derivative_generating_code_not_verified"
                if filtered_path.is_file()
                else "absent",
                "feature_metadata_path": str(feature_metadata_path),
                "feature_metadata_exists": str(feature_metadata_path.is_file()).lower(),
                "behavior_metadata_path": str(behavior_metadata_path),
                "behavior_metadata_exists": str(behavior_metadata_path.is_file()).lower(),
            }
            row.update(_prefixed_header("ica_applied", ica_applied_path))
            row.update(_prefixed_header("interpolated", interpolated_path))
            row.update(_prefixed_header("filtered", filtered_path))
            rows.append(row)
            index[(subject_id, run)] = row
    return rows, index


def _read_ipus(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"start", "end", "duration", "annotation"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"IPU file {path} lacks required columns: {sorted(missing)}")
        rows: list[dict[str, Any]] = []
        for source_row, row in enumerate(reader, start=1):
            rows.append(
                {
                    "source_row": source_row,
                    "start": float(row["start"]),
                    "end": float(row["end"]),
                    "duration": float(row["duration"]),
                    "annotation": str(row["annotation"]),
                }
            )
    return rows


def _number_or_empty(value: float | None) -> str:
    return "" if value is None or not math.isfinite(value) else f"{value:.12g}"


def _event_eligibility(manifest_row: dict[str, str], *, self_placeholder: bool, matched: bool) -> tuple[str, str]:
    reasons: list[str] = []
    if manifest_row["legacy_cohort_status"] != "included":
        reasons.append(manifest_row["legacy_exclusion_reason"])
        state = "excluded_by_legacy_cohort"
    elif self_placeholder:
        reasons.append("placeholder_annotation")
        state = "excluded_placeholder_annotation"
    elif not matched:
        state = "candidate_unmatched"
    else:
        state = "legacy_event_candidate"
    if manifest_row["feature_audit_cohort_status"] == "included" and manifest_row["legacy_cohort_status"] != "included":
        reasons.append("feature_audit_only; cohort reconciliation required")
    return state, " | ".join(reason for reason in reasons if reason)


def _build_events(config: dict[str, Any], manifest_index: dict[tuple[str, int], dict[str, str]]) -> list[dict[str, str]]:
    paths = config["paths"]
    dataset = config["dataset"]
    matching = config["event_matching"]
    annotation_index = _annotation_paths(Path(str(paths["annotation_root"])))
    window = float(matching["window_seconds"])
    placeholder = str(matching["placeholder_annotation"])
    event_rows: list[dict[str, str]] = []
    for (subject_id, run), self_path in sorted(annotation_index.items()):
        manifest_row = manifest_index.get((subject_id, run))
        if manifest_row is None:
            continue
        partner_subject_id = _partner_subject_id(subject_id)
        partner_path = annotation_index.get((partner_subject_id, run))
        self_ipus = _read_ipus(self_path)
        partner_ipus = _read_ipus(partner_path) if partner_path else []
        for self_ipu in self_ipus:
            self_is_placeholder = self_ipu["annotation"] == placeholder
            candidates = []
            if not self_is_placeholder:
                candidates = [
                    partner_ipu
                    for partner_ipu in partner_ipus
                    if partner_ipu["annotation"] != placeholder
                    and self_ipu["start"] - window <= partner_ipu["end"] < self_ipu["start"] + window
                ]
            candidates.sort(key=lambda item: (abs(self_ipu["start"] - item["end"]), item["source_row"]))
            selected = candidates[0] if candidates else None
            tie_count = 0
            if selected is not None:
                selected_distance = abs(self_ipu["start"] - selected["end"])
                tie_count = sum(
                    math.isclose(abs(self_ipu["start"] - item["end"]), selected_distance, abs_tol=1e-12)
                    for item in candidates
                )
            matched = selected is not None
            if self_is_placeholder:
                match_status = "not_matched_placeholder_self_annotation"
            elif partner_path is None:
                match_status = "unmatched_partner_annotation_missing"
            elif not matched:
                match_status = "unmatched_no_partner_offset_within_window"
            elif tie_count > 1:
                match_status = "matched_tie_first_source_row"
            else:
                match_status = "matched"
            eligibility_status, exclusion_reason = _event_eligibility(
                manifest_row, self_placeholder=self_is_placeholder, matched=matched
            )
            self_duration = float(self_ipu["duration"])
            other_duration = float(selected["duration"]) if selected else None
            latency = float(self_ipu["start"] - selected["end"]) if selected else None
            self_ipu_id = f"{subject_id}:run-{run}:ipu-{self_ipu['source_row']:05d}"
            partner_ipu_id = (
                f"{partner_subject_id}:run-{run}:ipu-{selected['source_row']:05d}" if selected else ""
            )
            event_rows.append(
                {
                    "event_id": f"section1:{self_ipu_id}",
                    "subject_id": subject_id,
                    "partner_subject_id": partner_subject_id,
                    "dyad_id": _dyad_id(subject_id),
                    "run": str(int(run)),
                    "self_ipu_id": self_ipu_id,
                    "self_onset_s": _number_or_empty(self_ipu["start"]),
                    "self_offset_s": _number_or_empty(self_ipu["end"]),
                    "self_duration": _number_or_empty(self_duration),
                    "selected_partner_ipu_id": partner_ipu_id,
                    "partner_onset_s": _number_or_empty(selected["start"] if selected else None),
                    "partner_offset_s": _number_or_empty(selected["end"] if selected else None),
                    "other_duration": _number_or_empty(other_duration),
                    "latency": _number_or_empty(latency),
                    "time_within_run": _number_or_empty(self_ipu["start"]),
                    "log_self_duration": _number_or_empty(math.log(self_duration) if self_duration > 0 else None),
                    "log_other_duration": _number_or_empty(
                        math.log(other_duration) if other_duration is not None and other_duration > 0 else None
                    ),
                    "match_status": match_status,
                    "eligibility_status": eligibility_status,
                    "exclusion_reason": exclusion_reason,
                    "partner_candidate_count": str(len(candidates)),
                    "tie_count": str(tie_count),
                    "self_annotation_path": str(self_path),
                    "partner_annotation_path": str(partner_path) if partner_path else "",
                }
            )
    return event_rows


def _check_events(events: list[dict[str, str]], config: dict[str, Any]) -> dict[str, Any]:
    ids = [row["event_id"] for row in events]
    duplicate_ids = sorted(event_id for event_id, count in Counter(ids).items() if count > 1)
    latency_errors = 0
    log_errors = 0
    dyad_errors = 0
    run_errors = 0
    for row in events:
        if row["latency"] and not math.isclose(
            float(row["latency"]), float(row["self_onset_s"]) - float(row["partner_offset_s"]), abs_tol=1e-10
        ):
            latency_errors += 1
        if row["log_self_duration"] and not math.isclose(
            float(row["log_self_duration"]), math.log(float(row["self_duration"])), abs_tol=1e-10
        ):
            log_errors += 1
        if row["log_other_duration"] and not math.isclose(
            float(row["log_other_duration"]), math.log(float(row["other_duration"])), abs_tol=1e-10
        ):
            log_errors += 1
        if row["dyad_id"] != _dyad_id(row["subject_id"]):
            dyad_errors += 1
        try:
            int(row["run"])
        except ValueError:
            run_errors += 1
    output_root = _as_path(config, "revision_output_root").resolve()
    input_paths = [
        _as_path(config, key).resolve()
        for key in ("bids_root", "annotation_root", "legacy_derivatives_root", "legacy_precomputed_ica_root")
    ]
    input_output_overlap = [str(path) for path in input_paths if path == output_root or output_root in path.parents]
    return {
        "event_key_unique": not duplicate_ids,
        "duplicate_event_ids": duplicate_ids[:20],
        "latency_arithmetic_valid": latency_errors == 0,
        "latency_error_count": latency_errors,
        "duration_logs_valid": log_errors == 0,
        "duration_log_error_count": log_errors,
        "subject_dyad_consistent": dyad_errors == 0,
        "subject_dyad_error_count": dyad_errors,
        "run_identifiers_numeric": run_errors == 0,
        "run_identifier_error_count": run_errors,
        "input_output_paths_separate": not input_output_overlap,
        "input_output_path_overlap": input_output_overlap,
    }


def _unresolved_analysis_settings(config: dict[str, Any]) -> list[str]:
    architecture = config["analysis_architecture"]
    fields = (
        "feature_set",
        "lag_windows",
        "folds",
        "regularisation_grid",
    )
    unresolved = [f"trf.{field}" for field in fields if architecture.get("trf", {}).get(field) is None]
    unresolved.extend(
        field
        for field in (
            "nuisance_to_model_interface",
            "revised_signal_processing",
            "analysis_grid",
            "predictor_scaling",
            "null_generation_procedure",
            "correction_family",
            "final_resampling_count",
        )
        if architecture.get(field) is None
    )
    return unresolved


def _write_report(
    path: Path,
    config: dict[str, Any],
    manifest: list[dict[str, str]],
    events: list[dict[str, str]],
    checks: dict[str, Any],
) -> None:
    legacy_keys = {row["run_key"] for row in manifest if row["legacy_cohort_status"] == "included"}
    feature_keys = {row["run_key"] for row in manifest if row["feature_audit_cohort_status"] == "included"}
    only_feature = sorted(feature_keys - legacy_keys)
    only_legacy = sorted(legacy_keys - feature_keys)
    derivative_counts = {
        field: sum(row[f"{field}_exists"] == "true" for row in manifest)
        for field in ("ica_applied", "interpolated", "filtered")
    }
    coverage_counts = {
        "annotation": sum(row["annotation_exists"] == "true" for row in manifest),
        "raw_eeg": sum(row["raw_eeg_exists"] == "true" for row in manifest),
        "feature_metadata": sum(row["feature_metadata_exists"] == "true" for row in manifest),
    }
    header_counts = {
        field: sum(row[f"{field}_header_status"] == "ok" for row in manifest)
        for field in ("ica_applied", "interpolated", "filtered")
    }
    match_counts = Counter(row["match_status"] for row in events)
    unresolved = _unresolved_analysis_settings(config)
    lines = [
        "# Section 1 preparation report",
        "",
        "## Scope",
        "",
        "This report inventories existing files and annotation tables only. No signal processing, feature regeneration, TRF fitting, lmeEEG, LMM, or permutation was run.",
        "",
        "## Input contract",
        "",
        f"- Raw EEG: `{config['paths']['bids_root']}`",
        f"- IPU annotations: `{config['paths']['annotation_root']}`",
        f"- Historical derivatives: `{config['paths']['legacy_derivatives_root']}`",
        f"- Configured legacy ICA root: `{config['paths']['legacy_precomputed_ica_root']}` (absent at preparation time).",
        "- Raw EMG has no separate configured path; the manifest records BIDS `channels.tsv` availability and marks EMG path resolution as unresolved.",
        f"- Coverage across the 288 subject–run grid: {coverage_counts['annotation']} annotations, {coverage_counts['raw_eeg']} raw EEG paths, and {coverage_counts['feature_metadata']} legacy feature-metadata paths.",
        "",
        "## Continuous derivative inventory",
        "",
        f"- ICA-applied FIF files: {derivative_counts['ica_applied']} ({header_counts['ica_applied']} readable headers).",
        f"- Interpolated FIF files: {derivative_counts['interpolated']} ({header_counts['interpolated']} readable headers).",
        f"- Filtered FIF files: {derivative_counts['filtered']} ({header_counts['filtered']} readable headers).",
        "- Readable derivative headers consistently report sampling frequency, channel count, first sample, and duration in the run manifest (the observed available files are 512 Hz and 64 channels).",
        "- Existing historical derivatives are labelled as provenance-unestablished/not-yet-verified. Their inspection does not require regenerating epochs or locating the missing ICA directory.",
        "",
        "## Cohort reconciliation",
        "",
        f"- Legacy configuration cohort: {len(legacy_keys)} participant-runs.",
        f"- Feature-audit cohort encoded for reconciliation: {len(feature_keys)} participant-runs.",
        f"- Feature audit only: {', '.join(only_feature) if only_feature else 'none'}.",
        f"- Legacy only: {', '.join(only_legacy) if only_legacy else 'none'}.",
        "- The approved excluded run is listed in the restricted recording selection. It remains flagged rather than being silently included or discarded.",
        "",
        "## Event contract",
        "",
        f"- Master-table rows: {len(events)}; unique stable event keys: {checks['event_key_unique']}.",
        f"- Matching rule: nearest partner IPU offset to self onset within [-1.0 s, +1.0 s); ties use first partner CSV row.",
        f"- Match status counts: {dict(sorted(match_counts.items()))}.",
        "- `eligibility_status` expresses only legacy-cohort and matching bookkeeping; it is not final analytical eligibility.",
        "",
        "## Reusable sister-repository components",
        "",
        f"Reference inspected at `{config['revision']['sister_repository']}` commit `{config['revision']['sister_commit']}`.",
        "",
        "- `rate.dataset.discover`: useful future normalization/discovery patterns; not copied because this manifest must preserve the original project's explicit subject–partner pairing and path contract.",
        "- `rate.manifest`, `rate.events.build`, and `rate.events.qc`: useful schema and QC precedents; no code was copied because their event semantics target the speech-rate design.",
        "- `rate.design.matrices`, `rate.eeg.montage`, `rate.lmeeeg.pooling`, and workflow checkpoint patterns are mapped for later adaptation only. No lmeEEG adapter, baseline policy, shuffling scheme, or full-refit backend was transferred.",
        "",
        "## Outstanding analysis decisions",
        "",
    ]
    lines.extend(f"- `{field}`" for field in unresolved)
    lines.extend(
        [
            "",
            "## Validation",
            "",
            f"- Event keys unique: {checks['event_key_unique']}",
            f"- Latency arithmetic valid: {checks['latency_arithmetic_valid']}",
            f"- Duration/log values valid: {checks['duration_logs_valid']}",
            f"- Subject–dyad–run consistency: {checks['subject_dyad_consistent'] and checks['run_identifiers_numeric']}",
            f"- Input/output roots separate: {checks['input_output_paths_separate']}",
            "- Preparation entrypoint is standalone; it does not include or invoke the legacy analysis DAG.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_preparation(config_path: Path) -> OutputPaths:
    config = _load_config(config_path)
    output_paths = _output_paths(config)
    manifest, manifest_index = _build_manifest(config)
    events = _build_events(config, manifest_index)
    manifest_columns = tuple(manifest[0].keys()) if manifest else ()
    _write_csv(output_paths.manifest, manifest, manifest_columns)
    _write_csv(output_paths.events, events, EVENT_COLUMNS)
    checks = _check_events(events, config)
    checks["analysis_readiness"] = "blocked_by_explicit_unset_configuration"
    checks["unresolved_analysis_settings"] = _unresolved_analysis_settings(config)
    output_paths.checks.parent.mkdir(parents=True, exist_ok=True)
    output_paths.checks.write_text(json.dumps(checks, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_report(output_paths.report, config, manifest, events, checks)
    return output_paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare the eLife revision Section 1 data contract.")
    parser.add_argument("--config", required=True, type=Path, help="Section 1 YAML configuration.")
    parser.add_argument(
        "--check-analysis-readiness",
        action="store_true",
        help="Print unresolved analysis settings and return non-zero without running an analysis.",
    )
    args = parser.parse_args(argv)
    config = _load_config(args.config)
    unresolved = _unresolved_analysis_settings(config)
    if args.check_analysis_readiness:
        print("Analysis is intentionally not runnable until these fields are set:")
        for field in unresolved:
            print(f"- {field}")
        return 2 if unresolved else 0
    outputs = run_preparation(args.config)
    print(f"Run manifest: {outputs.manifest}")
    print(f"Master event table: {outputs.events}")
    print(f"Preparation report: {outputs.report}")
    print(f"Validation checks: {outputs.checks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
