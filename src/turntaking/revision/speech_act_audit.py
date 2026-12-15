"""Read-only helpers for auditing ANAIS speech-act annotations.

The module deliberately separates conversational role (``self``/``partner``)
from sequence position (first pair part, FPP; second pair part, SPP).  It maps
the already frozen IPU boundaries to source action-tier intervals.  It never
selects a different partner IPU and it never uses a nearest-label fallback.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


ENCODING_CANDIDATES = ("utf-16", "utf-8", "utf-8-sig", "latin-1")
TIER_SPLIT_PATTERN = re.compile(r"^\s*item\s*\[\d+\]:", re.MULTILINE)
NAME_PATTERN = re.compile(r'^\s*name\s*=\s*"([^"]*)"', re.MULTILINE)
INTERVAL_PATTERN = re.compile(
    r"intervals\s*\[(\d+)\]:\s*"
    r"xmin\s*=\s*([\d.eE+-]+)\s*"
    r"xmax\s*=\s*([\d.eE+-]+)\s*"
    r'text\s*=\s*"([^"]*)"',
    re.DOTALL,
)
TEXTGRID_FILENAME_PATTERN = re.compile(
    r"dyad-(?P<dyad>\d+)_run-(?P<run>\d+)_combined\.TextGrid$"
)
SPEAKER_TIER_PATTERN = re.compile(
    r"(?P<prefix>actions?|palign|ipu)[-\s]+(?P<speaker>[ab])", re.IGNORECASE
)
LABEL_SEPARATOR_PATTERN = re.compile(r"[_\s]+")
LABEL_COMPONENT_TYPO_MAP = {
    "?": "",
    "C": "C",
    "ONF": "CONF",
    "C ONF": "CONF",
    "CON": "CONF",
    "CONC": "CONF",
    "CONF": "CONF",
    "DIS": "DISC",
    "DISC": "DISC",
    "DSIC": "DISC",
    "RFC": "RFC",
}

DOCUMENTED_LABEL_DEFINITIONS = {
    "FPP_RFC_DECL": "Declarative request for confirmation",
    "FPP_RFC_TAG": "Tag-format request for confirmation",
    "FPP_RFC_INF": "Inference-based confirmation request",
    "FPP_RFC_INT": "Interrogative confirmation request",
    "FPP_RFRC": "Request for repair / clarification",
    "SPP_CONF_SIMP": "Simple confirmation",
    "SPP_CONF_ECHO": "Echo confirmation",
    "SPP_CONF_EXP": "Expanded confirmation",
    "SPP_CONF_OVERLAP": "Confirmation produced in overlap",
    "SPP_DISC_SIMP": "Simple disconfirmation",
    "SPP_DISC_CORR": "Corrective disconfirmation",
    "SPP_DISC_TRBL": "Trouble-marking disconfirmation",
    "MISC_AMBIG": "Ambiguous response",
    "MISC_NO_UPT": "No uptake",
    "MISC_AUTO_D": "Self-directed talk",
    "MISC_BACK_OVERLAP": "Backchannel overlap",
    "MISC_SEQ_CLOSE": "Sequence closing token",
}


@dataclass(frozen=True)
class TextGridInterval:
    """One source TextGrid interval with a stable source-derived identity."""

    annotation_id: str
    textgrid_path: str
    textgrid_sha256: str
    dyad_id: str
    run: int
    tier_name_raw: str
    tier_name: str
    speaker_letter: str
    subject_id: str
    interval_index: int
    onset_s: float
    offset_s: float
    raw_label: str
    parser_normalized_label: str
    event_type: str
    class_1: str
    class_2: str
    documented_canonical: bool
    documented_definition: str

    @property
    def duration_s(self) -> float:
        return self.offset_s - self.onset_s


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without modifying it."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_textgrid(path: str | Path) -> tuple[str, str]:
    """Decode a TextGrid and return ``(text, encoding)``."""

    raw = Path(path).read_bytes()
    for encoding in ENCODING_CANDIDATES:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", raw, 0, 1, f"Could not decode {path}")


def canonicalize_tier_name(tier_name: str) -> str:
    """Apply the tier-name normalization used by the documented CAS parser."""

    compact = " ".join(tier_name.strip().split())
    match = SPEAKER_TIER_PATTERN.fullmatch(compact)
    if match is None:
        return "comment" if compact.lower() == "comment" else compact
    prefix = match.group("prefix").lower()
    speaker = match.group("speaker").upper()
    if prefix in {"action", "actions"}:
        return f"actions {speaker}"
    return f"{prefix}-{speaker}"


def normalize_action_label(label: str) -> str:
    """Reproduce the limited operational normalization in the CAS parser.

    The raw label is always retained separately.  This output must not be
    interpreted as a semantic adjudication of undocumented variants.
    """

    normalized = label.strip().replace("è", "_")
    if not normalized:
        return ""
    normalized_parts: list[str] = []
    for part in normalized.split("_"):
        cleaned = " ".join(part.split()).upper()
        canonical = LABEL_COMPONENT_TYPO_MAP.get(cleaned, cleaned)
        if canonical:
            normalized_parts.extend(
                token for token in LABEL_SEPARATOR_PATTERN.split(canonical) if token
            )
    return "_".join(normalized_parts)


def parse_label_components(label: str) -> tuple[str, str, str]:
    """Split an operationally normalized label into hierarchy components."""

    parts = normalize_action_label(label).split("_")
    return (
        parts[0] if len(parts) >= 1 else "",
        parts[1] if len(parts) >= 2 else "",
        "_".join(parts[2:]) if len(parts) >= 3 else "",
    )


def subject_for_speaker(dyad_number: int, speaker_letter: str) -> str:
    """Map TextGrid A/B identity to the frozen ``sub-XXX`` convention."""

    if speaker_letter not in {"A", "B"}:
        raise ValueError(f"Unknown speaker letter: {speaker_letter!r}")
    number = 2 * dyad_number - 1 if speaker_letter == "A" else 2 * dyad_number
    return f"sub-{number:03d}"


def _speaker_from_tier(tier_name: str) -> str:
    match = re.search(r"(?:actions |ipu-|palign-)([AB])$", tier_name)
    return match.group(1) if match else ""


def parse_textgrid_file(path: str | Path) -> tuple[list[TextGridInterval], list[dict[str, Any]], dict[str, Any]]:
    """Parse all intervals and return action units, tier inventory, file record."""

    path = Path(path)
    match = TEXTGRID_FILENAME_PATTERN.match(path.name)
    if match is None:
        raise ValueError(f"Unexpected TextGrid filename: {path.name}")
    dyad_number = int(match.group("dyad"))
    dyad_id = f"dyad-{dyad_number:03d}"
    run = int(match.group("run"))
    text, encoding = read_textgrid(path)
    file_hash = sha256_file(path)
    xmax_match = re.search(r"^xmax\s*=\s*([\d.eE+-]+)", text, re.MULTILINE)
    xmax_s = float(xmax_match.group(1)) if xmax_match else math.nan
    action_units: list[TextGridInterval] = []
    tier_rows: list[dict[str, Any]] = []

    for chunk in TIER_SPLIT_PATTERN.split(text):
        name_match = NAME_PATTERN.search(chunk)
        if name_match is None:
            continue
        raw_tier_name = name_match.group(1)
        tier_name = canonicalize_tier_name(raw_tier_name)
        intervals = INTERVAL_PATTERN.findall(chunk)
        speaker = _speaker_from_tier(tier_name)
        tier_rows.append(
            {
                "textgrid_path": str(path),
                "textgrid_sha256": file_hash,
                "dyad_id": dyad_id,
                "run": run,
                "tier_name_raw": raw_tier_name,
                "tier_name": tier_name,
                "speaker_letter": speaker,
                "subject_id": subject_for_speaker(dyad_number, speaker) if speaker else "",
                "interval_count": len(intervals),
                "nonempty_interval_count": sum(bool(label.strip()) for _, _, _, label in intervals),
            }
        )
        if not tier_name.startswith("actions "):
            continue
        for interval_index, onset, offset, raw_label in intervals:
            raw_label = raw_label.strip()
            normalized = normalize_action_label(raw_label)
            event_type, class_1, class_2 = parse_label_components(raw_label)
            action_units.append(
                TextGridInterval(
                    annotation_id=(
                        f"anais:{dyad_id}:run-{run}:speaker-{speaker}:"
                        f"actions:interval-{int(interval_index):05d}"
                    ),
                    textgrid_path=str(path),
                    textgrid_sha256=file_hash,
                    dyad_id=dyad_id,
                    run=run,
                    tier_name_raw=raw_tier_name,
                    tier_name=tier_name,
                    speaker_letter=speaker,
                    subject_id=subject_for_speaker(dyad_number, speaker),
                    interval_index=int(interval_index),
                    onset_s=float(onset),
                    offset_s=float(offset),
                    raw_label=raw_label,
                    parser_normalized_label=normalized,
                    event_type=event_type,
                    class_1=class_1,
                    class_2=class_2,
                    documented_canonical=raw_label in DOCUMENTED_LABEL_DEFINITIONS,
                    documented_definition=DOCUMENTED_LABEL_DEFINITIONS.get(raw_label, ""),
                )
            )

    file_row = {
        "textgrid_path": str(path),
        "textgrid_sha256": file_hash,
        "size_bytes": path.stat().st_size,
        "encoding": encoding,
        "dyad_id": dyad_id,
        "run": run,
        "xmax_s": xmax_s,
        "tier_count": len(tier_rows),
        "action_interval_count": len(action_units),
        "nonempty_action_interval_count": sum(bool(item.raw_label) for item in action_units),
    }
    return action_units, tier_rows, file_row


def load_annotation_inventory(
    anais_root: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[tuple[str, int], list[TextGridInterval]]]:
    """Load the read-only TextGrid inventory and subject/run action index."""

    paths = sorted(Path(anais_root).glob("dyad-*_run-*_combined.TextGrid"))
    all_units: list[TextGridInterval] = []
    tiers: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    index: dict[tuple[str, int], list[TextGridInterval]] = defaultdict(list)
    for path in paths:
        units, tier_rows, file_row = parse_textgrid_file(path)
        all_units.extend(units)
        tiers.extend(tier_rows)
        files.append(file_row)
        for unit in units:
            index[(unit.subject_id, unit.run)].append(unit)
    for key in index:
        index[key].sort(key=lambda item: (item.onset_s, item.offset_s, item.interval_index))
    units_df = pd.DataFrame(asdict(item) | {"duration_s": item.duration_s} for item in all_units)
    return units_df, pd.DataFrame(tiers), pd.DataFrame(files), dict(index)


def positive_overlap_s(onset_a: float, offset_a: float, onset_b: float, offset_b: float) -> float:
    """Return the non-negative duration of a half-open interval overlap."""

    return max(0.0, min(offset_a, offset_b) - max(onset_a, onset_b))


def map_ipu_to_actions(
    onset_s: float,
    offset_s: float,
    units: Sequence[TextGridInterval],
    *,
    exact_tolerance_s: float = 1e-6,
    positive_overlap_tolerance_s: float = 1e-9,
) -> dict[str, Any]:
    """Map one IPU to labelled action intervals without nearest matching."""

    labelled = [unit for unit in units if unit.raw_label]
    overlaps: list[tuple[TextGridInterval, float]] = []
    for unit in labelled:
        overlap = positive_overlap_s(onset_s, offset_s, unit.onset_s, unit.offset_s)
        if overlap > positive_overlap_tolerance_s:
            overlaps.append((unit, overlap))
    exact = [
        (unit, overlap)
        for unit, overlap in overlaps
        if abs(unit.onset_s - onset_s) <= exact_tolerance_s
        and abs(unit.offset_s - offset_s) <= exact_tolerance_s
    ]
    if len(exact) == 1:
        status = "exact"
        considered = exact
        selected = exact[0]
        reason = "one labelled action interval has the same onset and offset"
    elif len(exact) > 1:
        status = "ambiguous_exact"
        considered = exact
        selected = None
        reason = "multiple labelled action intervals have the same onset and offset"
    elif len(overlaps) == 1:
        status = "overlap_unique"
        considered = overlaps
        selected = overlaps[0]
        reason = "one labelled action interval has positive temporal overlap"
    elif len(overlaps) > 1:
        status = "overlap_ambiguous"
        considered = overlaps
        selected = None
        reason = "multiple labelled action intervals have positive temporal overlap"
    else:
        status = "unmatched_unannotated"
        considered = []
        selected = None
        reason = "no labelled action interval has positive temporal overlap"

    ipu_duration = offset_s - onset_s
    candidate_payload = [
        {
            "annotation_id": unit.annotation_id,
            "raw_label": unit.raw_label,
            "parser_normalized_label": unit.parser_normalized_label,
            "onset_s": unit.onset_s,
            "offset_s": unit.offset_s,
            "overlap_s": overlap,
            "ipu_overlap_fraction": overlap / ipu_duration if ipu_duration > 0 else math.nan,
        }
        for unit, overlap in considered
    ]
    row: dict[str, Any] = {
        "mapping_status": status,
        "mapping_reason": reason,
        "candidate_count": len(considered),
        "source_annotation_ids": json.dumps(
            [item["annotation_id"] for item in candidate_payload], ensure_ascii=False
        ),
        "source_raw_labels": json.dumps(
            [item["raw_label"] for item in candidate_payload], ensure_ascii=False
        ),
        "source_parser_normalized_labels": json.dumps(
            [item["parser_normalized_label"] for item in candidate_payload], ensure_ascii=False
        ),
        "candidate_annotations_json": json.dumps(candidate_payload, ensure_ascii=False),
        "annotation_id": "",
        "raw_label": "",
        "parser_normalized_label": "",
        "event_type": "",
        "class_1": "",
        "class_2": "",
        "documented_canonical": pd.NA,
        "documented_definition": "",
        "overlap_geometry": "",
        "overlap_s": math.nan,
        "ipu_overlap_fraction": math.nan,
        "action_overlap_fraction": math.nan,
    }
    if selected is not None:
        unit, overlap = selected
        if status == "exact":
            geometry = "exact"
        elif (
            unit.onset_s <= onset_s + exact_tolerance_s
            and unit.offset_s >= offset_s - exact_tolerance_s
        ):
            geometry = "action_contains_ipu"
        elif (
            onset_s <= unit.onset_s + exact_tolerance_s
            and offset_s >= unit.offset_s - exact_tolerance_s
        ):
            geometry = "ipu_contains_action"
        else:
            geometry = "partial_overlap"
        row.update(
            {
                "annotation_id": unit.annotation_id,
                "raw_label": unit.raw_label,
                "parser_normalized_label": unit.parser_normalized_label,
                "event_type": unit.event_type,
                "class_1": unit.class_1,
                "class_2": unit.class_2,
                "documented_canonical": unit.documented_canonical,
                "documented_definition": unit.documented_definition,
                "overlap_geometry": geometry,
                "overlap_s": overlap,
                "ipu_overlap_fraction": overlap / ipu_duration if ipu_duration > 0 else math.nan,
                "action_overlap_fraction": overlap / unit.duration_s if unit.duration_s > 0 else math.nan,
            }
        )
    return row


def _empty_mapping(status: str, reason: str) -> dict[str, Any]:
    row = map_ipu_to_actions(0.0, 1.0, [])
    row["mapping_status"] = status
    row["mapping_reason"] = reason
    return row


def _prefixed(values: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in values.items()}


def build_event_join(
    master_events: pd.DataFrame,
    trial_retention: pd.DataFrame,
    annotation_index: Mapping[tuple[str, int], Sequence[TextGridInterval]],
    *,
    exact_tolerance_s: float = 1e-6,
    positive_overlap_tolerance_s: float = 1e-9,
    allow_master_superset: bool = False,
) -> pd.DataFrame:
    """Attach self/selected-partner action candidates to every frozen event."""

    if master_events["event_id"].duplicated().any():
        raise ValueError("Frozen master event IDs are not unique.")
    if trial_retention["event_id"].duplicated().any():
        raise ValueError("Trial-retention event IDs are not unique.")
    master_ids = set(master_events["event_id"])
    retention_ids = set(trial_retention["event_id"])
    if allow_master_superset:
        if not retention_ids.issubset(master_ids):
            raise ValueError("Trial-retention event IDs are not a subset of the master event table.")
    elif master_ids != retention_ids:
        raise ValueError("Frozen master and trial-retention event IDs do not match exactly.")

    retention_columns = [
        "event_id",
        "selection_exclusion_reasons",
        "statistical_coverage_exclusion_reasons",
        "artifact_coverage_exclusion_reasons",
        "artifact_exclusion_reasons",
        "paired_order",
        "retained",
    ]
    joined = master_events.merge(
        trial_retention[retention_columns], on="event_id", how="left", validate="one_to_one"
    )
    joined["in_frozen_31p"] = joined["event_id"].isin(retention_ids)
    joined["source_cohort_event"] = ~joined["eligibility_status"].eq(
        "excluded_by_legacy_cohort"
    )
    joined["analysis_candidate"] = (
        joined["in_frozen_31p"] & joined["selection_exclusion_reasons"].isna()
    )
    joined["analysis_retained"] = joined["retained"].astype("boolean").fillna(False).astype(bool)

    mapping_rows: list[dict[str, Any]] = []
    for row in joined.itertuples(index=False):
        run = int(row.run)
        self_key = (str(row.subject_id), run)
        if self_key not in annotation_index:
            self_mapping = _empty_mapping(
                "annotation_file_unavailable",
                "no ANAIS TextGrid action tier is available for this subject/run",
            )
        else:
            self_mapping = map_ipu_to_actions(
                float(row.self_onset_s),
                float(row.self_offset_s),
                annotation_index[self_key],
                exact_tolerance_s=exact_tolerance_s,
                positive_overlap_tolerance_s=positive_overlap_tolerance_s,
            )

        if pd.isna(row.partner_onset_s) or pd.isna(row.partner_offset_s):
            partner_mapping = _empty_mapping(
                "not_applicable_no_selected_partner",
                "the frozen event has no selected partner IPU",
            )
        else:
            partner_key = (str(row.partner_subject_id), run)
            if partner_key not in annotation_index:
                partner_mapping = _empty_mapping(
                    "annotation_file_unavailable",
                    "no ANAIS TextGrid action tier is available for this subject/run",
                )
            else:
                partner_mapping = map_ipu_to_actions(
                    float(row.partner_onset_s),
                    float(row.partner_offset_s),
                    annotation_index[partner_key],
                    exact_tolerance_s=exact_tolerance_s,
                    positive_overlap_tolerance_s=positive_overlap_tolerance_s,
                )
        mapping_rows.append(
            _prefixed(self_mapping, "self_act") | _prefixed(partner_mapping, "partner_act")
        )

    return pd.concat([joined.reset_index(drop=True), pd.DataFrame(mapping_rows)], axis=1)


def mapping_status_counts(join: pd.DataFrame) -> pd.DataFrame:
    """Count self/partner mapping states for all, candidate and retained rows."""

    rows: list[dict[str, Any]] = []
    scopes = {
        "source_cohort": join["source_cohort_event"].to_numpy(bool),
        "all_frozen": join["in_frozen_31p"].to_numpy(bool),
        "candidate": join["analysis_candidate"].to_numpy(bool),
        "retained": join["analysis_retained"].to_numpy(bool),
    }
    for scope, mask in scopes.items():
        for role in ("self", "partner"):
            counts = join.loc[mask, f"{role}_act_mapping_status"].value_counts(dropna=False)
            for status, count in counts.items():
                rows.append(
                    {"scope": scope, "role": role, "mapping_status": status, "event_rows": int(count)}
                )
    return pd.DataFrame(rows)


def proposed_mapping_mask(join: pd.DataFrame, role: str) -> pd.Series:
    """Return the conservative proposed mapping eligibility for one role.

    Exact boundary matches and unique action spans that fully contain the IPU
    are accepted.  Partial overlaps, IPUs spanning an entire shorter action,
    ambiguous overlaps, unavailable annotations and unannotated speech remain
    missing pending adjudication.
    """

    status = join[f"{role}_act_mapping_status"]
    geometry = join[f"{role}_act_overlap_geometry"]
    return status.eq("exact") | (
        status.eq("overlap_unique") & geometry.eq("action_contains_ipu")
    )


def event_label_counts(join: pd.DataFrame) -> pd.DataFrame:
    """Return event-row and unique-unit counts by participant/dyad/run/role."""

    rows: list[dict[str, Any]] = []
    scopes = {
        "source_cohort": join["source_cohort_event"],
        "candidate": join["analysis_candidate"],
        "retained": join["analysis_retained"],
    }
    group_specs = {
        "participant": ["subject_id"],
        "dyad": ["dyad_id"],
        "run": ["dyad_id", "run"],
    }
    valid_status = {"exact", "overlap_unique"}
    for scope, scope_mask in scopes.items():
        for role in ("self", "partner"):
            role_subject = "subject_id" if role == "self" else "partner_subject_id"
            data = join.loc[
                scope_mask & join[f"{role}_act_mapping_status"].isin(valid_status)
            ].copy()
            data["role_subject_id"] = data[role_subject]
            for group_type, columns in group_specs.items():
                actual_columns = ["role_subject_id"] if group_type == "participant" else columns
                grouped = data.groupby(
                    actual_columns + [f"{role}_act_raw_label"], dropna=False, observed=True
                )
                for key, subset in grouped:
                    if not isinstance(key, tuple):
                        key = (key,)
                    record: dict[str, Any] = {
                        "scope": scope,
                        "role": role,
                        "group_type": group_type,
                        "participant_id": "",
                        "dyad_id": "",
                        "run": pd.NA,
                        "raw_label": key[-1],
                        "event_rows": int(len(subset)),
                        "unique_annotation_units": int(
                            subset[f"{role}_act_annotation_id"].nunique(dropna=True)
                        ),
                    }
                    if group_type == "participant":
                        record["participant_id"] = key[0]
                    elif group_type == "dyad":
                        record["dyad_id"] = key[0]
                    else:
                        record["dyad_id"] = key[0]
                        record["run"] = int(key[1])
                    rows.append(record)
    return pd.DataFrame(rows)


def latency_duration_by_label(join: pd.DataFrame) -> pd.DataFrame:
    """Summarize latency and role-appropriate duration by unambiguous raw act."""

    rows: list[dict[str, Any]] = []
    valid_status = {"exact", "overlap_unique"}
    scopes = {"candidate": "analysis_candidate", "retained": "analysis_retained"}
    for scope, scope_column in scopes.items():
        for role, duration_column in (("self", "self_duration"), ("partner", "other_duration")):
            subset = join.loc[
                join[scope_column]
                & join[f"{role}_act_mapping_status"].isin(valid_status)
            ]
            for label, group in subset.groupby(f"{role}_act_raw_label", observed=True):
                for measure in ("latency", duration_column):
                    values = pd.to_numeric(group[measure], errors="coerce").dropna().to_numpy(float)
                    if not len(values):
                        continue
                    rows.append(
                        {
                            "scope": scope,
                            "role": role,
                            "raw_label": label,
                            "measure": "duration_s" if measure == duration_column else "latency_s",
                            "n": len(values),
                            "mean": float(np.mean(values)),
                            "sd_population": float(np.std(values, ddof=0)),
                            "minimum": float(np.min(values)),
                            "q25": float(np.quantile(values, 0.25)),
                            "median": float(np.quantile(values, 0.5)),
                            "q75": float(np.quantile(values, 0.75)),
                            "maximum": float(np.max(values)),
                        }
                    )
    return pd.DataFrame(rows)


def within_participant_variation(join: pd.DataFrame) -> pd.DataFrame:
    """Summarize within-participant act-label variation for retained events."""

    rows: list[dict[str, Any]] = []
    valid_status = {"exact", "overlap_unique"}
    retained = join.loc[join["analysis_retained"]]
    for participant, group in retained.groupby("subject_id", observed=True):
        for role in ("self", "partner"):
            mapped = group.loc[group[f"{role}_act_mapping_status"].isin(valid_status)]
            counts = mapped[f"{role}_act_raw_label"].value_counts()
            rows.append(
                {
                    "subject_id": participant,
                    "role": role,
                    "retained_event_rows": len(group),
                    "unambiguously_mapped_rows": len(mapped),
                    "unique_raw_labels": int(counts.size),
                    "most_common_label": counts.index[0] if len(counts) else "",
                    "most_common_count": int(counts.iloc[0]) if len(counts) else 0,
                    "has_within_participant_variation": bool(counts.size >= 2),
                }
            )
    return pd.DataFrame(rows)


def _fixed_design_matrix(
    data: pd.DataFrame,
    *,
    categorical_columns: Sequence[str],
    numeric_columns: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    numeric = data[list(numeric_columns)].apply(pd.to_numeric, errors="coerce")
    components = [np.ones((len(data), 1), dtype=float), numeric.to_numpy(float)]
    names = ["Intercept", *numeric_columns]
    for column in categorical_columns:
        levels = sorted(str(value) for value in data[column].dropna().unique())
        if not levels:
            continue
        reference = levels[0]
        for level in levels[1:]:
            components.append((data[column].astype(str).to_numpy() == level).astype(float)[:, None])
            names.append(f"{column}[{level}] (reference={reference})")
    return np.hstack(components), names


def design_feasibility(
    join: pd.DataFrame,
    *,
    numeric_columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit fixed-design rank for partner-only and partner-plus-self controls.

    Only unambiguous, exactly documented canonical labels enter this numerical
    feasibility check.  This does not alter or fit the EEG model.
    """

    summary_rows: list[dict[str, Any]] = []
    level_rows: list[dict[str, Any]] = []
    for scope, scope_mask in (
        ("candidate", join["analysis_candidate"]),
        ("retained", join["analysis_retained"]),
    ):
        for design_name, roles in (
            ("partner_only", ("partner",)),
            ("partner_plus_self", ("partner", "self")),
        ):
            mask = scope_mask.copy()
            categorical_columns: list[str] = []
            for role in roles:
                mask &= proposed_mapping_mask(join, role)
                mask &= (
                    join[f"{role}_act_documented_canonical"]
                    .astype("boolean")
                    .fillna(False)
                    .astype(bool)
                )
                categorical_columns.append(f"{role}_act_raw_label")
            mask &= join[list(numeric_columns)].notna().all(axis=1)
            data = join.loc[mask].copy()
            matrix, names = _fixed_design_matrix(
                data,
                categorical_columns=categorical_columns,
                numeric_columns=numeric_columns,
            )
            rank = int(np.linalg.matrix_rank(matrix)) if matrix.size else 0
            singular_values = np.linalg.svd(matrix, compute_uv=False) if matrix.size else np.array([])
            condition = (
                float(singular_values[0] / singular_values[-1])
                if len(singular_values) and singular_values[-1] > 0
                else math.inf
            )
            summary_rows.append(
                {
                    "scope": scope,
                    "design": design_name,
                    "source_event_rows": int(scope_mask.sum()),
                    "complete_case_rows": len(data),
                    "rows_lost_to_annotation_or_mapping": int(scope_mask.sum() - len(data)),
                    "fixed_design_columns": matrix.shape[1],
                    "fixed_design_rank": rank,
                    "rank_deficient": rank < matrix.shape[1],
                    "condition_number_unscaled": condition,
                    "categorical_columns": " | ".join(categorical_columns),
                    "numeric_columns": " | ".join(numeric_columns),
                }
            )
            for role in roles:
                counts = data[f"{role}_act_raw_label"].value_counts()
                for label, count in counts.items():
                    participant_counts = data.loc[
                        data[f"{role}_act_raw_label"] == label, "subject_id"
                    ].nunique()
                    level_rows.append(
                        {
                            "scope": scope,
                            "design": design_name,
                            "role": role,
                            "raw_label": label,
                            "event_rows": int(count),
                            "participants": int(participant_counts),
                        }
                    )
    return pd.DataFrame(summary_rows), pd.DataFrame(level_rows)


def source_run_coverage(
    run_manifest: pd.DataFrame,
    file_inventory: pd.DataFrame,
) -> pd.DataFrame:
    """Annotate every run-manifest row with ANAIS availability."""

    available = set(zip(file_inventory["dyad_id"], file_inventory["run"], strict=True))
    output = run_manifest.copy()
    output["anais_textgrid_available"] = [
        (str(row.dyad_id), int(row.run)) in available for row in output.itertuples(index=False)
    ]
    output["source_cohort_row"] = output["legacy_cohort_status"].eq("included")
    return output


def input_identities(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Create a checksum inventory for source files."""

    rows = []
    for value in paths:
        path = Path(value)
        rows.append(
            {
                "path": str(path),
                "exists": path.is_file(),
                "size_bytes": path.stat().st_size if path.is_file() else pd.NA,
                "sha256": sha256_file(path) if path.is_file() else "",
            }
        )
    return pd.DataFrame(rows)


def dataframe_identity(frame: pd.DataFrame) -> str:
    """Hash a DataFrame's CSV serialization for output self-checks."""

    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def cross_role_contingency(join: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return retained canonical self-by-partner counts and redundancy metrics."""

    subset = join.loc[
        join["analysis_retained"]
        & proposed_mapping_mask(join, "self")
        & proposed_mapping_mask(join, "partner")
        & join["self_act_documented_canonical"].astype("boolean").fillna(False).astype(bool)
        & join["partner_act_documented_canonical"].astype("boolean").fillna(False).astype(bool)
    ]
    table = pd.crosstab(
        subset["self_act_raw_label"], subset["partner_act_raw_label"], dropna=False
    )
    observed = table.to_numpy(float)
    total = observed.sum()
    if total:
        expected = observed.sum(axis=1, keepdims=True) @ observed.sum(axis=0, keepdims=True) / total
        chi2_terms = np.divide(
            (observed - expected) ** 2,
            expected,
            out=np.zeros_like(expected),
            where=expected > 0,
        )
        chi2 = float(np.sum(chi2_terms))
        denom = total * max(1, min(observed.shape[0] - 1, observed.shape[1] - 1))
        cramers_v = math.sqrt(chi2 / denom) if denom else math.nan
    else:
        cramers_v = math.nan
    summary = {
        "complete_case_rows": int(total),
        "self_levels": int(table.shape[0]),
        "partner_levels": int(table.shape[1]),
        "possible_cells": int(table.shape[0] * table.shape[1]),
        "observed_nonzero_cells": int((observed > 0).sum()),
        "zero_cells": int((observed == 0).sum()),
        "cramers_v": cramers_v,
        "interpretation": "descriptive association only; no EEG values or significance test used",
    }
    long = table.rename_axis(index="self_raw_label", columns="partner_raw_label").stack(
        future_stack=True
    ).rename("event_rows").reset_index()
    return long, summary


def raw_label_inventory(units: pd.DataFrame) -> pd.DataFrame:
    """Count every raw action label, retaining empty/unannotated intervals."""

    records: list[dict[str, Any]] = []
    for label, group in units.groupby("raw_label", dropna=False, observed=True):
        first = group.iloc[0]
        records.append(
            {
                "raw_label": label,
                "interval_count": len(group),
                "dyads": group["dyad_id"].nunique(),
                "runs": group[["dyad_id", "run"]].drop_duplicates().shape[0],
                "participants": group["subject_id"].nunique(),
                "parser_normalized_label": first["parser_normalized_label"],
                "documented_canonical": bool(first["documented_canonical"]),
                "documented_definition": first["documented_definition"],
            }
        )
    return pd.DataFrame(records).sort_values(
        ["documented_canonical", "interval_count", "raw_label"],
        ascending=[False, False, True],
    )


def verify_ipu_clock(
    master_events: pd.DataFrame,
    tier_inventory: pd.DataFrame,
    anais_root: str | Path,
    *,
    tolerance_s: float = 1e-6,
) -> pd.DataFrame:
    """Verify master self and selected-partner bounds against TextGrid IPUs."""

    _ = tier_inventory  # Retained in signature to make the checked inventory explicit.
    ipu_index: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    for path in sorted(Path(anais_root).glob("dyad-*_run-*_combined.TextGrid")):
        match = TEXTGRID_FILENAME_PATTERN.match(path.name)
        if match is None:
            continue
        dyad = int(match.group("dyad"))
        run = int(match.group("run"))
        text, _encoding = read_textgrid(path)
        for chunk in TIER_SPLIT_PATTERN.split(text):
            name_match = NAME_PATTERN.search(chunk)
            if name_match is None:
                continue
            tier_name = canonicalize_tier_name(name_match.group(1))
            if not tier_name.startswith("ipu-"):
                continue
            speaker = tier_name[-1]
            subject_id = subject_for_speaker(dyad, speaker)
            for _index, onset, offset, _label in INTERVAL_PATTERN.findall(chunk):
                ipu_index[(subject_id, run)].append((float(onset), float(offset)))

    rows: list[dict[str, Any]] = []
    for row in master_events.itertuples(index=False):
        role_values = (
            (
                "self",
                str(row.subject_id),
                str(row.self_ipu_id),
                row.self_onset_s,
                row.self_offset_s,
            ),
            (
                "partner",
                str(row.partner_subject_id),
                "" if pd.isna(row.selected_partner_ipu_id) else str(row.selected_partner_ipu_id),
                row.partner_onset_s,
                row.partner_offset_s,
            ),
        )
        for role, subject_id, ipu_id, onset_value, offset_value in role_values:
            if pd.isna(onset_value) or pd.isna(offset_value):
                status = "not_applicable_no_selected_partner"
                count = 0
            else:
                key = (subject_id, int(row.run))
                if key not in ipu_index:
                    status = "annotation_file_unavailable"
                    count = 0
                else:
                    count = sum(
                        abs(onset - float(onset_value)) <= tolerance_s
                        and abs(offset - float(offset_value)) <= tolerance_s
                        for onset, offset in ipu_index[key]
                    )
                    status = (
                        "exact"
                        if count == 1
                        else "ambiguous_exact"
                        if count > 1
                        else "not_exact"
                    )
            rows.append(
                {
                    "event_id": row.event_id,
                    "role": role,
                    "ipu_id": ipu_id,
                    "subject_id": subject_id,
                    "dyad_id": row.dyad_id,
                    "run": int(row.run),
                    "onset_s": onset_value,
                    "offset_s": offset_value,
                    "ipu_clock_status": status,
                    "exact_match_count": count,
                }
            )
    return pd.DataFrame(rows)


def candidate_multilabel_summary(join: pd.DataFrame) -> dict[str, Any]:
    """Describe source multilabel and event-overlap ambiguity explicitly."""

    return {
        "source_interval_label_cardinality": 1,
        "source_multilabel_intervals": 0,
        "hierarchy_note": "underscore components are one hierarchical label, not multiple co-applied acts",
        "candidate_self_ambiguous_rows": int(
            (
                join["analysis_candidate"]
                & join["self_act_mapping_status"].str.startswith("ambiguous")
            ).sum()
            + (
                join["analysis_candidate"]
                & join["self_act_mapping_status"].eq("overlap_ambiguous")
            ).sum()
        ),
        "candidate_partner_ambiguous_rows": int(
            (
                join["analysis_candidate"]
                & join["partner_act_mapping_status"].str.startswith("ambiguous")
            ).sum()
            + (
                join["analysis_candidate"]
                & join["partner_act_mapping_status"].eq("overlap_ambiguous")
            ).sum()
        ),
    }
