"""Prepare final partner-control metadata without fitting neural models.

The command preserves the canonical 12,017-event order, maps the already selected
partner IPU to audited ANAIS action annotations, derives IPU-based two-second
speech occupancy and four-state composition, and audits the proposed fixed and
decoding-partition designs.  It never selects a new partner, fits an LMM/decoder,
or regenerates TRFs or epochs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib
import numpy as np
import pandas as pd
import yaml
from scipy import stats

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


ACT_LEVELS = ("FPP", "SPP", "MISC/other", "Mixed", "Unknown/unresolved")
CONTINUOUS_TERMS = (
    "latency",
    "log_self_duration",
    "log_other_duration",
    "partner_speech_fraction",
    "run",
    "time_within_run",
)
COMPOSITION_COLUMNS = (
    "partner_only_fraction",
    "self_only_fraction",
    "both_speakers_fraction",
    "neither_speaker_fraction",
)
TIER_SPLIT_PATTERN = re.compile(r"^\s*item\s*\[\d+\]:", re.MULTILINE)
NAME_PATTERN = re.compile(r'^\s*name\s*=\s*"([^"]*)"', re.MULTILINE)
INTERVAL_PATTERN = re.compile(
    r"intervals\s*\[(\d+)\]:\s*xmin\s*=\s*([\d.eE+-]+)\s*"
    r"xmax\s*=\s*([\d.eE+-]+)\s*text\s*=\s*\"([^\"]*)\"",
    re.DOTALL,
)


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def read_json_list(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, str) or not value.strip():
        return []
    parsed = json.loads(value)
    if not isinstance(parsed, list):
        raise ValueError("Expected a JSON list")
    return [dict(item) for item in parsed]


def merge_intervals(intervals: Iterable[tuple[float, float]], tolerance: float = 1e-12) -> list[tuple[float, float]]:
    ordered = sorted((float(start), float(stop)) for start, stop in intervals if float(stop) > float(start))
    merged: list[list[float]] = []
    for start, stop in ordered:
        if not merged or start > merged[-1][1] + tolerance:
            merged.append([start, stop])
        else:
            merged[-1][1] = max(merged[-1][1], stop)
    return [(start, stop) for start, stop in merged]


def clip_intervals(
    intervals: Iterable[tuple[float, float]], window_start: float, window_stop: float
) -> list[tuple[float, float]]:
    return merge_intervals(
        (max(window_start, start), min(window_stop, stop))
        for start, stop in intervals
        if min(window_stop, stop) > max(window_start, start)
    )


def interval_duration(intervals: Iterable[tuple[float, float]]) -> float:
    return float(sum(stop - start for start, stop in intervals))


def intersection_duration(
    left: Sequence[tuple[float, float]], right: Sequence[tuple[float, float]]
) -> float:
    i = j = 0
    total = 0.0
    while i < len(left) and j < len(right):
        total += max(0.0, min(left[i][1], right[j][1]) - max(left[i][0], right[j][0]))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return float(total)


def composition_from_intervals(
    self_intervals: Sequence[tuple[float, float]],
    partner_intervals: Sequence[tuple[float, float]],
    window_duration: float,
) -> dict[str, float]:
    self_duration = interval_duration(self_intervals)
    partner_duration = interval_duration(partner_intervals)
    both = intersection_duration(self_intervals, partner_intervals)
    self_only = self_duration - both
    partner_only = partner_duration - both
    neither = window_duration - self_only - partner_only - both
    values = np.asarray([partner_only, self_only, both, neither], dtype=float)
    values[np.abs(values) < 1e-12] = 0.0
    if np.any(values < -1e-9) or not np.isclose(values.sum(), window_duration, atol=1e-9):
        raise ValueError("Invalid four-state interval composition")
    return {
        "partner_speech_fraction": partner_duration / window_duration,
        "self_speech_fraction": self_duration / window_duration,
        "partner_only_fraction": values[0] / window_duration,
        "self_only_fraction": values[1] / window_duration,
        "both_speakers_fraction": values[2] / window_duration,
        "neither_speaker_fraction": values[3] / window_duration,
    }


def event_type_group(event_type: str) -> str:
    return event_type if event_type in {"FPP", "SPP"} else "MISC/other"


def exact_contiguous_union(
    intervals: Sequence[Mapping[str, Any]], onset: float, offset: float, tolerance: float
) -> bool:
    if not intervals:
        return False
    ordered = sorted(intervals, key=lambda row: (float(row["onset_s"]), float(row["offset_s"])))
    return (
        abs(float(ordered[0]["onset_s"]) - onset) <= tolerance
        and abs(float(ordered[-1]["offset_s"]) - offset) <= tolerance
        and all(
            abs(float(right["onset_s"]) - float(left["offset_s"])) <= tolerance
            for left, right in zip(ordered, ordered[1:])
        )
    )


def classify_partner_speech_act(
    *,
    mapping_status: str,
    overlap_geometry: str,
    candidate_event_types: Sequence[str],
    clock_status: str,
    fragments_exactly_tile: bool,
) -> tuple[str, str, bool]:
    groups = {event_type_group(str(value)) for value in candidate_event_types if str(value)}
    if clock_status == "not_exact":
        if fragments_exactly_tile and groups:
            category = next(iter(groups)) if len(groups) == 1 else "Mixed"
            return category, (
                "exact_contiguous_fragment_reconstruction"
                if len(groups) == 1
                else "exact_contiguous_fragments_cross_top_level_groups"
            ), True
        return "Unknown/unresolved", "unresolved_clock_or_fragment_correspondence", False
    if clock_status == "annotation_file_unavailable" or mapping_status == "annotation_file_unavailable":
        return "Unknown/unresolved", "missing_annotation_file", False
    accepted = mapping_status == "exact" or (
        mapping_status == "overlap_unique" and overlap_geometry == "action_contains_ipu"
    )
    if accepted:
        if len(groups) != 1:
            raise ValueError("Accepted partner action mapping does not have exactly one top-level group")
        return next(iter(groups)), "original_unique_unambiguous_assignment", False
    if mapping_status in {"overlap_ambiguous", "ambiguous_exact"}:
        if not groups:
            return "Unknown/unresolved", "ambiguous_without_resolved_labels", False
        if len(groups) == 1:
            return next(iter(groups)), "multiple_valid_annotations_unanimous_top_level_group", False
        return "Mixed", "distinct_top_level_groups_within_selected_partner_ipu", False
    if mapping_status == "unmatched_unannotated":
        return "Unknown/unresolved", "present_file_genuinely_unannotated", False
    if mapping_status == "overlap_unique" and overlap_geometry == "ipu_contains_action":
        return "Unknown/unresolved", "boundary_containment_ipu_contains_action", False
    if mapping_status == "overlap_unique" and overlap_geometry == "partial_overlap":
        return "Unknown/unresolved", "boundary_partial_overlap", False
    return "Unknown/unresolved", "other_join_or_mapping_failure", False


def _read_textgrid(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-16", "utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode TextGrid: {path}")


def textgrid_ipu_intervals(path: Path, speaker_letter: str) -> list[dict[str, Any]]:
    text = _read_textgrid(path)
    wanted = f"ipu-{speaker_letter}"
    for chunk in TIER_SPLIT_PATTERN.split(text):
        match = NAME_PATTERN.search(chunk)
        if match and " ".join(match.group(1).strip().split()).lower() == wanted.lower():
            return [
                {
                    "interval_index": int(index),
                    "onset_s": float(onset),
                    "offset_s": float(offset),
                    "raw_label": label,
                }
                for index, onset, offset, label in INTERVAL_PATTERN.findall(chunk)
            ]
    return []


def subject_speaker_letter(subject_id: str, dyad_id: str) -> str:
    subject_number = int(subject_id.split("-")[-1])
    dyad_number = int(dyad_id.split("-")[-1])
    expected = 2 * dyad_number - 1 if subject_number % 2 else 2 * dyad_number
    if subject_number != expected:
        raise ValueError(f"Subject/dyad role mismatch: {subject_id}, {dyad_id}")
    return "A" if subject_number % 2 else "B"


def verify_step1(config: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    path = Path(config["paths"]["step1_manifest"])
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if source_root := config["paths"].get("source_release_root"):
        from turntaking.release.contract import verify_source_product
        manifest_hash = verify_source_product(Path(source_root), "step1", path)
        if manifest.get("issue_count") != 0:
            raise ValueError("The rebuilt Step 1 manifest has unresolved input issues")
    else:
        repository = Path(manifest["repository"])
        pinned = config["authoritative_step1"]
        committed = subprocess.run(
            ["git", "-C", str(repository), "show", f"{pinned['commit']}:{pinned['manifest_repository_path']}"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout
        if committed != path.read_bytes():
            raise ValueError("Step 1 manifest differs from its pinned commit blob")
        manifest_hash = hashlib.sha256(committed).hexdigest()
    reference = pd.read_csv(path.parent / "reference_files.csv", keep_default_na=False)
    row = reference.loc[reference["key"] == "epoch_manifest:paired_event_metadata_csv"]
    if len(row) != 1:
        raise ValueError("Step 1 metadata reference is not unique")
    checks = []
    for key, source, expected in (
        ("step1_manifest", path, manifest_hash),
        ("canonical_metadata", Path(row.iloc[0]["path"]), str(row.iloc[0]["actual_sha256"])),
    ):
        actual = sha256_file(source)
        checks.append({"key": key, "path": str(source), "expected_sha256": expected, "actual_sha256": actual, "verified": actual == expected})
    if not all(item["verified"] for item in checks):
        raise ValueError("Step 1 authoritative hash verification failed")
    return manifest, checks


def load_ipu_sources(
    metadata: pd.DataFrame, duration_s: float
) -> tuple[
    dict[str, list[tuple[float, float]]],
    dict[str, list[tuple[float, float]]],
    pd.DataFrame,
]:
    paths = sorted(set(metadata["self_annotation_path"].astype(str)) | set(metadata["partner_annotation_path"].astype(str)))
    intervals: dict[str, list[tuple[float, float]]] = {}
    raw_intervals: dict[str, list[tuple[float, float]]] = {}
    records = []
    path_identity: dict[str, tuple[str, int]] = {}
    for row in metadata.itertuples(index=False):
        path_identity[str(row.self_annotation_path)] = (str(row.subject_id), int(row.run))
        path_identity[str(row.partner_annotation_path)] = (str(row.partner_subject_id), int(row.run))
    for value in paths:
        path = Path(value)
        frame = pd.read_csv(path)
        if not {"start", "end"}.issubset(frame.columns):
            raise ValueError(f"IPU source lacks start/end columns: {path}")
        raw = [(float(start), float(stop)) for start, stop in frame[["start", "end"]].itertuples(index=False, name=None)]
        if not all(np.isfinite([start, stop]).all() and 0 <= start < stop <= duration_s + 1e-9 for start, stop in raw):
            raise ValueError(f"Invalid IPU source bounds: {path}")
        merged = merge_intervals(raw)
        raw_intervals[value] = raw
        intervals[value] = merged
        subject, run = path_identity[value]
        records.append(
            {
                "subject_id": subject,
                "run": run,
                "path": value,
                "sha256": sha256_file(path),
                "source_rows": len(frame),
                "merged_intervals": len(merged),
                "first_speech_onset_s": min((start for start, _ in merged), default=np.nan),
                "last_speech_offset_s": max((stop for _, stop in merged), default=np.nan),
                "coverage_start_s": 0.0,
                "coverage_stop_s": duration_s,
                "clock": "run-relative seconds",
                "coverage_status": "complete_nominal_240s_run",
            }
        )
    return intervals, raw_intervals, pd.DataFrame(records)


def verify_selected_ipu_alignment(
    metadata: pd.DataFrame,
    raw_sources: Mapping[str, Sequence[tuple[float, float]]],
    tolerance: float,
) -> pd.DataFrame:
    records = []
    for row in metadata.itertuples(index=False):
        roles = (
            (
                "self",
                str(row.subject_id),
                str(row.self_ipu_id),
                str(row.self_annotation_path),
                float(row.self_onset_s),
                float(row.self_offset_s),
            ),
            (
                "selected_partner",
                str(row.partner_subject_id),
                str(row.selected_partner_ipu_id),
                str(row.partner_annotation_path),
                float(row.partner_onset_s),
                float(row.partner_offset_s),
            ),
        )
        for role, subject, ipu_id, path, onset, offset in roles:
            exact_count = sum(
                abs(source_onset - onset) <= tolerance
                and abs(source_offset - offset) <= tolerance
                for source_onset, source_offset in raw_sources[path]
            )
            records.append(
                {
                    "event_id": row.event_id,
                    "role": role,
                    "subject_id": subject,
                    "run": int(row.run),
                    "ipu_id": ipu_id,
                    "source_path": path,
                    "onset_s": onset,
                    "offset_s": offset,
                    "exact_source_interval_count": exact_count,
                    "clock_alignment_status": "exact" if exact_count == 1 else "not_exact",
                }
            )
    result = pd.DataFrame(records)
    if not result["exact_source_interval_count"].eq(1).all():
        raise ValueError("Canonical self or selected-partner IPU does not exactly match its IPU source")
    return result


def build_partner_mapping(
    metadata: pd.DataFrame,
    event_join: pd.DataFrame,
    units: pd.DataFrame,
    clock: pd.DataFrame,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    ordered = event_join.set_index("event_id").loc[metadata["event_id"]].reset_index()
    for column in ("partner_subject_id", "dyad_id", "run", "selected_partner_ipu_id"):
        left = metadata[column].astype(str).reset_index(drop=True)
        right = ordered[column].astype(str).reset_index(drop=True)
        if not left.equals(right):
            raise ValueError(f"Audited partner mapping differs from canonical {column}")
    for column in ("partner_onset_s", "partner_offset_s"):
        if not np.allclose(metadata[column], ordered[column], atol=0.0, rtol=0.0):
            raise ValueError(f"Audited partner mapping differs from canonical {column}")
    partner_clock = clock.loc[clock["role"] == "partner"].set_index("event_id").loc[metadata["event_id"]]
    unit_groups = {
        (str(subject), int(run)): frame.sort_values(["onset_s", "offset_s", "interval_index"])
        for (subject, run), frame in units.groupby(["subject_id", "run"], sort=False)
    }
    tolerance = float(config["speech_act"]["exact_tolerance_s"])
    overlap_tolerance = float(config["speech_act"]["positive_overlap_tolerance_s"])
    anais_root = Path(config["paths"]["anais_root"])
    records = []
    for canonical, audited, clock_row in zip(metadata.to_dict("records"), ordered.to_dict("records"), partner_clock.to_dict("records")):
        onset = float(canonical["partner_onset_s"])
        offset = float(canonical["partner_offset_s"])
        subject = str(canonical["partner_subject_id"])
        dyad = str(canonical["dyad_id"])
        run = int(canonical["run"])
        speaker = subject_speaker_letter(subject, dyad)
        textgrid = anais_root / f"{dyad}_run-{run}_combined.TextGrid"
        all_overlaps = []
        for row in unit_groups.get((subject, run), pd.DataFrame()).to_dict("records"):
            overlap = max(0.0, min(offset, float(row["offset_s"])) - max(onset, float(row["onset_s"])))
            if overlap > overlap_tolerance:
                all_overlaps.append(
                    {
                        "annotation_id": row["annotation_id"],
                        "onset_s": float(row["onset_s"]),
                        "offset_s": float(row["offset_s"]),
                        "raw_label": "" if pd.isna(row["raw_label"]) else str(row["raw_label"]),
                        "parser_normalized_label": "" if pd.isna(row["parser_normalized_label"]) else str(row["parser_normalized_label"]),
                        "event_type": "" if pd.isna(row["event_type"]) else str(row["event_type"]),
                        "overlap_s": overlap,
                    }
                )
        candidates = read_json_list(audited.get("partner_act_candidate_annotations_json"))
        candidate_types = [
            str(item.get("raw_label", "")).split("_")[0]
            for item in candidates
            if str(item.get("raw_label", ""))
        ]
        clock_status = str(clock_row["ipu_clock_status"])
        fragments: list[dict[str, Any]] = []
        fragments_exact = False
        if clock_status == "not_exact" and textgrid.is_file():
            fragments = [
                item
                for item in textgrid_ipu_intervals(textgrid, speaker)
                if min(offset, float(item["offset_s"])) - max(onset, float(item["onset_s"])) > overlap_tolerance
            ]
            fragments_exact = exact_contiguous_union(fragments, onset, offset, tolerance) and all(
                not str(item["raw_label"]) for item in fragments
            )
        category, reason, reconstructed = classify_partner_speech_act(
            mapping_status=str(audited["partner_act_mapping_status"]),
            overlap_geometry="" if pd.isna(audited["partner_act_overlap_geometry"]) else str(audited["partner_act_overlap_geometry"]),
            candidate_event_types=candidate_types,
            clock_status=clock_status,
            fragments_exactly_tile=fragments_exact,
        )
        records.append(
            {
                "event_id": canonical["event_id"],
                "dyad_id": dyad,
                "run": run,
                "partner_subject_id": subject,
                "partner_speaker_letter": speaker,
                "source_recording": str(textgrid),
                "source_recording_exists": textgrid.is_file(),
                "source_recording_sha256": sha256_file(textgrid) if textgrid.is_file() else "",
                "selected_partner_ipu_id": canonical["selected_partner_ipu_id"],
                "selected_partner_onset_s": onset,
                "selected_partner_offset_s": offset,
                "partner_mapping_status": audited["partner_act_mapping_status"],
                "partner_overlap_geometry": audited["partner_act_overlap_geometry"],
                "partner_ipu_clock_status": clock_status,
                "contributing_annotation_intervals_json": json.dumps(all_overlaps, ensure_ascii=False, separators=(",", ":")),
                "contributing_labelled_candidates_json": json.dumps(candidates, ensure_ascii=False, separators=(",", ":")),
                "original_labels_json": json.dumps([item.get("raw_label", "") for item in candidates], ensure_ascii=False),
                "candidate_event_types_json": json.dumps(candidate_types),
                "clock_fragments_json": json.dumps(fragments, ensure_ascii=False, separators=(",", ":")),
                "clock_fragments_exactly_tile_selected_partner_ipu": fragments_exact,
                "partner_speech_act": category,
                "partner_speech_act_mapping_reason": reason,
                "contiguous_fragment_reconstruction_applied": reconstructed,
            }
        )
    result = pd.DataFrame(records)
    if set(result["partner_speech_act"]) - set(ACT_LEVELS):
        raise ValueError("Unexpected partner speech-act category")
    return result


def build_occupancy(
    metadata: pd.DataFrame,
    sources: Mapping[str, list[tuple[float, float]]],
    config: Mapping[str, Any],
) -> pd.DataFrame:
    denominator = float(config["occupancy"]["denominator_s"])
    records = []
    for row in metadata.itertuples(index=False):
        stop = float(row.self_onset_s)
        start = stop - denominator
        self_path = str(row.self_annotation_path)
        partner_path = str(row.partner_annotation_path)
        available = self_path in sources and partner_path in sources and start >= 0 and stop <= float(config["expected"]["conversation_duration_s"])
        record: dict[str, Any] = {
            "event_id": row.event_id,
            "window_start_s": start,
            "window_stop_s": stop,
            "window_interval": "left_closed_right_open",
            "self_ipu_source": self_path,
            "partner_ipu_source": partner_path,
            "source_clock": "run-relative seconds",
            "occupancy_resolution": config["occupancy"]["operational_resolution"],
            "occupancy_available": available,
            "occupancy_unavailable_reason": "" if available else "source_coverage_unavailable",
        }
        if available:
            self_intervals = clip_intervals(sources[self_path], start, stop)
            partner_intervals = clip_intervals(sources[partner_path], start, stop)
            composition = composition_from_intervals(self_intervals, partner_intervals, denominator)
            record.update(composition)
            record["self_intervals_in_window_json"] = json.dumps(self_intervals, separators=(",", ":"))
            record["partner_intervals_in_window_json"] = json.dumps(partner_intervals, separators=(",", ":"))
        else:
            record.update({name: np.nan for name in ("partner_speech_fraction", "self_speech_fraction", *COMPOSITION_COLUMNS)})
            record["self_intervals_in_window_json"] = "[]"
            record["partner_intervals_in_window_json"] = "[]"
        records.append(record)
    return pd.DataFrame(records)


def design_matrix(data: pd.DataFrame, numeric: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    components = [np.ones((len(data), 1), dtype=float)]
    names = ["Intercept"]
    for column in numeric:
        components.append(pd.to_numeric(data[column], errors="raise").to_numpy(float)[:, None])
        names.append(column)
    category = data["partner_speech_act"].astype(str).to_numpy()
    for level in ACT_LEVELS[1:]:
        components.append((category == level).astype(float)[:, None])
        names.append(f"partner_speech_act[T.{level}]")
    return np.hstack(components), names


def standardize_continuous(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = data[["event_id", "partner_speech_act"]].copy()
    records = []
    for column in CONTINUOUS_TERMS:
        values = pd.to_numeric(data[column], errors="raise").to_numpy(float)
        mean = float(values.mean())
        sd = float(values.std(ddof=0))
        if sd == 0:
            raise ValueError(f"Constant continuous covariate: {column}")
        output[f"z_{column}"] = (values - mean) / sd
        records.append({"column": column, "mean": mean, "population_sd": sd, "ddof": 0, "purpose": "descriptive diagnostics only"})
    return output, pd.DataFrame(records)


def vif_table(matrix: np.ndarray, names: Sequence[str]) -> pd.DataFrame:
    predictors = matrix[:, 1:]
    rows = []
    for index, name in enumerate(names[1:]):
        y = predictors[:, index]
        others = np.delete(predictors, index, axis=1)
        fitted = np.column_stack([np.ones(len(y)), others])
        beta = np.linalg.lstsq(fitted, y, rcond=None)[0]
        residual = y - fitted @ beta
        denominator = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum(residual**2)) / denominator if denominator > 0 else math.nan
        rows.append({"column": name, "r_squared_against_other_predictors": r2, "vif": 1.0 / (1.0 - r2) if r2 < 1 else math.inf})
    return pd.DataFrame(rows)


def gvif_table(matrix: np.ndarray, names: Sequence[str]) -> pd.DataFrame:
    predictors = matrix[:, 1:]
    correlation = np.corrcoef(predictors, rowvar=False)
    terms: dict[str, list[int]] = {name: [i] for i, name in enumerate(names[1:]) if not name.startswith("partner_speech_act[")}
    terms["partner_speech_act"] = [i for i, name in enumerate(names[1:]) if name.startswith("partner_speech_act[")]
    all_indices = list(range(predictors.shape[1]))
    sign_all, logdet_all = np.linalg.slogdet(correlation)
    if sign_all <= 0:
        raise ValueError("Predictor correlation matrix is not positive definite")
    rows = []
    for term, indices in terms.items():
        complement = [index for index in all_indices if index not in indices]
        _, log_a = np.linalg.slogdet(correlation[np.ix_(indices, indices)])
        _, log_b = np.linalg.slogdet(correlation[np.ix_(complement, complement)])
        gvif = float(np.exp(log_a + log_b - logdet_all))
        df = len(indices)
        rows.append({"term": term, "df": df, "gvif": gvif, "gvif_adjusted": gvif ** (1.0 / (2.0 * df))})
    return pd.DataFrame(rows)


def relationship_tables(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = (("partner_speech_fraction", "latency"), ("partner_speech_fraction", "other_duration"))
    overall = []
    within = []
    for left, right in pairs:
        x = data[left].to_numpy(float)
        y = data[right].to_numpy(float)
        overall.append({"left": left, "right": right, "n": len(data), "pearson_r": stats.pearsonr(x, y).statistic, "spearman_rho": stats.spearmanr(x, y).statistic})
        for subject, frame in data.groupby("subject_id", sort=True):
            xx = frame[left].to_numpy(float)
            yy = frame[right].to_numpy(float)
            within.append(
                {
                    "subject_id": subject,
                    "left": left,
                    "right": right,
                    "n": len(frame),
                    "pearson_r": stats.pearsonr(xx, yy).statistic if np.std(xx) > 0 and np.std(yy) > 0 else np.nan,
                    "spearman_rho": stats.spearmanr(xx, yy).statistic if np.unique(xx).size > 1 and np.unique(yy).size > 1 else np.nan,
                }
            )
    return pd.DataFrame(overall), pd.DataFrame(within)


def partition_diagnostics(data: pd.DataFrame) -> pd.DataFrame:
    records = []
    target_numeric = {
        "duration": ("latency", "log_other_duration", "partner_speech_fraction", "run", "time_within_run"),
        "latency": ("log_self_duration", "log_other_duration", "partner_speech_fraction", "run", "time_within_run"),
    }
    for subject, participant in data.groupby("subject_id", sort=True):
        runs = sorted(participant["run"].astype(int).unique())
        for outer in runs:
            partitions = [("outer_training", (outer,), participant.loc[participant["run"] != outer], participant.loc[participant["run"] == outer])]
            partitions.extend(
                (
                    "inner_training",
                    (outer, inner),
                    participant.loc[~participant["run"].isin((outer, inner))],
                    participant.loc[participant["run"] == inner],
                )
                for inner in runs
                if inner != outer
            )
            for partition_type, excluded, training, evaluation in partitions:
                training_levels = set(training["partner_speech_act"].astype(str))
                evaluation_levels = set(evaluation["partner_speech_act"].astype(str))
                missing = sorted(set(ACT_LEVELS) - training_levels)
                unseen = sorted(evaluation_levels - training_levels)
                for target, numeric in target_numeric.items():
                    matrix, columns = design_matrix(training, numeric)
                    rank = int(np.linalg.matrix_rank(matrix))
                    present_levels = [level for level in ACT_LEVELS if level in training_levels]
                    adaptive_reference = (
                        "FPP" if "FPP" in present_levels else present_levels[0]
                    )
                    adaptive_parts = [
                        np.ones((len(training), 1), dtype=float),
                        training[list(numeric)].to_numpy(float),
                    ]
                    adaptive_names = ["Intercept", *numeric]
                    for level in present_levels:
                        if level == adaptive_reference:
                            continue
                        adaptive_parts.append(
                            (training["partner_speech_act"].astype(str).to_numpy() == level)
                            .astype(float)[:, None]
                        )
                        adaptive_names.append(f"partner_speech_act[T.{level}]")
                    adaptive_matrix = np.hstack(adaptive_parts)
                    adaptive_rank = int(np.linalg.matrix_rank(adaptive_matrix))
                    records.append(
                        {
                            "subject_id": subject,
                            "target": target,
                            "partition_type": partition_type,
                            "outer_test_run": outer,
                            "inner_validation_run": excluded[1] if len(excluded) == 2 else "",
                            "training_runs": "|".join(map(str, sorted(set(runs) - set(excluded)))),
                            "training_events": len(training),
                            "evaluation_events": len(evaluation),
                            "training_categories": json.dumps(sorted(training_levels)),
                            "missing_training_categories": json.dumps(missing),
                            "unseen_evaluation_categories": json.dumps(unseen),
                            "design_columns": len(columns),
                            "design_rank": rank,
                            "full_rank": rank == len(columns),
                            "proposed_reference": adaptive_reference,
                            "proposed_category_term_omitted_as_constant": len(present_levels) == 1,
                            "proposed_design_columns": len(adaptive_names),
                            "proposed_design_rank": adaptive_rank,
                            "proposed_design_full_rank": adaptive_rank == len(adaptive_names),
                            "estimable_under_proposed_rule": not unseen
                            and adaptive_rank == len(adaptive_names),
                            **{f"training_{level.replace('/', '_').replace(' ', '_')}": int((training["partner_speech_act"] == level).sum()) for level in ACT_LEVELS},
                        }
                    )
    return pd.DataFrame(records)


def plot_composition(summary: Mapping[str, float], config: Mapping[str, Any], output_root: Path) -> list[Path]:
    labels = ("Partner only", "Self only", "Both", "Neither")
    keys = COMPOSITION_COLUMNS
    colors = config["figure"]["colors"]
    color_values = [colors["partner_only"], colors["self_only"], colors["both"], colors["neither"]]
    values = [float(summary[key]) for key in keys]
    fig, ax = plt.subplots(figsize=(float(config["figure"]["width_inches"]), float(config["figure"]["height_inches"])))
    left = 0.0
    for label, value, color in zip(labels, values, color_values):
        ax.barh([0], [value], left=left, color=color, edgecolor="white", linewidth=1.0, label=label)
        if value >= 0.07:
            ax.text(left + value / 2, 0, f"{100 * value:.1f}%", ha="center", va="center", fontsize=8, color="white" if color != colors["neither"] else "black")
        left += value
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel("Fraction of the 2 s pre-onset window")
    ax.set_title("Pre-onset speaker composition (equal participant weighting)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncols=4, frameon=False, fontsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.37)
    base = output_root / "pre_onset_epoch_composition_equal_participant_v1"
    paths = [base.with_suffix(suffix) for suffix in (".svg", ".pdf", ".png")]
    fig.savefig(paths[0], bbox_inches="tight", pad_inches=0.03)
    fig.savefig(paths[1], bbox_inches="tight", pad_inches=0.03)
    fig.savefig(paths[2], dpi=int(config["figure"]["dpi"]), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return paths


def run(config_path: Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    output_root = Path(config["paths"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    manifest, step1_checks = verify_step1(config)
    metadata = pd.read_csv(config["paths"]["canonical_metadata"], low_memory=False)
    expected = config["expected"]
    observed = {
        "events": len(metadata),
        "participants": metadata["subject_id"].nunique(),
        "participant_runs": len(metadata[["subject_id", "run"]].drop_duplicates()),
        "dyads": metadata["dyad_id"].nunique(),
    }
    if observed != {key: int(expected[key]) for key in observed}:
        raise ValueError(f"Canonical cohort differs from contract: {observed}")
    if metadata["event_id"].duplicated().any():
        raise ValueError("Canonical event IDs are duplicated")

    event_join = pd.read_csv(config["paths"]["stream_b_event_join"], low_memory=False)
    units = pd.read_csv(config["paths"]["stream_b_annotation_units"], low_memory=False, keep_default_na=False)
    clock = pd.read_csv(config["paths"]["stream_b_ipu_clock"], low_memory=False)
    textgrid_inventory = pd.read_csv(config["paths"]["stream_b_textgrid_inventory"])
    textgrid_hash_checks = []
    for row in textgrid_inventory.itertuples(index=False):
        path = Path(row.textgrid_path)
        actual = sha256_file(path) if path.is_file() else ""
        textgrid_hash_checks.append(
            {
                "textgrid_path": str(path),
                "expected_sha256": str(row.textgrid_sha256),
                "actual_sha256": actual,
                "verified": actual == str(row.textgrid_sha256),
            }
        )
    textgrid_hash_checks_frame = pd.DataFrame(textgrid_hash_checks)
    if len(textgrid_hash_checks_frame) != 120 or not textgrid_hash_checks_frame["verified"].all():
        raise ValueError("Current ANAIS TextGrids differ from the audited Stream B inventory")
    textgrid_hash_checks_frame.to_csv(output_root / "anais_textgrid_hash_verification.csv", index=False)
    partner_mapping = build_partner_mapping(metadata, event_join, units, clock, config)
    self_mapping = pd.read_csv(config["paths"]["stream_d_self_mapping"], low_memory=False)
    if self_mapping["event_id"].astype(str).tolist() != metadata["event_id"].astype(str).tolist():
        raise ValueError("Existing self speech-act mapping does not preserve canonical order")

    ipu_sources, raw_ipu_sources, source_inventory = load_ipu_sources(
        metadata, float(expected["conversation_duration_s"])
    )
    selected_ipu_alignment = verify_selected_ipu_alignment(
        metadata, raw_ipu_sources, float(config["speech_act"]["exact_tolerance_s"])
    )
    occupancy = build_occupancy(metadata, ipu_sources, config)
    if occupancy["event_id"].tolist() != metadata["event_id"].tolist() or partner_mapping["event_id"].tolist() != metadata["event_id"].tolist():
        raise ValueError("Derived metadata does not preserve canonical event order")
    complete = occupancy["occupancy_available"].astype(bool)
    composition_sum = occupancy[list(COMPOSITION_COLUMNS)].sum(axis=1)
    equality_error = np.abs(
        occupancy["partner_speech_fraction"]
        - occupancy["partner_only_fraction"]
        - occupancy["both_speakers_fraction"]
    )
    if not np.allclose(composition_sum[complete], 1.0, atol=1e-10) or not np.allclose(equality_error[complete], 0.0, atol=1e-10):
        raise ValueError("Composition identities failed")

    final = metadata.copy()
    final["self_speech_act"] = self_mapping["self_act_group"].astype(str)
    final["self_speech_act_mapping_reason"] = self_mapping["self_act_group_assignment_reason"].astype(str)
    final["partner_speech_act"] = partner_mapping["partner_speech_act"]
    final["partner_speech_act_mapping_reason"] = partner_mapping["partner_speech_act_mapping_reason"]
    occupancy_columns = [column for column in occupancy.columns if column != "event_id"]
    for column in occupancy_columns:
        final[column] = occupancy[column].to_numpy()
    if final["event_id"].tolist() != metadata["event_id"].tolist() or len(final) != len(metadata):
        raise ValueError("Final event metadata changed canonical event identity or order")

    final.to_csv(output_root / "final_partner_control_event_metadata_12017.csv", index=False)
    partner_mapping.to_csv(output_root / "partner_speech_act_mapping_provenance.csv", index=False)
    occupancy.to_csv(output_root / "event_interval_and_occupancy_provenance.csv", index=False)
    source_inventory.to_csv(output_root / "speech_interval_source_files.csv", index=False)
    selected_ipu_alignment.to_csv(output_root / "selected_ipu_source_clock_alignment.csv", index=False)

    category_counts = (
        final.groupby("partner_speech_act", sort=False, observed=False)
        .agg(events=("event_id", "size"), participants=("subject_id", "nunique"), participant_runs=("run", "size"))
        .reset_index()
    )
    category_counts["participant_runs"] = [
        final.loc[final["partner_speech_act"] == category, ["subject_id", "run"]].drop_duplicates().shape[0]
        for category in category_counts["partner_speech_act"]
    ]
    category_counts.to_csv(output_root / "partner_speech_act_category_counts.csv", index=False)
    category_by_subject_run = (
        final.groupby(["subject_id", "dyad_id", "run", "partner_speech_act"], observed=False)
        .size().rename("events").reset_index()
    )
    category_by_subject_run.to_csv(output_root / "partner_speech_act_counts_by_participant_run.csv", index=False)

    run_summary = final.groupby(["subject_id", "dyad_id", "run"], sort=True)[list(COMPOSITION_COLUMNS) + ["partner_speech_fraction", "self_speech_fraction"]].mean().reset_index()
    run_summary.insert(3, "events", final.groupby(["subject_id", "dyad_id", "run"], sort=True).size().to_numpy())
    participant_summary = final.groupby(["subject_id", "dyad_id"], sort=True)[list(COMPOSITION_COLUMNS) + ["partner_speech_fraction", "self_speech_fraction"]].mean().reset_index()
    participant_summary.insert(2, "events", final.groupby(["subject_id", "dyad_id"], sort=True).size().to_numpy())
    equal_participant = {column: float(participant_summary[column].mean()) for column in list(COMPOSITION_COLUMNS) + ["partner_speech_fraction", "self_speech_fraction"]}
    run_summary.to_csv(output_root / "occupancy_summary_by_participant_run.csv", index=False)
    participant_summary.to_csv(output_root / "occupancy_summary_by_participant.csv", index=False)
    write_json(output_root / "composition_equal_participant_summary.json", equal_participant)
    figure_paths = plot_composition(equal_participant, config, output_root)

    unstandardized = final[["event_id", "subject_id", "dyad_id", "partner_speech_act", *CONTINUOUS_TERMS]].copy()
    unstandardized.to_csv(output_root / "unstandardized_model_covariates.csv", index=False)
    standardized, scaling = standardize_continuous(final)
    standardized.to_csv(output_root / "diagnostic_standardized_covariates.csv", index=False)
    scaling.to_csv(output_root / "diagnostic_standardization_constants.csv", index=False)
    raw_matrix, design_columns = design_matrix(final, CONTINUOUS_TERMS)
    standardized_for_design = final.copy()
    for column in CONTINUOUS_TERMS:
        standardized_for_design[column] = standardized[f"z_{column}"]
    standardized_matrix, standardized_columns = design_matrix(standardized_for_design, CONTINUOUS_TERMS)
    if design_columns != standardized_columns:
        raise ValueError("Raw and standardized diagnostic design columns differ")
    np.savez_compressed(
        output_root / "fixed_effect_design_matrices.npz",
        unstandardized=raw_matrix,
        diagnostic_standardized=standardized_matrix,
        columns=np.asarray(design_columns),
        event_ids=final["event_id"].astype(str).to_numpy(),
    )
    design_summary = {
        "formula": config["model"]["formula"],
        "rows": len(final),
        "columns": design_columns,
        "shape": list(raw_matrix.shape),
        "rank_unstandardized": int(np.linalg.matrix_rank(raw_matrix)),
        "rank_diagnostic_standardized": int(np.linalg.matrix_rank(standardized_matrix)),
        "condition_number_unstandardized": float(np.linalg.cond(raw_matrix)),
        "condition_number_diagnostic_standardized": float(np.linalg.cond(standardized_matrix)),
        "constant_columns": [name for index, name in enumerate(design_columns[1:], start=1) if np.ptp(raw_matrix[:, index]) == 0],
        "run_is_numeric": True,
        "self_speech_act_in_base_controls": False,
    }
    design_summary["full_rank"] = design_summary["rank_unstandardized"] == raw_matrix.shape[1]
    write_json(output_root / "fixed_effect_design_diagnostics.json", design_summary)
    vif = vif_table(standardized_matrix, design_columns)
    gvif = gvif_table(standardized_matrix, design_columns)
    vif.to_csv(output_root / "vif_diagnostics.csv", index=False)
    gvif.to_csv(output_root / "gvif_diagnostics.csv", index=False)
    overall_relationships, within_relationships = relationship_tables(final)
    overall_relationships.to_csv(output_root / "covariate_relationships_overall.csv", index=False)
    within_relationships.to_csv(output_root / "covariate_relationships_within_participant.csv", index=False)

    partitions = partition_diagnostics(final)
    partitions.to_csv(output_root / "decoding_partition_diagnostics.csv", index=False)
    partition_summary = (
        partitions.groupby(["target", "partition_type"], sort=True)
        .agg(
            partitions=("subject_id", "size"),
            full_rank=("full_rank", "sum"),
            partitions_missing_categories=("missing_training_categories", lambda x: int(sum(value != "[]" for value in x))),
            partitions_unseen_evaluation_categories=("unseen_evaluation_categories", lambda x: int(sum(value != "[]" for value in x))),
            fixed_schema_rank_deficient=("full_rank", lambda x: int((~x.astype(bool)).sum())),
            proposed_rule_rank_deficient=("proposed_design_full_rank", lambda x: int((~x.astype(bool)).sum())),
            estimable_under_proposed_rule=("estimable_under_proposed_rule", "sum"),
        ).reset_index()
    )
    partition_summary.to_csv(output_root / "decoding_partition_summary.csv", index=False)

    input_paths = [
        Path(config["paths"][key])
        for key in (
            "canonical_metadata", "stream_b_event_join", "stream_b_annotation_units", "stream_b_ipu_clock",
            "stream_b_textgrid_inventory", "stream_b_provenance", "stream_b_mapping_code", "stream_d_self_mapping",
            "stream_d_classification_code", "decoder_exclusion_manifest",
        )
    ]
    input_hashes = pd.DataFrame(
        [{"path": str(path), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)} for path in input_paths]
    )
    input_hashes.to_csv(output_root / "input_hashes.csv", index=False)

    category_dict = dict(zip(category_counts["partner_speech_act"], category_counts["events"]))
    unresolved_coverage = int((~complete).sum())
    readiness = {
        "partner_speech_act": {
            "status": "ready_with_explicit_unknown_category",
            "ready": True,
            "complete_exhaustive_category_rows": int(final["partner_speech_act"].notna().sum()),
            "unknown_unresolved_rows": int((final["partner_speech_act"] == "Unknown/unresolved").sum()),
        },
        "partner_speech_fraction": {
            "status": "ready" if unresolved_coverage == 0 else "unavailable_source_coverage_present",
            "ready": unresolved_coverage == 0,
            "available_rows": int(complete.sum()),
            "unavailable_rows": unresolved_coverage,
        },
    }
    handoff = {
        "version": config["version"],
        "created_at": datetime.now(UTC).isoformat(),
        "step1_manifest": str(config["paths"]["step1_manifest"]),
        "step1_manifest_sha256": sha256_file(Path(config["paths"]["step1_manifest"])),
        "step1_commit": config["authoritative_step1"]["commit"],
        "event_metadata": str((output_root / "final_partner_control_event_metadata_12017.csv").resolve()),
        "event_metadata_sha256": sha256_file(output_root / "final_partner_control_event_metadata_12017.csv"),
        "events": len(final),
        "event_order_sha256": hashlib.sha256("\n".join(final["event_id"].astype(str)).encode()).hexdigest(),
        "category_levels": list(ACT_LEVELS),
        "category_reference": config["speech_act"]["reference"],
        "category_counts": category_dict,
        "occupancy_definition": config["occupancy"],
        "fixed_effect_formula": config["model"]["formula"],
        "run_is_numeric": True,
        "self_speech_act_retained_but_not_in_base_controls": True,
        "composition_fractions_descriptive_only": True,
        "readiness": readiness,
        "decoding_handling_rule": {
            "unseen_in_evaluation": "mark fold non-estimable and report; never merge categories",
            "single_training_category": "omit the categorical term as constant for that fold and record the omission; never relabel or merge",
            "absent_in_training_and_evaluation": "omit only the unsupported all-zero contrast for that fold and record the omission; never merge categories",
            "reference_if_fpp_absent": "use the first present frozen level as a recorded fold-local coding reference; category semantics remain unchanged",
            "transformations": "fit within training partition only",
        },
        "neural_models_fitted": False,
        "trfs_or_epochs_regenerated": False,
    }
    write_json(output_root / "partner_control_handoff.json", handoff)

    within_summary = (
        within_relationships.groupby(["left", "right"], sort=True)
        .agg(participants=("subject_id", "size"), median_pearson_r=("pearson_r", "median"), mean_pearson_r=("pearson_r", "mean"), median_spearman_rho=("spearman_rho", "median"))
        .reset_index()
    )
    report = f"""# Final partner-control metadata verification

Status: **complete**

- Canonical identity: {len(final):,} ordered unique events, {observed['participants']} participants, {observed['participant_runs']} participant-runs, and {observed['dyads']} dyads; no event was removed or reordered.
- Partner speech act: {category_dict}. The selected canonical partner IPU was retained; ANAIS `full_data.csv` pairing and nearest-label fallbacks were not used. Unknown/unresolved remains an explicit missing-information category.
- Source identity: all {len(textgrid_hash_checks_frame)} available ANAIS TextGrid hashes match the audited Stream B inventory; all 24,034 canonical self/selected-partner IPU boundaries exactly match their recorded IPU CSV source interval.
- Partner speech fraction: {int(complete.sum()):,}/{len(final):,} available, {unresolved_coverage} unavailable. It is IPU-based occupancy over `[self_onset - 2 s, self_onset)`, including overlap and any short internal pauses implicit in whole-IPU spans.
- Composition identity: maximum absolute four-state sum error {float(np.max(np.abs(composition_sum[complete] - 1.0))):.3g}; maximum absolute partner fraction identity error {float(np.max(equality_error[complete])):.3g}.
- Equal-participant composition: partner only {equal_participant['partner_only_fraction']:.4f}, self only {equal_participant['self_only_fraction']:.4f}, both {equal_participant['both_speakers_fraction']:.4f}, neither {equal_participant['neither_speaker_fraction']:.4f}.
- Fixed design: rank {design_summary['rank_unstandardized']}/{raw_matrix.shape[1]}, raw condition number {design_summary['condition_number_unstandardized']:.3g}, diagnostic-standardized condition number {design_summary['condition_number_diagnostic_standardized']:.3g}, constant columns {design_summary['constant_columns']}.
- Maximum column VIF: {float(vif['vif'].max()):.3f}; partner speech-act adjusted GVIF: {float(gvif.loc[gvif['term'] == 'partner_speech_act', 'gvif_adjusted'].iloc[0]):.3f}.
- Decoding partitions: {len(partitions):,} target-specific outer/inner training diagnostics. The fixed five-level schema has {int((~partitions['full_rank']).sum())} rank-deficient designs because of absent/constant category columns. After the recorded no-merging handling rule, {int((~partitions['proposed_design_full_rank']).sum())} designs remain rank deficient and {int((~partitions['estimable_under_proposed_rule']).sum())} partitions remain non-estimable ({int(partitions['unseen_evaluation_categories'].ne('[]').sum())} because evaluation contains a category unseen in training).
- No LMM, decoding model, null distribution, TRF, or epoch was fitted or regenerated.

The overall and within-participant correlation tables, full partition ledger, source hashes, mapping provenance, interval unions, and readiness states are saved beside this report.
"""
    (output_root / "VERIFICATION_REPORT.md").write_text(report, encoding="utf-8")

    verification = {
        "status": "complete",
        "counts": observed,
        "step1_hash_checks": step1_checks,
        "anais_textgrids_hash_verified": int(textgrid_hash_checks_frame["verified"].sum()),
        "canonical_event_order_preserved": True,
        "duplicate_event_ids": 0,
        "category_counts": category_dict,
        "occupancy_available": int(complete.sum()),
        "occupancy_unavailable": unresolved_coverage,
        "composition_max_sum_error": float(np.max(np.abs(composition_sum[complete] - 1.0))),
        "partner_fraction_identity_max_error": float(np.max(equality_error[complete])),
        "equal_participant_composition": equal_participant,
        "design": design_summary,
        "vif_max": float(vif["vif"].max()),
        "partner_speech_act_adjusted_gvif": float(gvif.loc[gvif["term"] == "partner_speech_act", "gvif_adjusted"].iloc[0]),
        "relationships_overall": overall_relationships.to_dict("records"),
        "relationships_within_participant_summary": within_summary.to_dict("records"),
        "decoding_partition_summary": partition_summary.to_dict("records"),
        "readiness": readiness,
        "figure_files": [str(path) for path in figure_paths],
        "guards": config["guards"],
    }
    write_json(output_root / "verification.json", verification)

    artifact_hashes = {
        path.name: sha256_file(path)
        for path in sorted(output_root.iterdir())
        if path.is_file() and path.name != "provenance.json"
    }
    write_json(
        output_root / "provenance.json",
        {
            "analysis": "final eLife partner-control metadata preparation",
            "version": config["version"],
            "created_at": datetime.now(UTC).isoformat(),
            "repository_worktree": str(Path.cwd()),
            "configuration": str(config_path.resolve()),
            "configuration_sha256": sha256_file(config_path),
            "authoritative_step1_manifest": str(config["paths"]["step1_manifest"]),
            "source_arrays_copied": False,
            "neural_models_fitted": False,
            "artifact_sha256": artifact_hashes,
            "software": {"python": os.sys.version, "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        },
    )
    return verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    verification = run(args.config)
    print(json.dumps({key: verification[key] for key in ("status", "counts", "category_counts", "occupancy_available", "design", "readiness")}, indent=2))


if __name__ == "__main__":
    main()
