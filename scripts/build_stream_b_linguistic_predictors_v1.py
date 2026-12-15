#!/usr/bin/env python3
"""Build and audit Stream-B linguistic predictors without reading EEG data."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import scipy
import stanza
from stanza.pipeline.core import DownloadMethod
import yaml

from turntaking.revision.stream_b_linguistic_predictors import (
    CONTENT_UPOS,
    NONLEXICAL_KINDS,
    assign_intervals_to_ipus,
    assign_turn_units,
    centred_correlations,
    complete_surprisal_summary,
    content_word_count,
    dependency_links_from_words,
    dependency_summary,
    design_diagnostics,
    exact_source_lookup,
    interval_key,
    map_char_span_to_piece,
    render_turn,
    sha256_file,
    split_pos_tags,
)


FEATURES = [
    "log_self_duration",
    "content_word_count",
    "total_surprisal",
    "mean_surprisal",
    "first_lexical_word_surprisal",
    "mean_dependency_length",
]
CANDIDATES = FEATURES[1:]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/revision/stream_b_linguistic_predictors_v1.yaml"),
    )
    parser.add_argument(
        "--refresh-saved-report",
        action="store_true",
        help="Refresh only the report, provenance timestamp, and output checksums of a completed package.",
    )
    return parser.parse_args()


def atomic_csv(frame: pd.DataFrame, path: Path, *, sep: str = ",") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, sep=sep)
    os.replace(temporary, path)


def atomic_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def git_value(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def ipu_table(path: Path, subject_id: str, run: int) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False)
    frame = frame.rename(columns={"start": "start", "end": "end"}).copy()
    frame.insert(
        0,
        "ipu_id",
        [f"{subject_id}:run-{run}:ipu-{index + 1:05d}" for index in range(len(frame))],
    )
    return frame


def source_paths(config: dict[str, Any], subject_id: str, run: int) -> dict[str, Path]:
    inputs = config["inputs"]
    return {
        "pos": Path(inputs["pos_root"]) / f"{subject_id}_run-{run}_pos.csv",
        "ipu": Path(inputs["ipu_root"]) / f"{subject_id}_run-{run}_ipu.csv",
        "lm": Path(inputs["lm_event_root"])
        / f"{subject_id}_ses-01_task-conversation_run-{run}_desc-lmSurprisal_features.tsv",
    }


def load_source_alignment(
    config: dict[str, Any],
    subject_id: str,
    run: int,
    self_ipus: pd.DataFrame,
    turn_lookup: dict[str, int],
) -> tuple[pd.DataFrame, dict[str, int]]:
    paths = source_paths(config, subject_id, run)
    pos = pd.read_csv(
        paths["pos"],
        header=None,
        names=["tier", "start", "end", "source_upos", "source_word"],
        keep_default_na=False,
    )
    pos.insert(0, "source_pos_row_number", np.arange(1, len(pos) + 1))
    lm = pd.read_csv(paths["lm"], sep="\t", keep_default_na=False)
    lm["end"] = pd.to_numeric(lm["onset"]) + pd.to_numeric(lm["duration"])
    lm["_key"] = [interval_key(a, b) for a, b in zip(lm["onset"], lm["end"], strict=True)]
    duplicate_keys = int(lm["_key"].duplicated(keep=False).sum())
    by_key = {key: group for key, group in lm.groupby("_key", sort=False)}

    joined_rows: list[dict[str, Any]] = []
    matched_lm_ids: set[str] = set()
    for source in pos.itertuples(index=False):
        key = interval_key(source.start, source.end)
        matches = by_key.get(key)
        record = source._asdict()
        record.update(
            {
                "subject_id": subject_id,
                "run": int(run),
                "pos_interval_key": f"{key[0]:.6f}|{key[1]:.6f}",
                "lm_alignment_status": "no_exact_interval_match",
                "source_interval_id": "",
                "lm_token_id": "",
                "lm_word": "",
                "token_kind": "",
                "rendered_pieces_json": "[]",
                "surprisal": np.nan,
                "source_lm_row_number": np.nan,
            }
        )
        if matches is not None and len(matches) == 1:
            lm_row = matches.iloc[0]
            record.update(
                {
                    "lm_alignment_status": "exact_interval_unique",
                    "source_interval_id": str(lm_row["source_interval_id"]),
                    "lm_token_id": str(lm_row["lm_token_id"]),
                    "lm_word": str(lm_row["word"]),
                    "token_kind": str(lm_row["token_kind"]),
                    "rendered_pieces_json": str(lm_row["rendered_pieces_json"]),
                    "surprisal": pd.to_numeric(lm_row["surprisal"], errors="coerce"),
                    "source_lm_row_number": int(lm_row["source_row_number"]),
                }
            )
            matched_lm_ids.add(str(lm_row["source_interval_id"]))
        elif matches is not None:
            record["lm_alignment_status"] = "multiple_exact_interval_matches"
        joined_rows.append(record)

    unmatched_renderable_lm = lm.loc[
        ~lm["source_interval_id"].astype(str).isin(matched_lm_ids)
        & ~lm["token_kind"].isin(NONLEXICAL_KINDS)
    ].copy()
    for lm_row in unmatched_renderable_lm.itertuples(index=False):
        key = interval_key(lm_row.onset, lm_row.end)
        joined_rows.append(
            {
                "source_pos_row_number": np.nan,
                "tier": "",
                "start": float(lm_row.onset),
                "end": float(lm_row.end),
                "source_upos": "",
                "source_word": str(lm_row.word),
                "subject_id": subject_id,
                "run": int(run),
                "pos_interval_key": f"{key[0]:.6f}|{key[1]:.6f}",
                "lm_alignment_status": "lm_only_no_pos_interval",
                "source_interval_id": str(lm_row.source_interval_id),
                "lm_token_id": str(lm_row.lm_token_id),
                "lm_word": str(lm_row.word),
                "token_kind": str(lm_row.token_kind),
                "rendered_pieces_json": str(lm_row.rendered_pieces_json),
                "surprisal": pd.to_numeric(lm_row.surprisal, errors="coerce"),
                "source_lm_row_number": int(lm_row.source_row_number),
            }
        )
    aligned = assign_intervals_to_ipus(
        pd.DataFrame(joined_rows),
        self_ipus,
        tolerance_s=float(config["alignment"]["ipu_containment_tolerance_s"]),
    )
    aligned["turn_index"] = aligned["ipu_id"].map(turn_lookup)
    aligned["pos_tag_units"] = aligned["source_upos"].map(lambda value: len(split_pos_tags(value)))
    aligned["content_tag_units"] = aligned["source_upos"].map(
        lambda value: content_word_count([value])
    )
    aligned["lexical_score_eligible"] = (
        aligned["token_kind"].isin({"lexical", "underscore_multiword"})
        & aligned["rendered_pieces_json"].ne("[]")
    )
    aligned["parse_eligible"] = (
        ~aligned["token_kind"].isin(NONLEXICAL_KINDS)
        & aligned["rendered_pieces_json"].ne("[]")
        & aligned["ipu_id"].ne("")
        & aligned["turn_index"].notna()
    )
    diagnostics = {
        "pos_rows": int(len(pos)),
        "lm_rows": int(len(lm)),
        "lm_duplicate_interval_rows": duplicate_keys,
        "pos_exact_lm_rows": int(
            (aligned["source_pos_row_number"].notna() & aligned["lm_alignment_status"].eq("exact_interval_unique")).sum()
        ),
        "pos_unmatched_rows": int(
            (aligned["source_pos_row_number"].notna() & aligned["lm_alignment_status"].ne("exact_interval_unique")).sum()
        ),
        "pos_unmatched_nonmarker_rows": int(
            (
                aligned["source_pos_row_number"].notna()
                &
                aligned["lm_alignment_status"].ne("exact_interval_unique")
                & ~aligned["source_upos"].isin(["#", "*", "@"])
            ).sum()
        ),
        "lm_unmatched_renderable_rows": int(len(unmatched_renderable_lm)),
    }
    return aligned, diagnostics


def parse_turns(
    pipeline: stanza.Pipeline,
    aligned: pd.DataFrame,
    *,
    subject_id: str,
    run: int,
    bulk_documents: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sources = aligned.loc[aligned["parse_eligible"]].copy()
    metadata: list[dict[str, Any]] = []
    for turn_index, group in sources.groupby("turn_index", sort=True):
        text, pieces = render_turn(group)
        if not text:
            continue
        metadata.append(
            {
                "turn_index": int(turn_index),
                "turn_unit_id": f"{subject_id}:run-{run}:turn-{int(turn_index):05d}",
                "text": text,
                "pieces": pieces,
                "source_ipus": "|".join(sorted(set(group["ipu_id"].astype(str)))),
                "source_intervals": int(len(group)),
                "rendered_pieces": int(len(pieces)),
            }
        )

    word_rows: list[dict[str, Any]] = []
    token_rows: list[dict[str, Any]] = []
    for chunk_start in range(0, len(metadata), bulk_documents):
        chunk = metadata[chunk_start : chunk_start + bulk_documents]
        documents = pipeline.bulk_process([item["text"] for item in chunk])
        for item, document in zip(chunk, documents, strict=True):
            sentence_counter = 0
            for sentence in document.sentences:
                sentence_counter += 1
                for token in sentence.tokens:
                    piece, mapping_status = map_char_span_to_piece(
                        int(token.start_char), int(token.end_char), item["pieces"]
                    )
                    token_id = "-".join(map(str, token.id))
                    token_rows.append(
                        {
                            "subject_id": subject_id,
                            "run": int(run),
                            "turn_unit_id": item["turn_unit_id"],
                            "sentence_index": sentence_counter,
                            "stanza_token_id": token_id,
                            "stanza_token_text": token.text,
                            "start_char": int(token.start_char),
                            "end_char": int(token.end_char),
                            "stanza_word_count": int(len(token.words)),
                            "mwt_expanded": bool(len(token.words) > 1),
                            "source_piece_id": "" if piece is None else piece.piece_id,
                            "source_interval_id": "" if piece is None else piece.source_interval_id,
                            "ipu_id": "" if piece is None else piece.ipu_id,
                            "stanza_source_mapping_status": mapping_status,
                        }
                    )
                    for word in token.words:
                        word_rows.append(
                            {
                                "subject_id": subject_id,
                                "run": int(run),
                                "turn_unit_id": item["turn_unit_id"],
                                "sentence_index": sentence_counter,
                                "stanza_token_id": token_id,
                                "word_id": int(word.id),
                                "word_text": word.text,
                                "lemma": word.lemma,
                                "stanza_upos": word.upos,
                                "stanza_xpos": word.xpos,
                                "head_id": int(word.head),
                                "deprel": word.deprel,
                                "source_piece_id": "" if piece is None else piece.piece_id,
                                "source_interval_id": "" if piece is None else piece.source_interval_id,
                                "ipu_id": "" if piece is None else piece.ipu_id,
                                "stanza_source_mapping_status": mapping_status,
                                "mwt_expanded": bool(len(token.words) > 1),
                            }
                        )
    words = pd.DataFrame(word_rows)
    tokens = pd.DataFrame(token_rows)
    links = dependency_links_from_words(words)
    turn_table = pd.DataFrame(
        [
            {
                "subject_id": subject_id,
                "run": int(run),
                "turn_unit_id": item["turn_unit_id"],
                "turn_index": item["turn_index"],
                "source_ipus": item["source_ipus"],
                "source_intervals": item["source_intervals"],
                "rendered_pieces": item["rendered_pieces"],
                "rendered_text": item["text"],
            }
            for item in metadata
        ]
    )
    return tokens, words, links, turn_table


def feature_rows_for_events(
    events: pd.DataFrame,
    aligned: pd.DataFrame,
    words: pd.DataFrame,
    links: pd.DataFrame,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for event in events.itertuples(index=False):
        ipu_id = str(event.self_ipu_id)
        pos_rows = aligned.loc[aligned["ipu_id"].eq(ipu_id)]
        lexical = pos_rows.loc[pos_rows["lexical_score_eligible"]]
        score = complete_surprisal_summary(lexical)
        dependency = dependency_summary(links, ipu_id)
        stanza_subset = words.loc[words.get("ipu_id", pd.Series(dtype=str)).astype(str).eq(ipu_id)]
        rendered_piece_count = int(
            sum(
                len(json.loads(str(value)))
                for value in lexical["rendered_pieces_json"]
            )
        )
        alignment_failures = int(
            (
                ~pos_rows["source_upos"].isin(["#", "*", "@"])
                & pos_rows["lm_alignment_status"].ne("exact_interval_unique")
            ).sum()
        )
        output.append(
            {
                **event._asdict(),
                "content_word_count": (
                    int(pos_rows["content_tag_units"].sum()) if alignment_failures == 0 else np.nan
                ),
                **score,
                **dependency,
                "total_lexical_words": rendered_piece_count,
                "pos_syntactic_tag_units": int(pos_rows["pos_tag_units"].sum()),
                "pos_source_rows": int(len(pos_rows)),
                "pos_coverage": 1.0 if alignment_failures == 0 else np.nan,
                "stanza_syntactic_words": int(len(stanza_subset)),
                "stanza_mwt_words": int(stanza_subset.get("mwt_expanded", pd.Series(dtype=bool)).sum()),
                "source_alignment_failures": alignment_failures,
                "alignment_status": "ok" if alignment_failures == 0 else "unresolved_source_alignment",
                "content_word_count_status": "ok" if alignment_failures == 0 else "pos_alignment_unresolved",
            }
        )
    return output


def coverage_tables(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    status_columns = {
        "log_self_duration": None,
        "content_word_count": "content_word_count_status",
        "total_surprisal": "surprisal_status",
        "mean_surprisal": "surprisal_status",
        "first_lexical_word_surprisal": "surprisal_status",
        "mean_dependency_length": "dependency_status",
    }
    overall: list[dict[str, Any]] = []
    reasons: list[dict[str, Any]] = []
    by_run: list[dict[str, Any]] = []
    for feature, status_column in status_columns.items():
        finite = np.isfinite(pd.to_numeric(features[feature], errors="coerce"))
        overall.append(
            {
                "feature": feature,
                "events_total": int(len(features)),
                "events_available": int(finite.sum()),
                "events_missing": int((~finite).sum()),
                "participants_with_any": int(features.loc[finite, "subject_id"].nunique()),
                "runs_with_any": int(features.loc[finite, ["subject_id", "run"]].drop_duplicates().shape[0]),
            }
        )
        if status_column is not None:
            missing = features.loc[~finite]
            for reason, group in missing.groupby(status_column, dropna=False, observed=True):
                reasons.append(
                    {
                        "feature": feature,
                        "missingness_reason": str(reason),
                        "events": int(len(group)),
                        "participants": int(group["subject_id"].nunique()),
                        "participant_runs": int(group[["subject_id", "run"]].drop_duplicates().shape[0]),
                    }
                )
        for (subject_id, run), group in features.groupby(["subject_id", "run"], sort=True):
            available = np.isfinite(pd.to_numeric(group[feature], errors="coerce"))
            by_run.append(
                {
                    "feature": feature,
                    "subject_id": subject_id,
                    "run": int(run),
                    "events_total": int(len(group)),
                    "events_available": int(available.sum()),
                    "events_missing": int((~available).sum()),
                }
            )
    return pd.DataFrame(overall), pd.DataFrame(reasons), pd.DataFrame(by_run)


def distribution_table(features: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for feature in FEATURES:
        values = pd.to_numeric(features[feature], errors="coerce")
        finite = values[np.isfinite(values)]
        participant_sd = features.assign(_value=values).groupby("subject_id")["_value"].std()
        row = {
            "feature": feature,
            "n": int(len(finite)),
            "missing": int(values.isna().sum()),
            "zeros": int(np.isclose(finite, 0).sum()),
            "mean": float(finite.mean()),
            "sd": float(finite.std(ddof=1)),
            "min": float(finite.min()),
            "q01": float(finite.quantile(0.01)),
            "q25": float(finite.quantile(0.25)),
            "median": float(finite.median()),
            "q75": float(finite.quantile(0.75)),
            "q99": float(finite.quantile(0.99)),
            "max": float(finite.max()),
            "participants_with_within_variation": int((participant_sd > 0).sum()),
            "participants_with_values": int(participant_sd.notna().sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def rank_table(features: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    levels = list(config["design_audit"]["speech_act_levels"])
    common = list(config["design_audit"]["common_numeric_controls"])
    models = [("duration_only", None)] + [(f"duration_plus_{candidate}", candidate) for candidate in CANDIDATES]
    common_complete = features[FEATURES].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    models.append(("all_candidates_common_complete", "__all__"))
    rows: list[dict[str, Any]] = []
    for model, candidate in models:
        continuous = common + ["log_self_duration"]
        if candidate == "__all__":
            continuous += CANDIDATES
            mask = common_complete.copy()
        elif candidate is not None:
            continuous += [candidate]
            mask = np.isfinite(pd.to_numeric(features[candidate], errors="coerce"))
        else:
            mask = pd.Series(True, index=features.index)
        mask &= features[continuous].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
        mask &= features["self_act_group"].isin(levels)
        subset = features.loc[mask].copy()
        numeric = subset[continuous].astype(float)
        numeric = (numeric - numeric.mean()) / numeric.std(ddof=0).replace(0, np.nan)
        dummies = pd.get_dummies(
            pd.Categorical(subset["self_act_group"], categories=levels),
            prefix="self_act",
            dtype=float,
        ).drop(columns=["self_act_FPP"])
        matrix = np.column_stack([np.ones(len(subset)), numeric.to_numpy(), dummies.to_numpy()])
        diagnostics = design_diagnostics(matrix)
        rows.append(
            {
                "model": model,
                "candidate": "" if candidate is None else candidate,
                **diagnostics,
                "participants": int(subset["subject_id"].nunique()),
                "participant_runs": int(subset[["subject_id", "run"]].drop_duplicates().shape[0]),
                "design_columns": "|".join(["intercept"] + continuous + list(dummies.columns)),
            }
        )
    return pd.DataFrame(rows)


def report_text(
    config: dict[str, Any],
    features: pd.DataFrame,
    coverage: pd.DataFrame,
    missing: pd.DataFrame,
    matched: pd.DataFrame,
    runs: pd.DataFrame,
    ranks: pd.DataFrame,
) -> str:
    common = int(features[FEATURES].apply(pd.to_numeric, errors="coerce").notna().all(axis=1).sum())
    crossing = int(features["crossing_ipu_dependency_links"].sum())
    within = int(features["within_ipu_dependency_links"].sum())
    crossing_percent = 100.0 * crossing / (within + crossing) if within + crossing else np.nan
    lm_only = int(runs["lm_unmatched_renderable_rows"].sum())
    pooled_content_total = features[["content_word_count", "total_surprisal"]].corr(method="pearson").iloc[0, 1]
    centred_for_key = features[["subject_id", "content_word_count", "total_surprisal"]].copy()
    centred_for_key[["content_word_count", "total_surprisal"]] = centred_for_key.groupby(
        "subject_id", observed=True
    )[["content_word_count", "total_surprisal"]].transform(lambda values: values - values.mean())
    centred_content_total = centred_for_key[["content_word_count", "total_surprisal"]].corr(
        method="pearson"
    ).iloc[0, 1]
    all_full_rank = bool(ranks["full_column_rank"].all())
    maximum_condition = float(ranks["condition_number"].max())
    return f"""# {config['version']}

## Scope and frozen support

This package is a metadata-only construction and feasibility audit. It contains no EEG values, TRF refits, or EEG model fits. The event table preserves all **{len(features):,}** unique retained events in their original order, covering **{features['subject_id'].nunique()}** participants and **{features[['subject_id', 'run']].drop_duplicates().shape[0]}** participant-runs.

## Frozen definitions

- Content-word count is the number of source POS tag units in `{', '.join(sorted(CONTENT_UPOS))}`; `AUX` is excluded. Slash-delimited POS sequences are expanded, while a single tag on an underscore expression remains one source tag unit.
- Surprisal uses the Claire-Mistral regenerated **annotation surprisal** in natural-log units. Total and mean are emitted only when every eligible timed lexical annotation has a finite score; first surprisal requires one unambiguous earliest lexical annotation. Literal `nan` and source `y'` remain ordinary lexical strings. Nonlexical markers and punctuation-only annotations are excluded.
- The frozen LM assigns one joint annotation score to an underscore multiword expression. Its pieces are retained in the alignment table, but the score is not deaggregated or invented. Accordingly, “word score” here follows the regenerated contract's timed annotation unit.
- Dependency length is the mean absolute head-dependent distance in punctuation-excluded Stanza word positions within the parsed sentence, restricted to links whose head and dependent both map to the self IPU. Root and punctuation links are excluded; no eligible link yields missing, not zero.

## Alignment and parsing

All nonmarker source POS intervals matched the regenerated LM table by exact six-decimal interval identity in the {len(runs)} inspected participant-runs. The unmatched POS intervals are silence rows only. Conversely, **{lm_only}** regenerated lexical LM intervals (literal source `nan`) have no POS row; their valid surprisal and parse tokens are retained, while content-word count is explicitly unavailable for the affected IPUs. There is no nearest-token fallback.

No compatible saved dependency parses were available. French Stanza **{config['stanza']['runtime_version']}** was therefore run with the pinned Rhapsodie charlm POS/dependency packages and resource manifest **{config['stanza']['resources_version']}**. The deterministic input is each maximal same-speaker turn block obtained from chronological source IPU onsets. Runs and speakers remain separate; each IPU is not forced to be a sentence. Stanza may split sentences within a turn block. Contractions and multiword tokens are traced from each Stanza word through character spans to the frozen LM rendered piece, timed annotation, and IPU.

Across retained event IPUs, the parser found {within:,} eligible within-IPU links and {crossing:,} eligible links whose dependent is inside an IPU and head is in a different IPU ({crossing_percent:.2f}% of eligible dependent links). Crossing links are reported separately but never reconnected or used in the primary mean.

## Coverage

| Candidate | Available events | Missing events |
|---|---:|---:|
""" + "\n".join(
        f"| {row.feature} | {int(row.events_available):,} | {int(row.events_missing):,} |"
        for row in coverage.itertuples(index=False)
    ) + f"""

The common complete-case set across duration and all five added candidates contains **{common:,}** events. Candidate-specific matched counts are in `audit/matched_sample_counts.csv`; no event is discarded from the event-level feature table because another feature is missing.

## Feasibility recommendation

All audited designs are full column rank: **{all_full_rank}**; the largest standardised-design condition number is **{maximum_condition:.2f}**. Content-word count and total surprisal are strongly related (pooled Pearson r = **{pooled_content_total:.3f}**; within-participant-centred r = **{centred_content_total:.3f}**), so their coefficients should not be treated as interchangeable evidence even though the proposed separate candidate models are numerically feasible. Full Pearson and Spearman tables are saved for pooled and participant-centred values.

Use separate, candidate-specific duration-plus-candidate comparisons on their frozen matched rows, and use the common complete-case set only for a deliberately matched cross-candidate comparison. Preserve the five-category speech-act control and the existing common controls. Do not convert unavailable dependency or surprisal values to zero.

Conversational-fragment parsing remains an interpretive limitation: turn blocks are deterministic context units, not manually adjudicated sentences. Automatic dependency structure and the joint score assigned to underscore expressions should be treated as measurement limitations, not resolved by EEG-guided filtering.
"""


def output_checksum_table(output_root: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(output_root.rglob("*")):
        if path.is_file() and path.name != "output_checksums.csv":
            rows.append(
                {
                    "relative_path": str(path.relative_to(output_root)),
                    "sha256": sha256_file(path),
                    "bytes": int(path.stat().st_size),
                }
            )
    return pd.DataFrame(rows)


def refresh_saved_report(config: dict[str, Any], output_root: Path) -> None:
    if not (output_root / "COMPLETION.json").is_file():
        raise FileNotFoundError(f"Completed package not found: {output_root}")
    features = pd.read_csv(output_root / "features" / "event_linguistic_features_12017.csv")
    coverage = pd.read_csv(output_root / "audit" / "coverage_overall.csv")
    missing = pd.read_csv(output_root / "audit" / "missingness_reasons.csv")
    matched = pd.read_csv(output_root / "audit" / "matched_sample_counts.csv")
    runs = pd.read_csv(output_root / "audit" / "participant_run_alignment_summary.csv")
    ranks = pd.read_csv(output_root / "audit" / "design_rank_diagnostics.csv")
    atomic_text(
        report_text(config, features, coverage, missing, matched, runs, ranks),
        output_root / "report" / "REPORT.md",
    )
    provenance_path = output_root / "provenance" / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["saved_report_refreshed_utc"] = datetime.now(UTC).isoformat()
    provenance["saved_report_refresh_scope"] = "descriptive report and output checksums only; features/parses unchanged"
    atomic_json(provenance, provenance_path)
    atomic_csv(output_checksum_table(output_root), output_root / "provenance" / "output_checksums.csv")


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    output_root = Path(config["output_root"])
    if args.refresh_saved_report:
        refresh_saved_report(config, output_root)
        print(f"Refreshed saved report: {output_root}", flush=True)
        return
    if output_root.exists() and any(path.is_file() for path in output_root.rglob("*")):
        raise FileExistsError(f"Refusing to overwrite nonempty versioned output: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    for name in ("features", "alignment", "stanza_parses", "audit", "provenance", "report"):
        (output_root / name).mkdir(exist_ok=True)

    manifest_path = Path(config["inputs"]["event_manifest"])
    events = pd.read_csv(manifest_path, keep_default_na=False)
    expected = config["expected"]
    assert len(events) == int(expected["events"])
    assert events["event_id"].is_unique
    assert events["subject_id"].nunique() == int(expected["participants"])
    assert events[["subject_id", "run"]].drop_duplicates().shape[0] == int(expected["participant_runs"])

    stanza_root = Path(config["inputs"]["stanza_model_root"])
    packages = config["stanza"]["packages"]
    pipeline = stanza.Pipeline(
        lang=config["stanza"]["language"],
        dir=str(stanza_root),
        processors=config["stanza"]["processors"],
        package=packages,
        download_method=DownloadMethod.NONE,
        use_gpu=bool(config["stanza"]["use_gpu"]),
        verbose=False,
    )

    all_feature_rows: list[dict[str, Any]] = []
    all_source_alignment: list[pd.DataFrame] = []
    all_tokens: list[pd.DataFrame] = []
    all_words: list[pd.DataFrame] = []
    all_links: list[pd.DataFrame] = []
    all_turns: list[pd.DataFrame] = []
    run_diagnostics: list[dict[str, Any]] = []
    input_records: dict[str, dict[str, Any]] = {}

    input_records[str(manifest_path)] = {
        "path": str(manifest_path), "sha256": sha256_file(manifest_path), "role": "event_manifest"
    }
    lm_contract = Path(config["inputs"]["lm_contract"])
    input_records[str(lm_contract)] = {
        "path": str(lm_contract), "sha256": sha256_file(lm_contract), "role": "lm_contract"
    }

    groups = list(events.groupby(["subject_id", "run"], sort=False))
    for group_index, ((subject_id, run), run_events) in enumerate(groups, start=1):
        run = int(run)
        partner_subject = str(run_events.iloc[0]["partner_subject_id"])
        paths = source_paths(config, subject_id, run)
        partner_path = source_paths(config, partner_subject, run)["ipu"]
        for role, path in {**paths, "partner_ipu": partner_path}.items():
            if not path.is_file():
                raise FileNotFoundError(path)
            input_records[str(path)] = {
                "path": str(path), "sha256": sha256_file(path), "role": role
            }
        self_ipus = ipu_table(paths["ipu"], subject_id, run)
        partner_ipus = ipu_table(partner_path, partner_subject, run)
        source_event_ids = set(self_ipus["ipu_id"].astype(str))
        missing_event_ipus = sorted(set(run_events["self_ipu_id"].astype(str)) - source_event_ids)
        if missing_event_ipus:
            raise ValueError(f"Frozen event IPUs absent from source for {subject_id} run {run}: {missing_event_ipus[:3]}")
        turns = assign_turn_units(self_ipus, partner_ipus, subject_id=subject_id)
        turn_lookup = dict(zip(turns["ipu_id"], turns["turn_index"], strict=True))
        aligned, diagnostics = load_source_alignment(
            config, subject_id, run, self_ipus, turn_lookup
        )
        tokens, words, links, turn_table = parse_turns(
            pipeline,
            aligned,
            subject_id=subject_id,
            run=run,
            bulk_documents=int(config["stanza"]["bulk_documents"]),
        )
        all_feature_rows.extend(feature_rows_for_events(run_events, aligned, words, links))
        all_source_alignment.append(aligned)
        all_tokens.append(tokens)
        all_words.append(words)
        all_links.append(links)
        all_turns.append(turn_table)
        run_diagnostics.append(
            {
                "subject_id": subject_id,
                "partner_subject_id": partner_subject,
                "run": run,
                "frozen_events": int(len(run_events)),
                "turn_units": int(len(turn_table)),
                "stanza_tokens": int(len(tokens)),
                "stanza_words": int(len(words)),
                "dependency_links": int(len(links)),
                **diagnostics,
            }
        )
        print(
            f"[{group_index:03d}/{len(groups)}] {subject_id} run-{run}: "
            f"{len(run_events)} events, {len(words)} Stanza words",
            flush=True,
        )

    features = pd.DataFrame(all_feature_rows)
    if features["event_id"].tolist() != events["event_id"].tolist():
        raise AssertionError("Event identity/order changed during feature construction")
    source_alignment = pd.concat(all_source_alignment, ignore_index=True)
    stanza_tokens = pd.concat(all_tokens, ignore_index=True)
    stanza_words = pd.concat(all_words, ignore_index=True)
    dependency_links = pd.concat(all_links, ignore_index=True)
    turn_units = pd.concat(all_turns, ignore_index=True)
    run_table = pd.DataFrame(run_diagnostics)

    source_columns = [
        "subject_id", "run", "source_pos_row_number", "start", "end", "source_word",
        "source_upos", "pos_interval_key", "lm_alignment_status", "source_interval_id",
        "lm_token_id", "lm_word", "token_kind", "rendered_pieces_json", "surprisal",
        "source_lm_row_number", "ipu_id", "ipu_alignment_status", "turn_index",
        "pos_tag_units", "content_tag_units", "lexical_score_eligible", "parse_eligible",
    ]
    lookup_columns = [
        "subject_id", "run", "source_interval_id", "source_pos_row_number", "start", "end",
        "source_word", "source_upos", "lm_token_id", "lm_word", "token_kind", "surprisal", "ipu_id",
    ]
    source_lookup = exact_source_lookup(source_alignment, lookup_columns)
    token_alignment = stanza_words.merge(
        source_lookup,
        on=["subject_id", "run", "source_interval_id", "ipu_id"],
        how="left",
        validate="many_to_one",
    )

    atomic_csv(features, output_root / "features" / "event_linguistic_features_12017.csv")
    atomic_csv(source_alignment[source_columns], output_root / "alignment" / "source_pos_lm_ipu_alignment.tsv", sep="\t")
    atomic_csv(token_alignment, output_root / "alignment" / "token_alignment.tsv", sep="\t")
    atomic_csv(stanza_tokens, output_root / "stanza_parses" / "stanza_tokens.tsv", sep="\t")
    atomic_csv(stanza_words, output_root / "stanza_parses" / "stanza_words.tsv", sep="\t")
    atomic_csv(dependency_links, output_root / "stanza_parses" / "dependency_links.tsv", sep="\t")
    atomic_csv(turn_units, output_root / "stanza_parses" / "turn_units.tsv", sep="\t")
    atomic_csv(run_table, output_root / "audit" / "participant_run_alignment_summary.csv")

    coverage, missing, by_run = coverage_tables(features)
    distributions = distribution_table(features)
    correlations = centred_correlations(features, FEATURES)
    ranks = rank_table(features, config)
    matched_rows = []
    duration_ok = np.isfinite(pd.to_numeric(features["log_self_duration"], errors="coerce"))
    for candidate in CANDIDATES:
        mask = duration_ok & np.isfinite(pd.to_numeric(features[candidate], errors="coerce"))
        matched_rows.append(
            {
                "comparison": f"duration_plus_{candidate}",
                "events": int(mask.sum()),
                "participants": int(features.loc[mask, "subject_id"].nunique()),
                "participant_runs": int(features.loc[mask, ["subject_id", "run"]].drop_duplicates().shape[0]),
            }
        )
    common_mask = features[FEATURES].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    matched_rows.append(
        {
            "comparison": "all_candidates_common_complete",
            "events": int(common_mask.sum()),
            "participants": int(features.loc[common_mask, "subject_id"].nunique()),
            "participant_runs": int(features.loc[common_mask, ["subject_id", "run"]].drop_duplicates().shape[0]),
        }
    )
    matched = pd.DataFrame(matched_rows)
    participant_variation = []
    for feature in FEATURES:
        grouped = features.groupby("subject_id", observed=True)[feature]
        for subject_id, values in grouped:
            values = pd.to_numeric(values, errors="coerce")
            finite = values[np.isfinite(values)]
            participant_variation.append(
                {
                    "feature": feature,
                    "subject_id": subject_id,
                    "events_available": int(len(finite)),
                    "unique_values": int(finite.nunique()),
                    "within_subject_sd": float(finite.std(ddof=1)) if len(finite) > 1 else np.nan,
                    "has_within_subject_variation": bool(finite.nunique() > 1),
                }
            )
    extremes = []
    for feature in FEATURES:
        finite = features.loc[np.isfinite(pd.to_numeric(features[feature], errors="coerce"))]
        for direction, sample in (("lowest", finite.nsmallest(10, feature)), ("highest", finite.nlargest(10, feature))):
            for rank, row in enumerate(sample.itertuples(index=False), start=1):
                extremes.append(
                    {
                        "feature": feature, "direction": direction, "rank": rank,
                        "event_id": row.event_id, "subject_id": row.subject_id, "run": int(row.run),
                        "value": getattr(row, feature),
                    }
                )

    for frame, filename in (
        (coverage, "coverage_overall.csv"),
        (missing, "missingness_reasons.csv"),
        (by_run, "coverage_by_participant_run.csv"),
        (distributions, "feature_distributions.csv"),
        (correlations, "feature_correlations.csv"),
        (ranks, "design_rank_diagnostics.csv"),
        (matched, "matched_sample_counts.csv"),
        (pd.DataFrame(participant_variation), "within_participant_variation.csv"),
        (pd.DataFrame(extremes), "feature_extremes.csv"),
    ):
        atomic_csv(frame, output_root / "audit" / filename)

    model_records = []
    for path in sorted(stanza_root.rglob("*")):
        if path.is_file():
            model_records.append(
                {"path": str(path), "sha256": sha256_file(path), "bytes": int(path.stat().st_size)}
            )
    atomic_csv(pd.DataFrame(input_records.values()), output_root / "provenance" / "input_files.csv")
    atomic_csv(pd.DataFrame(model_records), output_root / "provenance" / "stanza_model_files.csv")
    shutil.copy2(args.config, output_root / "provenance" / args.config.name)
    provenance = {
        "created_utc": datetime.now(UTC).isoformat(),
        "version": config["version"],
        "repository": str(Path.cwd()),
        "git_head_before_commit": git_value(Path.cwd(), "rev-parse", "HEAD"),
        "git_status_short": git_value(Path.cwd(), "status", "--short"),
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "stanza_runtime": stanza.__version__,
        "stanza_configuration": config["stanza"],
        "events_sha256": sha256_file(manifest_path),
        "event_order_sha256": __import__("hashlib").sha256("\n".join(features["event_id"]).encode()).hexdigest(),
        "no_eeg_inputs_read": True,
    }
    atomic_json(provenance, output_root / "provenance" / "provenance.json")
    report = report_text(config, features, coverage, missing, matched, run_table, ranks)
    atomic_text(report, output_root / "report" / "REPORT.md")

    atomic_csv(output_checksum_table(output_root), output_root / "provenance" / "output_checksums.csv")
    atomic_json(
        {
            "status": "complete",
            "events": int(len(features)),
            "participants": int(features["subject_id"].nunique()),
            "participant_runs": int(features[["subject_id", "run"]].drop_duplicates().shape[0]),
            "common_complete_events": int(common_mask.sum()),
            "completed_utc": datetime.now(UTC).isoformat(),
        },
        output_root / "COMPLETION.json",
    )
    print(f"Complete: {output_root}", flush=True)


if __name__ == "__main__":
    main()
