"""Auditable linguistic predictors for the retained Stream-D EEG events.

The helpers in this module are intentionally independent of EEG values.  They
join frozen timed annotations by interval identity, preserve missingness, and
summarise Stanza dependencies without reconnecting words across sentence or
IPU boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


CONTENT_UPOS = frozenset({"NOUN", "PROPN", "VERB", "ADJ", "ADV"})
NONLEXICAL_KINDS = frozenset(
    {"nonlexical_silence", "nonlexical_noise", "nonlexical_laughter", "missing_text"}
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def interval_key(start: float, end: float, *, decimals: int = 6) -> tuple[float, float]:
    """Return the frozen interval identity used for POS-to-LM matching."""

    return round(float(start), decimals), round(float(end), decimals)


def split_pos_tags(value: str) -> list[str]:
    """Expand slash-delimited source POS tags into syntactic tag units."""

    return [part.strip().upper() for part in str(value).split("/") if part.strip()]


def content_word_count(pos_tags: Iterable[str]) -> int:
    """Count approved content tags; AUX is deliberately not a content tag."""

    return sum(tag in CONTENT_UPOS for value in pos_tags for tag in split_pos_tags(value))


def complete_surprisal_summary(
    rows: pd.DataFrame,
    *,
    score_column: str = "surprisal",
) -> dict[str, Any]:
    """Summarise lexical annotation scores with strict complete-score semantics.

    The regenerated LM contract defines one score per timed source annotation;
    underscore multiword annotations retain their joint score.  No finite-only
    partial sum or mean is produced.
    """

    if rows.empty:
        return {
            "total_surprisal": np.nan,
            "mean_surprisal": np.nan,
            "first_lexical_word_surprisal": np.nan,
            "lexical_score_units": 0,
            "scored_lexical_units": 0,
            "surprisal_status": "empty_lexical_ipu",
        }
    source_order = "source_row_number" if "source_row_number" in rows else "source_pos_row_number"
    ordered = rows.sort_values(["start", "end", source_order], kind="stable")
    scores = pd.to_numeric(ordered[score_column], errors="coerce").to_numpy(float)
    finite = np.isfinite(scores)
    result = {
        "lexical_score_units": int(len(scores)),
        "scored_lexical_units": int(finite.sum()),
    }
    if not finite.all():
        return {
            **result,
            "total_surprisal": np.nan,
            "mean_surprisal": np.nan,
            "first_lexical_word_surprisal": np.nan,
            "surprisal_status": "genuine_lexical_score_missing",
        }
    first_onset = float(ordered.iloc[0]["start"])
    first = ordered[np.isclose(ordered["start"].astype(float), first_onset, atol=1e-9, rtol=0)]
    first_value = float(scores[0]) if len(first) == 1 else np.nan
    return {
        **result,
        "total_surprisal": float(scores.sum()),
        "mean_surprisal": float(scores.mean()),
        "first_lexical_word_surprisal": first_value,
        "surprisal_status": "ok" if len(first) == 1 else "ambiguous_first_lexical_unit",
    }


def assign_intervals_to_ipus(
    intervals: pd.DataFrame,
    ipus: pd.DataFrame,
    *,
    tolerance_s: float = 1e-6,
) -> pd.DataFrame:
    """Assign fully contained timed intervals to exactly one source IPU."""

    assigned = intervals.copy()
    ipu_ids: list[str] = []
    statuses: list[str] = []
    for row in assigned.itertuples(index=False):
        start, end = float(row.start), float(row.end)
        matches = ipus.loc[
            (ipus["start"].astype(float) <= start + tolerance_s)
            & (ipus["end"].astype(float) >= end - tolerance_s)
        ]
        if len(matches) == 1:
            ipu_ids.append(str(matches.iloc[0]["ipu_id"]))
            statuses.append("exact_unique_containment")
        elif len(matches) == 0:
            ipu_ids.append("")
            statuses.append("no_containing_ipu")
        else:
            ipu_ids.append("")
            statuses.append("multiple_containing_ipus")
    assigned["ipu_id"] = ipu_ids
    assigned["ipu_alignment_status"] = statuses
    return assigned


def assign_turn_units(
    self_ipus: pd.DataFrame,
    partner_ipus: pd.DataFrame,
    *,
    subject_id: str,
) -> pd.DataFrame:
    """Assign IPUs to maximal same-speaker blocks in chronological onset order."""

    merged = pd.concat(
        [
            self_ipus.assign(_speaker=subject_id, _is_self=True),
            partner_ipus.assign(_speaker="partner", _is_self=False),
        ],
        ignore_index=True,
    ).sort_values(["start", "end", "_speaker"], kind="stable")
    turn = -1
    previous = None
    turn_ids: list[int] = []
    for speaker in merged["_speaker"].astype(str):
        if speaker != previous:
            turn += 1
            previous = speaker
        turn_ids.append(turn)
    merged["turn_index"] = turn_ids
    return merged.loc[merged["_is_self"], ["ipu_id", "turn_index"]].reset_index(drop=True)


@dataclass(frozen=True)
class SourcePiece:
    """One deterministic text span submitted to Stanza."""

    piece_id: str
    source_interval_id: str
    ipu_id: str
    text: str
    start_char: int
    end_char: int


def render_turn(rows: pd.DataFrame) -> tuple[str, list[SourcePiece]]:
    """Render LM-contract pieces for one speaker/run turn block."""

    parts: list[str] = []
    pieces: list[SourcePiece] = []
    cursor = 0
    source_order = "source_row_number" if "source_row_number" in rows else "source_pos_row_number"
    ordered = rows.sort_values(["start", "end", source_order], kind="stable")
    for source in ordered.itertuples(index=False):
        raw_pieces = json.loads(str(source.rendered_pieces_json))
        for piece_index, piece_value in enumerate(raw_pieces):
            piece = str(piece_value)
            if not piece:
                continue
            if parts:
                parts.append(" ")
                cursor += 1
            start = cursor
            parts.append(piece)
            cursor += len(piece)
            pieces.append(
                SourcePiece(
                    piece_id=f"{source.source_interval_id}:piece-{piece_index + 1}",
                    source_interval_id=str(source.source_interval_id),
                    ipu_id=str(source.ipu_id),
                    text=piece,
                    start_char=start,
                    end_char=cursor,
                )
            )
    return "".join(parts), pieces


def map_char_span_to_piece(
    start_char: int,
    end_char: int,
    pieces: Sequence[SourcePiece],
) -> tuple[SourcePiece | None, str]:
    """Map a Stanza token span to one source piece without nearest fallback."""

    hits = [p for p in pieces if min(end_char, p.end_char) > max(start_char, p.start_char)]
    if len(hits) == 1:
        return hits[0], "exact_single_source_piece"
    if not hits:
        return None, "no_source_piece_overlap"
    return None, "multiple_source_piece_overlap"


def dependency_links_from_words(words: pd.DataFrame) -> pd.DataFrame:
    """Build dependency links and punctuation-excluded distance positions."""

    rows: list[dict[str, Any]] = []
    if words.empty:
        return pd.DataFrame()
    grouping = ["subject_id", "run", "turn_unit_id", "sentence_index"]
    for keys, sentence in words.groupby(grouping, sort=False, observed=True):
        sentence = sentence.sort_values("word_id", kind="stable")
        nonpunct = sentence.loc[sentence["stanza_upos"].ne("PUNCT")]
        positions = {int(word_id): index + 1 for index, word_id in enumerate(nonpunct["word_id"])}
        word_index = {int(row.word_id): row for row in sentence.itertuples(index=False)}
        for dep in sentence.itertuples(index=False):
            status = "eligible"
            head = word_index.get(int(dep.head_id)) if int(dep.head_id) else None
            if int(dep.head_id) == 0:
                status = "root_excluded"
            elif head is None:
                status = "head_unavailable"
            elif str(dep.stanza_upos) == "PUNCT" or str(head.stanza_upos) == "PUNCT":
                status = "punctuation_link_excluded"
            elif not str(dep.ipu_id) or not str(head.ipu_id):
                status = "source_mapping_unavailable"
            same_ipu = bool(head is not None and str(dep.ipu_id) and str(dep.ipu_id) == str(head.ipu_id))
            distance = (
                abs(positions[int(dep.word_id)] - positions[int(head.word_id)])
                if status == "eligible" and head is not None
                else np.nan
            )
            rows.append(
                {
                    "subject_id": keys[0],
                    "run": int(keys[1]),
                    "turn_unit_id": keys[2],
                    "sentence_index": int(keys[3]),
                    "dependent_word_id": int(dep.word_id),
                    "head_word_id": int(dep.head_id),
                    "dependent_text": dep.word_text,
                    "head_text": "" if head is None else head.word_text,
                    "dependent_ipu_id": dep.ipu_id,
                    "head_ipu_id": "" if head is None else head.ipu_id,
                    "deprel": dep.deprel,
                    "link_status": status,
                    "same_ipu": same_ipu,
                    "distance_nonpunct_sentence_positions": distance,
                }
            )
    return pd.DataFrame(rows)


def dependency_summary(links: pd.DataFrame, ipu_id: str) -> dict[str, Any]:
    """Summarise links by dependent IPU; no eligible link yields missing MDL."""

    if links.empty:
        subset = links
    else:
        subset = links.loc[links["dependent_ipu_id"].astype(str).eq(str(ipu_id))]
    eligible = subset.loc[subset.get("link_status", pd.Series(dtype=str)).eq("eligible")]
    within = eligible.loc[eligible["same_ipu"]]
    crossing = eligible.loc[~eligible["same_ipu"]]
    mean_length = (
        float(within["distance_nonpunct_sentence_positions"].mean()) if len(within) else np.nan
    )
    return {
        "mean_dependency_length": mean_length,
        "dependency_links_with_dependent_in_ipu": int(len(eligible)),
        "within_ipu_dependency_links": int(len(within)),
        "crossing_ipu_dependency_links": int(len(crossing)),
        "dependency_status": "ok" if len(within) else "no_eligible_within_ipu_links",
    }


def exact_source_lookup(source_alignment: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Return a unique lookup after removing repeated blank nonlexical keys."""

    lookup = source_alignment.loc[
        source_alignment["source_interval_id"].astype(str).ne("")
        & source_alignment["lm_alignment_status"].isin(
            {"exact_interval_unique", "lm_only_no_pos_interval"}
        ),
        list(columns),
    ].copy()
    keys = ["subject_id", "run", "source_interval_id", "ipu_id"]
    if lookup.duplicated(keys).any():
        raise ValueError("Exact nonblank source alignment keys are not unique")
    return lookup


def centred_correlations(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Return pooled and participant-centred Pearson/Spearman correlations."""

    rows: list[dict[str, Any]] = []
    centred = frame.copy()
    centred[list(columns)] = centred.groupby("subject_id", observed=True)[list(columns)].transform(
        lambda x: x - x.mean()
    )
    for scope, source in (("pooled", frame), ("within_participant_centred", centred)):
        for i, left in enumerate(columns):
            for right in columns[i:]:
                pair = source[[left, right]].apply(pd.to_numeric, errors="coerce").dropna()
                for method in ("pearson", "spearman"):
                    if len(pair) < 2:
                        value = np.nan
                    elif left == right:
                        value = 1.0 if pair.iloc[:, 0].nunique() > 1 else np.nan
                    else:
                        value = pair[left].corr(pair[right], method=method)
                    rows.append(
                        {
                            "scope": scope,
                            "method": method,
                            "feature_1": left,
                            "feature_2": right,
                            "n_complete": int(len(pair)),
                            "correlation": value,
                        }
                    )
    return pd.DataFrame(rows)


def design_diagnostics(matrix: np.ndarray) -> dict[str, Any]:
    """Return rank and singular-value diagnostics for a fixed design."""

    matrix = np.asarray(matrix, dtype=float)
    singular = np.linalg.svd(matrix, compute_uv=False)
    tolerance = singular.max() * max(matrix.shape) * np.finfo(float).eps if singular.size else np.nan
    rank = int(np.sum(singular > tolerance)) if singular.size else 0
    condition = float(singular.max() / singular.min()) if singular.size and singular.min() > 0 else np.inf
    return {
        "n_rows": int(matrix.shape[0]),
        "n_columns": int(matrix.shape[1]),
        "rank": rank,
        "full_column_rank": bool(rank == matrix.shape[1]),
        "smallest_singular_value": float(singular.min()) if singular.size else np.nan,
        "largest_singular_value": float(singular.max()) if singular.size else np.nan,
        "condition_number": condition,
    }
