from __future__ import annotations

import numpy as np
import pandas as pd

from turntaking.revision.stream_b_linguistic_predictors import (
    SourcePiece,
    assign_intervals_to_ipus,
    centred_correlations,
    complete_surprisal_summary,
    content_word_count,
    dependency_links_from_words,
    dependency_summary,
    exact_source_lookup,
    map_char_span_to_piece,
)


def test_content_count_expands_slash_tags_and_excludes_aux() -> None:
    assert content_word_count(["NOUN", "PRON/AUX", "ADJ/ADV", "PROPN"]) == 4


def test_surprisal_summary_is_all_or_missing_and_preserves_literal_nan_word() -> None:
    complete = pd.DataFrame(
        {
            "start": [1.0, 2.0],
            "end": [1.2, 2.2],
            "source_row_number": [1, 2],
            "lm_word": ["nan", "y'"],
            "surprisal": [2.0, 4.0],
        }
    )
    result = complete_surprisal_summary(complete)
    assert result["total_surprisal"] == 6.0
    assert result["mean_surprisal"] == 3.0
    assert result["first_lexical_word_surprisal"] == 2.0
    assert result["surprisal_status"] == "ok"

    missing = complete.copy()
    missing.loc[1, "surprisal"] = np.nan
    result = complete_surprisal_summary(missing)
    assert np.isnan(result["total_surprisal"])
    assert np.isnan(result["mean_surprisal"])
    assert np.isnan(result["first_lexical_word_surprisal"])
    assert result["scored_lexical_units"] == 1


def test_interval_assignment_never_uses_nearest_ipu() -> None:
    intervals = pd.DataFrame({"start": [1.1, 2.1], "end": [1.2, 2.2]})
    ipus = pd.DataFrame({"ipu_id": ["i1"], "start": [1.0], "end": [2.0]})
    result = assign_intervals_to_ipus(intervals, ipus)
    assert result["ipu_id"].tolist() == ["i1", ""]
    assert result["ipu_alignment_status"].tolist() == [
        "exact_unique_containment",
        "no_containing_ipu",
    ]


def test_character_mapping_distinguishes_mwt_parts_from_ambiguous_overlap() -> None:
    pieces = [SourcePiece("p1", "s1", "i1", "c'est", 0, 5)]
    first, first_status = map_char_span_to_piece(0, 2, pieces)
    second, second_status = map_char_span_to_piece(2, 5, pieces)
    assert first == pieces[0] and second == pieces[0]
    assert first_status == second_status == "exact_single_source_piece"


def test_exact_source_lookup_ignores_repeated_blank_nonlexical_keys() -> None:
    source = pd.DataFrame(
        {
            "subject_id": ["sub-001"] * 3,
            "run": [1] * 3,
            "source_interval_id": ["", "", "source-1"],
            "ipu_id": ["", "", "ipu-1"],
            "lm_alignment_status": ["no_exact_interval_match", "no_exact_interval_match", "exact_interval_unique"],
            "value": [1, 2, 3],
        }
    )
    columns = ["subject_id", "run", "source_interval_id", "ipu_id", "value"]
    result = exact_source_lookup(source, columns)
    assert result["source_interval_id"].tolist() == ["source-1"]


def test_exact_source_lookup_retains_lm_only_lexical_source() -> None:
    source = pd.DataFrame(
        {
            "subject_id": ["sub-001"],
            "run": [1],
            "source_interval_id": ["source-nan"],
            "ipu_id": ["ipu-1"],
            "lm_alignment_status": ["lm_only_no_pos_interval"],
            "value": [7.5],
        }
    )
    columns = ["subject_id", "run", "source_interval_id", "ipu_id", "value"]
    result = exact_source_lookup(source, columns)
    assert result.to_dict("records") == [
        {
            "subject_id": "sub-001",
            "run": 1,
            "source_interval_id": "source-nan",
            "ipu_id": "ipu-1",
            "value": 7.5,
        }
    ]


def test_dependency_distance_uses_nonpunct_sentence_positions_and_no_cross_ipu() -> None:
    words = pd.DataFrame(
        {
            "subject_id": ["sub-001"] * 4,
            "run": [1] * 4,
            "turn_unit_id": ["turn-1"] * 4,
            "sentence_index": [1] * 4,
            "word_id": [1, 2, 3, 4],
            "word_text": ["je", ",", "vois", "toi"],
            "stanza_upos": ["PRON", "PUNCT", "VERB", "PRON"],
            "head_id": [3, 3, 0, 3],
            "deprel": ["nsubj", "punct", "root", "obj"],
            "ipu_id": ["i1", "i1", "i1", "i2"],
        }
    )
    links = dependency_links_from_words(words)
    i1 = dependency_summary(links, "i1")
    i2 = dependency_summary(links, "i2")
    assert i1["mean_dependency_length"] == 1.0  # positions je=1, vois=2
    assert i1["within_ipu_dependency_links"] == 1
    assert i2["crossing_ipu_dependency_links"] == 1
    assert np.isnan(i2["mean_dependency_length"])


def test_participant_centred_correlations_are_reported_separately() -> None:
    frame = pd.DataFrame(
        {
            "subject_id": ["a", "a", "b", "b"],
            "x": [1.0, 2.0, 10.0, 11.0],
            "y": [2.0, 4.0, 1.0, 3.0],
        }
    )
    result = centred_correlations(frame, ["x", "y"])
    pooled = result.query("scope == 'pooled' and method == 'pearson' and feature_1 == 'x' and feature_2 == 'y'")
    centred = result.query("scope == 'within_participant_centred' and method == 'pearson' and feature_1 == 'x' and feature_2 == 'y'")
    assert float(centred.iloc[0]["correlation"]) == 1.0
    assert float(pooled.iloc[0]["correlation"]) < 1.0
