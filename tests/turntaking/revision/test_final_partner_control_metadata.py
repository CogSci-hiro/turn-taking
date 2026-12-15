from __future__ import annotations

import numpy as np

from turntaking.revision.final_partner_control_metadata import (
    classify_partner_speech_act,
    clip_intervals,
    composition_from_intervals,
    exact_contiguous_union,
    merge_intervals,
)


def test_interval_union_merges_overlap_and_touching_boundaries() -> None:
    assert merge_intervals([(0.0, 0.5), (0.4, 0.8), (0.8, 1.0), (1.5, 2.0)]) == [
        (0.0, 1.0),
        (1.5, 2.0),
    ]


def test_boundary_clipping_is_half_open_and_does_not_double_count() -> None:
    clipped = clip_intervals([(-1.0, 0.5), (0.25, 1.5), (2.0, 3.0)], 0.0, 2.0)
    assert clipped == [(0.0, 1.5)]


def test_overlap_composition_sums_to_one_and_recovers_partner_fraction() -> None:
    result = composition_from_intervals([(0.0, 1.0)], [(0.5, 1.5)], 2.0)
    assert result["partner_only_fraction"] == 0.25
    assert result["self_only_fraction"] == 0.25
    assert result["both_speakers_fraction"] == 0.25
    assert result["neither_speaker_fraction"] == 0.25
    assert np.isclose(
        result["partner_speech_fraction"],
        result["partner_only_fraction"] + result["both_speakers_fraction"],
    )


def test_partner_role_mapping_preserves_unknown_and_mixed() -> None:
    missing = classify_partner_speech_act(
        mapping_status="annotation_file_unavailable",
        overlap_geometry="",
        candidate_event_types=[],
        clock_status="annotation_file_unavailable",
        fragments_exactly_tile=False,
    )
    assert missing[0] == "Unknown/unresolved"
    mixed = classify_partner_speech_act(
        mapping_status="overlap_ambiguous",
        overlap_geometry="",
        candidate_event_types=["FPP", "SPP"],
        clock_status="exact",
        fragments_exactly_tile=False,
    )
    assert mixed[0] == "Mixed"


def test_agreeing_annotations_collapse_and_exact_fragments_reconstruct() -> None:
    agreeing = classify_partner_speech_act(
        mapping_status="overlap_ambiguous",
        overlap_geometry="",
        candidate_event_types=["SPP", "SPP"],
        clock_status="exact",
        fragments_exactly_tile=False,
    )
    assert agreeing[:2] == ("SPP", "multiple_valid_annotations_unanimous_top_level_group")
    reconstructed = classify_partner_speech_act(
        mapping_status="overlap_ambiguous",
        overlap_geometry="",
        candidate_event_types=["MISC", "FPP"],
        clock_status="not_exact",
        fragments_exactly_tile=True,
    )
    assert reconstructed == ("Mixed", "exact_contiguous_fragments_cross_top_level_groups", True)


def test_exact_contiguous_fragment_guard_rejects_gaps() -> None:
    fragments = [{"onset_s": 1.0, "offset_s": 1.4}, {"onset_s": 1.5, "offset_s": 2.0}]
    assert not exact_contiguous_union(fragments, 1.0, 2.0, 1e-6)
