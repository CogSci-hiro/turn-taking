from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import runpy

import pandas as pd
import pytest

from turntaking.revision.speech_act_audit import (
    TextGridInterval,
    build_event_join,
    input_identities,
    map_ipu_to_actions,
    proposed_mapping_mask,
    sha256_file,
    subject_for_speaker,
)


def test_completed_audit_requires_current_inputs_and_intact_outputs(tmp_path):
    script = Path(__file__).resolve().parents[3] / "scripts/audit_stream_b_speech_acts_v1.py"
    verify = runpy.run_path(str(script))["verify_completed_audit"]
    output = tmp_path / "audit"
    output.mkdir()
    source = tmp_path / "config.yaml"
    source.write_text("test input")
    textgrid = tmp_path / "dyad-003_run-1_combined.TextGrid"
    textgrid.write_text("test annotation")
    for name in (
        "configuration.yaml", "event_level_join.csv", "annotation_units.csv",
        "ipu_clock_validation.csv", "frozen_identity_validation.json",
        "provenance.json", "report.md",
    ):
        (output / name).write_text("test output")
    input_identities([source]).to_csv(output / "input_file_identities.csv", index=False)
    pd.DataFrame({"textgrid_path": [str(textgrid)], "textgrid_sha256": [sha256_file(textgrid)]}).to_csv(
        output / "textgrid_file_inventory.csv", index=False
    )
    checksum_file = output / "output_checksums.sha256"
    with pytest.raises(FileExistsError, match="Incomplete speech-act audit"):
        verify(output, [source], tmp_path)
    checksum_file.write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(output.iterdir())))
    verify(output, [source], tmp_path)

    textgrid.write_text("changed source annotation")
    with pytest.raises(ValueError, match="TextGrid hash changed"):
        verify(output, [source], tmp_path)
    (output / "event_level_join.csv").write_text("changed output")
    with pytest.raises(ValueError, match="output hash changed"):
        verify(output, [source], tmp_path)


def _unit(
    annotation_id: str,
    onset: float,
    offset: float,
    label: str = "SPP_CONF_SIMP",
) -> TextGridInterval:
    return TextGridInterval(
        annotation_id=annotation_id,
        textgrid_path="source.TextGrid",
        textgrid_sha256="a" * 64,
        dyad_id="dyad-003",
        run=1,
        tier_name_raw="action A",
        tier_name="actions A",
        speaker_letter="A",
        subject_id="sub-005",
        interval_index=int(annotation_id.rsplit("-", 1)[-1]),
        onset_s=onset,
        offset_s=offset,
        raw_label=label,
        parser_normalized_label=label,
        event_type=label.split("_")[0],
        class_1=label.split("_")[1],
        class_2="_".join(label.split("_")[2:]),
        documented_canonical=True,
        documented_definition="test definition",
    )


def test_subject_role_mapping_uses_odd_a_even_b() -> None:
    assert subject_for_speaker(3, "A") == "sub-005"
    assert subject_for_speaker(3, "B") == "sub-006"


def test_mapping_distinguishes_exact_containment_partial_ambiguous_and_unmatched() -> None:
    exact = map_ipu_to_actions(1.0, 2.0, [_unit("unit-1", 1.0, 2.0)])
    assert exact["mapping_status"] == "exact"
    assert exact["overlap_geometry"] == "exact"

    contained = map_ipu_to_actions(1.2, 1.8, [_unit("unit-1", 1.0, 2.0)])
    assert contained["mapping_status"] == "overlap_unique"
    assert contained["overlap_geometry"] == "action_contains_ipu"

    partial = map_ipu_to_actions(1.5, 2.5, [_unit("unit-1", 1.0, 2.0)])
    assert partial["mapping_status"] == "overlap_unique"
    assert partial["overlap_geometry"] == "partial_overlap"

    ambiguous = map_ipu_to_actions(
        1.5,
        2.5,
        [_unit("unit-1", 1.0, 2.0), _unit("unit-2", 2.0, 3.0, "FPP_RFC_DECL")],
    )
    assert ambiguous["mapping_status"] == "overlap_ambiguous"
    assert ambiguous["candidate_count"] == 2
    assert ambiguous["raw_label"] == ""

    unmatched = map_ipu_to_actions(3.0, 4.0, [_unit("unit-1", 1.0, 2.0)])
    assert unmatched["mapping_status"] == "unmatched_unannotated"
    assert unmatched["candidate_count"] == 0


def test_blank_intervals_do_not_become_speech_act_categories() -> None:
    blank = replace(
        _unit("unit-1", 1.0, 2.0),
        raw_label="",
        parser_normalized_label="",
        event_type="",
        class_1="",
        class_2="",
        documented_canonical=False,
    )
    result = map_ipu_to_actions(1.0, 2.0, [blank])
    assert result["mapping_status"] == "unmatched_unannotated"


def test_event_join_reuses_frozen_partner_without_nearest_reselection() -> None:
    master = pd.DataFrame(
        {
            "event_id": ["event-1", "outside-frozen"],
            "subject_id": ["sub-005", "sub-005"],
            "partner_subject_id": ["sub-006", "sub-006"],
            "dyad_id": ["dyad-003", "dyad-003"],
            "run": [1, 1],
            "self_onset_s": [1.0, 5.0],
            "self_offset_s": [2.0, 6.0],
            "partner_onset_s": [3.0, 7.0],
            "partner_offset_s": [4.0, 8.0],
            "eligibility_status": ["legacy_event_candidate", "legacy_event_candidate"],
        }
    )
    trial = pd.DataFrame(
        {
            "event_id": ["event-1"],
            "selection_exclusion_reasons": [pd.NA],
            "statistical_coverage_exclusion_reasons": [pd.NA],
            "artifact_coverage_exclusion_reasons": [pd.NA],
            "artifact_exclusion_reasons": [pd.NA],
            "paired_order": [0],
            "retained": [True],
        }
    )
    index = {
        ("sub-005", 1): [_unit("unit-1", 1.0, 2.0)],
        # A tempting nearer interval at 2.9 s is deliberately present.  The
        # join must map the frozen 3.0--4.0 partner IPU, not select a new IPU.
        ("sub-006", 1): [
            replace(_unit("unit-2", 2.9, 3.2), subject_id="sub-006"),
            replace(_unit("unit-3", 3.1, 4.1), subject_id="sub-006"),
        ],
    }
    joined = build_event_join(master, trial, index, allow_master_superset=True)
    frozen = joined.loc[joined["event_id"] == "event-1"].iloc[0]
    assert frozen["partner_onset_s"] == 3.0
    assert frozen["partner_offset_s"] == 4.0
    assert frozen["partner_act_mapping_status"] == "overlap_ambiguous"
    assert frozen["partner_act_candidate_count"] == 2
    assert bool(frozen["analysis_candidate"])
    outside = joined.loc[joined["event_id"] == "outside-frozen"].iloc[0]
    assert not bool(outside["in_frozen_31p"])
    assert not bool(outside["analysis_candidate"])


def test_proposed_mapping_accepts_only_exact_or_full_containment() -> None:
    frame = pd.DataFrame(
        {
            "self_act_mapping_status": ["exact", "overlap_unique", "overlap_unique", "overlap_ambiguous"],
            "self_act_overlap_geometry": ["exact", "action_contains_ipu", "partial_overlap", ""],
        }
    )
    assert proposed_mapping_mask(frame, "self").tolist() == [True, True, False, False]
