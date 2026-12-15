import json

import numpy as np
import pandas as pd
import pytest

from lmeeeg.core.design import build_design_spec
from turntaking.revision_statistics.full_speech_act_control import (
    ACT_LEVELS,
    ACT_TERM,
    FORMULAS,
    ROLE,
    _variable_types,
    classify_full_speech_act,
    freeze_full_speech_act_mapping,
)
from turntaking.revision_statistics.lmeeeg_exploratory import scale_continuous_predictors


def test_mapping_validates_inputs_in_precreated_directory(tmp_path):
    output = tmp_path / "output"
    mapping = output / "mapping"
    mapping.mkdir(parents=True)
    audit = tmp_path / "audit"
    audit.mkdir()
    config = tmp_path / "mapping.yaml"
    config.write_text(json.dumps({
        "role": ROLE,
        "execution": {"output_dir": str(output), "event_loss_audit_root": str(audit)},
    }))

    with pytest.raises(FileNotFoundError, match="event_reconciliation_12017.csv"):
        freeze_full_speech_act_mapping(config)
    assert not list(mapping.iterdir())
    existing = mapping / "event_mapping_12017.csv"
    existing.write_text("existing version")
    with pytest.raises(FileExistsError, match="Frozen mapping already exists"):
        freeze_full_speech_act_mapping(config)
    assert existing.read_text() == "existing version"


def _row(reason=None, types=(), **extra):
    row = {
        "audit_exclusion_reason": reason,
        "candidate_event_types_json": json.dumps(list(types)),
        "self_pair_position": np.nan,
        "clock_fragments_exactly_tile_frozen_ipu": False,
        "clock_fragments_all_unlabelled_speech_intervals": False,
    }
    row.update(extra)
    return row


def test_exhaustive_category_rules_and_fragment_reconstruction():
    assert classify_full_speech_act(_row(None, ("FPP",), self_pair_position="FPP")) == (
        "FPP",
        "original_unique_unambiguous_binary_assignment",
        False,
    )
    assert classify_full_speech_act(_row("multiple_annotations_agree_binary_position", ("SPP",)))[:2] == (
        "SPP",
        "multiple_valid_annotations_unanimous_binary",
    )
    assert classify_full_speech_act(_row("annotated_outside_fpp_spp_scheme", ("MISC",)))[0] == "MISC/other"
    assert classify_full_speech_act(_row("multiple_annotations_outside_binary_scheme", ("FFP", "MISC")))[0] == "MISC/other"
    assert classify_full_speech_act(_row("conflicting_fpp_spp_assignments", ("FPP", "SPP")))[0] == "Mixed"
    assert classify_full_speech_act(_row("boundary_partial_overlap", ("FPP",)))[0] == "Unknown/unresolved"
    reconstructed = classify_full_speech_act(
        _row(
            "boundary_timing_mismatch_ipu_clock",
            ("FPP", "MISC"),
            clock_fragments_exactly_tile_frozen_ipu=True,
            clock_fragments_all_unlabelled_speech_intervals=True,
        )
    )
    assert reconstructed == ("Mixed", "exact_contiguous_fragments_cross_top_level_groups", True)


def test_fpp_reference_full_rank_and_common_columns_identical():
    rng = np.random.default_rng(400)
    n = 100
    metadata = pd.DataFrame(
        {
            "subject_id": np.repeat([f"sub-{value:03d}" for value in range(1, 6)], 20),
            "latency": rng.normal(size=n),
            "log_self_duration": rng.normal(size=n),
            "log_other_duration": rng.normal(size=n),
            "run": rng.integers(1, 9, size=n),
            "time_within_run": rng.uniform(0, 240, size=n),
            ACT_TERM: pd.Categorical(np.tile(ACT_LEVELS, 20), categories=ACT_LEVELS, ordered=True),
        }
    )
    scaled, _ = scale_continuous_predictors(metadata)
    scaled[ACT_TERM] = metadata[ACT_TERM]
    comparison = build_design_spec(scaled, FORMULAS["comparison"], _variable_types("comparison"))
    adjusted = build_design_spec(scaled, FORMULAS["adjusted"], _variable_types("adjusted"))
    assert comparison.fixed_design_matrix.shape == (n, 6)
    assert adjusted.fixed_design_matrix.shape == (n, 10)
    assert np.linalg.matrix_rank(adjusted.fixed_design_matrix) == 10
    assert f"{ACT_TERM}[T.FPP]" not in adjusted.fixed_column_names
    for level in ACT_LEVELS[1:]:
        assert f"{ACT_TERM}[T.{level}]" in adjusted.fixed_column_names
    for column in comparison.fixed_column_names:
        np.testing.assert_array_equal(
            comparison.fixed_design_matrix[:, comparison.fixed_column_names.index(column)],
            adjusted.fixed_design_matrix[:, adjusted.fixed_column_names.index(column)],
        )
