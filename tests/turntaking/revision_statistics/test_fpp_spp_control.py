import json

import numpy as np
import pandas as pd
import pytest

from lmeeeg.core.design import build_design_spec
from turntaking.revision_statistics.fpp_spp_control import (
    FORMULAS,
    PAIR_CONTRAST,
    PAIR_TERM,
    _variable_types,
    build_fpp_spp_mapping,
)
from turntaking.revision_statistics.lmeeeg_exploratory import (
    FIXED_TERMS,
    scale_continuous_predictors,
)
from turntaking.revision_statistics.lmeeeg_preliminary import fit_preliminary_lmeeeg


def _mapping_fixture():
    event_ids = [f"event-{index}" for index in range(6)]
    paired = pd.DataFrame(
        {
            "event_id": event_ids,
            "subject_id": ["sub-001"] * 3 + ["sub-002"] * 3,
            "partner_subject_id": ["sub-002"] * 3 + ["sub-001"] * 3,
            "dyad_id": ["dyad-001"] * 6,
            "run": [1, 1, 2, 1, 2, 2],
            "latency": np.linspace(-0.2, 0.3, 6),
            "log_self_duration": np.linspace(-1.0, 1.0, 6),
            "log_other_duration": np.linspace(-0.8, 0.7, 6),
            "time_within_run": np.linspace(10.0, 80.0, 6),
        }
    )
    rows = []
    statuses = [
        ("exact", "exact", "FPP", "ann-fpp"),
        ("overlap_unique", "action_contains_ipu", "SPP", "ann-spp"),
        ("overlap_ambiguous", np.nan, np.nan, None),
        ("exact", "exact", "MISC", "ann-misc"),
        ("overlap_unique", "partial_overlap", "FPP", "ann-fpp"),
        ("annotation_file_unavailable", np.nan, np.nan, None),
    ]
    for event_id, (status, geometry, event_type, annotation_id) in zip(
        event_ids, statuses
    ):
        candidates = []
        if annotation_id:
            candidates = [{"annotation_id": annotation_id}]
        if status == "overlap_ambiguous":
            candidates = [{"annotation_id": "ann-fpp"}, {"annotation_id": "ann-spp"}]
        rows.append(
            {
                "event_id": event_id,
                "subject_id": paired.loc[
                    paired.event_id == event_id, "subject_id"
                ].iloc[0],
                "partner_subject_id": paired.loc[
                    paired.event_id == event_id, "partner_subject_id"
                ].iloc[0],
                "dyad_id": "dyad-001",
                "run": int(paired.loc[paired.event_id == event_id, "run"].iloc[0]),
                "self_ipu_id": f"ipu-{event_id}",
                "self_onset_s": 1.0,
                "self_offset_s": 2.0,
                "selected_partner_ipu_id": "partner-ipu",
                "analysis_retained": True,
                "self_act_mapping_status": status,
                "self_act_mapping_reason": "fixture",
                "self_act_candidate_count": len(candidates),
                "self_act_source_annotation_ids": json.dumps(
                    [item["annotation_id"] for item in candidates]
                ),
                "self_act_candidate_annotations_json": json.dumps(candidates),
                "self_act_annotation_id": annotation_id,
                "self_act_raw_label": event_type,
                "self_act_parser_normalized_label": event_type,
                "self_act_event_type": event_type,
                "self_act_class_1": np.nan,
                "self_act_class_2": np.nan,
                "self_act_overlap_geometry": geometry,
                "self_act_overlap_s": 1.0,
                "self_act_ipu_overlap_fraction": 1.0,
                "self_act_action_overlap_fraction": 1.0,
            }
        )
    join = pd.DataFrame(rows)
    clock = pd.DataFrame(
        {
            "event_id": event_ids,
            "role": ["self"] * 6,
            "ipu_clock_status": ["exact"] * 5 + ["annotation_file_unavailable"],
            "exact_match_count": [1] * 5 + [0],
        }
    )
    units = pd.DataFrame(
        {
            "annotation_id": ["ann-fpp", "ann-spp", "ann-misc"],
            "event_type": ["FPP", "SPP", "MISC"],
        }
    )
    return paired, join, clock, units


def test_mapping_uses_explicit_event_type_and_preserves_ambiguity():
    mapping = build_fpp_spp_mapping(*_mapping_fixture())

    assert mapping.loc[0, PAIR_TERM] == "FPP"
    assert mapping.loc[1, PAIR_TERM] == "SPP"
    assert mapping.loc[:1, "fpp_spp_eligible"].tolist() == [True, True]
    assert mapping.loc[2, "fpp_spp_disposition"] == "ambiguous_action_mapping"
    assert json.loads(mapping.loc[2, "self_candidate_event_types_verified"]) == [
        "FPP",
        "SPP",
    ]
    assert pd.isna(mapping.loc[2, PAIR_TERM])
    assert mapping.loc[3, "fpp_spp_disposition"] == "explicit_event_type_not_fpp_or_spp"
    assert mapping.loc[4, "fpp_spp_disposition"] == "nonaccepted_partial_overlap"
    assert mapping.loc[5, "fpp_spp_disposition"] == "annotation_file_unavailable"


def test_models_share_scaling_and_adjusted_coding_has_fpp_reference():
    rng = np.random.default_rng(1701)
    n_events = 48
    metadata = pd.DataFrame(
        {
            "subject_id": np.repeat(["sub-001", "sub-002", "sub-003"], 16),
            "latency": rng.normal(size=n_events),
            "log_self_duration": rng.normal(size=n_events),
            "log_other_duration": rng.normal(size=n_events),
            "run": rng.integers(1, 9, size=n_events),
            "time_within_run": rng.uniform(0, 240, size=n_events),
        }
    )
    metadata[PAIR_TERM] = pd.Categorical(
        np.tile(["FPP", "SPP"], n_events // 2),
        categories=["FPP", "SPP"],
        ordered=True,
    )
    scaled, constants = scale_continuous_predictors(metadata)
    comparison = build_design_spec(
        scaled, FORMULAS["comparison"], _variable_types("comparison")
    )
    adjusted = build_design_spec(
        scaled, FORMULAS["adjusted"], _variable_types("adjusted")
    )

    assert PAIR_CONTRAST in adjusted.fixed_column_names
    assert "self_pair_position[T.FPP]" not in adjusted.fixed_column_names
    assert (
        np.linalg.matrix_rank(comparison.fixed_design_matrix)
        == comparison.fixed_design_matrix.shape[1]
    )
    assert (
        np.linalg.matrix_rank(adjusted.fixed_design_matrix)
        == adjusted.fixed_design_matrix.shape[1]
    )
    for term in FIXED_TERMS:
        np.testing.assert_allclose(scaled[term].mean(), 0.0, atol=1e-12)
        np.testing.assert_allclose(scaled[term].std(ddof=0), 1.0, atol=1e-12)
        assert constants[term].ddof == 0


def test_custom_formula_and_variable_types_must_be_supplied_together():
    with pytest.raises(ValueError, match="supplied together"):
        fit_preliminary_lmeeeg(
            np.empty((1, 1, 1)),
            pd.DataFrame({"subject_id": ["sub-001"]}),
            formula="y ~ 1 + (1|subject_id)",
        )
