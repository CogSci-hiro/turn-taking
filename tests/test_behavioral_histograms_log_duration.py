from __future__ import annotations

import numpy as np
import pandas as pd

from turntaking.revision.behavioral_histograms_log_duration import prepare_histograms


def _config() -> dict:
    return {
        "sample": {
            "maximum_self_duration_seconds": 6.0,
            "displayed_latency_window_seconds": [-4.0, 4.0],
            "duration_panel_latency_window_seconds": [-1.0, 1.0],
        },
        "histograms": {
            "duration": {"bins": 75},
            "latency": {"bin_width_seconds": 0.08},
        },
    }


def test_duration_histogram_uses_geometric_seconds_edges_and_latency_is_fixed() -> None:
    duration = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    frame = pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(5)],
            "subject_id": ["sub-004"] * 5,
            "dyad_id": ["dyad-002"] * 5,
            "run": [3] * 5,
            "self_ipu_id": [f"i{i}" for i in range(5)],
            "self_duration": duration,
            "log_self_duration": np.log(duration),
            "latency_4s": [-3.9, -0.5, 0.0, 0.5, 3.9],
            "selected_partner_ipu_id_4s": [f"p{i}" for i in range(5)],
            "partner_candidate_count_4s": [1] * 5,
            "tie_count_4s": [1] * 5,
            "self_annotation_path": ["s"] * 5,
            "partner_annotation_path": ["p"] * 5,
        }
    )
    mapping = pd.DataFrame(
        {"event_id": ["e1", "e2", "e3"], "self_act_group": ["FPP", "MISC/other", "SPP"]}
    )
    prepared, tables = prepare_histograms(frame, _config(), mapping)
    duration_bins = tables["histogram_values"].query("panel == 'log_self_duration'")
    latency_bins = tables["histogram_values"].query("panel == 'latency'")
    assert len(duration_bins) == 75 * 4
    duration_edges = duration_bins.query("group == 'FPP'")
    assert np.allclose(np.diff(duration_edges["left_edge"]), np.diff(duration_edges["left_edge"])[0])
    seconds_edges = prepared["arrays"]["duration_edges_seconds"]
    assert np.allclose(np.diff(np.log(seconds_edges)), np.diff(np.log(seconds_edges))[0])
    assert np.allclose(prepared["arrays"]["duration"], duration)
    assert prepared["validation"]["raw_duration_log_axis_counts_exact"]
    assert len(latency_bins) == 100 * 4
    assert np.isclose(latency_bins.iloc[0]["left_edge"], -4.0)
    assert np.isclose(latency_bins.query("group == 'FPP'").iloc[-1]["right_edge"], 4.0)
    assert prepared["validation"]["duration_transformation_verified"]
    assert prepared["validation"]["latency_values_unchanged"]
    assert prepared["validation"]["no_100ms_duration_threshold"]
    assert tables["sample_counts"].set_index("quantity").loc["other_included_categories_neutral_remainder", "count"] == 1
    assert duration_bins["histogram_value"].sum() == 3
    assert latency_bins["histogram_value"].sum() == 5


def test_excluded_is_plot_rule_not_other_included_category() -> None:
    frame = pd.DataFrame(
        {
            "event_id": ["fpp", "spp", "other", "tail"],
            "subject_id": ["sub-004"] * 4,
            "dyad_id": ["dyad-002"] * 4,
            "run": [3] * 4,
            "self_ipu_id": [f"i{i}" for i in range(4)],
            "self_duration": [0.05, 0.2, 0.4, 0.8],
            "log_self_duration": np.log([0.05, 0.2, 0.4, 0.8]),
            "latency_4s": [0.0, 0.1, 0.2, 1.5],
            "selected_partner_ipu_id_4s": [f"p{i}" for i in range(4)],
            "partner_candidate_count_4s": [1] * 4,
            "tie_count_4s": [1] * 4,
            "self_annotation_path": ["s"] * 4,
            "partner_annotation_path": ["p"] * 4,
        }
    )
    mapping = pd.DataFrame(
        {"event_id": ["fpp", "spp", "other"], "self_act_group": ["FPP", "SPP", "Mixed"]}
    )
    prepared, tables = prepare_histograms(frame, _config(), mapping)
    assert prepared["validation"]["group_totals_by_panel"] == {
        "log_self_duration": {"FPP": 1, "SPP": 1, "Other/unaligned included": 1, "Excluded trials": 0},
        "latency": {"FPP": 1, "SPP": 1, "Other/unaligned included": 1, "Excluded trials": 1},
    }
    groups = tables["source_events"].set_index("event_id")["histogram_group"]
    assert groups["other"] == "Other/unaligned included"
    assert groups["tail"] == "Excluded trials"
    # 50 ms is retained: the proposed 100-ms threshold is not applied.
    assert groups["fpp"] == "FPP"
