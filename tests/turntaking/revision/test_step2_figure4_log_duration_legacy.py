from __future__ import annotations

import numpy as np
import pandas as pd

from turntaking.revision.step2_figure4_log_duration_legacy import build_log_assignments


def _metadata() -> pd.DataFrame:
    raw = np.asarray([1.0, 2.0, 2.0, 4.0, 1.5, 2.5, 3.5, 5.5])
    return pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(8)],
            "subject_id": ["s1"] * 4 + ["s2"] * 4,
            "dyad_id": ["d1"] * 8,
            "run": [1, 1, 2, 2, 1, 1, 2, 2],
            "self_duration": raw,
            "log_self_duration": np.log(raw),
            "latency": [-1.0, -0.5, 0.1, 0.2, -0.8, -0.2, 0.3, 0.7],
        }
    )


def test_log_assignments_match_monotonic_raw_split_and_previous() -> None:
    metadata = _metadata()
    previous = metadata[["event_id"]].copy()
    previous["duration_group"] = ["lower", "lower", "lower", "upper", "lower", "lower", "upper", "upper"]
    previous["latency_group"] = ["lower", "lower", "upper", "upper"] * 2
    assignments, counts, run_counts, metrics = build_log_assignments(metadata, previous, 1e-12)
    assert metrics["raw_log_duration_assignment_mismatches"] == 0
    assert metrics["previous_duration_assignment_mismatches"] == 0
    assert metrics["previous_latency_assignment_mismatches"] == 0
    assert assignments["duration_assignment_mismatch_previous"].sum() == 0
    assert (counts[["lower_count", "upper_count"]] > 0).all().all()
    assert len(run_counts) == 8


def test_log_definition_guard_rejects_changed_values() -> None:
    metadata = _metadata()
    metadata.loc[0, "log_self_duration"] += 0.01
    previous = metadata[["event_id"]].copy()
    previous["duration_group"] = "lower"
    previous["latency_group"] = "lower"
    try:
        build_log_assignments(metadata, previous, 1e-12)
    except ValueError as error:
        assert "natural log" in str(error)
    else:
        raise AssertionError("changed log-duration definition was not rejected")
