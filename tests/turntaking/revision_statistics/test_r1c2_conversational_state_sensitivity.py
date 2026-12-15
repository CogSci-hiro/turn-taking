from __future__ import annotations

import numpy as np

from turntaking.revision_statistics.r1c2_conversational_state_sensitivity import (
    NUISANCE_NAMES,
    _constant_design_engineering_check,
    _presence,
    _select_time_design,
)


def test_half_open_ipu_presence() -> None:
    starts = np.array([1.0, 3.0])
    ends = np.array([2.0, 4.0])
    samples = np.array([0.999, 1.0, 1.5, 2.0, 3.0, 4.0])
    assert _presence(starts, ends, samples).tolist() == [False, True, True, False, True, False]


def test_design_selection_drops_constant_but_preserves_target() -> None:
    clusters = np.repeat(np.arange(17), 4)
    rng = np.random.default_rng(22)
    target = rng.normal(size=len(clusters))
    base = np.column_stack([np.ones(len(clusters)), target])
    nuisance = np.column_stack(
        [
            np.zeros(len(clusters)),
            rng.normal(size=len(clusters)),
            rng.normal(size=len(clusters)),
            rng.normal(size=(len(clusters), 3)),
            np.ones(len(clusters)),
        ]
    )
    matrix, names, decisions = _select_time_design(
        base, ("Intercept", "target"), (1,), nuisance, clusters
    )
    assert np.linalg.matrix_rank(matrix) == matrix.shape[1]
    assert names[:2] == ("Intercept", "target")
    decision = {row["column"]: row["decision"] for row in decisions}
    assert decision[NUISANCE_NAMES[0]] == "constant_or_redundant_in_full_design"
    assert decision[NUISANCE_NAMES[-1]] == "constant_or_redundant_in_full_design"


def test_constant_time_design_matches_shared_implementation(tmp_path) -> None:
    report = _constant_design_engineering_check(tmp_path, 1e-12)
    assert report["passed"]
    assert report["constant_design_observed_max_abs_error"] < 1e-10
    assert report["constant_design_bootstrap_max_abs_error"] < 1e-10
