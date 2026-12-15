from turntaking.revision_statistics.spec import DEFAULT_CANDIDATE_SPEC


def test_reduced_model_removes_fixed_effect_but_retains_random_slope():
    reduced = DEFAULT_CANDIDATE_SPEC.reduced_for("latency")
    assert "latency" not in reduced.fixed_terms
    assert "latency" in reduced.subject_random_terms
    assert reduced.subject_random_terms == DEFAULT_CANDIDATE_SPEC.subject_random_terms


def test_fixed_effects_exclude_legacy_terms():
    formula = DEFAULT_CANDIDATE_SPEC.fixed_formula
    assert formula == (
        "signal ~ latency + log_self_duration + log_other_duration + run + time_within_run"
    )
    for forbidden in ("conversation", "occupancy", "baseline", "detrend"):
        assert forbidden not in formula
