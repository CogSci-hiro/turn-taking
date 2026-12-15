import numpy as np
import pandas as pd
import pytest

from turntaking.revision_statistics.alpha_only_alternative_model_comparison import (
    ACT_LEVELS,
    COMPARISONS,
    SIGNALS,
    _build_design,
    _pooled_scores,
)


def _metadata(n=40):
    rng = np.random.default_rng(22)
    frame = pd.DataFrame(
        {
            "latency": rng.normal(size=n),
            "log_other_duration": rng.normal(size=n),
            "partner_speech_fraction": rng.uniform(size=n),
            "run": np.tile(np.arange(1, 9), 5)[:n],
            "time_within_run": rng.uniform(size=n),
            "log_self_duration": rng.normal(size=n),
            "content_word_count": rng.integers(1, 9, size=n),
            "partner_speech_act": np.resize(ACT_LEVELS, n),
            "self_act_group": np.resize(ACT_LEVELS, n),
        }
    )
    return frame


def test_three_models_are_separate_and_partner_controlled():
    metadata = _metadata()
    train, test = np.arange(35), np.arange(35, 40)
    designs = {
        role: _build_design(metadata, train, test, role, "content_word_count")
        for role in ("M0", "MD", "MC")
    }
    for train_x, test_x, details in designs.values():
        assert np.linalg.matrix_rank(train_x) == train_x.shape[1]
        assert train_x.shape[1] == test_x.shape[1]
        assert any(name.startswith("partner_speech_act") for name in details["column_names"])
    assert "log_self_duration" not in designs["M0"][2]["column_names"]
    assert "content_word_count" not in designs["M0"][2]["column_names"]
    assert "log_self_duration" in designs["MD"][2]["column_names"]
    assert "content_word_count" not in designs["MD"][2]["column_names"]
    assert "content_word_count" in designs["MC"][2]["column_names"]
    assert "log_self_duration" not in designs["MC"][2]["column_names"]


def test_scope_is_alpha_only_with_four_alternatives():
    assert SIGNALS == ("log_alpha_power",)
    assert COMPARISONS == (
        "self_speech_act",
        "content_word_count",
        "total_surprisal",
        "mean_dependency_length",
    )


def test_unseen_evaluation_category_is_rejected():
    metadata = _metadata()
    metadata.loc[:34, "partner_speech_act"] = "FPP"
    metadata.loc[35:, "partner_speech_act"] = "SPP"
    with pytest.raises(ValueError, match="unseen evaluation categories"):
        _build_design(metadata, np.arange(35), np.arange(35, 40), "M0", "content_word_count")


def test_pooled_scores_include_one_event_fold_sse():
    # The first run has one event. Its finite error must remain in pooled SSE.
    target_sum = np.array([[[3.0]]])
    target_sum_squares = np.array([[[5.0]]])
    sse = np.array([[[1.5]]])
    score, sst = _pooled_scores(sse, target_sum, target_sum_squares, np.array([2]))
    np.testing.assert_allclose(sst, [[[0.5]]])
    np.testing.assert_allclose(score, [[[-2.0]]])
