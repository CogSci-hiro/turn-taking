from __future__ import annotations

import numpy as np
import pandas as pd

from turntaking.revision_statistics.separate_candidate_prediction import (
    ACT_LEVELS,
    _nested_training_replacement,
    _score_r2,
    build_design,
)


def metadata_fixture() -> pd.DataFrame:
    n = 20
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "latency": rng.normal(size=n),
            "log_other_duration": rng.normal(size=n),
            "run": np.tile(np.arange(1, 5), 5),
            "time_within_run": rng.uniform(1, 200, size=n),
            "log_self_duration": rng.normal(size=n),
            "content_word_count": np.arange(n) % 7,
            "self_act_group": np.tile(ACT_LEVELS, 4),
        }
    )


def test_separate_designs_never_combine_duration_candidate_or_speech_act():
    metadata = metadata_fixture()
    train = np.arange(15)
    test = np.arange(15, 20)
    _, _, duration = build_design(metadata, train, test, "duration")
    _, _, candidate = build_design(metadata, train, test, "content_word_count")
    _, _, speech = build_design(metadata, train, test, "speech_act")
    assert duration["column_names"][-1] == "log_self_duration"
    assert "content_word_count" not in duration["column_names"]
    assert candidate["column_names"][-1] == "content_word_count"
    assert "log_self_duration" not in candidate["column_names"]
    assert "log_self_duration" not in speech["column_names"]
    assert "content_word_count" not in speech["column_names"]
    assert speech["column_names"][-4:] == ACT_LEVELS[1:]


def test_r2_is_scored_by_participant_and_retains_negative_values():
    observed = np.asarray([[0.0], [1.0], [3.0], [4.0]])
    prediction = np.asarray([[0.0], [1.0], [10.0], [10.0]])
    scores, counts = _score_r2(observed, prediction, np.asarray(["a", "a", "b", "b"]))
    assert counts.tolist() == [2, 2]
    assert scores[0, 0] == 1.0
    assert scores[1, 0] < 0.0


def test_nested_training_replacement_preserves_signal_event_axis_order():
    cache = np.arange(2 * 3 * 5 * 2 * 4).reshape(2, 3, 5, 2, 4)
    keep = np.asarray([True, False, True, True, False])
    replacement = _nested_training_replacement(cache, 1, keep)
    assert replacement.shape == (3, 3, 2, 4)
    np.testing.assert_array_equal(replacement, cache[1][:, keep])
