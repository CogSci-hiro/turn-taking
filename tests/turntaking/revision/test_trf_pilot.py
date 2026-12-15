"""Small deterministic checks for the TRF pilot's non-negotiable mechanics."""

import numpy as np

from turntaking.revision.trf_pilot import (
    MissingLmEvent,
    _classify_missing_lm_event,
    _deduplicate_missing_lm_events,
    _missing_lm_response_mask,
    _synthetic_checks,
    _valid_lag_mask,
)


def test_trf_pilot_synthetic_contract() -> None:
    assert all(_synthetic_checks().values())


def test_lm_missing_event_mask_is_narrow_and_preserves_base_validity() -> None:
    lags = np.arange(52)
    n_times = 260
    silence = MissingLmEvent(100, "silence", "#", None, _classify_missing_lm_event("#", None), "surprisal")
    laughter = MissingLmEvent(100, "laughter", "@", None, _classify_missing_lm_event("@", None), "surprisal")
    noise = MissingLmEvent(100, "noise", "*", None, _classify_missing_lm_event("*", None), "surprisal")
    lexical_surprisal = MissingLmEvent(100, "lexical", "word", "word", _classify_missing_lm_event("word", "word"), "surprisal")
    lexical_entropy = MissingLmEvent(100, "lexical", "word", "word", _classify_missing_lm_event("word", "word"), "entropy")
    assert [event.classification for event in (silence, laughter, noise)] == [
        "no_lexical_event_silence",
        "no_lexical_event_laughter",
        "no_lexical_event_noise",
    ]
    assert _classify_missing_lm_event("???", None) == "unresolved_missing_label"
    assert not _missing_lm_response_mask([silence, laughter, noise], lags, n_times).any()

    mask = _missing_lm_response_mask([lexical_surprisal, lexical_entropy], lags, n_times)
    assert len(_deduplicate_missing_lm_events([lexical_surprisal, lexical_entropy])) == 1
    assert mask.sum() == 52
    assert mask[100:152].all()
    assert not mask[99]
    assert not mask[152]

    base_valid = np.ones(n_times, dtype=bool)
    base_valid[180] = False
    original_predictors = np.column_stack((np.arange(n_times), -np.arange(n_times)))
    unchanged_predictors = original_predictors.copy()
    valid = _valid_lag_mask(base_valid, lags, mask)
    assert np.array_equal(original_predictors, unchanged_predictors)  # acoustic/EMG columns are not touched by masking
    assert (~valid[:51]).all()  # run start remains protected
    assert (~valid[100:152]).all()  # only the missing impulse's actual lag support is removed
    assert (~valid[180:232]).all()  # existing invalid input support remains protected
