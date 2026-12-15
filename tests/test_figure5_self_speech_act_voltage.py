from __future__ import annotations

import numpy as np

from turntaking.revision.figure5_self_speech_act_voltage import (
    caption_text,
    exact_native_indices,
    time_edges,
    white_icefire,
)


def test_requested_topographies_are_exact_native_samples() -> None:
    times = np.arange(-2.0, 0.0, 1.0 / 64.0)
    indices = exact_native_indices(times, {"Early": -1.5, "Middle": -1.0, "Late": -0.25})
    assert indices == {"Early": 32, "Middle": 64, "Late": 112}
    assert [times[index] for index in indices.values()] == [-1.5, -1.0, -0.25]
    edges = time_edges(times)
    assert edges[-1] < 0.0
    assert len(edges) == len(times) + 1


def test_white_icefire_is_exactly_white_at_zero() -> None:
    cmap = white_icefire(["#174A7E", "#35B8C5", "#FFFFFF", "#F2A541", "#B3262E"])
    assert np.allclose(cmap(0.5)[:3], (1.0, 1.0, 1.0), atol=0.0)


def test_caption_states_joint_test_limitation_without_prohibited_word() -> None:
    verification = {
        "topographies": [
            {"label": "Early", "actual_time_s": -1.5},
            {"label": "Middle", "actual_time_s": -1.0},
            {"label": "Late", "actual_time_s": -0.25},
        ]
    }
    caption = caption_text(verification)
    assert "The joint category test does not establish significance of individual contrasts." in caption
    assert "".join(("omni", "bus")) not in caption.lower()
