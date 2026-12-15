from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from turntaking.revision.figure6_duration_association_alternatives import (
    caption_text,
    contiguous_true_runs,
    isolated_true_indices,
    nearest_native_indices,
    scalp_colormap,
)


SCALP_STOPS = [
    (-1.00, "#485CE7"),
    (-0.75, "#7685ED"),
    (-0.50, "#A4AEF3"),
    (-0.25, "#D1D6F9"),
    (0.00, "#FFFFFF"),
    (0.25, "#F8C7D3"),
    (0.50, "#F08EA8"),
    (0.75, "#E9567C"),
    (1.00, "#E21D50"),
]


def test_requested_topographies_use_nearest_native_samples() -> None:
    times = np.arange(-2.0, 0.0, 1.0 / 64.0)
    indices = nearest_native_indices(times, [-1.0, -0.5, -0.1])
    assert indices == [64, 96, 122]
    assert np.array_equal(times[indices], [-1.0, -0.5, -0.09375])


def test_reference_scalp_palette_has_exact_stops_and_white_centre() -> None:
    cmap = scalp_colormap(SCALP_STOPS)
    expected = {
        0: (72, 92, 231),
        32: (118, 133, 237),
        64: (164, 174, 243),
        96: (209, 214, 249),
        128: (255, 255, 255),
        160: (248, 199, 211),
        192: (240, 142, 168),
        224: (233, 86, 124),
        256: (226, 29, 80),
    }
    for index, rgb8 in expected.items():
        rgb = tuple(round(value * 255) for value in cmap(index / 256.0)[:3])
        assert rgb == rgb8


def test_significance_segments_preserve_gaps_and_isolated_samples() -> None:
    mask = np.array([False, True, True, False, True, False, True, True, True])
    assert contiguous_true_runs(mask) == [(1, 3), (4, 5), (6, 9)]
    assert np.array_equal(isolated_true_indices(mask), [4])


def test_caption_states_descriptive_interval_and_negative_score_limits() -> None:
    verification = {
        "topographies": [
            {"actual_time_s": -1.0, "native_index": 64},
            {"actual_time_s": -0.5, "native_index": 96},
            {"actual_time_s": -0.09375, "native_index": 122},
        ],
        "alternatives": {
            "alpha": [
                {"display_label": "Self speech act", "events": 12017},
                {"display_label": "Content-word count", "events": 12014},
                {"display_label": "Total surprisal", "events": 11809},
                {"display_label": "Dependency length", "events": 7475},
            ]
        },
    }
    caption = caption_text(verification)
    required = (
        "Intervals are descriptive 95% dyad-bootstrap intervals. "
        "All absolute mean held-out R² values were negative."
    )
    assert required in caption
    assert "No significance test or model-superiority claim" in caption


def test_requested_topography_and_trace_styles_are_frozen() -> None:
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (root / "configs/revision/figure6_duration_association_alternatives_v1.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert config["palette"]["background_alpha"] == 0.12
    assert config["palette"]["background_blue"] == "#485CE7"
    assert config["palette"]["significant_blue"] == "#485CE7"
    assert config["palette"]["trace_colour_source"] == "shared_t_colormap"
    assert config["topographies"]["contour_levels"] == 6
    assert config["topographies"]["corrected_marker_size"] == 4.48
    assert config["topographies"]["corrected_marker_fill"] == "#4B5563"
    assert config["topographies"]["corrected_marker_outline"] == "#D1D5DB"
    assert config["topographies"]["extrapolate"] == "head"
    assert config["topographies"]["clip_at_head_outline"] is True
    assert config["topographies"]["contour_linestyle"] == "solid"
    assert config["topographies"]["montage"] == "biosemi64"
    assert config["topographies"]["sphere"] is None
    assert config["topographies"]["geometry_source"] == "mne.viz.plot_topomap"
    assert config["topographies"]["geometry_reference"] == "echo Figure 2"
    assert config["plot"]["colourbar_position"] == "below_upper_panels"
    assert config["plot"]["colourbar_vertical_offset"] == 0.066
    assert "legend_background" not in config["plot"]
    assert "legend_significant" not in config["plot"]
