from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from turntaking.revision.figure5_self_speech_act_voltage import (
    exact_native_indices,
    white_icefire,
)
from turntaking.revision.figure5_self_speech_act_voltage_followup import (
    _input_paths,
    caption_text,
    contiguous_true_runs,
    nearest_native_indices,
)


def test_source_plotter_resolves_from_checkout_with_materialized_config(tmp_path: Path) -> None:
    checkout = Path(__file__).resolve().parents[1]
    name = "figure5_self_speech_act_voltage_followup_v4_requested_times.yaml"
    config = yaml.safe_load((checkout / "configs/revision" / name).read_text(encoding="utf-8"))
    result_root = tmp_path / "results/v1"
    config_path = result_root / "resolved_configs/configs/revision" / name
    input_root = result_root / "analyses/part_a"
    config["paths"].update(
        source_release_root=str(result_root),
        input_root=str(input_root),
        analysis_config=str(config_path.with_name("self_act_linguistic_voltage_followup_v1.yaml")),
    )
    paths = _input_paths(config, config_path)
    assert paths["earlier_joint_plotter"] == checkout / config["paths"]["earlier_joint_plotter"]
    assert paths["earlier_joint_plotter"].is_file()
    assert paths["map_archive"] == input_root / "final_maps.npz"
    assert paths["analysis_config"] == Path(config["paths"]["analysis_config"])


def test_requested_topographies_are_exact_native_samples() -> None:
    times = np.arange(-2.0, 0.0, 1.0 / 64.0)
    indices = exact_native_indices(
        times,
        {"Early": -0.75, "Middle": -0.140625, "Late": -0.015625},
    )
    assert indices == {"Early": 80, "Middle": 119, "Late": 127}
    assert [times[index] for index in indices.values()] == [
        -0.75,
        -0.140625,
        -0.015625,
    ]


def test_requested_nominal_times_map_to_nearest_native_samples() -> None:
    times = np.arange(-2.0, 0.0, 1.0 / 64.0)
    indices = nearest_native_indices(
        times,
        {"Early": -0.75, "Middle": -0.1, "Late": 0.0},
    )
    assert indices == {"Early": 80, "Middle": 122, "Late": 127}
    assert [times[index] for index in indices.values()] == [
        -0.75,
        -0.09375,
        -0.015625,
    ]


def test_significance_runs_preserve_gaps_and_isolated_nodes() -> None:
    mask = np.array([False, True, True, False, True, False, True, True, True])
    assert contiguous_true_runs(mask) == [(1, 3), (4, 5), (6, 9)]


def test_white_icefire_is_exactly_white_at_zero() -> None:
    cmap = white_icefire(
        ["#174A7E", "#35B8C5", "#FFFFFF", "#F2A541", "#B3262E"]
    )
    assert np.allclose(cmap(0.5)[:3], (1.0, 1.0, 1.0), atol=0.0)


def test_caption_names_joint_test_and_limitation_without_prohibited_word() -> None:
    verification = {
        "topographies": [
            {"display_label_ms": "−750 ms", "native_index": 80, "actual_time_s": -0.75},
            {"display_label_ms": "−100 ms", "native_index": 122, "actual_time_s": -0.09375},
            {"display_label_ms": "0 ms", "native_index": 127, "actual_time_s": -0.015625},
        ]
    }
    caption = caption_text(verification)
    assert "joint 2-df test of SPP and MISC/other relative to FPP" in caption
    assert "does not establish either individual contrast as significant" in caption
    assert "834 corrected nodes" in caption
    assert "minimum corrected p = .003992" in caption
    assert "".join(("omni", "bus")) not in caption.lower()


def test_figure6_style_caption_describes_exact_saved_fields_and_masks() -> None:
    verification = {
        "topographies": [
            {"display_label_ms": "−750 ms", "native_index": 80, "actual_time_s": -0.75},
            {"display_label_ms": "−100 ms", "native_index": 122, "actual_time_s": -0.09375},
            {"display_label_ms": "0 ms", "native_index": 127, "actual_time_s": -0.015625},
        ]
    }
    caption = caption_text(verification, main_panel_mode="figure6_traces")
    assert "Figure 6 A/B channel-trace renderer" in caption
    assert "opaque thick sections" in caption
    assert "without channel averaging, smoothing, temporal interpolation" in caption
    assert "same Figure 6 A/B scalp-map-plus-channel-trace renderer" in caption
    assert "fully opaque" in caption
    assert "same linewidth as the corrected sections" in caption
    assert "does not indicate coefficient-level significance" in caption
