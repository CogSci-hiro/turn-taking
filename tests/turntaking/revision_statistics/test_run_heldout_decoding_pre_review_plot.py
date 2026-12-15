import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from turntaking.revision_statistics.run_heldout_decoding_pre_review_plot import _cluster_adapter


def test_cluster_adapter_preserves_mask() -> None:
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 2] = True
    mask[3, 1] = True
    clusters, p_values = _cluster_adapter(mask)
    reconstructed = np.zeros_like(mask)
    reconstructed[tuple(clusters[0].T)] = True
    assert np.array_equal(mask, reconstructed)
    assert np.array_equal(p_values, np.asarray([0.0]))


def test_cluster_adapter_handles_empty_mask() -> None:
    clusters, p_values = _cluster_adapter(np.zeros((3, 3), dtype=bool))
    assert clusters == []
    assert p_values.size == 0


def test_figure7_configuration_changes_only_the_matrix_palette() -> None:
    root = Path(__file__).resolve().parents[3]
    legacy = yaml.safe_load(
        (root / "configs/revision/run_heldout_decoding_pre_review_plotter_v1.yaml").read_text()
    )
    figure7 = yaml.safe_load(
        (root / "configs/revision/run_heldout_decoding_pre_review_plotter_v2_puor.yaml").read_text()
    )
    assert figure7["pre_review_plotter"] == legacy["pre_review_plotter"]
    assert figure7["inputs"]["observed"] == legacy["inputs"]["observed"]
    assert figure7["inputs"]["inference"] == legacy["inputs"]["inference"]
    for key in ("p_threshold", "diagonal_ymax", "png_dpi", "correct_legacy_axis_unit_text"):
        assert figure7["render"][key] == legacy["render"][key]
    assert figure7["render"]["expected_original_matrix_cmap"] == "RdBu_r"
    assert figure7["render"]["matrix_cmap"] == "PuOr_r"


@pytest.mark.archived_reference
def test_saved_figure7_verification_confirms_palette_only_change() -> None:
    root = Path(__file__).resolve().parents[3]
    verification = json.loads(
        (
            root
            / "outputs/revision/run_heldout_duration_latency_decoding_pre_review_plotter/v2_puor/VERIFICATION.json"
        ).read_text()
    )
    assert verification["passed"] is True
    assert verification["plotted_arrays_and_masks_unchanged"] is True
    assert verification["significance_masks_exact"] is True
    assert verification["rendered_matrix_colormaps"] == ["PuOr_r", "PuOr_r"]
    assert verification["colorbar_colormap"] == "PuOr_r"
    assert verification["only_intentional_matrix_style_change_is_palette"] is True
    assert verification["matrix_limits_centered_on_chance"] is True
