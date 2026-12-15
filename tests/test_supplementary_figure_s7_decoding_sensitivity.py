from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/revision/supplementary_figure_s7_decoding_sensitivity_v1.yaml"
OUTPUT = ROOT / "outputs/revision/supplementary_figure_s7_decoding_sensitivity/v1"
SENSITIVITY = ROOT / "outputs/revision/decoding_partner_act_sensitivity/v1"
BINARY = ROOT / "outputs/revision/binary_partner_adjusted_decoding/v1"


def test_s7_uses_figure7_palette_and_hash_pinned_components() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    figure7 = yaml.safe_load(
        (ROOT / config["inputs"]["figure7_config"]).read_text(encoding="utf-8")
    )
    assert config["render"]["matrix_cmap"] == figure7["render"]["matrix_cmap"] == "PuOr_r"
    assert config["render"]["matrix_vmin"] == 0.46
    assert config["render"]["matrix_vmax"] == 0.54
    assert config["render"]["chance"] == 0.5
    assert config["render"]["duration_color"] == "#010fcc"
    assert config["render"]["latency_color"] == "#e50000"
    assert config["render"]["binary_color"] == "#269569"
    assert config["pre_review_plotter"] == figure7["pre_review_plotter"]


@pytest.mark.archived_reference
def test_s7_saved_plot_data_are_source_exact() -> None:
    with np.load(OUTPUT / "plotted_data.npz", allow_pickle=False) as plotted, np.load(
        SENSITIVITY / "observed/observed_matrices.npz", allow_pickle=False
    ) as sensitivity, np.load(
        SENSITIVITY / "inference/joint_max_inference.npz", allow_pickle=False
    ) as inference, np.load(
        BINARY / "observed/group_scores.npz", allow_pickle=False
    ) as binary:
        assert np.array_equal(plotted["times"], sensitivity["times"])
        for target in ("duration", "latency"):
            assert np.array_equal(
                plotted[f"{target}_adjusted_participant_auc"],
                sensitivity[f"{target}_sensitivity_participant_auc"],
            )
            assert np.array_equal(
                plotted[f"{target}_reference_participant_auc"],
                sensitivity[f"{target}_reference_participant_auc"],
            )
            assert np.array_equal(
                plotted[f"{target}_significant"], inference[f"{target}_significant"]
            )
        assert np.array_equal(
            plotted["binary_dyad_balanced_accuracy"], binary["dyad_balanced_accuracy"]
        )
        assert not plotted["binary_significant"].any()


@pytest.mark.archived_reference
def test_s7_verification_matches_frozen_reference_values() -> None:
    verification = json.loads((OUTPUT / "verification.json").read_text(encoding="utf-8"))
    assert verification["status"] == "passed"
    assert verification["reference_arrays_exact"] is True
    assert verification["matrix_palette_matches_figure7"] is True
    assert verification["binary_curve_green"] is True
    assert verification["binary_overlay_all_false"] is True
    assert verification["panels"]["duration"]["corrected_cells"] == 900
    assert verification["panels"]["latency"]["corrected_cells"] == 134
    assert np.isclose(verification["panels"]["duration"]["mean_diagonal"], 0.52363505)
    assert np.isclose(verification["panels"]["latency"]["mean_diagonal"], 0.51659354)
    assert np.isclose(verification["panels"]["binary"]["mean_diagonal"], 0.50267622)
    assert verification["panels"]["binary"]["inference_status"] == "stopped_for_futility"
    assert verification["panels"]["binary"]["corrected_map_present"] is False
    independent = json.loads(
        (OUTPUT / "independent_verification.json").read_text(encoding="utf-8")
    )
    assert independent["status"] == "passed"
    assert all(independent["checks"].values())


@pytest.mark.archived_reference
def test_s7_exports_and_documentation_exist() -> None:
    stem = OUTPUT / "Supplementary_Figure_S7_decoding_sensitivity_v1"
    for suffix in ("png", "svg", "pdf"):
        assert stem.with_suffix(f".{suffix}").is_file()
    for name in (
        "CAPTION.md",
        "SOURCE_MANIFEST.json",
        "PLOTTING_CONFIG.json",
        "VERIFICATION.md",
        "REPRODUCE.md",
    ):
        assert (OUTPUT / name).is_file()
    official = json.loads((OUTPUT / "OFFICIAL_FIGURE.json").read_text(encoding="utf-8"))
    assert official["figure"] == "S7"
    assert official["status"] == "official_latest"
    assert official["version"] == "supplementary_figure_s7_decoding_sensitivity_v1"
