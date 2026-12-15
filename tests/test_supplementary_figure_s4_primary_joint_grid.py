from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/revision/supplementary_figure_s4_primary_joint_grid_v1.yaml"
OUTPUT = ROOT / "outputs/revision/supplementary_figure_s4_primary_joint_grid/v1"
SOURCE = ROOT / "results/revised_primary_lmeeeg/v1"


def _config():
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def test_grid_and_frozen_source_contract():
    config = _config()
    assert [row["target"] for row in config["grid"]["rows"]] == ["MD", "ML", "MA"]
    assert [column["signal"] for column in config["grid"]["columns"]] == [
        "erp_voltage",
        "log_alpha_power",
        "log_beta_power",
    ]
    letters = [
        config["grid"]["panel_letters"][row["target"]][column["signal"]]
        for row in config["grid"]["rows"]
        for column in config["grid"]["columns"]
    ]
    assert letters == list("ABCDEFGHI")
    assert config["expected_corrected_nodes"] == {
        "MD": {"erp_voltage": 0, "log_alpha_power": 825, "log_beta_power": 975},
        "ML": {"erp_voltage": 0, "log_alpha_power": 31, "log_beta_power": 0},
        "MA": {"erp_voltage": 332, "log_alpha_power": 149, "log_beta_power": 1},
    }
    assert config["style"]["t"]["topography_indices"] == [64, 96, 122]
    assert config["style"]["f"]["topography_indices"] == [80, 122, 127]
    assert config["style"]["t"]["background_color"] == "#000000"
    assert config["style"]["f"]["background_color"] == "#000000"
    assert config["plot"]["font_scale"] == 2.0
    assert config["status"] == "official_latest"


@pytest.mark.archived_reference
def test_saved_arrays_equal_authoritative_maps():
    with np.load(OUTPUT / "plotted_arrays.npz", allow_pickle=False) as plotted:
        assert plotted["channels"].shape == (64,)
        assert plotted["times_s"].shape == (128,)
        for panel, target, signal in (
            ("A", "MD", "erp_voltage"),
            ("B", "MD", "log_alpha_power"),
            ("C", "MD", "log_beta_power"),
            ("D", "ML", "erp_voltage"),
            ("E", "ML", "log_alpha_power"),
            ("F", "ML", "log_beta_power"),
            ("G", "MA", "erp_voltage"),
            ("H", "MA", "log_alpha_power"),
            ("I", "MA", "log_beta_power"),
        ):
            with np.load(SOURCE / f"final_maps__{target}__{signal}.npz", allow_pickle=False) as source:
                assert np.array_equal(plotted[f"{panel}_statistic"], source["observed_statistic"])
                assert np.array_equal(
                    plotted[f"{panel}_significant"].astype(bool),
                    source["final_corrected_p"] <= 0.05,
                )


@pytest.mark.archived_reference
def test_completed_verification_and_isolated_node():
    verification = json.loads((OUTPUT / "verification.json").read_text(encoding="utf-8"))
    assert verification["source_package_verified"] is True
    assert verification["primary_four_contrast_speech_act_verified"] is True
    assert verification["statistic_unit_conversion_applied"] is False
    assert verification["isolated_beta_speech_act_node_preserved"] is True
    assert verification["panels"]["I"]["source_corrected_nodes"] == 1
    assert verification["panels"]["I"]["trace"]["isolated_significant_nodes"] == 1
    assert all(
        verification["panels"][panel]["trace"]["background_color"] == "#000000"
        for panel in "ABCDEFGHI"
    )
    assert verification["source_order"] == list("ABCDEFGHI")


@pytest.mark.archived_reference
def test_exports_and_renderer_provenance_exist():
    verification = json.loads((OUTPUT / "verification.json").read_text(encoding="utf-8"))
    for suffix in ("png", "svg", "pdf"):
        assert Path(verification["exports"][suffix]["path"]).is_file()
    assert verification["shared_renderer"].endswith("draw_joint_statistic_axes")
    assert (OUTPUT / "CAPTION.md").is_file()
    assert (OUTPUT / "PLOTTING_CONFIG.yaml").is_file()
    assert (OUTPUT / "REPRODUCE.md").is_file()
    assert (OUTPUT / "provenance.json").is_file()
    official = json.loads((OUTPUT / "OFFICIAL_FIGURE.json").read_text(encoding="utf-8"))
    assert official["status"] == "official_latest"
    assert official["figure_number"] == "S4"
