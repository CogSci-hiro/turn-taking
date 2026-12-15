from pathlib import Path

import json
import numpy as np
import pytest
import yaml

from turntaking.revision.supplementary_figure_s3_pre_review_erp_joint import (
    apply_diagnostic_epoch_preprocessing,
)


ROOT = Path(__file__).resolve().parents[1]


def test_s3_frozen_condition_and_topomap_order() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/revision/supplementary_figure_s3_pre_review_erp_joint_v1.yaml").read_text()
    )
    assert config["pre_review_plotter"]["condition_order"] == ["long", "short", "fast", "slow"]
    assert config["plot"]["panel_labels"] == ["A", "B", "C", "D"]
    assert config["plot"]["topomap_requested_times_seconds"] == [-2.0, -1.5, -1.0, -0.5, 0.0]
    assert config["source"] == {
        "dataset": "original",
        "validity_mask": "valid_raw_mask",
        "units": "volts",
        "description": "saved cleaned broadband voltage before TRF nuisance subtraction",
    }
    assert config["splits"]["proposed_100ms_threshold_applied"] is False


def test_s3_current_version_uses_trf_adjusted_voltage() -> None:
    config = yaml.safe_load(
        (ROOT / "configs/revision/supplementary_figure_s3_pre_review_erp_joint_v2_trf_adjusted.yaml").read_text()
    )
    assert config["pre_review_plotter"]["condition_order"] == ["long", "short", "fast", "slow"]
    assert config["plot"]["panel_labels"] == ["A", "B", "C", "D"]
    assert config["plot"]["topomap_requested_times_seconds"] == [-2.0, -1.5, -1.0, -0.5, 0.0]
    assert config["source"] == {
        "dataset": "adjusted",
        "validity_mask": "valid_lag_mask",
        "units": "volts",
        "description": "saved cleaned broadband voltage after TRF nuisance subtraction",
    }
    assert config["upstream_preprocessing"]["source_bandpass_hz"] == [0.1, 30.0]
    assert config["upstream_preprocessing"]["source_sfreq_hz"] == 512.0
    assert "before" in config["upstream_preprocessing"]["stage"]
    assert config["splits"]["proposed_100ms_threshold_applied"] is False


def test_s3_vertical_exact_legacy_diagnostic_layout() -> None:
    config = yaml.safe_load(
        (
            ROOT
            / "configs/revision/supplementary_figure_s3_pre_review_erp_joint_v5_vertical_exact_legacy.yaml"
        ).read_text()
    )
    assert config["status"] == "official_latest"
    assert config["plot"]["renderer_mode"] == "exact_legacy_function"
    assert config["plot"]["composition_layout"] == "vertical_stack"
    assert config["plot"]["panel_label_x"] == -0.10
    assert config["plot"]["figure_width_inches"] == 12.0
    assert config["plot"]["figure_height_inches"] == 17.2


def test_s3_detrend_baseline_diagnostic_removes_linear_trend_and_preserves_nan() -> None:
    times = np.asarray([-1.0, 0.0, 1.0, 2.0])
    voltage = np.asarray([[[1.0, 3.0, 5.0, np.nan], [6.0, 5.0, 4.0, np.nan]]])
    config = {
        "diagnostic_preprocessing": {
            "enabled": True,
            "purpose": "unit test",
            "linear_detrend_order": 1,
            "baseline_interval_seconds": [-1.0, 2.0],
        }
    }

    transformed, diagnostics = apply_diagnostic_epoch_preprocessing(voltage, times, config)

    assert diagnostics is not None
    assert diagnostics["invalid_sample_mask_preserved"] is True
    np.testing.assert_allclose(transformed[0, :, :3], 0.0, atol=1e-12)
    assert np.isnan(transformed[0, :, 3]).all()
    assert diagnostics["baseline_after_both_rms_uv"] <= 1e-12


@pytest.mark.archived_reference
def test_s3_saved_independent_verification_passes() -> None:
    root = ROOT / "outputs/revision/supplementary_figure_s3_pre_review_erp_joint/v5_vertical_exact_legacy"
    verification = json.loads((root / "independent_verification.json").read_text())
    assert verification["all_passed"] is True
    assert verification["maximum_mean_error_uv"] <= 1e-12
    for extension in ("png", "svg", "pdf"):
        path = root / f"Supplementary_Figure_S3_TRF_adjusted_detrend_baseline_vertical_exact_legacy_v5.{extension}"
        assert path.is_file() and path.stat().st_size > 10_000
    official = json.loads((root / "OFFICIAL_FIGURE.json").read_text())
    assert official["figure_number"] == "S3"
    assert official["status"] == "official_latest"
