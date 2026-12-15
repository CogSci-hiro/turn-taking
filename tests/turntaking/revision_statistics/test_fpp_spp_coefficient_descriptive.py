"""Focused tests for saved FPP/SPP coefficient-change descriptions."""

from __future__ import annotations

import numpy as np
import pytest

from turntaking.revision_statistics.fpp_spp_coefficient_descriptive import (
    coefficient_change_metrics,
)


def test_coefficient_change_metrics_identifies_uniform_gain() -> None:
    before = np.array([[1.0, -2.0], [3.0, -4.0]])
    after = 2.0 * before

    result = coefficient_change_metrics(before, after)

    assert result["map_correlation"] == pytest.approx(1.0)
    assert result["cosine_similarity"] == pytest.approx(1.0)
    assert result["adjusted_to_comparison_rms_ratio"] == pytest.approx(2.0)
    assert result["projection_gain"] == pytest.approx(2.0)
    assert result["difference_rms"] == pytest.approx(result["comparison_rms"])
    assert result["remaining_pattern_rms"] == pytest.approx(0.0, abs=1e-15)


def test_coefficient_change_metrics_separates_gain_from_pattern_change() -> None:
    before = np.array([[1.0, 0.0], [-1.0, 0.0]])
    after = np.array([[0.5, 1.0], [-0.5, 1.0]])

    result = coefficient_change_metrics(before, after)

    assert result["projection_gain"] == pytest.approx(0.5)
    assert result["remaining_pattern_rms"] == pytest.approx(np.sqrt(0.5))
    assert result["remaining_pattern_to_comparison_rms"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        (np.ones((2, 2)), np.ones((4,)), "same nonempty shape"),
        (np.empty((0, 2)), np.empty((0, 2)), "same nonempty shape"),
        (np.zeros((2, 2)), np.ones((2, 2)), "all-zero comparison"),
        (np.array([[np.nan]]), np.ones((1, 1)), "must be finite"),
    ],
)
def test_coefficient_change_metrics_rejects_invalid_maps(
    before: np.ndarray,
    after: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        coefficient_change_metrics(before, after)
