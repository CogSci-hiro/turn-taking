from __future__ import annotations

import json

import numpy as np
import pytest
from matplotlib.figure import Figure

from turntaking.revision_statistics import decoding_partner_act_sensitivity as analysis
from turntaking.revision_statistics.decoding_partner_act_sensitivity import (
    apply_partner_act_adjustment,
    fit_partner_act_adjustment,
)


def test_fold_local_adjustment_equalises_observed_training_categories() -> None:
    rng = np.random.default_rng(7)
    categories = np.asarray(["FPP"] * 4 + ["SPP"] * 5 + ["Mixed"] * 3)
    x = rng.normal(size=(len(categories), 64, 128))
    x[categories == "SPP"] += 2.0
    x[categories == "Mixed"] -= 1.0
    levels = ["FPP", "SPP", "MISC/other", "Mixed", "Unknown/unresolved"]
    overall, deviations = fit_partner_act_adjustment(x, categories, levels)
    adjusted = apply_partner_act_adjustment(x, categories, levels, deviations)
    for level in np.unique(categories):
        np.testing.assert_allclose(adjusted[categories == level].mean(axis=0), overall, atol=1e-12)
    assert np.isnan(deviations[levels.index("MISC/other")]).all()


def test_absent_test_category_is_rejected_not_zero_filled() -> None:
    x = np.zeros((4, 64, 128))
    categories = np.asarray(["FPP", "FPP", "SPP", "SPP"])
    levels = ["FPP", "SPP", "MISC/other", "Mixed", "Unknown/unresolved"]
    _, deviations = fit_partner_act_adjustment(x, categories, levels)
    with pytest.raises(ValueError, match="absent or unknown"):
        apply_partner_act_adjustment(x[:1], np.asarray(["Mixed"]), levels, deviations)


def test_adjustment_is_time_specific() -> None:
    x = np.zeros((4, 64, 128))
    categories = np.asarray(["FPP", "FPP", "SPP", "SPP"])
    x[categories == "SPP", 3, 17] = 4.0
    levels = ["FPP", "SPP"]
    _, deviations = fit_partner_act_adjustment(x, categories, levels)
    assert deviations[1, 3, 17] == pytest.approx(2.0)
    assert deviations[1, 3, 18] == pytest.approx(0.0)


def test_null_pool_respects_allocated_workers_and_reuses_atomic_checkpoints(tmp_path, monkeypatch):
    output = tmp_path / "sensitivity"
    reference = tmp_path / "reference"
    subjects = ["sub-001", "sub-002"]
    config = {
        "paths": {"output_root": str(output), "reference_output": str(reference)},
        "null": {"maximum_resamples": 4, "batch_size": 2},
        "resources": {"workers": 4},
    }
    freeze = output / "frozen/specification.json"
    analysis._atomic_json(freeze, {})
    analysis._atomic_json(reference / "frozen/specification.json", {"eligible_participants": subjects})
    schedule = reference / "frozen/null_schedule.npz"
    analysis._atomic_npz(schedule, offsets=np.zeros((4, 4), dtype=int))
    (reference / "frozen/fold_eligibility.csv").write_text("scorable_auc\nTrue\n")
    analysis._atomic_npz(output / "observed/observed_matrices.npz", times=np.arange(128))

    saved = {}
    for index, subject in enumerate(subjects):
        for target in analysis.TARGETS:
            path = analysis._null_path(output, subject, target, 0, 2)
            signature = analysis._json_hash({
                "algorithm": analysis.ALGORITHM,
                "freeze": analysis._sha256(freeze),
                "schedule": analysis._sha256(schedule),
                "subject": subject, "target": target, "start": 0, "stop": 2,
            })
            auc = 0.5 + index / 4 if target == "duration" else 0.5
            analysis._atomic_npz(path, signature=np.asarray(signature), participant_auc=np.full((2, 128, 128), auc))
            saved[path] = path.read_bytes()

    create_pool = analysis.ProcessPoolExecutor
    allocations = []

    def recording_pool(*, max_workers, mp_context):
        allocations.append(max_workers)
        return create_pool(max_workers=max_workers, mp_context=mp_context)

    monkeypatch.setattr(analysis, "ProcessPoolExecutor", recording_pool)
    monkeypatch.setenv("TURNTAKING_PARTNER_ACT_WORKERS", "2")
    state_path = analysis.null(tmp_path / "config.yaml", config, batch_start=0)

    assert allocations == [2]
    assert json.loads(state_path.read_text())["completed_null_resamples"] == 2
    assert all(path.read_bytes() == contents for path, contents in saved.items())
    with np.load(output / "null/group_batches/resamples-000-001.npz", allow_pickle=False) as group:
        np.testing.assert_array_equal(group["joint_maximum_above_chance"], np.full(2, 0.125))


def test_shared_auc_colorbar_is_clear_of_the_difference_panel(tmp_path, monkeypatch):
    output = tmp_path / "sensitivity"
    reference = tmp_path / "reference"
    config = {"paths": {"output_root": str(output), "reference_output": str(reference)}}
    grid = (analysis.N_TIMES, analysis.N_TIMES)
    observed = {"times": np.arange(-analysis.N_TIMES, 0) / 64}
    inference = {}
    for target in analysis.TARGETS:
        for matrix_name, participant_name, score in (
            ("reference", "reference", 0.53),
            ("partner_act_adjusted", "sensitivity", 0.52),
            ("paired_change", "difference", -0.01),
        ):
            observed[f"{target}_{matrix_name}_group_auc"] = np.full(grid, score)
            observed[f"{target}_{participant_name}_participant_auc"] = np.full((2, *grid), score)
        observed[f"{target}_difference_participant_auc"][0] -= .01
        observed[f"{target}_difference_participant_auc"][1] += .01
        inference[f"{target}_significant"] = np.zeros(grid, dtype=bool)
    analysis._atomic_npz(output / "observed/observed_matrices.npz", **observed)
    for root in (output, reference):
        analysis._atomic_npz(root / "inference/joint_max_inference.npz", **inference)
    checked = []

    def check_export(figure, path, **kwargs):
        if path.suffix == ".png":
            figure.canvas.draw()
            shared_bar = figure.axes[-2].get_tightbbox(figure.canvas.get_renderer())
            difference_panel = figure.axes[5].get_window_extent()
            assert shared_bar.x1 < difference_panel.x0
            lower, upper = figure.axes[2].get_ylim()
            interval_lower, interval_upper = figure.axes[2].dataLim.intervaly
            assert lower < interval_lower < interval_upper < upper
            checked.append(path.name)

    monkeypatch.setattr(Figure, "savefig", check_export)
    analysis._plot(config)

    assert len(checked) == 2
