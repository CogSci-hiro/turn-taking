from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from turntaking.revision_statistics import temporal_generalisation_full_cohort as full
from turntaking.revision_statistics import temporal_generalisation_pilot as pilot


def test_full_cohort_config_retains_literal_null_section() -> None:
    path = Path("configs/revision/stream_e_temporal_generalisation_full_cohort_v2.yaml")
    config = yaml.safe_load(path.read_text())
    assert "null" in config
    assert None not in config
    assert config["null"]["repetitions"] == 1000


def _metadata() -> pd.DataFrame:
    rows = []
    for subject, n in (("sub-a", 5), ("sub-b", 7)):
        for index in range(n):
            rows.append(
                {
                    "event_id": f"{subject}-{index}",
                    "subject_id": subject,
                    "dyad_id": "dyad-a",
                    "run": 1,
                    "self_onset_s": float(index * (index + 1)),
                    "time_within_run": float(index * (index + 1)),
                    "latency": index / 10,
                    "log_other_duration": np.sin(index),
                    "log_self_duration": index / 3 + np.cos(index),
                }
            )
    return pd.DataFrame(rows)


def test_shared_fraction_maps_within_each_speaker_run_and_is_deterministic() -> None:
    metadata = _metadata()
    fitted, residual, _ = full._reduced_components(metadata)
    keys = full._dyad_run_keys(metadata)
    fractions = np.array([[0.0], [0.51]])
    first, assignments = full._null_targets(metadata, fitted, residual, keys, fractions)
    second, _ = full._null_targets(metadata, fitted, residual, keys, fractions)
    np.testing.assert_array_equal(first, second)
    assert assignments.groupby(["repetition_row", "dyad_id", "run"]).shared_fraction.nunique().eq(1).all()
    offsets = assignments.loc[assignments.repetition_row.eq(1)].set_index("subject_id").speaker_offset
    assert offsets["sub-a"] == 2
    assert offsets["sub-b"] == 3
    assert (assignments.speaker_offset < assignments.events).all()
    for subject, group in metadata.groupby("subject_id"):
        indices = group.sort_values("self_onset_s").index.to_numpy()
        np.testing.assert_allclose(
            np.sort(first[indices, 1] - fitted[indices]), np.sort(residual[indices])
        )


def test_shift_fraction_generation_is_repetition_addressable() -> None:
    together = full._shift_fractions(17, [3, 8], 4)
    separate = np.vstack(
        (full._shift_fractions(17, [3], 4), full._shift_fractions(17, [8], 4))
    )
    np.testing.assert_array_equal(together, separate)


def test_batch_temporal_correlations_match_scalar_prediction_scores() -> None:
    rng = np.random.default_rng(4)
    train_eeg = rng.normal(size=(55, 5, 6)).astype(np.float32)
    test_eeg = rng.normal(size=(21, 5, 6)).astype(np.float32)
    train_targets = rng.normal(size=(55, 2))
    test_targets = rng.normal(size=(21, 2))
    alphas = np.array([0.1, 10.0])
    batch = full._batch_temporal_correlations(
        train_eeg, train_targets, test_eeg, test_targets, alphas
    )
    for repetition in range(2):
        predictions, _, _ = pilot._fit_temporal_cube(
            train_eeg, train_targets[:, repetition], test_eeg, alphas[repetition]
        )
        scalar = pilot._score_prediction_cube(
            test_targets[:, repetition], predictions
        )["pearson_r"]
        np.testing.assert_allclose(batch[repetition], scalar, atol=2e-6)


def test_batch_diagonal_tuning_matches_scalar_paths() -> None:
    rng = np.random.default_rng(8)
    train_eeg = rng.normal(size=(48, 4, 5)).astype(np.float32)
    valid_eeg = rng.normal(size=(19, 4, 5)).astype(np.float32)
    train_targets = rng.normal(size=(48, 2))
    valid_targets = rng.normal(size=(19, 2))
    alphas = np.logspace(-2, 2, 5)
    batch = full._batch_diagonal_tuning(
        train_eeg, train_targets, valid_eeg, valid_targets, alphas
    )
    for repetition in range(2):
        scalar = pilot._diagonal_ridge_path(
            train_eeg,
            train_targets[:, repetition],
            valid_eeg,
            valid_targets[:, repetition],
            alphas,
        )
        np.testing.assert_allclose(batch[:, repetition], np.nanmean(scalar, axis=0), atol=2e-6)
