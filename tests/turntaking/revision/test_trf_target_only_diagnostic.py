from __future__ import annotations

import numpy as np

from turntaking.revision.trf_target_only_diagnostic import _r2_alpha_path


def test_target_only_r2_path_matches_direct_absolute_ridge() -> None:
    rng = np.random.default_rng(19)
    x_train = rng.normal(size=(37, 7))
    y_train = rng.normal(size=(37, 4))
    x_valid = rng.normal(size=(15, 7))
    y_valid = rng.normal(size=(15, 4))
    alphas = np.array([0.01, 0.7, 40.0])

    observed, undefined = _r2_alpha_path(x_train, y_train, x_valid, y_valid, alphas)

    x_mean = x_train.mean(axis=0)
    y_mean = y_train.mean(axis=0)
    train_x = x_train - x_mean
    train_y = y_train - y_mean
    valid_x = x_valid - x_mean
    expected = []
    for alpha in alphas:
        coefficients = np.linalg.solve(
            train_x.T @ train_x + alpha * np.eye(train_x.shape[1]),
            train_x.T @ train_y,
        )
        prediction = y_mean + valid_x @ coefficients
        sst = np.sum((y_valid - y_valid.mean(axis=0)) ** 2, axis=0)
        channel_r2 = 1.0 - np.sum((y_valid - prediction) ** 2, axis=0) / sst
        expected.append(np.mean(channel_r2))

    np.testing.assert_allclose(observed, expected, atol=1e-10)
    assert undefined == 0


def test_target_only_r2_path_counts_constant_validation_channels() -> None:
    rng = np.random.default_rng(23)
    x_train = rng.normal(size=(25, 3))
    x_valid = rng.normal(size=(11, 3))
    y_train = rng.normal(size=(25, 2))
    y_valid = np.column_stack((rng.normal(size=11), np.ones(11)))

    path, undefined = _r2_alpha_path(x_train, y_train, x_valid, y_valid, np.array([1.0, 10.0]))

    assert undefined == 1
    assert np.isfinite(path).all()
