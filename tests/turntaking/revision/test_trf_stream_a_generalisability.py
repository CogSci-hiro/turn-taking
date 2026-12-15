from __future__ import annotations

import numpy as np

from turntaking.revision.trf_stream_a_generalisability import (
    OUTCOMES,
    _outer_fits,
    _selection_score_paths,
    _variance_ratio,
)


def test_stream_a_r2_paths_match_direct_absolute_ridge() -> None:
    rng = np.random.default_rng(31)
    x_train = rng.normal(size=(35, 6))
    x_valid = rng.normal(size=(17, 6))
    y_train = {outcome: rng.normal(size=(35, 3)) for outcome in OUTCOMES}
    y_valid = {outcome: rng.normal(size=(17, 3)) for outcome in OUTCOMES}
    alphas = np.array([0.01, 2.0, 90.0])

    paths, undefined = _selection_score_paths(x_train, y_train, x_valid, y_valid, alphas)

    train_x = x_train - x_train.mean(axis=0)
    valid_x = x_valid - x_train.mean(axis=0)
    for outcome in OUTCOMES:
        expected = []
        train_y = y_train[outcome] - y_train[outcome].mean(axis=0)
        for alpha in alphas:
            coefficients = np.linalg.solve(
                train_x.T @ train_x + alpha * np.eye(train_x.shape[1]), train_x.T @ train_y
            )
            prediction = y_train[outcome].mean(axis=0) + valid_x @ coefficients
            sst = np.sum((y_valid[outcome] - y_valid[outcome].mean(axis=0)) ** 2, axis=0)
            expected.append(np.mean(1.0 - np.sum((y_valid[outcome] - prediction) ** 2, axis=0) / sst))
        np.testing.assert_allclose(paths[outcome], expected, atol=1e-10)
        assert undefined[outcome] == 0


def test_stream_a_shared_outer_fit_matches_direct_solve() -> None:
    rng = np.random.default_rng(37)
    x_train = rng.normal(size=(29, 5))
    x_test = rng.normal(size=(13, 5))
    y_train = {outcome: rng.normal(size=(29, 2)) for outcome in OUTCOMES}
    selected = {outcome: float(index + 1) for index, outcome in enumerate(OUTCOMES)}

    fitted = _outer_fits(x_train, y_train, x_test, selected)

    train_x = x_train - x_train.mean(axis=0)
    for outcome in OUTCOMES:
        train_y = y_train[outcome] - y_train[outcome].mean(axis=0)
        coefficients = np.linalg.solve(
            train_x.T @ train_x + selected[outcome] * np.eye(train_x.shape[1]), train_x.T @ train_y
        )
        intercept = y_train[outcome].mean(axis=0) - x_train.mean(axis=0) @ coefficients
        prediction = intercept + x_test @ coefficients
        np.testing.assert_allclose(fitted[outcome][0], coefficients, atol=1e-10)
        np.testing.assert_allclose(fitted[outcome][1], intercept, atol=1e-10)
        np.testing.assert_allclose(fitted[outcome][2], prediction, atol=1e-10)


def test_variance_ratio_ignores_constant_offset() -> None:
    observed = np.column_stack((np.arange(8.0), np.arange(8.0) * 2.0))
    shifted = observed + np.array([100.0, -50.0])
    np.testing.assert_allclose(_variance_ratio(shifted, observed), np.ones(2))
