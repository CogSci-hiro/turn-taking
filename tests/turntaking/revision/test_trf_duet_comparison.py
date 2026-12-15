from __future__ import annotations

import numpy as np

from turntaking.revision.trf_duet_comparison import (
    _channel_metrics,
    _duet_alpha_path,
    _duet_fit_predict,
    _pearson_alpha_paths,
    _select_alpha,
)


def test_channel_metrics_retains_negative_r2_and_flags_constant_correlation() -> None:
    observed = np.column_stack((np.arange(6.0), np.arange(6.0)))
    prediction = np.column_stack((10.0 - np.arange(6.0), np.ones(6)))
    result = _channel_metrics(observed, prediction)
    assert result["prediction_r2"][0] < 0.0
    assert np.isnan(result["pearson_r"][1])
    assert bool(result["constant_prediction"][1])


def test_tie_rules_are_explicit() -> None:
    alphas = np.array([0.1, 1.0, 10.0])
    path = np.array([0.2, 0.2, 0.1])
    assert _select_alpha(path, alphas, larger_tie=False) == 0.1
    assert _select_alpha(path, alphas, larger_tie=True) == 1.0


def test_corrected_pearson_path_matches_brute_force_predictions() -> None:
    rng = np.random.default_rng(5)
    x_train = rng.normal(size=(31, 5))
    x_valid = rng.normal(size=(13, 5))
    y_train = {name: rng.normal(size=(31, 3)) for name in ("erp_voltage", "log_alpha_power", "log_beta_power")}
    y_valid = {name: rng.normal(size=(13, 3)) for name in y_train}
    alphas = np.array([0.1, 3.0, 100.0])
    paths, undefined = _pearson_alpha_paths(x_train, y_train, x_valid, y_valid, alphas)
    xc = x_train - x_train.mean(axis=0)
    xv = x_valid - x_train.mean(axis=0)
    for outcome in y_train:
        expected = []
        for alpha in alphas:
            yc = y_train[outcome] - y_train[outcome].mean(axis=0)
            coef = np.linalg.solve(xc.T @ xc + alpha * np.eye(xc.shape[1]), xc.T @ yc)
            pred = y_train[outcome].mean(axis=0) + xv @ coef
            channel_r = np.asarray(
                [np.corrcoef(y_valid[outcome][:, channel], pred[:, channel])[0, 1] for channel in range(3)]
            )
            expected.append(np.nanmean(channel_r))
        np.testing.assert_allclose(paths[outcome], expected, atol=1e-10)
        assert not undefined[outcome].any()


def test_duet_normalized_penalty_path_and_fit_match_direct_solve() -> None:
    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(40, 6))
    y_train = rng.normal(size=(40, 4))
    x_test = rng.normal(size=(17, 6))
    y_test = rng.normal(size=(17, 4))
    alphas = np.array([0.01, 2.0])
    path, undefined = _duet_alpha_path(x_train, y_train, x_test, y_test, alphas)
    expected = []
    for alpha in alphas:
        x_mean, x_std = x_train.mean(axis=0), x_train.std(axis=0)
        y_mean, y_std = y_train.mean(axis=0), y_train.std(axis=0)
        xz = (x_train - x_mean) / x_std
        yz = (y_train - y_mean) / y_std
        xt = (x_test - x_mean) / x_std
        eigenvalues = np.linalg.eigvalsh(xz.T @ xz)
        normalizer = np.mean(eigenvalues[eigenvalues > np.finfo(float).eps])
        coef = np.linalg.solve(xz.T @ xz + normalizer * alpha * np.eye(xz.shape[1]), xz.T @ yz)
        direct = (xt @ coef) * y_std + y_mean
        fitted, _ = _duet_fit_predict(x_train, y_train, x_test, float(alpha))
        np.testing.assert_allclose(fitted, direct, atol=1e-10)
        expected.append(
            np.nanmean([np.corrcoef(y_test[:, channel], direct[:, channel])[0, 1] for channel in range(4)])
        )
    np.testing.assert_allclose(path, expected, atol=1e-10)
    assert not undefined.any()
