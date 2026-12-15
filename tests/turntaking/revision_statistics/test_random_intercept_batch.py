from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from turntaking.revision_statistics.random_intercept_batch import (
    fit_predict_random_intercept_batch,
)


def test_batched_reml_agrees_with_statsmodels_and_uses_known_intercepts():
    from statsmodels.regression.mixed_linear_model import MixedLM

    rng = np.random.default_rng(20261003)
    groups = np.repeat(["s1", "s2", "s3", "s4"], 24)
    predictor = rng.normal(size=groups.size)
    x = np.column_stack((np.ones(groups.size), predictor))
    effects = {
        key: value for key, value in zip(np.unique(groups), rng.normal(0, 0.7, 4))
    }
    y = (
        0.3
        + 0.8 * predictor
        + np.asarray([effects[g] for g in groups])
        + rng.normal(0, 0.4, groups.size)
    )
    test_x = x[[0, 25, 50, 75]]
    test_groups = groups[[0, 25, 50, 75]]
    result = fit_predict_random_intercept_batch(
        x, groups, y[:, None], test_x, test_groups
    )
    fit = MixedLM(endog=y, exog=x, groups=groups, exog_re=np.ones((len(y), 1))).fit(
        reml=True, method="lbfgs", disp=False
    )
    np.testing.assert_allclose(
        result.coefficients[:, 0], fit.fe_params, atol=2e-5, rtol=2e-5
    )
    assert result.residual_variance[0] == pytest.approx(float(fit.scale), rel=3e-4)
    assert result.random_intercept_variance[0] == pytest.approx(
        float(fit.cov_re[0, 0]), rel=3e-4
    )
    expected = test_x @ fit.fe_params + np.asarray(
        [float(fit.random_effects[g].iloc[0]) for g in test_groups]
    )
    np.testing.assert_allclose(result.predictions[:, 0], expected, atol=3e-5, rtol=3e-5)
    assert result.converged[0]


def test_zero_random_variance_is_a_valid_boundary_not_failure():
    groups = np.repeat(["s1", "s2", "s3"], 20)
    predictor = np.tile(np.linspace(-1, 1, 20), 3)
    x = np.column_stack((np.ones(groups.size), predictor))
    y = (1.0 + 0.5 * predictor)[:, None]
    y += np.random.default_rng(4).normal(0, 0.2, y.shape)
    result = fit_predict_random_intercept_batch(x, groups, y, x[:3], groups[:3])
    assert result.converged[0]
    assert result.boundary[0]
    assert result.random_intercept_variance[0] == pytest.approx(0.0)


def test_unseen_test_subject_is_rejected():
    frame = pd.DataFrame({"subject": ["a"] * 5 + ["b"] * 5, "x": np.arange(10.0)})
    x = np.column_stack((np.ones(10), frame.x))
    with pytest.raises(ValueError, match="lack training intercepts"):
        fit_predict_random_intercept_batch(
            x,
            frame.subject.to_numpy(),
            np.arange(10.0)[:, None],
            x[:1],
            np.asarray(["new"]),
        )
