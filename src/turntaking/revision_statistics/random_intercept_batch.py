"""Vectorised REML fits for independent mass-univariate random-intercept LMMs.

The covariance is exactly ``sigma_e^2 I + sigma_b^2 Z Z'`` with one globally
unique subject grouping factor.  Profiling over ``lambda = sigma_b^2 /
sigma_e^2`` reduces each node fit to a bounded one-dimensional optimisation.
All response nodes share the design and grouping sufficient statistics, so the
implementation evaluates them in deterministic batches without changing the
model class or freezing variance components.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RandomInterceptBatchResult:
    coefficients: np.ndarray  # fixed term x node
    residual_variance: np.ndarray
    random_intercept_variance: np.ndarray
    variance_ratio: np.ndarray
    predictions: np.ndarray  # test event x node
    converged: np.ndarray
    boundary: np.ndarray
    high_bound: np.ndarray
    objective: np.ndarray
    iterations: int


def _group_codes(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    levels, codes = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return levels, codes.astype(np.int64, copy=False)


def _sufficient_statistics(
    design: np.ndarray, groups: np.ndarray, response: np.ndarray
) -> dict[str, np.ndarray]:
    x = np.asarray(design, dtype=np.float64)
    y = np.asarray(response, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("design and response must be aligned two-dimensional arrays")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("design and response must be finite")
    levels, codes = _group_codes(groups)
    if codes.size != x.shape[0]:
        raise ValueError("group vector is not aligned with design")
    counts = np.bincount(codes, minlength=len(levels)).astype(np.float64)
    sx = np.zeros((len(levels), x.shape[1]), dtype=np.float64)
    sy = np.zeros((len(levels), y.shape[1]), dtype=np.float64)
    np.add.at(sx, codes, x)
    np.add.at(sy, codes, y)
    return {
        "levels": levels,
        "codes": codes,
        "counts": counts,
        "sx": sx,
        "sy": sy,
        "xtx": x.T @ x,
        "xty": x.T @ y,
        "yty": np.einsum("nm,nm->m", y, y),
    }


def _profile_scalar(stats: dict[str, np.ndarray], ratio: float, df: int) -> np.ndarray:
    counts, sx, sy = stats["counts"], stats["sx"], stats["sy"]
    shrink = ratio / (1.0 + ratio * counts)
    a = stats["xtx"] - np.einsum("g,gi,gj->ij", shrink, sx, sx)
    sign, logdet_a = np.linalg.slogdet(a)
    if sign <= 0:
        return np.full(stats["yty"].shape, np.inf)
    b = stats["xty"] - np.einsum("g,gi,gm->im", shrink, sx, sy)
    try:
        beta = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        return np.full(stats["yty"].shape, np.inf)
    ywy = stats["yty"] - np.einsum("g,gm,gm->m", shrink, sy, sy)
    rss = ywy - np.einsum("im,im->m", beta, b)
    objective = (
        df * np.log(np.maximum(rss, np.finfo(float).tiny) / df)
        + np.sum(np.log1p(ratio * counts))
        + logdet_a
    )
    objective[(rss <= 0) | ~np.isfinite(objective)] = np.inf
    return objective


def _profile_vector(
    stats: dict[str, np.ndarray], ratios: np.ndarray, df: int
) -> np.ndarray:
    ratios = np.asarray(ratios, dtype=np.float64)
    counts, sx, sy = stats["counts"], stats["sx"], stats["sy"]
    shrink = ratios[:, None] / (1.0 + ratios[:, None] * counts[None, :])
    a = stats["xtx"][None, :, :] - np.einsum("mg,gi,gj->mij", shrink, sx, sx)
    b = stats["xty"].T - np.einsum("mg,gi,gm->mi", shrink, sx, sy)
    sign, logdet_a = np.linalg.slogdet(a)
    try:
        beta = np.linalg.solve(a, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return np.full(ratios.shape, np.inf)
    ywy = stats["yty"] - np.einsum("mg,gm,gm->m", shrink, sy, sy)
    rss = ywy - np.einsum("mi,mi->m", beta, b)
    objective = (
        df * np.log(np.maximum(rss, np.finfo(float).tiny) / df)
        + np.sum(np.log1p(ratios[:, None] * counts[None, :]), axis=1)
        + logdet_a
    )
    objective[(sign <= 0) | (rss <= 0) | ~np.isfinite(objective)] = np.inf
    return objective


def fit_predict_random_intercept_batch(
    design_train: np.ndarray,
    subject_train: np.ndarray,
    response_train: np.ndarray,
    design_test: np.ndarray,
    subject_test: np.ndarray,
    *,
    log_ratio_bounds: tuple[float, float] = (-18.0, 18.0),
    coarse_grid_points: int = 37,
    golden_iterations: int = 28,
    boundary_ratio: float = 1e-7,
) -> RandomInterceptBatchResult:
    """Fit independent REML random-intercept models and predict known subjects."""

    x = np.asarray(design_train, dtype=np.float64)
    y = np.asarray(response_train, dtype=np.float64)
    xt = np.asarray(design_test, dtype=np.float64)
    if xt.ndim != 2 or xt.shape[1] != x.shape[1]:
        raise ValueError("test design has the wrong shape")
    if x.shape[0] <= x.shape[1] or np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError("training fixed-effect design is rank deficient")
    stats = _sufficient_statistics(x, subject_train, y)
    df = x.shape[0] - x.shape[1]
    lower, upper = map(float, log_ratio_bounds)
    grid = np.linspace(lower, upper, int(coarse_grid_points))
    grid_ratios = np.exp(grid)
    grid_objective = np.vstack(
        [_profile_scalar(stats, ratio, df) for ratio in grid_ratios]
    )
    zero_objective = _profile_scalar(stats, 0.0, df)
    best = np.argmin(grid_objective, axis=0)
    left = grid[np.maximum(best - 1, 0)]
    right = grid[np.minimum(best + 1, grid.size - 1)]
    # Deterministic vectorised golden-section refinement in log variance ratio.
    golden = (np.sqrt(5.0) - 1.0) / 2.0
    x1 = right - golden * (right - left)
    x2 = left + golden * (right - left)
    f1 = _profile_vector(stats, np.exp(x1), df)
    f2 = _profile_vector(stats, np.exp(x2), df)
    for _ in range(int(golden_iterations)):
        choose_left = f1 <= f2
        old_x1, old_x2, old_f1, old_f2 = x1, x2, f1, f2
        new_left = np.where(choose_left, left, old_x1)
        new_right = np.where(choose_left, old_x2, right)
        new_x1 = np.where(
            choose_left,
            new_right - golden * (new_right - new_left),
            old_x2,
        )
        new_x2 = np.where(
            choose_left,
            old_x1,
            new_left + golden * (new_right - new_left),
        )
        evaluated_x1 = _profile_vector(stats, np.exp(new_x1), df)
        evaluated_x2 = _profile_vector(stats, np.exp(new_x2), df)
        f1 = np.where(choose_left, evaluated_x1, old_f2)
        f2 = np.where(choose_left, old_f1, evaluated_x2)
        left, right, x1, x2 = new_left, new_right, new_x1, new_x2
    refined_log = np.where(f1 <= f2, x1, x2)
    refined_objective = np.minimum(f1, f2)
    ratios = np.exp(refined_log)
    use_zero = zero_objective <= refined_objective
    ratios[use_zero] = 0.0
    objective = np.where(use_zero, zero_objective, refined_objective)

    counts, sx, sy = stats["counts"], stats["sx"], stats["sy"]
    shrink = ratios[:, None] / (1.0 + ratios[:, None] * counts[None, :])
    a = stats["xtx"][None] - np.einsum("mg,gi,gj->mij", shrink, sx, sx)
    b = stats["xty"].T - np.einsum("mg,gi,gm->mi", shrink, sx, sy)
    beta = np.linalg.solve(a, b[..., None])[..., 0].T
    ywy = stats["yty"] - np.einsum("mg,gm,gm->m", shrink, sy, sy)
    rss = ywy - np.einsum("im,im->m", beta, b.T)
    residual_variance = rss / df
    random_variance = ratios * residual_variance

    train_levels = {value: index for index, value in enumerate(stats["levels"])}
    test_strings = np.asarray(subject_test).astype(str)
    unseen = sorted(set(test_strings).difference(train_levels))
    if unseen:
        raise ValueError(f"test subjects lack training intercepts: {unseen}")
    group_residual_sums = sy - sx @ beta
    random_effects = (
        ratios[None, :] / (1.0 + counts[:, None] * ratios[None, :])
    ) * group_residual_sums
    test_codes = np.asarray([train_levels[value] for value in test_strings], dtype=int)
    predictions = xt @ beta + random_effects[test_codes]
    converged = (
        np.isfinite(objective)
        & np.isfinite(residual_variance)
        & (residual_variance > 0)
        & np.isfinite(beta).all(axis=0)
    )
    return RandomInterceptBatchResult(
        coefficients=beta,
        residual_variance=residual_variance,
        random_intercept_variance=random_variance,
        variance_ratio=ratios,
        predictions=predictions,
        converged=converged,
        boundary=ratios <= boundary_ratio,
        high_bound=refined_log >= upper - 1e-4,
        objective=objective,
        iterations=int(golden_iterations),
    )
