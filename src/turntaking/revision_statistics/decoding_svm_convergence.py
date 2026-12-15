"""Deterministic convergence policy for the run-held-out LinearSVC fits."""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC


@dataclass(frozen=True)
class SolverPolicy:
    random_state: int = 20261214
    iteration_limits: tuple[int, ...] = (100_000, 500_000, 2_000_000, 10_000_000)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> tuple[LinearSVC, int, int]:
        for attempts, limit in enumerate(self.iteration_limits, start=1):
            model = LinearSVC(random_state=self.random_state, max_iter=limit)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(features, labels)
            failed = any(issubclass(item.category, ConvergenceWarning) for item in caught)
            if not failed and int(model.n_iter_) < limit:
                return model, limit, attempts
        raise RuntimeError(f"LinearSVC did not converge within {self.iteration_limits[-1]:,} iterations")


SOURCE_SOLVER_ENV = "TURNTAKING_SOURCE_SVM_CONVERGENCE"
DIAGNOSTIC_DTYPES = {"fit_iterations": np.int32, "fit_iteration_limits": np.int32, "fit_attempts": np.uint8}


def solver_identity(solver: SolverPolicy | None) -> dict:
    # Keep the identities of historical checkpoints byte-compatible.
    return {"svm_convergence": asdict(solver)} if solver is not None else {}


def empty_diagnostics(shape: tuple[int, ...], solver: SolverPolicy | None) -> dict[str, np.ndarray]:
    return {key: np.empty(shape, dtype=dtype) for key, dtype in DIAGNOSTIC_DTYPES.items()} if solver else {}


def verify_new_fits(root: Path, solver: SolverPolicy, samples: int, n_observed: int, n_null: int) -> dict:
    observed = sorted((root / "checkpoints/observed").glob("sub-*/*/outer-run-*.npz"))
    null = sorted((root / "checkpoints/null").glob("sub-*/*/resamples-*.npz"))
    if len(observed) != n_observed or len(null) != n_null:
        raise ValueError(f"Incomplete deterministic decoding checkpoints in {root}")
    maximum, fits, retried = 0, 0, 0
    caps = np.asarray(solver.iteration_limits)
    for path in observed + null:
        with np.load(path, allow_pickle=False) as data:
            iterations, limits, attempts = (data[key] for key in DIAGNOSTIC_DTYPES)
            shape = (len(data["valid_runs"]), len(data["resample_indices"]), samples) if "valid_runs" in data else (samples,)
            if (
                any(values.shape != shape for values in (iterations, limits, attempts))
                or not ((attempts >= 1) & (attempts <= len(caps))).all()
                or not np.array_equal(limits, caps[attempts.astype(int) - 1])
                or not ((iterations >= 0) & (iterations < limits)).all()
            ):
                raise ValueError(f"Invalid convergence diagnostics at {path}")
            maximum = max(maximum, int(iterations.max()))
            fits += iterations.size
            retried += int((attempts > 1).sum())
    return {"passed": True, **solver_identity(solver), "maximum_iterations": maximum, "fit_count": fits, "retried_fits": retried}
