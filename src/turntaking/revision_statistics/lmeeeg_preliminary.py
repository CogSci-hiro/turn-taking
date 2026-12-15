"""Guarded subject-intercept lmeEEG adapter for the exploratory first pass.

Installed lmeEEG 0.3.x accepts exactly one random-intercept grouping factor.
Stream D now has explicit approval to use ``subject_id`` alone for an
exploratory first pass.  Requests for subject plus dyad, dyad alone, or random
slopes still fail rather than silently changing the approved model.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .capabilities import audit_capabilities
from .spec import CandidateModelSpec, DEFAULT_CANDIDATE_SPEC


class UnsupportedPreliminaryModel(RuntimeError):
    """Raised when installed lmeEEG cannot represent the requested model."""


def fit_preliminary_lmeeeg(
    eeg: np.ndarray,
    metadata: pd.DataFrame,
    *,
    grouping_terms: Sequence[str] = ("subject_id",),
    spec: CandidateModelSpec = DEFAULT_CANDIDATE_SPEC,
    formula: str | None = None,
    variable_types: Mapping[str, str] | None = None,
    output_dir: Path | None = None,
    optimizer_retries: Sequence[str] = ("powell", "cg"),
):
    """Fit the explicitly approved subject-intercept-only lmeEEG model."""

    capabilities = audit_capabilities()
    groups = tuple(grouping_terms)
    if len(groups) != 1 or not capabilities.lmeeeg_crossed_subject_dyad_intercepts:
        if len(groups) > 1:
            raise UnsupportedPreliminaryModel(
                "Installed lmeEEG cannot represent both subject and dyad random "
                "intercepts. No grouping factor was dropped; use the full-LMM "
                "backend, or pass one group only for an explicitly labelled "
                "one-group preliminary sensitivity analysis."
            )
    if len(groups) != 1:
        raise UnsupportedPreliminaryModel(
            "lmeEEG requires exactly one supported grouping term"
        )
    if groups[0] != spec.subject_group:
        raise UnsupportedPreliminaryModel(
            "The exploratory lmeEEG pass is approved only for a subject_id "
            "random intercept; dyad-only or other grouping models are not allowed."
        )

    from lmeeeg import fit_lmm_mass_univariate
    from lmeeeg.api.fit import FitConfig

    group = groups[0]
    if (formula is None) != (variable_types is None):
        raise ValueError("formula and variable_types must be supplied together")
    if formula is None:
        resolved_formula = "y ~ " + " + ".join(spec.fixed_terms) + f" + (1|{group})"
        resolved_variable_types = {term: "numeric" for term in spec.fixed_terms}
        resolved_variable_types[group] = "group"
    else:
        resolved_formula = str(formula)
        resolved_variable_types = dict(variable_types)

    from lmeeeg.core.formulas import parse_mixed_formula

    parsed_formula = parse_mixed_formula(resolved_formula)
    if parsed_formula.group_variable != group:
        raise UnsupportedPreliminaryModel(
            "The formula must use subject_id as its sole random-intercept group"
        )
    if resolved_variable_types.get(group) != "group":
        raise ValueError(f"variable_types must declare {group!r} as group")

    required = set(resolved_variable_types)
    missing = sorted(required.difference(metadata.columns))
    if missing:
        raise ValueError(f"metadata is missing required columns: {missing}")
    result = fit_lmm_mass_univariate(
        eeg=np.asarray(eeg),
        metadata=metadata,
        formula=resolved_formula,
        variable_types=resolved_variable_types,
        config=FitConfig(
            show_progress=False,
            store_fitted_random_effects=False,
            store_marginal_eeg=True,
        ),
    )
    result = _retry_failed_nodes(
        result,
        eeg=np.asarray(eeg),
        metadata=metadata,
        optimizer_retries=tuple(optimizer_retries),
    )
    if output_dir is not None:
        _save_result(result, Path(output_dir), group=group)
    return result


def _retry_failed_nodes(
    result,
    *,
    eeg: np.ndarray,
    metadata: pd.DataFrame,
    optimizer_retries: tuple[str, ...],
):
    """Retry only failed nodes with bounded deterministic REML optimizers.

    The installed backend always tries L-BFGS first.  This adapter preserves
    that result and touches only nodes whose original diagnostic says that the
    optimizer did not converge.  Every retry uses the identical MixedLM,
    response vector, subject grouping, random-intercept structure and REML
    objective.  No failed node is silently discarded.
    """

    from lmeeeg.backends.ols.numpy_backend import NumPyOLSBackend
    from lmeeeg.core.results import ConvergenceSummary
    import statsmodels.formula.api as smf

    allowed = {"powell", "cg", "bfgs", "nm"}
    if len(set(optimizer_retries)) != len(optimizer_retries):
        raise ValueError("optimizer_retries must not contain duplicates")
    unexpected = sorted(set(optimizer_retries).difference(allowed))
    if unexpected:
        raise ValueError(f"Unsupported retry optimizers: {unexpected}")

    diagnostics = result.feature_diagnostics.copy()
    diagnostics["original_converged"] = diagnostics["converged"].astype(bool)
    diagnostics["attempt_count"] = 1
    diagnostics["selected_optimizer"] = np.where(
        diagnostics["converged"].astype(bool), "lbfgs", ""
    )
    diagnostics["retry_succeeded"] = False
    histories: list[list[dict[str, object]]] = []
    for row in diagnostics.itertuples(index=False):
        histories.append(
            [
                {
                    "optimizer": "lbfgs",
                    "converged": bool(row.converged),
                    "boundary_warning": bool(row.boundary_warning),
                    "message": str(row.message),
                }
            ]
        )

    group_variable = result.design_spec.group_variable
    mixed_formula = result.design_spec.parsed_formula.fixed_formula
    output_dtype = result.marginal_eeg.dtype
    repaired = 0
    failed_indices = diagnostics.index[~diagnostics["converged"].astype(bool)]
    for diagnostic_index in failed_indices:
        channel_index = int(diagnostics.at[diagnostic_index, "channel"])
        time_index = int(diagnostics.at[diagnostic_index, "time"])
        feature_vector = eeg[:, channel_index, time_index]
        feature_data = metadata.copy(deep=False)
        feature_data["y"] = feature_vector
        for optimizer in optimizer_retries:
            attempt: dict[str, object] = {"optimizer": optimizer}
            diagnostics.at[diagnostic_index, "attempt_count"] += 1
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model = smf.mixedlm(
                        mixed_formula,
                        data=feature_data,
                        groups=feature_data[group_variable],
                        re_formula="1",
                    )
                    fitted = model.fit(reml=True, method=optimizer, disp=False)
                warning_messages = [str(item.message) for item in caught]
                converged = bool(getattr(fitted, "converged", False))
                fixed = np.asarray(
                    [
                        fitted.fe_params.get(name, np.nan)
                        for name in result.design_spec.fixed_column_names
                    ],
                    dtype=float,
                )
                random_variance = float(np.squeeze(fitted.cov_re.to_numpy()))
                residual_variance = float(fitted.scale)
                group_random_effects: dict[object, float] = {}
                for group_label, random_effect_series in fitted.random_effects.items():
                    if hasattr(random_effect_series, "iloc"):
                        random_value = float(random_effect_series.iloc[0])
                    else:
                        random_value = float(np.ravel(random_effect_series)[0])
                    group_random_effects[group_label] = random_value
                fitted_random = np.asarray(
                    [
                        group_random_effects[label]
                        for label in feature_data[group_variable]
                    ],
                    dtype=output_dtype,
                )
                usable = bool(
                    converged
                    and np.all(np.isfinite(fixed))
                    and np.isfinite(random_variance)
                    and random_variance >= 0
                    and np.isfinite(residual_variance)
                    and residual_variance >= 0
                    and np.all(np.isfinite(fitted_random))
                )
                boundary = any("boundary" in item.lower() for item in warning_messages)
                attempt.update(
                    {
                        "converged": converged,
                        "usable": usable,
                        "boundary_warning": boundary,
                        "message": " | ".join(warning_messages),
                    }
                )
                histories[diagnostic_index].append(attempt)
                if not usable:
                    continue
                for column_name, value in zip(
                    result.design_spec.fixed_column_names, fixed
                ):
                    result.fixed_effects_maps[column_name][
                        channel_index, time_index
                    ] = value
                result.random_effect_variance_map[channel_index, time_index] = (
                    random_variance
                )
                result.residual_variance_map[channel_index, time_index] = (
                    residual_variance
                )
                if result.fitted_random_effects is not None:
                    result.fitted_random_effects[:, channel_index, time_index] = (
                        fitted_random
                    )
                if result.marginal_eeg is not None:
                    result.marginal_eeg[:, channel_index, time_index] = (
                        feature_vector.astype(output_dtype, copy=False) - fitted_random
                    )
                diagnostics.at[diagnostic_index, "converged"] = True
                diagnostics.at[diagnostic_index, "boundary_warning"] = boundary
                diagnostics.at[diagnostic_index, "message"] = " | ".join(
                    warning_messages
                )
                diagnostics.at[diagnostic_index, "selected_optimizer"] = optimizer
                diagnostics.at[diagnostic_index, "retry_succeeded"] = True
                repaired += 1
                break
            except Exception as error:  # retain the node for the next bounded attempt
                attempt.update(
                    {
                        "converged": False,
                        "usable": False,
                        "boundary_warning": False,
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                histories[diagnostic_index].append(attempt)

    diagnostics["retry_history_json"] = [
        json.dumps(history, sort_keys=True) for history in histories
    ]
    result.feature_diagnostics = diagnostics
    result.convergence_summary = ConvergenceSummary.from_feature_table(diagnostics)
    result.backend_metadata = {
        **result.backend_metadata,
        "estimation": "REML",
        "primary_optimizer": "lbfgs",
        "failed_node_optimizer_retries": list(optimizer_retries),
        "retry_scope": "originally_nonconverged_nodes_only",
        "n_nodes_repaired": repaired,
    }
    if repaired:
        if result.marginal_eeg is None:
            raise RuntimeError("Retry repair requires stored marginal EEG")
        ols = NumPyOLSBackend().fit_mass_univariate(
            eeg=result.marginal_eeg,
            design_matrix=result.design_spec.fixed_design_matrix,
            column_names=result.design_spec.fixed_column_names,
        )
        result.ols_betas = ols.beta_maps
        result.ols_t_values = ols.t_value_maps
        result.ols_residual_variance = ols.residual_variance_map
    return result


def _save_result(result, output_dir: Path, *, group: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "random_effect_variance": result.random_effect_variance_map,
        "residual_variance": result.residual_variance_map,
        "ols_residual_variance": result.ols_residual_variance,
    }
    arrays.update(
        {f"fixed__{key}": value for key, value in result.fixed_effects_maps.items()}
    )
    arrays.update(
        {f"se_or_t__{key}": value for key, value in result.ols_t_values.items()}
    )
    np.savez_compressed(output_dir / "preliminary_lmeeeg_maps.npz", **arrays)
    result.feature_diagnostics.to_csv(
        output_dir / "feature_diagnostics.csv", index=False
    )
    summary = {
        "role": "exploratory_subject_intercept_first_pass",
        "group": group,
        "formula": result.formula,
        "limitation": (
            "This provisional fit omits the dyad intercept by explicit approval. "
            "Dyad identifiers remain metadata; no final-inference claim is made."
        ),
        "convergence": {
            "n_features": result.convergence_summary.n_features,
            "n_converged": result.convergence_summary.n_converged,
            "n_failed": result.convergence_summary.n_failed,
            "n_boundary_warnings": result.convergence_summary.n_boundary_warnings,
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
