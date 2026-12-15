from pathlib import Path

import pytest
import yaml

from turntaking.revision_statistics.capabilities import audit_capabilities
from turntaking.revision_statistics.lmeeeg_preliminary import (
    UnsupportedPreliminaryModel,
    fit_preliminary_lmeeeg,
)
from turntaking.revision_statistics.lmeeeg_exploratory import (
    make_synthetic_smoke_bundle,
    scale_continuous_predictors,
)


def test_installed_lmeeeg_capability_is_not_silently_overstated():
    audit = audit_capabilities()
    assert audit.lmeeeg_single_random_intercept
    assert not audit.lmeeeg_crossed_subject_dyad_intercepts
    assert not audit.lmeeeg_random_slopes


def test_explicit_subject_plus_dyad_request_is_still_rejected():
    with pytest.raises(
        UnsupportedPreliminaryModel, match="cannot represent both subject and dyad"
    ):
        fit_preliminary_lmeeeg(
            None, None, grouping_terms=("subject_id", "dyad_id")
        )


def test_dyad_only_model_is_not_an_allowed_substitution():
    with pytest.raises(UnsupportedPreliminaryModel, match="approved only for"):
        fit_preliminary_lmeeeg(None, None, grouping_terms=("dyad_id",))


def test_original_smoke_failure_is_repaired_by_bounded_reml_retry():
    config = yaml.safe_load(
        Path("tests/fixtures/stream_d_lmeeeg_synthetic_smoke_v1.yaml").read_text()
    )
    bundle = make_synthetic_smoke_bundle(config)
    metadata, _ = scale_continuous_predictors(bundle.metadata)
    fit = fit_preliminary_lmeeeg(bundle.adjusted[0], metadata)

    assert fit.convergence_summary.n_failed == 0
    original_failures = fit.feature_diagnostics.loc[
        ~fit.feature_diagnostics["original_converged"]
    ]
    assert original_failures[["channel", "time"]].values.tolist() == [[1, 0]]
    repaired = original_failures.iloc[0]
    assert repaired["retry_succeeded"]
    assert repaired["selected_optimizer"] == "powell"
    assert repaired["attempt_count"] == 2
    assert fit.backend_metadata["estimation"] == "REML"
