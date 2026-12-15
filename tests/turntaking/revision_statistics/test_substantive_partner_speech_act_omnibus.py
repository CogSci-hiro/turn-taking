import numpy as np

from turntaking.revision_statistics.substantive_partner_speech_act_omnibus import (
    _two_df_wald,
    _wcrs_bootstrap,
    _wcrs_prepare,
)


def test_two_parameter_wcrs_is_finite_nonnegative_and_fixed_df():
    rng = np.random.default_rng(410)
    clusters = np.repeat(np.arange(17), 10)
    nuisance = rng.normal(size=(len(clusters), 4))
    substantive = rng.normal(size=(len(clusters), 2))
    design = np.column_stack([np.ones(len(clusters)), substantive, nuisance])
    outcome = (
        nuisance[:, 0]
        + np.repeat(rng.normal(size=17), 10)
        + rng.normal(size=len(clusters))
    )[:, None]

    package = _wcrs_prepare(
        outcome,
        design,
        clusters,
        tested=(1, 2),
        relative_tolerance=1e-12,
    )
    statistic, numerical = _wcrs_bootstrap(
        package,
        rng.choice([-1, 1], size=17),
        relative_tolerance=1e-12,
    )

    assert package["restriction_rank"] == 2
    assert numerical["all_full_rank"]
    assert np.isfinite(statistic).all()
    assert (statistic >= 0).all()


def test_two_df_wald_rejects_rank_loss_instead_of_changing_df():
    beta = np.ones((2, 3))
    projected = np.ones((17, 2, 3))

    try:
        _two_df_wald(beta, projected, factor=1.0, relative_tolerance=1e-12)
    except RuntimeError as error:
        assert "rank-deficient" in str(error)
    else:
        raise AssertionError("rank-deficient covariance was silently accepted")
