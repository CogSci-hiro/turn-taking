import numpy as np

from lmeeeg.backends.correction._regression import compute_effect_t_statistics
from turntaking.revision_statistics.lmeeeg_resumable import (
    batched_permuted_t_statistics,
)


def test_batched_permutation_matches_installed_lmeeeg_row_shuffle():
    rng = np.random.default_rng(74109)
    residualized_eeg = rng.normal(size=(24, 17))
    residualized_effect = rng.normal(size=24)
    effect_sum_squares = float(residualized_effect @ residualized_effect)
    degrees_of_freedom = 18
    schedules = np.stack([rng.permutation(24) for _ in range(7)])

    expected = np.stack(
        [
            compute_effect_t_statistics(
                residualized_eeg[schedule],
                residualized_effect,
                effect_sum_squares,
                degrees_of_freedom,
            )
            for schedule in schedules
        ]
    )
    actual = batched_permuted_t_statistics(
        residualized_eeg,
        residualized_effect,
        effect_sum_squares,
        degrees_of_freedom,
        schedules,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
