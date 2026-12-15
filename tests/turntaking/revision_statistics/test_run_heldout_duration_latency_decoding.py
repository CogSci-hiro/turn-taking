import numpy as np
from sklearn.metrics import roc_auc_score

from turntaking.revision_statistics.run_heldout_duration_latency_decoding import (
    _admissible_offsets,
    _auc_from_decisions,
)


def test_vectorized_auc_matches_sklearn() -> None:
    rng = np.random.default_rng(8)
    labels = np.asarray([0, 1, 0, 1, 1, 0, 0, 1], dtype=np.int8)
    decisions = rng.normal(size=(len(labels), 19))
    observed = _auc_from_decisions(labels, decisions)
    expected = np.asarray([roc_auc_score(labels, decisions[:, column]) for column in range(decisions.shape[1])])
    np.testing.assert_allclose(observed, expected, atol=1e-15, rtol=0)


def test_admissible_offsets_exclude_identity_and_near_identity() -> None:
    for n in range(2, 101):
        offsets = _admissible_offsets(n)
        minimum = max(1, int(np.ceil(0.05 * n)))
        assert 0 not in offsets
        assert np.all(np.minimum(offsets, n - offsets) >= minimum)
