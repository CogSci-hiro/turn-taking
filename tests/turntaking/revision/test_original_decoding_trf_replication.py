from __future__ import annotations
from tempfile import gettempdir

import os

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", f"{gettempdir()}/original-decoding-trf-test-numba")
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")

import numpy as np

from turntaking.revision_statistics.original_decoding_trf_replication import (
    _cluster_p_from_h0,
    _decode_fold,
    _dyad_bootstrap,
    _support_from_endpoints,
)


def test_cluster_p_reconstruction_uses_saved_upper_tail_h0() -> None:
    masses = np.asarray([2.0, 4.0])
    h0 = np.asarray([5.0, 3.0, 1.0, 0.0])

    np.testing.assert_allclose(_cluster_p_from_h0(masses, h0), [0.5, 0.25])


def test_dyad_bootstrap_keeps_available_participants_together() -> None:
    values = np.asarray([[1.0], [3.0], [10.0]])
    dyads = np.asarray([1, 1, 2])
    schedule = np.asarray([[0, 0], [1, 1]])

    mean, low, high = _dyad_bootstrap(values, dyads, schedule)

    np.testing.assert_allclose(mean, [14.0 / 3.0])
    np.testing.assert_allclose(low, [2.2])
    np.testing.assert_allclose(high, [9.8])


def test_support_from_endpoints_includes_every_lagged_predictor_sample() -> None:
    support = _support_from_endpoints(np.asarray([3, 5]), 8, np.asarray([0, 1, 2]))
    np.testing.assert_array_equal(support, [False, True, True, True, True, True, False, False])


def test_decode_fold_saves_reconstructable_temporal_generalisation() -> None:
    labels = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8)
    epochs = np.zeros((8, 64, 3), dtype=float)
    epochs[:, 0, :] = labels[:, None] * 2.0
    train = np.asarray([0, 1, 4, 5])
    test = np.asarray([2, 3, 6, 7])

    result = _decode_fold(epochs, labels, train, test)

    assert result["scores"].shape == (3, 3)
    assert result["decisions"].shape == (4, 3, 3)
    np.testing.assert_allclose(result["scores"], 1.0)
