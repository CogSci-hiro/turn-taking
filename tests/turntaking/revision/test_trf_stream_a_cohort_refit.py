import json
from pathlib import Path

import numpy as np

from turntaking.revision.trf_stream_a_cohort_refit import (
    OUTCOMES,
    _checkpoint_valid,
    _combine_validity,
    _fold_partitions,
    _selection_paths,
    _sha256_file,
)


def test_local_mask_is_applied_once_and_never_bridges_clock_gaps() -> None:
    n_times = 20
    lags = np.arange(3)
    base = np.ones(n_times, dtype=bool)
    base[2] = False
    target = np.ones(n_times, dtype=bool)
    missing = np.zeros(n_times, dtype=bool)
    missing[12] = True
    feature = np.zeros(n_times, dtype=bool)
    feature[5] = True
    response = np.zeros(n_times, dtype=bool)
    response[5:8] = True

    raw, lag, support, incremental = _combine_validity(
        base, target, missing, feature, response, lags
    )

    assert np.array_equal(np.flatnonzero(~raw), [2, 5])
    assert np.array_equal(np.flatnonzero(incremental), [5, 6, 7])
    assert not lag[2:8].any()
    assert not lag[12]
    assert not support[2]
    assert support.shape == base.shape


def test_local_response_contract_rejects_double_or_wrong_propagation() -> None:
    masks = [np.ones(12, dtype=bool), np.ones(12, dtype=bool), np.zeros(12, dtype=bool)]
    feature = np.zeros(12, dtype=bool)
    feature[5] = True
    wrong_response = np.zeros(12, dtype=bool)
    wrong_response[5:9] = True
    with np.testing.assert_raises_regex(ValueError, "propagation disagree"):
        _combine_validity(*masks, feature, wrong_response, np.arange(3))


def test_outer_inner_run_partitions_protect_heldout_run() -> None:
    runs = list(range(1, 9))
    for heldout in runs:
        outer, inner = _fold_partitions(runs, heldout)
        assert set(outer) == set(runs) - {heldout}
        assert len(inner) == 7
        for validation, training in inner:
            assert heldout not in training
            assert validation not in training
            assert set(training) == set(runs) - {heldout, validation}


def test_exact_r2_path_matches_direct_ridge_predictions() -> None:
    random = np.random.default_rng(4)
    x_train = random.normal(size=(80, 6))
    x_valid = random.normal(size=(25, 6))
    beta = random.normal(size=(6, 3))
    y_train_base = x_train @ beta + random.normal(scale=0.2, size=(80, 3))
    y_valid_base = x_valid @ beta + random.normal(scale=0.2, size=(25, 3))
    y_train = {name: y_train_base + index for index, name in enumerate(OUTCOMES)}
    y_valid = {name: y_valid_base + index for index, name in enumerate(OUTCOMES)}
    alphas = np.array([0.01, 1.0, 100.0])

    paths, undefined = _selection_paths(x_train, y_train, x_valid, y_valid, alphas)
    x_mean = x_train.mean(axis=0)
    centered = x_train - x_mean
    gram = centered.T @ centered
    for outcome in OUTCOMES:
        expected = []
        y_mean = y_train[outcome].mean(axis=0)
        cross = centered.T @ (y_train[outcome] - y_mean)
        sst = np.sum((y_valid[outcome] - y_valid[outcome].mean(axis=0)) ** 2, axis=0)
        for alpha in alphas:
            coefficients = np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), cross)
            intercept = y_mean - x_mean @ coefficients
            prediction = intercept + x_valid @ coefficients
            r2 = 1.0 - np.sum((y_valid[outcome] - prediction) ** 2, axis=0) / sst
            expected.append(np.mean(r2))
        np.testing.assert_allclose(paths[outcome], expected, atol=1e-10, rtol=1e-10)
        assert undefined[outcome] == 0


def test_checkpoint_requires_hashes_and_embedded_signature(tmp_path: Path) -> None:
    root = tmp_path
    subject = "sub-004"
    run = 3
    signature = "frozen-signature"
    fold = root / "participants" / subject / "folds" / "heldout_run-3"
    fold.mkdir(parents=True)
    outputs = {}
    for outcome in OUTCOMES:
        path = fold / f"{outcome}.npz"
        np.savez(path, input_signature=np.asarray(signature), payload=np.arange(3))
        outputs[outcome] = {"sha256": _sha256_file(path)}
    (fold / "checkpoint.json").write_text(
        json.dumps({"subject_signature": signature, "outputs": outputs}), encoding="utf-8"
    )

    assert _checkpoint_valid(root, subject, run, signature) == (True, "valid")
    with (fold / "erp_voltage.npz").open("ab") as handle:
        handle.write(b"changed")
    valid, reason = _checkpoint_valid(root, subject, run, signature)
    assert not valid
    assert "hash mismatch" in reason


def test_float32_subtraction_roundtrip_uses_scale_aware_tolerance() -> None:
    random = np.random.default_rng(22)
    original64 = random.normal(loc=-20.0, scale=3.0, size=(500, 64))
    feature64 = random.normal(scale=0.8, size=(500, 64))
    adjusted32 = (original64 - feature64).astype(np.float32)
    feature32 = feature64.astype(np.float32)
    original32 = original64.astype(np.float32)
    error = np.max(
        np.abs(adjusted32.astype(np.float64) + feature32.astype(np.float64) - original32)
    )
    scale = max(1.0, np.max(np.abs(original32)), np.max(np.abs(feature32)), np.max(np.abs(adjusted32)))
    tolerance = 8.0 * np.finfo(np.float32).eps * scale

    assert error > 1e-6  # The former fixed tolerance was invalid at log-power scale.
    assert error <= tolerance
