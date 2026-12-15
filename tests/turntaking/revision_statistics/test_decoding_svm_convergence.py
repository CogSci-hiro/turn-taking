import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC

from turntaking.revision_statistics import decoding_convergence_recovery as recovery
from turntaking.revision_statistics import decoding_svm_convergence as convergence
from turntaking.revision_statistics import run_heldout_duration_latency_decoding as core
from turntaking.revision_statistics.decoding_convergence_products import verify_inference


def test_seeded_dual_fits_preserve_original_objective_and_reproduce():
    rng = np.random.default_rng(42)
    train = rng.normal(size=(49, 64))
    labels = np.arange(len(train)) % 2
    policy = convergence.SolverPolicy()
    a, limit, tries = policy.fit(train, labels)
    b, _, _ = policy.fit(train, labels)
    params = a.get_params()
    assert params.pop("random_state") == policy.random_state
    assert params.pop("max_iter") == limit == 100_000
    assert params == {key: value for key, value in LinearSVC().get_params().items() if key not in {"random_state", "max_iter"}}
    assert tries == 1
    assert a.n_iter_ == b.n_iter_
    np.testing.assert_array_equal(a.coef_, b.coef_)
    np.testing.assert_array_equal(a.intercept_, b.intercept_)


def test_solver_retries_warning_and_iteration_cap_then_fails_closed(monkeypatch):
    seen = []

    class Solver:
        def __init__(self, *, random_state, max_iter):
            self.random_state = random_state
            self.limit = max_iter

        def fit(self, X, y):
            seen.append((self.random_state, self.limit))
            self.n_iter_ = self.limit - 1
            if self.limit == 1:
                warnings.warn("failed", ConvergenceWarning)
            if self.limit == 2:
                self.n_iter_ = self.limit

    monkeypatch.setattr(convergence, "LinearSVC", Solver)
    x, y = np.ones((2, 1)), np.arange(2)
    policy = convergence.SolverPolicy(random_state=7, iteration_limits=(1, 2, 3))
    model, limit, tries = policy.fit(x, y)
    assert (model.n_iter_, limit, tries) == (2, 3, 3)
    assert seen == [(7, 1), (7, 2), (7, 3)]
    with pytest.raises(RuntimeError, match="did not converge"):
        convergence.SolverPolicy(iteration_limits=(1, 2)).fit(x, y)


def test_parallel_warnings_do_not_certify_later_completions_in_same_block(tmp_path):
    path = tmp_path / "legacy.log"
    path.write_text(
        "localrule release_source_reference_decoding:\n"
        "ConvergenceWarning: Liblinear failed to converge\n"
        '{"null": "sub-021/duration/0-49"}\n'
        '{"null": "sub-022/duration/0-49"}\n'
        "localrule release_source_decoding:\n"
        '{"null": "sub-020/duration/0-49"}\n'
        "ConvergenceWarning: Liblinear failed to converge\n"
        '{"null": "sub-021/duration/0-49"}\n'
        '{"null": "sub-022/duration/0-49"}\n'
        '{"null": "sub-022/duration/50-99"}\n'
        '{"observed": "sub-005", "run": 1}\n'
    )
    log = recovery._legacy_log(path)
    assert log["reference"]["null"]["sub-021/duration/0-49"]["warnings_since_previous_completion"] == 1
    assert not log["reference"]["null"]["sub-022/duration/0-49"]["worker_attribution_ambiguous"]
    partner = log["partner_act"]["null"]
    assert not partner["sub-020/duration/0-49"]["worker_attribution_ambiguous"]
    assert partner["sub-021/duration/0-49"]["worker_attribution_ambiguous"]
    assert partner["sub-022/duration/0-49"]["worker_attribution_ambiguous"]
    assert not partner["sub-022/duration/50-99"]["worker_attribution_ambiguous"]


def test_corrected_checkpoint_does_not_replace_original_and_restarts_without_fit(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "corrected"
    original = recovery.SourceAnalysis("reference", old, Path("configuration.yaml"), {})
    relative = Path("checkpoints/observed/sub-021/duration/outer-run-02.npz")
    core._atomic_npz(old / relative, scores=np.ones((128, 128)))
    digest = core._sha256(old / relative)
    record = {
        "path": str(relative), "sha256": digest, "action": "refit", "subject": "sub-021",
        "target": "duration", "run": 2, "training_events": 3,
    }

    def fake_fit(*_):
        return {
            "scores": np.full((128, 128), .5), "outer_run": np.asarray(2), "train_labels": np.asarray([0, 0, 1]),
            "fit_iterations": np.ones(128, np.int32), "fit_iteration_limits": np.full(128, 100_000, np.int32),
            "fit_attempts": np.ones(128, np.uint8),
        }

    monkeypatch.setattr(recovery, "_fit_observed", fake_fit)
    first = recovery._checkpoint(original, new, "verified-identity", record, [2])
    assert first["fits"] == 128
    assert not first["resumed"]

    def unexpected_fit(*_):
        raise AssertionError("A completed fit was repeated")

    monkeypatch.setattr(recovery, "_fit_observed", unexpected_fit)
    restarted = recovery._checkpoint(original, new, "verified-identity", record, [2])
    assert restarted["resumed"]
    assert restarted["sha256"] == first["sha256"]
    with pytest.raises(ValueError, match="identity differs"):
        recovery._checkpoint(original, new, "another-identity", record, [2])
    assert core._sha256(old / relative) == digest
    assert core._sha256(new / relative) == first["sha256"]


def test_new_source_run_refuses_to_replace_unreviewed_legacy_checkpoints(tmp_path, monkeypatch):
    monkeypatch.setenv(convergence.SOURCE_SOLVER_ENV, "1")
    old = core._observed_path(tmp_path, "sub-021", "duration", 2)
    core._atomic_npz(old, scores=np.zeros((128, 128)))
    digest = core._sha256(old)
    with pytest.raises(ValueError, match="separate recovery target"):
        core._activate_source_solver({"paths": {"output_root": str(tmp_path)}})
    assert not (tmp_path / "SVM_POLICY.json").exists()
    assert core._sha256(old) == digest


def test_inference_accepts_reconstructed_masks_with_counts_different_from_archive():
    maxima = np.linspace(.001, .025, 500)
    inference = {"null_joint_maximum_above_chance": maxima}
    for target in core.TARGETS:
        auc = np.full((128, 128), .5, dtype=np.float32)
        auc[0, 0] = .6
        p = (1 + (maxima[:, None, None] >= auc.astype(float)[None] - .5).sum(axis=0)) / 501
        inference[f"{target}_group_auc"] = auc
        inference[f"{target}_corrected_p"] = p.astype(np.float32)
        inference[f"{target}_significant"] = p < .05
    verify_inference(inference)
    inference["duration_significant"][0, 1] = True
    with pytest.raises(AssertionError):
        verify_inference(inference)
