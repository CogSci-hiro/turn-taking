import json

import numpy as np
import pandas as pd

from turntaking.revision_statistics import matched_voltage_associations as analysis
from turntaking.revision_statistics.matched_voltage_associations import (
    CANDIDATES,
    SAMPLE_KEY,
    _fit_key,
    _scale_sample,
)


def test_planned_logical_tests_and_deduplication():
    logical = [(candidate, model) for candidate in CANDIDATES for model in ("MX", "MA")]
    assert len(logical) == 12
    assert len({_fit_key(candidate, model) for candidate, model in logical}) == 10
    assert len({SAMPLE_KEY[candidate] for candidate in CANDIDATES}) == 4


def test_scale_sample_uses_population_sd():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "partner_speech_act": ["FPP"]*3, "self_speech_act": ["FPP"]*3})
    scaled, constants = _scale_sample(frame, ["x"])
    assert np.isclose(scaled.x.mean(), 0)
    assert np.isclose(scaled.x.std(ddof=0), 1)
    assert np.isclose(constants.iloc[0].population_sd, np.std([1.0,2.0,3.0], ddof=0))


def test_all_creates_restart_verification_before_reporting(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps({"paths": {"output_root": str(tmp_path)}}))
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    for name in ("analysis_freeze.json", "runtime_benchmark.json"):
        (frozen / name).write_text("{}")
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "saved-fit").write_bytes(b"valid checkpoint")

    def report(config_path):
        assert config_path == config
        restart = json.loads((tmp_path / "restart_verification.json").read_text())
        assert restart["passed"]
        assert restart["new_observed_checkpoints"] == 0
        assert restart["checkpoint_tree_before"] == restart["checkpoint_tree_after"]
        return {"reported": True}

    monkeypatch.setattr(analysis, "fit_observed", lambda _: {"new_checkpoints": 0})
    monkeypatch.setattr(analysis, "run_inference", lambda _: {"completed": True, "rows": 12})
    monkeypatch.setattr(analysis, "verify", lambda _: {"passed": True})
    monkeypatch.setattr(analysis, "report", report)

    assert analysis.run_all(config) == {"reported": True}
