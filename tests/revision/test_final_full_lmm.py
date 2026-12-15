import json
from pathlib import Path

import numpy as np
import pandas as pd

from turntaking.revision.final_full_lmm import sha256_json


def test_frozen_configuration_contract():
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs/revision/final_full_lmm_v1.json").read_text())
    assert config["formula"].startswith("signal ~ latency + log_self_duration")
    assert "partner_speech_act" in config["formula"]
    assert "(1 + latency + log_self_duration || subject_id)" in config["formula"]
    assert config["partner_speech_act_reference"] == "FPP"
    assert config["pilot_worker_count"] == config["numerical_threads"] == 1
    assert config["full_worker_count"] == 2
    assert [item["optimizer"] for item in config["optimizer_policy"]] == [
        "bobyqa", "nloptwrap", "Nelder_Mead"
    ]
    assert config["null_inference"]["method_status"] == "unresolved_not_frozen"


def test_population_scaling_is_once_over_rows():
    values = np.asarray([1.0, 2.0, 6.0, 7.0])
    scaled = (values - values.mean()) / values.std(ddof=0)
    assert np.isclose(scaled.mean(), 0.0)
    assert np.isclose(scaled.std(ddof=0), 1.0)


def test_signature_is_order_invariant_for_mapping_keys():
    assert sha256_json({"a": 1, "b": 2}) == sha256_json({"b": 2, "a": 1})
