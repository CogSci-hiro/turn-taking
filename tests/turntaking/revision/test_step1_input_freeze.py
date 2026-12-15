from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from turntaking.revision import step1_input_freeze
from turntaking.revision.step1_input_freeze import (
    ADJUSTED_CACHE_KEYS,
    adjusted_cache_role,
    exclusion_label,
    parse_exclusion_label,
    sha256_file,
    sha256_json,
)


def test_exclusion_label_round_trip() -> None:
    values = (1, 3, 8)
    label = exclusion_label(reversed(values))
    assert label == "exclude-01_03_08"
    assert parse_exclusion_label(label) == values


def test_adjusted_cache_roles_are_partition_specific() -> None:
    assert adjusted_cache_role(1) == "outer_test"
    assert adjusted_cache_role(2) == "outer_training_or_inner_validation"
    assert adjusted_cache_role(3) == "inner_training"
    assert adjusted_cache_role(4) == "tuning_support_only"


def test_target_independent_cache_key_contract() -> None:
    assert ADJUSTED_CACHE_KEYS == {
        "adjusted",
        "event_ids",
        "channel_names",
        "times",
        "selected_trf_alpha",
    }
    assert not {
        "residual_target",
        "predictions",
        "selected_alpha",
        "pearson_r",
        "null_maximum",
    } & ADJUSTED_CACHE_KEYS


def test_sha256_helpers_are_stable(tmp_path) -> None:
    path = tmp_path / "value.bin"
    path.write_bytes(b"bounded-streaming-hash")
    assert sha256_file(path, chunk_bytes=3) == hashlib.sha256(path.read_bytes()).hexdigest()
    value = {"runs": np.asarray([3, 4]).tolist(), "subject": "sub-004"}
    expected = hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()
    assert sha256_json(value) == expected


def test_freeze_validates_inputs_with_empty_workflow_directory(tmp_path, monkeypatch):
    output = tmp_path / "freeze"
    output.mkdir()
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps({
        "role": "final_elife_step1_input_freeze",
        "paths": {"output_root": str(output)},
    }))

    def missing_input(*_):
        raise FileNotFoundError("Missing test source")

    monkeypatch.setattr(step1_input_freeze, "validate_paths", missing_input)
    with pytest.raises(FileNotFoundError, match="Missing test source"):
        step1_input_freeze.run(config)
    manifest = output / "authoritative_input_manifest.json"
    manifest.write_text("existing version")
    with pytest.raises(FileExistsError, match="Refusing to overwrite versioned output"):
        step1_input_freeze.run(config)
    assert manifest.read_text() == "existing version"
