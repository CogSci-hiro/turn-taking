from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from turntaking.revision import stream_b_lm_regeneration
from turntaking.revision.stream_b_lm_regeneration import (
    aggregate_metrics,
    classify_missing,
    map_spans,
    render_run,
)


def test_model_hash_check_accepts_a_resolved_config(tmp_path, monkeypatch) -> None:
    repo = tmp_path / "source"
    module = repo / "src/turntaking/revision/stream_b_lm_regeneration.py"
    monkeypatch.setattr(stream_b_lm_regeneration, "__file__", str(module))
    ledger = repo / "configs/revision/stream_b_lm_regeneration_v1_model_hashes.tsv"
    ledger.parent.mkdir(parents=True)
    snapshot = tmp_path / "model"
    snapshot.mkdir()
    contents = b"fixture"
    (snapshot / "tokenizer.json").write_bytes(contents)
    digest = hashlib.sha256(contents).hexdigest()
    ledger.write_text(f"file\tsize_bytes\tsha256\ntokenizer.json\t{len(contents)}\t{digest}\n")

    resolved = tmp_path / "resolved/configs/revision/stream_b_lm_regeneration_v1.yaml"
    result = stream_b_lm_regeneration.verify_model_hashes(resolved, {"paths": {"model_snapshot": snapshot}})
    assert result["match"].tolist() == [True]


def test_scoring_entrypoint_imports_without_eeg_dependencies() -> None:
    subprocess.run([
        sys.executable, "-c",
        "import sys; sys.modules['mne'] = None; "
        "from turntaking.revision.stream_b_lm_regeneration import score_all",
    ], check=True)


def test_freeze_reuses_a_precreated_output_directory_and_validates_setup(tmp_path, monkeypatch) -> None:
    output = tmp_path / "output"
    setup = output / "specification"
    setup.mkdir(parents=True)
    snapshot = tmp_path / "model"
    snapshot.mkdir()
    tokenizer = snapshot / "tokenizer.json"
    contents = b"fixture"
    tokenizer.write_bytes(contents)
    digest = hashlib.sha256(contents).hexdigest()
    ledger = tmp_path / "stream_b_lm_regeneration_v1_model_hashes.tsv"
    ledger.write_text(f"file\tsize_bytes\tsha256\ntokenizer.json\t{len(contents)}\t{digest}\n")
    packages = dict.fromkeys(("torch", "transformers", "tokenizers", "safetensors", "numpy", "pandas"), "fixture")
    config = tmp_path / "stream_b_lm_regeneration_v1.yaml"
    config.write_text(json.dumps({
        "regeneration": {"version": stream_b_lm_regeneration.VERSION, "source_commit": "fixture"},
        "paths": {"output_root": str(output), "model_snapshot": str(snapshot), "cas_python": "fixture"},
        "runtime": packages,
    }))
    monkeypatch.setattr(stream_b_lm_regeneration, "runtime_environment", lambda _: {"packages": packages})
    monkeypatch.setattr(stream_b_lm_regeneration, "resource_snapshot", lambda _output_root: {})
    monkeypatch.setattr(
        stream_b_lm_regeneration, "dependency_rows",
        lambda _: (pd.DataFrame(index=range(251)), pd.DataFrame({"run": range(133)})),
    )
    unexpected = output / "orphan_score.tsv"
    unexpected.write_text("incomplete scoring output")
    with pytest.raises(FileExistsError, match="Unexpected output"):
        stream_b_lm_regeneration.freeze(config)
    unexpected.unlink()

    first = stream_b_lm_regeneration.freeze(config)
    saved = {path.name: path.read_bytes() for path in setup.iterdir()}
    second = stream_b_lm_regeneration.freeze(config)
    assert first["status"] == "frozen"
    assert second["status"] == "reused"
    assert first["specification_hash"] == second["specification_hash"]
    assert saved == {path.name: path.read_bytes() for path in setup.iterdir()}

    tokenizer.write_bytes(b"changed")
    with pytest.raises(AssertionError, match="hash verification failed"):
        stream_b_lm_regeneration.freeze(config)
    tokenizer.write_bytes(contents)
    (setup / "source_computation_manifest.tsv").unlink()
    with pytest.raises(FileNotFoundError, match="Incomplete LM setup"):
        stream_b_lm_regeneration.freeze(config)


def _rows() -> pd.DataFrame:
    return pd.DataFrame([
        {"annotation_index": 0, "speaker": "A", "start": 0.0, "end": .1, "source_text": "nan", "source_text_missing": False, "rendered_pieces_json": json.dumps(["nan"])},
        {"annotation_index": 1, "speaker": "A", "start": .1, "end": .2, "source_text": "y'", "source_text_missing": False, "rendered_pieces_json": json.dumps(["y'"])},
        {"annotation_index": 2, "speaker": "B", "start": .2, "end": .3, "source_text": "", "source_text_missing": True, "rendered_pieces_json": "[]"},
        {"annotation_index": 3, "speaker": "B", "start": .3, "end": .4, "source_text": "#", "source_text_missing": False, "rendered_pieces_json": "[]"},
        {"annotation_index": 4, "speaker": "B", "start": .4, "end": .5, "source_text": "salut", "source_text_missing": False, "rendered_pieces_json": json.dumps(["salut"])},
    ])


def test_production_renderer_preserves_literal_nan_and_apostrophe() -> None:
    prompt, spans, pieces = render_run(_rows(), .75)
    assert "[SpeakerA:] nan y'" in prompt
    assert "[SpeakerB:] salut" in prompt
    assert prompt.count("nan") == 1
    assert "#" not in prompt
    assert pieces["rendered_piece"].tolist() == ["nan", "y'", "salut"]
    assert {span.annotation_index for span in spans if span.kind == "annotation_piece"} == {0, 1, 4}


def test_role_mapping_is_not_first_encounter_order() -> None:
    rows = _rows().copy()
    rows.loc[:, "speaker"] = ["B", "B", "A", "A", "A"]
    prompt, _, _ = render_run(rows, .75)
    assert prompt.startswith("[SpeakerB:] nan y'")
    assert "[SpeakerA:] salut" in prompt


def test_missing_classification_is_explicit() -> None:
    assert classify_missing(pd.Series({"token_kind": "nonlexical_silence", "source_text_missing": False})) == ("no_lexical_event_silence", False)
    assert classify_missing(pd.Series({"token_kind": "missing_text", "source_text_missing": True})) == ("unresolved_missing_label", True)
    assert classify_missing(pd.Series({"token_kind": "lexical", "source_text_missing": False, "word": "nan"})) == ("genuine_lexical_missing", True)


def test_span_mapping_and_metric_aggregation() -> None:
    rows = _rows().iloc[[0, 1]].copy()
    prompt, spans, _ = render_run(rows, .75)
    # Fake tokenizer offsets: prefix, nan, y'.
    offsets = [(0, 12), (12, 15), (16, len(prompt))]
    mapped = map_spans(spans, offsets, rows)
    assert mapped["model_token_indices_json"].tolist() == ["[1]", "[2]"]
    output = aggregate_metrics(mapped, np.array([np.nan, 2.0, 3.0]), np.array([np.nan, 4.0, 6.0]))
    assert output["token_surprisal_nats"].tolist() == [2.0, 3.0]
    assert output["token_shannon_entropy_nats"].tolist() == [4.0, 6.0]


def test_multi_piece_surprisal_sums_and_entropy_means() -> None:
    rows = pd.DataFrame({"model_token_indices_json": ["[1, 2]"]})
    output = aggregate_metrics(rows, np.array([np.nan, 2.0, 3.0]), np.array([np.nan, 4.0, 6.0]))
    assert output.loc[0, "token_surprisal_nats"] == 5.0
    assert output.loc[0, "token_shannon_entropy_nats"] == 5.0

