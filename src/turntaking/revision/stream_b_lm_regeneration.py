"""Cohort-wide, versioned Claire-Mistral regeneration for Stream B.

The command writes only below the configured new output root. It treats the
251-row recovery-v2 readiness table as immutable, scores each unique dyad/run
once with one model instance, and rebuilds participant caches without changing
any non-LM feature column.
"""

from __future__ import annotations

from turntaking.release.contract import site_selection

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import resource
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

for _name in (
    "BLIS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import yaml

VERSION = "stream_b_lm_regeneration_v1"
NONLEXICAL = {"#": "silence", "@": "laughter", "*": "noise"}
SPACELESS_BEFORE = {".", ",", ";", ":", "!", "?", ")", "]", "}", "…", "%"}
APOSTROPHE_ENDINGS = ("'", "’")
PUNCTUATION_ONLY = re.compile(r"^[^\wÀ-ÿ]+$", re.UNICODE)
N_TIMES = 15_360
SFREQ = 64.0
LAGS = np.arange(52, dtype=int)
LM_COLUMNS = {"surprisal": 36, "entropy": 37}


@dataclass(frozen=True)
class Span:
    kind: str
    start: int
    end: int
    annotation_index: int | None = None
    piece_index: int | None = None


def load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("regeneration", {}).get("version") != VERSION:
        raise ValueError(f"Expected {VERSION} configuration: {path}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def file_record(path: Path, *, include_hash: bool = True) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False, "size_bytes": None, "sha256": None}
    return {
        "path": str(path), "exists": True, "size_bytes": path.stat().st_size,
        "sha256": sha256(path) if include_hash else None,
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_tsv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, sep="\t", index=False, na_rep="n/a")
    temporary.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, na_rep="n/a")
    temporary.replace(path)


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def runtime_environment(python: Path) -> dict[str, Any]:
    code = """import json,platform,sys\nmods={}\nfor n in ['torch','transformers','tokenizers','safetensors','numpy','pandas','accelerate']:\n try:\n  m=__import__(n);mods[n]=getattr(m,'__version__','unknown')\n except Exception as e:mods[n]='unavailable:'+type(e).__name__\nimport torch\nprint(json.dumps({'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'packages':mods,'mps':torch.backends.mps.is_available(),'cuda':torch.cuda.is_available()}))"""
    result = subprocess.run([str(python), "-c", code], text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def resource_snapshot(output_root: Path) -> dict[str, Any]:
    disk = shutil.disk_usage(output_root)
    result: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(), "platform": platform.platform(),
        "machine": platform.machine(), "disk_total_bytes": disk.total,
        "disk_used_bytes": disk.used, "disk_free_bytes": disk.free,
    }
    for key, command in (("memory_pressure", ["memory_pressure"]), ("active_jobs", ["ps", "-axo", "pid,%cpu,%mem,rss,etime,command"])):
        probe = subprocess.run(command, text=True, capture_output=True, check=False)
        if probe.returncode:
            result[key] = probe.stderr.strip()
        elif key == "active_jobs":
            lines = probe.stdout.splitlines()
            result[key] = lines[:1] + sorted(lines[1:], key=lambda x: float(x.split()[1]), reverse=True)[:25]
        else:
            result[key] = probe.stdout.strip()
    return result


def dyad_subjects(dyad_id: str) -> tuple[str, str]:
    index = int(dyad_id.removeprefix("dyad-"))
    return f"sub-{2 * index - 1:03d}", f"sub-{2 * index:03d}"


def subject_speaker(subject: str) -> str:
    return "A" if int(subject.removeprefix("sub-")) % 2 else "B"


def classify_token(text: str, missing: bool) -> str:
    if missing:
        return "missing_text"
    if text in NONLEXICAL:
        return f"nonlexical_{NONLEXICAL[text]}"
    if "_" in text:
        return "underscore_multiword"
    if PUNCTUATION_ONLY.fullmatch(text) is not None:
        return "punctuation_only"
    return "lexical"


def rendered_pieces(text: str, missing: bool) -> list[str]:
    if missing or text in NONLEXICAL:
        return []
    if "_" in text:
        return [piece.strip() for piece in text.split("_") if piece.strip()]
    return [text]


def read_source_tokens(source: Path, *, dyad_id: str, subject: str, run: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with source.open(encoding="utf-8-sig", newline="") as handle:
        for source_row_number, row in enumerate(csv.reader(handle), start=1):
            if len(row) != 4 or row[0].strip() != "TokensAlign":
                continue
            raw = row[3]
            missing = raw.strip() == ""
            text = raw.strip()
            pieces = rendered_pieces(text, missing)
            rows.append({
                "dyad_id": dyad_id, "run": run, "speaker": subject_speaker(subject),
                "source_subject": subject, "source_path": str(source),
                "source_row_number": source_row_number, "start": float(row[1]), "end": float(row[2]),
                "source_text": text, "source_text_missing": missing,
                "token_kind": classify_token(text, missing), "render_for_lm": bool(pieces),
                "rendered_text": " ".join(pieces), "rendered_pieces_json": json.dumps(pieces, ensure_ascii=False),
            })
    return rows


def prepare_run_tokens(config: dict[str, Any], dyad_id: str, run: int) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    annotation_root = Path(config["paths"]["annotation_root"])
    rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for subject in dyad_subjects(dyad_id):
        path = annotation_root / f"{subject}_run-{run}_palign.csv"
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required source annotation unavailable: {path}")
        rows.extend(read_source_tokens(path, dyad_id=dyad_id, subject=subject, run=run))
        sources.append(file_record(path))
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(["start", "end", "speaker", "source_row_number"], kind="stable").reset_index(drop=True)
    frame.insert(0, "annotation_index", np.arange(len(frame), dtype=int))
    frame["source_interval_id"] = [
        f"{dyad_id}_run-{run}_speaker-{speaker}_source-row-{source_row}"
        for speaker, source_row in zip(frame["speaker"], frame["source_row_number"], strict=True)
    ]
    return frame, sources


def _append(parts: list[str], spans: list[Span], text: str, kind: str, annotation_index: int | None = None, piece_index: int | None = None) -> None:
    if not text:
        return
    start = sum(map(len, parts))
    parts.append(text)
    spans.append(Span(kind, start, start + len(text), annotation_index, piece_index))


def render_run(tokens: pd.DataFrame, newline_gap: float) -> tuple[str, list[Span], pd.DataFrame]:
    """The sole production renderer used by tests, repeatability, and scoring."""
    parts: list[str] = []
    spans: list[Span] = []
    pieces: list[dict[str, Any]] = []
    previous_speaker: str | None = None
    previous_end: float | None = None
    previous_piece: str | None = None
    at_line_start = True
    for row in tokens.itertuples(index=False):
        raw_pieces = [str(x) for x in json.loads(str(row.rendered_pieces_json))]
        force_newline = (
            previous_speaker is None or str(row.speaker) != previous_speaker
            or (previous_end is not None and max(0.0, float(row.start) - previous_end) >= newline_gap)
            or str(row.source_text) == "#"
        )
        if force_newline and parts and not parts[-1].endswith("\n"):
            _append(parts, spans, "\n", "separator")
            at_line_start = True
            previous_piece = None
        if raw_pieces and at_line_start:
            _append(parts, spans, f"[Speaker{row.speaker}:] ", "speaker_prefix")
            at_line_start = False
        for piece_index, piece in enumerate(raw_pieces):
            if previous_piece is not None and piece not in SPACELESS_BEFORE and not piece.startswith(APOSTROPHE_ENDINGS) and not previous_piece.endswith(APOSTROPHE_ENDINGS):
                _append(parts, spans, " ", "separator")
            _append(parts, spans, piece, "annotation_piece", int(row.annotation_index), piece_index)
            pieces.append({
                "annotation_index": int(row.annotation_index), "piece_index": piece_index,
                "rendered_piece": piece, "speaker": str(row.speaker), "start": float(row.start),
                "end": float(row.end), "source_text": str(row.source_text),
            })
            previous_piece = piece
        previous_speaker = str(row.speaker)
        previous_end = float(row.end)
        if not raw_pieces:
            previous_piece = None
    return "".join(parts), spans, pd.DataFrame(pieces)


def map_spans(spans: Sequence[Span], offsets: Sequence[Sequence[int]], tokens: pd.DataFrame) -> pd.DataFrame:
    mapped: dict[int, list[int]] = {int(i): [] for i in tokens["annotation_index"]}
    for span in spans:
        if span.kind != "annotation_piece" or span.annotation_index is None:
            continue
        for model_index, (left, right) in enumerate(offsets):
            if min(int(right), span.end) > max(int(left), span.start):
                mapped[span.annotation_index].append(model_index)
    result = tokens.copy()
    result["model_token_indices_json"] = [json.dumps(sorted(set(mapped[int(i)]))) for i in result["annotation_index"]]
    result["n_model_pieces"] = result["model_token_indices_json"].map(lambda x: len(json.loads(x)))
    return result


def aggregate_metrics(tokens: pd.DataFrame, surprisal: np.ndarray, entropy: np.ndarray) -> pd.DataFrame:
    result = tokens.copy()
    values_s: list[float] = []
    values_e: list[float] = []
    for encoded in result["model_token_indices_json"]:
        indices = np.asarray(json.loads(str(encoded)), dtype=int)
        if indices.size == 0:
            values_s.append(np.nan); values_e.append(np.nan); continue
        s = surprisal[indices]; e = entropy[indices]
        values_s.append(float(np.sum(s[np.isfinite(s)])) if np.isfinite(s).any() else np.nan)
        values_e.append(float(np.mean(e[np.isfinite(e)])) if np.isfinite(e).any() else np.nan)
    result["token_surprisal_nats"] = values_s
    result["token_shannon_entropy_nats"] = values_e
    return result


def compute_metrics(model: Any, input_ids: Sequence[int], *, device: str, max_length: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    import torch
    length = len(input_ids)
    surprisal = np.full(length, np.nan, dtype=np.float64)
    entropy = np.full(length, np.nan, dtype=np.float64)
    with torch.inference_mode():
        for target_start in range(1, length, stride):
            target_end = min(target_start + stride, length)
            window_start = max(0, target_end - max_length)
            ids = torch.tensor([input_ids[window_start:target_end]], dtype=torch.long, device=device)
            mask = torch.ones_like(ids)
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[0, :-1, :]
            log_probs = torch.log_softmax(logits, dim=-1)
            probabilities = torch.exp(log_probs)
            local = torch.arange(max(target_start, window_start + 1), target_end, device=device) - window_start - 1
            targets = ids[0, local + 1]
            selected = log_probs[local]
            absolute = np.arange(max(target_start, window_start + 1), target_end)
            surprisal[absolute] = (-selected.gather(1, targets[:, None])[:, 0]).float().cpu().numpy()
            entropy[absolute] = (-(probabilities[local] * selected).sum(dim=-1)).float().cpu().numpy()
            del ids, mask, logits, log_probs, probabilities, local, targets, selected
    return surprisal, entropy


def load_model(config: dict[str, Any]) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    settings = config["model"]
    if settings["device"] != "mps" or not torch.backends.mps.is_available():
        raise RuntimeError("Frozen MPS execution requested but MPS is unavailable")
    random.seed(int(config["determinism"]["python_seed"]))
    np.random.seed(int(config["determinism"]["numpy_seed"]))
    torch.manual_seed(int(config["determinism"]["torch_seed"]))
    torch.use_deterministic_algorithms(bool(config["determinism"]["deterministic_algorithms"]))
    snapshot = str(config["paths"]["model_snapshot"])
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation=str(settings["attention_backend"]),
    ).to("mps")
    model.eval()
    return tokenizer, model


def score_run(config: dict[str, Any], output_root: Path, tokenizer: Any, model: Any, dyad_id: str, run: int, provenance_hash: str, *, force: bool = False, destination_suffix: str = "") -> dict[str, Any]:
    run_root = output_root / "lm/scored_runs" / dyad_id / f"run-{run}{destination_suffix}"
    summary_path = run_root / "run_summary.json"
    tokens, sources = prepare_run_tokens(config, dyad_id, run)
    prompt, spans, pieces = render_run(tokens, float(config["rendering"]["newline_gap_seconds"]))
    encoded = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False, return_attention_mask=False)
    input_signature = hash_json({
        "provenance": provenance_hash, "sources": sources, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "input_ids_sha256": hashlib.sha256(np.asarray(encoded["input_ids"], dtype=np.int64).tobytes()).hexdigest(),
    })
    if not force and summary_path.is_file() and (run_root / "token_uncertainty.csv").is_file():
        saved = json.loads(summary_path.read_text(encoding="utf-8"))
        if saved.get("status") == "complete" and saved.get("input_signature") == input_signature:
            return {**saved, "reused": True}
    parent = run_root.parent
    parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{run_root.name}.", dir=parent))
    started_at = datetime.now(UTC).isoformat()
    start = time.perf_counter()
    try:
        surprisal, entropy = compute_metrics(
            model, encoded["input_ids"], device=str(config["model"]["device"]),
            max_length=int(config["model"]["max_length"]), stride=int(config["model"]["stride"]),
        )
        mapped = map_spans(spans, encoded["offset_mapping"], tokens)
        scored = aggregate_metrics(mapped, surprisal, entropy)
        write_csv(temporary / "token_uncertainty.csv", scored)
        write_csv(temporary / "rendered_pieces.csv", pieces)
        (temporary / "rendered_prompt.txt").write_text(prompt, encoding="utf-8")
        write_json(temporary / "prompt_spans.json", [asdict(span) for span in spans])
        np.savez_compressed(
            temporary / "model_inputs.npz", input_ids=np.asarray(encoded["input_ids"], dtype=np.int32),
            offset_mapping=np.asarray(encoded["offset_mapping"], dtype=np.int32),
            attention_mask=np.ones(len(encoded["input_ids"]), dtype=bool),
        )
        lexical = scored["render_for_lm"].astype(bool)
        finite = np.isfinite(scored["token_surprisal_nats"]) & np.isfinite(scored["token_shannon_entropy_nats"])
        summary = {
            "status": "complete", "version": VERSION, "dyad_id": dyad_id, "run": run,
            "started_at": started_at, "completed_at": datetime.now(UTC).isoformat(),
            "elapsed_seconds": time.perf_counter() - start, "input_signature": input_signature,
            "provenance_hash": provenance_hash, "source_files": sources,
            "annotations": len(scored), "lexical_annotations": int(lexical.sum()),
            "scored_lexical_annotations": int((lexical & finite).sum()),
            "missing_lexical_annotations": int((lexical & ~finite).sum()),
            "nonlexical_annotations": int((~lexical & ~scored["source_text_missing"].astype(bool)).sum()),
            "missing_text_annotations": int(scored["source_text_missing"].astype(bool).sum()),
            "prompt_characters": len(prompt), "model_tokens": len(encoded["input_ids"]),
            "speaker_map": {"A": "SpeakerA", "B": "SpeakerB"}, "context_reset": "this run",
            "token_uncertainty_sha256": sha256(temporary / "token_uncertainty.csv"),
            "rendered_prompt_sha256": sha256(temporary / "rendered_prompt.txt"),
            "max_rss_bytes_measured": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        }
        write_json(temporary / "run_summary.json", summary)
        if run_root.exists():
            raise FileExistsError(f"Refusing to overwrite mismatched checkpoint: {run_root}")
        temporary.replace(run_root)
        return {**summary, "reused": False}
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def dependency_rows(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    readiness = pd.read_csv(Path(config["paths"]["input_readiness"]), sep="\t", keep_default_na=False)
    if len(readiness) != 251 or readiness["run_key"].duplicated().any():
        raise AssertionError("The immutable input readiness must contain 251 unique rows")
    excluded_subject, excluded_run = site_selection("excluded_incomplete_run")
    if ((readiness["subject_id"] == excluded_subject) & (readiness["run"].astype(int) == excluded_run)).any():
        raise AssertionError("The frozen incomplete run must remain excluded")
    annotation_root = Path(config["paths"]["annotation_root"])
    source_rows: list[dict[str, Any]] = []
    for (dyad_id, run), views in readiness.groupby(["dyad_id", "run"], sort=True):
        run = int(run)
        subjects = dyad_subjects(str(dyad_id))
        records = [file_record(annotation_root / f"{subject}_run-{run}_palign.csv") for subject in subjects]
        source_rows.append({
            "source_computation_id": f"{dyad_id}/run-{run}", "dyad_id": dyad_id, "run": run,
            "source_subject_a": subjects[0], "source_subject_b": subjects[1],
            "source_a_path": records[0]["path"], "source_b_path": records[1]["path"],
            "source_a_sha256": records[0]["sha256"], "source_b_sha256": records[1]["sha256"],
            "source_a_size_bytes": records[0]["size_bytes"], "source_b_size_bytes": records[1]["size_bytes"],
            "affected_participant_runs": int(len(views)),
            "affected_run_keys": ";".join(sorted(views["run_key"].astype(str))),
            "source_status": "available" if all(record["exists"] and record["size_bytes"] for record in records) else "unavailable",
        })
    computations = pd.DataFrame(source_rows)
    if computations["dyad_id"].nunique() != 17 or len(computations) != 133:
        raise AssertionError(f"Expected 17 dyads and 133 computations, observed {computations['dyad_id'].nunique()} and {len(computations)}")
    if not computations["source_status"].eq("available").all():
        raise FileNotFoundError("At least one required source annotation is unavailable")
    return readiness, computations


def verify_model_hashes(config_path: Path, config: dict[str, Any]) -> pd.DataFrame:
    expected_path = config_path.with_name("stream_b_lm_regeneration_v1_model_hashes.tsv")
    if not expected_path.is_file():
        # A site-resolved config can live apart from the checked-in hash ledger.
        expected_path = Path(__file__).resolve().parents[3] / "configs/revision" / expected_path.name
    expected = pd.read_csv(expected_path, sep="\t", keep_default_na=False)
    snapshot = Path(config["paths"]["model_snapshot"])
    rows = []
    for row in expected.itertuples(index=False):
        path = snapshot / str(row.file)
        actual = file_record(path)
        ok = actual["exists"] and int(actual["size_bytes"]) == int(row.size_bytes) and actual["sha256"] == str(row.sha256)
        rows.append({"file": row.file, "expected_size_bytes": int(row.size_bytes), "actual_size_bytes": actual["size_bytes"], "expected_sha256": row.sha256, "actual_sha256": actual["sha256"], "match": ok})
    result = pd.DataFrame(rows)
    if not result["match"].all():
        raise AssertionError("Frozen model/tokenizer hash verification failed")
    return result


def write_implementation_lock(config_path: Path, root: Path) -> dict[str, Any]:
    module = Path(__file__).resolve()
    tests = module.parents[3] / "tests/turntaking/revision/test_stream_b_lm_regeneration.py"
    repository = module.parents[3]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository, text=True, capture_output=True, check=True
    ).stdout.strip()
    lock = {
        "created_at": datetime.now(UTC).isoformat(), "git_commit": commit,
        "configuration": file_record(config_path.resolve()), "production_module": file_record(module),
        "focused_tests": file_record(tests),
    }
    lock["implementation_hash"] = hash_json(lock)
    path = root / "specification/implementation_lock.json"
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        signed = {key: value for key, value in existing.items() if key != "implementation_hash"}
        if existing["implementation_hash"] != hash_json(signed):
            raise ValueError(f"Implementation lock hash mismatch: {path}")
        for key in ("git_commit", "configuration", "production_module", "focused_tests"):
            if existing[key] != lock[key]:
                raise AssertionError(f"Implementation changed after its lock was frozen: {key}")
        return existing
    write_json(path, lock)
    return lock


def freeze(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    root = Path(config["paths"]["output_root"])
    setup = root / "specification"
    frozen = setup / "frozen_specification.json"
    lock_path = setup / "implementation_lock.json"
    source_manifest = setup / "source_computation_manifest.tsv"
    model_manifest = setup / "model_tokenizer_hashes.tsv"
    existing = json.loads(frozen.read_text(encoding="utf-8")) if frozen.exists() else None
    if existing is None:
        # Snakemake creates the output parents before running the stage.
        setup_files = {frozen, lock_path, source_manifest, model_manifest}
        temporary_files = {path.with_suffix(path.suffix + ".tmp") for path in setup_files}
        for path in root.rglob("*"):
            if path.is_symlink() or (not path.is_dir() and path not in setup_files | temporary_files):
                raise FileExistsError(f"Unexpected output before the LM specification was frozen: {path}")
    else:
        signed = {key: value for key, value in existing.items() if key != "specification_hash"}
        if existing["specification_hash"] != hash_json(signed):
            raise ValueError(f"Frozen LM specification hash mismatch: {frozen}")
        if not lock_path.is_file():
            raise FileNotFoundError(f"Incomplete LM setup: {lock_path}")

    readiness, computations = dependency_rows(config)
    model_hashes = verify_model_hashes(config_path, config)
    environment = runtime_environment(Path(config["paths"]["cas_python"]))
    expected_runtime = config["runtime"]
    for package in ("torch", "transformers", "tokenizers", "safetensors", "numpy", "pandas"):
        if str(environment["packages"][package]) != str(expected_runtime[package]):
            raise AssertionError(f"Runtime mismatch for {package}: {environment['packages'][package]} != {expected_runtime[package]}")
    specification = {
        "version": VERSION,
        "source_commit": config["regeneration"]["source_commit"],
        "configuration": config, "configuration_file": file_record(config_path),
        "dependency_resolution": {
            "planning_count": 18, "analysed_dyads": 17,
            "resolution": "The diagnostic dyad stays outside the frozen cohort",
            "source_run_computations": len(computations), "source_annotation_files": 2 * len(computations),
            "participant_run_views": len(readiness), "excluded_sub_015_run_3_preserved": True,
        },
        "runtime_environment": environment, "model_hashes": model_hashes.to_dict(orient="records"),
        "acceptance": "internally consistent distinct feature version; historical numerical parity is not an acceptance criterion",
    }
    if existing is not None:
        for key, value in specification.items():
            if existing.get(key) != value:
                raise ValueError(f"Frozen LM specification no longer matches {key}: {frozen}")
    for path, table in ((source_manifest, computations), (model_manifest, model_hashes)):
        if path.exists():
            if path.read_text(encoding="utf-8") != table.to_csv(sep="\t", index=False, na_rep="n/a"):
                raise ValueError(f"LM setup manifest no longer matches its inputs: {path}")
        elif existing is not None:
            raise FileNotFoundError(f"Incomplete LM setup: {path}")
        else:
            write_tsv(path, table)

    lock = write_implementation_lock(config_path, root)
    if existing is not None:
        return {"status": "reused", "path": str(frozen), "specification_hash": existing["specification_hash"], "implementation_hash": lock["implementation_hash"]}
    specification["frozen_at"] = datetime.now(UTC).isoformat()
    specification["resources_before_launch"] = resource_snapshot(root)
    specification["specification_hash"] = hash_json(specification)
    write_json(frozen, specification)
    return {"status": "frozen", "path": str(frozen), "specification_hash": specification["specification_hash"], "implementation_hash": lock["implementation_hash"], "source_computations": len(computations)}


def production_checks(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    root = Path(config["paths"]["output_root"])
    frozen_path = root / "specification/frozen_specification.json"
    if not frozen_path.is_file():
        raise FileNotFoundError("Freeze the specification before production checks")
    # Synthetic rows exercise the same parser-independent production renderer.
    frame = pd.DataFrame([
        {"annotation_index": 0, "speaker": "A", "start": 0.0, "end": .1, "source_text": "nan", "source_text_missing": False, "rendered_pieces_json": '["nan"]'},
        {"annotation_index": 1, "speaker": "A", "start": .1, "end": .2, "source_text": "y'", "source_text_missing": False, "rendered_pieces_json": '["y\\u0027"]'},
        {"annotation_index": 2, "speaker": "B", "start": .2, "end": .3, "source_text": "", "source_text_missing": True, "rendered_pieces_json": '[]'},
        {"annotation_index": 3, "speaker": "B", "start": .3, "end": .4, "source_text": "#", "source_text_missing": False, "rendered_pieces_json": '[]'},
        {"annotation_index": 4, "speaker": "B", "start": .4, "end": .5, "source_text": "bonjour", "source_text_missing": False, "rendered_pieces_json": '["bonjour"]'},
    ])
    prompt, spans, pieces = render_run(frame, float(config["rendering"]["newline_gap_seconds"]))
    assertions = {
        "literal_nan_rendered": "nan" in prompt,
        "y_apostrophe_preserved": "y'" in prompt,
        "actual_missing_not_rendered_as_nan": prompt.count("nan") == 1,
        "nonlexical_marker_not_rendered": "#" not in prompt,
        "roles_fixed": "[SpeakerA:]" in prompt and "[SpeakerB:]" in prompt,
        "piece_identity": pieces["rendered_piece"].tolist() == ["nan", "y'", "bonjour"],
        "context_reset_unit": config["rendering"]["context_reset"].startswith("each dyad run"),
    }
    logits = np.array([[0.0, math.log(3.0)]], dtype=np.float64)
    probabilities = np.exp(logits - np.log(np.exp(logits).sum(axis=1, keepdims=True)))
    expected_surprisal = -math.log(0.75)
    expected_entropy = -(0.25 * math.log(0.25) + 0.75 * math.log(0.75))
    assertions["surprisal_definition"] = abs(-math.log(probabilities[0, 1]) - expected_surprisal) < 1e-12
    assertions["entropy_definition"] = bool(abs(-(probabilities * np.log(probabilities)).sum() - expected_entropy) < 1e-12)
    tokens, sources = prepare_run_tokens(config, *site_selection("lm_context_example"))
    actual_prompt, actual_spans, _ = render_run(tokens, float(config["rendering"]["newline_gap_seconds"]))
    assertions.update({
        "production_source_has_both_roles": set(tokens["speaker"]) == {"A", "B"},
        "production_keys_unique": not tokens["source_interval_id"].duplicated().any(),
        "production_times_unchanged": bool((tokens["end"] >= tokens["start"]).all()),
        "production_prompt_nonempty": bool(actual_prompt and actual_spans),
        "literal_nan_source_preserved": bool((~tokens.loc[tokens["source_text"] == "nan", "source_text_missing"].astype(bool)).all()),
    })
    passed = all(assertions.values())
    result = {"status": "passed" if passed else "failed", "assertions": assertions, "synthetic_prompt": prompt, "production_probe_sources": sources, "production_probe_annotations": len(tokens), "production_probe_prompt_sha256": hashlib.sha256(actual_prompt.encode()).hexdigest()}
    write_json(root / "validation/pre_model_checks.json", result)
    if not passed:
        raise AssertionError(f"Production checks failed: {assertions}")
    return result


def score_all(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    root = Path(config["paths"]["output_root"])
    specification = json.loads((root / "specification/frozen_specification.json").read_text(encoding="utf-8"))
    implementation = json.loads((root / "specification/implementation_lock.json").read_text(encoding="utf-8"))
    checks = json.loads((root / "validation/pre_model_checks.json").read_text(encoding="utf-8"))
    if checks.get("status") != "passed":
        raise RuntimeError("Pre-model production checks have not passed")
    _, computations = dependency_rows(config)
    before = resource_snapshot(root)
    if before["disk_free_bytes"] < 5_000_000_000:
        raise RuntimeError("Less than 5 GB free; refusing to load the model")
    write_json(root / "provenance/resources_before_model.json", before)
    started = time.perf_counter()
    tokenizer, model = load_model(config)
    load_elapsed = time.perf_counter() - started
    first = config["determinism"]["repeatability_run"]
    production_provenance_hash = hash_json({"specification_hash": specification["specification_hash"], "implementation_hash": implementation["implementation_hash"]})
    primary = score_run(config, root, tokenizer, model, str(first["dyad_id"]), int(first["run"]), production_provenance_hash)
    repeat = score_run(config, root, tokenizer, model, str(first["dyad_id"]), int(first["run"]), production_provenance_hash, force=True, destination_suffix="-repeatability")
    a = pd.read_csv(Path(primary.get("output_path", root / f"lm/scored_runs/{first['dyad_id']}/run-{first['run']}/token_uncertainty.csv")), keep_default_na=False) if primary.get("output_path") else pd.read_csv(root / f"lm/scored_runs/{first['dyad_id']}/run-{first['run']}/token_uncertainty.csv", keep_default_na=False)
    b = pd.read_csv(root / f"lm/scored_runs/{first['dyad_id']}/run-{first['run']}-repeatability/token_uncertainty.csv", keep_default_na=False)
    identity_columns = [column for column in a.columns if column not in {"token_surprisal_nats", "token_shannon_entropy_nats"}]
    identity_exact = a[identity_columns].astype(str).equals(b[identity_columns].astype(str))
    comparisons = {}
    for column in ("token_surprisal_nats", "token_shannon_entropy_nats"):
        left = pd.to_numeric(a[column], errors="coerce").to_numpy(float)
        right = pd.to_numeric(b[column], errors="coerce").to_numpy(float)
        comparisons[column] = {"missingness_exact": bool(np.array_equal(np.isnan(left), np.isnan(right))), "bitwise_equal": bool(np.array_equal(left, right, equal_nan=True)), "max_absolute_error_nats": float(np.nanmax(np.abs(left - right), initial=0.0))}
    repeatability = {"status": "passed" if identity_exact and all(item["bitwise_equal"] for item in comparisons.values()) else "failed", "identity_exact": identity_exact, "metrics": comparisons, "first": primary, "repeat": repeat}
    write_json(root / "validation/model_repeatability.json", repeatability)
    if repeatability["status"] != "passed":
        raise AssertionError("Frozen production repeatability check failed")
    shutil.rmtree(root / f"lm/scored_runs/{first['dyad_id']}/run-{first['run']}-repeatability")
    outcomes = [primary]
    deadline = started + float(config["regeneration"]["model_execution_budget_hours"]) * 3600
    for row in computations.itertuples(index=False):
        if str(row.dyad_id) == str(first["dyad_id"]) and int(row.run) == int(first["run"]):
            continue
        if time.perf_counter() >= deadline:
            break
        outcome = score_run(config, root, tokenizer, model, str(row.dyad_id), int(row.run), production_provenance_hash)
        outcomes.append(outcome)
        print(json.dumps({"completed": len(outcomes), "total": len(computations), "dyad_id": row.dyad_id, "run": int(row.run), "elapsed_seconds": outcome["elapsed_seconds"]}), flush=True)
    frame = pd.DataFrame(outcomes)
    write_tsv(root / "reports/scoring_outcomes.tsv", frame)
    summary = {
        "status": "complete" if len(outcomes) == len(computations) else "budget_reached",
        "completed_source_computations": len(outcomes), "remaining_source_computations": len(computations) - len(outcomes),
        "model_load_seconds": load_elapsed, "model_execution_elapsed_seconds": time.perf_counter() - started,
        "measured_sum_run_seconds": float(frame["elapsed_seconds"].sum()),
        "max_rss_bytes_measured": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "resources_after": resource_snapshot(root), "single_model_instance": True,
    }
    write_json(root / "reports/scoring_summary.json", summary)
    return summary


def event_path(root: Path, subject: str, run: int, metric: str) -> Path:
    directory, descriptor = ("lm_surprisal", "lmSurprisal") if metric == "surprisal" else ("lm_shannon_entropy", "lmShannonEntropy")
    return root / "lm/events" / directory / f"{subject}_ses-01_task-conversation_run-{run}_desc-{descriptor}_features.tsv"


def historical_event_path(config: dict[str, Any], subject: str, run: int, metric: str) -> Path:
    directory, descriptor = ("surprisal", "lmSurprisal") if metric == "surprisal" else ("entropy", "lmShannonEntropy")
    return Path(config["paths"]["historical_event_root"]) / directory / f"{subject}_ses-01_task-conversation_run-{run}_desc-{descriptor}_features.tsv"


def export_events(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    root = Path(config["paths"]["output_root"])
    _, computations = dependency_rows(config)
    scoring = json.loads((root / "reports/scoring_summary.json").read_text(encoding="utf-8"))
    if scoring["status"] != "complete":
        raise RuntimeError("All source computations must complete before event export")
    outcomes: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for row in computations.itertuples(index=False):
        dyad_id, run = str(row.dyad_id), int(row.run)
        source = root / "lm/scored_runs" / dyad_id / f"run-{run}/token_uncertainty.csv"
        table = pd.read_csv(source, keep_default_na=False)
        for speaker, subject in zip(("A", "B"), dyad_subjects(dyad_id), strict=True):
            subset = table.loc[table["speaker"].eq(speaker)].copy()
            subset = subset.sort_values(["start", "end", "annotation_index"], kind="stable").reset_index(drop=True)
            subset["word_index"] = np.arange(1, len(subset) + 1)
            for metric, source_column in (("surprisal", "token_surprisal_nats"), ("entropy", "token_shannon_entropy_nats")):
                output = event_path(root, subject, run, metric)
                if output in seen_paths:
                    raise AssertionError(f"Duplicate event export key: {output}")
                seen_paths.add(output)
                values = pd.to_numeric(subset[source_column], errors="coerce")
                event = pd.DataFrame({
                    "onset": pd.to_numeric(subset["start"]).round(6),
                    "duration": (pd.to_numeric(subset["end"]) - pd.to_numeric(subset["start"])).round(6),
                    "speaker": subset["speaker"], "word": subset["source_text"],
                    "source_text_missing": subset["source_text_missing"].astype(bool),
                    "normalized_word": subset["rendered_text"], "token_kind": subset["token_kind"],
                    "rendered_pieces_json": subset["rendered_pieces_json"], "word_index": subset["word_index"],
                    metric: values, "run": run, "dyad_id": dyad_id,
                    "lm_token_id": [f"{dyad_id}_run-{run}_speaker-{speaker}_ann-{index}" for index in subset["annotation_index"]],
                    "source_interval_id": subset["source_interval_id"],
                    "alignment_status": np.where(values.notna(), "ok", np.where(subset["render_for_lm"].astype(bool), "missing_lexical_score", np.where(subset["source_text_missing"].astype(bool), "missing_source_text", "not_applicable_nonlexical"))),
                    "source_annotation_path": subset["source_path"], "source_row_number": subset["source_row_number"],
                })
                write_tsv(output, event)
                sidecar = {
                    "version": VERSION, "metric": metric, "units": "nats", "dyad_id": dyad_id,
                    "subject": subject, "speaker": speaker, "run": run, "rows": len(event),
                    "finite_scores": int(values.notna().sum()), "missing_scores": int(values.isna().sum()),
                    "literal_nan_words": int(event["word"].eq("nan").sum()),
                    "actual_missing_text": int(event["source_text_missing"].astype(bool).sum()),
                    "source_token_uncertainty": file_record(source), "feature_file": file_record(output),
                    "semantics": config["metrics"], "rendering": config["rendering"],
                }
                write_json(output.with_suffix(".json"), sidecar)
                outcomes.append({
                    "dyad_id": dyad_id, "run": run, "speaker": speaker, "source_subject": subject,
                    "metric": metric, "rows": len(event), "finite_scores": int(values.notna().sum()),
                    "missing_scores": int(values.isna().sum()), "output_path": str(output), "sha256": sha256(output),
                })
    result = pd.DataFrame(outcomes)
    expected = 2 * 2 * len(computations)
    if len(result) != expected or result["output_path"].duplicated().any():
        raise AssertionError(f"Expected {expected} unique event exports, observed {len(result)}")
    write_tsv(root / "reports/event_export_manifest.tsv", result)
    summary = {"event_tables": len(result), "source_subject_runs": 2 * len(computations), "unique_paths": result["output_path"].nunique(), "rows": int(result["rows"].sum()), "finite_scores": int(result["finite_scores"].sum()), "missing_scores": int(result["missing_scores"].sum())}
    write_json(root / "reports/event_export_summary.json", summary)
    return summary


def classify_missing(row: pd.Series) -> tuple[str, bool]:
    kind = str(row.get("token_kind", ""))
    if kind.startswith("nonlexical_"):
        return "no_lexical_event_" + kind.removeprefix("nonlexical_"), False
    if str(row.get("source_text_missing", "")).strip().lower() in {"true", "1"} or kind == "missing_text":
        return "unresolved_missing_label", True
    return "genuine_lexical_missing", True


def read_lm_events(path: Path, metric: str, *, expected_dyad: str, expected_subject: str) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    table = pd.read_csv(path, sep="\t", keep_default_na=False)
    if set(table["dyad_id"].astype(str)) != {expected_dyad}:
        raise ValueError(f"Dyad identity mismatch: {path}")
    if set(table["speaker"].astype(str)) != {subject_speaker(expected_subject)}:
        raise ValueError(f"Speaker identity mismatch: {path}")
    onsets = pd.to_numeric(table["onset"], errors="coerce").to_numpy(float)
    indices = np.rint(np.where(np.isfinite(onsets), onsets, 0.0) * SFREQ).astype(int)
    in_bounds = np.isfinite(onsets) & (indices >= 0) & (indices < N_TIMES)
    scalar = pd.to_numeric(table[metric], errors="coerce").to_numpy(float)
    finite = in_bounds & np.isfinite(scalar)
    values = np.zeros(N_TIMES, dtype=np.float32)
    np.add.at(values, indices[finite], scalar[finite].astype(np.float32))
    missing_rows: list[dict[str, Any]] = []
    for position in np.flatnonzero(in_bounds & ~np.isfinite(scalar)):
        row = table.iloc[position]
        classification, masks = classify_missing(row)
        missing_rows.append({
            "event_key": f"source_interval_id:{row['source_interval_id']}", "sample_64": int(indices[position]),
            "onset_seconds": float(onsets[position]), "source_interval_id": str(row["source_interval_id"]),
            "word": str(row["word"]), "normalized_word": str(row["normalized_word"]),
            "classification": classification, "feature": metric, "in_bounds": True, "masks_response": masks,
        })
    details = {
        "path": str(path), "rows": len(table), "finite_scores": int(finite.sum()),
        "missing_scores": int((in_bounds & ~np.isfinite(scalar)).sum()),
        "out_of_bounds": int((~in_bounds).sum()), "speaker": subject_speaker(expected_subject),
        "literal_nan_words": int(table["word"].eq("nan").sum()),
        "actual_missing_text": int(table["source_text_missing"].astype(str).str.lower().isin(["true", "1"]).sum()),
    }
    return values, missing_rows, details


def rebuild_one(config: dict[str, Any], root: Path, row: pd.Series) -> dict[str, Any]:
    # The EEG helpers are only needed in the analysis environment for rebuilding.
    from turntaking.revision.stream_b_features import _deduplicate_event_records
    from turntaking.revision.trf_pilot import (
        MissingLmEvent,
        _deduplicate_missing_lm_events,
        _missing_lm_response_mask,
        _valid_lag_mask,
    )

    run_key = str(row["run_key"]); subject = str(row["subject_id"]); partner = str(row["partner_subject_id"])
    dyad = str(row["dyad_id"]); run = int(row["run"])
    source_npz = Path(str(row["feature_path"])); source_meta = Path(str(row["metadata_path"]))
    output_dir = root / "caches" / subject / f"run-{run}"
    output_npz = output_dir / "features.npz"; output_meta = output_dir / "metadata.json"; missing_path = output_dir / "lm_missing_events.tsv"
    event_files = {metric: event_path(root, partner, run, metric) for metric in LM_COLUMNS}
    signature = hash_json({"version": VERSION, "source_cache": file_record(source_npz), "event_files": {metric: file_record(path) for metric, path in event_files.items()}})
    if output_npz.is_file() and output_meta.is_file() and missing_path.is_file():
        saved = json.loads(output_meta.read_text(encoding="utf-8"))
        if saved.get("signature") == signature:
            return {**saved["readiness_row"], "cache_reused": True}
        raise FileExistsError(f"Refusing to overwrite mismatched cache: {output_dir}")
    with np.load(source_npz, allow_pickle=False) as stored:
        arrays = {name: stored[name].copy() for name in stored.files}
    old_features = arrays["features"].copy(); features = old_features.copy()
    old_available = arrays["column_available"].astype(bool).copy(); available = old_available.copy()
    missing_rows: list[dict[str, Any]] = []; details: dict[str, Any] = {}
    for metric, column in LM_COLUMNS.items():
        values, rows, detail = read_lm_events(event_files[metric], metric, expected_dyad=dyad, expected_subject=partner)
        features[:, column] = values; available[column] = True; missing_rows.extend(rows); details[metric] = detail
    if not available.all():
        raise AssertionError(f"Not all columns available after LM replacement: {run_key}")
    non_lm = [index for index in range(features.shape[1]) if index not in LM_COLUMNS.values()]
    unchanged_exact = np.array_equal(old_features[:, non_lm], features[:, non_lm], equal_nan=True)
    if not unchanged_exact:
        raise AssertionError(f"Non-LM columns changed: {run_key}")
    deduplicated = _deduplicate_event_records(missing_rows)
    missing_table = pd.DataFrame([{**asdict(event), "feature_sources": ";".join(event.feature_sources)} for event in deduplicated])
    if missing_table.empty:
        missing_table = pd.DataFrame(columns=["event_key", "sample_64", "onset_seconds", "source_interval_id", "word", "normalized_word", "classification", "feature_sources", "in_bounds", "masks_response"])
    write_tsv(missing_path, missing_table)
    mask_events = [
        MissingLmEvent(sample_64=int(event.sample_64), source_interval_id=event.source_interval_id, word=event.word, normalized_word=event.normalized_word, classification=event.classification, feature=";".join(event.feature_sources))
        for event in deduplicated if event.in_bounds and event.masks_response and event.sample_64 is not None
    ]
    mask_events = _deduplicate_missing_lm_events(mask_events)
    missing_mask = _missing_lm_response_mask(mask_events, LAGS, N_TIMES)
    base = arrays["base_feature_valid_mask"].astype(bool)
    lag_valid = _valid_lag_mask(base, LAGS, missing_mask)
    support = np.zeros(N_TIMES, dtype=bool)
    for lag in LAGS:
        support[np.flatnonzero(lag_valid) - lag] = True
    arrays.update({"features": features.astype(np.float32), "column_available": available, "base_feature_valid_mask": base, "lag_expanded_missing_lm_mask": missing_mask, "lag_valid_mask": lag_valid, "feature_support_mask": support, "lag_samples": LAGS})
    if not np.array_equal(arrays["time_seconds"], np.arange(N_TIMES) / SFREQ):
        raise AssertionError(f"64-Hz time clock changed: {run_key}")
    if not np.isfinite(features[base]).all():
        raise AssertionError(f"Nonfinite feature values on base-valid samples: {run_key}")
    write_npz(output_npz, arrays)
    readiness_row = {
        "run_key": run_key, "subject_id": subject, "partner_subject_id": partner, "dyad_id": dyad, "run": run,
        "status": "complete", "feature_complete": True, "feature_path": str(output_npz), "metadata_path": str(output_meta),
        "missing_event_path": str(missing_path), "unavailable_inputs": "", "unavailable_columns": "",
        "missing_lm_events": len(deduplicated), "genuine_lexical_missing_events": sum(event.classification == "genuine_lexical_missing" for event in deduplicated),
        "unresolved_missing_events": sum(event.classification == "unresolved_missing_label" for event in deduplicated),
        "masking_lm_events": len(mask_events), "lag_expanded_missing_samples": int(missing_mask.sum()),
        "base_feature_valid_samples": int(base.sum()), "lag_valid_samples": int(lag_valid.sum()),
        "cache_reused": False, "emg_qc_status": "not_assessed_by_stream_b_lm_regeneration", "trf_launch_ready": False,
        "trf_launch_readiness": "requires Stream A target preprocessing, EMG-QC approval, and a consistent refit using this feature version", "error": "",
    }
    metadata = {
        "signature": signature, "created_at": datetime.now(UTC).isoformat(), "version": VERSION,
        "source_cache": file_record(source_npz), "source_metadata": file_record(source_meta),
        "lm_event_files": {metric: file_record(path) for metric, path in event_files.items()}, "event_details": details,
        "validation": {"feature_shape": list(features.shape), "time_exact": True, "non_lm_columns_exact": unchanged_exact, "non_lm_column_count": len(non_lm), "base_feature_valid_mask_exact": True, "all_columns_available": True, "finite_on_base_valid": True},
        "lm_missing_policy": config["rendering"], "readiness_row": readiness_row,
    }
    write_json(output_meta, metadata)
    return readiness_row


def rebuild_caches(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path); root = Path(config["paths"]["output_root"])
    readiness, _ = dependency_rows(config)
    rows: list[dict[str, Any]] = []
    for _, row in readiness.sort_values(["subject_id", "run"]).iterrows():
        rows.append(rebuild_one(config, root, row))
    result = pd.DataFrame(rows).sort_values(["subject_id", "run"]).reset_index(drop=True)
    if len(result) != 251 or not result["feature_complete"].astype(bool).all():
        raise AssertionError("Expected 251 complete rebuilt caches")
    write_tsv(root / "cohort_readiness.tsv", result)
    coverage_columns = ["run_key", "subject_id", "partner_subject_id", "dyad_id", "run", "status", "feature_complete", "base_feature_valid_samples", "lag_valid_samples", "missing_lm_events", "genuine_lexical_missing_events", "unresolved_missing_events", "masking_lm_events", "lag_expanded_missing_samples", "emg_qc_status", "trf_launch_ready", "trf_launch_readiness"]
    write_tsv(root / "per_run_coverage.tsv", result[coverage_columns])
    all_missing = []
    for row in result.itertuples(index=False):
        table = pd.read_csv(row.missing_event_path, sep="\t", keep_default_na=False)
        if len(table):
            table.insert(0, "run_key", row.run_key); table.insert(1, "subject_id", row.subject_id); table.insert(2, "partner_subject_id", row.partner_subject_id)
            all_missing.append(table)
    combined = pd.concat(all_missing, ignore_index=True) if all_missing else pd.DataFrame()
    write_tsv(root / "lm_missing_events.tsv", combined)
    lexical = combined.loc[combined["classification"].isin(["genuine_lexical_missing", "unresolved_missing_label"])].copy() if len(combined) else combined
    write_tsv(root / "missing_lexical_events.tsv", lexical)
    source = pd.read_csv(config["paths"]["input_readiness"], sep="\t", keep_default_na=False)
    old_lexical = 88
    summary = {
        "rows": len(result), "complete": int(result["feature_complete"].astype(bool).sum()), "partial": 0, "blocked": 0,
        "genuine_lexical_missing_events_participant_views": int(result["genuine_lexical_missing_events"].sum()),
        "unresolved_missing_events_participant_views": int(result["unresolved_missing_events"].sum()),
        "masking_lm_events_participant_views": int(result["masking_lm_events"].sum()),
        "historical_documented_lexical_missing_events": old_lexical,
        "change_explanation": "The historical 88 count belonged to archived exports and included effects of their preprocessing/scoring path. This version re-scores every run with an explicit run prefix and preserves literal nan/y' semantics; its count is recomputed, not forced.",
        "source_readiness_rows": len(source), "sub_015_run_3_present": bool(any((subject, int(run)) == tuple(site_selection("excluded_incomplete_run")) for subject, run in zip(result["subject_id"], result["run"]))),
        "emg_qc_separate": True, "trf_launch_ready": 0,
    }
    write_json(root / "readiness_summary.json", summary)
    return summary


def compare_old_new(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path); root = Path(config["paths"]["output_root"])
    _, computations = dependency_rows(config)
    rows: list[dict[str, Any]] = []
    for computation in computations.itertuples(index=False):
        for subject in dyad_subjects(str(computation.dyad_id)):
            for metric in LM_COLUMNS:
                new_path = event_path(root, subject, int(computation.run), metric)
                old_path = historical_event_path(config, subject, int(computation.run), metric)
                if not old_path.is_file():
                    rows.append({"dyad_id": computation.dyad_id, "subject": subject, "run": int(computation.run), "metric": metric, "historical_available": False})
                    continue
                old = pd.read_csv(old_path, sep="\t", keep_default_na=False)
                new = pd.read_csv(new_path, sep="\t", keep_default_na=False)
                keys = ["speaker", "onset", "duration"]
                for frame in (old, new):
                    frame["onset"] = pd.to_numeric(frame["onset"], errors="coerce").round(6)
                    frame["duration"] = pd.to_numeric(frame["duration"], errors="coerce").round(6)
                    frame["duplicate_index"] = frame.groupby(keys, sort=False).cumcount()
                joined = old.merge(new, on=keys + ["duplicate_index"], how="outer", suffixes=("_old", "_new"), indicator=True)
                left = pd.to_numeric(joined.loc[joined["_merge"].eq("both"), f"{metric}_old"], errors="coerce")
                right = pd.to_numeric(joined.loc[joined["_merge"].eq("both"), f"{metric}_new"], errors="coerce")
                finite = left.notna() & right.notna()
                delta = right[finite].to_numpy(float) - left[finite].to_numpy(float)
                rows.append({
                    "dyad_id": computation.dyad_id, "subject": subject, "run": int(computation.run), "metric": metric,
                    "historical_available": True, "old_rows": len(old), "new_rows": len(new),
                    "matched_events": int(joined["_merge"].eq("both").sum()), "historical_only_events": int(joined["_merge"].eq("left_only").sum()),
                    "new_only_events": int(joined["_merge"].eq("right_only").sum()), "finite_matched_pairs": int(finite.sum()),
                    "mean_new_minus_old_nats": float(delta.mean()) if len(delta) else np.nan,
                    "median_new_minus_old_nats": float(np.median(delta)) if len(delta) else np.nan,
                    "mean_absolute_difference_nats": float(np.abs(delta).mean()) if len(delta) else np.nan,
                    "rmse_nats": float(np.sqrt(np.mean(delta ** 2))) if len(delta) else np.nan,
                    "maximum_absolute_difference_nats": float(np.abs(delta).max(initial=0.0)),
                    "pearson_r": float(np.corrcoef(left[finite], right[finite])[0, 1]) if int(finite.sum()) > 1 else np.nan,
                })
    frame = pd.DataFrame(rows)
    write_tsv(root / "reports/old_new_lm_comparisons.tsv", frame)
    available = frame.loc[frame["historical_available"].astype(bool)]
    summary = {
        "purpose": "descriptive comparison only; no parameters were tuned to historical values",
        "tables_compared": len(available), "tables_without_historical_export": int((~frame["historical_available"].astype(bool)).sum()),
        "metrics": {
            metric: {
                "tables": len(group), "finite_matched_pairs": int(group["finite_matched_pairs"].sum()),
                "weighted_mean_absolute_difference_nats": float(np.average(group["mean_absolute_difference_nats"], weights=group["finite_matched_pairs"])) if group["finite_matched_pairs"].sum() else None,
                "maximum_absolute_difference_nats": float(group["maximum_absolute_difference_nats"].max()),
                "median_table_pearson_r": float(group["pearson_r"].median()),
            } for metric, group in available.groupby("metric")
        },
    }
    write_json(root / "reports/old_new_lm_comparison_summary.json", summary)
    return summary


def directory_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def finalize(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path); root = Path(config["paths"]["output_root"])
    readiness = json.loads((root / "readiness_summary.json").read_text(encoding="utf-8"))
    scoring = json.loads((root / "reports/scoring_summary.json").read_text(encoding="utf-8"))
    if config.get("verification", {}).get("defer_reference_comparison"):
        comparison = {"status": "deferred_until_source_build_completes"}
    else:
        comparison = json.loads((root / "reports/old_new_lm_comparison_summary.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(root / "specification/source_computation_manifest.tsv", sep="\t", keep_default_na=False)
    outcome = pd.read_csv(root / "reports/scoring_outcomes.tsv", sep="\t", keep_default_na=False)
    completed = {(str(row.dyad_id), int(row.run)): row for row in outcome.itertuples(index=False)}
    manifest["status"] = ["complete" if (str(row.dyad_id), int(row.run)) in completed else "not_complete" for row in manifest.itertuples(index=False)]
    manifest["score_path"] = [str(root / "lm/scored_runs" / str(row.dyad_id) / f"run-{int(row.run)}") if status == "complete" else "" for row, status in zip(manifest.itertuples(index=False), manifest["status"], strict=True)]
    manifest["elapsed_seconds"] = [float(getattr(completed.get((str(row.dyad_id), int(row.run))), "elapsed_seconds", np.nan)) for row in manifest.itertuples(index=False)]
    write_tsv(root / "source_computation_manifest.tsv", manifest)
    storage = {
        "total_bytes": directory_bytes(root),
        "lm_scored_runs_bytes": directory_bytes(root / "lm/scored_runs"),
        "lm_event_exports_bytes": directory_bytes(root / "lm/events"),
        "rebuilt_caches_bytes": directory_bytes(root / "caches"),
        "measured_at": datetime.now(UTC).isoformat(),
    }
    write_json(root / "provenance/storage.json", storage)
    text = f"""# Stream B Claire-Mistral regeneration v1 — integration note

This is the canonical internally consistent Stream-B feature version for the unchanged 251-run Section 1 cohort.

- Readiness manifest: `{root / 'cohort_readiness.tsv'}`
- Per-run coverage: `{root / 'per_run_coverage.tsv'}`
- Source-computation manifest: `{root / 'source_computation_manifest.tsv'}`
- Rebuilt feature caches: `{root / 'caches'}`
- Versioned LM events: `{root / 'lm/events'}`
- Frozen specification: `{root / 'specification/frozen_specification.json'}`

Feature completeness is {readiness['complete']}/251. EMG-QC approval and TRF-launch readiness remain separate and are not granted here. All downstream TRFs that used historical Claire-Mistral values require a complete, consistent refit using this manifest; do not mix these caches with the frozen historical-feature Stream-A batch.

The frozen recording selection excludes the diagnostic-only dyad and the incomplete run. Historical exports and caches were not overwritten.
"""
    (root / "INTEGRATION_NOTE.md").write_text(text, encoding="utf-8")
    delivery = {
        "version": VERSION, "completed_at": datetime.now(UTC).isoformat(),
        "source_computations": scoring, "readiness": readiness, "old_new_comparison": comparison,
        "storage": storage, "canonical_readiness": str(root / "cohort_readiness.tsv"),
        "canonical_cache_root": str(root / "caches"), "trfs_fitted": False, "eeg_statistics_run": False,
    }
    write_json(root / "DELIVERY.json", delivery)
    return delivery


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("command", choices=["freeze", "check", "score", "export", "rebuild", "compare", "finalize"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    functions = {
        "freeze": freeze, "check": production_checks, "score": score_all,
        "export": export_events, "rebuild": rebuild_caches,
        "compare": compare_old_new, "finalize": finalize,
    }
    result = functions[args.command](args.config)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
