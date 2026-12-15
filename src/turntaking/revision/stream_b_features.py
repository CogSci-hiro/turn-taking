"""Cohort-wide, feature-only preparation for revision Stream B.

This module deliberately does not load EEG response samples, fit a TRF, or run
statistics.  It materialises the corrected pilot's unstandardised predictors
on an independent 64-Hz run clock, with component caches and explicit
availability/missingness records.
"""

from __future__ import annotations
from tempfile import gettempdir

from turntaking.release.contract import site_selection

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

# Workers are processes because cochleogram construction is memory-intensive.
# Fix numerical-library thread counts before importing NumPy/SciPy so process
# concurrency cannot multiply BLAS thread pools.
for _variable in (
    "BLIS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_variable] = "1"
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_CACHE_DIR", f"{gettempdir()}/turn-taking-revision-numba")

import mne
import numpy as np
import pandas as pd
import yaml
from scipy.signal import butter, filtfilt, hilbert, iirnotch, resample_poly, sosfiltfilt

from turntaking.revision.acoustics import (
    _centres_hz,
    _erb_bandwidth_hz,
    compute_envelope_derivative,
    extract_oganian_envelope,
    read_mono_audio,
)
from turntaking.revision.trf_pilot import (
    DOCUMENTED_NONLEXICAL_LM_MARKERS,
    LM_MISSING_MASK_POLICY,
    MissingLmEvent,
    _classify_missing_lm_event,
    _deduplicate_missing_lm_events,
    _missing_lm_response_mask,
    _optional_label,
    _predictor_names,
    _resample_exact,
    _sos_default_padlen,
    _valid_lag_mask,
)


STREAM_VERSION = "stream_b_features_v1"
EXPECTED_RUN_COUNT = 251
EXPECTED_FEATURE_COUNT = 39
EVENT_KINDS = ("phoneme", "syllable", "surprisal", "entropy")
LM_KINDS = ("surprisal", "entropy")


@dataclass(frozen=True)
class CohortRun:
    subject_id: str
    partner_subject_id: str
    dyad_id: str
    run: int
    run_key: str
    raw_edf: Path
    channels_tsv: Path
    filtered_fif: Path
    partner_audio: Path
    phoneme_tsv: Path
    syllable_tsv: Path
    surprisal_tsv: Path
    entropy_tsv: Path


@dataclass(frozen=True)
class MissingEventRecord:
    event_key: str
    sample_64: int | None
    onset_seconds: float | None
    source_interval_id: str | None
    word: str | None
    normalized_word: str | None
    classification: str
    feature_sources: tuple[str, ...]
    in_bounds: bool
    masks_response: bool


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return value


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def _hash_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_identity(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False, "sha256": None, "size_bytes": None}
    stat = path.stat()
    return {
        "path": str(path),
        "exists": True,
        "sha256": _sha256_file(path),
        "size_bytes": stat.st_size,
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows, columns=columns).to_csv(temporary, sep="\t", index=False, na_rep="n/a")
    temporary.replace(path)


def _code_identity() -> dict[str, str]:
    here = Path(__file__)
    return {
        "stream_b_features.py": _sha256_file(here),
        "acoustics.py": _sha256_file(here.with_name("acoustics.py")),
        "trf_pilot.py": _sha256_file(here.with_name("trf_pilot.py")),
    }


def _cache_matches(npz_path: Path, meta_path: Path, signature: str) -> bool:
    if not npz_path.is_file() or not meta_path.is_file():
        return False
    try:
        value = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return False
    return value.get("signature") == signature


def _validate_config(config: dict[str, Any]) -> None:
    settings = config["stream_b"]
    if settings.get("version") != STREAM_VERSION:
        raise ValueError(f"stream_b.version must be {STREAM_VERSION!r}")
    if float(settings["target_sfreq_hz"]) != 64.0:
        raise ValueError("The Stream B feature clock is fixed at 64 Hz")
    if float(settings["conversation_duration_s"]) != 240.0:
        raise ValueError("The corrected feature contract requires 240-second runs")
    if list(settings["lags_samples"]) != [0, 51]:
        raise ValueError("The saved lag-expanded mask must use samples 0--51")
    policy = settings.get("lm_missing_policy")
    if not isinstance(policy, dict) or policy.get("version") != LM_MISSING_MASK_POLICY:
        raise ValueError("The corrected event_lag_support_v2 LM policy is required")
    if policy.get("documented_nonlexical_markers") != DOCUMENTED_NONLEXICAL_LM_MARKERS:
        raise ValueError("The documented #/@/* nonlexical marker mapping is required")


def _cohort_runs(config: dict[str, Any]) -> list[CohortRun]:
    paths = config["paths"]
    manifest = pd.read_csv(Path(paths["manifest"]), dtype=str)
    required = {
        "subject_id",
        "partner_subject_id",
        "dyad_id",
        "run",
        "run_key",
        "legacy_cohort_status",
        "raw_eeg_path",
        "channels_tsv_path",
        "filtered_path",
    }
    absent = sorted(required.difference(manifest.columns))
    if absent:
        raise ValueError(f"Section 1 manifest is missing columns: {absent}")
    included = manifest.loc[manifest["legacy_cohort_status"].eq("included")].copy()
    if len(included) != EXPECTED_RUN_COUNT:
        raise AssertionError(f"Expected the fixed 251-run cohort, found {len(included)}")
    excluded_subject, excluded_run = site_selection("excluded_incomplete_run")
    if ((included["subject_id"] == excluded_subject) & (included["run"] == str(excluded_run))).any():
        raise AssertionError("The frozen incomplete run must remain excluded")
    if included["run_key"].duplicated().any():
        raise ValueError("The Section 1 manifest contains duplicate included run keys")

    bids = Path(paths["bids_root"])
    linguistic = Path(paths["linguistic_root"])
    output: list[CohortRun] = []
    for row in included.itertuples(index=False):
        run = int(row.run)
        partner = str(row.partner_subject_id)
        output.append(
            CohortRun(
                subject_id=str(row.subject_id),
                partner_subject_id=partner,
                dyad_id=str(row.dyad_id),
                run=run,
                run_key=str(row.run_key),
                raw_edf=Path(str(row.raw_eeg_path)),
                channels_tsv=Path(str(row.channels_tsv_path)),
                filtered_fif=Path(str(row.filtered_path)),
                partner_audio=bids / partner / "audio" / f"{partner}_task-conversation_run-{run}.wav",
                phoneme_tsv=linguistic / "phonemes" / f"{partner}_task-conversation_run-{run}_desc-self_phonemes_features.tsv",
                syllable_tsv=linguistic / "syllables" / f"{partner}_task-conversation_run-{run}_desc-self_syllables_features.tsv",
                surprisal_tsv=linguistic / "surprisal" / f"{partner}_ses-01_task-conversation_run-{run}_desc-lmSurprisal_features.tsv",
                entropy_tsv=linguistic / "entropy" / f"{partner}_ses-01_task-conversation_run-{run}_desc-lmShannonEntropy_features.tsv",
            )
        )
    return sorted(output, key=lambda item: (item.subject_id, item.run))


def _cochleogram_memory_bounded(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    target_sfreq: float,
    n_bands: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bandwise equivalent of the verified clinical efficient cochleogram.

    The pilot allocates all native-rate bands before resampling.  Applying the
    same linear resampler independently per band gives the same float32 result
    while reducing peak memory enough to prepare the cohort conservatively.
    """
    x = np.asarray(waveform, dtype=float).reshape(-1)
    fs = float(sample_rate)
    centres = _centres_hz(n_bands)
    bandwidth = _erb_bandwidth_hz(centres)
    low = np.maximum(1.0, centres - 0.5 * bandwidth)
    high = np.minimum(centres + 0.5 * bandwidth, 0.999 * fs / 2.0)
    synapse = butter(2, 30.0, btype="low", fs=fs, output="sos")
    required_n = int(round((x.size / fs) * float(target_sfreq)))
    output = np.zeros((required_n, centres.size), dtype=np.float32)
    from fractions import Fraction

    ratio = Fraction(float(target_sfreq) / fs).limit_denominator(10_000)
    for index, (lo, hi) in enumerate(zip(low, high, strict=True)):
        if not 0.0 < lo < hi < fs / 2.0:
            continue
        band = sosfiltfilt(butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos"), x)
        envelope = np.maximum(sosfiltfilt(synapse, np.abs(hilbert(band))), 0.0)
        resampled = resample_poly(envelope, ratio.numerator, ratio.denominator)
        output[: min(required_n, resampled.size), index] = resampled[:required_n].astype(np.float32)
    return output, centres.astype(np.float64)


def _event_paths(run: CohortRun) -> dict[str, Path]:
    return {
        "phoneme": run.phoneme_tsv,
        "syllable": run.syllable_tsv,
        "surprisal": run.surprisal_tsv,
        "entropy": run.entropy_tsv,
    }


def _event_key(
    source_interval_id: str | None,
    sample_64: int | None,
    word: str | None,
    normalized_word: str | None,
) -> str:
    if source_interval_id is not None:
        return f"source_interval_id:{source_interval_id}"
    return "fallback:" + json.dumps([sample_64, word, normalized_word], separators=(",", ":"))


def _read_event_file(
    path: Path,
    kind: str,
    *,
    target_sfreq: float,
    n_times: int,
    expected_subject: str,
    expected_dyad: str,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    table = pd.read_csv(path, sep="\t", na_values=["n/a", "NA", "nan"])
    onset_column = "onset_seconds" if kind in {"phoneme", "syllable"} else "onset"
    if onset_column not in table:
        raise ValueError(f"{path} lacks required {onset_column!r}")
    onsets = pd.to_numeric(table[onset_column], errors="coerce").to_numpy(float)
    finite_onset = np.isfinite(onsets)
    safe_onsets = np.where(finite_onset, onsets, 0.0)
    indices = np.rint(safe_onsets * target_sfreq).astype(np.int64)
    in_bounds = finite_onset & (indices >= 0) & (indices < n_times)
    values = np.zeros(n_times, dtype=np.float32)
    missing_rows: list[dict[str, Any]] = []

    if kind in {"phoneme", "syllable"}:
        np.add.at(values, indices[in_bounds], 1.0)
        value_valid = in_bounds
        if "source_subject" in table:
            observed_subjects = set(table["source_subject"].dropna().astype(str))
            if observed_subjects != {expected_subject}:
                raise ValueError(f"Partner source mapping failed for {path}: {observed_subjects}")
        if "source_role" in table:
            observed_roles = set(table["source_role"].dropna().astype(str))
            if observed_roles != {"self"}:
                raise ValueError(f"Expected self-source linguistic sidecar for {path}: {observed_roles}")
        scalar_missing = np.zeros(table.shape[0], dtype=bool)
        classifications: dict[str, int] = {}
    else:
        column = "surprisal" if kind == "surprisal" else "entropy"
        if column not in table:
            raise ValueError(f"{path} lacks required {column!r}")
        scalar = pd.to_numeric(table[column], errors="coerce").to_numpy(float)
        scalar_missing = finite_onset & ~np.isfinite(scalar)
        value_valid = in_bounds & np.isfinite(scalar)
        np.add.at(values, indices[value_valid], scalar[value_valid].astype(np.float32))
        classifications = {}
        for row_index in np.flatnonzero(scalar_missing):
            row = table.iloc[row_index]
            word = _optional_label(row.get("word"))
            normalized = _optional_label(row.get("normalized_word"))
            source_id = _optional_label(row.get("source_interval_id"))
            classification = _classify_missing_lm_event(word, normalized)
            classifications[classification] = classifications.get(classification, 0) + 1
            sample = int(indices[row_index]) if finite_onset[row_index] else None
            missing_rows.append(
                {
                    "event_key": _event_key(source_id, sample, word, normalized),
                    "sample_64": sample,
                    "onset_seconds": float(onsets[row_index]) if finite_onset[row_index] else None,
                    "source_interval_id": source_id,
                    "word": word,
                    "normalized_word": normalized,
                    "classification": classification,
                    "feature": kind,
                    "in_bounds": bool(in_bounds[row_index]),
                    "masks_response": classification in {"genuine_lexical_missing", "unresolved_missing_label"},
                }
            )

    speaker_values = sorted(table.get("speaker", pd.Series(dtype=str)).dropna().astype(str).unique().tolist())
    dyads = sorted(table.get("dyad_id", pd.Series(dtype=str)).dropna().astype(str).unique().tolist())
    if dyads and dyads != [expected_dyad]:
        raise ValueError(f"Dyad mapping failed for {path}: {dyads} versus {expected_dyad}")
    details = {
        "path": str(path),
        "kind": kind,
        "rows": int(table.shape[0]),
        "onset_column": onset_column,
        "finite_onsets": int(finite_onset.sum()),
        "in_bounds_onsets": int(in_bounds.sum()),
        "finite_value_rows": int(value_valid.sum()),
        "missing_value_rows": int(scalar_missing.sum()),
        "missing_value_rows_in_bounds": int((scalar_missing & in_bounds).sum()),
        "missing_value_classifications": classifications,
        "speaker_values": speaker_values,
        "dyad_values": dyads,
        "rasterisation": "DUET convention: np.rint(run-relative onset seconds * 64); coincident values summed with np.add.at",
    }
    return values, missing_rows, details


def _deduplicate_event_records(rows: Iterable[dict[str, Any]]) -> list[MissingEventRecord]:
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row["event_key"])
        prior = unique.get(key)
        if prior is None:
            unique[key] = {**row, "features": {str(row["feature"])}}
            continue
        for field in ("sample_64", "source_interval_id", "word", "normalized_word", "classification", "in_bounds", "masks_response"):
            if prior[field] != row[field]:
                raise ValueError(f"Inconsistent duplicate LM event {key!r} for field {field!r}")
        prior["features"].add(str(row["feature"]))
    return [
        MissingEventRecord(
            event_key=key,
            sample_64=row["sample_64"],
            onset_seconds=row["onset_seconds"],
            source_interval_id=row["source_interval_id"],
            word=row["word"],
            normalized_word=row["normalized_word"],
            classification=row["classification"],
            feature_sources=tuple(sorted(row["features"])),
            in_bounds=bool(row["in_bounds"]),
            masks_response=bool(row["masks_response"]),
        )
        for key, row in unique.items()
    ]


def _source_component(
    run: CohortRun,
    config: dict[str, Any],
    output_root: Path,
    code: dict[str, str],
) -> tuple[Path, dict[str, Any], bool]:
    settings = config["stream_b"]
    inputs = {"partner_audio": _file_identity(run.partner_audio)}
    inputs.update({kind: _file_identity(path) for kind, path in _event_paths(run).items()})
    signature_payload = {
        "component": "partner_source",
        "inputs": inputs,
        "settings": settings,
        "code": code,
        "source_subject": run.partner_subject_id,
        "run": run.run,
        "dyad_id": run.dyad_id,
    }
    signature = _hash_json(signature_payload)
    base = output_root / "cache" / "source" / run.partner_subject_id / f"run-{run.run}"
    npz_path = base.with_suffix(".npz")
    meta_path = base.with_suffix(".json")
    missing_path = base.with_name(base.name + "_missing_lm_events.tsv")
    if _cache_matches(npz_path, meta_path, signature) and missing_path.is_file():
        return npz_path, json.loads(meta_path.read_text(encoding="utf-8")), True
    if not run.partner_audio.is_file():
        raise FileNotFoundError(f"Partner audio unavailable: {run.partner_audio}")

    target_sfreq = float(settings["target_sfreq_hz"])
    n_times = int(round(float(settings["conversation_duration_s"]) * target_sfreq))
    waveform, audio_sfreq = read_mono_audio(run.partner_audio)
    duration = waveform.size / audio_sfreq
    if abs(duration - float(settings["conversation_duration_s"])) > 1.0 / target_sfreq:
        raise ValueError(f"Partner audio is not a 240 s conversation-clock recording: {run.partner_audio} ({duration:.9f}s)")
    envelope_time, envelope_100 = extract_oganian_envelope(waveform, audio_sfreq)
    envelope = _resample_exact(envelope_100, 100.0, target_sfreq, axis=0)
    envelope_available = np.zeros(n_times, dtype=bool)
    envelope_available[: min(n_times, envelope.size)] = True
    envelope = _resample_exact(envelope, target_sfreq, target_sfreq, axis=0, length=n_times).astype(np.float32)
    derivative = compute_envelope_derivative(envelope)
    cochleogram, centres = _cochleogram_memory_bounded(
        waveform,
        audio_sfreq,
        target_sfreq=target_sfreq,
        n_bands=int(settings["acoustic"]["cochleogram_bands"]),
    )
    if cochleogram.shape != (n_times, 32):
        raise ValueError(f"Expected 64 Hz x 32 cochleogram, got {cochleogram.shape}")

    event_values: dict[str, np.ndarray] = {}
    event_details: dict[str, Any] = {}
    missing_rows: list[dict[str, Any]] = []
    event_available: dict[str, bool] = {}
    for kind, path in _event_paths(run).items():
        event_available[kind] = path.is_file()
        if not path.is_file():
            event_values[kind] = np.full(n_times, np.nan, dtype=np.float32)
            event_details[kind] = {
                "path": str(path),
                "kind": kind,
                "available": False,
                "reason": "input_file_unavailable",
            }
            continue
        values, rows, details = _read_event_file(
            path,
            kind,
            target_sfreq=target_sfreq,
            n_times=n_times,
            expected_subject=run.partner_subject_id,
            expected_dyad=run.dyad_id,
        )
        event_values[kind] = values
        missing_rows.extend(rows)
        event_details[kind] = {**details, "available": True}

    deduplicated = _deduplicate_event_records(missing_rows)
    source_names = list(_predictor_names(centres)[:-1])
    source_features = np.column_stack(
        (
            envelope,
            derivative,
            cochleogram,
            event_values["phoneme"],
            event_values["syllable"],
            event_values["surprisal"],
            event_values["entropy"],
        )
    ).astype(np.float32)
    column_available = np.ones(source_features.shape[1], dtype=bool)
    for kind, index in {"phoneme": 34, "syllable": 35, "surprisal": 36, "entropy": 37}.items():
        column_available[index] = event_available[kind]
    if source_features.shape != (n_times, 38):
        raise AssertionError(f"Expected 38 partner-source columns, got {source_features.shape}")

    missing_columns = [name for name, available in zip(source_names, column_available, strict=True) if not available]
    meta = {
        "signature": signature,
        "created_at": datetime.now(UTC).isoformat(),
        "component": "partner_source",
        "source_subject_id": run.partner_subject_id,
        "dyad_id": run.dyad_id,
        "run": run.run,
        "inputs": inputs,
        "settings": settings,
        "source_code_sha256": code,
        "source_implementations": config["provenance"],
        "column_names": source_names,
        "column_units": [
            "audio_amplitude",
            "audio_amplitude_difference_per_64hz_sample",
            *(["cochlear_envelope_amplitude"] * 32),
            "onset_count",
            "onset_count",
            "surprisal_weight",
            "entropy_weight",
        ],
        "column_available": column_available.tolist(),
        "missing_columns": missing_columns,
        "roles": {"source_subject_id": run.partner_subject_id, "role_for_target": "partner"},
        "timing": {
            "clock": "continuous run-relative conversation clock",
            "target_sfreq_hz": target_sfreq,
            "n_times": n_times,
            "duration_s": duration,
            "audio_was_not_stretched": True,
            "derivative": "positive half-wave first difference of the 64-Hz Oganian envelope; no historical stretching",
        },
        "acoustic": {
            "audio_sample_rate_hz": audio_sfreq,
            "oganian_input_frames": int(envelope_time.size),
            "oganian_last_time_s": float(envelope_time[-1]),
            "oganian_available_samples": int(envelope_available.sum()),
            "cochleogram_centres_hz": centres.tolist(),
            "cochleogram_execution": "memory-bounded bandwise equivalent of verified clinical efficient implementation",
        },
        "linguistic": {
            "files_available": event_available,
            "details": event_details,
            "lm_policy": settings["lm_missing_policy"],
            "deduplicated_missing_event_count": len(deduplicated),
            "deduplicated_masking_event_count": sum(event.in_bounds and event.masks_response for event in deduplicated),
        },
    }
    _write_npz(
        npz_path,
        time_seconds=np.arange(n_times, dtype=np.float64) / target_sfreq,
        features=source_features,
        column_names=np.asarray(source_names),
        column_available=column_available,
        envelope_sample_available=envelope_available,
    )
    missing_records = []
    for event in deduplicated:
        row = asdict(event)
        row["feature_sources"] = ";".join(event.feature_sources)
        missing_records.append(row)
    _write_tsv(
        missing_path,
        missing_records,
        [
            "event_key",
            "sample_64",
            "onset_seconds",
            "source_interval_id",
            "word",
            "normalized_word",
            "classification",
            "feature_sources",
            "in_bounds",
            "masks_response",
        ],
    )
    _write_json(meta_path, meta)
    return npz_path, meta, False


def _self_emg_component(
    run: CohortRun,
    config: dict[str, Any],
    output_root: Path,
    code: dict[str, str],
) -> tuple[Path, dict[str, Any], bool]:
    settings = config["stream_b"]
    inputs = {
        "raw_edf": _file_identity(run.raw_edf),
        "channels_tsv": _file_identity(run.channels_tsv),
        "filtered_fif": _file_identity(run.filtered_fif),
    }
    signature = _hash_json(
        {
            "component": "self_emg",
            "inputs": inputs,
            "settings": settings,
            "code": code,
            "subject": run.subject_id,
            "run": run.run,
        }
    )
    base = output_root / "cache" / "self_emg" / run.subject_id / f"run-{run.run}"
    npz_path = base.with_suffix(".npz")
    meta_path = base.with_suffix(".json")
    if _cache_matches(npz_path, meta_path, signature):
        return npz_path, json.loads(meta_path.read_text(encoding="utf-8")), True
    absent = [name for name, value in inputs.items() if not value["exists"]]
    if absent:
        raise FileNotFoundError(f"Self-EMG timing inputs unavailable ({', '.join(absent)}) for {run.run_key}")

    target_sfreq = float(settings["target_sfreq_hz"])
    n_target = int(round(float(settings["conversation_duration_s"]) * target_sfreq))
    emg_settings = settings["emg"]
    mne.set_log_level("ERROR")
    filtered = mne.io.read_raw_fif(run.filtered_fif, preload=False, verbose="ERROR")
    filtered_sfreq = float(filtered.info["sfreq"])
    if not np.isclose(filtered_sfreq, float(settings["filtered_sfreq_hz"])):
        raise ValueError(f"Unexpected filtered sampling rate for {run.run_key}: {filtered_sfreq}")
    filtered_first_samp = int(filtered.first_samp)
    filtered.close()

    raw = mne.io.read_raw_edf(run.raw_edf, preload=False, verbose="ERROR")
    events = mne.find_events(raw, shortest_event=1, verbose="ERROR")
    trigger_rows = events[events[:, 2] == int(settings["conversation_trigger_code"])]
    if trigger_rows.shape[0] != 1:
        raise ValueError(f"Expected one conversation trigger in {run.raw_edf}, got {trigger_rows.tolist()}")
    event_sample = int(trigger_rows[0, 0])
    native_sfreq = float(raw.info["sfreq"])
    expected_start = int(round(filtered_first_samp * native_sfreq / filtered_sfreq))
    rounding_offset = event_sample - expected_start
    maximum_offset = int(np.ceil(native_sfreq / filtered_sfreq / 2.0))
    if abs(rounding_offset) > maximum_offset:
        raise ValueError(
            f"Conversation trigger / filtered FIF mismatch for {run.run_key}: "
            f"{event_sample} versus {expected_start} ({rounding_offset} native samples)"
        )
    duration_n = int(round(float(settings["conversation_duration_s"]) * native_sfreq))
    channels = list(emg_settings["channels"])
    if not set(channels).issubset(raw.ch_names):
        raise ValueError(f"Missing EMG channels in {run.raw_edf}: {channels}")
    emg1, emg2 = raw.get_data(picks=channels, start=event_sample, stop=event_sample + duration_n)
    raw.close()
    if emg1.size != duration_n or emg2.size != duration_n:
        raise ValueError(f"Raw EMG lacks a complete conversation window for {run.run_key}")
    values = np.asarray(emg1 - emg2, dtype=np.float64)
    notch_pads: list[int] = []
    for frequency in emg_settings["notch_hz"]:
        b, a = iirnotch(float(frequency), float(emg_settings["notch_q"]), fs=native_sfreq)
        values = filtfilt(b, a, values)
        notch_pads.append(3 * max(len(a), len(b)))
    bandpass = butter(
        int(emg_settings["bandpass_order"]),
        [float(value) for value in emg_settings["bandpass_hz"]],
        btype="bandpass",
        fs=native_sfreq,
        output="sos",
    )
    values = sosfiltfilt(bandpass, values)
    power = np.abs(hilbert(values)) ** 2
    lowpass = butter(
        int(emg_settings["envelope_lowpass_order"]),
        float(emg_settings["envelope_lowpass_hz"]),
        btype="low",
        fs=native_sfreq,
        output="sos",
    )
    envelope = sosfiltfilt(lowpass, power)
    emg = _resample_exact(envelope, native_sfreq, target_sfreq, axis=0, length=n_target).astype(np.float32)
    pad = max([*notch_pads, _sos_default_padlen(bandpass), _sos_default_padlen(lowpass)])
    meta = {
        "signature": signature,
        "created_at": datetime.now(UTC).isoformat(),
        "component": "self_emg",
        "subject_id": run.subject_id,
        "run": run.run,
        "inputs": inputs,
        "settings": settings,
        "source_code_sha256": code,
        "source_implementations": config["provenance"],
        "column_names": ["self_bipolar_emg_power"],
        "column_units": ["V^2 (MNE EDF SI conversion, squared Hilbert amplitude)"],
        "roles": {"subject_id": run.subject_id, "role": "self"},
        "timing": {
            "clock_zero": f"raw EDF event code {settings['conversation_trigger_code']}",
            "native_sfreq_hz": native_sfreq,
            "filtered_sfreq_hz": filtered_sfreq,
            "filtered_first_samp": filtered_first_samp,
            "trigger_sample": event_sample,
            "trigger_rounding_offset_native_samples": rounding_offset,
            "maximum_accepted_rounding_offset_native_samples": maximum_offset,
            "target_sfreq_hz": target_sfreq,
            "n_times": n_target,
        },
        "preprocessing": {
            "bipolar": f"{channels[0]} - {channels[1]}",
            "notch_hz": list(emg_settings["notch_hz"]),
            "notch_q": float(emg_settings["notch_q"]),
            "bandpass_hz": list(emg_settings["bandpass_hz"]),
            "bandpass_order": int(emg_settings["bandpass_order"]),
            "power": "squared scipy Hilbert amplitude",
            "envelope_lowpass_hz": float(emg_settings["envelope_lowpass_hz"]),
            "envelope_lowpass_order": int(emg_settings["envelope_lowpass_order"]),
            "resample": "scipy.signal.resample_poly native -> 64 Hz",
            "zero_phase_default_pad_samples_native": pad,
        },
    }
    _write_npz(
        npz_path,
        time_seconds=np.arange(n_target, dtype=np.float64) / target_sfreq,
        features=emg[:, np.newaxis],
        column_names=np.asarray(["self_bipolar_emg_power"]),
        column_available=np.asarray([True]),
    )
    _write_json(meta_path, meta)
    return npz_path, meta, False


def _combined_run(
    run: CohortRun,
    config: dict[str, Any],
    output_root: Path,
    code: dict[str, str],
) -> dict[str, Any]:
    started = time.perf_counter()
    source_path, source_meta, source_reused = _source_component(run, config, output_root, code)
    emg_path, emg_meta, emg_reused = _self_emg_component(run, config, output_root, code)
    settings = config["stream_b"]
    target_sfreq = float(settings["target_sfreq_hz"])
    n_times = int(round(float(settings["conversation_duration_s"]) * target_sfreq))
    lags = np.arange(int(settings["lags_samples"][0]), int(settings["lags_samples"][1]) + 1, dtype=int)
    missing_path = source_path.with_name(source_path.stem + "_missing_lm_events.tsv")

    with np.load(source_path, allow_pickle=False) as source, np.load(emg_path, allow_pickle=False) as emg:
        source_time = source["time_seconds"]
        emg_time = emg["time_seconds"]
        if not np.array_equal(source_time, emg_time):
            raise ValueError(f"Source and self clocks differ for {run.run_key}")
        features = np.column_stack((source["features"], emg["features"])).astype(np.float32)
        names = tuple(source["column_names"].astype(str).tolist() + emg["column_names"].astype(str).tolist())
        column_available = np.concatenate((source["column_available"], emg["column_available"])).astype(bool)
        envelope_available = source["envelope_sample_available"].astype(bool)
    if features.shape != (n_times, EXPECTED_FEATURE_COUNT):
        raise AssertionError(f"Unexpected feature shape for {run.run_key}: {features.shape}")
    if names != _predictor_names(source_meta["acoustic"]["cochleogram_centres_hz"]):
        raise AssertionError(f"Predictor columns differ from corrected pilot for {run.run_key}")

    all_inputs_available = bool(column_available.all())
    finite_by_sample = np.isfinite(features[:, column_available]).all(axis=1)
    base_valid = envelope_available & finite_by_sample
    non_fir_edge = int(np.ceil(float(settings["validity"]["non_fir_edge_seconds"]) * target_sfreq))
    emg_pad_64 = int(
        np.ceil(
            float(emg_meta["preprocessing"]["zero_phase_default_pad_samples_native"])
            * target_sfreq
            / float(emg_meta["timing"]["native_sfreq_hz"])
        )
    )
    edge = max(non_fir_edge, emg_pad_64)
    base_valid[:edge] = False
    base_valid[-edge:] = False

    missing_table = pd.read_csv(missing_path, sep="\t", keep_default_na=False, na_values=["n/a"])
    mask_events: list[MissingLmEvent] = []
    for row in missing_table.itertuples(index=False):
        if not bool(row.in_bounds) or not bool(row.masks_response):
            continue
        mask_events.append(
            MissingLmEvent(
                sample_64=int(row.sample_64),
                source_interval_id=_optional_label(row.source_interval_id),
                word=_optional_label(row.word),
                normalized_word=_optional_label(row.normalized_word),
                classification=str(row.classification),
                feature=str(row.feature_sources),
            )
        )
    missing_lm_response = _missing_lm_response_mask(mask_events, lags, n_times)
    lm_files_available = all(source_meta["linguistic"]["files_available"][kind] for kind in LM_KINDS)
    lag_valid = _valid_lag_mask(base_valid, lags, missing_lm_response)
    if not all_inputs_available or not lm_files_available:
        # Unknown/missing feature sources are never interpreted as zero-valued
        # evidence.  Partial runs are cached, but cannot enter a downstream fit.
        lag_valid[:] = False
    feature_support = np.zeros(n_times, dtype=bool)
    for lag in lags:
        feature_support[np.flatnonzero(lag_valid) - lag] = True

    signature_payload = {
        "component": "combined_run",
        "source_signature": source_meta["signature"],
        "emg_signature": emg_meta["signature"],
        "settings": settings,
        "code": code,
        "roles": {"self": run.subject_id, "partner": run.partner_subject_id, "dyad_id": run.dyad_id},
    }
    signature = _hash_json(signature_payload)
    run_dir = output_root / "runs" / run.subject_id / f"run-{run.run}"
    output_npz = run_dir / "features.npz"
    output_meta = run_dir / "metadata.json"
    combined_reused = _cache_matches(output_npz, output_meta, signature)
    unavailable_inputs = [
        value["path"]
        for value in source_meta["inputs"].values()
        if not value["exists"]
    ]
    status = "complete" if all_inputs_available else "partial"
    meta = {
        "signature": signature,
        "created_at": datetime.now(UTC).isoformat(),
        "stream_version": STREAM_VERSION,
        "status": status,
        "run_key": run.run_key,
        "subject_id": run.subject_id,
        "partner_subject_id": run.partner_subject_id,
        "dyad_id": run.dyad_id,
        "run": run.run,
        "roles": {
            "self_subject_id": run.subject_id,
            "partner_subject_id": run.partner_subject_id,
            "partner_source_audio": str(run.partner_audio),
            "self_source_emg": str(run.raw_edf),
        },
        "source_cache": str(source_path),
        "source_signature": source_meta["signature"],
        "self_emg_cache": str(emg_path),
        "self_emg_signature": emg_meta["signature"],
        "source_cache_reused": source_reused,
        "self_emg_cache_reused": emg_reused,
        "combined_cache_reused": combined_reused,
        "settings": settings,
        "source_code_sha256": code,
        "source_implementations": config["provenance"],
        "column_names": list(names),
        "column_available": column_available.tolist(),
        "unavailable_inputs": unavailable_inputs,
        "feature_shape": list(features.shape),
        "finite_available_feature_values": int(np.isfinite(features[:, column_available]).sum()),
        "nonfinite_available_feature_values": int((~np.isfinite(features[:, column_available])).sum()),
        "timing": {
            "target_sfreq_hz": target_sfreq,
            "n_times": n_times,
            "duration_s": n_times / target_sfreq,
            "continuous_time_preserved": True,
            "run_boundary_preserved": True,
            "cross_run_lags": False,
        },
        "missingness": {
            "event_table": str(missing_path),
            "event_count_deduplicated": int(len(missing_table)),
            "masking_event_count_deduplicated": int(len(_deduplicate_missing_lm_events(mask_events))),
            "lag_expanded_missing_samples": int(missing_lm_response.sum()),
            "lm_files_available": lm_files_available,
        },
        "validity": {
            "base_feature_valid_samples": int(base_valid.sum()),
            "lag_valid_samples": int(lag_valid.sum()),
            "feature_support_samples": int(feature_support.sum()),
            "non_fir_edge_samples_64": non_fir_edge,
            "emg_filter_pad_samples_64": emg_pad_64,
            "union_feature_edge_samples_64": edge,
            "downstream_contract": "intersect lag_valid_mask with independently prepared target validity; do not concatenate runs",
        },
    }
    if not combined_reused:
        _write_npz(
            output_npz,
            time_seconds=np.arange(n_times, dtype=np.float64) / target_sfreq,
            features=features,
            column_names=np.asarray(names),
            column_available=column_available,
            base_feature_valid_mask=base_valid,
            lag_expanded_missing_lm_mask=missing_lm_response,
            lag_valid_mask=lag_valid,
            feature_support_mask=feature_support,
            lag_samples=lags,
        )
        _write_json(output_meta, meta)
    elapsed = time.perf_counter() - started
    return {
        "run_key": run.run_key,
        "subject_id": run.subject_id,
        "partner_subject_id": run.partner_subject_id,
        "dyad_id": run.dyad_id,
        "run": run.run,
        "status": status,
        "feature_path": str(output_npz),
        "metadata_path": str(output_meta),
        "missing_event_path": str(missing_path),
        "unavailable_inputs": ";".join(unavailable_inputs),
        "unavailable_columns": ";".join(name for name, okay in zip(names, column_available, strict=True) if not okay),
        "missing_lm_events": int(len(missing_table)),
        "masking_lm_events": int(len(_deduplicate_missing_lm_events(mask_events))),
        "lag_expanded_missing_samples": int(missing_lm_response.sum()),
        "base_feature_valid_samples": int(base_valid.sum()),
        "lag_valid_samples": int(lag_valid.sum()),
        "source_cache_reused": source_reused,
        "self_emg_cache_reused": emg_reused,
        "combined_cache_reused": combined_reused,
        "elapsed_seconds": elapsed,
        "error": "",
    }


def _worker(payload: tuple[CohortRun, dict[str, Any], str, dict[str, str]]) -> dict[str, Any]:
    run, config, output_root, code = payload
    try:
        return _combined_run(run, config, Path(output_root), code)
    except Exception as error:  # Continue cohort preparation and report every blocked run.
        return {
            "run_key": run.run_key,
            "subject_id": run.subject_id,
            "partner_subject_id": run.partner_subject_id,
            "dyad_id": run.dyad_id,
            "run": run.run,
            "status": "blocked",
            "feature_path": "",
            "metadata_path": "",
            "missing_event_path": "",
            "unavailable_inputs": "",
            "unavailable_columns": "",
            "missing_lm_events": 0,
            "masking_lm_events": 0,
            "lag_expanded_missing_samples": 0,
            "base_feature_valid_samples": 0,
            "lag_valid_samples": 0,
            "source_cache_reused": False,
            "self_emg_cache_reused": False,
            "combined_cache_reused": False,
            "elapsed_seconds": 0.0,
            "error": f"{type(error).__name__}: {error}",
        }


def _validate_saved_run(row: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    if row["status"] == "blocked":
        return failures
    with np.load(row["feature_path"], allow_pickle=False) as stored:
        features = stored["features"]
        time_seconds = stored["time_seconds"]
        names = stored["column_names"].astype(str)
        available = stored["column_available"].astype(bool)
        base_valid = stored["base_feature_valid_mask"].astype(bool)
        if features.shape != (15360, EXPECTED_FEATURE_COUNT):
            failures.append("feature_dimensions")
        if time_seconds.shape != (15360,) or not np.array_equal(time_seconds, np.arange(15360) / 64.0):
            failures.append("time_clock")
        if names.size != EXPECTED_FEATURE_COUNT or np.unique(names).size != EXPECTED_FEATURE_COUNT:
            failures.append("column_names")
        # The corrected Oganian framing has 15,359 supported 64-Hz samples in
        # a 240-s run, so the final envelope/derivative sample is deliberately
        # NaN and excluded by base_feature_valid_mask.  Finite-value validation
        # applies to usable samples, not to that explicitly unsupported edge.
        if not np.isfinite(features[base_valid][:, available]).all():
            failures.append("finite_available_values")
        if np.isfinite(features[:, ~available]).any():
            failures.append("unavailable_columns_not_nan")
        if stored["lag_samples"].tolist() != list(range(52)):
            failures.append("lag_samples")
        if row["status"] == "partial" and stored["lag_valid_mask"].any():
            failures.append("partial_run_has_valid_lag_samples")
    return failures


def _rows_from_saved_runs(runs: list[CohortRun], output_root: Path) -> list[dict[str, Any]]:
    """Reconstruct readiness rows without running any feature computation."""
    rows: list[dict[str, Any]] = []
    for run in runs:
        run_dir = output_root / "runs" / run.subject_id / f"run-{run.run}"
        feature_path = run_dir / "features.npz"
        metadata_path = run_dir / "metadata.json"
        if not feature_path.is_file() or not metadata_path.is_file():
            rows.append(
                {
                    "run_key": run.run_key,
                    "subject_id": run.subject_id,
                    "partner_subject_id": run.partner_subject_id,
                    "dyad_id": run.dyad_id,
                    "run": run.run,
                    "status": "blocked",
                    "feature_path": "",
                    "metadata_path": "",
                    "missing_event_path": "",
                    "unavailable_inputs": "",
                    "unavailable_columns": "",
                    "missing_lm_events": 0,
                    "masking_lm_events": 0,
                    "lag_expanded_missing_samples": 0,
                    "base_feature_valid_samples": 0,
                    "lag_valid_samples": 0,
                    "source_cache_reused": False,
                    "self_emg_cache_reused": False,
                    "combined_cache_reused": False,
                    "elapsed_seconds": 0.0,
                    "error": "saved_feature_or_metadata_unavailable",
                }
            )
            continue
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        with np.load(feature_path, allow_pickle=False) as stored:
            available = stored["column_available"].astype(bool)
            names = stored["column_names"].astype(str)
            base_valid_samples = int(stored["base_feature_valid_mask"].sum())
            lag_valid_samples = int(stored["lag_valid_mask"].sum())
            missing_samples = int(stored["lag_expanded_missing_lm_mask"].sum())
        rows.append(
            {
                "run_key": run.run_key,
                "subject_id": run.subject_id,
                "partner_subject_id": run.partner_subject_id,
                "dyad_id": run.dyad_id,
                "run": run.run,
                "status": str(meta["status"]),
                "feature_path": str(feature_path),
                "metadata_path": str(metadata_path),
                "missing_event_path": str(meta["missingness"]["event_table"]),
                "unavailable_inputs": ";".join(meta["unavailable_inputs"]),
                "unavailable_columns": ";".join(names[~available].tolist()),
                "missing_lm_events": int(meta["missingness"]["event_count_deduplicated"]),
                "masking_lm_events": int(meta["missingness"]["masking_event_count_deduplicated"]),
                "lag_expanded_missing_samples": missing_samples,
                "base_feature_valid_samples": base_valid_samples,
                "lag_valid_samples": lag_valid_samples,
                "source_cache_reused": bool(meta["source_cache_reused"]),
                "self_emg_cache_reused": bool(meta["self_emg_cache_reused"]),
                "combined_cache_reused": bool(meta["combined_cache_reused"]),
                "elapsed_seconds": 0.0,
                "error": "",
            }
        )
    return rows


def _validate_sub005_parity(config: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    if config.get("verification", {}).get("defer_reference_comparison"):
        return {"status": "deferred_until_source_build_completes", "runs": {}, "all_exact": None}
    reference_root = Path(config["paths"]["corrected_pilot_cache"])
    result: dict[str, Any] = {"reference_root": str(reference_root), "runs": {}, "all_exact": True}
    for row in rows:
        if row["subject_id"] != site_selection("pilot_trf_participant") or row["status"] != "complete":
            continue
        reference = reference_root / f"run-{int(row['run'])}.npz"
        if not reference.is_file():
            result["runs"][str(row["run"])] = {"available": False, "exact": False}
            result["all_exact"] = False
            continue
        with np.load(row["feature_path"], allow_pickle=False) as actual, np.load(reference, allow_pickle=False) as expected:
            left = actual["features"]
            right = expected["predictors"]
            finite_equal = np.array_equal(np.isfinite(left), np.isfinite(right))
            exact = finite_equal and np.array_equal(left[np.isfinite(left)], right[np.isfinite(right)])
            maximum = float(np.nanmax(np.abs(left.astype(np.float64) - right.astype(np.float64))))
            result["runs"][str(row["run"])] = {
                "available": True,
                "exact": exact,
                "maximum_absolute_difference": maximum,
                "shape": list(left.shape),
            }
            result["all_exact"] = bool(result["all_exact"] and exact)
    return result


def _audit_inputs(runs: list[CohortRun], output_root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for run in runs:
        files = {
            "raw_edf": run.raw_edf,
            "channels_tsv": run.channels_tsv,
            "filtered_fif": run.filtered_fif,
            "partner_audio": run.partner_audio,
            **_event_paths(run),
        }
        missing = [name for name, path in files.items() if not path.is_file()]
        rows.append(
            {
                "run_key": run.run_key,
                "subject_id": run.subject_id,
                "partner_subject_id": run.partner_subject_id,
                "dyad_id": run.dyad_id,
                "run": run.run,
                **{f"{name}_available": path.is_file() for name, path in files.items()},
                "availability": "complete" if not missing else "partial",
                "unavailable_inputs": ";".join(missing),
            }
        )
    audit_path = output_root / "input_availability.tsv"
    _write_tsv(audit_path, rows, list(rows[0]))
    counts = {
        "runs": len(rows),
        "complete_inputs": sum(row["availability"] == "complete" for row in rows),
        "partial_inputs": sum(row["availability"] == "partial" for row in rows),
    }
    _write_json(output_root / "input_availability.json", counts)
    return counts


def _write_final_reports(
    config_path: Path,
    config: dict[str, Any],
    runs: list[CohortRun],
    output_root: Path,
    rows: list[dict[str, Any]],
    *,
    started_at: str,
    elapsed_seconds: float,
    execution: dict[str, Any],
    audit: dict[str, Any],
) -> dict[str, Any]:
    rows.sort(key=lambda row: (row["subject_id"], int(row["run"])))
    for row in rows:
        failures = _validate_saved_run(row)
        if failures:
            row["status"] = "blocked"
            row["error"] = "validation_failed:" + ",".join(failures)
    parity = _validate_sub005_parity(config, rows)
    readiness_path = output_root / "cohort_readiness.tsv"
    _write_tsv(readiness_path, rows, list(rows[0]))
    _write_json(output_root / "sub005_parity.json", parity)

    coverage_rows = [
        {
            "run_key": row["run_key"],
            "subject_id": row["subject_id"],
            "partner_subject_id": row["partner_subject_id"],
            "run": row["run"],
            "status": row["status"],
            "total_samples": 15360,
            "base_feature_valid_samples": row["base_feature_valid_samples"],
            "base_feature_coverage_fraction": row["base_feature_valid_samples"] / 15360.0,
            "lag_valid_samples": row["lag_valid_samples"],
            "lag_valid_coverage_fraction": row["lag_valid_samples"] / 15360.0,
            "missing_lm_events": row["missing_lm_events"],
            "masking_lm_events": row["masking_lm_events"],
            "lag_expanded_missing_samples": row["lag_expanded_missing_samples"],
        }
        for row in rows
    ]
    coverage_path = output_root / "per_run_coverage.tsv"
    _write_tsv(coverage_path, coverage_rows, list(coverage_rows[0]))

    unavailable_rows = [
        {
            "run_key": row["run_key"],
            "subject_id": row["subject_id"],
            "partner_subject_id": row["partner_subject_id"],
            "run": row["run"],
            "status": row["status"],
            "unavailable_columns": row["unavailable_columns"],
            "unavailable_inputs": row["unavailable_inputs"],
        }
        for row in rows
        if row["unavailable_inputs"] or row["status"] == "blocked"
    ]
    unavailable_path = output_root / "unavailable_inputs.tsv"
    _write_tsv(
        unavailable_path,
        unavailable_rows,
        ["run_key", "subject_id", "partner_subject_id", "run", "status", "unavailable_columns", "unavailable_inputs"],
    )

    all_event_rows: list[dict[str, Any]] = []
    for row in rows:
        event_path = Path(row["missing_event_path"]) if row["missing_event_path"] else None
        if event_path is None or not event_path.is_file():
            continue
        table = pd.read_csv(event_path, sep="\t", keep_default_na=False, na_values=["n/a"])
        for event in table.to_dict(orient="records"):
            all_event_rows.append(
                {
                    "run_key": row["run_key"],
                    "subject_id": row["subject_id"],
                    "partner_subject_id": row["partner_subject_id"],
                    "run": row["run"],
                    **event,
                }
            )
    event_columns = [
        "run_key",
        "subject_id",
        "partner_subject_id",
        "run",
        "event_key",
        "sample_64",
        "onset_seconds",
        "source_interval_id",
        "word",
        "normalized_word",
        "classification",
        "feature_sources",
        "in_bounds",
        "masks_response",
    ]
    all_events_path = output_root / "lm_missing_events.tsv"
    _write_tsv(all_events_path, all_event_rows, event_columns)
    lexical_events = [row for row in all_event_rows if str(row["masks_response"]).lower() == "true"]
    lexical_events_path = output_root / "missing_lexical_events.tsv"
    _write_tsv(lexical_events_path, lexical_events, event_columns)
    classification_counts: dict[str, int] = {}
    for event in all_event_rows:
        classification = str(event["classification"])
        classification_counts[classification] = classification_counts.get(classification, 0) + 1

    counts = {state: sum(row["status"] == state for row in rows) for state in ("complete", "partial", "blocked")}
    generation_hashes = sorted(
        {
            json.loads(Path(row["metadata_path"]).read_text(encoding="utf-8"))["source_code_sha256"]["stream_b_features.py"]
            for row in rows
            if row["metadata_path"]
        }
    )
    summary = {
        "stream_version": STREAM_VERSION,
        "base_commit": config["revision"]["base_commit"],
        "branch": config["revision"]["branch"],
        "config_path": str(config_path),
        "config_sha256": _sha256_file(config_path),
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "elapsed_seconds": elapsed_seconds,
        "platform": platform.platform(),
        "manifest_run_count": len(runs),
        "manifest_unchanged": len(runs) == EXPECTED_RUN_COUNT,
        "sub015_run3_excluded": not any((run.subject_id, run.run) == tuple(site_selection("excluded_incomplete_run")) for run in runs),
        "readiness_counts": counts,
        "missing_lm_event_counts": {
            "all_deduplicated_events": len(all_event_rows),
            "masking_lexical_or_unresolved_events": len(lexical_events),
            "by_classification": classification_counts,
        },
        "input_audit": audit,
        "execution": execution,
        "generation_stream_b_source_sha256": generation_hashes,
        "sub005_feature_parity": parity,
        "no_trf_fitting": True,
        "no_eeg_statistics": True,
        "outputs": {
            "cohort_readiness": str(readiness_path),
            "per_run_coverage": str(coverage_path),
            "unavailable_inputs": str(unavailable_path),
            "lm_missing_events": str(all_events_path),
            "missing_lexical_events": str(lexical_events_path),
            "input_availability": str(output_root / "input_availability.tsv"),
            "sub005_parity": str(output_root / "sub005_parity.json"),
        },
    }
    _write_json(output_root / "summary.json", summary)
    report = [
        "# Stream B cohort feature preparation",
        "",
        f"Base commit: `{summary['base_commit']}`; branch: `{summary['branch']}`.",
        f"The fixed Section 1 manifest contains {len(runs)} runs; the frozen run exclusion remains in force.",
        "",
        "## Readiness",
        "",
        f"- Complete: {counts['complete']}",
        f"- Partial: {counts['partial']}",
        f"- Blocked: {counts['blocked']}",
        f"- Exact corrected pilot feature parity: {parity['all_exact']}",
        f"- Deduplicated missing-score events: {len(all_event_rows)} ({len(lexical_events)} genuine lexical or unresolved events that mask lag endpoints)",
        "",
        "Partial runs retain every constructible feature, use NaN plus a false column-availability flag for an unavailable annotation source, and have no valid lag endpoints. They are not silently dropped and missing files are never encoded as zero events.",
        "",
        "Event-level missing LM records are stored beside the source cache. Lag-expanded missingness and fit-readiness masks are stored separately in each run NPZ. Documented `#`, `@`, and `*` rows remain in the event table but do not mask continuous samples.",
        "",
        "No predictors are standardised in this output. Downstream TRF code must estimate scaling only from its training folds, intersect these feature masks with independently prepared target masks, and preserve run boundaries.",
        "",
        "No TRF was fit and no EEG statistic was run.",
        "",
    ]
    (output_root / "report.md").write_text("\n".join(report), encoding="utf-8")
    return summary


def _finalize_existing(config_path: Path) -> dict[str, Any]:
    """Validate and report already-generated outputs without touching caches."""
    config = _load_yaml(config_path)
    _validate_config(config)
    runs = _cohort_runs(config)
    output_root = Path(config["paths"]["output_root"])
    previous_summary_path = output_root / "summary.json"
    previous = json.loads(previous_summary_path.read_text(encoding="utf-8")) if previous_summary_path.is_file() else {}
    execution_path = output_root / "execution.json"
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    audit_path = output_root / "input_availability.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    rows = _rows_from_saved_runs(runs, output_root)
    return _write_final_reports(
        config_path,
        config,
        runs,
        output_root,
        rows,
        started_at=str(previous.get("started_at", datetime.now(UTC).isoformat())),
        elapsed_seconds=float(previous.get("elapsed_seconds", 0.0)),
        execution=execution,
        audit=audit,
    )


def _run(config_path: Path, max_workers_override: int | None = None) -> dict[str, Any]:
    started_at = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    config = _load_yaml(config_path)
    _validate_config(config)
    runs = _cohort_runs(config)
    output_root = Path(config["paths"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    code = _code_identity()
    audit = _audit_inputs(runs, output_root)

    requested_workers = int(max_workers_override or config["execution"]["max_workers"])
    if requested_workers < 1:
        raise ValueError("max_workers must be positive")
    load = os.getloadavg()
    cpu_count = os.cpu_count() or 1
    maximum = int(config["execution"]["maximum_workers"])
    max_workers = min(requested_workers, maximum, max(1, cpu_count // 4))
    execution = {
        "requested_workers": requested_workers,
        "effective_workers": max_workers,
        "maximum_workers": maximum,
        "logical_cpu_count": cpu_count,
        "load_average_at_start": list(load),
        "blas_threads_per_worker": 1,
        "max_tasks_per_child": int(config["execution"]["max_tasks_per_child"]),
        "start_method": "spawn",
    }
    _write_json(output_root / "execution.json", execution)

    rows: list[dict[str, Any]] = []
    context = multiprocessing.get_context("spawn")
    payloads = [(run, config, str(output_root), code) for run in runs]
    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=context,
        max_tasks_per_child=int(config["execution"]["max_tasks_per_child"]),
    ) as executor:
        futures = {executor.submit(_worker, payload): payload[0].run_key for payload in payloads}
        for completed, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            print(f"[{completed}/{len(runs)}] {row['run_key']}: {row['status']}", flush=True)

    return _write_final_reports(
        config_path,
        config,
        runs,
        output_root,
        rows,
        started_at=started_at,
        elapsed_seconds=time.perf_counter() - started,
        execution=execution,
        audit=audit,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare Stream B cohort-wide TRF features without fitting TRFs.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--finalize-only", action="store_true", help="Validate/report saved outputs without recomputing features")
    args = parser.parse_args(argv)
    summary = _finalize_existing(args.config) if args.finalize_only else _run(args.config, args.max_workers)
    print(json.dumps(summary["readiness_counts"], sort_keys=True))
    if summary["readiness_counts"]["blocked"] or summary["sub005_feature_parity"]["all_exact"] is False:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
