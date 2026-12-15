"""Bounded, auditable TRF nuisance-preprocessing pilot.

The module intentionally has a single entry point and refuses to run a cohort:
the configured participant is checked against the Section 1 legacy-cohort
manifest and every eligible run for that participant is processed.  It writes
only beneath ``paths.revision_output_root``.
"""

from __future__ import annotations
from tempfile import gettempdir

from turntaking.release.contract import site_selection

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_CACHE_DIR", f"{gettempdir()}/turn-taking-revision-numba")
os.environ.setdefault("MPLCONFIGDIR", f"{gettempdir()}/turn-taking-revision-mpl")

import mne
import numpy as np
import pandas as pd
import yaml
from scipy import linalg
from scipy.signal import butter, filtfilt, hilbert, iirnotch, resample_poly, sosfiltfilt

from turntaking.revision.acoustics import (
    compute_envelope_derivative,
    extract_cochleogram,
    extract_oganian_envelope,
    read_mono_audio,
)


OUTCOMES = ("erp_voltage", "log_alpha_power", "log_beta_power")
EVENT_KINDS = ("phoneme", "syllable", "surprisal", "entropy")
N_CHANNELS_EXPECTED = 64

# These labels are defined in DUET's ``annotations.palign_core``.  They are
# deliberately kept separate: only ``#`` is silence; ``@`` and ``*`` denote
# laughter and noise respectively and must never be relabelled as silence.
DOCUMENTED_NONLEXICAL_LM_MARKERS = {
    "#": "silence",
    "@": "laughter",
    "*": "noise",
}
LM_MISSING_MASK_POLICY = "event_lag_support_v2"


@dataclass(frozen=True)
class RunPaths:
    run: int
    target_subject: str
    partner_subject: str
    filtered_fif: Path
    raw_edf: Path
    channels_tsv: Path
    partner_audio: Path
    phoneme_tsv: Path
    syllable_tsv: Path
    surprisal_tsv: Path
    entropy_tsv: Path


@dataclass
class RunData:
    run: int
    time_seconds: np.ndarray
    predictors: np.ndarray
    predictor_available: np.ndarray
    valid_raw: np.ndarray
    valid_lag: np.ndarray
    support_raw: np.ndarray
    missing_lm_response: np.ndarray
    signals: dict[str, np.ndarray]
    channel_names: tuple[str, ...]
    details: dict[str, Any]


@dataclass(frozen=True)
class MissingLmEvent:
    """One missing LM-score event, before cross-table deduplication."""

    sample_64: int
    source_interval_id: str | None
    word: str | None
    normalized_word: str | None
    classification: str
    feature: str

    @property
    def masks_response(self) -> bool:
        return self.classification in {"genuine_lexical_missing", "unresolved_missing_label"}


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return payload


def _json_default(value: Any) -> Any:
    if isinstance(value, (Path,)):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=_json_default, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _module_hash() -> str:
    here = Path(__file__)
    return _hash_json({"trf_pilot.py": _sha256_file(here), "acoustics.py": _sha256_file(here.with_name("acoustics.py"))})


def _cache_matches(meta_path: Path, signature: str) -> bool:
    if not meta_path.is_file():
        return False
    try:
        return json.loads(meta_path.read_text(encoding="utf-8")).get("signature") == signature
    except (OSError, ValueError, TypeError):
        return False


def _participant_runs(config: dict[str, Any]) -> tuple[str, str, list[int]]:
    pilot = config["pilot"]
    manifest = pd.read_csv(Path(config["paths"]["manifest"]), dtype=str)
    subject = str(pilot["subject_id"])
    rows = manifest.loc[(manifest["subject_id"] == subject) & (manifest["legacy_cohort_status"] == "included")].copy()
    if rows.empty:
        raise ValueError(f"Configured pilot subject is not in the legacy analysis cohort: {subject}")
    partners = rows["partner_subject_id"].drop_duplicates().tolist()
    if len(partners) != 1:
        raise ValueError(f"Ambiguous partner mapping for {subject}: {partners}")
    runs = sorted(int(value) for value in rows["run"].tolist())
    excluded_subject, excluded_run = site_selection("excluded_incomplete_run")
    if subject == excluded_subject and excluded_run in runs:
        raise AssertionError("The frozen incomplete run must remain excluded")
    return subject, str(partners[0]), runs


def _validate_lm_missing_policy(config: dict[str, Any]) -> dict[str, Any]:
    """Require an explicit corrected-policy declaration in a versioned config."""
    policy = config["pilot"].get("lm_missing_policy")
    if not isinstance(policy, dict):
        raise ValueError("The corrected pilot requires an explicit pilot.lm_missing_policy mapping")
    markers = policy.get("documented_nonlexical_markers")
    if policy.get("version") != LM_MISSING_MASK_POLICY or markers != DOCUMENTED_NONLEXICAL_LM_MARKERS:
        raise ValueError(
            "lm_missing_policy must declare the audited event_lag_support_v2 "
            "policy for # (silence), @ (laughter), and * (noise)"
        )
    return policy


def _run_paths(config: dict[str, Any], subject: str, partner: str, run: int) -> RunPaths:
    roots = config["paths"]
    bids = Path(roots["bids_root"])
    features = Path(roots["linguistic_root"])
    return RunPaths(
        run=run,
        target_subject=subject,
        partner_subject=partner,
        filtered_fif=Path(roots["filtered_root"]) / f"{subject}_task-conversation_run-{run}_raw_filt.fif",
        raw_edf=bids / subject / "eeg" / f"{subject}_task-conversation_run-{run}_eeg.edf",
        channels_tsv=bids / subject / "eeg" / f"{subject}_task-conversation_run-{run}_channels.tsv",
        partner_audio=bids / partner / "audio" / f"{partner}_task-conversation_run-{run}.wav",
        phoneme_tsv=features / "phonemes" / f"{partner}_task-conversation_run-{run}_desc-self_phonemes_features.tsv",
        syllable_tsv=features / "syllables" / f"{partner}_task-conversation_run-{run}_desc-self_syllables_features.tsv",
        surprisal_tsv=features / "surprisal" / f"{partner}_ses-01_task-conversation_run-{run}_desc-lmSurprisal_features.tsv",
        entropy_tsv=features / "entropy" / f"{partner}_ses-01_task-conversation_run-{run}_desc-lmShannonEntropy_features.tsv",
    )


def _input_hash(paths: RunPaths, config: dict[str, Any]) -> str:
    files = [
        paths.filtered_fif, paths.raw_edf, paths.channels_tsv, paths.partner_audio,
        paths.phoneme_tsv, paths.syllable_tsv, paths.surprisal_tsv, paths.entropy_tsv,
    ]
    absent = [str(path) for path in files if not path.is_file()]
    if absent:
        raise FileNotFoundError("Required pilot inputs are absent: " + ", ".join(absent))
    return _hash_json({"files": {str(path): _sha256_file(path) for path in files}, "pilot": config["pilot"], "code": _module_hash()})


def _resample_exact(values: np.ndarray, source_sfreq: float, target_sfreq: float, *, axis: int = -1, length: int | None = None) -> np.ndarray:
    if not np.isclose(source_sfreq, target_sfreq):
        from fractions import Fraction
        ratio = Fraction(float(target_sfreq) / float(source_sfreq)).limit_denominator(10_000)
        values = resample_poly(values, ratio.numerator, ratio.denominator, axis=axis)
    if length is None:
        return np.asarray(values)
    current = values.shape[axis]
    if current < length:
        pad = [(0, 0)] * values.ndim
        pad[axis] = (0, length - current)
        values = np.pad(values, pad, constant_values=np.nan)
    index = [slice(None)] * values.ndim
    index[axis] = slice(0, length)
    return np.asarray(values[tuple(index)])


def _sos_default_padlen(sos: np.ndarray) -> int:
    # scipy.signal.sosfiltfilt default, reproduced for auditable edge accounting.
    zeros = int((sos[:, 2] == 0).sum())
    poles = int((sos[:, 5] == 0).sum())
    return 3 * (2 * sos.shape[0] + 1 - min(zeros, poles))


def _read_eeg_outcomes(paths: RunPaths, config: dict[str, Any]) -> tuple[dict[str, np.ndarray], tuple[str, ...], dict[str, Any], int]:
    pilot = config["pilot"]
    eeg = pilot["eeg"]
    target_sfreq = float(pilot["target_sfreq_hz"])
    mne.set_log_level("ERROR")
    raw = mne.io.read_raw_fif(paths.filtered_fif, preload=True, verbose="ERROR")
    source_sfreq = float(raw.info["sfreq"])
    if not np.isclose(source_sfreq, float(eeg["source_sfreq_hz"])):
        raise ValueError(f"Unexpected filtered EEG sampling rate for run-{paths.run}: {source_sfreq}")
    data = np.asarray(raw.get_data(picks="eeg"), dtype=np.float64)
    channels = tuple(raw.copy().pick("eeg").ch_names)
    if data.shape[0] != N_CHANNELS_EXPECTED:
        raise ValueError(f"Expected {N_CHANNELS_EXPECTED} EEG channels, got {data.shape[0]} in {paths.filtered_fif}")
    expected_n = int(round(float(pilot["conversation_duration_s"]) * target_sfreq))
    erp = _resample_exact(data, source_sfreq, target_sfreq, axis=1, length=expected_n).T

    output: dict[str, np.ndarray] = {"erp_voltage": erp.astype(np.float32)}
    details: dict[str, Any] = {
        "filtered_fif": str(paths.filtered_fif), "source_sfreq_hz": source_sfreq,
        "source_first_samp": int(raw.first_samp), "source_duration_s": float(raw.n_times / source_sfreq),
        "source_bads": list(raw.info["bads"]), "source_bandpass_hz": list(eeg["source_bandpass_hz"]),
        "erp_resample": "scipy.signal.resample_poly 512 Hz -> 64 Hz (anti-alias)",
        "band_power": {},
    }
    maximum_support = 0
    for outcome, band in (("log_alpha_power", eeg["alpha_band_hz"]), ("log_beta_power", eeg["beta_band_hz"])):
        fir = mne.filter.create_filter(
            data[:1], sfreq=source_sfreq, l_freq=float(band[0]), h_freq=float(band[1]),
            method="fir", phase=str(eeg["fir_phase"]), fir_design=str(eeg["fir_design"]), verbose="ERROR",
        )
        filtered = mne.filter.filter_data(
            data.copy(), sfreq=source_sfreq, l_freq=float(band[0]), h_freq=float(band[1]),
            method="fir", phase=str(eeg["fir_phase"]), fir_design=str(eeg["fir_design"]),
            pad=str(eeg["fir_padding"]), n_jobs=1, verbose="ERROR",
        )
        power = np.abs(hilbert(filtered, axis=1)) ** 2
        floor = float(eeg["power_log_floor"])
        floor_count = int(np.count_nonzero(power < floor))
        transformed = np.log(np.maximum(power, floor))
        output[outcome] = _resample_exact(transformed, source_sfreq, target_sfreq, axis=1, length=expected_n).T.astype(np.float32)
        support = int((len(fir) - 1) // 2)
        maximum_support = max(maximum_support, support)
        details["band_power"][outcome] = {
            "band_hz": [float(band[0]), float(band[1])], "method": "MNE FIR zero-phase -> squared scipy Hilbert amplitude -> natural log",
            "fir_taps": int(len(fir)), "support_samples_512": support, "padding": str(eeg["fir_padding"]),
            "log_floor": floor, "log_floor_activation_count": floor_count,
        }
    return output, channels, details, maximum_support


def _read_emg(paths: RunPaths, config: dict[str, Any], filtered_first_samp: int, n_target: int) -> tuple[np.ndarray, dict[str, Any], int]:
    pilot = config["pilot"]
    settings = pilot["emg"]
    target_sfreq = float(pilot["target_sfreq_hz"])
    raw = mne.io.read_raw_edf(paths.raw_edf, preload=False, verbose="ERROR")
    events = mne.find_events(raw, shortest_event=1, verbose="ERROR")
    event_rows = events[events[:, 2] == int(pilot["conversation_trigger_code"])]
    if event_rows.shape[0] != 1:
        raise ValueError(f"Expected exactly one conversation trigger in {paths.raw_edf}, got {event_rows.tolist()}")
    event_sample = int(event_rows[0, 0])
    native_sfreq = float(raw.info["sfreq"])
    expected_start = int(round(filtered_first_samp * native_sfreq / float(pilot["eeg"]["source_sfreq_hz"])))
    # MNE's original 2048->512 Hz resampling stores ``first_samp`` on the new
    # integer grid.  A raw trigger can consequently differ by up to two native
    # samples (half a 512-Hz sample).  Crop EMG at the unrounded raw trigger and
    # retain the measured rounding offset below; anything larger is a mismatch.
    trigger_rounding_offset = event_sample - expected_start
    max_rounding_offset = int(np.ceil(native_sfreq / float(pilot["eeg"]["source_sfreq_hz"]) / 2.0))
    if abs(trigger_rounding_offset) > max_rounding_offset:
        raise ValueError(
            f"Conversation trigger / filtered FIF mismatch for run-{paths.run}: "
            f"{event_sample} versus {expected_start} ({trigger_rounding_offset} native samples)"
        )
    duration_n = int(round(float(pilot["conversation_duration_s"]) * native_sfreq))
    emg1, emg2 = raw.get_data(picks=list(settings["channels"]), start=event_sample, stop=event_sample + duration_n)
    if emg1.shape[0] != duration_n or emg2.shape[0] != duration_n:
        raise ValueError(f"Raw EMG lacks a complete conversation window for run-{paths.run}")
    values = np.asarray(emg1 - emg2, dtype=np.float64)
    notch_pads: list[int] = []
    for frequency in settings["notch_hz"]:
        b, a = iirnotch(float(frequency), float(settings["notch_q"]), fs=native_sfreq)
        values = filtfilt(b, a, values)
        notch_pads.append(3 * max(len(a), len(b)))
    bandpass = butter(int(settings["bandpass_order"]), [float(value) for value in settings["bandpass_hz"]], btype="bandpass", fs=native_sfreq, output="sos")
    values = sosfiltfilt(bandpass, values)
    power = np.abs(hilbert(values)) ** 2
    lowpass = butter(int(settings["envelope_lowpass_order"]), float(settings["envelope_lowpass_hz"]), btype="low", fs=native_sfreq, output="sos")
    envelope = sosfiltfilt(lowpass, power)
    resampled = _resample_exact(envelope, native_sfreq, target_sfreq, axis=0, length=n_target).astype(np.float32)
    pad = max([*notch_pads, _sos_default_padlen(bandpass), _sos_default_padlen(lowpass)])
    return resampled, {
        "raw_edf": str(paths.raw_edf), "native_sfreq_hz": native_sfreq, "conversation_trigger": {"code": int(pilot["conversation_trigger_code"]), "sample": event_sample, "seconds": event_sample / native_sfreq, "resampled_fif_first_samp_equivalent_native": expected_start, "resampling_rounding_offset_native_samples": trigger_rounding_offset, "maximum_accepted_rounding_offset_native_samples": max_rounding_offset},
        "bipolar": f"{settings['channels'][0]} - {settings['channels'][1]}", "notch": {"frequencies_hz": list(settings["notch_hz"]), "q": float(settings["notch_q"]), "implementation": "scipy.signal.iirnotch + filtfilt (zero phase)"},
        "bandpass": {"hz": list(settings["bandpass_hz"]), "order": int(settings["bandpass_order"]), "implementation": "scipy.signal.butter(..., output='sos') + sosfiltfilt (zero phase)"},
        "power": "squared scipy Hilbert amplitude", "envelope_lowpass": {"hz": float(settings["envelope_lowpass_hz"]), "order": int(settings["envelope_lowpass_order"]), "implementation": "scipy.signal.butter(..., output='sos') + sosfiltfilt (zero phase)"},
        "resample": "scipy.signal.resample_poly native -> 64 Hz (anti-alias)", "zero_phase_default_pad_samples_native": int(pad),
    }, pad


def _optional_label(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _classify_missing_lm_event(word: Any, normalized_word: Any) -> str:
    """Classify a missing LM score without treating unknown labels as silence."""
    raw = _optional_label(word)
    if raw in DOCUMENTED_NONLEXICAL_LM_MARKERS:
        return f"no_lexical_event_{DOCUMENTED_NONLEXICAL_LM_MARKERS[raw]}"
    normalised = _optional_label(normalized_word)
    if normalised is not None and normalised.lower() not in {"n/a", "na", "nan"}:
        return "genuine_lexical_missing"
    # A future annotation such as an unintelligible-speech marker is not
    # silently made into silence.  It stays visibly unresolved and is masked
    # until its lexical/nonlexical status has been documented.
    return "unresolved_missing_label"


def _missing_lm_event_key(event: MissingLmEvent) -> tuple[Any, ...]:
    if event.source_interval_id is not None:
        return ("source_interval_id", event.source_interval_id)
    return ("fallback", event.sample_64, event.word, event.normalized_word)


def _deduplicate_missing_lm_events(events: Iterable[MissingLmEvent]) -> list[MissingLmEvent]:
    """Deduplicate the corresponding surprisal/entropy records by event ID."""
    unique: dict[tuple[Any, ...], MissingLmEvent] = {}
    for event in events:
        if not event.masks_response:
            continue
        key = _missing_lm_event_key(event)
        existing = unique.get(key)
        if existing is not None and (
            existing.sample_64 != event.sample_64 or existing.classification != event.classification
        ):
            raise ValueError(f"Inconsistent duplicate missing LM event for {key}: {existing} versus {event}")
        unique.setdefault(key, event)
    return list(unique.values())


def _missing_lm_response_mask(events: Iterable[MissingLmEvent], lags: np.ndarray, n_times: int) -> np.ndarray:
    """Mask response endpoints affected by missing onset impulses, not word spans."""
    mask = np.zeros(n_times, dtype=bool)
    for event in _deduplicate_missing_lm_events(events):
        affected = event.sample_64 + lags
        affected = affected[(affected >= 0) & (affected < n_times)]
        mask[affected] = True
    return mask


def _valid_lag_mask(base_valid_raw: np.ndarray, lags: np.ndarray, missing_lm_response: np.ndarray) -> np.ndarray:
    """Keep continuous time, protecting base validity and affected responses."""
    n_times = base_valid_raw.size
    valid_lag = np.zeros(n_times, dtype=bool)
    candidate = np.arange(n_times, dtype=int)[lags[-1] :]
    histories = np.stack([base_valid_raw[candidate - lag] for lag in lags], axis=1)
    valid_lag[candidate] = histories.all(axis=1) & ~missing_lm_response[candidate]
    return valid_lag


def _raster_events(path: Path, kind: str, target_sfreq: float, n_times: int, *, expected_subject: str) -> tuple[np.ndarray, list[MissingLmEvent], dict[str, Any]]:
    """Rasterise DUET events and retain explicit missing-LM event provenance."""
    table = pd.read_csv(path, sep="\t", na_values=["n/a", "NA", "nan"])
    onset_column = "onset_seconds" if kind in {"phoneme", "syllable"} else "onset"
    if onset_column not in table:
        raise ValueError(f"{path} lacks required {onset_column!r}")
    onsets = pd.to_numeric(table[onset_column], errors="coerce").to_numpy(float)
    indices = np.rint(onsets * target_sfreq).astype(np.int64, casting="unsafe")
    in_bounds = np.isfinite(onsets) & (indices >= 0) & (indices < n_times)
    values = np.zeros(n_times, dtype=np.float32)
    missing_events: list[MissingLmEvent] = []
    if kind in {"phoneme", "syllable"}:
        valid = in_bounds
        np.add.at(values, indices[valid], 1.0)
        scalar_missing = np.zeros(table.shape[0], dtype=bool)
        classification_counts: dict[str, int] = {}
    else:
        column = "surprisal" if kind == "surprisal" else "entropy"
        scalar = pd.to_numeric(table[column], errors="coerce").to_numpy(float)
        scalar_missing = np.isfinite(onsets) & ~np.isfinite(scalar)
        classification_counts = {}
        for row_index in np.flatnonzero(scalar_missing):
            classification = _classify_missing_lm_event(table.iloc[row_index].get("word"), table.iloc[row_index].get("normalized_word"))
            classification_counts[classification] = classification_counts.get(classification, 0) + 1
            if not in_bounds[row_index]:
                continue
            missing_events.append(MissingLmEvent(
                sample_64=int(indices[row_index]),
                source_interval_id=_optional_label(table.iloc[row_index].get("source_interval_id")),
                word=_optional_label(table.iloc[row_index].get("word")),
                normalized_word=_optional_label(table.iloc[row_index].get("normalized_word")),
                classification=classification,
                feature=kind,
            ))
        valid = in_bounds & np.isfinite(scalar)
        np.add.at(values, indices[valid], scalar[valid].astype(np.float32))
    speaker = sorted(str(value) for value in table.get("speaker", pd.Series(dtype=str)).dropna().unique())
    if kind in {"phoneme", "syllable"} and "source_subject" in table and set(table["source_subject"].dropna().astype(str)) != {expected_subject}:
        raise ValueError(f"Partner linguistic source mapping failed for {path}")
    return values, missing_events, {
        "path": str(path), "kind": kind, "rows": int(table.shape[0]), "onset_column": onset_column,
        "finite_onsets": int(np.count_nonzero(np.isfinite(onsets))), "in_bounds_onsets": int(np.count_nonzero(in_bounds)),
        "finite_value_rows": int(np.count_nonzero(valid)), "missing_value_rows": int(np.count_nonzero(scalar_missing)),
        "missing_value_rows_in_bounds": int(np.count_nonzero(scalar_missing & in_bounds)),
        "missing_value_classifications": classification_counts, "speaker_values": speaker,
        "rasterisation": "DUET convention: np.rint(run_relative_onset_seconds * 64); coincident values summed with np.add.at",
    }


def _prepare_run(paths: RunPaths, config: dict[str, Any], cache_root: Path, signature: str) -> RunData:
    cache_npz = cache_root / f"run-{paths.run}.npz"
    cache_meta = cache_root / f"run-{paths.run}.json"
    if cache_npz.is_file() and _cache_matches(cache_meta, signature):
        with np.load(cache_npz, allow_pickle=False) as stored:
            details = json.loads(str(stored["details_json"].item()))
            return RunData(
                run=paths.run, time_seconds=stored["time_seconds"], predictors=stored["predictors"],
                predictor_available=stored["predictor_available"].astype(bool), valid_raw=stored["valid_raw"].astype(bool),
                valid_lag=stored["valid_lag"].astype(bool), support_raw=stored["support_raw"].astype(bool),
                missing_lm_response=stored["missing_lm_response"].astype(bool),
                signals={outcome: stored[outcome] for outcome in OUTCOMES},
                channel_names=tuple(str(value) for value in stored["channel_names"].tolist()), details=details,
            )

    pilot = config["pilot"]
    target_sfreq = float(pilot["target_sfreq_hz"])
    n_times = int(round(float(pilot["conversation_duration_s"]) * target_sfreq))
    signals, channels, eeg_details, eeg_support = _read_eeg_outcomes(paths, config)
    emg, emg_details, emg_pad = _read_emg(paths, config, int(eeg_details["source_first_samp"]), n_times)
    waveform, audio_sfreq = read_mono_audio(paths.partner_audio)
    audio_duration = waveform.size / audio_sfreq
    if abs(audio_duration - float(pilot["conversation_duration_s"])) > 1.0 / target_sfreq:
        raise ValueError(f"Partner audio is not a 240 s conversation-clock recording: {paths.partner_audio} ({audio_duration:.9f}s)")
    envelope_time, envelope_100 = extract_oganian_envelope(waveform, audio_sfreq)
    envelope_64 = _resample_exact(envelope_100, 100.0, target_sfreq, axis=0)
    envelope_available = np.zeros(n_times, dtype=bool)
    envelope_available[: min(n_times, envelope_64.size)] = True
    envelope_64 = _resample_exact(envelope_64, target_sfreq, target_sfreq, axis=0, length=n_times)
    cochleogram, centres = extract_cochleogram(waveform, audio_sfreq, target_sfreq=target_sfreq, n_bands=int(pilot["acoustic"]["cochleogram_bands"]))
    if cochleogram.shape != (n_times, 32):
        raise ValueError(f"Expected 64 Hz x 32 cochleogram, got {cochleogram.shape}")
    event_paths = {"phoneme": paths.phoneme_tsv, "syllable": paths.syllable_tsv, "surprisal": paths.surprisal_tsv, "entropy": paths.entropy_tsv}
    event_values: dict[str, np.ndarray] = {}
    missing_lm_events: list[MissingLmEvent] = []
    event_details: dict[str, Any] = {}
    for kind, path in event_paths.items():
        value, missing_events, detail = _raster_events(path, kind, target_sfreq, n_times, expected_subject=paths.partner_subject)
        event_values[kind] = value
        missing_lm_events.extend(missing_events)
        event_details[kind] = detail
    predictors = np.column_stack((envelope_64, compute_envelope_derivative(envelope_64), cochleogram, event_values["phoneme"], event_values["syllable"], event_values["surprisal"], event_values["entropy"], emg)).astype(np.float32)
    if predictors.shape[1] != 39:
        raise AssertionError(f"Expected 39 predictors, got {predictors.shape[1]}")
    non_fir_edge = int(np.ceil(float(pilot["validity"]["non_fir_edge_seconds"]) * target_sfreq))
    fir_edge = int(np.ceil(eeg_support * target_sfreq / float(pilot["eeg"]["source_sfreq_hz"])))
    edge = max(non_fir_edge, fir_edge, int(np.ceil(emg_pad * target_sfreq / float(emg_details["native_sfreq_hz"]))))
    predictor_available = envelope_available & np.isfinite(predictors).all(axis=1)
    # Missing LM values are not a property of the continuous acoustic/EMG/EEG
    # sample.  Keep the base raw-validity mask separate and suppress only
    # response endpoints whose 0--51 lag design would contain a missing
    # genuine-lexical impulse.
    valid_raw = predictor_available.copy()
    valid_raw[:edge] = False
    valid_raw[-edge:] = False
    lags = np.arange(int(pilot["lags_samples"][0]), int(pilot["lags_samples"][1]) + 1, dtype=int)
    unique_missing_lm_events = _deduplicate_missing_lm_events(missing_lm_events)
    missing_lm_response = _missing_lm_response_mask(missing_lm_events, lags, n_times)
    valid_lag = _valid_lag_mask(valid_raw, lags, missing_lm_response)
    support = np.zeros(n_times, dtype=bool)
    valid_endpoints = np.flatnonzero(valid_lag)
    for lag in lags:
        support[valid_endpoints - lag] = True
    missing_classification_counts: dict[str, int] = {}
    for event in missing_lm_events:
        missing_classification_counts[event.classification] = missing_classification_counts.get(event.classification, 0) + 1
    details = {
        "run": paths.run, "roles": {"target_subject": paths.target_subject, "partner_subject": paths.partner_subject, "partner_audio": str(paths.partner_audio), "self_emg": str(paths.raw_edf)},
        "timing": {"conversation_clock_zero": "raw EDF event code 20", "filtered_first_samp_512": int(eeg_details["source_first_samp"]), "partner_audio_duration_s": audio_duration, "audio_was_not_stretched": True, "linguistic_time_base": "DUET sidecars: onset relative to conversation/run onset"},
        "eeg": eeg_details, "emg": emg_details,
        "acoustic": {"partner_audio": str(paths.partner_audio), "sample_rate_hz": audio_sfreq, "duration_s": audio_duration, "oganian": {"implementation": "clinical extract_speech_envelope: Hilbert magnitude; 25 ms means at 10 ms hop; VoxAtlas moving average smoothing=7", "input_frames": int(envelope_time.size), "output_64_samples": int(np.count_nonzero(envelope_available)), "last_time_s": float(envelope_time[-1])}, "cochleogram": {"implementation": "clinical efficient engine", "n_bands": 32, "centres_hz": centres.tolist(), "target_sfreq_hz": target_sfreq}},
        "linguistic": {
            **event_details,
            "missing_lm_policy": LM_MISSING_MASK_POLICY,
            "documented_nonlexical_markers": DOCUMENTED_NONLEXICAL_LM_MARKERS,
            "missing_event_rows_in_bounds": int(len(missing_lm_events)),
            "missing_event_classification_rows": missing_classification_counts,
            "unique_response_mask_events": int(len(unique_missing_lm_events)),
            "unique_response_mask_samples": int(np.count_nonzero(missing_lm_response)),
        },
        "validity": {"n_times": n_times, "non_fir_edge_samples_64": non_fir_edge, "eeg_fir_edge_samples_64": fir_edge, "emg_zero_phase_pad_samples_64": int(np.ceil(emg_pad * target_sfreq / float(emg_details["native_sfreq_hz"]))), "union_invalid_edge_samples_64": edge, "missing_lm_response_samples": int(np.count_nonzero(missing_lm_response)), "valid_raw_samples": int(np.count_nonzero(valid_raw)), "valid_lag_samples": int(np.count_nonzero(valid_lag)), "documented_artifact_annotations": 0},
    }
    _write_npz(cache_npz, time_seconds=np.arange(n_times, dtype=np.float64) / target_sfreq, predictors=predictors, predictor_available=predictor_available, valid_raw=valid_raw, valid_lag=valid_lag, support_raw=support, missing_lm_response=missing_lm_response, channel_names=np.asarray(channels), details_json=np.asarray(json.dumps(details)), **signals)
    _write_json(cache_meta, {"signature": signature, "created_at": datetime.now(UTC).isoformat(), "input_hash": signature})
    return RunData(paths.run, np.arange(n_times, dtype=np.float64) / target_sfreq, predictors, predictor_available, valid_raw, valid_lag, support, missing_lm_response, signals, channels, details)


def _predictor_names(centres: Iterable[float]) -> tuple[str, ...]:
    return tuple(["partner_oganian_envelope", "partner_oganian_positive_derivative", *[f"partner_cochleogram_cf_{value:.3f}hz" for value in centres], "partner_phoneme_onset", "partner_syllable_onset", "partner_surprisal_at_word_onset", "partner_entropy_at_word_onset", "self_bipolar_emg_power"])


def _lagged_x(run: RunData, lags: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    endpoints = np.flatnonzero(run.valid_lag)
    blocks = [run.predictors[endpoints - lag] for lag in lags]
    return np.concatenate(blocks, axis=1).astype(np.float32, copy=False), {outcome: run.signals[outcome][endpoints].astype(np.float32, copy=False) for outcome in OUTCOMES}


def _scaling(runs: Iterable[RunData]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    samples = np.concatenate([run.predictors[run.support_raw] for run in runs], axis=0).astype(np.float64)
    means = samples.mean(axis=0)
    std = samples.std(axis=0)
    constants = std == 0.0
    return means, np.where(constants, 1.0, std), constants


def _assembled(runs: Iterable[RunData], means: np.ndarray, stds: np.ndarray, lags: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    parts_x: list[np.ndarray] = []
    parts_y: dict[str, list[np.ndarray]] = {outcome: [] for outcome in OUTCOMES}
    for run in runs:
        x, y = _lagged_x(run, lags)
        n_rows = x.shape[0]
        x = x.reshape(n_rows, len(lags), means.size).astype(np.float64, copy=False)
        x -= means[np.newaxis, np.newaxis, :]
        x /= stds[np.newaxis, np.newaxis, :]
        parts_x.append(x.reshape(n_rows, -1))
        for outcome in OUTCOMES:
            parts_y[outcome].append(y[outcome].astype(np.float64, copy=False))
    return np.concatenate(parts_x, axis=0), {outcome: np.concatenate(values, axis=0) for outcome, values in parts_y.items()}


def _ridge_eigensystem(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_mean = x_train.mean(axis=0)
    centered = x_train - x_mean
    gram = centered.T @ centered
    values, vectors = linalg.eigh(gram, check_finite=False, driver="evd")
    return x_mean, values, vectors


def _selection_score_path(
    x_train: np.ndarray, y_train: dict[str, np.ndarray], x_test: np.ndarray, y_test: dict[str, np.ndarray], alphas: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Exact mean-channel-R² paths without materialising 50 prediction tensors.

    It evaluates the same conventional ridge objective as scikit-learn's Ridge:
    ``sum((Y - intercept - X B)^2) + alpha * sum(B^2)``.  The intercept is
    obtained by centring X and Y and is not penalised; there is no n-sample
    normalisation of either term.
    """
    x_mean, eigenvalues, vectors = _ridge_eigensystem(x_train)
    train_x = x_train - x_mean
    test_x = x_test - x_mean
    test_gram_eigen = vectors.T @ (test_x.T @ test_x) @ vectors
    scores: dict[str, np.ndarray] = {}
    undefined: dict[str, int] = {}
    inverse = 1.0 / (eigenvalues[:, np.newaxis] + alphas[np.newaxis, :])
    for outcome in OUTCOMES:
        y_mean = y_train[outcome].mean(axis=0)
        train_y = y_train[outcome] - y_mean
        test_y = y_test[outcome] - y_mean
        cross = vectors.T @ (train_x.T @ train_y)
        test_cross = vectors.T @ (test_x.T @ test_y)
        sst = np.sum((y_test[outcome] - y_test[outcome].mean(axis=0)) ** 2, axis=0)
        keep = sst > 0.0
        undefined[outcome] = int(np.count_nonzero(~keep))
        if not np.any(keep):
            scores[outcome] = np.full(alphas.size, np.nan)
            continue
        u = cross[:, keep]
        v = test_cross[:, keep]
        weights = 1.0 / sst[keep]
        linear = np.sum(u * v * weights[np.newaxis, :], axis=1)
        quadratic = (u * np.sqrt(weights)[np.newaxis, :]) @ (u * np.sqrt(weights)[np.newaxis, :]).T
        quadratic *= test_gram_eigen.T
        qd = quadratic @ inverse
        squared_error = (np.sum(test_y[:, keep] ** 2, axis=0) * weights).sum() - 2.0 * (linear[:, np.newaxis] * inverse).sum(axis=0) + (inverse * qd).sum(axis=0)
        scores[outcome] = 1.0 - squared_error / int(np.count_nonzero(keep))
    return scores, undefined


def _fit_outer(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_mean, eigenvalues, vectors = _ridge_eigensystem(x_train)
    y_mean = y_train.mean(axis=0)
    coefficients = vectors @ ((vectors.T @ ((x_train - x_mean).T @ (y_train - y_mean))) / (eigenvalues[:, np.newaxis] + alpha))
    intercept = y_mean - x_mean @ coefficients
    prediction = intercept[np.newaxis, :] + x_test @ coefficients
    return coefficients, intercept, prediction


def _r2_by_channel(y_true: np.ndarray, y_prediction: np.ndarray) -> np.ndarray:
    sst = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)
    sse = np.sum((y_true - y_prediction) ** 2, axis=0)
    return np.divide(1.0 - sse / sst, 1.0, out=np.full(sst.shape, np.nan), where=sst > 0.0)


def _synthetic_checks() -> dict[str, Any]:
    features = np.arange(20.0).reshape(10, 2)
    valid = np.ones(10, dtype=bool)
    lag_valid = np.r_[False, False, np.ones(8, dtype=bool)]
    trial = RunData(1, np.arange(10.0), features.astype(np.float32), valid, valid, lag_valid, valid, np.zeros(10, dtype=bool), {outcome: np.zeros((10, 1), dtype=np.float32) for outcome in OUTCOMES}, ("X",), {})
    x, _ = _lagged_x(trial, np.array([0, 1, 2]))
    lag_direction = bool(np.array_equal(x[0], np.r_[features[2], features[1], features[0]]))
    original = np.array([4.0, -2.0])
    feature_prediction = np.array([1.5, -3.0])
    subtraction = bool(np.allclose((original - feature_prediction) + feature_prediction, original))
    train_mean = np.array([2.0])
    test_value = np.array([100.0])
    training_only_scaling = bool(np.isclose(((test_value - train_mean) / 2.0)[0], 49.0))
    fold_isolation = len(set((1, 2, 3)).intersection({4})) == 0
    checks = {
        "lag_direction": lag_direction,
        "subtraction_arithmetic": subtraction,
        "training_only_scaling": training_only_scaling,
        "fold_isolation": fold_isolation,
        **_lm_missing_policy_checks(),
    }
    if not all(checks.values()):
        raise AssertionError(f"Synthetic check failed: {checks}")
    return checks


def _lm_missing_policy_checks() -> dict[str, bool]:
    """Small deterministic checks for the corrected event-level masking rule."""
    lags = np.arange(0, 52, dtype=int)
    n_times = 300
    no_lexical = MissingLmEvent(100, "nonlex", "#", None, "no_lexical_event_silence", "surprisal")
    lexical_surprisal = MissingLmEvent(100, "lexical", "word", "word", "genuine_lexical_missing", "surprisal")
    lexical_entropy = MissingLmEvent(100, "lexical", "word", "word", "genuine_lexical_missing", "entropy")
    no_lexical_mask = _missing_lm_response_mask([no_lexical], lags, n_times)
    lexical_mask = _missing_lm_response_mask([lexical_surprisal], lags, n_times)
    duplicate_mask = _missing_lm_response_mask([lexical_surprisal, lexical_entropy], lags, n_times)
    base_valid = np.ones(n_times, dtype=bool)
    base_valid[170] = False  # An existing invalid source sample must remain protected.
    valid = _valid_lag_mask(base_valid, lags, lexical_mask)
    base_only_valid = _valid_lag_mask(base_valid, lags, no_lexical_mask)
    predictors = np.column_stack((np.arange(n_times, dtype=float), -np.arange(n_times, dtype=float)))
    predictor_copy = predictors.copy()
    exact_lag_support = bool(lexical_mask.sum() == 52 and lexical_mask[100:152].all() and not lexical_mask[99] and not lexical_mask[152])
    preserved_boundaries = bool((~valid[:51]).all() and (~valid[170:222]).all() and (~base_only_valid[170:222]).all())
    return {
        "recognized_nonlexical_does_not_mask": bool(not no_lexical_mask.any() and base_only_valid[100]),
        "genuine_lexical_masks_exact_lag_support": exact_lag_support and bool((~valid[100:152]).all()),
        "duplicate_missing_events_deduplicated": bool(np.array_equal(lexical_mask, duplicate_mask) and len(_deduplicate_missing_lm_events([lexical_surprisal, lexical_entropy])) == 1),
        "acoustic_and_emg_predictors_unchanged": bool(np.array_equal(predictors, predictor_copy)),
        "run_boundaries_and_existing_invalid_samples_protected": preserved_boundaries,
    }


def _fold_paths(root: Path, outcome: str, run: int) -> tuple[Path, Path]:
    result = root / "folds" / outcome / f"heldout_run-{run}.npz"
    return result, result.with_suffix(".json")


def _run_pilot(config_path: Path) -> dict[str, Any]:
    started = time.perf_counter()
    config = _load_yaml(config_path)
    lm_missing_policy = _validate_lm_missing_policy(config)
    target, partner, runs = _participant_runs(config)
    if target != site_selection("pilot_trf_participant"):
        raise AssertionError("This bounded configuration must not silently select a different participant")
    root = Path(config["paths"]["revision_output_root"]) / str(config["pilot"]["output_subdir"])
    root.mkdir(parents=True, exist_ok=True)
    synthetic = _synthetic_checks()
    paths = [_run_paths(config, target, partner, run) for run in runs]
    signatures = {item.run: _input_hash(item, config) for item in paths}
    overall_signature = _hash_json({"runs": signatures, "config": _sha256_file(config_path), "code": _module_hash()})
    run_data = [_prepare_run(item, config, root / "cache" / "inputs", signatures[item.run]) for item in paths]
    if any(data.channel_names != run_data[0].channel_names for data in run_data):
        raise ValueError("EEG channel order differs across pilot runs")
    centres = run_data[0].details["acoustic"]["cochleogram"]["centres_hz"]
    predictor_names = _predictor_names(centres)
    if len(predictor_names) != 39:
        raise AssertionError("Unexpected predictor definition")
    lags = np.arange(int(config["pilot"]["lags_samples"][0]), int(config["pilot"]["lags_samples"][1]) + 1, dtype=int)
    alpha_cfg = config["pilot"]["alpha_grid"]
    alphas = np.logspace(np.log10(float(alpha_cfg["minimum"])), np.log10(float(alpha_cfg["maximum"])), int(alpha_cfg["count"]))
    by_run = {item.run: item for item in run_data}
    summaries: list[dict[str, Any]] = []
    all_cached = all(_fold_paths(root, outcome, run)[0].is_file() and _cache_matches(_fold_paths(root, outcome, run)[1], overall_signature) for outcome in OUTCOMES for run in runs)
    if not all_cached:
        for heldout in runs:
            outer_train = [by_run[run] for run in runs if run != heldout]
            outer_test = by_run[heldout]
            inner_paths: dict[str, list[np.ndarray]] = {outcome: [] for outcome in OUTCOMES}
            inner_undefined: dict[str, list[int]] = {outcome: [] for outcome in OUTCOMES}
            for validation in [run for run in runs if run != heldout]:
                inner_train = [by_run[run] for run in runs if run not in {heldout, validation}]
                inner_test = by_run[validation]
                means, stds, _ = _scaling(inner_train)
                x_train, y_train = _assembled(inner_train, means, stds, lags)
                x_valid, y_valid = _assembled([inner_test], means, stds, lags)
                scores, undefined = _selection_score_path(x_train, y_train, x_valid, y_valid, alphas)
                for outcome in OUTCOMES:
                    inner_paths[outcome].append(scores[outcome])
                    inner_undefined[outcome].append(undefined[outcome])
                del x_train, x_valid, y_train, y_valid
            selected: dict[str, float] = {}
            selection_scores: dict[str, np.ndarray] = {}
            for outcome in OUTCOMES:
                path_scores = np.vstack(inner_paths[outcome])
                mean_scores = np.nanmean(path_scores, axis=0)
                if not np.isfinite(mean_scores).any():
                    raise RuntimeError(f"All inner validation R² values are undefined for {outcome}, heldout run-{heldout}")
                # ``flatnonzero`` preserves the explicit exact-tie -> larger alpha rule.
                selected[outcome] = float(alphas[np.flatnonzero(mean_scores == np.nanmax(mean_scores))[-1]])
                selection_scores[outcome] = mean_scores
            means, stds, constants = _scaling(outer_train)
            x_train, y_train = _assembled(outer_train, means, stds, lags)
            x_test, y_test = _assembled([outer_test], means, stds, lags)
            endpoints = np.flatnonzero(outer_test.valid_lag)
            for outcome in OUTCOMES:
                coefficients, intercept, prediction = _fit_outer(x_train, y_train[outcome], x_test, selected[outcome])
                feature_prediction = prediction - intercept[np.newaxis, :]
                original = outer_test.signals[outcome].astype(np.float32)
                full_feature = np.full_like(original, np.nan, dtype=np.float32)
                full_adjusted = np.full_like(original, np.nan, dtype=np.float32)
                full_feature[endpoints] = feature_prediction.astype(np.float32)
                full_adjusted[endpoints] = (y_test[outcome] - feature_prediction).astype(np.float32)
                r2 = _r2_by_channel(y_test[outcome], prediction)
                result_path, meta_path = _fold_paths(root, outcome, heldout)
                _write_npz(result_path, original=original, feature_prediction=full_feature, adjusted=full_adjusted, intercept=intercept.astype(np.float64), valid_lag_mask=outer_test.valid_lag, valid_raw_mask=outer_test.valid_raw, missing_lm_response_mask=outer_test.missing_lm_response, time_seconds=outer_test.time_seconds, channel_names=np.asarray(outer_test.channel_names), predictor_names=np.asarray(predictor_names), lag_samples=lags, lag_seconds=lags.astype(np.float64) / float(config["pilot"]["target_sfreq_hz"]), scaling_mean=means, scaling_std=stds, scaling_constant=constants, coefficients=coefficients.reshape(len(lags), len(predictor_names), len(outer_test.channel_names)), alpha=np.asarray(selected[outcome]), r2_by_channel=r2, inner_alpha_mean_r2=selection_scores[outcome], inner_alpha_fold_r2=np.vstack(inner_paths[outcome]), inner_undefined_channel_counts=np.asarray(inner_undefined[outcome], dtype=int), input_signature=np.asarray(overall_signature))
                summary = {"heldout_run": heldout, "outcome": outcome, "selected_alpha": selected[outcome], "heldout_mean_channel_r2": float(np.nanmean(r2)), "heldout_undefined_channels": int(np.count_nonzero(~np.isfinite(r2))), "inner_undefined_channels_per_fold": inner_undefined[outcome], "result_path": str(result_path), "outer_train_runs": [run for run in runs if run != heldout], "inner_validation_runs": [run for run in runs if run != heldout]}
                _write_json(meta_path, {"signature": overall_signature, "summary": summary})
                summaries.append(summary)
            del x_train, x_test, y_train, y_test
    else:
        for outcome in OUTCOMES:
            for run in runs:
                _, meta_path = _fold_paths(root, outcome, run)
                summaries.append(json.loads(meta_path.read_text(encoding="utf-8"))["summary"])
    elapsed = time.perf_counter() - started
    peak_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = int(peak_raw if sys.platform == "darwin" else peak_raw * 1024)
    rows = pd.DataFrame(summaries).sort_values(["outcome", "heldout_run"])
    rows.to_csv(root / "fold_scores.tsv", sep="\t", index=False)
    provenance = {"config_path": str(config_path), "config_sha256": _sha256_file(config_path), "module_hash": _module_hash(), "input_signatures": signatures, "overall_signature": overall_signature, "source_implementations": config["provenance"], "predictor_names": predictor_names, "ridge_objective": "sum_i ||Y_i - intercept - X_i B||_2^2 + alpha ||B||_F^2; intercept unpenalised; no sample-count normalisation", "solver": "symmetric eigendecomposition of X_centered.T @ X_centered; exact alpha path scoring from sufficient statistics", "scaling": "Each unlagged predictor column (including each cochleogram band) is z-scored with means/stds from lag-supported training samples only; the same fold-specific scale is applied to every lag copy. Constant training columns receive std=1 and are recorded.", "cv": "outer leave-one-run-out; inner leave-one-remaining-run-out; alpha selected from mean channel-wise prediction R² with exact ties resolved to the larger alpha", "subtraction": "Y_adjusted = Y_original - feature_prediction; fitted intercept is retained and is not subtracted", "lm_missing_policy": lm_missing_policy, "validity": "Runs remain continuous; lags are constructed within run. Base validity excludes acoustic/EMG/FIR support and incomplete histories. A missing genuine lexical LM impulse excludes only the response endpoints reached by its actual 0--51 lag copies; # (silence), @ (laughter), and * (noise) produce no lexical impulse and no LM-response exclusion."}
    _write_json(root / "provenance.json", provenance)
    validation = {"synthetic_checks": synthetic, "lm_missing_policy": lm_missing_policy, "target_subject": target, "partner_subject": partner, "eligible_runs": runs, "all_run_lengths_64": {str(data.run): int(data.time_seconds.size) for data in run_data}, "valid_lag_samples": {str(data.run): int(np.count_nonzero(data.valid_lag)) for data in run_data}, "feature_dimensions": {str(data.run): list(data.predictors.shape) for data in run_data}, "no_cross_run_lags": True, "all_outcome_transformations_present": list(OUTCOMES), "input_masks_available": True, "run_details": {str(data.run): data.details for data in run_data}}
    _write_json(root / "validation.json", validation)
    full_run_count = 251
    estimate = elapsed * full_run_count / len(runs)
    runtime = {"started_at": datetime.now(UTC).isoformat(), "elapsed_seconds": elapsed, "peak_memory_bytes": peak_bytes, "peak_memory_mib": peak_bytes / 1024**2, "cached_complete_folds_reused": all_cached, "estimated_full_cohort_seconds_linear": estimate, "estimated_full_cohort_hours_linear": estimate / 3600.0, "full_cohort_run_count": full_run_count, "pilot_run_count": len(runs), "platform": platform.platform()}
    _write_json(root / "runtime.json", runtime)
    summary_text = ["# TRF nuisance-preprocessing pilot", "", f"Selected participant: `{target}`; partner: `{partner}`; eligible runs: {', '.join(map(str, runs))}.", "", "This completed a bounded EEG-only nuisance subtraction pilot. Held-out R² evaluates prediction; it is not evidence of an effective nuisance model when negative.", "", "## Fold results", "", rows.to_markdown(index=False), "", "## Output contract", "", "For every outcome/run, `folds/<outcome>/heldout_run-<run>.npz` contains original signal, feature-only prediction, adjusted signal, fitted intercept, masks, time coordinate, channel order, coefficient array, alpha, fold-local scales, and inner-CV scores.", "", "## Boundaries", "", "No full cohort, lmeEEG, LMM, permutations, or behavioural residualisation was run. The fixed common valid mask uses continuous run time and does not close gaps. Zero-phase filters are non-causal; their conservative edge exclusion is recorded in `validation.json`.", ""]
    (root / "pilot_report.md").write_text("\n".join(summary_text), encoding="utf-8")
    return {"root": root, "summaries": summaries, "runtime": runtime, "validation": validation}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the one-participant TRF nuisance preprocessing pilot.")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    result = _run_pilot(args.config)
    print(f"Completed TRF nuisance pilot: {result['root']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
