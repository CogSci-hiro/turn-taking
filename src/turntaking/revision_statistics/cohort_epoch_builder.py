"""Approved Section 1 cohort epoch builder for the exploratory Stream D handoff.

The builder is intentionally isolated from shared workflow entrypoints. It
consumes an explicit, version-locked manifest of refitted TRF outputs, applies
one artifact decision per event, and writes aligned original/adjusted arrays.
It performs no EEG inference.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import h5py
import numpy as np
import pandas as pd
import yaml


SIGNALS = ("erp_voltage", "log_alpha_power", "log_beta_power")
REQUIRED_EVENT_COLUMNS = (
    "event_id",
    "subject_id",
    "dyad_id",
    "run",
    "time_within_run",
    "latency",
    "self_duration",
    "log_self_duration",
    "log_other_duration",
    "eligibility_status",
)
REQUIRED_TRF_ARRAYS = (
    "original",
    "adjusted",
    "valid_lag_mask",
    "valid_raw_mask",
    "missing_lm_response_mask",
    "time_seconds",
    "channel_names",
)
ARTIFACT_COVERAGE_REASON = "artifact_detection_coverage_missing_minus2_to_0"
ARTIFACT_REASON = "original_512hz_voltage_ptp_strictly_gt_100uv_minus2_to_0"


class CohortInputsPending(RuntimeError):
    """Raised before output creation when version-locked cohort inputs are absent."""


@dataclass(frozen=True)
class ApprovedEpochPolicy:
    stored_sfreq_hz: float = 64.0
    stored_first_offset: int = -141
    stored_last_offset: int = 32
    statistical_start_s: float = -2.0
    statistical_stop_s: float = 0.0
    artifact_sfreq_hz: float = 512.0
    artifact_start_s: float = -2.0
    artifact_stop_s: float = 0.0
    artifact_threshold_volts: float = 100e-6

    @property
    def stored_offsets(self) -> np.ndarray:
        return np.arange(
            self.stored_first_offset, self.stored_last_offset + 1, dtype=np.int64
        )

    @property
    def stored_time_seconds(self) -> np.ndarray:
        return self.stored_offsets.astype(float) / self.stored_sfreq_hz

    @property
    def statistical_mask(self) -> np.ndarray:
        times = self.stored_time_seconds
        return (times >= self.statistical_start_s) & (times < self.statistical_stop_s)

    @property
    def artifact_offsets(self) -> np.ndarray:
        first = int(np.rint(self.artifact_start_s * self.artifact_sfreq_hz))
        stop = int(np.rint(self.artifact_stop_s * self.artifact_sfreq_hz))
        return np.arange(first, stop, dtype=np.int64)

    def validate(self) -> None:
        if self.stored_sfreq_hz != 64.0:
            raise ValueError("Approved stored rate is exactly 64 Hz")
        if (self.stored_first_offset, self.stored_last_offset) != (-141, 32):
            raise ValueError("Approved stored offsets are exactly -141..32")
        if self.stored_offsets.size != 174:
            raise ValueError("Approved stored grid must contain 174 samples")
        if not np.array_equal(
            self.stored_time_seconds[[0, -1]], np.asarray([-2.203125, 0.5])
        ):
            raise ValueError("Approved stored endpoints are -2.203125 and +0.5 s")
        if (self.statistical_start_s, self.statistical_stop_s) != (-2.0, 0.0):
            raise ValueError("Approved statistical interval is exactly [-2, 0) s")
        expected_stat_offsets = np.arange(-128, 0)
        if not np.array_equal(
            self.stored_offsets[self.statistical_mask], expected_stat_offsets
        ):
            raise ValueError("Statistical mask must select offsets -128..-1")
        if self.artifact_sfreq_hz != 512.0:
            raise ValueError("Approved artifact source rate is exactly 512 Hz")
        if not np.array_equal(self.artifact_offsets, np.arange(-1024, 0)):
            raise ValueError("Artifact window must select 512-Hz offsets -1024..-1")
        if self.artifact_threshold_volts != 100e-6:
            raise ValueError("Approved artifact threshold is exactly 100 microvolts")


@dataclass(frozen=True)
class ContinuousRun:
    subject_id: str
    run: int
    time_seconds: np.ndarray
    channel_names: tuple[str, ...]
    original: np.ndarray  # signal x sample x channel
    adjusted: np.ndarray
    valid_lag_mask: np.ndarray  # signal x sample
    valid_raw_mask: np.ndarray
    missing_lm_response_mask: np.ndarray
    source_paths: tuple[Path, ...]


@dataclass(frozen=True)
class ArtifactRun:
    data_volts: np.ndarray  # EEG channel x sample; all EEG channels included
    channel_names: tuple[str, ...]
    sfreq_hz: float
    path: Path


@dataclass(frozen=True)
class EventWindow:
    original: np.ndarray  # signal x channel x stored-time
    adjusted: np.ndarray
    valid_lag_mask: np.ndarray  # signal x stored-time
    valid_raw_mask: np.ndarray
    missing_lm_response_mask: np.ndarray
    sample_time_seconds: np.ndarray
    stored_coverage: np.ndarray


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def policy_from_config(config: Mapping[str, Any]) -> ApprovedEpochPolicy:
    stored = config["stored_grid"]
    statistical = config["statistical_mask"]
    artifact = config["artifact_rejection"]
    if config.get("baseline_correction") is not False:
        raise ValueError("baseline_correction must be false")
    if config.get("epoch_detrending") is not False:
        raise ValueError("epoch_detrending must be false")
    if artifact.get("detection_baseline") is not None:
        raise ValueError("artifact detection baseline must be null")
    if artifact.get("detection_detrend") is not None:
        raise ValueError("artifact detection detrend must be null")
    if artifact.get("comparison") != "strictly_greater_than":
        raise ValueError("artifact comparison must be strictly_greater_than")
    if artifact.get("source") != "original_cleaned_512hz_voltage":
        raise ValueError("artifact source must be original_cleaned_512hz_voltage")
    if artifact.get("channels") != "all_eeg_channels":
        raise ValueError("artifact detection must inspect all EEG channels")
    policy = ApprovedEpochPolicy(
        stored_sfreq_hz=float(stored["sfreq_hz"]),
        stored_first_offset=int(stored["first_offset"]),
        stored_last_offset=int(stored["last_offset"]),
        statistical_start_s=float(statistical["start_s"]),
        statistical_stop_s=float(statistical["stop_s"]),
        artifact_sfreq_hz=float(artifact["input_sfreq_hz"]),
        artifact_start_s=float(artifact["start_s"]),
        artifact_stop_s=float(artifact["stop_s"]),
        artifact_threshold_volts=float(artifact["threshold_volts"]),
    )
    policy.validate()
    return policy


def validate_input_manifest(manifest: Mapping[str, Any]) -> None:
    problems: list[str] = []
    if manifest.get("status") != "ready":
        problems.append("status is not ready")
    versions = manifest.get("versions", {})
    for name in ("feature_version", "trf_feature_version", "trf_output_version"):
        if not isinstance(versions.get(name), str) or not versions[name].strip():
            problems.append(f"versions.{name} is absent")
    if versions.get("feature_version") != versions.get("trf_feature_version"):
        problems.append("regenerated feature and TRF feature versions differ")
    paths = manifest.get("paths", {})
    for name in (
        "master_event_table",
        "trf_run_manifest_csv",
        "artifact_run_manifest_csv",
    ):
        value = paths.get(name)
        if not isinstance(value, str) or not value.strip() or not Path(value).is_file():
            problems.append(f"paths.{name} is not an existing file")
    if problems:
        raise CohortInputsPending(
            "Cohort inputs are pending:\n- " + "\n- ".join(problems)
        )


def _validated_events(path: Path) -> pd.DataFrame:
    events = pd.read_csv(path)
    missing = sorted(set(REQUIRED_EVENT_COLUMNS).difference(events.columns))
    if missing:
        raise ValueError(f"Master event table lacks columns: {missing}")
    if events["event_id"].duplicated().any():
        raise ValueError("Master event IDs are not unique")
    events = events.copy()
    events["run"] = pd.to_numeric(events["run"], errors="raise").astype(int)
    return events


def _selection_reasons(row: pd.Series, config: Mapping[str, Any]) -> list[str]:
    selection = config["event_selection"]
    reasons: list[str] = []
    if row["eligibility_status"] != selection["required_master_status"]:
        reasons.append(f"master_eligibility:{row['eligibility_status']}")
    latency = float(row["latency"])
    if not np.isfinite(latency):
        reasons.append("latency_missing")
    elif not (
        float(selection["min_latency_s"]) < latency < float(selection["max_latency_s"])
    ):
        reasons.append("latency_outside_open_interval")
    duration = float(row["self_duration"])
    if not np.isfinite(duration):
        reasons.append("self_duration_missing")
    elif not duration > float(selection["min_self_duration_s"]):
        reasons.append("self_duration_not_above_minimum")
    for name in ("log_self_duration", "log_other_duration", "time_within_run"):
        if not np.isfinite(float(row[name])):
            reasons.append(f"{name}_missing")
    return reasons


def load_continuous_run(
    subject_id: str,
    run: int,
    paths_by_signal: Mapping[str, Path],
    *,
    expected_sfreq_hz: float,
) -> ContinuousRun:
    originals: list[np.ndarray] = []
    adjusted: list[np.ndarray] = []
    lag_masks: list[np.ndarray] = []
    raw_masks: list[np.ndarray] = []
    missing_masks: list[np.ndarray] = []
    reference_time: np.ndarray | None = None
    reference_channels: tuple[str, ...] | None = None
    paths: list[Path] = []
    for signal in SIGNALS:
        path = Path(paths_by_signal[signal])
        paths.append(path)
        with np.load(path, allow_pickle=False) as stored:
            missing = sorted(set(REQUIRED_TRF_ARRAYS).difference(stored.files))
            if missing:
                raise ValueError(f"{path} lacks arrays: {missing}")
            original = np.asarray(stored["original"])
            signal_adjusted = np.asarray(stored["adjusted"])
            times = np.asarray(stored["time_seconds"], dtype=float)
            channels = tuple(str(item) for item in stored["channel_names"])
            if original.ndim != 2 or signal_adjusted.shape != original.shape:
                raise ValueError(f"{path} original/adjusted arrays are not aligned")
            expected_times = np.arange(len(times), dtype=float) / expected_sfreq_hz
            if not np.allclose(times, expected_times, rtol=0, atol=1e-10):
                raise ValueError(f"{path} is not on the approved 64-Hz run clock")
            if reference_time is None:
                reference_time = times
                reference_channels = channels
            elif (
                not np.array_equal(reference_time, times)
                or reference_channels != channels
            ):
                raise ValueError(f"{subject_id}/run-{run} signals do not share axes")
            originals.append(original)
            adjusted.append(signal_adjusted)
            lag_masks.append(np.asarray(stored["valid_lag_mask"], dtype=bool))
            raw_masks.append(np.asarray(stored["valid_raw_mask"], dtype=bool))
            missing_masks.append(
                np.asarray(stored["missing_lm_response_mask"], dtype=bool)
            )
    assert reference_time is not None and reference_channels is not None
    expected_mask_shape = (len(SIGNALS), len(reference_time))
    for label, values in (
        ("valid_lag_mask", lag_masks),
        ("valid_raw_mask", raw_masks),
        ("missing_lm_response_mask", missing_masks),
    ):
        if np.stack(values).shape != expected_mask_shape:
            raise ValueError(f"Malformed {label} for {subject_id}/run-{run}")
    return ContinuousRun(
        subject_id=subject_id,
        run=run,
        time_seconds=reference_time,
        channel_names=reference_channels,
        original=np.stack(originals),
        adjusted=np.stack(adjusted),
        valid_lag_mask=np.stack(lag_masks),
        valid_raw_mask=np.stack(raw_masks),
        missing_lm_response_mask=np.stack(missing_masks),
        source_paths=tuple(paths),
    )


def extract_event_window(
    continuous: ContinuousRun, *, center_sample: int, policy: ApprovedEpochPolicy
) -> EventWindow:
    offsets = policy.stored_offsets
    indices = center_sample + offsets
    coverage = (indices >= 0) & (indices < continuous.time_seconds.size)
    n_channels = len(continuous.channel_names)
    shape = (len(SIGNALS), n_channels, len(offsets))
    original = np.full(shape, np.nan, dtype=continuous.original.dtype)
    adjusted = np.full(shape, np.nan, dtype=continuous.adjusted.dtype)
    lag = np.zeros((len(SIGNALS), len(offsets)), dtype=bool)
    raw = np.zeros_like(lag)
    missing_lm = np.zeros_like(lag)
    sample_times = np.full(len(offsets), np.nan, dtype=float)
    if np.any(coverage):
        source = indices[coverage]
        original[:, :, coverage] = np.transpose(
            continuous.original[:, source, :], (0, 2, 1)
        )
        adjusted[:, :, coverage] = np.transpose(
            continuous.adjusted[:, source, :], (0, 2, 1)
        )
        lag[:, coverage] = continuous.valid_lag_mask[:, source]
        raw[:, coverage] = continuous.valid_raw_mask[:, source]
        missing_lm[:, coverage] = continuous.missing_lm_response_mask[:, source]
        sample_times[coverage] = continuous.time_seconds[source]
    for signal_index in range(len(SIGNALS)):
        original_invalid = ~raw[signal_index]
        adjusted_invalid = (
            original_invalid | ~lag[signal_index] | missing_lm[signal_index]
        )
        original[signal_index, :, original_invalid] = np.nan
        adjusted[signal_index, :, adjusted_invalid] = np.nan
    return EventWindow(
        original,
        adjusted,
        lag,
        raw,
        missing_lm,
        sample_times,
        coverage,
    )


def statistical_coverage_reasons(
    window: EventWindow, policy: ApprovedEpochPolicy
) -> list[str]:
    """Assess only the approved [-2, 0) samples; stored flanks do not gate."""

    mask = policy.statistical_mask
    reasons: list[str] = []
    if not window.stored_coverage[mask].all():
        reasons.append("statistical_window_outside_run_bounds")
    if not window.valid_raw_mask[:, mask].all():
        reasons.append("invalid_raw_sample_in_statistical_window")
    if not window.valid_lag_mask[:, mask].all():
        reasons.append("invalid_trf_lag_sample_in_statistical_window")
    if not np.isfinite(window.original[:, :, mask]).all():
        reasons.append("nonfinite_original_sample_in_statistical_window")
    if not np.isfinite(window.adjusted[:, :, mask]).all():
        reasons.append("missing_adjusted_sample_in_statistical_window")
    return reasons


def detect_artifact(
    artifact_run: ArtifactRun | None,
    *,
    center_sample: int,
    policy: ApprovedEpochPolicy,
) -> dict[str, Any]:
    """Apply raw PTP on all EEG channels over the half-open [-2, 0) window."""

    base = {
        "artifact_coverage_available": False,
        "artifact_coverage_reason": ARTIFACT_COVERAGE_REASON,
        "artifact_rejected": False,
        "artifact_reason": "",
        "maximum_channel_peak_to_peak_volts": np.nan,
        "maximum_channel_peak_to_peak_microvolts": np.nan,
        "offending_channels": "",
    }
    if artifact_run is None:
        return base
    if artifact_run.sfreq_hz != policy.artifact_sfreq_hz:
        raise ValueError("Artifact source is not on the approved 512-Hz grid")
    indices = center_sample + policy.artifact_offsets
    if not (
        (indices >= 0).all() and (indices < artifact_run.data_volts.shape[1]).all()
    ):
        return base
    epoch = artifact_run.data_volts[:, indices]
    if not np.isfinite(epoch).all():
        return base
    peak_to_peak = np.ptp(epoch, axis=1)
    offending = np.flatnonzero(peak_to_peak > policy.artifact_threshold_volts)
    maximum = float(np.max(peak_to_peak))
    return {
        "artifact_coverage_available": True,
        "artifact_coverage_reason": "",
        "artifact_rejected": bool(offending.size),
        "artifact_reason": ARTIFACT_REASON if offending.size else "",
        "maximum_channel_peak_to_peak_volts": maximum,
        "maximum_channel_peak_to_peak_microvolts": maximum * 1e6,
        "offending_channels": " | ".join(
            artifact_run.channel_names[index] for index in offending
        ),
    }


def load_artifact_run(path: Path, *, expected_sfreq_hz: float) -> ArtifactRun:
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    import mne

    raw = mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
    picked = raw.copy().pick("eeg")
    sfreq = float(picked.info["sfreq"])
    if sfreq != expected_sfreq_hz:
        raise ValueError(f"Artifact source {path} is {sfreq:g} Hz, expected 512 Hz")
    if not picked.ch_names:
        raise ValueError(f"Artifact source {path} has no EEG channels")
    return ArtifactRun(
        data_volts=np.asarray(picked.get_data(), dtype=float),
        channel_names=tuple(picked.ch_names),
        sfreq_hz=sfreq,
        path=path,
    )


class PairedH5Writer:
    """Append aligned retained events to one compressed HDF5 container."""

    def __init__(
        self,
        path: Path,
        *,
        channel_names: Sequence[str],
        policy: ApprovedEpochPolicy,
    ) -> None:
        self.path = path
        self.handle = h5py.File(path, "w")
        self.n_events = 0
        n_channels = len(channel_names)
        n_times = len(policy.stored_offsets)
        data_chunks = (1, 1, n_channels, n_times)
        mask_chunks = (1, 16, n_times)
        self.original = self.handle.create_dataset(
            "original",
            shape=(len(SIGNALS), 0, n_channels, n_times),
            maxshape=(len(SIGNALS), None, n_channels, n_times),
            chunks=data_chunks,
            compression="lzf",
            dtype="f4",
        )
        self.adjusted = self.handle.create_dataset(
            "adjusted",
            shape=self.original.shape,
            maxshape=self.original.maxshape,
            chunks=data_chunks,
            compression="lzf",
            dtype="f4",
        )
        self.lag = self.handle.create_dataset(
            "valid_lag_mask",
            shape=(len(SIGNALS), 0, n_times),
            maxshape=(len(SIGNALS), None, n_times),
            chunks=mask_chunks,
            compression="lzf",
            dtype="?",
        )
        self.raw = self.handle.create_dataset(
            "valid_raw_mask",
            shape=self.lag.shape,
            maxshape=self.lag.maxshape,
            chunks=mask_chunks,
            compression="lzf",
            dtype="?",
        )
        self.missing = self.handle.create_dataset(
            "missing_lm_response_mask",
            shape=self.lag.shape,
            maxshape=self.lag.maxshape,
            chunks=mask_chunks,
            compression="lzf",
            dtype="?",
        )
        self.sample_times = self.handle.create_dataset(
            "sample_time_seconds",
            shape=(0, n_times),
            maxshape=(None, n_times),
            chunks=(16, n_times),
            compression="lzf",
            dtype="f8",
        )
        self.handle.create_dataset(
            "epoch_time_seconds", data=policy.stored_time_seconds
        )
        self.handle.create_dataset(
            "statistical_time_mask", data=policy.statistical_mask
        )
        string_dtype = h5py.string_dtype(encoding="utf-8")
        self.handle.create_dataset(
            "outcome_names", data=np.asarray(SIGNALS, dtype=object), dtype=string_dtype
        )
        self.handle.create_dataset(
            "channel_names",
            data=np.asarray(channel_names, dtype=object),
            dtype=string_dtype,
        )
        self.event_ids = self.handle.create_dataset(
            "event_ids",
            shape=(0,),
            maxshape=(None,),
            chunks=(128,),
            dtype=string_dtype,
        )

    def append(self, window: EventWindow, *, event_id: str = "") -> None:
        stop = self.n_events + 1
        for dataset in (self.original, self.adjusted):
            dataset.resize(stop, axis=1)
        for dataset in (self.lag, self.raw, self.missing):
            dataset.resize(stop, axis=1)
        self.sample_times.resize(stop, axis=0)
        self.event_ids.resize(stop, axis=0)
        self.original[:, self.n_events] = window.original.astype(np.float32, copy=False)
        self.adjusted[:, self.n_events] = window.adjusted.astype(np.float32, copy=False)
        self.lag[:, self.n_events] = window.valid_lag_mask
        self.raw[:, self.n_events] = window.valid_raw_mask
        self.missing[:, self.n_events] = window.missing_lm_response_mask
        self.sample_times[self.n_events] = window.sample_time_seconds
        self.event_ids[self.n_events] = event_id
        self.n_events = stop

    def close(self) -> None:
        self.handle.flush()
        self.handle.close()


def _trf_lookup(
    table: pd.DataFrame, manifest: Mapping[str, Any]
) -> dict[tuple[str, int], dict[str, Path]]:
    required = {
        "subject_id",
        "run",
        "signal",
        "heldout_path",
        "feature_version",
        "trf_output_version",
    }
    if not required.issubset(table.columns):
        raise ValueError(
            f"TRF manifest lacks columns: {sorted(required - set(table.columns))}"
        )
    versions = manifest["versions"]
    if set(table["feature_version"].astype(str)) != {versions["feature_version"]}:
        raise ValueError(
            "TRF manifest mixes or mismatches regenerated feature versions"
        )
    if set(table["trf_output_version"].astype(str)) != {versions["trf_output_version"]}:
        raise ValueError("TRF manifest mixes or mismatches TRF output versions")
    table = table.copy()
    table["run"] = pd.to_numeric(table["run"], errors="raise").astype(int)
    if table.duplicated(["subject_id", "run", "signal"]).any():
        raise ValueError("TRF manifest has duplicate subject/run/signal rows")
    lookup: dict[tuple[str, int], dict[str, Path]] = {}
    for (subject, run), group in table.groupby(["subject_id", "run"], sort=False):
        paths = {
            str(row.signal): Path(str(row.heldout_path)) for row in group.itertuples()
        }
        if set(paths) != set(SIGNALS):
            raise ValueError(
                f"{subject}/run-{run} does not have exactly the three signals"
            )
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise CohortInputsPending(
                "Missing refitted TRF files:\n- " + "\n- ".join(missing)
            )
        lookup[(str(subject), int(run))] = paths
    return lookup


def _artifact_lookup(table: pd.DataFrame) -> dict[tuple[str, int], Path | None]:
    required = {"subject_id", "run", "filtered_path"}
    if not required.issubset(table.columns):
        raise ValueError(
            f"Artifact manifest lacks columns: {sorted(required - set(table.columns))}"
        )
    table = table.copy()
    table["run"] = pd.to_numeric(table["run"], errors="raise").astype(int)
    if table.duplicated(["subject_id", "run"]).any():
        raise ValueError("Artifact manifest has duplicate subject/run rows")
    return {
        (str(row.subject_id), int(row.run)): (
            Path(str(row.filtered_path))
            if isinstance(row.filtered_path, str) and row.filtered_path
            else None
        )
        for row in table.itertuples()
    }


def _reason_text(reasons: Sequence[str]) -> str:
    return " | ".join(dict.fromkeys(reasons))


def build_cohort(config_path: Path) -> Path:
    """Build approved paired cohort arrays without running EEG inference."""

    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    policy = policy_from_config(config)
    manifest_path = Path(config["paths"]["input_manifest"]).resolve()
    manifest = load_yaml(manifest_path)
    validate_input_manifest(manifest)
    paths = {name: Path(value) for name, value in manifest["paths"].items()}

    expected = manifest.get("expected_sha256", {})
    for name, digest in expected.items():
        if sha256_file(paths[name]) != digest:
            raise ValueError(f"Input hash mismatch for {name}")

    events = _validated_events(paths["master_event_table"])
    trf_table = pd.read_csv(paths["trf_run_manifest_csv"])
    artifact_table = pd.read_csv(paths["artifact_run_manifest_csv"])
    trf_lookup = _trf_lookup(trf_table, manifest)
    artifact_lookup = _artifact_lookup(artifact_table)

    output_root = Path(config["paths"]["output_root"]).resolve()
    # Snakemake creates the parents of declared output files before running this stage.
    if output_root.exists() and (
        not output_root.is_dir() or any(output_root.iterdir())
    ):
        raise FileExistsError(f"Output path is not an empty directory: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(
        tempfile.mkdtemp(prefix=output_root.name + ".building-", dir=output_root.parent)
    )
    (temporary_root / "BUILD_INCOMPLETE").write_text("Cohort build in progress\n")

    selection_by_index = {
        index: _selection_reasons(row, config) for index, row in events.iterrows()
    }
    selected = events.loc[
        [not selection_by_index[index] for index in events.index]
    ].copy()
    retention_rows: list[dict[str, Any]] = []
    paired_rows: list[pd.Series] = []
    artifact_rows: list[dict[str, Any]] = []
    writer: PairedH5Writer | None = None
    channel_names: tuple[str, ...] | None = None
    input_hashes = {
        str(config_path): sha256_file(config_path),
        str(manifest_path): sha256_file(manifest_path),
        **{str(path): sha256_file(path) for path in paths.values()},
    }

    for index, row in events.iterrows():
        reasons = selection_by_index[index]
        if reasons:
            retention_rows.append(
                {
                    "event_id": str(row.event_id),
                    "subject_id": str(row.subject_id),
                    "dyad_id": str(row.dyad_id),
                    "run": int(row.run),
                    "selection_exclusion_reasons": _reason_text(reasons),
                    "statistical_coverage_exclusion_reasons": "",
                    "artifact_coverage_exclusion_reasons": "",
                    "artifact_exclusion_reasons": "",
                    "paired_order": pd.NA,
                    "retained": False,
                }
            )

    for (subject_id, run), run_events in selected.groupby(
        ["subject_id", "run"], sort=False
    ):
        key = (str(subject_id), int(run))
        if key not in trf_lookup:
            raise CohortInputsPending(
                f"No version-locked TRF entry for {subject_id}/run-{run}"
            )
        continuous = load_continuous_run(
            str(subject_id),
            int(run),
            trf_lookup[key],
            expected_sfreq_hz=policy.stored_sfreq_hz,
        )
        if channel_names is None:
            channel_names = continuous.channel_names
            writer = PairedH5Writer(
                temporary_root / "paired_epochs.h5",
                channel_names=channel_names,
                policy=policy,
            )
        elif channel_names != continuous.channel_names:
            raise ValueError(f"Channel order differs at {subject_id}/run-{run}")

        artifact_path = artifact_lookup.get(key)
        artifact_run = None
        if artifact_path is not None and artifact_path.is_file():
            artifact_run = load_artifact_run(
                artifact_path, expected_sfreq_hz=policy.artifact_sfreq_hz
            )
            input_hashes[str(artifact_path)] = sha256_file(artifact_path)
        for _, event in run_events.iterrows():
            center_64 = int(
                np.rint(float(event.time_within_run) * policy.stored_sfreq_hz)
            )
            center_512 = int(
                np.rint(float(event.time_within_run) * policy.artifact_sfreq_hz)
            )
            window = extract_event_window(
                continuous, center_sample=center_64, policy=policy
            )
            coverage_reasons = statistical_coverage_reasons(window, policy)
            artifact = detect_artifact(
                artifact_run, center_sample=center_512, policy=policy
            )
            artifact_rows.append(
                {
                    "event_id": str(event.event_id),
                    "subject_id": str(subject_id),
                    "run": int(run),
                    "artifact_source_path": ""
                    if artifact_path is None
                    else str(artifact_path),
                    "artifact_event_sample_index_512hz": center_512,
                    "artifact_first_offset": int(policy.artifact_offsets[0]),
                    "artifact_last_offset": int(policy.artifact_offsets[-1]),
                    **artifact,
                }
            )
            artifact_coverage_reasons = (
                []
                if artifact["artifact_coverage_available"]
                else [str(artifact["artifact_coverage_reason"])]
            )
            artifact_reasons = (
                [str(artifact["artifact_reason"])]
                if artifact["artifact_rejected"]
                else []
            )
            retained = not (
                coverage_reasons or artifact_coverage_reasons or artifact_reasons
            )
            retention_rows.append(
                {
                    "event_id": str(event.event_id),
                    "subject_id": str(subject_id),
                    "dyad_id": str(event.dyad_id),
                    "run": int(run),
                    "selection_exclusion_reasons": "",
                    "statistical_coverage_exclusion_reasons": _reason_text(
                        coverage_reasons
                    ),
                    "artifact_coverage_exclusion_reasons": _reason_text(
                        artifact_coverage_reasons
                    ),
                    "artifact_exclusion_reasons": _reason_text(artifact_reasons),
                    "paired_order": writer.n_events
                    if retained and writer is not None
                    else pd.NA,
                    "retained": retained,
                }
            )
            if retained:
                assert writer is not None
                writer.append(window, event_id=str(event.event_id))
                metadata_row = event.copy()
                metadata_row["interface_event_sample_index"] = center_64
                metadata_row["interface_mapped_sample_time_s"] = float(
                    continuous.time_seconds[center_64]
                )
                paired_rows.append(metadata_row)
        for path in continuous.source_paths:
            input_hashes[str(path)] = sha256_file(path)

    if writer is None:
        raise RuntimeError("No selected cohort events were available")
    writer.close()
    retention = (
        pd.DataFrame(retention_rows)
        .merge(
            events[["event_id"]].reset_index(names="master_order"),
            on="event_id",
            how="left",
        )
        .sort_values("master_order")
    )
    retention.drop(columns="master_order").to_csv(
        temporary_root / "trial_retention.csv", index=False
    )
    paired_metadata = pd.DataFrame(paired_rows).reset_index(drop=True)
    paired_metadata.to_csv(temporary_root / "paired_event_metadata.csv", index=False)
    pd.DataFrame(artifact_rows).to_csv(
        temporary_root / "artifact_decisions.csv", index=False
    )
    retention_counts = (
        retention.assign(
            selected=retention["selection_exclusion_reasons"].eq(""),
            statistical_coverage_excluded=retention[
                "statistical_coverage_exclusion_reasons"
            ].ne(""),
            artifact_coverage_excluded=retention[
                "artifact_coverage_exclusion_reasons"
            ].ne(""),
            artifact_excluded=retention["artifact_exclusion_reasons"].ne(""),
        )
        .groupby(["subject_id", "dyad_id", "run"], dropna=False, sort=True)
        .agg(
            master_events=("event_id", "size"),
            selection_candidates=("selected", "sum"),
            statistical_coverage_exclusions=("statistical_coverage_excluded", "sum"),
            artifact_coverage_exclusions=("artifact_coverage_excluded", "sum"),
            artifact_threshold_exclusions=("artifact_excluded", "sum"),
            retained_events=("retained", "sum"),
        )
        .reset_index()
    )
    retention_counts.to_csv(
        temporary_root / "retention_counts_by_participant_run.csv", index=False
    )
    reason_rows: list[dict[str, Any]] = []
    for column, stage in (
        ("selection_exclusion_reasons", "event_selection"),
        ("statistical_coverage_exclusion_reasons", "statistical_coverage"),
        ("artifact_coverage_exclusion_reasons", "artifact_coverage"),
        ("artifact_exclusion_reasons", "artifact_threshold"),
    ):
        for row in retention.loc[retention[column].ne("")].itertuples(index=False):
            for reason in str(getattr(row, column)).split(" | "):
                reason_rows.append(
                    {
                        "subject_id": row.subject_id,
                        "dyad_id": row.dyad_id,
                        "run": int(row.run),
                        "stage": stage,
                        "reason": reason,
                        "event_id": row.event_id,
                    }
                )
    reason_frame = pd.DataFrame(
        reason_rows,
        columns=["subject_id", "dyad_id", "run", "stage", "reason", "event_id"],
    )
    if reason_frame.empty:
        reason_counts = reason_frame.drop(columns="event_id").assign(count=pd.Series(dtype=int))
    else:
        reason_counts = (
            reason_frame.groupby(
                ["subject_id", "dyad_id", "run", "stage", "reason"],
                sort=True,
                dropna=False,
            )
            .size()
            .rename("count")
            .reset_index()
        )
    reason_counts.to_csv(
        temporary_root / "retention_exclusion_reason_counts.csv", index=False
    )
    participant_counts = (
        retention_counts.groupby(["subject_id", "dyad_id"], sort=True)
        .agg(
            runs=("run", "nunique"),
            master_events=("master_events", "sum"),
            selection_candidates=("selection_candidates", "sum"),
            retained_events=("retained_events", "sum"),
        )
        .reset_index()
    )
    zero_retained = participant_counts.loc[participant_counts["retained_events"] == 0]
    zero_retained.to_csv(
        temporary_root / "participants_zero_retained_events.csv", index=False
    )
    participant_counts.to_csv(
        temporary_root / "retention_counts_by_participant.csv", index=False
    )
    np.save(temporary_root / "statistical_time_mask.npy", policy.statistical_mask)

    schema = {
        "format": "HDF5",
        "axis_order": {
            "original": ["outcome", "event", "channel", "epoch_time"],
            "adjusted": ["outcome", "event", "channel", "epoch_time"],
            "valid_lag_mask": ["outcome", "event", "epoch_time"],
            "valid_raw_mask": ["outcome", "event", "epoch_time"],
            "missing_lm_response_mask": ["outcome", "event", "epoch_time"],
            "event_ids": ["event"],
        },
        "stored_grid": {
            "sfreq_hz": 64,
            "offsets": [-141, 32],
            "samples": 174,
            "endpoints_seconds": [-2.203125, 0.5],
        },
        "statistical_mask": {
            "rule": "-2 <= t < 0 seconds",
            "offsets": [-128, -1],
            "samples": 128,
            "identical_for_all_signals": True,
        },
        "outcome_names": list(SIGNALS),
        "channel_names": list(channel_names or ()),
        "baseline": None,
        "detrend": None,
        "invalid_outside_statistical_mask_policy": (
            "remain NaN/False in stored grid and do not alone exclude event"
        ),
        "unavailable_adjusted_policy": "never interpolate, zero-fill, or substitute original",
    }
    atomic_json(temporary_root / "schema.json", schema)

    counts = {
        "master_events": int(len(events)),
        "event_selection_candidates": int(len(selected)),
        "retained_paired_events": int(len(paired_metadata)),
        "artifact_detection_missing_coverage": int(
            sum(not row["artifact_coverage_available"] for row in artifact_rows)
        ),
        "artifact_threshold_rejections": int(
            sum(row["artifact_rejected"] for row in artifact_rows)
        ),
        "participants": int(participant_counts.shape[0]),
        "participants_with_zero_retained_events": int(zero_retained.shape[0]),
    }
    provenance = {
        "role": "approved_section1_cohort_arrays_for_stream_d",
        "created_at": datetime.now(UTC).isoformat(),
        "config": str(config_path),
        "input_manifest": str(manifest_path),
        "versions": manifest["versions"],
        "policy": asdict(policy),
        "counts": counts,
        "input_sha256": input_hashes,
        "builder_sha256": sha256_file(Path(__file__)),
        "platform": platform.platform(),
        "no_eeg_inference": True,
        "no_baseline": True,
        "no_detrend": True,
        "no_epoch_detrend": True,
        "no_artifact_detection_detrend": True,
        "no_additional_log_transform": True,
        "paired_exclusions_identical_across_signals_and_original_adjusted": True,
        "legacy_difference": (
            "Legacy MNE detection linearly detrended a detection-only copy over a "
            "different full epoch; approved detection uses raw original cleaned "
            "512-Hz voltage over the half-open [-2, 0) interval with no detrending."
        ),
    }
    atomic_json(temporary_root / "provenance.json", provenance)
    shutil.copy2(config_path, temporary_root / "approved_configuration.yaml")
    shutil.copy2(manifest_path, temporary_root / "source_input_manifest.yaml")

    report = "\n".join(
        [
            "# Approved Section 1 cohort array retention",
            "",
            "No EEG inference was run.",
            "",
            f"- Master events: {counts['master_events']}",
            f"- Event-selection candidates: {counts['event_selection_candidates']}",
            f"- Retained paired events: {counts['retained_paired_events']}",
            f"- Missing artifact-detection coverage: {counts['artifact_detection_missing_coverage']}",
            f"- Strict >100 µV artifact rejections: {counts['artifact_threshold_rejections']}",
            "- Stored grid: offsets -141..32 at 64 Hz (174 samples; -2.203125..+0.5 s).",
            "- Statistical coverage gate: offsets -128..-1, implementing -2 <= t < 0 s.",
            "- Invalid stored flank samples remain masked and do not alone reject events.",
            "- Artifact gate: all EEG channels, original cleaned 512-Hz voltage, offsets -1024..-1, raw peak-to-peak strictly >100 µV.",
            "- No baseline or detrending is applied, including during artifact detection.",
            "- One retained-event axis is shared by all three signals and original/adjusted arrays.",
            "- Missing adjusted values are never filled or substituted.",
            "",
        ]
    )
    (temporary_root / "trial_retention_report.md").write_text(report)

    handoff_paths = {
        "paired_epochs_h5": temporary_root / "paired_epochs.h5",
        "paired_event_metadata_csv": temporary_root / "paired_event_metadata.csv",
        "schema_json": temporary_root / "schema.json",
        "provenance_json": temporary_root / "provenance.json",
        "trial_retention_csv": temporary_root / "trial_retention.csv",
        "retention_counts_by_participant_run_csv": temporary_root
        / "retention_counts_by_participant_run.csv",
        "retention_exclusion_reason_counts_csv": temporary_root
        / "retention_exclusion_reason_counts.csv",
        "retention_counts_by_participant_csv": temporary_root
        / "retention_counts_by_participant.csv",
        "participants_zero_retained_events_csv": temporary_root
        / "participants_zero_retained_events.csv",
    }
    handoff = {
        "role": "cohort_analysis",
        "status": "analysis_ready",
        "versions": manifest["versions"],
        "paths": {
            name: str(output_root / path.name) for name, path in handoff_paths.items()
        },
        "expected_sha256": {
            name: sha256_file(path) for name, path in handoff_paths.items()
        },
        "arrays": {
            "signal_array": "adjusted",
            "outcome_names": list(SIGNALS),
        },
        "transform_policy": {
            "baseline_correction": False,
            "detrending": False,
            "additional_power_transform": False,
            "median_split": False,
        },
        "approvals": {
            "final_epoch_extent_approved": True,
            "statistical_time_masks_approved": True,
            "artifact_policy_approved": True,
            "cohort_inputs_complete": True,
            "regenerated_features_and_refitted_trfs_complete": True,
        },
        "approved_settings": {
            "epoch_nominal_extent_seconds": [-2.2, 0.5],
            "epoch_sampled_extent_seconds": [-2.203125, 0.5],
            "statistical_time_masks": {
                signal: {
                    "start_s": -2.0,
                    "stop_s": 0.0,
                    "interval": "left_closed_right_open",
                }
                for signal in SIGNALS
            },
            "artifact_policy": {
                "source": "original_cleaned_512hz_voltage",
                "window": "-2 <= t < 0",
                "threshold_volts": 0.0001,
                "comparison": "strictly_greater_than",
                "baseline": None,
                "detrend": None,
            },
        },
    }
    temporary_handoff = temporary_root / "stream_d_lmeeeg_input_manifest.yaml"
    temporary_handoff.write_text(yaml.safe_dump(handoff, sort_keys=False))
    (temporary_root / "BUILD_INCOMPLETE").unlink()
    os.replace(temporary_root, output_root)
    return output_root
