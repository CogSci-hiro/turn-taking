"""Exploratory subject-intercept lmeEEG analysis for Stream D.

This module deliberately does not share the full-LMM calibration machinery.
It implements the installed lmeEEG 0.3.4 workflow: node-wise random-intercept
fits, subtraction of fitted subject intercepts, partial OLS on the marginal EEG,
and within-subject row permutation of reduced-model residuals.  A thin joint
TFCE layer reuses one deterministic permutation schedule across every tested
effect and signal so that a single six-map correction family can be reported.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

from .lmeeeg_preliminary import fit_preliminary_lmeeeg


SIGNALS = ("erp_voltage", "log_alpha_power", "log_beta_power")
FIXED_TERMS = (
    "latency",
    "log_self_duration",
    "log_other_duration",
    "run",
    "time_within_run",
)
TESTED_TERMS = ("latency", "log_self_duration")
FORMULA = "y ~ " + " + ".join(FIXED_TERMS) + " + (1|subject_id)"
ROLE = "exploratory_provisional_subject_intercept_lmeeeg"


class ExploratoryReadinessError(RuntimeError):
    """Raised when an input is compatible but not approved for cohort analysis."""


@dataclass(frozen=True)
class ScalingConstant:
    mean: float
    standard_deviation: float
    ddof: int = 0


@dataclass(frozen=True)
class InputBundle:
    adjusted: np.ndarray
    metadata: pd.DataFrame
    outcome_names: tuple[str, ...]
    channel_names: tuple[str, ...]
    epoch_time_seconds: np.ndarray
    event_ids: tuple[str, ...]
    manifest: dict[str, Any]
    input_hashes: dict[str, str]


def load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return payload


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def validate_input_manifest(
    manifest: Mapping[str, Any], *, require_analysis_ready: bool
) -> list[str]:
    """Validate explicit data/version/settings declarations.

    Compatibility inspection permits a manifest labelled
    ``integration_smoke_only``.  Scientific execution requires every approval
    gate plus a cohort-ready status.
    """

    problems: list[str] = []
    if manifest.get("role") not in {"cohort_analysis", "integration_smoke_only"}:
        problems.append("role must be cohort_analysis or integration_smoke_only")

    versions = _require_mapping(manifest.get("versions"), "versions")
    required_versions = ("feature_version", "trf_feature_version", "trf_output_version")
    for name in required_versions:
        if not isinstance(versions.get(name), str) or not versions[name].strip():
            problems.append(f"versions.{name} must be a nonempty string")
    if versions.get("feature_version") != versions.get("trf_feature_version"):
        problems.append(
            "feature_version and trf_feature_version differ; historical and "
            "regenerated LM features must not be mixed"
        )

    paths = _require_mapping(manifest.get("paths"), "paths")
    required_paths = (
        "paired_event_metadata_csv",
        "schema_json",
        "provenance_json",
        "trial_retention_csv",
    )
    for name in required_paths:
        if not isinstance(paths.get(name), str) or not paths[name].strip():
            problems.append(f"paths.{name} must be an explicit path")
    array_paths = [
        name
        for name in ("paired_epochs_npz", "paired_epochs_h5")
        if isinstance(paths.get(name), str) and paths[name].strip()
    ]
    if len(array_paths) != 1:
        problems.append(
            "paths must declare exactly one of paired_epochs_npz or paired_epochs_h5"
        )

    arrays = _require_mapping(manifest.get("arrays"), "arrays")
    if arrays.get("signal_array") != "adjusted":
        problems.append(
            "arrays.signal_array must be adjusted (TRF-adjusted primary input)"
        )
    if tuple(arrays.get("outcome_names", ())) != SIGNALS:
        problems.append(f"arrays.outcome_names must be exactly {list(SIGNALS)}")

    transforms = _require_mapping(manifest.get("transform_policy"), "transform_policy")
    required_false = (
        "baseline_correction",
        "detrending",
        "additional_power_transform",
        "median_split",
    )
    for name in required_false:
        if transforms.get(name) is not False:
            problems.append(f"transform_policy.{name} must be false")

    approvals = _require_mapping(manifest.get("approvals"), "approvals")
    if require_analysis_ready:
        if manifest.get("role") != "cohort_analysis":
            problems.append("manifest role is not cohort_analysis")
        if manifest.get("status") != "analysis_ready":
            problems.append("manifest status is not analysis_ready")
        for gate in (
            "final_epoch_extent_approved",
            "statistical_time_masks_approved",
            "artifact_policy_approved",
            "cohort_inputs_complete",
            "regenerated_features_and_refitted_trfs_complete",
        ):
            if approvals.get(gate) is not True:
                problems.append(f"approvals.{gate} is not true")

    return problems


def load_input_bundle(
    manifest_path: Path, *, require_analysis_ready: bool
) -> InputBundle:
    manifest = load_yaml(manifest_path)
    problems = validate_input_manifest(
        manifest, require_analysis_ready=require_analysis_ready
    )
    if problems:
        message = "Input manifest is not usable:\n- " + "\n- ".join(problems)
        if require_analysis_ready:
            raise ExploratoryReadinessError(message)
        raise ValueError(message)

    paths = {key: Path(value) for key, value in manifest["paths"].items()}
    missing = [f"{name}: {path}" for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing declared inputs:\n- " + "\n- ".join(missing))

    hashes = {name: sha256_file(path) for name, path in paths.items()}
    expected_hashes = manifest.get("expected_sha256", {})
    for name, expected in expected_hashes.items():
        if name not in hashes:
            raise ValueError(f"expected_sha256 names unknown input {name!r}")
        if hashes[name] != expected:
            raise ValueError(
                f"Input hash mismatch for {name}: expected {expected}, got {hashes[name]}"
            )

    schema = json.loads(paths["schema_json"].read_text())
    if schema.get("axis_order", {}).get("adjusted") != [
        "outcome",
        "event",
        "channel",
        "epoch_time",
    ]:
        raise ValueError("Stream C schema does not declare the required adjusted axes")
    if schema.get("baseline") is not None or schema.get("detrend") is not None:
        raise ValueError("Stream C schema applies prohibited baseline or detrending")

    source_provenance = json.loads(paths["provenance_json"].read_text())
    if source_provenance.get("no_baseline") is not True:
        raise ValueError("Stream C provenance does not affirm no baseline correction")
    if source_provenance.get("no_detrend") is not True:
        raise ValueError("Stream C provenance does not affirm no detrending")
    if source_provenance.get("no_additional_log_transform") is not True:
        raise ValueError("Stream C provenance does not affirm no additional power log")

    metadata = pd.read_csv(paths["paired_event_metadata_csv"])
    required_columns = set(FIXED_TERMS) | {"subject_id", "dyad_id", "event_id"}
    missing_columns = sorted(required_columns.difference(metadata.columns))
    if missing_columns:
        raise ValueError(f"Metadata missing required columns: {missing_columns}")
    if metadata["event_id"].duplicated().any():
        raise ValueError("Metadata event_id values are not unique")

    if "paired_epochs_npz" in paths:
        with np.load(paths["paired_epochs_npz"], allow_pickle=False) as payload:
            required_arrays = {
                "adjusted",
                "outcome_names",
                "channel_names",
                "epoch_time_seconds",
                "event_ids",
            }
            missing_arrays = sorted(required_arrays.difference(payload.files))
            if missing_arrays:
                raise ValueError(f"NPZ missing required arrays: {missing_arrays}")
            adjusted = np.asarray(payload["adjusted"])
            outcome_names = tuple(str(x) for x in payload["outcome_names"])
            channel_names = tuple(str(x) for x in payload["channel_names"])
            epoch_time_seconds = np.asarray(payload["epoch_time_seconds"], dtype=float)
            event_ids = tuple(str(x) for x in payload["event_ids"])
    else:
        import h5py

        with h5py.File(paths["paired_epochs_h5"], "r") as payload:
            required_arrays = {
                "adjusted",
                "outcome_names",
                "channel_names",
                "epoch_time_seconds",
                "event_ids",
                "statistical_time_mask",
            }
            missing_arrays = sorted(required_arrays.difference(payload.keys()))
            if missing_arrays:
                raise ValueError(f"HDF5 missing required arrays: {missing_arrays}")
            adjusted = np.asarray(payload["adjusted"])

            def decode(item: Any) -> str:
                return item.decode() if isinstance(item, bytes) else str(item)

            outcome_names = tuple(decode(x) for x in payload["outcome_names"][:])
            channel_names = tuple(decode(x) for x in payload["channel_names"][:])
            epoch_time_seconds = np.asarray(payload["epoch_time_seconds"], dtype=float)
            event_ids = tuple(decode(x) for x in payload["event_ids"][:])

    if outcome_names != SIGNALS:
        raise ValueError(f"Unexpected outcome order: {outcome_names}")
    if adjusted.ndim != 4:
        raise ValueError("adjusted must have outcome × event × channel × time axes")
    expected_shape = (
        len(SIGNALS),
        len(metadata),
        len(channel_names),
        len(epoch_time_seconds),
    )
    if adjusted.shape != expected_shape:
        raise ValueError(
            f"adjusted shape {adjusted.shape} != expected {expected_shape}"
        )
    if tuple(metadata["event_id"].astype(str)) != event_ids:
        raise ValueError("Paired arrays and metadata event_id order differs")

    retention = pd.read_csv(paths["trial_retention_csv"])
    if not {"event_id", "retained"}.issubset(retention.columns):
        raise ValueError("Retention table lacks event_id or retained")
    retained_rows = retention.loc[retention["retained"].astype(bool)].copy()
    if "paired_order" in retained_rows:
        retained_rows = retained_rows.sort_values("paired_order")
    retained_ids = tuple(retained_rows["event_id"].astype(str))
    if retained_ids != event_ids:
        raise ValueError(
            "Retention table's retained event order differs from paired data"
        )
    approved_masks = manifest.get("approved_settings", {}).get("statistical_time_masks")
    if require_analysis_ready and isinstance(approved_masks, dict):
        for signal_index, signal in enumerate(SIGNALS):
            mask = approved_masks[signal]
            selected_times = (epoch_time_seconds >= float(mask["start_s"])) & (
                epoch_time_seconds < float(mask["stop_s"])
            )
            if not selected_times.any():
                raise ValueError(
                    f"Approved statistical mask selects no {signal} samples"
                )
            if not np.all(np.isfinite(adjusted[signal_index, :, :, selected_times])):
                raise ValueError(
                    f"Analysis-facing adjusted {signal} data are nonfinite inside its approved mask"
                )
    elif not np.all(np.isfinite(adjusted)):
        raise ValueError(
            "Compatibility input adjusted array contains nonfinite samples"
        )
    if metadata[list(FIXED_TERMS)].isna().any().any():
        raise ValueError("Fixed-effect metadata contains missing values")
    if metadata[["subject_id", "dyad_id"]].isna().any().any():
        raise ValueError("Grouping metadata contains missing values")

    return InputBundle(
        adjusted=adjusted,
        metadata=metadata,
        outcome_names=outcome_names,
        channel_names=channel_names,
        epoch_time_seconds=epoch_time_seconds,
        event_ids=event_ids,
        manifest=manifest,
        input_hashes=hashes,
    )


def validate_approved_settings(
    bundle: InputBundle, configuration: Mapping[str, Any]
) -> None:
    """Bind approved Stream C settings to the exact configured testing domain."""

    settings = _require_mapping(
        bundle.manifest.get("approved_settings"), "approved_settings"
    )
    sampled_extent = settings.get("epoch_sampled_extent_seconds")
    if not isinstance(sampled_extent, list) or len(sampled_extent) != 2:
        raise ValueError("approved_settings.epoch_sampled_extent_seconds is required")
    actual_extent = np.asarray(
        [bundle.epoch_time_seconds[0], bundle.epoch_time_seconds[-1]], dtype=float
    )
    if not np.allclose(
        actual_extent, np.asarray(sampled_extent, dtype=float), rtol=0, atol=1e-12
    ):
        raise ValueError(
            f"Approved sampled epoch extent {sampled_extent} != data {actual_extent.tolist()}"
        )

    approved_masks = _require_mapping(
        settings.get("statistical_time_masks"),
        "approved_settings.statistical_time_masks",
    )
    configured_masks = _require_mapping(
        configuration.get("statistical_time_masks"), "statistical_time_masks"
    )
    for signal in SIGNALS:
        approved = _require_mapping(
            approved_masks.get(signal), f"approved mask {signal}"
        )
        configured = _require_mapping(
            configured_masks.get(signal), f"configured mask {signal}"
        )
        for endpoint in ("start_s", "stop_s"):
            if float(approved[endpoint]) != float(configured[endpoint]):
                raise ValueError(
                    f"Configured {signal} {endpoint} differs from approved Stream C value"
                )
        if approved.get("interval", "closed") != configured.get("interval", "closed"):
            raise ValueError(
                f"Configured {signal} interval differs from approved Stream C value"
            )
    _require_mapping(
        settings.get("artifact_policy"), "approved_settings.artifact_policy"
    )


def scale_continuous_predictors(
    metadata: pd.DataFrame,
    *,
    constants: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, ScalingConstant]]:
    """Globally centre and population-SD scale fixed numeric predictors once."""

    scaled = metadata.copy()
    used: dict[str, ScalingConstant] = {}
    for term in FIXED_TERMS:
        values = pd.to_numeric(scaled[term], errors="raise").to_numpy(dtype=float)
        if constants is None:
            mean = float(np.mean(values))
            standard_deviation = float(np.std(values, ddof=0))
        else:
            if term not in constants:
                raise ValueError(f"Saved scaling constants omit {term}")
            mean = float(constants[term]["mean"])
            standard_deviation = float(constants[term]["standard_deviation"])
        if not np.isfinite(mean) or not np.isfinite(standard_deviation):
            raise ValueError(f"Nonfinite scaling constant for {term}")
        if standard_deviation <= 0:
            raise ValueError(f"Cannot scale constant predictor {term}")
        scaled[term] = (values - mean) / standard_deviation
        used[term] = ScalingConstant(mean, standard_deviation)
    return scaled, used


def shared_within_subject_schedules(
    subject_ids: Sequence[Any], *, n_resamples: int, seed: int
) -> np.ndarray:
    """Reproduce lmeEEG's within-group RNG order and return shared row indices."""

    if n_resamples <= 0:
        raise ValueError("n_resamples must be positive")
    # lmeEEG's DesignSpec uses pd.factorize(..., sort=True). Matching that code
    # assignment also matches the group iteration order consumed by its RNG.
    codes, _ = pd.factorize(np.asarray(subject_ids), sort=True)
    rng = np.random.default_rng(seed)
    schedules = np.empty((n_resamples, len(codes)), dtype=np.int32)
    unique_codes = np.unique(codes)
    for resample in range(n_resamples):
        indices = np.arange(len(codes), dtype=np.int32)
        for code in unique_codes:
            group_indices = np.flatnonzero(codes == code)
            if group_indices.size > 1:
                indices[group_indices] = group_indices[
                    rng.permutation(group_indices.size)
                ]
        schedules[resample] = indices
    return schedules


def _explicit_spatial_adjacency(
    channel_names: Sequence[str], edges: Sequence[Sequence[str]]
) -> sparse.csr_array:
    lookup = {name: index for index, name in enumerate(channel_names)}
    rows: list[int] = []
    columns: list[int] = []
    for edge in edges:
        if len(edge) != 2:
            raise ValueError(f"Adjacency edge must have two channel names: {edge}")
        left, right = edge
        if left not in lookup or right not in lookup:
            raise ValueError(f"Adjacency edge contains unknown channel: {edge}")
        if left == right:
            continue
        rows.extend((lookup[left], lookup[right]))
        columns.extend((lookup[right], lookup[left]))
    data = np.ones(len(rows), dtype=np.int8)
    return sparse.csr_array(
        (data, (rows, columns)), shape=(len(channel_names), len(channel_names))
    )


def build_spatial_adjacency(
    channel_names: Sequence[str], specification: Mapping[str, Any]
) -> tuple[sparse.csr_array, dict[str, Any]]:
    kind = specification.get("kind")
    if kind == "explicit_edges":
        adjacency = _explicit_spatial_adjacency(
            channel_names, specification.get("edges", ())
        )
        metadata = {
            "kind": kind,
            "edges": specification.get("edges", []),
            "temporal_adjacency": "nearest_neighbor",
        }
    elif kind == "mne_standard_1020_delaunay":
        os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
        os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
        os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
        import mne

        info = mne.create_info(
            list(channel_names), sfreq=1.0, ch_types=["eeg"] * len(channel_names)
        )
        info.set_montage(
            mne.channels.make_standard_montage("standard_1020"),
            on_missing="raise",
        )
        adjacency, adjacency_names = mne.channels.find_ch_adjacency(info, "eeg")
        if tuple(adjacency_names) != tuple(channel_names):
            raise ValueError("MNE adjacency channel order differs from input order")
        adjacency = sparse.csr_array(adjacency)
        upper_rows, upper_columns = sparse.triu(adjacency, k=1).nonzero()
        edges = [
            [channel_names[left], channel_names[right]]
            for left, right in zip(upper_rows.tolist(), upper_columns.tolist())
        ]
        metadata = {
            "kind": kind,
            "montage": "standard_1020",
            "method": "mne.channels.find_ch_adjacency EEG Delaunay",
            "edges": edges,
            "temporal_adjacency": "nearest_neighbor",
        }
    else:
        raise ValueError(f"Unsupported adjacency kind {kind!r}")

    metadata["edge_count"] = int(sparse.triu(adjacency, k=1).nnz)
    metadata["sha256"] = sha256_json(metadata["edges"])
    return adjacency, metadata


def _prepare_tfce_adjacency(spatial_adjacency, *, n_channels: int, n_times: int):
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    from mne.stats.cluster_level import _setup_adjacency

    return _setup_adjacency(
        adjacency=spatial_adjacency,
        n_tests=n_channels * n_times,
        n_times=n_times,
    )


def mne_two_sided_tfce(
    statistic_map: np.ndarray,
    *,
    prepared_adjacency,
    threshold: Mapping[str, float],
) -> np.ndarray:
    """Apply the same MNE private TFCE call used by installed lmeEEG 0.3.4."""

    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
    os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
    os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
    from mne.stats.cluster_level import _find_clusters

    values = np.asarray(statistic_map, dtype=float)
    if values.ndim != 2 or not np.all(np.isfinite(values)):
        raise ValueError("TFCE input must be a finite channel × time map")
    n_channels, n_times = values.shape
    _, scores = _find_clusters(
        values.T.ravel(),
        threshold=dict(threshold),
        tail=0,
        adjacency=prepared_adjacency,
    )
    return np.asarray(scores, dtype=float).reshape(n_times, n_channels).T


def _time_indices(
    epoch_time_seconds: np.ndarray, mask_specification: Mapping[str, Any]
) -> np.ndarray:
    start = float(mask_specification["start_s"])
    stop = float(mask_specification["stop_s"])
    if start > stop:
        raise ValueError(f"Invalid time mask {start}..{stop}")
    tolerance = np.finfo(float).eps * 16
    interval = mask_specification.get("interval", "closed")
    if interval == "left_closed_right_open":
        selected = (epoch_time_seconds >= start - tolerance) & (
            epoch_time_seconds < stop
        )
    elif interval == "closed":
        selected = (epoch_time_seconds >= start - tolerance) & (
            epoch_time_seconds <= stop + tolerance
        )
    else:
        raise ValueError(f"Unsupported time-mask interval {interval!r}")
    indices = np.flatnonzero(selected)
    if indices.size == 0:
        raise ValueError(f"Time mask {start}..{stop} selects no samples")
    return indices


def inspect_input_manifest(manifest_path: Path, output: Path) -> dict[str, Any]:
    """Run a read-only compatibility check without fitting or inference."""

    started = datetime.now(UTC)
    bundle = load_input_bundle(manifest_path, require_analysis_ready=False)
    scaled, constants = scale_continuous_predictors(bundle.metadata)
    report = {
        "role": ROLE,
        "mode": "integration_compatibility_smoke_only",
        "scientific_inference_performed": False,
        "manifest": str(Path(manifest_path).resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "input_hashes": bundle.input_hashes,
        "versions": bundle.manifest["versions"],
        "shape": list(bundle.adjusted.shape),
        "outcome_names": list(bundle.outcome_names),
        "n_events": len(bundle.metadata),
        "n_subjects": int(bundle.metadata["subject_id"].nunique()),
        "n_dyads": int(bundle.metadata["dyad_id"].nunique()),
        "dyad_ids_retained_but_not_modelled": True,
        "channel_count": len(bundle.channel_names),
        "time_count": len(bundle.epoch_time_seconds),
        "epoch_extent_seconds": [
            float(bundle.epoch_time_seconds[0]),
            float(bundle.epoch_time_seconds[-1]),
        ],
        "all_adjusted_values_finite": bool(np.all(np.isfinite(bundle.adjusted))),
        "scaled_predictor_means_max_abs": float(
            np.max(np.abs(scaled[list(FIXED_TERMS)].mean(axis=0)))
        ),
        "scaled_predictor_population_sds": {
            term: float(scaled[term].std(ddof=0)) for term in FIXED_TERMS
        },
        "scaling_constants": {term: asdict(value) for term, value in constants.items()},
        "readiness_problems": validate_input_manifest(
            bundle.manifest, require_analysis_ready=True
        ),
        "started_at": started.isoformat(),
        "elapsed_seconds": (datetime.now(UTC) - started).total_seconds(),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(output, report)
    return report


def runtime_audit() -> dict[str, Any]:
    import lmeeeg
    import mne
    import numpy
    import pandas
    import scipy
    import statsmodels

    source_root = Path(lmeeeg.__file__).parent
    source_files = (
        source_root / "api" / "fit.py",
        source_root / "api" / "infer.py",
        source_root / "backends" / "lmm" / "statsmodels_backend.py",
        source_root / "backends" / "correction" / "_regression.py",
        source_root / "backends" / "correction" / "mne_tfce_backend.py",
    )
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "packages": {
            "lmeeeg": importlib.metadata.version("lmeeeg"),
            "mne": mne.__version__,
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__,
        },
        "lmeeeg_source_hashes": {str(path): sha256_file(path) for path in source_files},
        "installed_method": {
            "lmm": "statsmodels MixedLM random intercept; REML=True; lbfgs",
            "marginalization": "subtract fitted subject random intercept per node",
            "test": "partial OLS t on marginalized EEG",
            "resampling": "shuffle reduced-model residualized marginalized rows within subject",
            "refit_per_resample": False,
            "tfce": "MNE _find_clusters; tail=0; threshold start/step",
        },
    }


def _atomic_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".npz", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run_exploratory_analysis(
    config_path: Path,
    *,
    allow_smoke: bool = False,
) -> dict[str, Any]:
    """Execute the exploratory lmeEEG workflow after strict readiness checks."""

    config_path = Path(config_path)
    config = load_yaml(config_path)
    if config.get("role") != ROLE:
        raise ValueError(f"Configuration role must be {ROLE}")
    execution = _require_mapping(config.get("execution"), "execution")
    mode = execution.get("mode")
    is_smoke = mode == "bounded_synthetic_smoke"
    if is_smoke and not allow_smoke:
        raise ValueError("Synthetic smoke configuration requires allow_smoke=True")
    if not is_smoke and mode != "cohort":
        raise ValueError("execution.mode must be cohort or bounded_synthetic_smoke")

    if is_smoke:
        bundle = make_synthetic_smoke_bundle(config)
        manifest_path = None
    else:
        manifest_path = Path(execution["input_manifest"])
        bundle = load_input_bundle(manifest_path, require_analysis_ready=True)
        validate_approved_settings(bundle, config)

    # Do not create an output directory before all scientific readiness gates
    # and inputs have passed. A pending cohort command must be read-only.
    output_dir = Path(execution["output_dir"])
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    inference = _require_mapping(config.get("inference"), "inference")
    n_resamples = int(inference["n_resamples"])
    if not is_smoke and n_resamples != 1000:
        raise ValueError("Exploratory cohort pass requires exactly 1,000 resamples")
    seed = int(inference["seed"])
    if inference.get("tail") != "two_sided":
        raise ValueError("Only two-sided exploratory inference is supported")
    if (
        inference.get("correction_family")
        != "joint_2_predictors_3_signals_channels_times"
    ):
        raise ValueError(
            "Correction family must be explicitly joint across all six maps"
        )

    scaled_metadata, scaling = scale_continuous_predictors(bundle.metadata)
    schedules = shared_within_subject_schedules(
        scaled_metadata["subject_id"], n_resamples=n_resamples, seed=seed
    )
    _atomic_npz(output_dir / "shared_permutation_schedule.npz", indices=schedules)

    adjacency_specification = _require_mapping(config.get("adjacency"), "adjacency")
    spatial_adjacency, adjacency_metadata = build_spatial_adjacency(
        bundle.channel_names, adjacency_specification
    )
    threshold = _require_mapping(inference.get("tfce_threshold"), "tfce_threshold")
    threshold = {"start": float(threshold["start"]), "step": float(threshold["step"])}

    from lmeeeg.backends.correction._regression import (
        compute_effect_t_statistics,
        prepare_effect_regression,
    )

    fits: dict[str, Any] = {}
    prepared: dict[tuple[str, str], dict[str, Any]] = {}
    observed_tfce: dict[tuple[str, str], np.ndarray] = {}
    signal_times: dict[str, np.ndarray] = {}
    diagnostics: list[pd.DataFrame] = []
    failures: dict[str, int] = {}

    time_masks = _require_mapping(
        config.get("statistical_time_masks"), "statistical_time_masks"
    )
    for signal_index, signal in enumerate(SIGNALS):
        indices = _time_indices(bundle.epoch_time_seconds, time_masks[signal])
        signal_times[signal] = bundle.epoch_time_seconds[indices]
        eeg = bundle.adjusted[signal_index][:, :, indices]
        fit = fit_preliminary_lmeeeg(
            eeg,
            scaled_metadata,
            grouping_terms=("subject_id",),
        )
        fits[signal] = fit
        table = fit.feature_diagnostics.copy()
        table.insert(0, "signal", signal)
        diagnostics.append(table)
        failures[signal] = int(fit.convergence_summary.n_failed)

        prepared_adjacency = _prepare_tfce_adjacency(
            spatial_adjacency,
            n_channels=len(bundle.channel_names),
            n_times=len(indices),
        )
        for effect in TESTED_TERMS:
            effect_prepared = prepare_effect_regression(fit_result=fit, effect=effect)
            prepared[(signal, effect)] = effect_prepared
            observed_t = compute_effect_t_statistics(
                y_residualized=effect_prepared["y_residualized"],
                effect_residualized=effect_prepared["effect_residualized"],
                effect_sum_squares=float(effect_prepared["effect_sum_squares"]),
                degrees_of_freedom=int(effect_prepared["degrees_of_freedom"]),
            ).reshape(len(bundle.channel_names), len(indices))
            if not np.all(np.isfinite(observed_t)):
                raise RuntimeError(f"Nonfinite observed t map for {signal}/{effect}")
            observed_tfce[(signal, effect)] = mne_two_sided_tfce(
                observed_t,
                prepared_adjacency=prepared_adjacency,
                threshold=threshold,
            )
            effect_prepared["prepared_adjacency"] = prepared_adjacency

    if any(failures.values()):
        pd.concat(diagnostics, ignore_index=True).to_csv(
            output_dir / "fit_diagnostics.csv", index=False
        )
        summary = {
            "role": ROLE,
            "status": "observed_fit_failure_no_inference",
            "failed_nodes_by_signal": failures,
            "provisional": True,
        }
        _atomic_json(output_dir / "summary.json", summary)
        raise RuntimeError(f"Observed lmeEEG fits failed: {failures}")

    null_maxima = np.zeros(n_resamples, dtype=float)
    for resample, indices in enumerate(schedules):
        maximum = 0.0
        for signal in SIGNALS:
            for effect in TESTED_TERMS:
                item = prepared[(signal, effect)]
                statistic = compute_effect_t_statistics(
                    y_residualized=item["y_residualized"][indices],
                    effect_residualized=item["effect_residualized"],
                    effect_sum_squares=float(item["effect_sum_squares"]),
                    degrees_of_freedom=int(item["degrees_of_freedom"]),
                ).reshape(len(bundle.channel_names), len(signal_times[signal]))
                tfce = mne_two_sided_tfce(
                    statistic,
                    prepared_adjacency=item["prepared_adjacency"],
                    threshold=threshold,
                )
                maximum = max(maximum, float(np.max(np.abs(tfce))))
        null_maxima[resample] = maximum
    np.save(output_dir / "joint_null_maxima.npy", null_maxima)

    for signal in SIGNALS:
        fit = fits[signal]
        arrays: dict[str, np.ndarray] = {
            "channel_names": np.asarray(bundle.channel_names),
            "time_seconds": signal_times[signal],
            "random_intercept_variance": fit.random_effect_variance_map,
            "residual_variance": fit.residual_variance_map,
            "marginal_ols_residual_variance": fit.ols_residual_variance,
        }
        for name, values in fit.fixed_effects_maps.items():
            arrays[f"mixed_lmm_coefficient__{name}"] = values
        for name, values in fit.ols_betas.items():
            arrays[f"marginal_ols_coefficient__{name}"] = values
        for name, values in fit.ols_t_values.items():
            arrays[f"marginal_ols_t__{name}"] = values
        for effect in TESTED_TERMS:
            tfce = observed_tfce[(signal, effect)]
            arrays[f"observed_tfce__{effect}"] = tfce
            arrays[f"joint_corrected_p__{effect}"] = (
                1.0
                + np.sum(null_maxima[:, None, None] >= np.abs(tfce)[None, :, :], axis=0)
            ) / (n_resamples + 1.0)
        _atomic_npz(output_dir / f"exploratory_maps__{signal}.npz", **arrays)

    diagnostic_table = pd.concat(diagnostics, ignore_index=True)
    diagnostic_table.to_csv(output_dir / "fit_diagnostics.csv", index=False)
    retained_counts = (
        bundle.metadata.groupby(["dyad_id", "subject_id"], dropna=False)
        .size()
        .rename("retained_events")
        .reset_index()
    )
    retained_counts.to_csv(output_dir / "retained_event_counts.csv", index=False)

    provenance = {
        "role": ROLE,
        "status": "complete_exploratory"
        if not is_smoke
        else "complete_synthetic_smoke",
        "provisional_corrected_p_values": True,
        "formula": FORMULA,
        "random_effects": "subject random intercept only",
        "omitted_dyad_intercept_explicitly_approved": True,
        "dyad_ids_retained": True,
        "signals": list(SIGNALS),
        "tested_terms": list(TESTED_TERMS),
        "run_is_numeric": True,
        "input_manifest": None
        if manifest_path is None
        else str(manifest_path.resolve()),
        "input_hashes": bundle.input_hashes,
        "config": str(config_path.resolve()),
        "config_sha256": sha256_file(config_path),
        "scaling": {
            "method": "global centring and population-SD scaling once across all retained events",
            "constants": {term: asdict(value) for term, value in scaling.items()},
        },
        "resampling": {
            "n_resamples": n_resamples,
            "seed": seed,
            "schedule_sha256": sha256_file(
                output_dir / "shared_permutation_schedule.npz"
            ),
            "construction": (
                "For each effect, subtract fitted subject random intercepts; "
                "project marginalized EEG and tested predictor off the other fixed "
                "predictors; shuffle marginalized reduced-model residualized rows "
                "within subject; compute partial OLS t without LMM refitting."
            ),
            "shared_across_all_six_maps": True,
            "exchangeability_assumption": (
                "Reduced-model residualized marginalized trials are exchangeable "
                "within subject under the tested-effect null. Dyad and serial/overlap "
                "dependence are not preserved by this installed method."
            ),
        },
        "tfce": {
            "tail": "two_sided",
            "threshold": threshold,
            "adjacency": adjacency_metadata,
            "correction_family": (
                "joint across latency and log_self_duration, all three signals, "
                "all configured channels, and each signal's approved time mask"
            ),
            "monte_carlo_p_minimum": 1.0 / (n_resamples + 1.0),
        },
        "limitations": [
            "No dyad random intercept or random slopes.",
            "Installed lmeEEG fits REML random-intercept models once; nulls do not refit LMMs.",
            "Within-subject row shuffles do not preserve overlapping-epoch or within-run temporal dependence.",
            "This exploratory pass does not calibrate or establish final inference.",
            "No ROI, channel, window, or final testing domain may be selected from these outputs.",
        ],
        "runtime": runtime_audit(),
    }
    _atomic_json(output_dir / "provenance.json", provenance)
    _atomic_json(
        output_dir / "summary.json",
        {
            "role": ROLE,
            "status": provenance["status"],
            "provisional": True,
            "n_events": len(bundle.metadata),
            "n_subjects": int(bundle.metadata["subject_id"].nunique()),
            "n_dyads_retained_not_modelled": int(bundle.metadata["dyad_id"].nunique()),
            "n_resamples": n_resamples,
            "failed_nodes_by_signal": failures,
            "joint_null_maximum_min": float(np.min(null_maxima)),
            "joint_null_maximum_max": float(np.max(null_maxima)),
            "scientific_interpretation_permitted": False,
        },
    )
    shutil.copy2(config_path, output_dir / "configuration.yaml")
    if manifest_path is not None:
        shutil.copy2(manifest_path, output_dir / "input_manifest.yaml")
    return provenance


def make_synthetic_smoke_bundle(config: Mapping[str, Any]) -> InputBundle:
    """Create a small deterministic engineering dataset, not a calibration study."""

    smoke = _require_mapping(config.get("synthetic_smoke"), "synthetic_smoke")
    seed = int(smoke["seed"])
    n_subjects = int(smoke.get("n_subjects", 8))
    events_per_subject = int(smoke.get("events_per_subject", 10))
    rng = np.random.default_rng(seed)
    n_events = n_subjects * events_per_subject
    subject_codes = np.repeat(np.arange(n_subjects), events_per_subject)
    subject_ids = np.asarray([f"sub-{index + 1:03d}" for index in subject_codes])
    dyad_ids = np.asarray([f"dyad-{index // 2 + 1:03d}" for index in subject_codes])
    latency = rng.normal(size=n_events)
    log_self = 0.35 * latency + rng.normal(scale=0.94, size=n_events)
    log_other = 0.25 * latency + rng.normal(scale=0.97, size=n_events)
    run = np.tile(np.arange(1, events_per_subject + 1), n_subjects)
    time_within = rng.uniform(0, 240, size=n_events)
    metadata = pd.DataFrame(
        {
            "event_id": [f"synthetic-{index:04d}" for index in range(n_events)],
            "subject_id": subject_ids,
            "dyad_id": dyad_ids,
            "latency": latency,
            "log_self_duration": log_self,
            "log_other_duration": log_other,
            "run": run,
            "time_within_run": time_within,
        }
    )
    channel_names = tuple(smoke.get("channel_names", ["Cz", "Pz"]))
    times = np.asarray(smoke.get("time_seconds", [-0.2, -0.1, 0.0, 0.1, 0.2]))
    adjusted = np.empty((len(SIGNALS), n_events, len(channel_names), len(times)))
    random_intercept_sd = float(smoke.get("random_intercept_sd", 0.9))
    residual_sd = float(smoke.get("residual_sd", 0.7))
    subject_intercepts = rng.normal(
        scale=random_intercept_sd, size=(len(SIGNALS), n_subjects)
    )
    for signal_index in range(len(SIGNALS)):
        noise = rng.normal(scale=residual_sd, size=adjusted.shape[1:])
        signal = (
            subject_intercepts[signal_index, subject_codes, None, None]
            + 0.25 * latency[:, None, None]
            + 0.15 * log_self[:, None, None]
            + noise
        )
        adjusted[signal_index] = signal
    manifest = {
        "role": "synthetic_smoke",
        "versions": {
            "feature_version": "synthetic",
            "trf_feature_version": "synthetic",
            "trf_output_version": "synthetic",
        },
    }
    return InputBundle(
        adjusted=adjusted,
        metadata=metadata,
        outcome_names=SIGNALS,
        channel_names=channel_names,
        epoch_time_seconds=times,
        event_ids=tuple(metadata["event_id"]),
        manifest=manifest,
        input_hashes={},
    )
