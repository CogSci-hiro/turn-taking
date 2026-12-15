"""Full-cohort extension and dependence-aware null for temporal generalisation."""

from __future__ import annotations

from turntaking.release.contract import site_selection

import hashlib
import itertools
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from . import temporal_generalisation_pilot as pilot




def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in {path}")
    return value


def _resolve(repository: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (repository / path).resolve()


def load_full_inputs(config_path: Path) -> pilot.PilotInputs:
    config_path = Path(config_path).resolve()
    config = _load_yaml(config_path)
    if config.get("role") != "full_cohort_temporal_generalisation_and_shift_null":
        raise ValueError("Wrong full-cohort configuration role")
    repository = Path(__file__).resolve().parents[3]
    pilot_config = _resolve(repository, config["paths"]["pilot_config"])
    base = pilot.load_inputs(pilot_config)
    output_root = _resolve(repository, config["paths"]["output_root"])
    return replace(
        base,
        config_path=config_path,
        config=config,
        output_root=output_root,
        repository=repository,
    )


def _pilot_root(core: pilot.PilotInputs) -> Path:
    return _resolve(core.repository, core.config["paths"]["pilot_output_root"])


def _sha256(path: Path) -> str:
    return pilot._sha256_file(path)


def _atomic_json(path: Path, value: Any) -> None:
    pilot._atomic_json(path, value)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    pilot._atomic_csv(path, frame)


def _active_stream_d_jobs() -> list[str]:
    try:
        output = subprocess.check_output(
            ["ps", "-axo", "pid,pcpu,pmem,rss,etime,command"], text=True
        )
    except Exception:
        return []
    patterns = (
        "run_separate_candidate_prediction.py run",
        "recover_separate_candidate_predictions.py run",
    )
    return [
        line.strip()
        for line in output.splitlines()
        if any(pattern in line for pattern in patterns)
    ]


def _resource_guard(core: pilot.PilotInputs, *, check_contention: bool = True) -> dict[str, Any]:
    parent = core.output_root if core.output_root.exists() else core.output_root.parent
    while not parent.exists():
        parent = parent.parent
    usage = shutil.disk_usage(parent)
    minimum_disk = float(core.config["resources"]["minimum_free_disk_gib"]) * 1024**3
    available = pilot._available_memory_bytes()
    minimum_memory = float(core.config["resources"]["minimum_available_memory_gib"]) * 1024**3
    active = _active_stream_d_jobs() if check_contention else []
    if usage.free < minimum_disk:
        raise RuntimeError("Insufficient free disk for full-cohort execution")
    if available is not None and available < minimum_memory:
        raise RuntimeError("Insufficient available memory for full-cohort execution")
    if active and check_contention and core.config["resources"]["prohibit_launch_during_stream_d_jobs"]:
        raise RuntimeError("Active Stream D production/recovery job; contention is prohibited")
    return {
        "free_disk_bytes": usage.free,
        "available_memory_bytes": available,
        "active_stream_d_jobs": active,
    }


def _scientific_parity(full: Mapping[str, Any], frozen_pilot: Mapping[str, Any]) -> dict[str, bool]:
    return {
        "signal": full["signal"] == frozen_pilot["signal"],
        "target_except_explicit_no_speech_act": {
            key: full["target"][key]
            for key in ("name", "definition", "controls", "intercept", "adjustment")
        }
        == frozen_pilot["target"],
        "cross_validation": full["cross_validation"] == frozen_pilot["cross_validation"],
        "decoder": full["decoder"] == frozen_pilot["decoder"],
        "primary_secondary_scores": {
            key: full["scores"][key]
            for key in ("primary", "secondary", "undefined_policy", "outer_run_weighting")
        }
        == {
            key: frozen_pilot["scores"][key]
            for key in ("primary", "secondary", "undefined_policy", "outer_run_weighting")
        },
        "speech_act_absent": full["target"]["speech_act_control"] is False,
    }


def _availability_selection(core: pilot.PilotInputs) -> pd.DataFrame:
    rows = []
    for order, subject in enumerate(
        sorted(core.execution.subject_id.unique(), key=pilot._natural_subject_key), start=1
    ):
        execution = core.execution.loc[core.execution.subject_id.eq(subject)].sort_values("run")
        events = core.metadata.loc[core.metadata.subject_id.eq(subject)]
        ready_runs = execution.run.astype(int).tolist()
        event_runs = sorted(events.run.astype(int).unique().tolist())
        folds = core.fold_manifest.loc[core.fold_manifest.subject_id.eq(subject)]
        fold_runs = sorted(folds.run.astype(int).unique().tolist())
        missing = []
        for record in execution.to_dict("records"):
            for field in ("feature_path", "cleaned_signal_path"):
                if not Path(str(record[field])).is_file():
                    missing.append(str(record[field]))
            local = str(record.get("local_mask_path", ""))
            if local and not Path(local).is_file():
                missing.append(local)
        complete = bool(
            len(ready_runs) >= int(core.config["selection"]["minimum_complete_runs"])
            and ready_runs == event_runs == fold_runs
            and len(folds) == 3 * len(ready_runs)
            and not missing
            and len(events) > 0
        )
        rows.append(
            {
                "candidate_order": order,
                "subject_id": subject,
                "dyad_id": str(events.dyad_id.iloc[0]),
                "ready_runs": " | ".join(map(str, ready_runs)),
                "run_count": len(ready_runs),
                "retained_events": len(events),
                "complete_input_availability": complete,
                "missing_path_count": len(missing),
                "decision": "selected" if complete else "skipped_incomplete",
                "pilot_participant": subject in site_selection("duration_latency_pilot_participants"),
                "selection_used_eeg_effects_or_decoding": False,
            }
        )
    frame = pd.DataFrame(rows)
    if int(frame.decision.eq("selected").sum()) != int(core.config["selection"]["participant_count"]):
        raise RuntimeError("Availability-only selection did not reproduce 31 participants")
    return frame


def _pilot_reuse_manifest(core: pilot.PilotInputs) -> pd.DataFrame:
    root = _pilot_root(core)
    verification = json.loads((root / "validation" / "verification_results.json").read_text())
    if verification.get("status") != "passed" or not all(verification["checks"].values()):
        raise RuntimeError("Pilot verification is not fully passed")
    rows = []
    for subject in site_selection("duration_latency_pilot_participants"):
        expected_runs = sorted(
            core.execution.loc[core.execution.subject_id.eq(subject), "run"].astype(int)
        )
        for run in expected_runs:
            fold = root / "folds" / subject / f"heldout-run-{run}.npz"
            marker = fold.with_suffix(".json")
            if not fold.is_file() or not marker.is_file():
                raise FileNotFoundError(f"Missing verified pilot fold: {fold}")
            rows.append(
                {
                    "subject_id": subject,
                    "outer_test_run": run,
                    "prediction_path": str(fold),
                    "prediction_sha256": _sha256(fold),
                    "marker_path": str(marker),
                    "marker_sha256": _sha256(marker),
                }
            )
    return pd.DataFrame(rows)


def preflight(config_path: Path) -> Path:
    core = load_full_inputs(config_path)
    if core.output_root.exists():
        raise FileExistsError(f"New versioned output already exists: {core.output_root}")
    frozen = core.output_root / "frozen"
    frozen.mkdir(parents=True)
    pilot_config = _load_yaml(_resolve(core.repository, core.config["paths"]["pilot_config"]))
    parity = _scientific_parity(core.config, pilot_config)
    if not all(parity.values()):
        raise ValueError(f"Full-cohort specification differs from the verified pilot: {parity}")
    for commit in core.config["versions"]["pilot_required_commits"]:
        subprocess.check_call(
            ["git", "-C", str(core.repository), "merge-base", "--is-ancestor", str(commit), "HEAD"]
        )
    selection = _availability_selection(core)
    _atomic_csv(frozen / "participant_selection.csv", selection)
    selected = selection.loc[selection.decision.eq("selected"), "subject_id"].tolist()
    events = core.metadata.loc[core.metadata.subject_id.isin(selected)].copy()
    events.insert(0, "frozen_event_order", np.arange(len(events)))
    _atomic_csv(
        frozen / "event_eligibility.csv",
        events[
            [
                "frozen_event_order",
                "event_id",
                "subject_id",
                "partner_subject_id",
                "dyad_id",
                "run",
                "self_onset_s",
                "interface_event_sample_index",
                "log_self_duration",
                *pilot.CONTROLS,
                "eligibility_status",
            ]
        ],
    )
    reuse = _pilot_reuse_manifest(core)
    _atomic_csv(frozen / "pilot_reuse_manifest.csv", reuse)
    for subject in site_selection("duration_latency_pilot_participants"):
        for relative in (Path("folds") / subject, Path("checkpoints") / "trf" / subject):
            source = _pilot_root(core) / relative
            destination = core.output_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(source, destination, target_is_directory=True)
    pilot_preflight = json.loads(
        (_pilot_root(core) / "frozen" / "preflight_summary.json").read_text()
    )
    software = pilot._software_versions()
    software_parity = software == pilot_preflight["software"]
    if not software_parity:
        raise RuntimeError("Software versions differ from the verified pilot")
    shutil.copy2(core.config_path, frozen / "configuration.yaml")
    pilot_benchmark = json.loads(
        (_pilot_root(core) / "frozen" / "runtime_storage_benchmark.json").read_text()
    )
    timings = {int(key): float(value) for key, value in pilot_benchmark["seconds_by_exclusion_depth"].items()}
    projected_seconds = 0.0
    projected_bytes = 0
    projection_rows = []
    for subject in selected:
        if subject in site_selection("duration_latency_pilot_participants"):
            seconds = 0.0
            storage = 0
            source = "verified_pilot_reuse"
        else:
            runs = sorted(core.execution.loc[core.execution.subject_id.eq(subject), "run"].astype(int))
            seconds = float(pilot_benchmark["load_seconds"]) + sum(
                math.comb(len(runs), depth) * timings[depth] for depth in (1, 2, 3, 4)
            )
            storage = pilot._projected_cache_bytes(core, subject, runs)
            source = "projected_new"
        projected_seconds += seconds
        projected_bytes += storage
        projection_rows.append(
            {
                "subject_id": subject,
                "source": source,
                "projected_seconds": seconds,
                "projected_uncompressed_adjustment_bytes": storage,
            }
        )
    _atomic_csv(frozen / "observed_resource_projection.csv", pd.DataFrame(projection_rows))
    hashes = {
        "configuration": _sha256(core.config_path),
        "pilot_configuration": _sha256(_resolve(core.repository, core.config["paths"]["pilot_config"])),
        "pilot_verification": _sha256(_pilot_root(core) / "validation" / "verification_results.json"),
        "paired_epochs_h5": core.cohort_manifest["expected_sha256"]["paired_epochs_h5"],
        "paired_event_metadata": core.cohort_manifest["expected_sha256"]["paired_event_metadata_csv"],
        "implementation": _sha256(Path(__file__)),
        "pilot_implementation": _sha256(Path(pilot.__file__)),
    }
    _atomic_json(frozen / "input_hashes.json", hashes)
    summary = {
        "status": "preflight_complete_no_new_observed_scores_or_nulls_inspected",
        "participants": len(selected),
        "runs": int(core.execution[["subject_id", "run"]].drop_duplicates().shape[0]),
        "events": len(events),
        "dyads": int(events.dyad_id.nunique()),
        "pilot_participants": list(site_selection("duration_latency_pilot_participants")),
        "pilot_parity": parity,
        "software_parity": software_parity,
        "projected_new_observed_wall_hours": projected_seconds / 3600,
        "projected_new_observed_wall_hours_with_25_percent_contingency": projected_seconds * 1.25 / 3600,
        "projected_new_observed_storage_gib": projected_bytes / 1024**3,
        "hashes": hashes,
        "created_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(frozen / "preflight_summary.json", summary)
    _atomic_json(
        core.output_root / "RUN_STATE.json",
        {
            "status": "preflight_complete",
            "observed_participants_complete": list(site_selection("duration_latency_pilot_participants")),
            "observed_outer_folds_complete": [],
            "null_batches_complete": [],
        },
    )
    return core.output_root


def freeze_observed(config_path: Path) -> dict[str, Any]:
    core = load_full_inputs(config_path)
    summary_path = core.output_root / "frozen" / "preflight_summary.json"
    if not summary_path.is_file():
        raise RuntimeError("Full-cohort preflight is required")
    summary = json.loads(summary_path.read_text())
    projected_hours = summary["projected_new_observed_wall_hours_with_25_percent_contingency"]
    projected_storage = summary["projected_new_observed_storage_gib"]
    if projected_hours > float(core.config["resources"]["observed_wall_limit_hours"]):
        raise RuntimeError("Observed projection exceeds the frozen project wall limit")
    if projected_storage > float(core.config["resources"]["observed_storage_limit_gib"]):
        raise RuntimeError("Observed projection exceeds the frozen project storage limit")
    protocol = {
        "status": "full_cohort_observed_frozen_before_new_scores",
        "repository_head": pilot._git(core.repository, "rev-parse", "HEAD"),
        "repository_branch": pilot._git(core.repository, "branch", "--show-current"),
        "working_tree_status": pilot._git(core.repository, "status", "--short"),
        "configuration_sha256": _sha256(core.config_path),
        "implementation_sha256": _sha256(Path(__file__)),
        "pilot_implementation_sha256": _sha256(Path(pilot.__file__)),
        "preflight_sha256": _sha256(summary_path),
        "pilot_reuse_manifest_sha256": _sha256(
            core.output_root / "frozen" / "pilot_reuse_manifest.csv"
        ),
        "projected_hours_with_contingency": projected_hours,
        "projected_storage_gib": projected_storage,
        "frozen_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(core.output_root / "frozen" / "observed_protocol.json", protocol)
    return protocol


def _source_root(core: pilot.PilotInputs, subject: str) -> Path:
    return _pilot_root(core) if subject in site_selection("duration_latency_pilot_participants") else core.output_root


def _source_core(core: pilot.PilotInputs, subject: str) -> pilot.PilotInputs:
    return replace(core, output_root=_source_root(core, subject))


def run_observed(
    config_path: Path,
    *,
    participant: str | None = None,
    max_participants: int | None = None,
) -> Path:
    core = load_full_inputs(config_path)
    protocol_path = core.output_root / "frozen" / "observed_protocol.json"
    if not protocol_path.is_file():
        raise RuntimeError("Observed protocol must be frozen")
    protocol = json.loads(protocol_path.read_text())
    if protocol["implementation_sha256"] != _sha256(Path(__file__)):
        raise RuntimeError("Full-cohort implementation changed after observed freeze")
    _resource_guard(core)
    subjects = list(pilot._selected_subjects(core))
    if participant:
        if participant not in subjects:
            raise ValueError("Participant is outside the frozen full cohort")
        subjects = [participant]
    subjects = [subject for subject in subjects if subject not in site_selection("duration_latency_pilot_participants")]
    if max_participants is not None:
        subjects = subjects[:max_participants]
    state_path = core.output_root / "RUN_STATE.json"
    state = json.loads(state_path.read_text())
    for subject in subjects:
        _resource_guard(core)
        started = time.perf_counter()
        trf_summary = pilot._build_subject_trf_cache(core, subject)
        runs = trf_summary["runs"]
        signature = pilot._sha256_json(
            {
                "trf_signature": trf_summary["signature"],
                "protocol": _sha256(protocol_path),
                "decoder_alphas": np.logspace(-4, 6, 21).tolist(),
            }
        )
        for outer_run in runs:
            pilot._run_outer_fold(core, subject, runs, outer_run, signature)
            key = f"{subject}/run-{outer_run}"
            if key not in state["observed_outer_folds_complete"]:
                state["observed_outer_folds_complete"].append(key)
            state["status"] = "observed_in_progress"
            _atomic_json(state_path, state)
        if subject not in state["observed_participants_complete"]:
            state["observed_participants_complete"].append(subject)
        _atomic_json(
            core.output_root / "runtime" / f"observed_{subject}.json",
            {
                "subject_id": subject,
                "elapsed_seconds": time.perf_counter() - started,
                "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "completed_at": datetime.now(UTC).isoformat(),
            },
        )
        _atomic_json(state_path, state)
    if set(state["observed_participants_complete"]) == set(pilot._selected_subjects(core)):
        state["status"] = "observed_complete_aggregation_pending"
        _atomic_json(state_path, state)
    return core.output_root


def _fold_path(core: pilot.PilotInputs, subject: str, run: int) -> Path:
    return _source_root(core, subject) / "folds" / subject / f"heldout-run-{run}.npz"


def _save_heatmap(path: Path, matrix: np.ndarray, times: np.ndarray, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.4), constrained_layout=True)
    image = ax.imshow(
        matrix,
        origin="upper",
        aspect="auto",
        extent=[times[0], times[-1], times[-1], times[0]],
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        interpolation="nearest",
    )
    ax.set_xlabel("Test time relative to speech onset (s)")
    ax.set_ylabel("Train time relative to speech onset (s)")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Pearson r")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def aggregate_observed(config_path: Path) -> Path:
    core = load_full_inputs(config_path)
    state_path = core.output_root / "RUN_STATE.json"
    state = json.loads(state_path.read_text())
    subjects = list(pilot._selected_subjects(core))
    if set(state["observed_participants_complete"]) != set(subjects):
        raise RuntimeError("All 31 observed participants must complete before aggregation")
    run_rows = []
    tuning_rows = []
    participant_matrices: dict[str, np.ndarray] = {}
    participant_r2: dict[str, np.ndarray] = {}
    participant_summary = []
    for subject in subjects:
        runs = sorted(core.execution.loc[core.execution.subject_id.eq(subject), "run"].astype(int))
        matrices = []
        r2_matrices = []
        for outer_run in runs:
            path = _fold_path(core, subject, outer_run)
            marker = json.loads(path.with_suffix(".json").read_text())
            with np.load(path, allow_pickle=False) as stored:
                matrix = stored["pearson_r"].astype(float)
                r2 = stored["r2"].astype(float)
                alphas = stored["alpha_grid"].astype(float)
                tuning_mean = stored["tuning_mean"].astype(float)
                selected_alpha = float(stored["selected_alpha"])
            matrices.append(matrix)
            r2_matrices.append(r2)
            run_rows.append(
                {
                    "subject_id": subject,
                    "dyad_id": core.metadata.loc[
                        core.metadata.subject_id.eq(subject), "dyad_id"
                    ].iloc[0],
                    "pilot_participant": subject in site_selection("duration_latency_pilot_participants"),
                    "outer_test_run": outer_run,
                    "events": marker["events"],
                    "selected_alpha": selected_alpha,
                    "lower_boundary": selected_alpha == alphas[0],
                    "upper_boundary": selected_alpha == alphas[-1],
                    "mean_matrix_r": float(np.nanmean(matrix)),
                    "mean_diagonal_r": float(np.nanmean(np.diag(matrix))),
                    "mean_matrix_r2": float(np.nanmean(r2)),
                    "mean_diagonal_r2": float(np.nanmean(np.diag(r2))),
                    "undefined_r_cells": int(np.count_nonzero(~np.isfinite(matrix))),
                    "undefined_r2_cells": int(np.count_nonzero(~np.isfinite(r2))),
                    "prediction_path": str(path),
                    "prediction_sha256": _sha256(path),
                }
            )
            for alpha_index, alpha in enumerate(alphas):
                tuning_rows.append(
                    {
                        "subject_id": subject,
                        "outer_test_run": outer_run,
                        "alpha_index": alpha_index,
                        "alpha": alpha,
                        "mean_inner_diagonal_r": tuning_mean[alpha_index],
                        "selected": alpha == selected_alpha,
                    }
                )
        participant_matrices[subject] = np.nanmean(np.stack(matrices), axis=0)
        participant_r2[subject] = np.nanmean(np.stack(r2_matrices), axis=0)
        dyad = str(core.metadata.loc[core.metadata.subject_id.eq(subject), "dyad_id"].iloc[0])
        pilot._atomic_npz(
            core.output_root / "observed" / "participant" / f"{subject}.npz",
            pearson_r=participant_matrices[subject],
            r2=participant_r2[subject],
            times=core.times,
            runs=np.asarray(runs, dtype=np.int16),
        )
        participant_summary.append(
            {
                "subject_id": subject,
                "dyad_id": dyad,
                "pilot_participant": subject in site_selection("duration_latency_pilot_participants"),
                "runs": len(runs),
                "events": int(core.metadata.subject_id.eq(subject).sum()),
                "mean_matrix_r": float(np.nanmean(participant_matrices[subject])),
                "mean_diagonal_r": float(np.nanmean(np.diag(participant_matrices[subject]))),
                "mean_matrix_r2": float(np.nanmean(participant_r2[subject])),
                "mean_diagonal_r2": float(np.nanmean(np.diag(participant_r2[subject]))),
            }
        )
    participant_table = pd.DataFrame(participant_summary)
    run_table = pd.DataFrame(run_rows)
    _atomic_csv(core.output_root / "tables" / "observed_outer_run_summary.csv", run_table)
    _atomic_csv(core.output_root / "tables" / "observed_participant_summary.csv", participant_table)
    _atomic_csv(core.output_root / "tables" / "observed_tuning_curves.csv", pd.DataFrame(tuning_rows))
    dyad_matrices: dict[str, np.ndarray] = {}
    dyad_r2: dict[str, np.ndarray] = {}
    dyad_rows = []
    for dyad, group in participant_table.groupby("dyad_id", sort=True):
        dyad_subjects = group.subject_id.tolist()
        matrix = np.nanmean(np.stack([participant_matrices[s] for s in dyad_subjects]), axis=0)
        r2 = np.nanmean(np.stack([participant_r2[s] for s in dyad_subjects]), axis=0)
        dyad_matrices[dyad] = matrix
        dyad_r2[dyad] = r2
        pilot._atomic_npz(
            core.output_root / "observed" / "dyad" / f"{dyad}.npz",
            pearson_r=matrix,
            r2=r2,
            times=core.times,
            participants=np.asarray(dyad_subjects),
        )
        dyad_rows.append(
            {
                "dyad_id": dyad,
                "participants": " | ".join(dyad_subjects),
                "participant_count": len(dyad_subjects),
                "mean_matrix_r": float(np.nanmean(matrix)),
                "mean_diagonal_r": float(np.nanmean(np.diag(matrix))),
                "mean_matrix_r2": float(np.nanmean(r2)),
                "mean_diagonal_r2": float(np.nanmean(np.diag(r2))),
            }
        )
    _atomic_csv(core.output_root / "tables" / "observed_dyad_summary.csv", pd.DataFrame(dyad_rows))
    participant_weighted_r = np.nanmean(np.stack(list(participant_matrices.values())), axis=0)
    participant_weighted_r2 = np.nanmean(np.stack(list(participant_r2.values())), axis=0)
    dyad_weighted_r = np.nanmean(np.stack(list(dyad_matrices.values())), axis=0)
    dyad_weighted_r2 = np.nanmean(np.stack(list(dyad_r2.values())), axis=0)
    pilot._atomic_npz(
        core.output_root / "observed" / "group" / "group_matrices.npz",
        participant_weighted_pearson_r=participant_weighted_r,
        participant_weighted_r2=participant_weighted_r2,
        dyad_weighted_pearson_r=dyad_weighted_r,
        dyad_weighted_r2=dyad_weighted_r2,
        times=core.times,
        participants=np.asarray(subjects),
        dyads=np.asarray(sorted(dyad_matrices)),
    )
    pilot_mean = np.nanmean(
        np.stack([participant_matrices[s] for s in site_selection("duration_latency_pilot_participants")]), axis=0
    )
    remaining = [s for s in subjects if s not in site_selection("duration_latency_pilot_participants")]
    remaining_mean = np.nanmean(
        np.stack([participant_matrices[s] for s in remaining]), axis=0
    )
    comparison = pd.DataFrame(
        [
            {
                "cohort": "pilot_3",
                "participants": 3,
                "mean_matrix_r": float(np.nanmean(pilot_mean)),
                "mean_diagonal_r": float(np.nanmean(np.diag(pilot_mean))),
                "mean_matrix_r2": float(
                    np.nanmean(np.stack([participant_r2[s] for s in site_selection("duration_latency_pilot_participants")]))
                ),
            },
            {
                "cohort": "remaining_28",
                "participants": 28,
                "mean_matrix_r": float(np.nanmean(remaining_mean)),
                "mean_diagonal_r": float(np.nanmean(np.diag(remaining_mean))),
                "mean_matrix_r2": float(
                    np.nanmean(np.stack([participant_r2[s] for s in remaining]))
                ),
            },
        ]
    )
    _atomic_csv(core.output_root / "tables" / "pilot_vs_remaining_descriptive.csv", comparison)
    _save_heatmap(
        core.output_root / "figures" / "observed_dyad_weighted_heatmap.png",
        dyad_weighted_r,
        core.times,
        "Full cohort: dyad-weighted held-out Pearson r",
    )
    _save_heatmap(
        core.output_root / "figures" / "observed_participant_weighted_heatmap.png",
        participant_weighted_r,
        core.times,
        "Full cohort: participant-weighted held-out Pearson r",
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    ax.plot(core.times, np.diag(pilot_mean), label="Pilot 3", linewidth=1.5)
    ax.plot(core.times, np.diag(remaining_mean), label="Remaining 28", linewidth=1.5)
    ax.plot(core.times, np.diag(dyad_weighted_r), label="Dyad-weighted full cohort", color="black", linewidth=2.2)
    ax.axhline(0, color="0.5", linewidth=0.8)
    ax.set(xlabel="Time relative to speech onset (s)", ylabel="Held-out Pearson r")
    ax.legend(frameon=False)
    figure = core.output_root / "figures" / "observed_diagonal_curves.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    state["status"] = "observed_aggregated_null_validation_pending"
    _atomic_json(state_path, state)
    _atomic_json(
        core.output_root / "observed" / "aggregation_summary.json",
        {
            "participants": len(subjects),
            "runs": len(run_table),
            "dyads": len(dyad_matrices),
            "pilot_participants": list(site_selection("duration_latency_pilot_participants")),
            "remaining_participants": remaining,
            "participant_weighted_mean_matrix_r": float(np.nanmean(participant_weighted_r)),
            "dyad_weighted_mean_matrix_r": float(np.nanmean(dyad_weighted_r)),
            "completed_at": datetime.now(UTC).isoformat(),
        },
    )
    pilot._atomic_text(
        core.output_root / "OBSERVED_REPORT.md",
        "\n".join(
            [
                "# Full-cohort observed temporal-generalisation analysis",
                "",
                "The unchanged verified Stream E voltage specification was applied to all 31 approved participants and 243 runs. The three pilot participants were reused only after exact configuration, input, software, implementation, and saved-score verification checks.",
                "",
                "## Pilot versus remaining cohort",
                "",
                comparison.to_markdown(index=False, floatfmt=".4f"),
                "",
                f"The participant-weighted full-matrix mean r was {np.nanmean(participant_weighted_r):.4f}; the dyad-weighted inferential group statistic averaged {np.nanmean(dyad_weighted_r):.4f} over the full matrix.",
                "",
                "These are descriptive observed results. Statistical claims require the separately frozen and validated circular-shift null.",
                "",
            ]
        ),
    )
    return core.output_root


def _reduced_components(metadata: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    fitted = np.empty(len(metadata), dtype=np.float64)
    residual = np.empty(len(metadata), dtype=np.float64)
    rows = []
    for subject, group in metadata.groupby("subject_id", sort=False):
        indices = group.index.to_numpy(int)
        design = pilot._control_design(group)
        target = group.log_self_duration.to_numpy(float)
        beta = np.linalg.lstsq(design, target, rcond=None)[0]
        fitted[indices] = design @ beta
        residual[indices] = target - fitted[indices]
        rows.append(
            {
                "subject_id": subject,
                "events": len(group),
                **{f"beta_{name}": value for name, value in zip(("intercept", *pilot.CONTROLS), beta, strict=True)},
                "residual_mean": float(residual[indices].mean()),
                "residual_sd_population": float(residual[indices].std(ddof=0)),
            }
        )
    return fitted, residual, pd.DataFrame(rows)


def _dyad_run_keys(metadata: pd.DataFrame) -> list[tuple[str, int]]:
    return sorted(
        {(str(dyad), int(run)) for dyad, run in metadata[["dyad_id", "run"]].itertuples(index=False)},
        key=lambda item: (item[0], item[1]),
    )


def _shift_fractions(seed: int, repetitions: Sequence[int], n_keys: int) -> np.ndarray:
    output = np.empty((len(repetitions), n_keys), dtype=np.float64)
    for row, repetition in enumerate(repetitions):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(repetition)]))
        output[row] = rng.random(n_keys)
    return output


def _null_targets(
    metadata: pd.DataFrame,
    fitted: np.ndarray,
    residual: np.ndarray,
    keys: Sequence[tuple[str, int]],
    fractions: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Construct one coherent event label vector per repetition."""

    targets = np.repeat(fitted[:, None], fractions.shape[0], axis=1)
    assignments = []
    key_position = {key: index for index, key in enumerate(keys)}
    for (dyad, run, subject), group in metadata.groupby(
        ["dyad_id", "run", "subject_id"], sort=False
    ):
        chronological = group.sort_values(["self_onset_s", "event_id"])
        indices = chronological.index.to_numpy(int)
        values = residual[indices]
        key_index = key_position[(str(dyad), int(run))]
        for repetition_row in range(fractions.shape[0]):
            fraction = float(fractions[repetition_row, key_index])
            offset = int(math.floor(fraction * len(indices)))
            targets[indices, repetition_row] += np.roll(values, offset)
            assignments.append(
                {
                    "repetition_row": repetition_row,
                    "dyad_id": dyad,
                    "run": int(run),
                    "subject_id": subject,
                    "events": len(indices),
                    "shared_fraction": fraction,
                    "speaker_offset": offset,
                }
            )
    return targets, pd.DataFrame(assignments)


def _batch_control_residuals(
    train_metadata: pd.DataFrame,
    test_metadata: pd.DataFrame,
    train_targets: np.ndarray,
    test_targets: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    c_train = pilot._control_design(train_metadata)
    c_test = pilot._control_design(test_metadata)
    coefficients = np.linalg.lstsq(c_train, train_targets, rcond=None)[0]
    return train_targets - c_train @ coefficients, test_targets - c_test @ coefficients


def _eeg_control_residuals(
    train_metadata: pd.DataFrame,
    test_metadata: pd.DataFrame,
    train_eeg: np.ndarray,
    test_eeg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    c_train = pilot._control_design(train_metadata)
    c_test = pilot._control_design(test_metadata)
    shape = train_eeg.shape
    flat = train_eeg.reshape(shape[0], -1)
    beta = np.linalg.lstsq(c_train, flat, rcond=None)[0]
    return (
        (flat - c_train @ beta).reshape(shape).astype(np.float32),
        (test_eeg.reshape(test_eeg.shape[0], -1) - c_test @ beta)
        .reshape(test_eeg.shape)
        .astype(np.float32),
    )


def _batch_correlations(observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Column-wise correlations for event-by-model matrices."""

    truth = observed - observed.mean(axis=0, keepdims=True)
    fitted = predicted - predicted.mean(axis=0, keepdims=True)
    numerator = np.sum(truth * fitted, axis=0)
    denominator = np.sqrt(np.sum(truth**2, axis=0) * np.sum(fitted**2, axis=0))
    return np.divide(
        numerator,
        denominator,
        out=np.full(numerator.shape, np.nan),
        where=denominator > 0,
    )


def _batch_diagonal_tuning(
    train_eeg: np.ndarray,
    train_targets: np.ndarray,
    validation_eeg: np.ndarray,
    validation_targets: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    """Return alpha-by-repetition sums over the 128 diagonal time samples."""

    n_repetitions = train_targets.shape[1]
    score_sum = np.zeros((len(alphas), n_repetitions), dtype=np.float64)
    score_count = np.zeros_like(score_sum, dtype=np.int16)
    y_mean = train_targets.mean(axis=0)
    y_centered = train_targets - y_mean[None, :]
    for time_index in range(train_eeg.shape[2]):
        x = train_eeg[:, :, time_index].astype(np.float64)
        mean = x.mean(axis=0)
        std = x.std(axis=0, ddof=0)
        if np.any(std <= 0):
            continue
        z = (x - mean) / std
        z_mean = z.mean(axis=0)
        centered = z - z_mean
        values, vectors = np.linalg.eigh(centered.T @ centered)
        cross = vectors.T @ (centered.T @ y_centered)
        z_validation = (validation_eeg[:, :, time_index] - mean[None, :]) / std[None, :]
        for alpha_index, alpha in enumerate(alphas):
            weights = vectors @ (cross / (values[:, None] + alpha))
            intercept = y_mean - z_mean @ weights
            predictions = intercept[None, :] + z_validation @ weights
            scores = _batch_correlations(validation_targets, predictions)
            finite = np.isfinite(scores)
            score_sum[alpha_index, finite] += scores[finite]
            score_count[alpha_index, finite] += 1
    return np.divide(
        score_sum,
        score_count,
        out=np.full_like(score_sum, np.nan),
        where=score_count > 0,
    )


def _batch_temporal_correlations(
    train_eeg: np.ndarray,
    train_targets: np.ndarray,
    test_eeg: np.ndarray,
    test_targets: np.ndarray,
    selected_alphas: np.ndarray,
) -> np.ndarray:
    """Return repetition-by-train-time-by-test-time held-out correlations."""

    n_times = train_eeg.shape[2]
    n_repetitions = train_targets.shape[1]
    output = np.full((n_repetitions, n_times, n_times), np.nan, dtype=np.float32)
    y_mean = train_targets.mean(axis=0)
    y_centered = train_targets - y_mean[None, :]
    for train_time in range(n_times):
        x = train_eeg[:, :, train_time].astype(np.float64)
        mean = x.mean(axis=0)
        std = x.std(axis=0, ddof=0)
        if np.any(std <= 0):
            continue
        z = (x - mean) / std
        z_mean = z.mean(axis=0)
        centered = z - z_mean
        values, vectors = np.linalg.eigh(centered.T @ centered)
        cross = vectors.T @ (centered.T @ y_centered)
        inverse = 1.0 / (values[:, None] + selected_alphas[None, :])
        weights = vectors @ (cross * inverse)
        intercept = y_mean - z_mean @ weights
        standardized_test = (
            test_eeg.astype(np.float64) - mean[None, :, None]
        ) / std[None, :, None]
        predictions = intercept[None, None, :] + np.einsum(
            "ect,cb->etb", standardized_test, weights, optimize=True
        )
        for test_time in range(n_times):
            output[:, train_time, test_time] = _batch_correlations(
                test_targets, predictions[:, test_time, :]
            ).astype(np.float32)
    return output


def _synthetic_dataset(seed: int, planted: bool) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    rows = []
    eeg: dict[str, list[np.ndarray]] = {}
    event_counter = 0
    for dyad_index in range(4):
        dyad = f"synthetic-dyad-{dyad_index:02d}"
        for run in (1, 2, 3):
            shared_steps = rng.normal(size=34)
            shared = np.empty_like(shared_steps)
            shared[0] = shared_steps[0]
            for index in range(1, len(shared)):
                shared[index] = 0.75 * shared[index - 1] + shared_steps[index]
            for speaker in range(2):
                subject = f"synthetic-sub-{2 * dyad_index + speaker:02d}"
                n_events = int(rng.integers(18, 27))
                times = np.cumsum(rng.exponential(scale=8.0, size=n_events))
                times = 235 * times / times[-1]
                latency = 0.45 * np.interp(times, np.linspace(0, 235, len(shared)), shared) + rng.normal(scale=0.7, size=n_events)
                other = 0.35 * latency + rng.normal(scale=0.8, size=n_events)
                innovation = rng.normal(scale=0.65, size=n_events)
                serial = np.empty(n_events)
                serial[0] = innovation[0]
                for index in range(1, n_events):
                    serial[index] = 0.7 * serial[index - 1] + innovation[index]
                paired = np.interp(times, np.linspace(0, 235, len(shared)), shared)
                residual = 0.55 * serial + 0.35 * paired + rng.normal(scale=0.25, size=n_events)
                target = 0.4 * latency + 0.35 * other + 0.002 * times + 0.04 * run + residual
                signal = rng.normal(scale=0.8, size=(n_events, 6, 8))
                signal += latency[:, None, None] * rng.normal(scale=0.15, size=(1, 6, 8))
                signal += other[:, None, None] * rng.normal(scale=0.12, size=(1, 6, 8))
                if planted:
                    pattern = np.array([1.0, -0.6, 0.4, 0.0, 0.0, 0.0])
                    for time_index in (3, 4, 5):
                        signal[:, :, time_index] += 0.85 * residual[:, None] * pattern[None, :]
                eeg.setdefault(subject, []).append(signal.astype(np.float32))
                for local, time_value in enumerate(times):
                    rows.append(
                        {
                            "event_id": f"synthetic-{event_counter:05d}",
                            "subject_id": subject,
                            "partner_subject_id": f"synthetic-sub-{2 * dyad_index + (1-speaker):02d}",
                            "dyad_id": dyad,
                            "run": run,
                            "self_onset_s": float(time_value),
                            "time_within_run": float(time_value),
                            "latency": float(latency[local]),
                            "log_other_duration": float(other[local]),
                            "log_self_duration": float(target[local]),
                        }
                    )
                    event_counter += 1
    metadata = pd.DataFrame(rows)
    arrays = {subject: np.concatenate(parts) for subject, parts in eeg.items()}
    return metadata, arrays


def _synthetic_group_decode(
    metadata: pd.DataFrame,
    eeg_by_subject: Mapping[str, np.ndarray],
    targets: np.ndarray,
) -> np.ndarray:
    alphas = np.logspace(-4, 6, 21)
    participant_matrices: dict[str, np.ndarray] = {}
    for subject, subject_metadata in metadata.groupby("subject_id", sort=False):
        subject_indices = subject_metadata.index.to_numpy(int)
        subject_targets = targets[subject_indices]
        eeg = eeg_by_subject[subject]
        runs = sorted(subject_metadata.run.unique())
        run_matrices = []
        for outer_run in runs:
            inner_scores = np.zeros((len(alphas), targets.shape[1]), dtype=float)
            inner_counts = np.zeros_like(inner_scores, dtype=int)
            for inner_validation in (run for run in runs if run != outer_run):
                train_mask = ~subject_metadata.run.isin((outer_run, inner_validation)).to_numpy()
                validation_mask = subject_metadata.run.eq(inner_validation).to_numpy()
                train_meta = subject_metadata.loc[train_mask]
                validation_meta = subject_metadata.loc[validation_mask]
                train_y, validation_y = _batch_control_residuals(
                    train_meta,
                    validation_meta,
                    subject_targets[train_mask],
                    subject_targets[validation_mask],
                )
                train_x, validation_x = _eeg_control_residuals(
                    train_meta,
                    validation_meta,
                    eeg[train_mask],
                    eeg[validation_mask],
                )
                scores = _batch_diagonal_tuning(
                    train_x, train_y, validation_x, validation_y, alphas
                )
                finite = np.isfinite(scores)
                inner_scores[finite] += scores[finite]
                inner_counts[finite] += 1
            mean_scores = np.divide(
                inner_scores,
                inner_counts,
                out=np.full_like(inner_scores, np.nan),
                where=inner_counts > 0,
            )
            selected = np.empty(targets.shape[1], dtype=float)
            for repetition in range(targets.shape[1]):
                selected[repetition] = pilot._select_decoder_alpha(
                    mean_scores[:, repetition], alphas
                )
            train_mask = subject_metadata.run.ne(outer_run).to_numpy()
            test_mask = ~train_mask
            train_meta = subject_metadata.loc[train_mask]
            test_meta = subject_metadata.loc[test_mask]
            train_y, test_y = _batch_control_residuals(
                train_meta,
                test_meta,
                subject_targets[train_mask],
                subject_targets[test_mask],
            )
            train_x, test_x = _eeg_control_residuals(
                train_meta, test_meta, eeg[train_mask], eeg[test_mask]
            )
            run_matrices.append(
                _batch_temporal_correlations(train_x, train_y, test_x, test_y, selected)
            )
        participant_matrices[subject] = np.nanmean(np.stack(run_matrices), axis=0)
    dyads = []
    for _, group in metadata[["subject_id", "dyad_id"]].drop_duplicates().groupby("dyad_id"):
        dyads.append(
            np.nanmean(
                np.stack([participant_matrices[subject] for subject in group.subject_id]),
                axis=0,
            )
        )
    return np.nanmean(np.stack(dyads), axis=0)


def validate_null(config_path: Path) -> dict[str, Any]:
    core = load_full_inputs(config_path)
    if not (core.output_root / "frozen" / "observed_protocol.json").is_file():
        raise RuntimeError("Observed protocol must be frozen before null validation")
    config = core.config["validation"]
    seed = int(config["synthetic_seed"])
    repetitions = int(config["synthetic_repetitions"])
    null_rejections = 0
    planted_detections = 0
    dataset_rows = []
    engineering_checks: dict[str, bool] = {}
    for planted, count, label in (
        (False, int(config["synthetic_null_datasets"]), "null"),
        (True, int(config["synthetic_planted_datasets"]), "planted"),
    ):
        for dataset_index in range(count):
            metadata, eeg = _synthetic_dataset(seed + 1000 * int(planted) + dataset_index, planted)
            fitted, residual, _ = _reduced_components(metadata)
            keys = _dyad_run_keys(metadata)
            fractions = _shift_fractions(seed + dataset_index, range(repetitions), len(keys))
            null_targets, assignments = _null_targets(
                metadata, fitted, residual, keys, fractions
            )
            all_targets = np.column_stack(
                (metadata.log_self_duration.to_numpy(float), null_targets)
            )
            group = _synthetic_group_decode(metadata, eeg, all_targets)
            observed = group[0]
            maxima = np.nanmax(group[1:], axis=(1, 2))
            p_value = (1 + int(np.count_nonzero(maxima >= np.nanmax(observed)))) / (
                repetitions + 1
            )
            detected = p_value <= 0.05
            if planted:
                planted_detections += int(detected)
            else:
                null_rejections += int(detected)
            dataset_rows.append(
                {
                    "dataset_type": label,
                    "dataset_index": dataset_index,
                    "observed_maximum": float(np.nanmax(observed)),
                    "corrected_minimum_p": p_value,
                    "detected": detected,
                }
            )
            if not engineering_checks:
                assignment_counts = assignments.groupby(
                    ["repetition_row", "dyad_id", "run", "subject_id"]
                ).size()
                coupling = assignments.groupby(
                    ["repetition_row", "dyad_id", "run"]
                ).shared_fraction.nunique()
                regenerated, _ = _null_targets(metadata, fitted, residual, keys, fractions)
                engineering_checks = {
                    "one_assignment_per_participant_run_repetition": bool((assignment_counts == 1).all()),
                    "shared_fraction_within_dyad_run": bool((coupling == 1).all()),
                    "offsets_within_run_boundaries": bool(
                        ((assignments.speaker_offset >= 0) & (assignments.speaker_offset < assignments.events)).all()
                    ),
                    "deterministic_regeneration": bool(np.array_equal(null_targets, regenerated)),
                    "zero_offset_in_support_and_realised": bool((assignments.speaker_offset == 0).any()),
                    "full_event_target_is_coherent": bool(np.isfinite(null_targets).all()),
                }
    bounded_pass = bool(
        null_rejections <= int(config["bounded_null_rejections_max"])
        and planted_detections >= int(config["bounded_planted_detections_min"])
    )
    residual_fitted, residual_values, reduced_table = _reduced_components(core.metadata)
    del residual_fitted
    stationarity_rows = []
    for (subject, run), group in core.metadata.groupby(["subject_id", "run"]):
        indices = group.sort_values(["self_onset_s", "event_id"]).index.to_numpy(int)
        values = residual_values[indices]
        times = core.metadata.loc[indices, "self_onset_s"].to_numpy(float)
        correlation = float(np.corrcoef(times, values)[0, 1]) if len(values) > 2 else np.nan
        midpoint = len(values) // 2
        first_var = float(np.var(values[:midpoint])) if midpoint > 1 else np.nan
        second_var = float(np.var(values[midpoint:])) if len(values) - midpoint > 1 else np.nan
        stationarity_rows.append(
            {
                "subject_id": subject,
                "run": int(run),
                "events": len(values),
                "residual_time_pearson_r": correlation,
                "first_half_variance": first_var,
                "second_half_variance": second_var,
                "variance_ratio_second_over_first": second_var / first_var if first_var > 0 else np.nan,
            }
        )
    _atomic_csv(core.output_root / "null" / "validation" / "synthetic_datasets.csv", pd.DataFrame(dataset_rows))
    _atomic_csv(core.output_root / "null" / "validation" / "reduced_model_coefficients.csv", reduced_table)
    _atomic_csv(core.output_root / "null" / "validation" / "real_residual_stationarity_diagnostics.csv", pd.DataFrame(stationarity_rows))
    result = {
        "status": "passed" if all(engineering_checks.values()) and bounded_pass else "failed",
        "engineering_checks": engineering_checks,
        "bounded_synthetic": {
            "null_datasets": int(config["synthetic_null_datasets"]),
            "null_rejections": null_rejections,
            "maximum_allowed_null_rejections": int(config["bounded_null_rejections_max"]),
            "planted_datasets": int(config["synthetic_planted_datasets"]),
            "planted_detections": planted_detections,
            "minimum_required_planted_detections": int(config["bounded_planted_detections_min"]),
            "passed": bounded_pass,
        },
        "assumptions": {
            "required": (
                "Reduced-model residual sequences are approximately stationary/exchangeable under circular "
                "translations within participant-run; the wrap boundary is treated as permissible."
            ),
            "paired_speaker_limit": (
                "A shared fraction couples dyad/run shifts, but unequal event counts and irregular timing mean "
                "cross-speaker temporal dependence is not preserved exactly."
            ),
            "full_dataset_reduced_model_approximation": (
                "Participant-level reduced-model nuisance parameters use all approved events solely to construct "
                "coherent null labels; every predictive target regression is nevertheless refit inside its CV partition."
            ),
            "validation_scope": str(config["statement"]),
        },
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(core.output_root / "null" / "validation" / "validation_report.json", result)
    pilot._atomic_text(
        core.output_root / "NULL_VALIDATION.md",
        "\n".join(
            [
                "# Circular-shift null validation",
                "",
                f"Status: **{result['status']}**.",
                "",
                f"Bounded synthetic null rejections: {null_rejections}/{int(config['synthetic_null_datasets'])}; planted detections: {planted_detections}/{int(config['synthetic_planted_datasets'])}.",
                "",
                "The checks establish coherent event assignments, within-run boundaries, deterministic regeneration, shared dyad/run fractions, the inclusion of zero offsets, and bounded behaviour in the specified synthetic scenarios. They do not establish general false-positive calibration.",
                "",
                "The method assumes approximate circular stationarity/exchangeability of reduced-model residual sequences within participant-runs. Shared fractions couple paired speakers, but unequal event counts and irregular event timing prevent exact preservation of cross-speaker temporal dependence.",
                "",
                "Participant-level reduced models use all approved events solely to construct one coherent null label vector per repetition. All predictive target residualisation, penalty selection, and outer fitting are refit within their applicable cross-validation partitions.",
                "",
            ]
        ),
    )
    return result


def freeze_null(config_path: Path) -> dict[str, Any]:
    core = load_full_inputs(config_path)
    validation_path = core.output_root / "null" / "validation" / "validation_report.json"
    if not validation_path.is_file():
        raise RuntimeError("Bounded null validation is required")
    validation = json.loads(validation_path.read_text())
    if validation["status"] != "passed":
        raise RuntimeError("Null validation failed; inferential execution is withheld")
    repetitions = int(core.config["null"]["repetitions"])
    keys = _dyad_run_keys(core.metadata)
    fractions = _shift_fractions(
        int(core.config["null"]["master_seed"]), range(repetitions), len(keys)
    )
    frozen = core.output_root / "null" / "frozen"
    frozen.mkdir(parents=True, exist_ok=True)
    pilot._atomic_npz(
        frozen / "shift_fractions.npz",
        fractions=fractions,
        dyad_ids=np.asarray([key[0] for key in keys]),
        runs=np.asarray([key[1] for key in keys], dtype=np.int16),
        repetitions=np.arange(repetitions, dtype=np.int32),
    )
    fitted, residual, reduced = _reduced_components(core.metadata)
    pilot._atomic_npz(
        frozen / "reduced_components.npz",
        event_ids=np.asarray(core.metadata.event_id.astype(str).tolist(), dtype="U"),
        fitted=fitted,
        residual=residual,
    )
    _atomic_csv(frozen / "reduced_model_coefficients.csv", reduced)
    specification = {
        "status": "frozen_before_real_null_statistics",
        "algorithm": core.config["null"],
        "group_statistic": (
            "arithmetic run mean within participant; arithmetic available-participant mean within dyad; "
            "arithmetic mean across dyads at each train-time/test-time cell"
        ),
        "primary_alternative": "positive duration tracking",
        "same_realisation_full_matrix": True,
        "diagonal_separate_correction": False,
        "shift_fractions_sha256": _sha256(frozen / "shift_fractions.npz"),
        "reduced_components_sha256": _sha256(frozen / "reduced_components.npz"),
        "validation_sha256": _sha256(validation_path),
        "configuration_sha256": _sha256(core.config_path),
        "implementation_sha256": _sha256(Path(__file__)),
        "repository_head": pilot._git(core.repository, "rev-parse", "HEAD"),
        "working_tree_status": pilot._git(core.repository, "status", "--short"),
        "frozen_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(frozen / "null_specification.json", specification)
    return specification


def _load_null_frozen(
    core: pilot.PilotInputs, repetitions: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, int]], np.ndarray]:
    frozen = core.output_root / "null" / "frozen"
    with np.load(frozen / "reduced_components.npz", allow_pickle=False) as stored:
        event_ids = stored["event_ids"].astype(str).tolist()
        fitted = stored["fitted"].astype(float)
        residual = stored["residual"].astype(float)
    if event_ids != core.metadata.event_id.astype(str).tolist():
        raise ValueError("Frozen null event order differs from approved metadata")
    with np.load(frozen / "shift_fractions.npz", allow_pickle=False) as stored:
        all_fractions = stored["fractions"].astype(float)
        keys = list(
            zip(
                stored["dyad_ids"].astype(str).tolist(),
                stored["runs"].astype(int).tolist(),
                strict=True,
            )
        )
    return fitted, residual, keys, all_fractions[np.asarray(repetitions, dtype=int)]


def _participant_null_batch(
    core: pilot.PilotInputs,
    subject: str,
    repetitions: Sequence[int],
) -> dict[str, np.ndarray]:
    fitted, residual, keys, fractions = _load_null_frozen(core, repetitions)
    targets, _ = _null_targets(core.metadata, fitted, residual, keys, fractions)
    subject_metadata = core.metadata.loc[core.metadata.subject_id.eq(subject)]
    source_core = _source_core(core, subject)
    runs = sorted(subject_metadata.run.astype(int).unique())
    alphas = np.logspace(-4, 6, 21)
    matrix_sum = np.zeros((len(repetitions), 128, 128), dtype=np.float64)
    matrix_count = np.zeros_like(matrix_sum, dtype=np.int16)
    selected_penalties = np.empty((len(runs), len(repetitions)), dtype=np.float64)
    tuning_paths = np.empty((len(runs), len(alphas), len(repetitions)), dtype=np.float32)
    for outer_position, outer_run in enumerate(runs):
        inner_runs = [run for run in runs if run != outer_run]
        score_sum = np.zeros((len(alphas), len(repetitions)), dtype=np.float64)
        score_count = np.zeros_like(score_sum, dtype=np.int16)
        for inner_validation in inner_runs:
            training_targets = [
                run for run in runs if run not in {outer_run, inner_validation}
            ]
            train_metadata, train_eeg = pilot._concatenate_adjusted(
                source_core,
                subject,
                {
                    target: frozenset((outer_run, inner_validation, target))
                    for target in training_targets
                },
            )
            validation_metadata, validation_eeg = pilot._load_adjusted(
                source_core,
                subject,
                frozenset((outer_run, inner_validation)),
                inner_validation,
            )
            train_y, validation_y = _batch_control_residuals(
                train_metadata,
                validation_metadata,
                targets[train_metadata.index.to_numpy(int)],
                targets[validation_metadata.index.to_numpy(int)],
            )
            train_x, validation_x = _eeg_control_residuals(
                train_metadata, validation_metadata, train_eeg, validation_eeg
            )
            scores = _batch_diagonal_tuning(
                train_x, train_y, validation_x, validation_y, alphas
            )
            finite = np.isfinite(scores)
            score_sum[finite] += scores[finite]
            score_count[finite] += 1
        mean_scores = np.divide(
            score_sum,
            score_count,
            out=np.full_like(score_sum, np.nan),
            where=score_count > 0,
        )
        tuning_paths[outer_position] = mean_scores.astype(np.float32)
        selected = np.empty(len(repetitions), dtype=np.float64)
        for repetition_index in range(len(repetitions)):
            selected[repetition_index] = pilot._select_decoder_alpha(
                mean_scores[:, repetition_index], alphas
            )
        selected_penalties[outer_position] = selected
        outer_training = [run for run in runs if run != outer_run]
        train_metadata, train_eeg = pilot._concatenate_adjusted(
            source_core,
            subject,
            {target: frozenset((outer_run, target)) for target in outer_training},
        )
        test_metadata, test_eeg = pilot._load_adjusted(
            source_core, subject, frozenset((outer_run,)), outer_run
        )
        train_y, test_y = _batch_control_residuals(
            train_metadata,
            test_metadata,
            targets[train_metadata.index.to_numpy(int)],
            targets[test_metadata.index.to_numpy(int)],
        )
        train_x, test_x = _eeg_control_residuals(
            train_metadata, test_metadata, train_eeg, test_eeg
        )
        matrix = _batch_temporal_correlations(
            train_x, train_y, test_x, test_y, selected
        ).astype(np.float64)
        finite = np.isfinite(matrix)
        matrix_sum[finite] += matrix[finite]
        matrix_count[finite] += 1
    mean_matrix = np.divide(
        matrix_sum,
        matrix_count,
        out=np.full_like(matrix_sum, np.nan),
        where=matrix_count > 0,
    ).astype(np.float32)
    return {
        "pearson_r": mean_matrix,
        "defined_run_counts": matrix_count,
        "selected_penalties": selected_penalties,
        "tuning_paths": tuning_paths,
        "runs": np.asarray(runs, dtype=np.int16),
        "alpha_grid": alphas,
    }


def benchmark_null(config_path: Path) -> dict[str, Any]:
    core = load_full_inputs(config_path)
    specification = core.output_root / "null" / "frozen" / "null_specification.json"
    if not specification.is_file():
        raise RuntimeError("Null specification must be frozen before benchmarking")
    _resource_guard(core)
    benchmark_repetitions = list(range(10))
    subjects = list(pilot._selected_subjects(core))
    started = time.perf_counter()
    peak_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    hashes = []
    for subject in subjects:
        result = _participant_null_batch(core, subject, benchmark_repetitions)
        hashes.append(
            pilot._sha256_json(
                {
                    "subject": subject,
                    "shape": result["pearson_r"].shape,
                    "sum": float(np.nansum(result["pearson_r"])),
                }
            )
        )
    elapsed = time.perf_counter() - started
    batch_size = int(core.config["null"]["batch_size"])
    repetitions = int(core.config["null"]["repetitions"])
    projected_seconds = elapsed / len(benchmark_repetitions) * repetitions
    participant_batch_bytes = 31 * math.ceil(repetitions / batch_size) * batch_size * 128 * 128 * 4
    group_bytes = repetitions * 128 * 128 * 4
    projected_storage = participant_batch_bytes + group_bytes
    result = {
        "status": "complete_no_observed_comparison_or_null_p_values",
        "complete_repetitions_benchmarked": len(benchmark_repetitions),
        "participants_per_repetition": len(subjects),
        "elapsed_seconds": elapsed,
        "seconds_per_complete_repetition": elapsed / len(benchmark_repetitions),
        "projected_1000_wall_hours": projected_seconds / 3600,
        "projected_wall_hours_with_25_percent_contingency": projected_seconds * 1.25 / 3600,
        "projected_storage_gib": projected_storage / 1024**3,
        "peak_rss_raw_before": peak_before,
        "peak_rss_raw_after": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "result_blind_hashes": hashes,
        "within_limits": bool(
            projected_seconds * 1.25 / 3600
            <= float(core.config["resources"]["null_wall_limit_hours"])
            and projected_storage / 1024**3
            <= float(core.config["resources"]["null_storage_limit_gib"])
        ),
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(core.output_root / "null" / "frozen" / "runtime_benchmark.json", result)
    return result


def _null_batch_path(core: pilot.PilotInputs, subject: str, start: int, stop: int) -> Path:
    return (
        core.output_root
        / "null"
        / "participant_batches"
        / subject
        / f"repetitions-{start:04d}-{stop - 1:04d}.npz"
    )


def run_null(config_path: Path, *, max_batches: int | None = None) -> Path:
    core = load_full_inputs(config_path)
    specification = core.output_root / "null" / "frozen" / "null_specification.json"
    benchmark_path = core.output_root / "null" / "frozen" / "runtime_benchmark.json"
    if not specification.is_file() or not benchmark_path.is_file():
        raise RuntimeError("Frozen null specification and benchmark are required")
    benchmark = json.loads(benchmark_path.read_text())
    if not benchmark["within_limits"]:
        raise RuntimeError("The 1,000-repetition null exceeds frozen project limits")
    frozen = json.loads(specification.read_text())
    if frozen["implementation_sha256"] != _sha256(Path(__file__)):
        raise RuntimeError("Null implementation changed after freeze")
    _resource_guard(core)
    repetitions = int(core.config["null"]["repetitions"])
    batch_size = int(core.config["null"]["batch_size"])
    subjects = list(pilot._selected_subjects(core))
    state_path = core.output_root / "RUN_STATE.json"
    state = json.loads(state_path.read_text())
    completed_this_call = 0
    for start in range(0, repetitions, batch_size):
        stop = min(repetitions, start + batch_size)
        for subject in subjects:
            path = _null_batch_path(core, subject, start, stop)
            marker = path.with_suffix(".json")
            if path.is_file() and marker.is_file():
                value = json.loads(marker.read_text())
                if value.get("npz_sha256") == _sha256(path):
                    continue
            _resource_guard(core)
            started = time.perf_counter()
            result = _participant_null_batch(core, subject, list(range(start, stop)))
            pilot._atomic_npz(
                path,
                pearson_r=result["pearson_r"],
                defined_run_counts=result["defined_run_counts"],
                selected_penalties=result["selected_penalties"],
                tuning_paths=result["tuning_paths"],
                runs=result["runs"],
                alpha_grid=result["alpha_grid"],
                repetitions=np.arange(start, stop, dtype=np.int32),
            )
            _atomic_json(
                marker,
                {
                    "subject_id": subject,
                    "start": start,
                    "stop": stop,
                    "elapsed_seconds": time.perf_counter() - started,
                    "npz_sha256": _sha256(path),
                    "completed_at": datetime.now(UTC).isoformat(),
                },
            )
            key = f"{subject}/{start}:{stop}"
            if key not in state["null_batches_complete"]:
                state["null_batches_complete"].append(key)
            state["status"] = "null_in_progress"
            _atomic_json(state_path, state)
        completed_this_call += 1
        if max_batches is not None and completed_this_call >= max_batches:
            break
    expected = {
        f"{subject}/{start}:{min(repetitions, start + batch_size)}"
        for start in range(0, repetitions, batch_size)
        for subject in subjects
    }
    if expected.issubset(set(state["null_batches_complete"])):
        state["status"] = "null_complete_inference_pending"
        _atomic_json(state_path, state)
    return core.output_root


def null_inference(config_path: Path) -> Path:
    core = load_full_inputs(config_path)
    state_path = core.output_root / "RUN_STATE.json"
    state = json.loads(state_path.read_text())
    if state.get("status") != "null_complete_inference_pending":
        raise RuntimeError("All null participant batches must complete before inference")
    subjects = list(pilot._selected_subjects(core))
    subject_dyads = (
        core.metadata[["subject_id", "dyad_id"]]
        .drop_duplicates()
        .set_index("subject_id")
        .dyad_id.astype(str)
        .to_dict()
    )
    dyads = sorted(set(subject_dyads.values()))
    repetitions = int(core.config["null"]["repetitions"])
    batch_size = int(core.config["null"]["batch_size"])
    group_parts = []
    maxima_parts = []
    penalty_rows = []
    for start in range(0, repetitions, batch_size):
        stop = min(repetitions, start + batch_size)
        participant_values = {}
        for subject in subjects:
            path = _null_batch_path(core, subject, start, stop)
            with np.load(path, allow_pickle=False) as stored:
                participant_values[subject] = stored["pearson_r"].astype(np.float64)
                penalties = stored["selected_penalties"].astype(float)
                runs = stored["runs"].astype(int)
                for run_position, run in enumerate(runs):
                    for repetition_position, repetition in enumerate(range(start, stop)):
                        penalty_rows.append(
                            {
                                "repetition": repetition,
                                "subject_id": subject,
                                "outer_test_run": int(run),
                                "selected_alpha": penalties[run_position, repetition_position],
                            }
                        )
        dyad_values = []
        for dyad in dyads:
            available = [
                participant_values[subject]
                for subject in subjects
                if subject_dyads[subject] == dyad
            ]
            dyad_values.append(np.nanmean(np.stack(available), axis=0))
        group = np.nanmean(np.stack(dyad_values), axis=0).astype(np.float32)
        maxima = np.nanmax(group, axis=(1, 2)).astype(np.float64)
        path = (
            core.output_root
            / "null"
            / "group_batches"
            / f"repetitions-{start:04d}-{stop - 1:04d}.npz"
        )
        pilot._atomic_npz(
            path,
            pearson_r=group,
            maxima=maxima,
            repetitions=np.arange(start, stop, dtype=np.int32),
            dyads=np.asarray(dyads),
        )
        group_parts.append(group)
        maxima_parts.append(maxima)
    group_null = np.concatenate(group_parts, axis=0)
    maxima = np.concatenate(maxima_parts)
    observed_path = core.output_root / "observed" / "group" / "group_matrices.npz"
    with np.load(observed_path, allow_pickle=False) as stored:
        observed = stored["dyad_weighted_pearson_r"].astype(float)
    exceedances = np.sum(maxima[:, None, None] >= observed[None, :, :], axis=0)
    corrected_p = (1.0 + exceedances) / (repetitions + 1.0)
    result_path = core.output_root / "null" / "group_inference.npz"
    pilot._atomic_npz(
        result_path,
        observed_dyad_weighted_pearson_r=observed,
        null_group_pearson_r=group_null,
        null_maxima=maxima,
        corrected_p=corrected_p,
        exceedance_counts=exceedances.astype(np.int16),
        times=core.times,
        repetitions=np.arange(repetitions, dtype=np.int32),
    )
    _atomic_csv(
        core.output_root / "tables" / "null_selected_penalties.csv",
        pd.DataFrame(penalty_rows),
    )
    minimum_p = float(np.nanmin(corrected_p))
    significant = corrected_p <= 0.05
    summary = {
        "status": "complete",
        "repetitions": repetitions,
        "dyads": len(dyads),
        "minimum_corrected_p": minimum_p,
        "cells_corrected_p_le_0_05": int(np.count_nonzero(significant)),
        "null_maximum_mean": float(maxima.mean()),
        "null_maximum_sd": float(maxima.std(ddof=0)),
        "null_maximum_min": float(maxima.min()),
        "null_maximum_max": float(maxima.max()),
        "primary_alternative": "positive",
        "correction_domain": "full 128 by 128 train-time by test-time matrix",
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(core.output_root / "null" / "inference_summary.json", summary)
    _save_heatmap(
        core.output_root / "figures" / "corrected_p_heatmap.png",
        1.0 - corrected_p,
        core.times,
        "One-sided max-corrected significance display (1 - p)",
    )
    state["status"] = "null_inference_complete_verification_pending"
    _atomic_json(state_path, state)
    return core.output_root


def _independent_null_participant(
    core: pilot.PilotInputs, subject: str, repetition: int
) -> np.ndarray:
    fitted, residual, keys, fractions = _load_null_frozen(core, [repetition])
    targets, _ = _null_targets(core.metadata, fitted, residual, keys, fractions)
    source_core = _source_core(core, subject)
    metadata = core.metadata.loc[core.metadata.subject_id.eq(subject)]
    runs = sorted(metadata.run.unique())
    alphas = np.logspace(-4, 6, 21)
    matrices = []
    for outer_run in runs:
        fold_paths = []
        for inner_validation in (run for run in runs if run != outer_run):
            training_targets = [run for run in runs if run not in {outer_run, inner_validation}]
            train_meta, train_eeg = pilot._concatenate_adjusted(
                source_core,
                subject,
                {
                    target: frozenset((outer_run, inner_validation, target))
                    for target in training_targets
                },
            )
            valid_meta, valid_eeg = pilot._load_adjusted(
                source_core, subject, frozenset((outer_run, inner_validation)), inner_validation
            )
            residualized = pilot._control_residualize(
                train_meta,
                valid_meta,
                targets[train_meta.index, 0],
                targets[valid_meta.index, 0],
                train_eeg,
                valid_eeg,
            )
            fold_paths.append(
                pilot._diagonal_ridge_path(
                    residualized[2], residualized[0], residualized[3], residualized[1], alphas
                )
            )
        mean_path = np.nanmean(np.stack(fold_paths), axis=(0, 1))
        selected = pilot._select_decoder_alpha(mean_path, alphas)
        train_targets = [run for run in runs if run != outer_run]
        train_meta, train_eeg = pilot._concatenate_adjusted(
            source_core,
            subject,
            {target: frozenset((outer_run, target)) for target in train_targets},
        )
        test_meta, test_eeg = pilot._load_adjusted(
            source_core, subject, frozenset((outer_run,)), outer_run
        )
        residualized = pilot._control_residualize(
            train_meta,
            test_meta,
            targets[train_meta.index, 0],
            targets[test_meta.index, 0],
            train_eeg,
            test_eeg,
        )
        predictions, _, _ = pilot._fit_temporal_cube(
            residualized[2], residualized[0], residualized[3], selected
        )
        matrices.append(
            np.asarray(pilot._score_prediction_cube(residualized[1], predictions)["pearson_r"])
        )
    return np.nanmean(np.stack(matrices), axis=0)


def verify_all(config_path: Path) -> dict[str, Any]:
    core = load_full_inputs(config_path)
    if not (core.output_root / "null" / "group_inference.npz").is_file():
        raise RuntimeError("Null inference must complete before verification")
    subjects = list(pilot._selected_subjects(core))
    observed_max_r = 0.0
    observed_max_r2 = 0.0
    for subject in subjects:
        for run in sorted(core.execution.loc[core.execution.subject_id.eq(subject), "run"].astype(int)):
            path = _fold_path(core, subject, run)
            with np.load(path, allow_pickle=False) as stored:
                predictions = stored["predictions"].astype(float)
                target = stored["residual_target"].astype(float)
                saved_r = stored["pearson_r"].astype(float)
                saved_r2 = stored["r2"].astype(float)
            reconstructed = pilot._score_prediction_cube(target, predictions)
            observed_max_r = max(
                observed_max_r,
                float(np.nanmax(np.abs(np.asarray(reconstructed["pearson_r"]) - saved_r), initial=0)),
            )
            observed_max_r2 = max(
                observed_max_r2,
                float(np.nanmax(np.abs(np.asarray(reconstructed["r2"]) - saved_r2), initial=0)),
            )
    null_samples = site_selection("legacy_decoder_null_checkpoints")
    null_differences = []
    batch_size = int(core.config["null"]["batch_size"])
    for subject, repetition in null_samples:
        start = repetition // batch_size * batch_size
        path = _null_batch_path(core, subject, start, min(1000, start + batch_size))
        with np.load(path, allow_pickle=False) as stored:
            saved = stored["pearson_r"][repetition - start].astype(float)
        reconstructed = _independent_null_participant(core, subject, repetition)
        null_differences.append(float(np.nanmax(np.abs(saved - reconstructed), initial=0)))
    with np.load(core.output_root / "null" / "group_inference.npz", allow_pickle=False) as stored:
        observed = stored["observed_dyad_weighted_pearson_r"].astype(float)
        maxima = stored["null_maxima"].astype(float)
        saved_p = stored["corrected_p"].astype(float)
    reconstructed_p = (1 + np.sum(maxima[:, None, None] >= observed[None, :, :], axis=0)) / 1001
    p_difference = float(np.max(np.abs(saved_p - reconstructed_p)))
    tolerance = float(core.config["verification"]["score_reconstruction_atol"])
    checks = {
        "all_243_observed_prediction_cubes_reconstruct": observed_max_r <= tolerance
        and observed_max_r2 <= tolerance,
        "sample_null_participant_matrices_independently_reconstruct": max(null_differences) <= tolerance,
        "corrected_p_matrix_reconstructs": p_difference == 0.0,
        "pilot_reuse_manifest_unchanged": _sha256(
            core.output_root / "frozen" / "pilot_reuse_manifest.csv"
        )
        == json.loads((core.output_root / "frozen" / "observed_protocol.json").read_text())[
            "pilot_reuse_manifest_sha256"
        ],
        "null_validation_passed": json.loads(
            (core.output_root / "null" / "validation" / "validation_report.json").read_text()
        )["status"]
        == "passed",
    }
    if not all(checks.values()):
        raise AssertionError(f"Full-cohort verification failed: {checks}")
    result = {
        "status": "passed",
        "checks": checks,
        "maximum_observed_r_difference": observed_max_r,
        "maximum_observed_r2_difference": observed_max_r2,
        "sample_null_maximum_differences": null_differences,
        "corrected_p_maximum_difference": p_difference,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    _atomic_json(core.output_root / "validation" / "verification_results.json", result)
    state = json.loads((core.output_root / "RUN_STATE.json").read_text())
    state["status"] = "complete_verified"
    _atomic_json(core.output_root / "RUN_STATE.json", state)
    observed_summary = json.loads(
        (core.output_root / "observed" / "aggregation_summary.json").read_text()
    )
    inference = json.loads((core.output_root / "null" / "inference_summary.json").read_text())
    comparison = pd.read_csv(core.output_root / "tables" / "pilot_vs_remaining_descriptive.csv")
    runtime_files = sorted((core.output_root / "runtime").glob("observed_*.json"))
    observed_seconds = sum(json.loads(path.read_text())["elapsed_seconds"] for path in runtime_files)
    output_bytes = pilot._directory_size_bytes(core.output_root)
    report = [
        "# Full-cohort temporal-generalisation analysis and circular-shift test",
        "",
        "## Observed duration tracking and transfer",
        "",
        comparison.to_markdown(index=False, floatfmt=".4f"),
        "",
        f"Across all 31 participants, the participant-weighted mean r over the full matrix was {observed_summary['participant_weighted_mean_matrix_r']:.4f}. The primary dyad-weighted group matrix averaged {observed_summary['dyad_weighted_mean_matrix_r']:.4f} across its cells.",
        "",
        "Positive r describes rank-consistent held-out duration tracking. R² remains the separate prediction-accuracy diagnostic, and off-diagonal r describes cross-time transfer. None of these quantities alone identifies physiological onset or distinct/stable planning processes.",
        "",
        "## Dependence-aware null",
        "",
        f"The one-sided 1,000-repetition full-matrix max test produced a minimum corrected p of {inference['minimum_corrected_p']:.6f} and {inference['cells_corrected_p_le_0_05']} cells at corrected p ≤ 0.05.",
        "",
        "The test concerns above-null dyad-weighted group decoding. It does not establish prevalence across participants or an unchanged neural representation. The diagonal received no separate correction.",
        "",
        "## Verification and resources",
        "",
        "All 243 observed prediction cubes, two independently reconstructed null participant matrices, and the corrected p matrix reproduced within the frozen tolerance.",
        "",
        f"New observed participant execution used {observed_seconds / 3600:.2f} hours. Final versioned output size was {output_bytes / 1024**3:.2f} GiB.",
        "",
    ]
    pilot._atomic_text(core.output_root / "REPORT.md", "\n".join(report))
    return result
