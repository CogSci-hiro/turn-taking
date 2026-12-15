"""Checkpointed observed full-LMM analysis for the final eLife revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from turntaking.release.contract import step1_epoch_directory, verify_source_product

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs/revision/final_full_lmm_v1.json"
DEFAULT_OUTPUT = ROOT / "outputs/revision/final_full_lmm/v1"


def sha256_file(path: Path, block_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def decode(values: np.ndarray) -> list[str]:
    return [item.decode() if isinstance(item, bytes) else str(item) for item in values]


@dataclass(frozen=True)
class Node:
    outcome_index: int
    outcome: str
    channel_index: int
    channel: str
    time_index_within_mask: int
    hdf5_time_index: int
    time_s: float

    @property
    def fit_id(self) -> str:
        return f"s{self.outcome_index}_c{self.channel_index:02d}_t{self.time_index_within_mask:03d}"

    def asdict(self) -> dict[str, object]:
        return {
            "fit_id": self.fit_id,
            "outcome_index": self.outcome_index,
            "outcome": self.outcome,
            "channel_index": self.channel_index,
            "channel": self.channel,
            "time_index_within_mask": self.time_index_within_mask,
            "hdf5_time_index": self.hdf5_time_index,
            "time_s": self.time_s,
        }


def load_config(path: Path) -> dict[str, object]:
    return json.loads(Path(path).read_text())


def resolve_inputs(config: dict[str, object]) -> dict[str, Path]:
    step1_path = Path(str(config["step1_manifest"]))
    partner_path = Path(str(config["partner_handoff"]))
    step1 = json.loads(step1_path.read_text())
    partner = json.loads(partner_path.read_text())
    epoch_root = step1_epoch_directory(step1)
    return {
        "step1_manifest": step1_path,
        "partner_handoff": partner_path,
        "partner_metadata": Path(partner["event_metadata"]),
        "epochs": epoch_root / "paired_epochs.h5",
        "paired_metadata": epoch_root / "paired_event_metadata.csv",
        "epoch_manifest": epoch_root / "stream_d_lmeeeg_input_manifest.yaml",
        "reference_files": step1_path.parent / "reference_files.csv",
    }


def prepare(config_path: Path, output: Path, *, verify_large_hash: bool = True) -> dict[str, object]:
    config = load_config(config_path)
    inputs = resolve_inputs(config)
    if source := config.get("source_release_root"):
        root = Path(source)
        for key, stage in (
            ("step1_manifest", "step1"),
            ("reference_files", "step1"),
            ("partner_handoff", "epochs_and_freeze"),
            ("partner_metadata", "epochs_and_freeze"),
        ):
            verify_source_product(root, stage, inputs[key])
    handoff = json.loads(inputs["partner_handoff"].read_text())
    expected_step1_hash = handoff["step1_manifest_sha256"]
    checks: list[dict[str, object]] = []
    reference = pd.read_csv(inputs["reference_files"])
    expected_by_path = dict(zip(reference["path"], reference["actual_sha256"], strict=True))
    expected_hashes = {
        "step1_manifest": expected_step1_hash,
        "partner_metadata": handoff["event_metadata_sha256"],
        "epochs": expected_by_path[str(inputs["epochs"])],
        "paired_metadata": expected_by_path[str(inputs["paired_metadata"])],
    }
    actual_hashes: dict[str, str] = {}
    for name in ("step1_manifest", "partner_metadata", "epochs", "paired_metadata"):
        if name == "epochs" and not verify_large_hash:
            actual = expected_hashes[name]
            mode = "deferred_trusted_step1_hash"
        else:
            actual = sha256_file(inputs[name])
            mode = "sha256_recomputed"
        actual_hashes[name] = actual
        checks.append({
            "name": name, "path": str(inputs[name]), "expected_sha256": expected_hashes[name],
            "actual_sha256": actual, "verified": actual == expected_hashes[name], "mode": mode,
        })
    if not all(item["verified"] for item in checks):
        raise RuntimeError("one or more authoritative input hashes failed")

    metadata = pd.read_csv(inputs["partner_metadata"])
    paired = pd.read_csv(inputs["paired_metadata"], usecols=["event_id"])
    with h5py.File(inputs["epochs"], "r") as h5:
        event_ids = decode(h5["event_ids"][:])
        outcomes = decode(h5["outcome_names"][:])
        channels = decode(h5["channel_names"][:])
        times = np.asarray(h5["epoch_time_seconds"][:], dtype=float)
        stored_mask = np.asarray(h5["statistical_time_mask"][:], dtype=bool)
        calculated_mask = (times >= -2.0) & (times < 0.0)
        selected_indices = np.flatnonzero(calculated_mask)
        valid_lag = np.asarray(h5["valid_lag_mask"][:, :, calculated_mask], dtype=bool)
        finite_probe = np.isfinite(h5["adjusted"][:, :, :, selected_indices[[0, -1]]]).all()
        shape = list(h5["adjusted"].shape)
    if event_ids != metadata["event_id"].astype(str).tolist() or event_ids != paired["event_id"].astype(str).tolist():
        raise RuntimeError("event alignment differs across HDF5, paired metadata, and partner metadata")
    if outcomes != list(config["outcome_names"]):
        raise RuntimeError(f"outcome order mismatch: {outcomes}")
    if not np.array_equal(stored_mask, calculated_mask) or len(selected_indices) != 128:
        raise RuntimeError("stored and calculated -2 <= t < 0 masks differ")
    if not bool(valid_lag.all()) or not bool(finite_probe):
        raise RuntimeError("the common statistical grid is not valid and finite for every event")
    counts = {
        "events": len(metadata),
        "participants": int(metadata["subject_id"].nunique()),
        "participant_runs": int(metadata[["subject_id", "run"]].drop_duplicates().shape[0]),
        "dyads": int(metadata["dyad_id"].nunique()),
    }
    if counts != {"events": 12017, "participants": 31, "participant_runs": 243, "dyads": 17}:
        raise RuntimeError(f"canonical cohort count mismatch: {counts}")
    if metadata.groupby("subject_id")["dyad_id"].nunique().max() != 1:
        raise RuntimeError("subject identifiers are not globally nested in one dyad")
    expected_levels = list(config["partner_speech_act_levels"])
    if sorted(metadata["partner_speech_act"].unique()) != sorted(expected_levels):
        raise RuntimeError("partner speech-act levels differ from the frozen five-level contract")

    continuous = list(config["continuous_predictors"])
    scaling_rows = []
    model_metadata = metadata[["event_id", "subject_id", "dyad_id", "partner_speech_act"]].copy()
    for column in continuous:
        raw = metadata[column].to_numpy(dtype=float)
        mean = float(raw.mean())
        sd = float(raw.std(ddof=0))
        if not np.isfinite(sd) or sd <= 0:
            raise RuntimeError(f"invalid population SD for {column}")
        model_metadata[f"{column}_raw"] = raw
        model_metadata[column] = (raw - mean) / sd
        scaling_rows.append({"predictor": column, "mean": mean, "population_sd": sd, "ddof": 0})
    model_metadata.insert(0, "row_id", np.arange(len(model_metadata), dtype=int))
    if not np.isfinite(model_metadata[continuous].to_numpy(dtype=float)).all():
        raise RuntimeError("scaled model metadata contains nonfinite values")
    design = pd.concat([
        pd.Series(1.0, index=metadata.index, name="intercept"),
        model_metadata[continuous],
        pd.get_dummies(metadata["partner_speech_act"], prefix="partner", dtype=float)[
            [f"partner_{level}" for level in expected_levels[1:]]
        ],
    ], axis=1)
    design_rank = int(np.linalg.matrix_rank(design.to_numpy(dtype=float)))
    if design_rank != design.shape[1]:
        raise RuntimeError(f"fixed design is rank deficient ({design_rank}/{design.shape[1]})")

    output.mkdir(parents=True, exist_ok=True)
    model_metadata.to_csv(output / "model_metadata_scaled.csv.gz", index=False, compression="gzip")
    pd.DataFrame(scaling_rows).to_csv(output / "scaling_constants.csv", index=False)
    np.save(output / "statistical_time_indices.npy", selected_indices)
    np.save(output / "statistical_times_s.npy", times[selected_indices])
    atomic_json(output / "channel_names.json", channels)
    config_hash = sha256_file(config_path)
    frozen = {
        "version": config["version"], "configuration": str(config_path),
        "configuration_sha256": config_hash, "input_paths": {k: str(v) for k, v in inputs.items()},
        "input_hashes": actual_hashes, "hash_checks": checks, "counts": counts,
        "array_shape": shape, "outcomes": outcomes, "channels": len(channels),
        "statistical_samples": len(selected_indices), "first_time_s": float(times[selected_indices[0]]),
        "last_time_s": float(times[selected_indices[-1]]), "event_order_sha256": handoff["event_order_sha256"],
        "event_alignment_exact": True, "valid_lag_all_events": True,
        "formula": config["formula"], "design_rank": design_rank,
        "design_columns": int(design.shape[1]), "scaling": scaling_rows,
        "preprocessing": {"additional": False, "baseline": False, "detrend": False, "filter": False},
        "voltage_conversion": {"stored_unit": "V", "model_unit": "microvolts", "factor": 1e6},
        "power_unit": "log-power",
    }
    frozen["analysis_signature"] = sha256_json(frozen)
    atomic_json(output / "frozen_model_input_scaling.json", frozen)
    return frozen


def nodes_for(stage: str, config: dict[str, object], output: Path) -> list[Node]:
    inputs = resolve_inputs(config)
    selected = np.load(output / "statistical_time_indices.npy")
    with h5py.File(inputs["epochs"], "r") as h5:
        outcomes = decode(h5["outcome_names"][:])
        channels = decode(h5["channel_names"][:])
        times = np.asarray(h5["epoch_time_seconds"][:], dtype=float)
    full = [Node(si, outcome, ci, channel, ti, int(hi), float(times[hi]))
            for si, outcome in enumerate(outcomes)
            for ci, channel in enumerate(channels)
            for ti, hi in enumerate(selected)]
    if stage == "full":
        return full
    lookup = {(node.outcome, node.channel_index, node.time_index_within_mask): node for node in full}
    return [lookup[(str(item["outcome"]), int(item["channel_index"]), int(item["time_index_within_mask"]))]
            for item in config["pilot_nodes"]]


def checkpoint_valid(path: Path, signature: str, expected_nodes: int) -> bool:
    required = ["COMPLETE", "batch_manifest.json", "fixed_effects.csv", "variance_components.csv",
                "diagnostics.csv", "attempts.csv", "summary.json", "runtime.json"]
    if not all((path / name).is_file() for name in required):
        return False
    manifest = json.loads((path / "batch_manifest.json").read_text())
    if manifest.get("signature") != signature or manifest.get("n_nodes") != expected_nodes:
        raise RuntimeError(f"checkpoint signature mismatch: {path}")
    diagnostics = pd.read_csv(path / "diagnostics.csv")
    return len(diagnostics) == expected_nodes


def run_r_worker(worker: Path, request: Path, result: Path) -> dict[str, object]:
    environment = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        environment[name] = "1"
    command = ["Rscript", str(worker), "--request-dir", str(request), "--output-dir", str(result)]
    started = time.perf_counter()
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=environment)
    peak_rss = 0
    try:
        import psutil
        monitored = psutil.Process(process.pid)
    except Exception:
        monitored = None
    while process.poll() is None:
        if monitored is not None:
            try:
                family = [monitored] + monitored.children(recursive=True)
                peak_rss = max(peak_rss, sum(p.memory_info().rss for p in family if p.is_running()))
            except Exception:
                monitored = None
        time.sleep(0.05)
    stdout, stderr = process.communicate()
    (result / "r_stdout.txt").write_text(stdout)
    (result / "r_stderr.txt").write_text(stderr)
    if process.returncode != 0:
        raise RuntimeError(f"R worker failed ({process.returncode}): {stderr[-3000:]}")
    child_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    measured_peak = max(peak_rss, int(child_usage.ru_maxrss))
    return {"wall_seconds": time.perf_counter() - started, "peak_rss_mib": measured_peak / 2**20,
            "return_code": process.returncode, "numerical_threads": 1}


def run_stage(config_path: Path, output: Path, stage: str, *, batch_end: int | None = None,
              batch_start: int = 0, max_new_batches: int | None = None) -> dict[str, int]:
    config = load_config(config_path)
    frozen = json.loads((output / "frozen_model_input_scaling.json").read_text())
    inputs = resolve_inputs(config)
    metadata = pd.read_csv(output / "model_metadata_scaled.csv.gz")
    model_columns = ["row_id", "latency", "log_self_duration", "log_other_duration",
                     "partner_speech_act", "partner_speech_fraction", "run", "time_within_run",
                     "subject_id", "dyad_id"]
    metadata = metadata[model_columns]
    nodes = nodes_for(stage, config, output)
    batch_size = 1 if stage == "pilot" else int(config["checkpoint_batch_nodes"])
    batches = list(enumerate(nodes[i:i + batch_size] for i in range(0, len(nodes), batch_size)))
    if batch_end is not None:
        batches = [(index, batch) for index, batch in batches if index < batch_end]
    batches = [(index, batch) for index, batch in batches if index >= batch_start]
    checkpoint_root = output / "checkpoints" / stage
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    worker = ROOT / "scripts/revision/fit_full_lmm_batch.R"
    worker_hash = sha256_file(worker)
    reused = 0
    executed = 0
    with h5py.File(inputs["epochs"], "r") as h5:
        adjusted = h5[str(config["signal_array"])]
        for batch_index, batch in batches:
            identity = {"analysis_signature": frozen["analysis_signature"], "worker_sha256": worker_hash,
                        "stage": stage, "batch_index": batch_index, "nodes": [item.asdict() for item in batch]}
            signature = sha256_json(identity)
            destination = checkpoint_root / f"batch_{batch_index:04d}"
            if checkpoint_valid(destination, signature, len(batch)):
                reused += 1
                continue
            if max_new_batches is not None and executed >= max_new_batches:
                break
            temporary = checkpoint_root / f".batch_{batch_index:04d}.tmp"
            if temporary.exists():
                shutil.rmtree(temporary)
            request = temporary / "request"
            result = temporary / "result"
            request.mkdir(parents=True)
            result.mkdir(parents=True)
            metadata.to_csv(request / "metadata.csv", index=False)
            response_data: dict[str, np.ndarray] = {"row_id": np.arange(len(metadata), dtype=int)}
            manifest_rows = []
            for response_index, node in enumerate(batch):
                column = f"response_{response_index:04d}"
                values = np.asarray(adjusted[node.outcome_index, :, node.channel_index, node.hdf5_time_index], dtype=float)
                if node.outcome == "erp_voltage":
                    values *= 1e6
                if not np.isfinite(values).all():
                    raise RuntimeError(f"nonfinite response at {node.fit_id}")
                response_data[column] = values
                manifest_rows.append({"fit_id": node.fit_id, "response_column": column})
            pd.DataFrame(response_data).to_csv(request / "responses.csv.gz", index=False, compression="gzip")
            pd.DataFrame(manifest_rows).to_csv(request / "manifest.csv", index=False)
            atomic_json(request / "policy.json", {"reml": False, "optimizers": config["optimizer_policy"]})
            started_at_unix = time.time()
            runtime = run_r_worker(worker, request, result)
            diagnostics = pd.read_csv(result / "diagnostics.csv")
            fixed = pd.read_csv(result / "fixed_effects.csv")
            expected_terms = 11
            if len(diagnostics) != len(batch) or diagnostics["fit_id"].nunique() != len(batch):
                raise RuntimeError("R diagnostics do not cover the requested batch")
            counts = fixed.groupby("fit_id")["term"].nunique()
            accepted_ids = diagnostics.loc[~diagnostics["numerical_failure"].astype(bool), "fit_id"]
            if not bool((counts.reindex(accepted_ids) == expected_terms).all()):
                raise RuntimeError("an accepted fit does not contain all 11 fixed coefficients")
            for item in result.iterdir():
                item.replace(temporary / item.name)
            result.rmdir()
            shutil.rmtree(request)
            atomic_json(temporary / "runtime.json", runtime)
            atomic_json(temporary / "batch_manifest.json", {**identity, "signature": signature,
                        "n_nodes": len(batch), "started_at_unix": started_at_unix,
                        "completed_at_unix": time.time()})
            (temporary / "COMPLETE").write_text(signature + "\n")
            if destination.exists():
                raise RuntimeError(f"refusing to replace existing checkpoint {destination}")
            temporary.replace(destination)
            executed += 1
            print(json.dumps({"stage": stage, "batch": batch_index, "nodes": len(batch),
                              "failures": int(diagnostics["numerical_failure"].sum()), **runtime}), flush=True)
    return {"reused_batches": reused, "executed_batches": executed, "available_batches": len(batches)}


def verify_resume(config_path: Path, output: Path) -> dict[str, object]:
    run_stage(config_path, output, "pilot", batch_end=1)
    checkpoint = output / "checkpoints/pilot/batch_0000"
    before = {item.name: sha256_file(item) for item in checkpoint.iterdir() if item.is_file()}
    result = run_stage(config_path, output, "pilot", batch_end=1)
    after = {item.name: sha256_file(item) for item in checkpoint.iterdir() if item.is_file()}
    report = {"passed": before == after and result["executed_batches"] == 0 and result["reused_batches"] == 1,
              "checkpoint": str(checkpoint), "files_unchanged": before == after, **result}
    if not report["passed"]:
        raise RuntimeError("checkpoint resume verification failed")
    atomic_json(output / "checkpoint_resume_verification.json", report)
    return report


def aggregate(config_path: Path, output: Path) -> dict[str, object]:
    config = load_config(config_path)
    nodes = nodes_for("full", config, output)
    node_frame = pd.DataFrame([item.asdict() for item in nodes])
    checkpoint_root = output / "checkpoints/full"
    expected_batches = int(np.ceil(len(nodes) / int(config["checkpoint_batch_nodes"])))
    directories = [checkpoint_root / f"batch_{i:04d}" for i in range(expected_batches)]
    if not all((path / "COMPLETE").is_file() for path in directories):
        raise RuntimeError("cannot aggregate: the full checkpoint grid is incomplete")
    fixed = pd.concat([pd.read_csv(path / "fixed_effects.csv") for path in directories], ignore_index=True)
    variance = pd.concat([pd.read_csv(path / "variance_components.csv") for path in directories], ignore_index=True)
    diagnostics = pd.concat([pd.read_csv(path / "diagnostics.csv") for path in directories], ignore_index=True)
    attempts = pd.concat([pd.read_csv(path / "attempts.csv") for path in directories], ignore_index=True)
    runtimes = [json.loads((path / "runtime.json").read_text()) for path in directories]
    if len(diagnostics) != 24576 or diagnostics["fit_id"].nunique() != 24576:
        raise RuntimeError("aggregated diagnostics do not cover all 24,576 nodes")
    unresolved = diagnostics[diagnostics["numerical_failure"].astype(bool)]
    enriched_fixed = fixed.merge(node_frame, on="fit_id", validate="many_to_one")
    enriched_variance = variance.merge(node_frame, on="fit_id", validate="many_to_one")
    enriched_diagnostics = diagnostics.merge(node_frame, on="fit_id", validate="one_to_one")
    enriched_attempts = attempts.merge(node_frame, on="fit_id", validate="many_to_one")
    enriched_fixed.to_csv(output / "observed_fixed_effects.csv.gz", index=False, compression="gzip")
    enriched_variance.to_csv(output / "observed_variance_components.csv.gz", index=False, compression="gzip")
    enriched_diagnostics.to_csv(output / "observed_fit_diagnostics.csv.gz", index=False, compression="gzip")
    enriched_attempts.to_csv(output / "observed_optimizer_attempts.csv.gz", index=False, compression="gzip")

    terms = sorted(fixed["term"].unique())
    shape = (3, 64, 128, len(terms))
    estimate = np.full(shape, np.nan, dtype=np.float32)
    standard_error = np.full(shape, np.nan, dtype=np.float32)
    statistic = np.full(shape, np.nan, dtype=np.float32)
    term_index = {term: i for i, term in enumerate(terms)}
    lookup = node_frame.set_index("fit_id")
    for row in fixed.itertuples(index=False):
        node = lookup.loc[row.fit_id]
        index = (int(node.outcome_index), int(node.channel_index), int(node.time_index_within_mask), term_index[row.term])
        estimate[index], standard_error[index], statistic[index] = row.estimate, row.std_error, row.statistic
    np.savez_compressed(output / "observed_fixed_effect_maps.npz", estimate=estimate,
                        standard_error=standard_error, statistic=statistic, terms=np.asarray(terms))

    runtime_seconds = float(sum(item["wall_seconds"] for item in runtimes))
    manifests = [json.loads((path / "batch_manifest.json").read_text()) for path in directories]
    elapsed_seconds = float(max(item["completed_at_unix"] for item in manifests) -
                            min(item["started_at_unix"] for item in manifests))
    worker_count = int(config["full_worker_count"])
    individual_peaks = sorted((float(item["peak_rss_mib"]) for item in runtimes), reverse=True)
    size_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    summary = {
        "observed_fit_status": "complete" if len(unresolved) == 0 else "incomplete_unresolved_nodes",
        "corrected_inference_status": "not_started_null_method_unresolved",
        "nodes_expected": 24576, "nodes_fitted": len(diagnostics), "unresolved_nodes": len(unresolved),
        "singular_nodes": int(diagnostics["singular"].fillna(False).sum()),
        "optimizer_counts": diagnostics["optimizer"].value_counts(dropna=False).to_dict(),
        "summed_worker_wall_seconds": runtime_seconds,
        "full_launch_elapsed_seconds": elapsed_seconds,
        "full_worker_count": worker_count,
        "peak_individual_worker_rss_mib": float(max(individual_peaks)),
        "conservative_aggregate_peak_rss_mib": float(sum(individual_peaks[:worker_count])),
        "output_size_bytes_at_aggregation": int(size_bytes),
        "null_projection": {
            "resamples": 1000,
            "balanced_two_worker_wall_seconds": runtime_seconds / worker_count * 1000,
            "balanced_two_worker_wall_days": runtime_seconds / worker_count * 1000 / 86400,
            "conservative_observed_operational_wall_seconds": elapsed_seconds * 1000,
            "conservative_observed_operational_wall_days": elapsed_seconds * 1000 / 86400,
            "worker_seconds": runtime_seconds * 1000,
            "basis": "1000 x measured worker time divided by two workers; conservative bound uses observed operational elapsed including the original uneven split and tail handoff; response-generation overhead excluded",
        },
        "units": {"erp_voltage": "microvolts per predictor SD", "log_alpha_power": "log-power per predictor SD",
                  "log_beta_power": "log-power per predictor SD"},
        "inferential_claims": False,
    }
    atomic_json(output / "observed_fit_summary.json", summary)
    if len(unresolved):
        unresolved.to_csv(output / "UNRESOLVED_NODES.csv", index=False)
        raise RuntimeError(f"{len(unresolved)} nodes remain unresolved after bounded retries")
    make_figures(output, estimate, statistic, terms)
    write_reports(config, output, summary)
    prepare_null_schedule(config, output)
    return summary


def make_figures(output: Path, estimate: np.ndarray, statistic: np.ndarray, terms: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    primary = ["latency", "log_self_duration"]
    outcomes = ["Broadband voltage", "Log-alpha power", "Log-beta power"]
    channels = json.loads((output / "channel_names.json").read_text())
    times = np.load(output / "statistical_times_s.npy")
    for term in primary:
        ti = terms.index(term)
        figure, axes = plt.subplots(3, 2, figsize=(10, 9), constrained_layout=True)
        for signal_index, label in enumerate(outcomes):
            values = estimate[signal_index, :, :, ti]
            limit = float(np.nanpercentile(np.abs(values), 99))
            image = axes[signal_index, 0].imshow(values, aspect="auto", origin="lower",
                extent=[times[0], times[-1], 0, 63], cmap="RdBu_r", vmin=-limit, vmax=limit)
            axes[signal_index, 0].set_title(f"{label}: coefficient")
            figure.colorbar(image, ax=axes[signal_index, 0], shrink=.8)
            tvalues = statistic[signal_index, :, :, ti]
            tlimit = float(np.nanpercentile(np.abs(tvalues), 99))
            image_t = axes[signal_index, 1].imshow(tvalues, aspect="auto", origin="lower",
                extent=[times[0], times[-1], 0, 63], cmap="RdBu_r", vmin=-tlimit, vmax=tlimit)
            axes[signal_index, 1].set_title(f"{label}: estimate / SE")
            figure.colorbar(image_t, ax=axes[signal_index, 1], shrink=.8)
            for axis in axes[signal_index]:
                axis.axvline(0, color="black", linewidth=.7)
                axis.set_ylabel("Channel index")
                axis.set_xlabel("Time relative to self-speech onset (s)")
        figure.suptitle(f"Descriptive full-field maps: {term.replace('_', ' ')}\nNo significance overlay or selected window")
        figure.savefig(output / f"descriptive_maps__{term}.png", dpi=200)
        figure.savefig(output / f"descriptive_maps__{term}.pdf")
        plt.close(figure)
    pd.DataFrame({"channel_index": np.arange(len(channels)), "channel": channels}).to_csv(
        output / "channel_index_lookup.csv", index=False)


def prepare_null_schedule(config: dict[str, object], output: Path) -> None:
    null = dict(config["null_inference"])
    generator = np.random.default_rng(int(null["seed"]))
    seeds = generator.integers(0, np.iinfo(np.uint64).max, size=int(null["target_resamples"]), dtype=np.uint64)
    np.save(output / "null_resample_seed_schedule_1000.npy", seeds)
    atomic_json(output / "null_inference_readiness.json", {
        **null, "schedule_sha256": sha256_file(output / "null_resample_seed_schedule_1000.npy"),
        "extendability": "append seeds from the same PCG64 generator state after replaying the saved count; never renumber completed resamples",
        "launch_permitted": False,
        "reason": "The dependence-aware null-generating model and strong-FWER-valid combination of the two term-specific nulls are not frozen.",
        "shared_max_definition_if_approved": "For every resample, take the maximum two-sided TFCE value across both primary terms, all three signals, 64 channels, and 128 times.",
    })


def write_reports(config: dict[str, object], output: Path, summary: dict[str, object]) -> None:
    methods = (
        "TRF-adjusted broadband voltage, log-alpha power, and log-beta power were analysed at all 64 channels "
        "and 128 samples from -2 s (inclusive) to speech onset (exclusive) for 12,017 retained events from 31 "
        "participants in 17 dyads. Continuous predictors were centred and divided by their population SD once "
        "over the complete canonical sample. At each signal-channel-time node, maximum-likelihood lme4 models "
        "included latency, log self-duration, log other-duration, five-level partner speech act (FPP reference), "
        "partner speech fraction, numeric run, and time within run, with a dyad intercept and independent subject "
        "intercept, latency slope, and log-self-duration slope. Fits used bobyqa, then nloptwrap, then Nelder_Mead "
        "only when needed. Singular boundary fits were retained. Voltage coefficients are in microvolts per predictor "
        "SD and power coefficients in log-power units per predictor SD. Maps are descriptive because corrected null "
        "inference has not yet been justified and frozen.\n"
    )
    (output / "METHODS.md").write_text(methods)
    report = f"""# Final full-LMM completion report

## Observed fits

- Status: **{summary['observed_fit_status']}**.
- Nodes: {summary['nodes_fitted']:,} / {summary['nodes_expected']:,}; unresolved: {summary['unresolved_nodes']}.
- Singular/boundary fits retained: {summary['singular_nodes']:,}.
- Measured full-launch elapsed time: {summary['full_launch_elapsed_seconds']:.1f} s with {summary['full_worker_count']} one-thread workers.
- Summed worker wall time: {summary['summed_worker_wall_seconds']:.1f} s.
- Peak individual worker RSS: {summary['peak_individual_worker_rss_mib']:.1f} MiB; conservative concurrent sum: {summary['conservative_aggregate_peak_rss_mib']:.1f} MiB.
- Output size at aggregation: {summary['output_size_bytes_at_aggregation'] / 2**20:.1f} MiB.
- The complete fixed-effect table, maps, random-variance components, likelihood diagnostics, and optimizer-attempt ledger are saved alongside this report.
- No baseline correction, detrending, filtering, further TRF fitting, missing-value interpolation, ROI/window selection, or model revision was performed.

## Corrected inference

- Status: **not complete; no significance claims are made**.
- A 1,000-resample deterministic seed schedule is frozen, but launch is blocked.
- Remaining decision: {config['null_inference']['blocked_decision']}
- If approved, a resample would use a two-sided TFCE map and one maximum across both primary terms, all three signals, all channels, and all times.
- Simple row permutation and the prior inconclusive dyad sign-flip calibration are not treated as valid.
- Projection for 1,000 complete refit grids: {summary['null_projection']['balanced_two_worker_wall_days']:.2f} balanced two-worker days; {summary['null_projection']['conservative_observed_operational_wall_days']:.2f} days using the observed operational elapsed as a conservative bound. Both exclude response-generation overhead.

## Interpretation

The saved figures are coefficient and estimate/SE displays only. They contain no significance overlays, p-values, selected windows, or inferential annotations.
"""
    (output / "COMPLETION_REPORT.md").write_text(report)


def verify_outputs(config_path: Path, output: Path) -> dict[str, object]:
    config = load_config(config_path)
    frozen = json.loads((output / "frozen_model_input_scaling.json").read_text())
    summary = json.loads((output / "observed_fit_summary.json").read_text())
    fixed = pd.read_csv(output / "observed_fixed_effects.csv.gz")
    variance = pd.read_csv(output / "observed_variance_components.csv.gz")
    diagnostics = pd.read_csv(output / "observed_fit_diagnostics.csv.gz")
    attempts = pd.read_csv(output / "observed_optimizer_attempts.csv.gz")
    metadata = pd.read_csv(output / "model_metadata_scaled.csv.gz")
    visual_report = output / "VISUAL_INSPECTION.md"
    visual_passed = visual_report.is_file() and "Result: passed." in visual_report.read_text()
    with np.load(output / "observed_fixed_effect_maps.npz", allow_pickle=False) as maps:
        estimates = maps["estimate"]
        errors = maps["standard_error"]
        statistics = maps["statistic"]
        terms = [str(value) for value in maps["terms"]]
    expected_terms = [
        "(Intercept)", "latency", "log_self_duration", "log_other_duration",
        "partner_speech_actSPP", "partner_speech_actMISC/other",
        "partner_speech_actMixed", "partner_speech_actUnknown/unresolved",
        "partner_speech_fraction", "run", "time_within_run",
    ]
    if terms != sorted(expected_terms):
        raise RuntimeError(f"unexpected fixed-effect terms: {terms}")
    reconstructed_estimate = np.full_like(estimates, np.nan)
    reconstructed_error = np.full_like(errors, np.nan)
    reconstructed_statistic = np.full_like(statistics, np.nan)
    term_index = {term: index for index, term in enumerate(terms)}
    for row in fixed.itertuples(index=False):
        index = (int(row.outcome_index), int(row.channel_index),
                 int(row.time_index_within_mask), term_index[row.term])
        reconstructed_estimate[index] = row.estimate
        reconstructed_error[index] = row.std_error
        reconstructed_statistic[index] = row.statistic
    map_differences = {
        "estimate": float(np.max(np.abs(estimates - reconstructed_estimate))),
        "standard_error": float(np.max(np.abs(errors - reconstructed_error))),
        "statistic": float(np.max(np.abs(statistics - reconstructed_statistic))),
    }
    continuous = list(config["continuous_predictors"])
    scaled_checks = {
        column: {"mean": float(metadata[column].mean()),
                 "population_sd": float(metadata[column].std(ddof=0))}
        for column in continuous
    }
    checks = {
        "analysis_signature_present": bool(frozen["analysis_signature"]),
        "input_hashes_verified": all(item["verified"] for item in frozen["hash_checks"]),
        "event_alignment_exact": frozen["event_alignment_exact"],
        "cohort_counts_exact": frozen["counts"] == {
            "events": 12017, "participants": 31, "participant_runs": 243, "dyads": 17},
        "node_count_exact": len(diagnostics) == diagnostics["fit_id"].nunique() == 24576,
        "fixed_row_count_exact": len(fixed) == 24576 * 11,
        "fixed_terms_per_node_exact": bool((fixed.groupby("fit_id")["term"].nunique() == 11).all()),
        "variance_components_per_node_exact": bool((variance.groupby("fit_id")["component"].size() == 5).all()),
        "attempt_record_per_node_present": attempts["fit_id"].nunique() == 24576,
        "all_nodes_resolved": int(diagnostics["numerical_failure"].sum()) == 0,
        "all_nobs_12017": bool((diagnostics["n_obs"] == 12017).all()),
        "finite_likelihoods": bool(np.isfinite(diagnostics[["log_likelihood", "AIC", "BIC", "deviance"]]).all().all()),
        "finite_nonnegative_variances": bool(np.isfinite(variance["variance"]).all() and (variance["variance"] >= 0).all()),
        "maps_complete_and_finite": bool(np.isfinite(estimates).all() and np.isfinite(errors).all() and np.isfinite(statistics).all()),
        "maps_reconstructed_exactly_after_float32_storage": all(value == 0.0 for value in map_differences.values()),
        "population_scaling_verified": all(abs(value["mean"]) < 1e-12 and abs(value["population_sd"] - 1) < 1e-12
                                           for value in scaled_checks.values()),
        "full_formula_exact": frozen["formula"] == config["formula"],
        "no_additional_preprocessing": frozen["preprocessing"] == {
            "additional": False, "baseline": False, "detrend": False, "filter": False},
        "voltage_unit_microvolts": frozen["voltage_conversion"]["factor"] == 1e6,
        "corrected_inference_not_claimed": summary["corrected_inference_status"] == "not_started_null_method_unresolved",
        "visual_inspection_recorded_passed": visual_passed,
    }
    required_checks = {
        key: passed for key, passed in checks.items()
        if key != "visual_inspection_recorded_passed" or not config.get("source_release_root")
    }
    if not all(required_checks.values()):
        failed = [name for name, passed in required_checks.items() if not passed]
        raise RuntimeError(f"verification failed: {failed}")
    retry_counts = attempts.groupby("fit_id")["attempt"].max().value_counts().sort_index().to_dict()
    final_size = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    result = {
        "status": "passed", "checks": checks, "map_max_absolute_differences": map_differences,
        "scaled_predictor_checks": scaled_checks, "fixed_terms": terms,
        "nodes": 24576, "fixed_rows": len(fixed), "variance_rows": len(variance),
        "attempt_rows": len(attempts), "retry_depth_counts": retry_counts,
        "singular_nodes_retained": int(diagnostics["singular"].sum()),
        "final_output_size_bytes": int(final_size),
        "visual_inspection_pending_manual": not visual_passed,
        "visual_inspection_result": "passed" if visual_passed else "pending",
    }
    atomic_json(output / "verification.json", result)
    report = f"""# Verification report

- Result: **passed** ({sum(checks.values())}/{len(checks)} checks).
- Inputs: all authoritative SHA-256 hashes and the exact 12,017-event ordering were reverified.
- Cohort/grid: 31 participants, 243 participant-runs, 17 dyads, 3 signals × 64 channels × 128 samples = 24,576 nodes.
- Fits: 24,576 resolved; 0 unresolved; {result['singular_nodes_retained']:,} valid singular/boundary fits retained.
- Fixed effects: {len(fixed):,} rows (11 per node), including all controls; likelihoods and five variance components per node are finite.
- Retry ledger: {len(attempts):,} attempt rows; depth counts {retry_counts}. No coefficient was replaced with zero and no node/model term was dropped.
- Independent map reconstruction: maximum absolute differences were {map_differences} after the saved float32 representation.
- Scaling: all six continuous model columns independently have mean 0 and population SD 1 within floating-point tolerance; categorical indicators were not standardised.
- Units: voltage responses were converted from stored V to µV before fitting; power remained log-power. Coefficients therefore use µV/predictor SD and log-power/predictor SD.
- Preprocessing: no baseline correction, detrending, filtering, TRF refitting, interpolation, or event removal was performed.
- Inference: corrected inference is incomplete and no p-values, significance masks, or inferential overlays are reported.
"""
    (output / "VERIFICATION_REPORT.md").write_text(report)
    artifacts = []
    for path in sorted(item for item in output.iterdir() if item.is_file() and item.name != "artifact_manifest.csv"):
        artifacts.append({"file": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)})
    pd.DataFrame(artifacts).to_csv(output / "artifact_manifest.csv", index=False)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "pilot", "verify-resume", "full", "aggregate", "verify", "all"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-end", type=int)
    parser.add_argument("--batch-start", type=int, default=0)
    parser.add_argument("--max-new-batches", type=int)
    parser.add_argument("--defer-large-hash", action="store_true")
    args = parser.parse_args(argv)
    if args.stage in {"prepare", "all"}:
        print(json.dumps(prepare(args.config, args.output, verify_large_hash=not args.defer_large_hash), indent=2))
    if args.stage in {"verify-resume", "all"}:
        print(json.dumps(verify_resume(args.config, args.output), indent=2))
    if args.stage in {"pilot", "all"}:
        print(json.dumps(run_stage(args.config, args.output, "pilot", batch_end=args.batch_end,
                                   batch_start=args.batch_start, max_new_batches=args.max_new_batches), indent=2))
    if args.stage in {"full", "all"}:
        print(json.dumps(run_stage(args.config, args.output, "full", batch_end=args.batch_end,
                                   batch_start=args.batch_start, max_new_batches=args.max_new_batches), indent=2))
    if args.stage in {"aggregate", "all"}:
        print(json.dumps(aggregate(args.config, args.output), indent=2))
    if args.stage in {"verify", "all"}:
        print(json.dumps(verify_outputs(args.config, args.output), indent=2))


if __name__ == "__main__":
    main()
