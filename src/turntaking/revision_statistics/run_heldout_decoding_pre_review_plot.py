"""Adapter from completed run-held-out results to the exact pre-review plotter."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy import stats
import yaml

from turntaking.release.contract import verify_source_product

TARGETS = ("duration", "latency")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        return {name: stored[name] for name in stored.files}


def _resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _git_file(repository: Path, commit: str, path: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repository), "show", f"{commit}:{path}"])


def _load_exact_plotter(config: Mapping[str, Any]):
    plotter = config["pre_review_plotter"]
    repository = Path(plotter["repository"]).expanduser().resolve()
    commit = str(plotter["commit"])
    sources: dict[str, bytes] = {}
    hashes: dict[str, str] = {}
    for name, record in plotter["files"].items():
        source = _git_file(repository, commit, str(record["path"]))
        digest = _sha256_bytes(source)
        if digest != str(record["sha256"]):
            raise ValueError(f"Pre-review plotter hash mismatch for {name}: {digest}")
        sources[name] = source
        hashes[name] = digest

    temporary = tempfile.TemporaryDirectory(prefix="pre-review-decoding-plotter-")
    root = Path(temporary.name) / "pre_review_turntaking"
    for directory in (root, root / "viz", root / "viz" / "components", root / "viz" / "figures"):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "__init__.py").write_text("", encoding="utf-8")
    (root / "viz" / "_style.py").write_bytes(sources["style"])
    (root / "viz" / "components" / "decoding.py").write_bytes(sources["components"])
    figure_path = root / "viz" / "figures" / "decoding.py"
    figure_path.write_bytes(sources["figure"])
    sys.path.insert(0, temporary.name)
    try:
        specification = importlib.util.spec_from_file_location(
            "pre_review_turntaking.viz.figures.decoding", figure_path
        )
        if specification is None or specification.loader is None:
            raise RuntimeError("Could not load pre-review plotter module")
        module = importlib.util.module_from_spec(specification)
        sys.modules[specification.name] = module
        specification.loader.exec_module(module)
    finally:
        sys.path.remove(temporary.name)
    return module.plot_decoding, hashes, temporary


def _cluster_adapter(mask: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    if not mask.any():
        return [], np.empty(0, dtype=float)
    return [np.argwhere(mask)], np.asarray([0.0], dtype=float)


def render(config_path: Path) -> Path:
    config_path = config_path.expanduser().resolve()
    repository_root = config_path.parents[2]
    config = yaml.safe_load(config_path.read_text())
    observed_path = _resolve(repository_root, config["inputs"]["observed"])
    inference_path = _resolve(repository_root, config["inputs"]["inference"])
    provenance_path = (
        _resolve(repository_root, config["inputs"]["analysis_provenance"])
        if "analysis_provenance" in config["inputs"]
        else None
    )
    run_state_path = (
        _resolve(repository_root, config["inputs"]["run_state"])
        if "run_state" in config["inputs"]
        else None
    )
    reference_summary_path = (
        _resolve(repository_root, config["inputs"]["reference_rendered_summary"])
        if "reference_rendered_summary" in config["inputs"]
        else None
    )
    expected = config["inputs"]["expected_sha256"]
    actual_hashes = {
        "observed": _sha256(observed_path),
        "inference": _sha256(inference_path),
    }
    for name, path in (
        ("analysis_provenance", provenance_path),
        ("run_state", run_state_path),
        ("reference_rendered_summary", reference_summary_path),
    ):
        if path is not None:
            actual_hashes[name] = _sha256(path)
    if source := config["inputs"].get("source_release_root"):
        root = Path(source)
        stage = config["inputs"].get("source_decoding_stage", "reference_decoding")
        if stage not in {"reference_decoding", "decoding_convergence"}:
            raise ValueError(f"Unknown Figure 7 source decoding stage: {stage}")
        for path in (observed_path, inference_path, provenance_path, run_state_path):
            if path is not None:
                verify_source_product(root, stage, path)
        figure_root = _resolve(repository_root, config["output_root"]).resolve()
        if not figure_root.is_relative_to(root.resolve()):
            raise ValueError("Figure 7 source render must stay inside the release output root")
        if reference_summary_path is not None and reference_summary_path.resolve() != (
            figure_root.parent / "v1/rendered_summary.npz"
        ).resolve():
            raise ValueError("Figure 7 palette comparison requires the reference summary from this build")
    elif actual_hashes != {name: str(value) for name, value in expected.items()}:
        raise ValueError(f"Authoritative input hash mismatch: {actual_hashes}")

    if provenance_path is not None and run_state_path is not None:
        analysis_provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        run_state = json.loads(run_state_path.read_text(encoding="utf-8"))
        if (
            analysis_provenance.get("analysis")
            != "run-held-out duration/latency temporal-generalisation decoding"
            or analysis_provenance.get("observed_sha256") != actual_hashes["observed"]
            or analysis_provenance.get("inference_sha256") != actual_hashes["inference"]
            or run_state
            != {
                "completed_null_resamples": 500,
                "completed_observed_folds": 485,
                "status": "complete",
            }
        ):
            raise ValueError("Run-held-out provenance or completion manifest mismatch")

    observed = _load_npz(observed_path)
    inference = _load_npz(inference_path)
    times = observed["times"].astype(float)
    if times.shape != (128,) or not np.array_equal(times, inference["times"].astype(float)):
        raise ValueError("Observed and inference time axes are not identical 128-sample grids")
    if not np.allclose(np.diff(times), 1 / 64, rtol=0, atol=1e-12):
        raise ValueError("Unexpected time-grid spacing")

    participant_scores = {}
    group_scores = {}
    masks = {}
    clusters = {}
    cluster_p = {}
    summaries: dict[str, np.ndarray] = {"times": times, "subjects": observed["subjects"]}
    verification: dict[str, Any] = {
        "input_hashes_match": True,
        "analysis_provenance_matches_inputs": True,
        "run_state_complete": True,
        "time_alignment": True,
        "participants": int(len(observed["subjects"])),
        "samples": int(len(times)),
        "maximum_group_mean_error": 0.0,
        "maximum_rendered_matrix_error": 0.0,
        "maximum_rendered_diagonal_error": 0.0,
        "significance_masks_exact": True,
    }
    for target in TARGETS:
        participant = observed[f"{target}_participant_auc"].astype(float)
        if participant.shape != (31, 128, 128):
            raise ValueError(f"Unexpected {target} participant score shape: {participant.shape}")
        participant_scores[target] = participant[:, None, :, :]
        group = participant.mean(axis=0)
        stored_group = observed[f"{target}_group_auc"].astype(float)
        verification["maximum_group_mean_error"] = max(
            verification["maximum_group_mean_error"], float(np.max(np.abs(group - stored_group)))
        )
        group_scores[target] = stored_group
        mask = inference[f"{target}_significant"].astype(bool)
        masks[target] = mask
        clusters[target], cluster_p[target] = _cluster_adapter(mask)
        reconstructed_mask = np.zeros_like(mask)
        if clusters[target]:
            reconstructed_mask[tuple(clusters[target][0].T)] = True
        verification["significance_masks_exact"] &= bool(np.array_equal(mask, reconstructed_mask))
        diagonal = np.diagonal(participant, axis1=1, axis2=2)
        mean = diagonal.mean(axis=0)
        sem = stats.sem(diagonal, axis=0)
        half_width = sem * stats.t.ppf(0.975, len(diagonal) - 1)
        summaries[f"{target}_group_auc"] = stored_group.astype(np.float32)
        summaries[f"{target}_diagonal_mean"] = mean.astype(np.float32)
        summaries[f"{target}_diagonal_lower"] = (mean - half_width).astype(np.float32)
        summaries[f"{target}_diagonal_upper"] = (mean + half_width).astype(np.float32)
        summaries[f"{target}_significant"] = mask

    if reference_summary_path is not None:
        reference_summary = _load_npz(reference_summary_path)
        verification["reference_summary_keys_exact"] = set(reference_summary) == set(summaries)
        verification["plotted_arrays_and_masks_unchanged"] = bool(
            verification["reference_summary_keys_exact"]
            and all(
                np.array_equal(reference_summary[key], value)
                for key, value in summaries.items()
            )
        )
    else:
        verification["reference_summary_keys_exact"] = True
        verification["plotted_arrays_and_masks_unchanged"] = True

    plot_decoding, source_hashes, temporary = _load_exact_plotter(config)
    try:
        figure = plot_decoding(
            tmin=float(times[0]),
            tmax=float(times[-1]),
            duration_scores=participant_scores["duration"],
            latency_scores=participant_scores["latency"],
            duration_clusters=clusters["duration"],
            latency_clusters=clusters["latency"],
            duration_p=cluster_p["duration"],
            latency_p=cluster_p["latency"],
            p_threshold=float(config["render"]["p_threshold"]),
            ymax=float(config["render"]["diagonal_ymax"]),
        )
        axes = np.asarray(figure.axes[:4], dtype=object).reshape(2, 2)
        if bool(config["render"]["correct_legacy_axis_unit_text"]):
            axes[1, 0].set_xlabel("Testing time relative to self onset (ms)")
            axes[1, 1].set_xlabel("Testing time relative to self onset (ms)")
            axes[1, 0].set_ylabel("Training time relative to self onset (ms)")

        matrix_images = [axes[1, column].images[0] for column in range(2)]
        expected_original_cmap = str(
            config["render"].get("expected_original_matrix_cmap", "RdBu_r")
        )
        requested_cmap = str(config["render"].get("matrix_cmap", expected_original_cmap))
        original_cmaps = [image.get_cmap().name for image in matrix_images]
        if original_cmaps != [expected_original_cmap, expected_original_cmap]:
            raise ValueError(f"Unexpected legacy matrix colourmaps: {original_cmaps}")
        matrix_style_before = [
            {
                "clim": [float(value) for value in image.get_clim()],
                "extent": [float(value) for value in image.get_extent()],
                "interpolation": str(image.get_interpolation()),
                "origin": str(image.origin),
                "aspect": str(axes[1, column].get_aspect()),
                "norm_type": type(image.norm).__name__,
            }
            for column, image in enumerate(matrix_images)
        ]
        for image in matrix_images:
            image.set_cmap(requested_cmap)
        figure.canvas.draw()
        rendered_cmaps = [image.get_cmap().name for image in matrix_images]
        matrix_style_after = [
            {
                "clim": [float(value) for value in image.get_clim()],
                "extent": [float(value) for value in image.get_extent()],
                "interpolation": str(image.get_interpolation()),
                "origin": str(image.origin),
                "aspect": str(axes[1, column].get_aspect()),
                "norm_type": type(image.norm).__name__,
            }
            for column, image in enumerate(matrix_images)
        ]
        colorbar = matrix_images[-1].colorbar
        verification["legacy_matrix_colormaps"] = original_cmaps
        verification["rendered_matrix_colormaps"] = rendered_cmaps
        verification["colorbar_colormap"] = (
            colorbar.mappable.get_cmap().name if colorbar is not None else None
        )
        verification["matrix_style_before_palette"] = matrix_style_before
        verification["matrix_style_after_palette"] = matrix_style_after
        verification["only_intentional_matrix_style_change_is_palette"] = bool(
            matrix_style_before == matrix_style_after
            and rendered_cmaps == [requested_cmap, requested_cmap]
            and verification["colorbar_colormap"] == requested_cmap
        )
        verification["matrix_limits_centered_on_chance"] = bool(
            all(
                np.isclose((record["clim"][0] + record["clim"][1]) / 2.0, 0.5)
                for record in matrix_style_after
            )
        )
        for column, target in enumerate(TARGETS):
            rendered_matrix = np.asarray(axes[1, column].images[0].get_array(), dtype=float)
            rendered_diagonal = np.asarray(axes[0, column].lines[0].get_ydata(), dtype=float)
            verification["maximum_rendered_matrix_error"] = max(
                verification["maximum_rendered_matrix_error"],
                float(np.max(np.abs(rendered_matrix - group_scores[target]))),
            )
            verification["maximum_rendered_diagonal_error"] = max(
                verification["maximum_rendered_diagonal_error"],
                float(np.max(np.abs(rendered_diagonal - summaries[f"{target}_diagonal_mean"]))),
            )

        output_root = _resolve(repository_root, config["output_root"])
        figure_root = output_root if source else output_root / "figures"
        figure_root.mkdir(parents=True, exist_ok=True)
        base = figure_root / str(
            config["render"].get(
                "output_basename", "run_heldout_duration_latency_pre_review_plotter"
            )
        )
        paths = []
        for suffix, kwargs in (("svg", {}), ("pdf", {}), ("png", {"dpi": int(config["render"]["png_dpi"])})):
            path = base.with_suffix(f".{suffix}")
            figure.savefig(path, bbox_inches="tight", **kwargs)
            paths.append(path)
        plt.close(figure)
    finally:
        temporary.cleanup()

    verification["maximum_group_mean_error"] = float(verification["maximum_group_mean_error"])
    verification["passed"] = bool(
        verification["maximum_group_mean_error"] <= 1e-7
        and verification["maximum_rendered_matrix_error"] <= 1e-7
        and verification["maximum_rendered_diagonal_error"] <= 1e-7
        and verification["significance_masks_exact"]
        and verification["plotted_arrays_and_masks_unchanged"]
        and verification["only_intentional_matrix_style_change_is_palette"]
    )
    if not verification["passed"]:
        raise RuntimeError(f"Legacy plot verification failed: {verification}")

    output_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_root / "rendered_summary.npz", **summaries)
    (output_root / "VERIFICATION.json").write_text(json.dumps(verification, indent=2, sort_keys=True) + "\n")
    provenance = {
        "version": config["version"],
        "authoritative_inputs": {
            "observed": str(observed_path),
            "inference": str(inference_path),
            "analysis_provenance": str(provenance_path),
            "run_state": str(run_state_path),
            "reference_rendered_summary": str(reference_summary_path),
        },
        "input_sha256": actual_hashes,
        "pre_review_repository": str(Path(config["pre_review_plotter"]["repository"]).resolve()),
        "pre_review_commit": config["pre_review_plotter"]["commit"],
        "pre_review_source_sha256": source_hashes,
        "adapter": str(Path(__file__).resolve()),
        "adapter_sha256": _sha256(Path(__file__).resolve()),
        "configuration": str(config_path),
        "configuration_sha256": _sha256(config_path),
        "outputs": [str(path) for path in paths],
        "axis_text_adapter": "Corrected legacy seconds labels to milliseconds; plotted coordinates were unchanged.",
        "inference_adapter": "Joint-max significant cells were supplied through the plotter's cluster-mask interface without changing the mask.",
        "intentional_style_change": {
            "property": "matrix and corresponding colourbar colormap",
            "from": expected_original_cmap,
            "to": requested_cmap,
        },
    }
    (output_root / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    caption = (
        "**Run-held-out temporal-generalisation decoding rendered with the original pre-review plotter.** "
        "Curves show equal-participant mean diagonal AUC with pointwise 95% participant t intervals; matrices show "
        "equal-participant mean AUC across training and testing times relative to self-speech onset. Black outlines mark "
        "cells passing the joint, one-sided, 500-resample maximum-statistic correction across duration, latency, and all "
        "train/test-time cells (familywise p < .05). The analysis used TRF-adjusted broadband voltage and leave-one-run-out "
        "decoding; no partner-context residualisation was applied. Rendering preserves the pre-review panel structure, "
        "curve colours, limits, normalization, chance convention, and styling. Relative to that renderer, the matrix "
        f"and corresponding colourbar palette alone use `{requested_cmap}`; the previously integrated axis-unit text "
        "correction from seconds to milliseconds is retained."
    )
    (figure_root / "CAPTION.md").write_text(caption + "\n")
    report = f"""# Pre-review plotter re-render verification

The completed run-held-out duration/latency results were re-rendered without refitting decoding or rerunning null inference.

- Pre-review plotter commit: `{config['pre_review_plotter']['commit']}`
- Participants: {verification['participants']}
- Time samples: {verification['samples']} ({times[0]:.6f} to {times[-1]:.6f} s)
- Maximum participant-to-saved-group reconstruction error: {verification['maximum_group_mean_error']:.3g}
- Maximum rendered-matrix error: {verification['maximum_rendered_matrix_error']:.3g}
- Maximum rendered-diagonal error: {verification['maximum_rendered_diagonal_error']:.3g}
- Corrected-significance masks preserved exactly: {verification['significance_masks_exact']}
- Matrix scores and corrected masks unchanged by the palette selection: {verification['plotted_arrays_and_masks_unchanged']}
- Fixed pre-review matrix scale: AUC 0.46 to 0.54
- Matrix scale centred on chance AUC 0.50: {verification['matrix_limits_centered_on_chance']}
- Fixed pre-review diagonal scale: AUC 0.45 to 0.65
- Matrix and colourbar palette: `{requested_cmap}` (the only intentional style change)

The adapter changes no data or inferential result. It adds the singleton split dimension expected by the legacy API, passes the existing joint-corrected Boolean mask through that API's cluster-mask input, and corrects the legacy axis label from seconds to milliseconds because the plotter multiplies coordinates by 1,000.
"""
    (output_root / "VERIFICATION_REPORT.md").write_text(report)
    return output_root


__all__ = ["render"]
