"""Compile verified corrected decoder checkpoints without starting any fits."""

from __future__ import annotations

import argparse
import json
import os
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from turntaking.release.contract import _stage_products

from . import decoding_convergence_recovery as recovery
from . import decoding_partner_act_sensitivity as partner
from . import run_heldout_duration_latency_decoding as reference


ROOT = recovery.RECOVERY_ROOT
STAGE = "decoding_convergence"
COMMON_PRODUCTS = (
    "observed/observed_matrices.npz", "inference/joint_max_inference.npz", "tables/omnibus_results.csv",
    "RUN_STATE.json", "PROVENANCE.json", "VERIFICATION.json", "FINAL_REPORT.md",
)
PARTNER_PRODUCTS = (
    "frozen/source_hashes.json", "frozen/recovery_input_mapping.json", "tables/final_comparison.csv",
    "tables/paired_change_bootstrap.csv", "bootstrap/paired_change_dyad_bootstrap.npz",
)
PRODUCTS = tuple(
    str(ROOT / name / product)
    for name in ("reference", "partner_act")
    for product in COMMON_PRODUCTS + (PARTNER_PRODUCTS if name == "partner_act" else ())
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _link_frozen(source: Path, target: Path) -> None:
    if target.exists():
        if not target.samefile(source):
            raise ValueError(f"Frozen input already exists with a different origin at {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target)


def _prepare_configs(release_root: Path, sources: tuple[recovery.SourceAnalysis, recovery.SourceAnalysis]) -> list[dict[str, Any]]:
    configs = []
    ref_root = release_root / ROOT / "reference"
    for source in sources:
        root = release_root / ROOT / source.name
        config = deepcopy(source.config)
        config["paths"]["output_root"] = str(root)
        for path in sorted((source.root / "frozen").iterdir()):
            if path.name not in {"source_hashes.json", "recovery_input_mapping.json"}:
                _link_frozen(path, root / "frozen" / path.name)
        if source.name == "reference":
            # The compiler and independent verifier read the frozen representation
            # and nested-TRF parity records. Neither has a preprocessing entry point.
            origin = source.root / "checkpoints/preprocessing"
            destination = root / "checkpoints/preprocessing"
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.symlink_to(origin, target_is_directory=True)
            if destination.resolve() != origin.resolve():
                raise ValueError(f"Wrong saved preprocessing source at {destination}")
        else:
            config["paths"]["reference_output"] = str(ref_root)
        configs.append(config)
    return configs


def _checkpoint_verifier(source: recovery.SourceAnalysis, root: Path, audit_path: Path):
    audited = _read_json(audit_path)["analyses"][source.name]
    plan = {row["path"]: row for kind in ("observed", "null") for row in audited[kind]}
    binding_path = root / "FIT_INPUTS.json"
    binding = _read_json(binding_path)
    fits = _read_json(root / "FITS.json")
    if (
        fits["status"] != "passed"
        or fits["binding_sha256"] != reference._sha256(binding_path)
        or binding["audited_checkpoint_ledger_sha256"] != reference._sha256(audit_path)
        or set(plan) != set(fits["checkpoints"])
        or fits["refit_counts"] != {kind: audited["counts"][kind]["refit"] for kind in ("observed", "null")}
    ):
        raise ValueError(f"Incomplete or unbound fit ledger for {source.name}")
    for name, digest in binding["frozen_input_sha256"].items():
        if reference._sha256(Path(name)) != digest:
            raise ValueError(f"Frozen decoder input changed during computation at {name}")
    for relative, checked in fits["checkpoints"].items():
        record = plan[relative]
        if (
            checked["action"] != record["action"]
            or reference._sha256(root / relative) != checked["sha256"]
            or reference._sha256(source.root / relative) != record["sha256"]
        ):
            raise ValueError(f"Original or corrected checkpoint changed at {relative}")
        if record["action"] == "reuse" and checked["sha256"] != record["sha256"]:
            raise ValueError(f"Reused output is not byte-identical at {relative}")
        if record["action"] == "refit":
            expected_fits = reference.N_TIMES if "run" in record else record["fits"]
            if checked["fits"] != expected_fits:
                raise ValueError(f"Missing convergence diagnostics at {relative}")
    groups: dict[tuple[str, str], list[int]] = {}
    for row in audited["observed"]:
        groups.setdefault((row["subject"], row["target"]), []).append(row["run"])
    identity = reference._json_hash(binding)

    def restart(path: Path) -> None:
        key = path.relative_to(root).as_posix()
        if not path.is_file():
            raise FileNotFoundError(path)
        record = plan[key]
        result = recovery._checkpoint(source, root, identity, record, groups[record["subject"], record["target"]])
        if not result["resumed"] or result["sha256"] != fits["checkpoints"][key]["sha256"]:
            raise ValueError(f"Checkpoint restart did not preserve the saved fit at {path}")

    for kind in ("observed", "null"):
        sample = next(row for row in audited[kind] if row["action"] == "refit")
        restart(root / sample["path"])
    return audited["counts"], binding, fits, restart


def verify_inference(inference: dict[str, np.ndarray]) -> None:
    """Reconstruct every joint-corrected p-value by ranking against the maxima."""
    maxima = inference["null_joint_maximum_above_chance"]
    if maxima.shape != (500,) or not np.isfinite(maxima).all():
        raise ValueError("Expected 500 finite joint null maxima")
    for target in reference.TARGETS:
        auc = inference[f"{target}_group_auc"].astype(float)
        if auc.shape != (128, 128) or not np.isfinite(auc).all():
            raise ValueError(f"Malformed observed {target} AUC field")
        rank = np.searchsorted(np.sort(maxima), auc - .5, side="left")
        p = (501 - rank) / 501
        np.testing.assert_array_equal(inference[f"{target}_corrected_p"], p.astype(np.float32))
        np.testing.assert_array_equal(inference[f"{target}_significant"], p < .05)


def _verify_bootstrap(config: dict[str, Any]) -> None:
    root = partner._root(config)
    observed = reference._load_npz(root / "observed/observed_matrices.npz")
    bootstrap = reference._load_npz(root / "bootstrap/paired_change_dyad_bootstrap.npz")
    table = pd.read_csv(root / "tables/paired_change_bootstrap.csv").set_index(["target", "estimand"])
    metadata = pd.read_csv(partner._ref(config) / "frozen/matched_event_metadata.csv", usecols=["subject_id", "dyad_id"])
    subjects = pd.DataFrame({"subject_id": observed["subjects"].astype(str)}).merge(
        metadata.drop_duplicates(), on="subject_id", how="left", validate="one_to_one"
    )
    if subjects.dyad_id.isna().any():
        raise ValueError("Missing dyad for bootstrap subject")
    codes = pd.Categorical(subjects.dyad_id).codes
    clusters = int(codes.max() + 1)
    schedule = bootstrap["dyad_schedule"]
    expected = np.random.default_rng(int(config["bootstrap"]["seed"])).integers(
        0, clusters, size=(2000, clusters), dtype=np.int16
    )
    np.testing.assert_array_equal(bootstrap["subjects"], observed["subjects"])
    np.testing.assert_array_equal(schedule, expected)
    weights = (schedule[:, :, None] == codes[None, None, :]).sum(axis=1)
    for target in reference.TARGETS:
        sensitivity = observed[f"{target}_sensitivity_participant_auc"]
        original = observed[f"{target}_reference_participant_auc"]
        difference = observed[f"{target}_difference_participant_auc"].astype(float)
        np.testing.assert_allclose(difference, sensitivity.astype(float) - original, atol=6e-8, rtol=0)
        for estimand, values in (
            ("mean_diagonal_auc_change", np.diagonal(difference, axis1=1, axis2=2).mean(axis=1)),
            ("mean_full_matrix_auc_change", difference.mean(axis=(1, 2))),
        ):
            estimates = weights @ values / weights.sum(axis=1)
            np.testing.assert_array_equal(bootstrap[f"{target}_{estimand}"], estimates.astype(np.float32))
            summary = table.loc[(target, estimand)]
            np.testing.assert_allclose(
                summary[["estimate", "ci_2.5", "ci_97.5"]].to_numpy(dtype=float),
                [values.mean(), *np.quantile(estimates, [.025, .975])], atol=1e-12, rtol=0,
            )


def _report(root: Path, name: str, counts: dict[str, Any], fit_summary: dict[str, Any]) -> None:
    outcomes = pd.read_csv(root / "tables/omnibus_results.csv")
    table = outcomes[["target", "mean_diagonal_auc", "minimum_corrected_p", "significant_cells"]].copy()
    if name == "partner_act":
        observed = pd.read_csv(root / "tables/observed_summaries.csv")
        bootstrap = pd.read_csv(root / "tables/paired_change_bootstrap.csv")
        comparison = []
        for target in reference.TARGETS:
            scores = observed.loc[observed.target.eq(target)].set_index("version")
            changes = bootstrap.loc[bootstrap.target.eq(target)].set_index("estimand")
            result = outcomes.loc[outcomes.target.eq(target)].iloc[0]
            row = {
                "target": target,
                "reference_diagonal_auc": scores.loc["reference", "mean_diagonal_auc"],
                "adjusted_diagonal_auc": scores.loc["partner_act_adjusted", "mean_diagonal_auc"],
                "reference_full_auc": scores.loc["reference", "mean_full_matrix_auc"],
                "adjusted_full_auc": scores.loc["partner_act_adjusted", "mean_full_matrix_auc"],
                "adjusted_min_corrected_p": result.minimum_corrected_p,
                "adjusted_significant_cells": int(result.significant_cells),
            }
            for label, estimand in (
                ("diagonal", "mean_diagonal_auc_change"),
                ("full", "mean_full_matrix_auc_change"),
            ):
                row[f"{label}_change"] = changes.loc[estimand, "estimate"]
                row[f"{label}_change_ci_lower"] = changes.loc[estimand, "ci_2.5"]
                row[f"{label}_change_ci_upper"] = changes.loc[estimand, "ci_97.5"]
                row[f"{label}_change_ci"] = (
                    f"[{row[f'{label}_change_ci_lower']:.4f}, {row[f'{label}_change_ci_upper']:.4f}]"
                )
            comparison.append(row)
        reference._atomic_csv(root / "tables/final_comparison.csv", pd.DataFrame(comparison))
    lines = [
        "# Deterministic run-held-out decoding", "", f"Analysis: {name.replace('_', ' ')}.", "",
        table.to_markdown(index=False), "",
        "The original LinearSVC objective, automatic primal/dual selection, C, tolerance, feature scaling, "
        "folds, metrics and inference are retained. The corrected fits used seed 20261214 and an initial cap of "
        f"100,000 iterations. The maximum measured iteration count was {fit_summary['maximum_iterations']:,}. "
        "Each new fit was required to converge.", "",
        f"Observed checkpoints: {counts['observed']['reuse']} reused and {counts['observed']['refit']} refitted. "
        f"Null checkpoints: {counts['null']['reuse']} reused and {counts['null']['refit']} refitted.", "",
        "Inference uses the original 500 dyad-coordinated shifts and the upper-tail maximum across both targets "
        "and all train/test cells.", "",
    ]
    if name == "partner_act":
        lines += [
            "Partner speech-act category effects were learned from the training runs only and subtracted before scaling. "
            "The 2,000-draw dyad bootstrap describes paired changes in AUC.", "",
        ]
    (root / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def compile_products(release_root: Path, audit_path: Path) -> None:
    sources = recovery.load_sources(release_root)
    configs = _prepare_configs(release_root, sources)
    for source, config in zip(sources, configs, strict=True):
        root = reference._root(config)
        counts, binding, fits, restart = _checkpoint_verifier(source, root, audit_path)
        engine = reference if source.name == "reference" else partner
        if source.name == "partner_act":
            ref_root = partner._ref(config)
            hashes = _read_json(source.root / "frozen/source_hashes.json")
            for relative in tuple(hashes):
                if relative != "partner_metadata":
                    hashes[relative] = reference._sha256(ref_root / relative)
            reference._atomic_json(root / "frozen/source_hashes.json", hashes)
            mapping = _read_json(source.root / "frozen/recovery_input_mapping.json")
            mapping["prior_source_reference"] = mapping["reference_output_read_only"]
            mapping["reference_output_read_only"] = str(ref_root)
            reference._atomic_json(root / "frozen/recovery_input_mapping.json", mapping)
        engine._compile_observed(config)
        maximum, batch = (int(config["null"][key]) for key in ("maximum_resamples", "batch_size"))
        group_stage = reference._group_null_batch if engine is reference else partner._group_null
        for start in range(0, maximum, batch):
            group_stage(config, start, min(start + batch, maximum))
        inference_path = engine._compile_inference(config)
        verify_inference(reference._load_npz(inference_path))
        figures = []
        if engine is partner:
            partner._bootstrap(config)
            _verify_bootstrap(config)
            figures = partner._plot(config)
        checks = engine._verify(source.config_path, config, checkpoint_restart=restart)
        refit_values = [value for value in fits["checkpoints"].values() if value["action"] == "refit"]
        convergence = {
            "audit_counts": counts,
            "policy": binding["solver"],
            "pilot": binding["pilot"],
            "maximum_iterations": max(value["maximum_iterations"] for value in refit_values),
            "retrying_fits": sum(value["retrying_fits"] for value in refit_values),
            "new_converged_fits": sum(value["fits"] for value in refit_values),
            "workers": fits["workers"],
            "summed_refit_seconds": sum(value["seconds"] for value in refit_values),
            "wall_seconds_last_fit_session": fits["wall_seconds_this_session"],
        }
        checks.update(
            joint_masks_exact=True, all_checkpoint_hashes_verified=True, corrected_restart_byte_stable=True,
            convergence=convergence,
        )
        if engine is partner:
            checks["dyad_bootstrap_exact"] = True
        reference._atomic_json(root / "VERIFICATION.json", checks)
        if not checks["passed"]:
            raise RuntimeError(f"Independent {source.name} decoding verification failed at {root}")
        _report(root, source.name, counts, convergence)
        provenance = _read_json(source.root / "PROVENANCE.json")
        provenance.pop("figure_paths", None)
        provenance.update(
            observed_sha256=reference._sha256(root / "observed/observed_matrices.npz"),
            inference_sha256=reference._sha256(inference_path), verification=checks,
            implementation=str(Path(__file__).resolve()), implementation_sha256=reference._sha256(Path(__file__)),
            figures=[str(path) for path in figures],
            convergence_correction={
                "prior_source": str(source.root), "prior_source_provenance_sha256": reference._sha256(source.root / "PROVENANCE.json"),
                "fit_inputs_sha256": reference._sha256(root / "FIT_INPUTS.json"),
                "fits_sha256": reference._sha256(root / "FITS.json"), **convergence,
            },
        )
        reference._atomic_json(root / "PROVENANCE.json", provenance)
        reference._atomic_json(root / "RUN_STATE.json", {
            "status": "complete", "completed_observed_folds": len([k for k in fits["checkpoints"] if "/observed/" in k]),
            "completed_null_resamples": maximum,
        })
        print(json.dumps({"analysis": source.name, "independent_verification": checks}), flush=True)
    reference._atomic_json(release_root / "workflow/sources" / f"{STAGE}.json", {
        "status": "passed", "created_at": datetime.now(UTC).isoformat(), "route": "sources", "stage": STAGE,
        "products": _stage_products(release_root, PRODUCTS, STAGE),
        "handoffs": _stage_products(release_root, [
            str(ROOT / name / filename) for name in ("reference", "partner_act") for filename in ("FIT_INPUTS.json", "FITS.json")
        ], STAGE),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    compile_products(args.release_root.resolve(), args.audit)


if __name__ == "__main__":
    main()
