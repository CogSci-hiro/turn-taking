"""Shared release-v1 paths and preflight rules."""

import shlex
from pathlib import Path

import yaml

from turntaking.release.contract import load_release_config, source_handoffs, source_products, validate_artifacts


RELEASE_CONFIG_FILE = RELEASE_CONFIG_PATH
RELEASE_CFG = load_release_config(RELEASE_CONFIG_FILE, strict=False)["release"]
RELEASE_OUTPUT_ROOT = Path(RELEASE_CFG["paths"]["output_root"])
RELEASE_PRODUCT_MAP = source_products(RELEASE_CFG)
RELEASE_HANDOFF_MAP = source_handoffs(RELEASE_CFG)
BEHAVIOURAL_RECIPE = str(REPO_ROOT / "scripts/release/fit_behavioural_models.R")
BEHAVIOURAL_SPEC = str(REPO_ROOT / "configs/revision/behavioural_models_v1.yaml")
BEHAVIOURAL_AUDIT = str(REPO_ROOT / "docs/v1/behavioural_cohort_counts.csv")
BEHAVIOURAL_STANDALONE = RELEASE_OUTPUT_ROOT / "analyses/behavioural_models/v1/standalone"
BEHAVIOURAL_SOURCE = RELEASE_OUTPUT_ROOT / "analyses/behavioural_models/v1/source"
BEHAVIOURAL_FITS = ["M1.rds", "M2.rds", "M3.rds"]
RELEASE_DRIVER_INPUTS = [
    str(RELEASE_CONFIG_FILE),
    str(REPO_ROOT / "scripts/release/run_release_stage.py"),
    str(SRC_DIR / "turntaking/release/contract.py"),
    str(SRC_DIR / "turntaking/release/acquisition_cohort.py"),
]
if RELEASE_CFG.get("products_manifest"):
    RELEASE_DRIVER_INPUTS.append(str(REPO_ROOT / RELEASE_CFG["products_manifest"]))


def release_marker(route, stage):
    return str(RELEASE_OUTPUT_ROOT / "workflow" / route / f"{stage}.json")


def source_stage_files(stage):
    return [str(RELEASE_OUTPUT_ROOT / output) for output in RELEASE_PRODUCT_MAP.get(stage, [])]


def source_stage_outputs(stage, *, preserve_existing=False):
    products = [
        *source_stage_files(stage),
        *(str(RELEASE_OUTPUT_ROOT / name) for name in RELEASE_HANDOFF_MAP.get(stage, [])),
    ]
    if preserve_existing:
        # Restarting these producers needs their validated files and frozen protocols.
        products = [update(path) for path in products]
    return [release_marker("sources", stage), *products]


def release_stage_command(route, stage, output):
    return (
        f"PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={shlex.quote(str(SRC_DIR))} "
        + shlex.join([
            sys.executable, str(REPO_ROOT / "scripts/release/run_release_stage.py"),
            "--config", str(RELEASE_CONFIG_FILE), "--route", route,
            "--stage", stage, "--output", output,
        ])
    )


def audited_behavioural_manifest(filename):
    root = os.environ.get("TURNTAKING_BEHAVIOURAL_MANIFEST_ROOT")
    if not root:
        raise ValueError("Set TURNTAKING_BEHAVIOURAL_MANIFEST_ROOT to the audited Section 1 manifests directory")
    return str(Path(root).resolve() / filename)


def acquisition_inputs(_wildcards):
    declarations = RELEASE_CFG.get("artifacts", {}).get("sources", {}).get("acquisition", [])
    paths = [item["path"] for item in declarations]
    if paths and all(Path(path).is_file() for path in paths):
        # Check the custodian evidence even when the existing outputs are current.
        validate_artifacts(RELEASE_CFG, "sources", "acquisition")
    return paths


rule behavioural_models_v1:
    input:
        master=lambda wildcards: audited_behavioural_manifest("section1_master_event_table.csv"),
        runs=lambda wildcards: audited_behavioural_manifest("section1_run_manifest.csv"),
        recipe=BEHAVIOURAL_RECIPE,
        spec=BEHAVIOURAL_SPEC,
        audit=BEHAVIOURAL_AUDIT,
    output:
        coefficients=str(BEHAVIOURAL_STANDALONE / "behavioural_mixed_effects.csv"),
        provenance=str(BEHAVIOURAL_STANDALONE / "fit_provenance.json"),
        diagnostics=str(BEHAVIOURAL_STANDALONE / "residual_diagnostics.csv"),
        fits=[str(BEHAVIOURAL_STANDALONE / file) for file in BEHAVIOURAL_FITS],
    params:
        directory=str(BEHAVIOURAL_STANDALONE),
    threads: 1
    shell:
        r"""
        umask 077
        OPENBLAS_NUM_THREADS={threads} OMP_NUM_THREADS={threads} MKL_NUM_THREADS={threads} \
          VECLIB_MAXIMUM_THREADS={threads} Rscript --vanilla {input.recipe:q} \
          {input.master:q} {input.runs:q} {input.spec:q} {input.audit:q} \
          {params.directory:q} {output.coefficients:q}
        """


rule release_source_preflight:
    input:
        RELEASE_DRIVER_INPUTS,
        [str(REPO_ROOT / relative) for relative in RELEASE_CFG.get("frozen_configs", [])]
    output:
        release_marker("sources", "preflight")
    shell:
        release_stage_command("sources", "preflight", release_marker("sources", "preflight"))


rule release_source_preprocessing:
    input:
        release_marker("sources", "preflight")
    output:
        source_stage_outputs("preprocessing")
    shell:
        release_stage_command("sources", "preprocessing", release_marker("sources", "preprocessing"))


rule release_source_eeg_preprocessing:
    input:
        source_stage_outputs("preprocessing")
    output:
        source_stage_outputs("eeg_preprocessing")
    shell:
        release_stage_command("sources", "eeg_preprocessing", release_marker("sources", "eeg_preprocessing"))


rule release_source_editorial:
    input:
        RELEASE_DRIVER_INPUTS,
        release_marker("sources", "preflight"),
    output:
        source_stage_outputs("editorial")
    shell:
        release_stage_command("sources", "editorial", release_marker("sources", "editorial"))


rule release_source_claims:
    input:
        source_stage_outputs("preprocessing"),
        BEHAVIOURAL_RECIPE,
        BEHAVIOURAL_SPEC,
        BEHAVIOURAL_AUDIT,
    output:
        source_stage_outputs("claims"),
        [str(BEHAVIOURAL_SOURCE / file) for file in BEHAVIOURAL_FITS],
    shell:
        release_stage_command("sources", "claims", release_marker("sources", "claims"))


rule release_source_acquisition:
    input:
        RELEASE_DRIVER_INPUTS,
        acquisition_inputs
    output:
        source_stage_outputs("acquisition")
    shell:
        release_stage_command("sources", "acquisition", release_marker("sources", "acquisition"))
