"""Standalone release target for the partner-act decoding sensitivity."""

configfile: "configs/revision/decoding_partner_act_sensitivity_v1.yaml"

from pathlib import Path

PROJECT_ROOT = Path(workflow.basedir).resolve().parent
ANALYSIS_CONFIG = PROJECT_ROOT / "configs/revision/decoding_partner_act_sensitivity_v1.yaml"
OUTPUT_ROOT = PROJECT_ROOT / str(config["paths"]["output_root"])
RUNNER = PROJECT_ROOT / "scripts/stream_e/run_decoding_partner_act_sensitivity.py"


rule all:
    input:
        OUTPUT_ROOT / "FINAL_REPORT.md",
        OUTPUT_ROOT / "VERIFICATION.json",
        OUTPUT_ROOT / "figures/duration_partner_act_sensitivity_temporal_generalisation.svg",
        OUTPUT_ROOT / "figures/latency_partner_act_sensitivity_temporal_generalisation.svg",


rule decoding_partner_act_sensitivity:
    input:
        config=ANALYSIS_CONFIG,
        runner=RUNNER,
        implementation=PROJECT_ROOT / "src/turntaking/revision_statistics/decoding_partner_act_sensitivity.py",
    output:
        report=OUTPUT_ROOT / "FINAL_REPORT.md",
        verification=OUTPUT_ROOT / "VERIFICATION.json",
        duration=OUTPUT_ROOT / "figures/duration_partner_act_sensitivity_temporal_generalisation.svg",
        latency=OUTPUT_ROOT / "figures/latency_partner_act_sensitivity_temporal_generalisation.svg",
    threads: int(config["resources"]["workers"])
    resources:
        mem_mb=lambda wildcards, threads: 2048 * threads
    shell:
        "TURNTAKING_PARTNER_ACT_WORKERS={threads} PYTHONPATH='{PROJECT_ROOT}/src' python '{input.runner}' --config '{input.config}' --stage all"
