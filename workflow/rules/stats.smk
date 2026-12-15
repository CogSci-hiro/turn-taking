# workflow/rules/stats.smk

from pathlib import Path

def stats_erp_out_dir() -> Path:
    return out_dir() / "stats" / "erp"

def stats_tfr_out_dir() -> Path:
    return out_dir() / "stats" / "tfr"

def stats_decoding_out_dir() -> Path:
    return out_dir() / "stats" / "decoding"

def heavy_mem_mb() -> int:
    return int(config.get("execution", {}).get("mem_mb_heavy", 10_000))


LMM_MODEL_STAMP = MIXED_ROOT + "/lmm/models/.done"
LMM_MODELS_OUT = MIXED_ROOT + "/lmm/tables/models.csv"
LMM_LRT_OUT = MIXED_ROOT + "/lmm/tables/lrt_comparisons.csv"
LMM_LRT_FDR_OUT = MIXED_ROOT + "/lmm/tables/lrt_comparisons_fdr.csv"
LMM_MORE_OUT = MIXED_ROOT + "/lmm_more/results.csv"


def erp_contrasts() -> list[str]:
    return list(config.get("analysis", {}).get("contrasts", []))

def erp_outputs_for_contrast(contrast: str) -> list[str]:
    base = out_dir() / "erp" / contrast
    if contrast == "duration":
        cond1 = "long_ave.fif"
        cond2 = "short_ave.fif"
    elif contrast == "latency":
        cond1 = "fast_ave.fif"
        cond2 = "slow_ave.fif"
    else:
        raise ValueError(f"Unknown ERP contrast: {contrast}")

    return [
        str(base / "difference_ave.fif"),
        str(base / "evoked-data.npy"),
        str(base / cond1),
        str(base / cond2),
        str(base / "n_trials.csv"),
        str(base / "metadata.hdf5"),
        str(base / "offsets.csv"),
    ]

ERP_OUT = [p for c in erp_contrasts() for p in erp_outputs_for_contrast(c)]


if USE_PY_CONDA_ENV:
    rule test_erp:
        conda: CONDA_PY_ENV
        input:
            erp_outputs=ERP_OUT,  # or just the specific per-contrast inputs
            cfg=lambda wildcards: config_inputs("erp")
        output:
            hdf5=str(stats_erp_out_dir() / "{contrast}" / "cluster_results.hdf5"),
            summary=str(stats_erp_out_dir() / "{contrast}" / "cluster_summary.csv")
        params:
            runtime_env=shell_runtime_env(),
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        shell:
            r"""
            set -euo pipefail
            {params.runtime_env}
            {params.pythonpath_env}
            python -m turntaking.cli.main cluster --config "{params.config_path}" --kind erp --contrast "{wildcards.contrast}"
            """
else:
    rule test_erp:
        input:
            erp_outputs=ERP_OUT,  # or just the specific per-contrast inputs
            cfg=lambda wildcards: config_inputs("erp")
        output:
            hdf5=str(stats_erp_out_dir() / "{contrast}" / "cluster_results.hdf5"),
            summary=str(stats_erp_out_dir() / "{contrast}" / "cluster_summary.csv")
        params:
            runtime_env=shell_runtime_env(),
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        shell:
            r"""
            set -euo pipefail
            {params.runtime_env}
            {params.pythonpath_env}
            python -m turntaking.cli.main cluster --config "{params.config_path}" --kind erp --contrast "{wildcards.contrast}"
            """


ERP_CLUSTER_OUT = [
    *expand(
        str(stats_erp_out_dir() / "{contrast}" / "cluster_results.hdf5"),
        contrast=erp_contrasts(),
    ),
    *expand(
        str(stats_erp_out_dir() / "{contrast}" / "cluster_summary.csv"),
        contrast=erp_contrasts(),
    ),
]


rule test_erp_all:
    """
    Run ERP cluster tests for all configured contrasts.
    Wildcard-free target rule.
    """
    input:
        ERP_CLUSTER_OUT


# =============================================================================
# TFR cluster tests (mirrors ERP pattern, but adds {band})
# =============================================================================

def tfr_contrasts() -> list[str]:
    return list(config.get("analysis", {}).get("contrasts", []))


def tfr_bands() -> list[str]:
    return list(config.get("analysis", {}).get("bands", []))


def tfr_outputs_for_contrast_band(contrast: str, band: str) -> list[str]:
    base = out_dir() / "tfr" / contrast / band

    if contrast == "duration":
        cond1 = "long_ave.fif"
        cond2 = "short_ave.fif"
    elif contrast == "latency":
        cond1 = "fast_ave.fif"
        cond2 = "slow_ave.fif"
    else:
        raise ValueError(f"Unknown TFR contrast: {contrast}")

    return [
        str(base / "difference_ave.fif"),
        str(base / "induced-data.npy"),
        str(base / cond1),
        str(base / cond2),
        str(base / "n_trials.csv"),
        str(base / "metadata.hdf5"),
    ]


TFR_OUT = [
    p
    for c in tfr_contrasts()
    for b in tfr_bands()
    for p in tfr_outputs_for_contrast_band(c, b)
]


if USE_PY_CONDA_ENV:
    rule test_tfr:
        """
        TFR cluster permutation test (per contrast × band).
        Do not target this rule directly (it contains wildcards).
        Target `test_tfr_all` instead.
        """
        conda: CONDA_PY_ENV
        input:
            tfr_outputs=lambda wc: tfr_outputs_for_contrast_band(wc.contrast, wc.band),
            cfg=lambda wildcards: config_inputs("tfr")
        output:
            hdf5=str(stats_tfr_out_dir() / "{contrast}" / "{band}" / "cluster_results.hdf5"),
            summary=str(stats_tfr_out_dir() / "{contrast}" / "{band}" / "cluster_summary.csv")
        threads: 1
        resources:
            mem_mb=heavy_mem_mb()
        params:
            runtime_env=shell_runtime_env(),
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        shell:
            r"""
            set -euo pipefail
            {params.runtime_env}
            {params.pythonpath_env}
            python -m turntaking.cli.main cluster --config "{params.config_path}" --kind tfr --contrast "{wildcards.contrast}" --band "{wildcards.band}"
            """
else:
    rule test_tfr:
        """
        TFR cluster permutation test (per contrast × band).
        Do not target this rule directly (it contains wildcards).
        Target `test_tfr_all` instead.
        """
        input:
            tfr_outputs=lambda wc: tfr_outputs_for_contrast_band(wc.contrast, wc.band),
            cfg=lambda wildcards: config_inputs("tfr")
        output:
            hdf5=str(stats_tfr_out_dir() / "{contrast}" / "{band}" / "cluster_results.hdf5"),
            summary=str(stats_tfr_out_dir() / "{contrast}" / "{band}" / "cluster_summary.csv")
        threads: 1
        resources:
            mem_mb=heavy_mem_mb()
        params:
            runtime_env=shell_runtime_env(),
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        shell:
            r"""
            set -euo pipefail
            {params.runtime_env}
            {params.pythonpath_env}
            python -m turntaking.cli.main cluster --config "{params.config_path}" --kind tfr --contrast "{wildcards.contrast}" --band "{wildcards.band}"
            """


TFR_CLUSTER_OUT = [
    *expand(
        str(stats_tfr_out_dir() / "{contrast}" / "{band}" / "cluster_results.hdf5"),
        contrast=tfr_contrasts(),
        band=tfr_bands(),
    ),
    *expand(
        str(stats_tfr_out_dir() / "{contrast}" / "{band}" / "cluster_summary.csv"),
        contrast=tfr_contrasts(),
        band=tfr_bands(),
    ),
]

rule test_tfr_all:
    """
    Wildcard-free TFR cluster test target (all configured contrasts × bands).
    """
    input:
        TFR_CLUSTER_OUT


# Add near the top with other OUT lists
def decoding_contrasts() -> list[str]:
    return list(config.get("analysis",{}).get("contrasts",[]))

if USE_PY_CONDA_ENV:
    rule test_decoding:
        conda: CONDA_PY_ENV
        input:
            scores=str(out_dir() / "decoding" / "erp" / "{contrast}" / "scores.npy"),
            times=str(out_dir() / "decoding" / "erp" / "{contrast}" / "times.npy"),
            cfg=lambda wildcards: config_inputs("decoding"),
        output:
            hdf5=str(stats_decoding_out_dir() / "erp" / "{contrast}" / "cluster_results.hdf5"),
            summary=str(stats_decoding_out_dir() / "erp" / "{contrast}" / "cluster_summary.csv"),
        threads: 1
        resources:
            mem_mb=heavy_mem_mb()
        params:
            runtime_env=shell_runtime_env(),
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        shell:
            r"""
            set -euo pipefail
            {params.runtime_env}
            {params.pythonpath_env}
            python -m turntaking.cli.main decoding-cluster \
              --config "{params.config_path}" \
              --feature erp \
              --contrast "{wildcards.contrast}"
            """
else:
    rule test_decoding:
        input:
            scores=str(out_dir() / "decoding" / "erp" / "{contrast}" / "scores.npy"),
            times=str(out_dir() / "decoding" / "erp" / "{contrast}" / "times.npy"),
            cfg=lambda wildcards: config_inputs("decoding"),
        output:
            hdf5=str(stats_decoding_out_dir() / "erp" / "{contrast}" / "cluster_results.hdf5"),
            summary=str(stats_decoding_out_dir() / "erp" / "{contrast}" / "cluster_summary.csv"),
        threads: 1
        resources:
            mem_mb=heavy_mem_mb()
        params:
            runtime_env=shell_runtime_env(),
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        shell:
            r"""
            set -euo pipefail
            {params.runtime_env}
            {params.pythonpath_env}
            python -m turntaking.cli.main decoding-cluster \
              --config "{params.config_path}" \
              --feature erp \
              --contrast "{wildcards.contrast}"
            """


DECODING_CLUSTER_OUT = [
    *expand(str(stats_decoding_out_dir() / "erp" / "{contrast}" / "cluster_results.hdf5"),contrast=decoding_contrasts()),
    *expand(str(stats_decoding_out_dir() / "erp" / "{contrast}" / "cluster_summary.csv"),contrast=decoding_contrasts()),
]

rule test_decoding_all:
    input:
        DECODING_CLUSTER_OUT


if USE_R_LMM_CONDA_ENV:
    rule lmm_fit:
        conda:
            str(Path(workflow.basedir) / "envs" / "r-lmm.yaml")
        input:
            table=MIXED_TABLE_OUT
        output:
            models_dir=LMM_MODEL_STAMP,
            models_csv=LMM_MODELS_OUT,
            lrt_csv=LMM_LRT_OUT,
            lrt_fdr_csv=LMM_LRT_FDR_OUT,
        shell:
            r"""
            set -euo pipefail
            mkdir -p {MIXED_ROOT}/lmm/models
            Rscript workflow/scripts/fit_lmm.R \
              --in "{input.table}" \
              --out "{MIXED_ROOT}/lmm" \
              --zscore TRUE \
              --run_as_factor FALSE
            touch {MIXED_ROOT}/lmm/models/.done
            """
else:
    rule lmm_fit:
        input:
            table=MIXED_TABLE_OUT
        output:
            models_dir=LMM_MODEL_STAMP,
            models_csv=LMM_MODELS_OUT,
            lrt_csv=LMM_LRT_OUT,
            lrt_fdr_csv=LMM_LRT_FDR_OUT,
        shell:
            r"""
            set -euo pipefail
            mkdir -p {MIXED_ROOT}/lmm/models
            Rscript workflow/scripts/fit_lmm.R \
              --in "{input.table}" \
              --out "{MIXED_ROOT}/lmm" \
              --zscore TRUE \
              --run_as_factor FALSE
            touch {MIXED_ROOT}/lmm/models/.done
            """


if USE_R_LMM_CONDA_ENV:
    rule lmm_more_fit:
        conda:
            str(Path(workflow.basedir) / "envs" / "r-lmm.yaml")
        input:
            table=MIXED_TABLE_OUT
        output:
            csv=LMM_MORE_OUT,
        shell:
            r"""
            set -euo pipefail
            Rscript workflow/scripts/fit_more_lmm.R \
              --in "{input.table}" \
              --out "{output.csv}" \
              --zscore TRUE \
              --run_as_factor FALSE
            """
else:
    rule lmm_more_fit:
        input:
            table=MIXED_TABLE_OUT
        output:
            csv=LMM_MORE_OUT,
        shell:
            r"""
            set -euo pipefail
            Rscript workflow/scripts/fit_more_lmm.R \
              --in "{input.table}" \
              --out "{output.csv}" \
              --zscore TRUE \
              --run_as_factor FALSE
            """
