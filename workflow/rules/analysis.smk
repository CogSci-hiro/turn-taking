# rules/analysis.smk

def heavy_threads() -> int:
    return int(config.get("execution", {}).get("threads_heavy", 10))

def light_threads() -> int:
    return int(config.get("execution", {}).get("threads_light", 1))

def heavy_mem_mb() -> int:
    return int(config.get("execution", {}).get("mem_mb_heavy", 10000))

def light_mem_mb() -> int:
    return int(config.get("execution", {}).get("mem_mb_light", 1000))


CONTRASTS = config["analysis"]["contrasts"]
BANDS = config["analysis"]["bands"]

ERP_ROOT = config["io"]["out_dir"] + "/erp"
TFR_ROOT = config["io"]["out_dir"] + "/tfr"
DECODING_ROOT = config["io"]["out_dir"] + "/decoding/erp"
MIXED_ROOT = config["io"]["out_dir"] + "/mixed_effect"
MIXED_TABLE_OUT = MIXED_ROOT + "/table.csv"

ERP_ANALYSIS_OUT = [
    *expand(ERP_ROOT + "/{contrast}/difference_ave.fif", contrast=CONTRASTS),
    *expand(ERP_ROOT + "/{contrast}/evoked-data.npy", contrast=CONTRASTS),
    *expand(ERP_ROOT + "/{contrast}/n_trials.csv", contrast=CONTRASTS),
    *expand(ERP_ROOT + "/{contrast}/metadata.hdf5", contrast=CONTRASTS),
    *expand(ERP_ROOT + "/{contrast}/offsets.csv", contrast=CONTRASTS),
    ERP_ROOT + "/duration/long_ave.fif",
    ERP_ROOT + "/duration/short_ave.fif",
    ERP_ROOT + "/latency/fast_ave.fif",
    ERP_ROOT + "/latency/slow_ave.fif",
]

TFR_ANALYSIS_OUT = [
    *expand(TFR_ROOT + "/{contrast}/{band}/difference_ave.fif", contrast=CONTRASTS, band=BANDS),
    *expand(TFR_ROOT + "/{contrast}/{band}/induced-data.npy", contrast=CONTRASTS, band=BANDS),
    *expand(TFR_ROOT + "/{contrast}/{band}/n_trials.csv", contrast=CONTRASTS, band=BANDS),
    *expand(TFR_ROOT + "/{contrast}/{band}/metadata.hdf5", contrast=CONTRASTS, band=BANDS),
    *expand(TFR_ROOT + "/duration/{band}/long_ave.fif", band=BANDS),
    *expand(TFR_ROOT + "/duration/{band}/short_ave.fif", band=BANDS),
    *expand(TFR_ROOT + "/latency/{band}/fast_ave.fif", band=BANDS),
    *expand(TFR_ROOT + "/latency/{band}/slow_ave.fif", band=BANDS),
]

DECODING_ANALYSIS_OUT = [
    *expand(DECODING_ROOT + "/{contrast}/scores.npy", contrast=CONTRASTS),
    *expand(DECODING_ROOT + "/{contrast}/times.npy", contrast=CONTRASTS),
]


if USE_PY_CONDA_ENV:
    rule erp:
        conda: CONDA_PY_ENV
        input:
            epochs=lambda wildcards: preprocessed_epoch_targets(),
            cfg=lambda wildcards: config_inputs("dataset", "erp")
        output:
            ERP_ANALYSIS_OUT
        params:
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        shell:
            r"""
            set -euo pipefail
            {params.pythonpath_env}
            python -m turntaking.cli.main erp --config "{params.config_path}"
            """


    rule tfr:
        conda: CONDA_PY_ENV
        input:
            epochs=lambda wildcards: preprocessed_epoch_targets(),
            cfg=lambda wildcards: config_inputs("dataset", "tfr")
        output:
            TFR_ANALYSIS_OUT
        params:
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        threads:
            heavy_threads()
        resources:
            mem_mb=heavy_mem_mb()
        shell:
            r"""
            set -euo pipefail
            {params.pythonpath_env}
            python -m turntaking.cli.main tfr --config "{params.config_path}"
            """


    rule decoding:
        conda: CONDA_PY_ENV
        input:
            epochs=lambda wildcards: preprocessed_epoch_targets(),
            cfg=lambda wildcards: config_inputs("dataset", "decoding")
        output:
            scores=DECODING_ROOT + "/{contrast}/scores.npy",
            times=DECODING_ROOT + "/{contrast}/times.npy",
        params:
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        threads:
            heavy_threads()
        resources:
            mem_mb=heavy_mem_mb()
        shell:
            r"""
            set -euo pipefail
            {params.pythonpath_env}
            python -m turntaking.cli.main decoding \
              --config "{params.config_path}" \
              --contrast "{wildcards.contrast}"
            """
else:
    rule erp:
        input:
            epochs=lambda wildcards: preprocessed_epoch_targets(),
            cfg=lambda wildcards: config_inputs("dataset", "erp")
        output:
            ERP_ANALYSIS_OUT
        params:
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        shell:
            r"""
            set -euo pipefail
            {params.pythonpath_env}
            python -m turntaking.cli.main erp --config "{params.config_path}"
            """


    rule tfr:
        input:
            epochs=lambda wildcards: preprocessed_epoch_targets(),
            cfg=lambda wildcards: config_inputs("dataset", "tfr")
        output:
            TFR_ANALYSIS_OUT
        params:
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        threads:
            heavy_threads()
        resources:
            mem_mb=heavy_mem_mb()
        shell:
            r"""
            set -euo pipefail
            {params.pythonpath_env}
            python -m turntaking.cli.main tfr --config "{params.config_path}"
            """


    rule decoding:
        input:
            epochs=lambda wildcards: preprocessed_epoch_targets(),
            cfg=lambda wildcards: config_inputs("dataset", "decoding")
        output:
            scores=DECODING_ROOT + "/{contrast}/scores.npy",
            times=DECODING_ROOT + "/{contrast}/times.npy",
        params:
            config_path=str(CONFIG_FILE),
            pythonpath_env=pythonpath_shell_env()
        threads:
            heavy_threads()
        resources:
            mem_mb=heavy_mem_mb()
        shell:
            r"""
            set -euo pipefail
            {params.pythonpath_env}
            python -m turntaking.cli.main decoding \
              --config "{params.config_path}" \
              --contrast "{wildcards.contrast}"
            """


rule decoding_all:
    input:
        DECODING_ANALYSIS_OUT


rule mixed_effect:
    input:
        epochs=lambda wildcards: preprocessed_epoch_targets(),
        cfg=lambda wildcards: config_inputs("mixed")
    output:
        table=MIXED_TABLE_OUT
    params:
        config_path=str(CONFIG_FILE),
        pythonpath_env=pythonpath_shell_env()
    threads:
        light_threads()
    resources:
        mem_mb=light_mem_mb()
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        python -m turntaking.cli.main mixed-effect --config "{params.config_path}" 

        """


rule mixed_effect_all:
    input:
        MIXED_TABLE_OUT
