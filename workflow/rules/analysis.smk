# rules/analysis.smk

conda:
    CONDA_PY_ENV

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


rule erp:
    input:
        epochs=lambda wildcards: preprocessed_epoch_targets(),
        config=CONFIG_PATH
    output:
        ERP_ANALYSIS_OUT
    shell:
        r"""
        set -euo pipefail
        python -m turntaking.cli.main erp --config "{input.config}"
        """


rule tfr:
    input:
        epochs=lambda wildcards: preprocessed_epoch_targets(),
        config=CONFIG_PATH
    output:
        TFR_ANALYSIS_OUT
    threads:
        heavy_threads()
    resources:
        mem_mb=heavy_mem_mb()
    shell:
        r"""
        set -euo pipefail
        python -m turntaking.cli.main tfr --config "{input.config}"
        """


rule decoding:
    input:
        epochs=lambda wildcards: preprocessed_epoch_targets(),
        config=CONFIG_PATH
    output:
        scores=DECODING_ROOT + "/{contrast}/scores.npy",
        times=DECODING_ROOT + "/{contrast}/times.npy",
    threads:
        heavy_threads()
    resources:
        mem_mb=heavy_mem_mb()
    shell:
        r"""
        set -euo pipefail
        python -m turntaking.cli.main decoding \
          --config "{input.config}" \
          --contrast "{wildcards.contrast}"
        """


rule decoding_all:
    input:
        DECODING_ANALYSIS_OUT


rule mixed_effect:
    input:
        epochs=lambda wildcards: preprocessed_epoch_targets(),
        config=CONFIG_PATH
    output:
        table=MIXED_TABLE_OUT
    threads:
        light_threads()
    resources:
        mem_mb=light_mem_mb()
    shell:
        r"""
        set -euo pipefail
        python -m turntaking.cli.main mixed-effect --config "{input.config}" 

        """


rule mixed_effect_all:
    input:
        MIXED_TABLE_OUT
