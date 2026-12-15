# workflow/rules/viz.smk

from pathlib import Path

def heavy_threads() -> int:
    return int(config.get("execution", {}).get("threads_heavy", 10))


def heavy_mem_mb() -> int:
    return int(config.get("execution", {}).get("mem_mb_heavy", 10_000))


FIG_MAIN = [
    str(out_dir() / "figures" / "main" / "fig3_behavior_histogram.png"),
    str(out_dir() / "figures" / "main" / "fig4_erp_timecourse.png"),
    str(out_dir() / "figures" / "main" / "fig5_erp_topomaps.png"),
    str(out_dir() / "figures" / "main" / "fig6_tfr_topomaps.png"),
    str(out_dir() / "figures" / "main" / "fig7_decoding.png"),
]
TABLE_MAIN = [
    str(out_dir() / "figures" / "main" / "table1_lmm_results.png"),
]

FIG_SUPP = [
    str(out_dir() / "figures" / "supp" / "S1_erp_topomaps.png"),
    str(out_dir() / "figures" / "supp" / "S2_tfr_alpha_topomaps.png"),
    str(out_dir() / "figures" / "supp" / "S3_tfr_beta_topomaps.png"),
    str(out_dir() / "figures" / "supp" / "S4_duration_joint.png"),
    str(out_dir() / "figures" / "supp" / "S5_latency_joint.png"),
    str(out_dir() / "figures" / "supp" / "S6_latency_timecourse_histogram.png"),
]


FIG_ROOT = config["io"]["out_dir"] + "/figures"
FIG_BUILD_ROOT = FIG_ROOT + "/build"
ERP_TOPO_TEMPLATE = str(Path(config["viz"]["erp_topomaps"]["template_svg"]))
TFR_TOPO_TEMPLATE = str(Path(config["viz"]["tfr_topomaps"]["template_svg"]))


rule fig_erp_timecourse:
    input:
        erp=ERP_ANALYSIS_OUT,
        cfg=lambda wildcards: config_inputs("viz")
    output:
        main=FIG_MAIN[1]
    params:
        config_path=str(CONFIG_FILE),
        build_tif=FIG_BUILD_ROOT + "/F_erp_timecourse.tif",
        pythonpath_env=pythonpath_shell_env()
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        python -m turntaking.cli.main viz-erp-timecourse --config "{params.config_path}"
        python -c 'from pathlib import Path; from PIL import Image; main=Path(r"{output.main}"); tif=Path(r"{params.build_tif}"); main.parent.mkdir(parents=True, exist_ok=True); Image.open(tif).save(main); tif.unlink(missing_ok=True); tif.with_suffix(".eps").unlink(missing_ok=True)'
        """


rule fig_behavior:
    input:
        table=TURN_TABLE_OUT,
        erp_offsets=expand(ERP_ROOT + "/{contrast}/offsets.csv", contrast=CONTRASTS),
        cfg=lambda wildcards: config_inputs("viz")
    output:
        main=FIG_MAIN[0]
    params:
        config_path=str(CONFIG_FILE),
        build_tif=FIG_BUILD_ROOT + "/F_behavior_histogram.tif",
        pythonpath_env=pythonpath_shell_env()
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        python -m turntaking.cli.main viz-behavior --config "{params.config_path}"
        python -c 'from pathlib import Path; from PIL import Image; png=Path(r"{output.main}"); tif=Path(r"{params.build_tif}"); png.parent.mkdir(parents=True, exist_ok=True); Image.open(tif).save(png); tif.unlink(missing_ok=True); tif.with_suffix(".eps").unlink(missing_ok=True)'
        """


rule supp_s1_erp_topomaps:
    input:
        erp=ERP_ANALYSIS_OUT,
        stats=ERP_CLUSTER_OUT,
        cfg=lambda wildcards: config_inputs("viz")
    output:
        png=FIG_SUPP[0]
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
        python -m turntaking.cli.main viz-erp-topos \
          --config "{params.config_path}" \
          --out "{output.png}"
        """


rule supp_s2_s3_tfr_topomaps:
    input:
        tfr=TFR_ANALYSIS_OUT,
        stats=TFR_CLUSTER_OUT,
        cfg=lambda wildcards: config_inputs("viz")
    output:
        alpha=FIG_SUPP[1],
        beta=FIG_SUPP[2]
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
        python -m turntaking.cli.main viz-tfr-topos \
          --config "{params.config_path}" \
          --out-alpha "{output.alpha}" \
          --out-beta "{output.beta}"
        """


rule supp_s4_s5_erp_joint:
    input:
        erp=ERP_ANALYSIS_OUT,
        cfg=lambda wildcards: config_inputs("viz")
    output:
        duration=FIG_SUPP[3],
        latency=FIG_SUPP[4]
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
        python -m turntaking.cli.main viz-erp-joint \
          --config "{params.config_path}" \
          --out-duration "{output.duration}" \
          --out-latency "{output.latency}"
        """


rule supp_s6_latency_timecourse_histogram:
    input:
        erp=ERP_ANALYSIS_OUT,
        mixed=MIXED_TABLE_OUT,
        cfg=lambda wildcards: config_inputs("viz")
    output:
        png=FIG_SUPP[5]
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
        python -m turntaking.cli.main viz-erp-latency-hist \
          --config "{params.config_path}" \
          --out "{output.png}"
        """


rule fig_decoding:
    input:
        decoding=DECODING_ANALYSIS_OUT,
        stats=DECODING_CLUSTER_OUT,
        cfg=lambda wildcards: config_inputs("viz")
    output:
        fig=FIG_MAIN[4]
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
        python -m turntaking.cli.main viz-decoding \
          --config "{params.config_path}" \
          --out "{output.fig}"
        """


rule fig_erp_topomap:
    input:
        template=ERP_TOPO_TEMPLATE,
        erp=ERP_ANALYSIS_OUT,
        stats=ERP_CLUSTER_OUT,
        cfg=lambda wildcards: config_inputs("viz"),
    output:
        png=FIG_MAIN[2]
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
        tmp_dir="$(mktemp -d /tmp/erp_topomap.XXXXXX)"
        tmp_svg="$tmp_dir/erp_topomap.svg"
        tmp_tif="$tmp_dir/erp_topomap.tif"
        tmp_parts="$tmp_dir/parts"
        python -m turntaking.cli.main viz-topomaps \
          --config "{params.config_path}" \
          --template "{input.template}" \
          --parts-dir "$tmp_parts" \
          --out-svg "$tmp_svg"
        python -m turntaking.cli.main viz-svg-to-tiff \
          --config "{params.config_path}" \
          --in-svg "$tmp_svg" \
          --out-tif "$tmp_tif" \
          --dpi 300 \
          --trim-border \
          --trim-pad-px 12
        python -c 'from pathlib import Path; from PIL import Image; out=Path(r"{output.png}"); out.parent.mkdir(parents=True, exist_ok=True); Image.open("'"$tmp_tif"'").save(out)'
        rm -rf "$tmp_dir"
        """


rule fig_tfr_topomap:
    input:
        template=TFR_TOPO_TEMPLATE,
        tfr=TFR_ANALYSIS_OUT,
        stats=TFR_CLUSTER_OUT,
        cfg=lambda wildcards: config_inputs("viz"),
    output:
        png=FIG_MAIN[3]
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
        tmp_dir="$(mktemp -d /tmp/tfr_topomap.XXXXXX)"
        tmp_svg="$tmp_dir/tfr_topomap.svg"
        tmp_tif="$tmp_dir/tfr_topomap.tif"
        tmp_parts="$tmp_dir/parts"
        python -m turntaking.cli.main viz-tfr-topomaps \
          --config "{params.config_path}" \
          --template "{input.template}" \
          --parts-dir "$tmp_parts" \
          --out-svg "$tmp_svg"
        python -m turntaking.cli.main viz-svg-to-tiff \
          --config "{params.config_path}" \
          --in-svg "$tmp_svg" \
          --out-tif "$tmp_tif" \
          --dpi 300 \
          --trim-border \
          --trim-pad-px 12
        python -c 'from pathlib import Path; from PIL import Image; out=Path(r"{output.png}"); out.parent.mkdir(parents=True, exist_ok=True); Image.open("'"$tmp_tif"'").save(out)'
        rm -rf "$tmp_dir"
        """


rule final_table1_lmm_results:
    input:
        csv=LMM_LRT_FDR_OUT
    output:
        png=TABLE_MAIN[0]
    params:
        config_path=str(CONFIG_FILE),
        pythonpath_env=pythonpath_shell_env()
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        python -m turntaking.cli.main viz-lmm-table \
          --config "{params.config_path}" \
          --summary-csv "{input.csv}" \
          --out "{output.png}"
        """


rule figures_main:
    input:
        rules.fig_behavior.output.main,
        rules.fig_erp_timecourse.output.main,
        rules.fig_erp_topomap.output.png,
        rules.fig_tfr_topomap.output.png,
        rules.fig_decoding.output.fig,
        rules.final_table1_lmm_results.output.png,
    output:
        touch(FIG_ROOT + "/main/_DONE")


rule figures_supp:
    input:
        rules.supp_s1_erp_topomaps.output.png,
        rules.supp_s2_s3_tfr_topomaps.output.alpha,
        rules.supp_s2_s3_tfr_topomaps.output.beta,
        rules.supp_s4_s5_erp_joint.output.duration,
        rules.supp_s4_s5_erp_joint.output.latency,
        rules.supp_s6_latency_timecourse_histogram.output.png,
    output:
        touch(FIG_ROOT + "/supp/_DONE")
