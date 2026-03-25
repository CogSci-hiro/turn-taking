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
    str(out_dir() / "figures" / "supp" / "figS1_response_duration_hist.png"),
    str(out_dir() / "figures" / "supp" / "figS2_previous_speech_duration_hist.png"),
    str(out_dir() / "figures" / "supp" / "figS3_long_joint.png"),
    str(out_dir() / "figures" / "supp" / "figS3_short_joint.png"),
    str(out_dir() / "figures" / "supp" / "figS3_fast_joint.png"),
    str(out_dir() / "figures" / "supp" / "figS3_slow_joint.png"),
    str(out_dir() / "figures" / "supp" / "figS4_erp_timecourse_with_hist.png"),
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
        main=FIG_MAIN[1],
        s4=FIG_SUPP[6]
    params:
        config_path=str(CONFIG_FILE),
        build_tif=FIG_BUILD_ROOT + "/F_erp_timecourse.tif"
    shell:
        r"""
        python -m turntaking.cli.main viz-erp-timecourse --config "{params.config_path}"
        python -c 'from pathlib import Path; from PIL import Image; main=Path(r"{output.main}"); s4=Path(r"{output.s4}"); tif=Path(r"{params.build_tif}"); main.parent.mkdir(parents=True, exist_ok=True); s4.parent.mkdir(parents=True, exist_ok=True); Image.open(tif).save(main); Image.open(tif).save(s4); tif.unlink(missing_ok=True); tif.with_suffix(".eps").unlink(missing_ok=True)'
        """


rule fig_erp_topos:
    input:
        erp=ERP_ANALYSIS_OUT,
        stats=ERP_CLUSTER_OUT,
        cfg=lambda wildcards: config_inputs("viz")
    output:
        duration=FIG_ROOT + "/supp/F_erp_topo_duration.tif",
        latency=FIG_ROOT + "/supp/F_erp_topo_latency.tif",
    params:
        config_path=str(CONFIG_FILE)
    threads:
        heavy_threads()
    resources:
        mem_mb=heavy_mem_mb()
    shell:
        r"""
        set -euo pipefail
        python -m turntaking.cli.main viz-erp-topo --config "{params.config_path}"
        """


rule fig_behavior:
    input:
        table=TURN_TABLE_OUT,
        erp_offsets=expand(ERP_ROOT + "/{contrast}/offsets.csv", contrast=CONTRASTS),
        cfg=lambda wildcards: config_inputs("viz")
    output:
        main=FIG_MAIN[0],
        s1=FIG_ROOT + "/supp/S1_response_duration_hist.tif",
        s2=FIG_ROOT + "/supp/S2_previous_speech_duration_hist.tif",
        s3_long=FIG_ROOT + "/supp/S3_long_joint.tif",
        s3_short=FIG_ROOT + "/supp/S3_short_joint.tif",
        s3_fast=FIG_ROOT + "/supp/S3_fast_joint.tif",
        s3_slow=FIG_ROOT + "/supp/S3_slow_joint.tif",
    params:
        config_path=str(CONFIG_FILE),
        build_tif=FIG_BUILD_ROOT + "/F_behavior_histogram.tif"
    shell:
        r"""
        python -m turntaking.cli.main viz-behavior --config "{params.config_path}"
        python -c 'from pathlib import Path; from PIL import Image; png=Path(r"{output.main}"); tif=Path(r"{params.build_tif}"); png.parent.mkdir(parents=True, exist_ok=True); Image.open(tif).save(png); tif.unlink(missing_ok=True); tif.with_suffix(".eps").unlink(missing_ok=True)'
        """


rule fig_decoding:
    input:
        decoding=DECODING_ANALYSIS_OUT,
        stats=DECODING_CLUSTER_OUT,
        cfg=lambda wildcards: config_inputs("viz")
    output:
        fig=FIG_MAIN[4]
    params:
        config_path=str(CONFIG_FILE)
    threads:
        heavy_threads()
    resources:
        mem_mb=heavy_mem_mb()
    shell:
        r"""
        set -euo pipefail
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
        config_path=str(CONFIG_FILE)
    threads:
        heavy_threads()
    resources:
        mem_mb=heavy_mem_mb()
    shell:
        r"""
        set -euo pipefail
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
          --dpi 300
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
        config_path=str(CONFIG_FILE)
    threads:
        heavy_threads()
    resources:
        mem_mb=heavy_mem_mb()
    shell:
        r"""
        set -euo pipefail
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
          --dpi 300
        python -c 'from pathlib import Path; from PIL import Image; out=Path(r"{output.png}"); out.parent.mkdir(parents=True, exist_ok=True); Image.open("'"$tmp_tif"'").save(out)'
        rm -rf "$tmp_dir"
        """


rule final_table1_lmm_results:
    input:
        csv=LMM_TABLE_OUT
    output:
        png=TABLE_MAIN[0]
    params:
        config_path=str(CONFIG_FILE)
    shell:
        r"""
        set -euo pipefail
        python -m turntaking.cli.main viz-lmm-table \
          --config "{params.config_path}" \
          --summary-csv "{input.csv}" \
          --out "{output.png}"
        """


rule final_figS1_response_duration_hist:
    input:
        tif=rules.fig_behavior.output.s1
    output:
        png=FIG_SUPP[0]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
        """


rule final_figS2_previous_speech_duration_hist:
    input:
        tif=rules.fig_behavior.output.s2
    output:
        png=FIG_SUPP[1]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
        """


rule final_figS3_long_joint:
    input:
        tif=rules.fig_behavior.output.s3_long
    output:
        png=FIG_SUPP[2]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
        """


rule final_figS3_short_joint:
    input:
        tif=rules.fig_behavior.output.s3_short
    output:
        png=FIG_SUPP[3]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
        """


rule final_figS3_fast_joint:
    input:
        tif=rules.fig_behavior.output.s3_fast
    output:
        png=FIG_SUPP[4]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
        """


rule final_figS3_slow_joint:
    input:
        tif=rules.fig_behavior.output.s3_slow
    output:
        png=FIG_SUPP[5]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
        """


rule final_figS4_erp_timecourse_with_hist:
    input:
        png=rules.fig_erp_timecourse.output.s4
    output:
        png=FIG_SUPP[6]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; import shutil; src=Path(r"{input.png}"); dst=Path(r"{output.png}"); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, dst)'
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
        rules.final_figS1_response_duration_hist.output.png,
        rules.final_figS2_previous_speech_duration_hist.output.png,
        rules.final_figS3_long_joint.output.png,
        rules.final_figS3_short_joint.output.png,
        rules.final_figS3_fast_joint.output.png,
        rules.final_figS3_slow_joint.output.png,
        rules.fig_erp_timecourse.output.s4,
    output:
        touch(FIG_ROOT + "/supp/_DONE")
