# workflow/rules/viz.smk

def heavy_threads() -> int:
    return int(config.get("execution", {}).get("threads_heavy", 10))


def heavy_mem_mb() -> int:
    return int(config.get("execution", {}).get("mem_mb_heavy", 10_000))


FIG_MAIN = [
    str(out_dir() / "figures" / "main" / "fig1_behavior.png"),
    str(out_dir() / "figures" / "main" / "fig2_erp_timecourse.png"),
    str(out_dir() / "figures" / "main" / "fig3_erp_topomaps.png"),
    str(out_dir() / "figures" / "main" / "fig4_tfr_topomaps.png"),
    str(out_dir() / "figures" / "main" / "fig5_decoding.png"),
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


rule fig_erp_timecourse:
    input:
        erp=ERP_ANALYSIS_OUT,
        config=CONFIG_PATH
    output:
        fig=FIG_ROOT + "/main/F_erp_timecourse.tif"
    shell:
        r"""
        python -m turntaking.cli.main viz-erp-timecourse --config "{input.config}"
        """


rule fig_erp_topos:
    input:
        erp=ERP_ANALYSIS_OUT,
        stats=ERP_CLUSTER_OUT,
        config=CONFIG_PATH
    output:
        duration=FIG_ROOT + "/supp/F_erp_topo_duration.tif",
        latency=FIG_ROOT + "/supp/F_erp_topo_latency.tif",
    threads:
        heavy_threads()
    resources:
        mem_mb=heavy_mem_mb()
    shell:
        r"""
        set -euo pipefail
        python -m turntaking.cli.main viz-erp-topo --config "{input.config}"
        """


rule fig_behavior:
    input:
        config=CONFIG_PATH,
        table=TURN_TABLE_OUT,
        erp_offsets=expand(ERP_ROOT + "/{contrast}/offsets.csv", contrast=CONTRASTS),
    output:
        main=FIG_ROOT + "/main/F_behavior.tif",
        s1=FIG_ROOT + "/supp/S1_response_duration_hist.tif",
        s2=FIG_ROOT + "/supp/S2_previous_speech_duration_hist.tif",
        s3_long=FIG_ROOT + "/supp/S3_long_joint.tif",
        s3_short=FIG_ROOT + "/supp/S3_short_joint.tif",
        s3_fast=FIG_ROOT + "/supp/S3_fast_joint.tif",
        s3_slow=FIG_ROOT + "/supp/S3_slow_joint.tif",
    shell:
        r"""
        python -m turntaking.cli.main viz-behavior --config "{input.config}"
        """


rule fig_decoding:
    input:
        config=CONFIG_PATH,
        decoding=DECODING_ANALYSIS_OUT,
        stats=DECODING_CLUSTER_OUT,
    output:
        fig=FIG_ROOT + "/main/F_decoding.tif"
    threads:
        heavy_threads()
    resources:
        mem_mb=heavy_mem_mb()
    shell:
        r"""
        set -euo pipefail
        python -m turntaking.cli.main viz-decoding \
          --config "{input.config}" \
          --out "{output.fig}"
        """


rule fig_erp_topomap_svg:
    input:
        template="workflow/templates/ERP-timeline.svg",
        erp=ERP_ANALYSIS_OUT,
        stats=ERP_CLUSTER_OUT,
        config=CONFIG_PATH,
    output:
        svg=FIG_ROOT + "/main/F_erp_topomap.svg",
    params:
        parts_dir=FIG_ROOT + "/main/parts_erp_topomap"
    threads:
        heavy_threads()
    resources:
        mem_mb=heavy_mem_mb()
    shell:
        r"""
        set -euo pipefail
        python -m turntaking.cli.main viz-topomaps \
          --config "{input.config}" \
          --template "{input.template}" \
          --parts-dir "{params.parts_dir}" \
          --out-svg "{output.svg}"
        """


rule fig_erp_topomap_tif:
    input:
        svg=FIG_ROOT + "/main/F_erp_topomap.svg",
        config=CONFIG_PATH,
    output:
        tif=FIG_ROOT + "/main/F_erp_topomap.tif",
    shell:
        r"""
        set -euo pipefail

        if [ -d /opt/homebrew/lib ]; then
          export DYLD_LIBRARY_PATH="/opt/homebrew/lib:${{DYLD_LIBRARY_PATH:-}}"
        fi
        if [ -d /usr/local/lib ]; then
          export DYLD_LIBRARY_PATH="/usr/local/lib:${{DYLD_LIBRARY_PATH:-}}"
        fi

        python -m turntaking.cli.main viz-svg-to-tiff \
          --config "{input.config}" \
          --in-svg "{input.svg}" \
          --out-tif "{output.tif}" \
          --dpi 300
        """


rule fig_tfr_topomap_svg:
    input:
        template="workflow/templates/TF-timeline.svg",
        tfr=TFR_ANALYSIS_OUT,
        stats=TFR_CLUSTER_OUT,
        config=CONFIG_PATH,
    output:
        svg=FIG_ROOT + "/main/F_tfr_topomap.svg",
    params:
        parts_dir=FIG_ROOT + "/main/parts_tfr_topomap"
    threads:
        heavy_threads()
    resources:
        mem_mb=heavy_mem_mb()
    shell:
        r"""
        set -euo pipefail
        python -m turntaking.cli.main viz-tfr-topomaps \
          --config "{input.config}" \
          --template "{input.template}" \
          --parts-dir "{params.parts_dir}" \
          --out-svg "{output.svg}"
        """


rule fig_tfr_topomap_tif:
    input:
        svg=FIG_ROOT + "/main/F_tfr_topomap.svg",
        config=CONFIG_PATH,
    output:
        tif=FIG_ROOT + "/main/F_tfr_topomap.tif",
    shell:
        r"""
        set -euo pipefail

        if [ -d /opt/homebrew/lib ]; then
          export DYLD_LIBRARY_PATH="/opt/homebrew/lib:${{DYLD_LIBRARY_PATH:-}}"
        fi
        if [ -d /usr/local/lib ]; then
          export DYLD_LIBRARY_PATH="/usr/local/lib:${{DYLD_LIBRARY_PATH:-}}"
        fi

        python -m turntaking.cli.main viz-svg-to-tiff \
          --config "{input.config}" \
          --in-svg "{input.svg}" \
          --out-tif "{output.tif}" \
          --dpi 300
        """


rule final_fig1_behavior:
    input:
        tif=rules.fig_behavior.output.main
    output:
        png=FIG_MAIN[0]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
        """


rule final_fig2_erp_timecourse:
    input:
        tif=rules.fig_erp_timecourse.output.fig
    output:
        png=FIG_MAIN[1]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
        """


rule final_fig3_erp_topomaps:
    input:
        tif=rules.fig_erp_topomap_tif.output.tif
    output:
        png=FIG_MAIN[2]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
        """


rule final_fig4_tfr_topomaps:
    input:
        tif=rules.fig_tfr_topomap_tif.output.tif
    output:
        png=FIG_MAIN[3]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
        """


rule final_fig5_decoding:
    input:
        tif=rules.fig_decoding.output.fig
    output:
        png=FIG_MAIN[4]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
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
        tif=rules.fig_erp_timecourse.output.fig
    output:
        png=FIG_SUPP[6]
    shell:
        r"""
        set -euo pipefail
        python -c 'from pathlib import Path; from PIL import Image; Path(r"{output.png}").parent.mkdir(parents=True, exist_ok=True); Image.open(r"{input.tif}").save(r"{output.png}")'
        """


rule figures_main:
    input:
        rules.final_fig1_behavior.output.png,
        rules.final_fig2_erp_timecourse.output.png,
        rules.final_fig3_erp_topomaps.output.png,
        rules.final_fig4_tfr_topomaps.output.png,
        rules.final_fig5_decoding.output.png,
    output:
        FIG_MAIN


rule figures_supp:
    input:
        rules.final_figS1_response_duration_hist.output.png,
        rules.final_figS2_previous_speech_duration_hist.output.png,
        rules.final_figS3_long_joint.output.png,
        rules.final_figS3_short_joint.output.png,
        rules.final_figS3_fast_joint.output.png,
        rules.final_figS3_slow_joint.output.png,
        rules.final_figS4_erp_timecourse_with_hist.output.png,
    output:
        FIG_SUPP
