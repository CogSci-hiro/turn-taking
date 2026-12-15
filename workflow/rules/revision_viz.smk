"""Manuscript figures and the separate predictive-detail target."""

rule release_source_figures:
    input:
        source_stage_outputs("primary_statistics"),
        source_stage_outputs("speech_act_followup"),
        source_stage_outputs("statistics"),
        source_stage_outputs("reference_decoding"),
        source_stage_outputs("decoding"),
    output:
        source_stage_outputs("figures", preserve_existing=True)
    shell:
        release_stage_command("sources", "figures", release_marker("sources", "figures"))


rule additional_figures_v1:
    input:
        source_stage_outputs("statistics")
    output:
        source_stage_outputs("additional_figures")
    shell:
        release_stage_command("sources", "additional_figures", release_marker("sources", "additional_figures"))


rule release_source_complete:
    input:
        [path for stage in RELEASE_PRODUCT_MAP if stage != "release" for path in source_stage_outputs(stage)]
    output:
        source_stage_outputs("release")
    shell:
        release_stage_command("sources", "release", release_marker("sources", "release"))


rule all_v1_from_sources:
    input:
        source_stage_outputs("release"),
        [path for stage in RELEASE_PRODUCT_MAP if stage != "release" for path in source_stage_files(stage)]


rule all_v1_science:
    input:
        [path for stage in RELEASE_PRODUCT_MAP if stage not in {"acquisition", "release"}
         for path in source_stage_outputs(stage)]


rule all_v1:
    input:
        rules.all_v1_from_sources.input
