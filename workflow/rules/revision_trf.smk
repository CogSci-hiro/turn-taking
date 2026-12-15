"""Main and nested TRF release stages."""


rule release_source_main_trf:
    input:
        source_stage_outputs("features")
    output:
        source_stage_outputs("main_trf")
    shell:
        release_stage_command("sources", "main_trf", release_marker("sources", "main_trf"))
