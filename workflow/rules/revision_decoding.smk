"""Source decoding with the deterministic convergence policy."""

rule release_source_reference_decoding:
    input:
        source_stage_outputs("epochs_and_freeze")
    output:
        source_stage_outputs("reference_decoding")
    shell:
        "TURNTAKING_SOURCE_SVM_CONVERGENCE=1 " + release_stage_command("sources", "reference_decoding", release_marker("sources", "reference_decoding"))


rule release_source_decoding:
    input:
        source_stage_outputs("reference_decoding")
    output:
        source_stage_outputs("decoding", preserve_existing=True)
    threads: 4
    shell:
        "TURNTAKING_SOURCE_SVM_CONVERGENCE=1 " + "TURNTAKING_PARTNER_ACT_WORKERS={threads} " + release_stage_command("sources", "decoding", release_marker("sources", "decoding"))
