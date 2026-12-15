"""Final cohort epochs, metadata, and Step-1 freeze."""


rule release_source_epochs:
    input:
        source_stage_outputs("main_trf")
    output:
        # A completed cohort freeze is reusable if epoch assembly needs a retry.
        [
            update(path) if path.endswith("/frozen_inputs/trf_identity_validation.tsv") else path
            for path in source_stage_outputs("epochs")
        ]
    shell:
        release_stage_command("sources", "epochs", release_marker("sources", "epochs"))


rule release_source_decoder_inputs:
    input:
        source_stage_outputs("epochs")
    output:
        source_stage_outputs("decoder_inputs")
    shell:
        release_stage_command("sources", "decoder_inputs", release_marker("sources", "decoder_inputs"))


rule release_source_step1:
    input:
        source_stage_outputs("epochs"),
        source_stage_outputs("decoder_inputs")
    output:
        source_stage_outputs("step1")
    shell:
        release_stage_command("sources", "step1", release_marker("sources", "step1"))


rule release_source_epochs_and_freeze:
    input:
        source_stage_outputs("step1")
    output:
        source_stage_outputs("epochs_and_freeze")
    shell:
        release_stage_command("sources", "epochs_and_freeze", release_marker("sources", "epochs_and_freeze"))
