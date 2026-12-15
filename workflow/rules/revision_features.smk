"""Revision feature producers and cache validators."""


rule release_source_features:
    input:
        source_stage_outputs("preprocessing"),
        source_stage_outputs("eeg_preprocessing")
    output:
        # Scoring checkpoints are bound to this specification's exact hash.
        [
            update(path) if path.endswith("/frozen_specification.json") else path
            for path in source_stage_outputs("features")
        ]
    shell:
        release_stage_command("sources", "features", release_marker("sources", "features"))
