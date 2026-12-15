"""Primary and final robustness statistics."""


rule release_source_full_lmm:
    input:
        source_stage_outputs("epochs_and_freeze")
    output:
        source_stage_outputs("full_lmm")
    shell:
        release_stage_command("sources", "full_lmm", release_marker("sources", "full_lmm"))


rule release_source_primary_statistics:
    input:
        source_stage_outputs("full_lmm")
    output:
        source_stage_outputs("primary_statistics")
    shell:
        release_stage_command("sources", "primary_statistics", release_marker("sources", "primary_statistics"))


rule release_source_speech_act_followup:
    input:
        source_stage_outputs("primary_statistics")
    output:
        source_stage_outputs("speech_act_followup")
    shell:
        release_stage_command("sources", "speech_act_followup", release_marker("sources", "speech_act_followup"))


rule release_source_statistics:
    input:
        source_stage_outputs("primary_statistics"),
        source_stage_outputs("speech_act_followup"),
    output:
        source_stage_outputs("statistics", preserve_existing=True)
    shell:
        release_stage_command("sources", "statistics", release_marker("sources", "statistics"))


# Reviewer 1, Comment 2: additional time-specific conversational-state
# sensitivity. This target is additive and is not part of the frozen v1 default.
R1C2_CONFIG = str(REPO_ROOT / "configs" / "revision" / "r1c2_conversational_state_sensitivity_v1.yaml")
R1C2_ROOT = str(REPO_ROOT / "results" / "revision" / "r1c2_conversational_state_sensitivity" / "v1")


rule r1c2_conversational_state_freeze:
    input:
        R1C2_CONFIG
    output:
        R1C2_ROOT + "/protocol_freeze_before_eeg.json"
    shell:
        'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="{SRC_DIR}" python "{REPO_ROOT}/scripts/stream_d/run_r1c2_conversational_state_sensitivity.py" prepare --config "{input}"'


rule r1c2_conversational_state_sensitivity:
    input:
        R1C2_ROOT + "/protocol_freeze_before_eeg.json"
    output:
        R1C2_ROOT + "/verification.json"
    shell:
        'PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="{SRC_DIR}" python "{REPO_ROOT}/scripts/stream_d/run_r1c2_conversational_state_sensitivity.py" run --config "{R1C2_CONFIG}"'
