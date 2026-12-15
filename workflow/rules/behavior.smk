TURN_TABLE_OUT = str(out_dir() / "beh" / "turn_table.csv")
BEHAVIOR_METADATA_GLOB = "*_behavior_metadata.tsv"


def behavior_metadata_targets() -> list[str]:
    targets: list[str] = []

    for subject in preprocessing_subjects():
        for task in preprocessing_tasks():
            for run in preprocessing_runs():
                if _keep_preprocessing_combo(subject, task, run):
                    targets.append(behavior_metadata_tsv_path(subject, task, run))

    if len(targets) == 0:
        raise WorkflowError(
            "No behavior metadata targets resolved from the preprocessing pipeline."
        )

    return targets

rule beh_turn_table:
    input:
        tsvs=lambda wildcards: behavior_metadata_targets()
    output:
        csv=TURN_TABLE_OUT
    params:
        config_path=str(CONFIG_FILE),
        pythonpath_env=pythonpath_shell_env()
    threads:
        light_threads()
    resources:
        mem_mb=light_mem_mb()
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        python -m turntaking.cli.main beh-turn-table \
          --config "{params.config_path}" \
          --glob-pattern "{BEHAVIOR_METADATA_GLOB}"
        """
