# =============================================================================
#                           Preprocessing rules
# =============================================================================

from pathlib import Path

from snakemake.exceptions import WorkflowError


def preprocessing_cfg() -> dict:
    return dict(config.get("preprocessing", {}))


def preprocessing_paths_cfg() -> dict:
    return dict(config.get("paths", {}))


def preprocessing_entrypoint() -> str:
    return cli_entrypoint()


def _required_path(key: str) -> Path:
    value = preprocessing_paths_cfg().get(key)
    if value is None:
        raise WorkflowError(f"Missing required preprocessing path config: paths.{key}")
    return Path(str(value))


def _required_existing_dir(key: str) -> Path:
    path = _required_path(key)
    if not path.exists():
        raise WorkflowError(
            f"Required preprocessing input path does not exist: paths.{key}={path}"
        )
    return path


def eeg_root() -> Path:
    return configured_epoch_dir().parent


def metadata_root() -> Path:
    return beh_dir()


def epochs_root() -> Path:
    return configured_epoch_dir()


def downsampled_path(subject: str, task: str, run: str) -> str:
    return str(eeg_root() / "downsampled" / f"{subject}_task-{task}_run-{run}_raw_ds.fif")


def reref_path(subject: str, task: str, run: str) -> str:
    return str(eeg_root() / "reref" / f"{subject}_task-{task}_run-{run}_raw_reref.fif")


def ica_applied_path(subject: str, task: str, run: str) -> str:
    return str(eeg_root() / "ica_applied" / f"{subject}_task-{task}_run-{run}_raw_ica.fif")


def interpolated_path(subject: str, task: str, run: str) -> str:
    return str(eeg_root() / "interpolated" / f"{subject}_task-{task}_run-{run}_raw_interp.fif")


def filtered_path(subject: str, task: str, run: str) -> str:
    return str(eeg_root() / "filtered" / f"{subject}_task-{task}_run-{run}_raw_filt.fif")


def metadata_tsv_path(subject: str, task: str, run: str) -> str:
    return str(metadata_root() / f"{subject}_task-{task}_run-{run}_metadata.tsv")


def metadata_events_path(subject: str, task: str, run: str) -> str:
    return str(metadata_root() / f"{subject}_task-{task}_run-{run}_events.npy")


def behavior_metadata_tsv_path(subject: str, task: str, run: str) -> str:
    return str(metadata_root() / f"{subject}_task-{task}_run-{run}_behavior_metadata.tsv")


def behavior_metadata_events_path(subject: str, task: str, run: str) -> str:
    return str(metadata_root() / f"{subject}_task-{task}_run-{run}_behavior_events.npy")


def epochs_path(subject: str, task: str, run: str) -> str:
    return str(epochs_root() / f"{subject}_task-{task}_run-{run}_epochs-epo.fif")


def bids_eeg_edf_path(subject: str, task: str, run: str) -> str:
    root = _required_path("bids_root")
    return str(root / subject / "eeg" / f"{subject}_task-{task}_run-{run}_eeg.edf")


def bids_channels_tsv_path(subject: str, task: str, run: str) -> str:
    root = _required_path("bids_root")
    return str(root / subject / "eeg" / f"{subject}_task-{task}_run-{run}_channels.tsv")


def precomputed_ica_path(subject: str, task: str) -> str:
    root = _required_path("precomputed_ica_dir")
    return str(root / f"{subject}_task-{task}-ica.fif")


def ipu_csv_path(subject: str, run: str) -> str:
    root = _required_path("annotation_root")
    return str(root / f"{subject}_run-{run}_ipu.csv")


def preprocessing_value(*keys: str, default=None):
    current = preprocessing_cfg()
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def metadata_ipu_pattern() -> str:
    return str(preprocessing_value("metadata", "ipu_pattern", default=r"sub-(\d{3}).*run-(\d+)"))


def _dataset_subjects_cfg() -> dict:
    return dict(config.get("dataset", {}).get("subjects", {}))


def _dataset_subject_subset_key() -> str:
    return "include"


def preprocessing_subjects() -> list[str]:
    subjects_cfg = _dataset_subjects_cfg()
    mode = str(subjects_cfg.get("mode", "from_epochs"))
    subject_subset = [str(s) for s in subjects_cfg.get(_dataset_subject_subset_key(), [])]
    exclude = {str(s) for s in subjects_cfg.get("exclude", [])}

    if mode == "explicit":
        subjects = subject_subset
    else:
        bids_root = _required_path("bids_root")
        subjects = sorted(p.name for p in bids_root.glob("sub-*") if p.is_dir())
        if subject_subset:
            subject_subset_set = set(subject_subset)
            subjects = [s for s in subjects if s in subject_subset_set]

    return [s for s in subjects if s not in exclude]


def preprocessing_tasks() -> list[str]:
    return [str(task) for task in config.get("dataset", {}).get("tasks", [])]


def preprocessing_runs() -> list[str]:
    return [str(run) for run in config.get("dataset", {}).get("runs", [])]


def preprocessing_invalid_pairs() -> set[tuple[str, str]]:
    pairs = config.get("dataset", {}).get("invalid_subject_run", [])
    return {(str(subject), str(run)) for subject, run in pairs}


def _keep_preprocessing_combo(subject: str, task: str, run: str) -> bool:
    if (subject, run) in preprocessing_invalid_pairs():
        return False

    eeg_edf = Path(bids_eeg_edf_path(subject, task, run))
    channels_tsv = Path(bids_channels_tsv_path(subject, task, run))
    ica_fif = Path(precomputed_ica_path(subject, task))
    ipu_csv = Path(ipu_csv_path(subject, run))
    return eeg_edf.exists() and channels_tsv.exists() and ica_fif.exists() and ipu_csv.exists()


def preprocessing_targets(output_path) -> list[str]:
    _required_existing_dir("bids_root")
    _required_existing_dir("annotation_root")
    _required_existing_dir("precomputed_ica_dir")

    targets: list[str] = []

    for subject in preprocessing_subjects():
        for task in preprocessing_tasks():
            for run in preprocessing_runs():
                if _keep_preprocessing_combo(subject, task, run):
                    targets.append(output_path(subject, task, run))

    if len(targets) == 0:
        raise WorkflowError(
            "No preprocessing targets resolved from dataset config and BIDS inputs. "
            "Check paths.bids_root, dataset.subjects, dataset.tasks, dataset.runs, "
            "dataset.invalid_subject_run, precomputed ICA files, and IPU annotations."
        )

    return targets


def preprocessed_epoch_targets() -> list[str]:
    return preprocessing_targets(epochs_path)


rule downsample:
    input:
        eeg_edf=bids_eeg_edf_path("{subject}", "{task}", "{run}"),
        channels_tsv=bids_channels_tsv_path("{subject}", "{task}", "{run}"),
        cfg=lambda wildcards: config_inputs("paths", "preproc")
    output:
        out_fif=downsampled_path("{subject}", "{task}", "{run}")
    params:
        config_path=str(CONFIG_FILE),
        target_sfreq=float(preprocessing_value("eeg", "target_sfreq_hz", default=512.0)),
        pythonpath_env=pythonpath_shell_env(),
        entrypoint=preprocessing_entrypoint()
    threads: 1
    resources:
        mem_mb=2_000
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        {params.entrypoint} preprocess --config "{params.config_path}" downsample \
          --in-edf "{input.eeg_edf}" \
          --channels "{input.channels_tsv}" \
          --target-sfreq "{params.target_sfreq}" \
          --out "{output.out_fif}"
        """


rule reref:
    input:
        raw_ds=downsampled_path("{subject}", "{task}", "{run}"),
        channels=bids_channels_tsv_path("{subject}", "{task}", "{run}"),
        cfg=lambda wildcards: config_inputs("preproc")
    output:
        raw_reref=reref_path("{subject}", "{task}", "{run}")
    params:
        config_path=str(CONFIG_FILE),
        reference=str(preprocessing_value("reref", "reference", default="average")),
        montage_name=str(preprocessing_value("reref", "montage_name", default="biosemi64")),
        on_missing=str(preprocessing_value("reref", "on_missing", default="warn")),
        pythonpath_env=pythonpath_shell_env(),
        entrypoint=preprocessing_entrypoint()
    threads: 1
    resources:
        mem_mb=1_000
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        {params.entrypoint} preprocess --config "{params.config_path}" reref \
          --in-fif "{input.raw_ds}" \
          --channels "{input.channels}" \
          --reference "{params.reference}" \
          --montage-name "{params.montage_name}" \
          --on-missing "{params.on_missing}" \
          --out "{output.raw_reref}"
        """


rule ica_apply:
    input:
        raw_reref=reref_path("{subject}", "{task}", "{run}"),
        ica=precomputed_ica_path("{subject}", "{task}"),
        cfg=lambda wildcards: config_inputs("paths")
    output:
        raw_ica=ica_applied_path("{subject}", "{task}", "{run}")
    params:
        config_path=str(CONFIG_FILE),
        pythonpath_env=pythonpath_shell_env(),
        entrypoint=preprocessing_entrypoint()
    threads: 1
    resources:
        mem_mb=1_000
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        {params.entrypoint} preprocess --config "{params.config_path}" ica-apply \
          --in-fif "{input.raw_reref}" \
          --ica "{input.ica}" \
          --out "{output.raw_ica}"
        """


rule interpolate:
    input:
        raw_ica=ica_applied_path("{subject}", "{task}", "{run}"),
        channels=bids_channels_tsv_path("{subject}", "{task}", "{run}"),
        cfg=lambda wildcards: config_inputs("preproc")
    output:
        raw_interp=interpolated_path("{subject}", "{task}", "{run}")
    params:
        config_path=str(CONFIG_FILE),
        method=str(preprocessing_value("interpolation", "method", default="spline")),
        pythonpath_env=pythonpath_shell_env(),
        entrypoint=preprocessing_entrypoint()
    threads: 1
    resources:
        mem_mb=1_000
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        {params.entrypoint} preprocess --config "{params.config_path}" interpolate \
          --in-fif "{input.raw_ica}" \
          --channels "{input.channels}" \
          --method "{params.method}" \
          --out "{output.raw_interp}"
        """


rule filter_raw:
    input:
        raw_interp=interpolated_path("{subject}", "{task}", "{run}"),
        cfg=lambda wildcards: config_inputs("preproc")
    output:
        raw_filt=filtered_path("{subject}", "{task}", "{run}")
    params:
        config_path=str(CONFIG_FILE),
        l_freq=float(preprocessing_value("filter", "l_freq_hz", default=1.0)),
        h_freq=float(preprocessing_value("filter", "h_freq_hz", default=40.0)),
        pythonpath_env=pythonpath_shell_env(),
        entrypoint=preprocessing_entrypoint()
    threads: 1
    resources:
        mem_mb=2_000
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        {params.entrypoint} preprocess --config "{params.config_path}" filter \
          --in-fif "{input.raw_interp}" \
          --l-freq "{params.l_freq}" \
          --h-freq "{params.h_freq}" \
          --out "{output.raw_filt}"
        """


rule metadata:
    input:
        ipu=ipu_csv_path("{subject}", "{run}"),
        raw=filtered_path("{subject}", "{task}", "{run}"),
        cfg=lambda wildcards: config_inputs("paths", "preproc")
    output:
        tsv=metadata_tsv_path("{subject}", "{task}", "{run}"),
        events=metadata_events_path("{subject}", "{task}", "{run}")
    params:
        config_path=str(CONFIG_FILE),
        time_lock=str(preprocessing_value("metadata", "time_lock", default="onset")),
        anchor=str(preprocessing_value("metadata", "anchor", default="self")),
        margin=float(preprocessing_value("metadata", "margin_s", default=1.0)),
        ipu_pattern=lambda wildcards: metadata_ipu_pattern(),
        event_id=int(preprocessing_value("metadata", "event_id", default=1)),
        pythonpath_env=pythonpath_shell_env(),
        entrypoint=preprocessing_entrypoint()
    threads: 1
    resources:
        mem_mb=1_000
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        {params.entrypoint} preprocess --config "{params.config_path}" metadata \
          --ipu "{input.ipu}" \
          --raw "{input.raw}" \
          --time-lock "{params.time_lock}" \
          --anchor "{params.anchor}" \
          --margin "{params.margin}" \
          --ipu-pattern "{params.ipu_pattern}" \
          --event-id "{params.event_id}" \
          --out-tsv "{output.tsv}" \
          --out-events "{output.events}"
        """


rule metadata_behavior:
    input:
        ipu=ipu_csv_path("{subject}", "{run}"),
        raw=filtered_path("{subject}", "{task}", "{run}"),
        cfg=lambda wildcards: config_inputs("paths", "preproc")
    output:
        tsv=behavior_metadata_tsv_path("{subject}", "{task}", "{run}"),
        events=behavior_metadata_events_path("{subject}", "{task}", "{run}")
    params:
        config_path=str(CONFIG_FILE),
        time_lock=str(preprocessing_value("metadata", "time_lock", default="onset")),
        anchor=str(preprocessing_value("metadata", "anchor", default="self")),
        margin=4.0,
        ipu_pattern=lambda wildcards: metadata_ipu_pattern(),
        event_id=int(preprocessing_value("metadata", "event_id", default=1)),
        pythonpath_env=pythonpath_shell_env(),
        entrypoint=preprocessing_entrypoint()
    threads: 1
    resources:
        mem_mb=1_000
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        {params.entrypoint} preprocess --config "{params.config_path}" metadata \
          --ipu "{input.ipu}" \
          --raw "{input.raw}" \
          --time-lock "{params.time_lock}" \
          --anchor "{params.anchor}" \
          --margin "{params.margin}" \
          --ipu-pattern "{params.ipu_pattern}" \
          --event-id "{params.event_id}" \
          --out-tsv "{output.tsv}" \
          --out-events "{output.events}"
        """


rule epoch:
    input:
        raw=filtered_path("{subject}", "{task}", "{run}"),
        metadata=metadata_tsv_path("{subject}", "{task}", "{run}"),
        events=metadata_events_path("{subject}", "{task}", "{run}"),
        cfg=lambda wildcards: config_inputs("preproc")
    output:
        epochs=epochs_path("{subject}", "{task}", "{run}")
    params:
        config_path=str(CONFIG_FILE),
        tmin=float(preprocessing_value("epoching", "tmin_s", default=-2.2)),
        tmax=float(preprocessing_value("epoching", "tmax_s", default=0.5)),
        detrend=preprocessing_value("epoching", "detrend", default=1),
        baseline_start=preprocessing_value("epoching", "baseline_start_s", default=-2.0),
        baseline_end=preprocessing_value("epoching", "baseline_end_s", default=0.0),
        baseline_flag="--no-baseline",
        reject_by_annotation=bool(preprocessing_value("epoching", "reject_by_annotation", default=False)),
        reject_flag="--reject-by-annotation" if bool(preprocessing_value("epoching", "reject_by_annotation", default=False)) else "--no-reject-by-annotation",
        pythonpath_env=pythonpath_shell_env(),
        entrypoint=preprocessing_entrypoint()
    threads: 1
    resources:
        mem_mb=2_000
    shell:
        r"""
        set -euo pipefail
        {params.pythonpath_env}
        {params.entrypoint} preprocess --config "{params.config_path}" epoch \
          --raw "{input.raw}" \
          --events "{input.events}" \
          --metadata "{input.metadata}" \
          --tmin "{params.tmin}" \
          --tmax "{params.tmax}" \
          --detrend "{params.detrend}" \
          {params.baseline_flag} \
          --baseline-start "{params.baseline_start}" \
          --baseline-end "{params.baseline_end}" \
          {params.reject_flag} \
          --out "{output.epochs}"
        """
