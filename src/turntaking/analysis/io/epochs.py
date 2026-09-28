import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mne


@dataclass(frozen=True)
class EpochFileInfo:
    subject: str
    run: int


_EPOCHS_RE = re.compile(
    r".*[/\\](?P<subject>sub-\d+)_.*_run-(?P<run>\d+)_epochs-epo\.fif$"
)


def parse_epochs_filepath(path: Path) -> EpochFileInfo:
    """Parse subject/run from an epochs filepath."""
    match = _EPOCHS_RE.match(str(path))
    if match is None:
        raise ValueError(f"Could not parse subject/run from epochs path: {path}")
    subject = match.group("subject")
    run = int(match.group("run"))
    return EpochFileInfo(subject=subject, run=run)


def resolve_epoch_baseline_from_raw_config(
    raw_cfg: dict[str, Any],
    *,
    flag_key: str,
) -> tuple[float, float] | None:
    """
    Resolve a deferred epoch baseline from raw preprocessing config.

    Parameters
    ----------
    raw_cfg
        Raw YAML config mapping.
    flag_key
        Config key under ``preprocessing.epoching`` controlling whether the
        deferred baseline should be applied, e.g. ``baseline_erp`` or
        ``baseline_decoding``.
    """
    preprocessing = raw_cfg.get("preprocessing", {})
    if not isinstance(preprocessing, dict):
        return None
    epoching = preprocessing.get("epoching", {})
    if not isinstance(epoching, dict):
        return None

    enabled = epoching.get(flag_key)
    if enabled is None:
        legacy_enabled = epoching.get("baseline")
        enabled = bool(legacy_enabled) if legacy_enabled is not None else False

    if not bool(enabled):
        return None

    start = epoching.get("baseline_start_s")
    end = epoching.get("baseline_end_s")
    if start is None or end is None:
        raise KeyError(
            f"Deferred baseline '{flag_key}' is enabled, but baseline_start_s / baseline_end_s are missing."
        )
    return float(start), float(end)


def _apply_baseline_if_requested(
    epochs: mne.BaseEpochs,
    *,
    baseline: tuple[float, float] | None,
) -> mne.BaseEpochs:
    if baseline is None:
        return epochs
    epochs = epochs.copy().load_data()
    epochs.apply_baseline(baseline)
    return epochs


def load_epochs(
    path: Path,
    *,
    preload: bool = False,
    baseline: tuple[float, float] | None = None,
) -> mne.BaseEpochs:
    """Load epochs from disk and optionally apply deferred baseline correction."""
    epochs = mne.read_epochs(str(path), preload=preload, verbose=False)
    return _apply_baseline_if_requested(epochs, baseline=baseline)


@dataclass(frozen=True)
class EpochLoadParams:
    """
    Parameters controlling subject epoch discovery.

    Attributes
    ----------
    suffix
        Filename suffix identifying epoch files.
    preload
        Whether to preload epochs (recommended for decoding).
    """
    suffix: str = "_epochs-epo.fif"
    preload: bool = True
    baseline: tuple[float, float] | None = None


def load_subject_epochs(
    subject: str,
    epoch_dir: Path,
    params: EpochLoadParams | None = None,
) -> mne.BaseEpochs:
    """
    Load and concatenate all runs for a subject.

    Expected filename pattern:
        {subject}_..._epochs-epo.fif

    Example:
        sub-004_task-conversation_run-3_epochs-epo.fif
    """
    if params is None:
        params = EpochLoadParams()

    epoch_dir = Path(epoch_dir)
    if not epoch_dir.exists():
        raise FileNotFoundError(f"epoch_dir does not exist: {epoch_dir}")

    # Strict match: subject prefix + required suffix
    files = sorted(
        [
            f
            for f in epoch_dir.rglob(f"{subject}_*{params.suffix}")
            if f.is_file()
        ],
        key=lambda p: str(p),
    )

    if not files:
        raise FileNotFoundError(
            f"No epoch files found for subject={subject} in {epoch_dir} "
            f"matching '*{params.suffix}'."
        )

    epochs_list = [
        load_epochs(f, preload=params.preload, baseline=params.baseline)
        for f in files
    ]

    if len(epochs_list) == 1:
        return epochs_list[0]

    return mne.concatenate_epochs(epochs_list, verbose="ERROR")
