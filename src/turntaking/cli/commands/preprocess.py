import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from turntaking.config.loader import load_raw_config
from turntaking.preprocessing.downsampling import downsample_edf_to_fif
from turntaking.preprocessing.epoching import make_epochs_fif_to_fif
from turntaking.preprocessing.filtering import bandpass_filter_fif_to_fif
from turntaking.preprocessing.ica import apply_ica_fif_to_fif
from turntaking.preprocessing.interpolation import interpolate_bads_fif_to_fif
from turntaking.preprocessing.metadata import make_metadata_and_events_from_self_ipu
from turntaking.preprocessing.reref import rereference_fif_to_fif


def _mapping_get(raw: dict[str, Any], *keys: str, default: Any = None) -> Any:
    current: Any = raw
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def _require_value(value: Any, *, name: str) -> Any:
    if value is None:
        raise KeyError(f"Missing required preprocessing config/argument: {name}")
    return value


def _legacy_preprocessing_config(raw_cfg: dict[str, Any]) -> SimpleNamespace:
    eeg_cfg = _mapping_get(raw_cfg, "preprocessing", "eeg", default=None)
    if eeg_cfg is None:
        eeg_cfg = raw_cfg.get("eeg", {})
    if not isinstance(eeg_cfg, dict):
        eeg_cfg = {}
    return SimpleNamespace(raw={"eeg": dict(eeg_cfg)})


def add_subparser(subparsers: Any) -> None:
    parser: argparse.ArgumentParser = subparsers.add_parser(
        "preprocess",
        help="Run one preprocessing step through the shared turntaking entrypoint.",
    )
    parser.add_argument("--config", required=True, help="Path to YAML config.")

    step_parsers = parser.add_subparsers(dest="preprocess_step", required=True, metavar="<step>")

    downsample = step_parsers.add_parser("downsample", help="Downsample EDF to FIF.")
    downsample.add_argument("--in-edf", required=True, help="Input EDF path.")
    downsample.add_argument("--channels", required=True, help="BIDS channels.tsv path.")
    downsample.add_argument("--sfreq", type=float, default=None, help="Accepted for compatibility; not used.")
    downsample.add_argument("--target-sfreq", type=float, default=None, help="Target sampling rate in Hz.")
    downsample.add_argument("--out", required=True, help="Output FIF path.")

    reref = step_parsers.add_parser("reref", help="Rereference a FIF file.")
    reref.add_argument("--in-fif", required=True, help="Input FIF path.")
    reref.add_argument("--channels", required=True, help="BIDS channels.tsv path.")
    reref.add_argument("--reference", default=None, help="Reference name (default: config or average).")
    reref.add_argument("--montage-name", default=None, help="Montage name (default: config or biosemi64).")
    reref.add_argument("--on-missing", default=None, help="Montage missing-channel policy.")
    reref.add_argument("--out", required=True, help="Output FIF path.")

    ica_apply = step_parsers.add_parser("ica-apply", help="Apply a precomputed ICA solution.")
    ica_apply.add_argument("--in-fif", required=True, help="Input FIF path.")
    ica_apply.add_argument("--ica", required=True, help="Precomputed ICA path.")
    ica_apply.add_argument("--out", required=True, help="Output FIF path.")

    interpolate = step_parsers.add_parser("interpolate", help="Interpolate bad channels from channels.tsv.")
    interpolate.add_argument("--in-fif", required=True, help="Input FIF path.")
    interpolate.add_argument("--channels", required=True, help="BIDS channels.tsv path.")
    interpolate.add_argument("--method", default=None, help="Interpolation method (default: config or spline).")
    interpolate.add_argument("--out", required=True, help="Output FIF path.")

    filt = step_parsers.add_parser("filter", help="Band-pass filter a raw FIF file.")
    filt.add_argument("--in-fif", required=True, help="Input FIF path.")
    filt.add_argument("--l-freq", type=float, default=None, help="High-pass cutoff in Hz.")
    filt.add_argument("--h-freq", type=float, default=None, help="Low-pass cutoff in Hz.")
    filt.add_argument("--out", required=True, help="Output FIF path.")

    metadata = step_parsers.add_parser("metadata", help="Create metadata TSV and events NPY from IPU annotations.")
    metadata.add_argument("--ipu", required=True, help="Self-speaker IPU CSV path.")
    metadata.add_argument("--raw", required=True, help="Filtered raw FIF path.")
    metadata.add_argument("--time-lock", default=None, help="Metadata time lock (default: config or onset).")
    metadata.add_argument("--anchor", default=None, help="Anchor speaker (default: config or self).")
    metadata.add_argument("--margin", type=float, default=None, help="Matching window in seconds.")
    metadata.add_argument("--ipu-pattern", default=None, help="Regex used to infer the partner IPU path.")
    metadata.add_argument("--event-id", type=int, default=None, help="Event code for the generated events array.")
    metadata.add_argument("--out-tsv", required=True, help="Output metadata TSV path.")
    metadata.add_argument("--out-events", required=True, help="Output events NPY path.")

    epoch = step_parsers.add_parser("epoch", help="Epoch a filtered raw FIF from metadata + events.")
    epoch.add_argument("--raw", required=True, help="Input filtered raw FIF path.")
    epoch.add_argument("--events", required=True, help="Input events NPY path.")
    epoch.add_argument("--metadata", required=True, help="Input metadata TSV path.")
    epoch.add_argument("--tmin", type=float, default=None, help="Epoch start in seconds.")
    epoch.add_argument("--tmax", type=float, default=None, help="Epoch end in seconds.")
    epoch.add_argument("--detrend", type=int, default=None, help="Detrend order.")
    epoch.add_argument("--baseline", dest="baseline", action="store_true")
    epoch.add_argument("--no-baseline", dest="baseline", action="store_false")
    epoch.set_defaults(baseline=None)
    epoch.add_argument("--baseline-start", type=float, default=None, help="Baseline start in seconds.")
    epoch.add_argument("--baseline-end", type=float, default=None, help="Baseline end in seconds.")
    epoch.add_argument(
        "--reject-by-annotation",
        dest="reject_by_annotation",
        action="store_true",
        help="Reject using MNE raw annotations.",
    )
    epoch.add_argument(
        "--no-reject-by-annotation",
        dest="reject_by_annotation",
        action="store_false",
        help="Disable annotation-based rejection.",
    )
    epoch.set_defaults(reject_by_annotation=None)
    epoch.add_argument("--out", required=True, help="Output epochs FIF path.")


def run(args: argparse.Namespace, cfg: Any) -> None:
    _ = cfg
    raw_cfg = load_raw_config(Path(args.config))
    legacy_cfg = _legacy_preprocessing_config(raw_cfg)
    step = str(args.preprocess_step)

    if step == "downsample":
        target_sfreq = args.target_sfreq
        if target_sfreq is None:
            target_sfreq = _require_value(
                _mapping_get(raw_cfg, "preprocessing", "eeg", "target_sfreq_hz", default=None),
                name="preprocessing.eeg.target_sfreq_hz",
            )

        downsample_edf_to_fif(
            input_edf_path=Path(args.in_edf),
            channels_tsv_path=Path(args.channels),
            output_fif_path=Path(args.out),
            config=legacy_cfg,
            target_sfreq_hz=float(target_sfreq),
        )
        return

    if step == "reref":
        reference = args.reference
        if reference is None:
            reference = _mapping_get(raw_cfg, "preprocessing", "reref", "reference", default="average")

        montage_name = args.montage_name
        if montage_name is None:
            montage_name = _mapping_get(raw_cfg, "preprocessing", "reref", "montage_name", default="biosemi64")

        on_missing = args.on_missing
        if on_missing is None:
            on_missing = _mapping_get(raw_cfg, "preprocessing", "reref", "on_missing", default="warn")

        rereference_fif_to_fif(
            input_fif_path=Path(args.in_fif),
            channels_tsv_path=Path(args.channels),
            output_fif_path=Path(args.out),
            config=legacy_cfg,
            reference=str(reference),
            montage_name=str(montage_name),
            on_missing=str(on_missing),
        )
        return

    if step == "ica-apply":
        apply_ica_fif_to_fif(
            input_fif_path=Path(args.in_fif),
            ica_path=Path(args.ica),
            output_fif_path=Path(args.out),
            config=legacy_cfg,
        )
        return

    if step == "interpolate":
        method = args.method
        if method is None:
            method = _mapping_get(raw_cfg, "preprocessing", "interpolation", "method", default="spline")

        interpolate_bads_fif_to_fif(
            input_fif_path=Path(args.in_fif),
            channels_tsv_path=Path(args.channels),
            output_fif_path=Path(args.out),
            config=legacy_cfg,
            method=str(method),
        )
        return

    if step == "filter":
        l_freq = args.l_freq
        if l_freq is None:
            l_freq = _require_value(
                _mapping_get(raw_cfg, "preprocessing", "filter", "l_freq_hz", default=None),
                name="preprocessing.filter.l_freq_hz",
            )

        h_freq = args.h_freq
        if h_freq is None:
            h_freq = _require_value(
                _mapping_get(raw_cfg, "preprocessing", "filter", "h_freq_hz", default=None),
                name="preprocessing.filter.h_freq_hz",
            )

        bandpass_filter_fif_to_fif(
            input_fif_path=Path(args.in_fif),
            output_fif_path=Path(args.out),
            config=legacy_cfg,
            l_freq_hz=float(l_freq),
            h_freq_hz=float(h_freq),
        )
        return

    if step == "metadata":
        time_lock = args.time_lock
        if time_lock is None:
            time_lock = _mapping_get(raw_cfg, "preprocessing", "metadata", "time_lock", default="onset")

        anchor = args.anchor
        if anchor is None:
            anchor = _mapping_get(raw_cfg, "preprocessing", "metadata", "anchor", default="self")

        margin = args.margin
        if margin is None:
            margin = _mapping_get(raw_cfg, "preprocessing", "metadata", "margin_s", default=1.0)

        ipu_pattern = args.ipu_pattern
        if ipu_pattern is None:
            ipu_pattern = _mapping_get(
                raw_cfg,
                "preprocessing",
                "metadata",
                "ipu_pattern",
                default=r"sub-(\d{3}).*run-(\d+)",
            )

        event_id = args.event_id
        if event_id is None:
            event_id = _mapping_get(raw_cfg, "preprocessing", "metadata", "event_id", default=1)

        make_metadata_and_events_from_self_ipu(
            self_ipu_csv_path=Path(args.ipu),
            raw_fif_path=Path(args.raw),
            output_tsv_path=Path(args.out_tsv),
            output_events_npy_path=Path(args.out_events),
            config=legacy_cfg,
            margin_s=float(margin),
            time_lock=str(time_lock),
            anchor=str(anchor),
            ipu_pattern=str(ipu_pattern),
            event_id=int(event_id),
        )
        return

    if step == "epoch":
        tmin = args.tmin
        if tmin is None:
            tmin = _require_value(
                _mapping_get(raw_cfg, "preprocessing", "epoching", "tmin_s", default=None),
                name="preprocessing.epoching.tmin_s",
            )

        tmax = args.tmax
        if tmax is None:
            tmax = _require_value(
                _mapping_get(raw_cfg, "preprocessing", "epoching", "tmax_s", default=None),
                name="preprocessing.epoching.tmax_s",
            )

        detrend = args.detrend
        if detrend is None:
            detrend = _mapping_get(raw_cfg, "preprocessing", "epoching", "detrend", default=None)

        baseline_enabled = args.baseline
        if baseline_enabled is None:
            baseline_start_cfg = _mapping_get(raw_cfg, "preprocessing", "epoching", "baseline_start_s", default=None)
            baseline_end_cfg = _mapping_get(raw_cfg, "preprocessing", "epoching", "baseline_end_s", default=None)
            baseline_enabled = baseline_start_cfg is not None and baseline_end_cfg is not None
        else:
            baseline_start_cfg = _mapping_get(raw_cfg, "preprocessing", "epoching", "baseline_start_s", default=None)
            baseline_end_cfg = _mapping_get(raw_cfg, "preprocessing", "epoching", "baseline_end_s", default=None)

        baseline = None
        if baseline_enabled:
            baseline_start = args.baseline_start if args.baseline_start is not None else baseline_start_cfg
            baseline_end = args.baseline_end if args.baseline_end is not None else baseline_end_cfg
            baseline = (
                float(_require_value(baseline_start, name="preprocessing.epoching.baseline_start_s")),
                float(_require_value(baseline_end, name="preprocessing.epoching.baseline_end_s")),
            )

        reject_by_annotation = args.reject_by_annotation
        if reject_by_annotation is None:
            reject_by_annotation = bool(
                _mapping_get(raw_cfg, "preprocessing", "epoching", "reject_by_annotation", default=False)
            )

        make_epochs_fif_to_fif(
            raw_fif_path=Path(args.raw),
            events_npy_path=Path(args.events),
            metadata_tsv_path=Path(args.metadata),
            output_epochs_path=Path(args.out),
            config=legacy_cfg,
            tmin_s=float(tmin),
            tmax_s=float(tmax),
            baseline=baseline,
            detrend=None if detrend is None else int(detrend),
            reject_by_annotation=bool(reject_by_annotation),
        )
        return

    raise RuntimeError(f"Unknown preprocess step: {step}")
