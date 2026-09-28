import argparse
from pathlib import Path

import mne

from turntaking.viz._style import save_figure
from turntaking.viz.figures.erp import plot_joint_condition_evokeds, snapped_topomap_times_ms


def _load_evokeds(path: Path) -> list[mne.Evoked]:
    evokeds = mne.read_evokeds(path, condition=None, verbose="ERROR")
    if not evokeds:
        raise ValueError(f"No Evoked objects found in: {path}")
    return evokeds


def run(args: argparse.Namespace, cfg) -> None:
    out_dir = Path(cfg.io.out_dir)
    out_duration = Path(args.out_duration) if getattr(args, "out_duration", None) else out_dir / "figures" / "supp" / "S4_duration_joint.png"
    out_latency = Path(args.out_latency) if getattr(args, "out_latency", None) else out_dir / "figures" / "supp" / "S5_latency_joint.png"

    long_list = _load_evokeds(out_dir / "erp" / "duration" / "long_ave.fif")
    short_list = _load_evokeds(out_dir / "erp" / "duration" / "short_ave.fif")
    fast_list = _load_evokeds(out_dir / "erp" / "latency" / "fast_ave.fif")
    slow_list = _load_evokeds(out_dir / "erp" / "latency" / "slow_ave.fif")

    time_ms = snapped_topomap_times_ms(
        evoked=long_list[0],
        tmin_s=-2.0,
        tmax_s=0.0,
        step_ms=500.0,
    )

    fig_duration = plot_joint_condition_evokeds(
        first_list=long_list,
        second_list=short_list,
        first_label="long",
        second_label="short",
        panel_labels=("A", "B"),
        time_ms=time_ms,
        title=None,
    )
    save_figure(fig_duration, out_duration.with_suffix(""), profile_name="jneuro_2col", formats=("png",))

    fig_latency = plot_joint_condition_evokeds(
        first_list=fast_list,
        second_list=slow_list,
        first_label="fast",
        second_label="slow",
        panel_labels=("A", "B"),
        time_ms=time_ms,
        title=None,
    )
    save_figure(fig_latency, out_latency.with_suffix(""), profile_name="jneuro_2col", formats=("png",))


def add_subparser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "viz-erp-joint",
        help="Render supplementary ERP joint-condition figures.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-duration", type=Path, default=None)
    parser.add_argument("--out-latency", type=Path, default=None)
