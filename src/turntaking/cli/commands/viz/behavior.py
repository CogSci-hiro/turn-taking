import argparse
from dataclasses import dataclass
from pathlib import Path

from matplotlib import pyplot as plt


# ##################################################################################################
# Behavior viz command
# ##################################################################################################

@dataclass(frozen=True)
class BehaviorVizConfig:
    duration_offsets_csv: Path
    latency_offsets_csv: Path
    turn_table_csv: Path
    out_main: Path
    n_bins: int
    figure_profile: str


def _run_impl(cfg: BehaviorVizConfig) -> None:
    cfg.out_main.parent.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    from turntaking.viz._style import save_figure
    from turntaking.viz.figures.behavior import plot_behavior

    fig_df = pd.read_csv(cfg.turn_table_csv)
    fig = plot_behavior(fig_df, n_bins=cfg.n_bins)
    save_figure(fig, cfg.out_main, profile_name=cfg.figure_profile)

    # make_behavior_figures already closes figures, but keep CLI clean anyway
    plt.close("all")


def run(args: argparse.Namespace, cfg) -> None:
    """
    Expected config keys (suggested):

    cfg.io.out_dir
    cfg.viz.behavior.duration_offsets_csv
    cfg.viz.behavior.latency_offsets_csv
    """
    out_dir = Path(cfg.io.out_dir)

    section = cfg.viz.behavior

    viz_cfg = BehaviorVizConfig(
        duration_offsets_csv=Path(section.duration_offsets_csv),
        latency_offsets_csv=Path(section.latency_offsets_csv),
        turn_table_csv=Path(section.turn_table_csv),
        out_main=out_dir / "figures" / "build" / "F_behavior_histogram.tif",
        n_bins=int(getattr(section, "n_bins", 100)),
        figure_profile=str(getattr(section, "figure_profile", "jneuro_2col")),
    )

    _run_impl(viz_cfg)


def add_subparser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "viz-behavior",
        help="Build the main behavior histogram figure.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--turn-table-csv", type=Path, default=None)
    parser.add_argument("--duration-offsets-csv", type=Path, default=None)
    parser.add_argument("--latency-offsets-csv", type=Path, default=None)
