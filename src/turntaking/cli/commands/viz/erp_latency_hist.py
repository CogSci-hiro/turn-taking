import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from turntaking.viz._style import save_figure
from turntaking.viz.figures.erp import plot_latency_erp_with_histograms


def _load_evokeds(path: Path) -> list[mne.Evoked]:
    evokeds = mne.read_evokeds(path, condition=None, verbose="ERROR")
    if not evokeds:
        raise ValueError(f"No Evoked objects found in: {path}")
    return evokeds


def _latency_hist_table(mixed_table: pd.DataFrame) -> pd.DataFrame:
    data = mixed_table[["subject", "latency"]].copy()
    data["subject"] = data["subject"].astype(str)
    data["latency"] = pd.to_numeric(data["latency"], errors="coerce").astype(float)
    data = data[np.isfinite(data["latency"])]
    if data.empty:
        raise ValueError("No finite latency values available.")

    subject_median = data.groupby("subject", sort=False)["latency"].transform("median")
    data["condition"] = np.where(data["latency"] <= subject_median, "fast", "slow")
    return data[["latency", "condition"]].reset_index(drop=True)


def run(args: argparse.Namespace, cfg) -> None:
    out_dir = Path(cfg.io.out_dir)
    out_png = Path(args.out) if getattr(args, "out", None) else out_dir / "figures" / "supp" / "S6_latency_timecourse_histogram.png"

    fast_list = _load_evokeds(out_dir / "erp" / "latency" / "fast_ave.fif")
    slow_list = _load_evokeds(out_dir / "erp" / "latency" / "slow_ave.fif")
    mixed_table = pd.read_csv(out_dir / "mixed_effect" / "table.csv")
    hist_df = _latency_hist_table(mixed_table)

    fig = plot_latency_erp_with_histograms(
        fast_list=fast_list,
        slow_list=slow_list,
        df=hist_df,
    )
    save_figure(fig, out_png.with_suffix(""), profile_name="jneuro_2col", formats=("png",))


def add_subparser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "viz-erp-latency-hist",
        help="Render the supplementary latency ERP timecourse + histogram figure.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", type=Path, default=None)
