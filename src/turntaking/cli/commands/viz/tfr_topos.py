import argparse
from pathlib import Path

import mne
import numpy as np

from turntaking.analysis.io.cluster import read_cluster_outputs
from turntaking.viz._style import save_figure
from turntaking.viz.figures.tfr import (
    plot_tfr_topo_alpha_combined,
    plot_tfr_topo_beta_combined,
)


def _load_info(path: Path) -> mne.Info:
    evokeds = mne.read_evokeds(path, condition=None, verbose="ERROR")
    if not evokeds:
        raise ValueError(f"No Evoked objects found in: {path}")
    return evokeds[0].info


def _load_cluster(path: Path) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, ...]], float]:
    out = read_cluster_outputs(path)
    data_tmin = float(out.metadata["data_tmin"])
    return np.asarray(out.t_values, dtype=float), np.asarray(out.p_values, dtype=float), list(out.clusters), data_tmin


def run(args: argparse.Namespace, cfg) -> None:
    out_dir = Path(cfg.io.out_dir)
    section = cfg.viz.erp_topo

    alpha_duration_h5 = out_dir / "stats" / "tfr" / "duration" / "alpha" / "cluster_results.hdf5"
    alpha_latency_h5 = out_dir / "stats" / "tfr" / "latency" / "alpha" / "cluster_results.hdf5"
    beta_duration_h5 = out_dir / "stats" / "tfr" / "duration" / "beta" / "cluster_results.hdf5"
    beta_latency_h5 = out_dir / "stats" / "tfr" / "latency" / "beta" / "cluster_results.hdf5"
    info_fif = out_dir / "erp" / "duration" / "difference_ave.fif"

    out_alpha = Path(args.out_alpha) if getattr(args, "out_alpha", None) else out_dir / "figures" / "supp" / "S2_tfr_alpha_topomaps.png"
    out_beta = Path(args.out_beta) if getattr(args, "out_beta", None) else out_dir / "figures" / "supp" / "S3_tfr_beta_topomaps.png"

    a_d_t, a_d_p, a_d_clusters, a_d_tmin = _load_cluster(alpha_duration_h5)
    a_l_t, a_l_p, a_l_clusters, a_l_tmin = _load_cluster(alpha_latency_h5)
    b_d_t, b_d_p, b_d_clusters, b_d_tmin = _load_cluster(beta_duration_h5)
    b_l_t, b_l_p, b_l_clusters, b_l_tmin = _load_cluster(beta_latency_h5)
    data_tmins = [a_d_tmin, a_l_tmin, b_d_tmin, b_l_tmin]
    if max(data_tmins) - min(data_tmins) > 1e-9:
        raise ValueError(f"TFR topomap data_tmin mismatch: {data_tmins}")
    data_tmin = a_d_tmin
    info = _load_info(info_fif)

    fig_alpha = plot_tfr_topo_alpha_combined(
        duration_t=a_d_t,
        duration_p=a_d_p,
        duration_cluster=a_d_clusters,
        latency_t=a_l_t,
        latency_p=a_l_p,
        latency_cluster=a_l_clusters,
        info=info,
        data_tmin=data_tmin,
        tmin=float(section.tmin_s),
        tmax=float(section.tmax_s),
        step_ms=float(section.step_ms),
        p_threshold=float(section.p_threshold),
        max_cols=int(section.max_cols),
    )
    save_figure(fig_alpha, out_alpha.with_suffix(""), profile_name="jneuro_2col", formats=("png",))

    fig_beta = plot_tfr_topo_beta_combined(
        duration_t=b_d_t,
        duration_p=b_d_p,
        duration_cluster=b_d_clusters,
        latency_t=b_l_t,
        latency_p=b_l_p,
        latency_cluster=b_l_clusters,
        info=info,
        data_tmin=data_tmin,
        tmin=float(section.tmin_s),
        tmax=float(section.tmax_s),
        step_ms=float(section.step_ms),
        p_threshold=float(section.p_threshold),
        max_cols=int(section.max_cols),
    )
    save_figure(fig_beta, out_beta.with_suffix(""), profile_name="jneuro_2col", formats=("png",))


def add_subparser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "viz-tfr-topos",
        help="Render supplementary TFR alpha/beta topomaps as PNGs.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-alpha", type=Path, default=None)
    parser.add_argument("--out-beta", type=Path, default=None)
