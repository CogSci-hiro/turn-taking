from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from turntaking.analysis.io.decoding import DecodingScorePaths, load_decoding_scores
from turntaking.stats.cropping import crop_square_scores_to_time_window
from turntaking.stats.decoding_cluster_test import (
    DecodingClusterTestParams,
    make_decoding_cluster_summary,
    run_decoding_cluster_test,
)
from turntaking.stats.params import TfceThresholdParams
from turntaking.config.analysis_schema import TurntakingConfig
from turntaking.analysis.io.decoding import (
    DecodingScorePaths,
    get_decoding_out_dir,
    load_decoding_scores,
)


# ##################################################################################################
# CLI REGISTRATION
# ##################################################################################################

def add_subparser(subparsers: argparse._SubParsersAction) -> None:
    """
    Register the `decoding-cluster` command.

    Usage example
    -------------
        python -m turntaking.cli.main decoding-cluster \
          --config workflow/config.yaml \
          --feature erp \
          --contrast duration
    """
    p = subparsers.add_parser("decoding-cluster", help="Cluster test for decoding temporal generalization scores.")
    p.add_argument("--config", type=Path, required=True, help="Path to workflow/config.yaml")
    p.add_argument("--feature", type=str, default="erp", choices=["erp"], help="Decoding feature family.")
    p.add_argument("--contrast", type=str, required=True, choices=["duration", "latency"], help="Contrast to test.")
    p.set_defaults(func=run)


# ##################################################################################################
# Implementation
# ##################################################################################################

@dataclass(frozen=True)
class _CliCfg:
    config: Path
    feature: str
    contrast: str


def _save_cluster_results_hdf5(
    *,
    out_hdf5: Path,
    t_values: np.ndarray,
    clusters: list[tuple[np.ndarray, np.ndarray]],
    p_values: np.ndarray,
    h0: np.ndarray,
    crop_tmin_s: float,
    crop_tmax_s: float,
    crop_start_idx: int,
    crop_end_idx: int,
) -> None:
    out_hdf5.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(out_hdf5, "w") as f:
        f.create_dataset("t-values", data=t_values, dtype=float)
        f.create_dataset("p-values", data=p_values, dtype=float)
        f.create_dataset("h0", data=h0, dtype=float)
        f.attrs["crop_tmin_s"] = float(crop_tmin_s)
        f.attrs["crop_tmax_s"] = float(crop_tmax_s)
        f.attrs["crop_start_idx"] = int(crop_start_idx)
        f.attrs["crop_end_idx"] = int(crop_end_idx)

        for idx, (train_idx, test_idx) in enumerate(clusters):
            f.create_dataset(f"clusters/train-{idx}", data=np.asarray(train_idx, dtype=int), dtype=int)
            f.create_dataset(f"clusters/test-{idx}", data=np.asarray(test_idx, dtype=int), dtype=int)


def run(args: argparse.Namespace, cfg: TurntakingConfig) -> None:
    out_dir = cfg.io.out_dir  # <- correct section name from your dataclass

    # Align with your decoding I/O helpers (currently ERP-only)
    if args.feature != "erp":
        raise ValueError(f"Only feature='erp' is supported right now; got feature={args.feature!r}.")

    decoding_dir = get_decoding_out_dir(out_dir, args.contrast)
    scores, times_s = load_decoding_scores(DecodingScorePaths.from_dir(decoding_dir))

    # Pull params from typed config
    decoding_cfg = cfg.analysis.decoding
    scores, times_s, start_idx, end_idx = crop_square_scores_to_time_window(
        scores,
        times_s=times_s,
        tmin_s=float(decoding_cfg.cluster_tmin_s),
        tmax_s=float(decoding_cfg.cluster_tmax_s),
    )

    params = DecodingClusterTestParams(
        method=str(getattr(decoding_cfg, "stats_method", "cluster")),
        threshold=decoding_cfg.threshold,
        tfce=TfceThresholdParams(
            start=float(getattr(getattr(decoding_cfg, "tfce", None), "start", 0.0)),
            step=float(getattr(getattr(decoding_cfg, "tfce", None), "step", 0.2)),
            h_power=float(getattr(getattr(decoding_cfg, "tfce", None), "h_power", 2.0)),
            e_power=float(getattr(getattr(decoding_cfg, "tfce", None), "e_power", 0.5)),
        ),
        n_permutations=int(decoding_cfg.n_permutations),
        tail=int(getattr(decoding_cfg, "tail", 1)),
        n_jobs=int(getattr(decoding_cfg, "n_jobs", 1)),
        chance_level=float(getattr(decoding_cfg, "chance_level", 0.5)),
    )

    t_values, clusters, p_values, h0 = run_decoding_cluster_test(scores=scores, params=params)

    stats_dir = out_dir / "stats" / "decoding" / "erp" / args.contrast
    out_hdf5 = stats_dir / "cluster_results.hdf5"
    out_csv = stats_dir / "cluster_summary.csv"

    _save_cluster_results_hdf5(
        out_hdf5=out_hdf5,
        t_values=t_values,
        clusters=clusters,
        p_values=p_values,
        h0=h0,
        crop_tmin_s=float(decoding_cfg.cluster_tmin_s),
        crop_tmax_s=float(decoding_cfg.cluster_tmax_s),
        crop_start_idx=int(start_idx),
        crop_end_idx=int(end_idx),
    )

    summary_df = make_decoding_cluster_summary(clusters=clusters, p_values=p_values, times_s=times_s)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)
