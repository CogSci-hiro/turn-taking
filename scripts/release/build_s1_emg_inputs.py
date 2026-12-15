#!/usr/bin/env python3
"""Rebuild the approved S1 EMG envelope and attach the frozen mask to its grid."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from turntaking.revision.trf_stream_a_emg_mask_rerun import (
    _qc_trace_config,
    _write_npz,
    emg_qc,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = config["mask_rerun"]
    run = int(settings["affected_run"])
    stages, _ = emg_qc._trace_run(_qc_trace_config(config), run)
    observed = stages["final_64hz_predictor"]
    times = np.arange(observed.size) / float(settings["target_sfreq_hz"])
    with np.load(args.mask, allow_pickle=False) as archive:
        masks = {name: archive[name] for name in archive.files}
    if any(values.shape != observed.shape for values in masks.values()):
        raise ValueError("Frozen EMG mask and rebuilt envelope have different sample grids")
    root = Path(config["paths"]["output_root"])
    _write_npz(root / "buffer_validation/diagnostic_envelopes.npz", time_seconds=times, observed_run8=observed)
    _write_npz(root / f"masks/run-{run}.npz", time_seconds=times, **masks)
