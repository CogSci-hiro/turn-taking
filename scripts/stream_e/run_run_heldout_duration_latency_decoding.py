#!/usr/bin/env python3
"""Run leakage-safe, run-held-out duration/latency temporal generalisation."""

from __future__ import annotations
from tempfile import gettempdir

import argparse
import os
from pathlib import Path

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_CACHE_DIR", f"{gettempdir()}/run-heldout-decoding-numba")
os.environ.setdefault("MPLCONFIGDIR", f"{gettempdir()}/run-heldout-decoding-mpl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

from turntaking.revision_statistics.run_heldout_duration_latency_decoding import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("freeze", "benchmark", "observed", "null", "report", "all"),
        default="all",
    )
    parser.add_argument("--subject", default=None)
    parser.add_argument("--target", choices=("duration", "latency"), default=None)
    parser.add_argument("--batch-start", type=int, default=None)
    args = parser.parse_args()
    run(args.config, args.stage, subject=args.subject, target=args.target, batch_start=args.batch_start)


if __name__ == "__main__":
    main()
