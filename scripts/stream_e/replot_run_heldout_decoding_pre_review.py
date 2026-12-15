#!/usr/bin/env python3
"""Render completed run-held-out decoding with the exact pre-review plotter."""

from __future__ import annotations

import argparse
from pathlib import Path

from turntaking.revision_statistics.run_heldout_decoding_pre_review_plot import render


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/revision/run_heldout_decoding_pre_review_plotter_v1.yaml"),
    )
    args = parser.parse_args()
    render(args.config)


if __name__ == "__main__":
    main()
