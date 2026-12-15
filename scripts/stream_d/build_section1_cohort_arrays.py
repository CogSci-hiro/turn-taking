#!/usr/bin/env python3
"""Build approved Section 1 cohort arrays for Stream D without inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from turntaking.revision_statistics.cohort_epoch_builder import build_cohort


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    output = build_cohort(args.config)
    print(f"Wrote approved Stream D cohort handoff: {output}")


if __name__ == "__main__":
    main()
