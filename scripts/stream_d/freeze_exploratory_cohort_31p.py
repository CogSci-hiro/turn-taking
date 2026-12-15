#!/usr/bin/env python3
"""Freeze the approved completed Stream A rows for Stream D."""

from __future__ import annotations

import argparse
from pathlib import Path

from turntaking.revision_statistics.exploratory_cohort_freeze import (
    freeze_exploratory_cohort,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    arguments = parser.parse_args()
    output = freeze_exploratory_cohort(arguments.config)
    print(f"Frozen approved Stream D exploratory cohort: {output}")


if __name__ == "__main__":
    main()
