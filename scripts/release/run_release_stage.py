#!/usr/bin/env python3
"""Validate or execute one atomic release-workflow stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from turntaking.release.contract import ROUTES, STAGES, run_stage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--route", required=True, choices=ROUTES)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run_stage(args.config, args.route, args.stage, args.output), indent=2))


if __name__ == "__main__":
    main()
