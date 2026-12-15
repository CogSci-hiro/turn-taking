#!/usr/bin/env python3
"""Run the Reviewer 1 Comment 2 conversational-state sensitivity analysis."""

from __future__ import annotations

import argparse

from matplotlib import rc_context

from turntaking.revision_statistics.r1c2_conversational_state_sensitivity import (
    main,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("prepare", "pilot", "run", "verify", "report", "all"),
    )
    parser.add_argument("--config", required=True)
    arguments = parser.parse_args()
    # Keep diagnostic labels inside the export without changing the frozen analysis module.
    with rc_context({"savefig.bbox": "tight"}):
        main(arguments.stage, arguments.config)

