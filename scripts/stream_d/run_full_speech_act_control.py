#!/usr/bin/env python3
"""Freeze, run, or verify the exhaustive Stream D speech-act control."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from turntaking.revision_statistics.full_speech_act_control import (
    freeze_full_speech_act_mapping,
    run_full_speech_act_control,
    verify_full_speech_act_control_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("freeze-mapping", "run", "verify"))
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    functions = {
        "freeze-mapping": freeze_full_speech_act_mapping,
        "run": run_full_speech_act_control,
        "verify": verify_full_speech_act_control_outputs,
    }
    print(json.dumps(functions[args.command](args.config), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
