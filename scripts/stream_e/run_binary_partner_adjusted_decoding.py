#!/usr/bin/env python3
import argparse
import json
import os

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/turntaking-binary-partner-mpl")
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/turntaking-binary-partner-numba")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

from turntaking.revision_statistics.binary_partner_adjusted_decoding import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="validate, benchmark, and freeze the protocol without decoding",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.config, preflight_only=args.preflight_only),
            indent=2,
            sort_keys=True,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
