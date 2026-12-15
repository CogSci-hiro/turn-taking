#!/usr/bin/env python3
import argparse
import json

from turntaking.revision_statistics.revised_primary_lmeeeg import run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.config), indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
