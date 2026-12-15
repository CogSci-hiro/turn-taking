#!/usr/bin/env python3
import argparse
import json

from turntaking.release.predictive_inputs import run_power_comparison
from turntaking.revision_statistics import alpha_only_alternative_model_comparison as analysis
from turntaking.revision_statistics.alpha_only_alternative_model_comparison import (
    benchmark,
    freeze_protocol,
    preflight,
    run,
    verify,
    verify_recovery_parity,
)
from turntaking.revision_statistics.alpha_only_recovered_plotting import write_figures


def aggregate_with_schema_repair(config: str):
    analysis._write_figures = write_figures
    return analysis.aggregate(config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("preflight", "recovery-parity", "benchmark", "freeze", "run", "aggregate", "verify", "source-build"))
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    functions = {
        "preflight": preflight,
        "recovery-parity": verify_recovery_parity,
        "benchmark": benchmark,
        "freeze": freeze_protocol,
        "run": run,
        "aggregate": aggregate_with_schema_repair,
        "verify": verify,
        "source-build": lambda config: run_power_comparison(config, analysis, aggregate_with_schema_repair),
    }
    print(json.dumps(functions[args.command](args.config), indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
