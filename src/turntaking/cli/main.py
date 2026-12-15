# =============================================================================
#                                   CLI
# =============================================================================
#
# Entry point for the `turntaking` command-line interface.
#
# Thin dispatcher:
# - parse global + subcommand arguments
# - load project config once
# - call a single library function per subcommand
#
# Scientific logic must live in `turntaking.analysis.*`, not here.
#
# =============================================================================

import argparse
import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Sequence

from turntaking.config.loader import load_config

_COMMANDS = {
    "erp": "turntaking.cli.commands.erp",
    "tfr": "turntaking.cli.commands.tfr",
    "decoding": "turntaking.cli.commands.decoding",
    "decoding-cluster": "turntaking.cli.commands.decoding_cluster",
    "cluster": "turntaking.cli.commands.cluster",
    "preprocess": "turntaking.cli.commands.preprocess",
    "mixed-effect": "turntaking.cli.commands.mixed_effect",
    "viz-erp-timecourse": "turntaking.cli.commands.viz.erp_timecourse",
    "viz-behavior": "turntaking.cli.commands.viz.behavior",
    "viz-erp-topo": "turntaking.cli.commands.viz.erp_topo",
    "viz-erp-topos": "turntaking.cli.commands.viz.erp_topos",
    "viz-erp-joint": "turntaking.cli.commands.viz.erp_joint",
    "viz-erp-latency-hist": "turntaking.cli.commands.viz.erp_latency_hist",
    "viz-topomaps": "turntaking.cli.commands.viz.topomaps",
    "viz-tfr-topos": "turntaking.cli.commands.viz.tfr_topos",
    "viz-tfr-topomaps": "turntaking.cli.commands.viz.tfr_topomaps",
    "viz-decoding": "turntaking.cli.commands.viz.decoding",
    "viz-lmm-table": "turntaking.cli.commands.viz.lmm_table",
    "beh-turn-table": "turntaking.cli.commands.turn_table",
    "viz-svg-to-tiff": "turntaking.cli.commands.viz.svg_to_tif",
}


def _load_command_module(command_name: str) -> ModuleType:
    module_path = _COMMANDS.get(command_name)
    if module_path is None:
        raise RuntimeError(f"Unknown command: {command_name}")
    return importlib.import_module(module_path)


def _add_placeholder_subparser(subparsers: argparse._SubParsersAction, name: str) -> None:
    subparsers.add_parser(
        name,
        help="Run `turntaking %s --help` for command-specific options." % name,
        add_help=False,
    )


def build_arg_parser(command_name: str | None = None) -> argparse.ArgumentParser:
    """Build the top-level CLI parser with subcommands."""
    parser = argparse.ArgumentParser(
        prog="turntaking",
        description="Turn-taking analysis pipeline (already-preprocessed data).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    if command_name is None:
        for name in _COMMANDS:
            _add_placeholder_subparser(subparsers, name)
        return parser

    module = _load_command_module(command_name)
    if not hasattr(module, "add_subparser"):
        raise RuntimeError(f"CLI command module for '{command_name}' is missing add_subparser().")
    module.add_subparser(subparsers)

    return parser


def _extract_command_name(argv: Sequence[str] | None) -> str | None:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 0:
        return None

    first = str(args[0])
    if first in {"-h", "--help"} or first.startswith("-"):
        return None

    return first


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    parser = build_arg_parser(command_name=_extract_command_name(argv))
    args = parser.parse_args(argv)

    if not hasattr(args, "config"):
        raise RuntimeError("Internal error: subcommand args missing --config.")

    command_name = str(args.command)
    # Preprocessing reads its own configuration in the command module.
    cfg = None if command_name == "preprocess" else load_config(Path(args.config))
    module = _load_command_module(command_name)

    if not hasattr(module, "run"):
        raise RuntimeError(f"CLI command module for '{command_name}' is missing run().")

    module.run(args, cfg)


if __name__ == "__main__":
    main()
