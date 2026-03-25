import argparse
from dataclasses import dataclass
from pathlib import Path

from turntaking.config.loader import load_raw_config


# ##################################################################################################
# Build turn table (behavior)
# ##################################################################################################


@dataclass(frozen=True)
class TurnTableCliConfig:
    beh_dir: Path
    out_dir: Path
    out_name: str
    glob_pattern: str


def _run_impl(cfg: TurnTableCliConfig) -> Path:
    from turntaking.beh.turn_table import TurnTablePaths, build_turn_table

    out_csv = cfg.out_dir / "beh" / cfg.out_name
    paths = TurnTablePaths(beh_dir=cfg.beh_dir, out_csv=out_csv, tsv_glob_pattern=cfg.glob_pattern)
    build_turn_table(paths)
    return out_csv


def run(args: argparse.Namespace, cfg) -> None:
    """
    Build turn_table.csv from metadata TSV files.

    This command reads the raw config so it can use path defaults not represented
    in the typed analysis config.
    """
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    d = load_raw_config(config_path)

    paths_d = d.get("paths", None)
    if not isinstance(paths_d, dict):
        raise KeyError("Missing or invalid 'paths' section in config YAML.")

    io_d = d.get("io", None)
    if not isinstance(io_d, dict):
        raise KeyError("Missing or invalid 'io' section in config YAML. Expected:\nio:\n  out_dir: ...")

    out_dir = Path(io_d["out_dir"])
    beh_dir = Path(paths_d.get("beh_dir", out_dir / "beh"))

    cli_cfg = TurnTableCliConfig(
        beh_dir=beh_dir,
        out_dir=out_dir,
        out_name=str(getattr(args, "out_name", "turn_table.csv")),
        glob_pattern=str(getattr(args, "glob_pattern", "*_metadata.tsv")),
    )

    out_csv = _run_impl(cli_cfg)
    print(f"Wrote: {out_csv}")


def add_subparser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "beh-turn-table",
        help="Build a canonical turn-level CSV for behavior visualization.",
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--out-name",
        default="turn_table.csv",
        help="Output filename under OUT_DIR/beh/ (default: turn_table.csv).",
    )
    parser.add_argument(
        "--glob-pattern",
        default="*_metadata.tsv",
        help="Glob pattern for selecting metadata TSVs under BEH_DIR.",
    )
