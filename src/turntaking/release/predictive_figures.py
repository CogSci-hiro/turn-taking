"""Use stage receipts to supply input hashes to the approved predictive plotters."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from turntaking.release.contract import verify_resolved_config, verify_source_product
from turntaking.revision import figure6_duration_association_alternatives as figure6
from turntaking.revision import supplementary_figure_s6_alpha_beta_predictive as supplementary


def _bind_main(config: dict[str, Any], config_path: Path, root: Path) -> None:
    hashes = {}
    for key, path in figure6._input_paths(config, config_path).items():
        if key.endswith("_analysis_config"):
            hashes[key] = verify_resolved_config(root, path)
        else:
            stage = "primary_statistics" if key.startswith("primary_") else "statistics"
            hashes[key] = verify_source_product(root, stage, path)
    config["inputs"]["expected_sha256"] = hashes


def _bind_supplement(config: dict[str, Any], root: Path) -> None:
    config["expected_sha256"] = {
        signal: {
            key: verify_source_product(root, "statistics", Path(config["paths"][f"{signal}_root"]) / relative)
            for key, relative in supplementary.SOURCE_FILES.items()
        }
        for signal in ("alpha", "beta")
    }


def run(config_path: Path, *, verify_saved: bool = False) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = Path(config["paths"]["source_release_root"])
    config["source_plot_config_sha256"] = verify_resolved_config(root, config_path)
    role = config["role"]
    if role == "final_elife_figure6_duration_association_alternatives":
        if verify_saved:
            raise ValueError("Figure 6 verifies its saved arrays during rendering")
        _bind_main(config, config_path, root)
        command = figure6.run
    elif role == "supplementary_figure_s6_alpha_beta_predictive":
        _bind_supplement(config, root)
        command = supplementary.verify_saved if verify_saved else supplementary.run
    else:
        raise ValueError(f"No predictive figure renderer for {role}")
    output = Path(config["paths"]["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    overlay = output / "verified_source_inputs.yaml"
    overlay.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    command(overlay)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--verify-saved-output", action="store_true")
    args = parser.parse_args()
    run(args.config, verify_saved=args.verify_saved_output)


if __name__ == "__main__":
    main()
