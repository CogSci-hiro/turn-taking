from pathlib import Path
from typing import Any

import yaml

from turntaking.config.analysis_schema import TurntakingConfig


def _normalize_output_paths(raw: dict[str, Any]) -> dict[str, Any]:
    io_d = raw.get("io")
    if not isinstance(io_d, dict):
        return raw

    out_dir = io_d.get("out_dir")
    if out_dir is None:
        return raw

    out_dir_path = Path(str(out_dir))
    io_d.setdefault("epoch_dir", str(out_dir_path / "epochs"))

    paths_d = raw.get("paths")
    if isinstance(paths_d, dict):
        paths_d.setdefault("beh_dir", str(out_dir_path / "beh"))

    return raw


def load_raw_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config must be a YAML mapping.")
    return _normalize_output_paths(raw)


def load_config(path: Path) -> TurntakingConfig:
    raw = load_raw_config(path)
    return TurntakingConfig.from_dict(raw)
