from pathlib import Path
from typing import Any

import yaml

from turntaking.config.analysis_schema import TurntakingConfig


_MODULAR_CONFIG_FILES = (
    "paths.yaml",
    "dataset.yaml",
    "preproc.yaml",
    "erp.yaml",
    "tfr.yaml",
    "mixed.yaml",
    "decoding.yaml",
    "viz.yaml",
)


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must be a YAML mapping: {path}")
    return raw


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def config_dependencies(path: Path) -> list[Path]:
    config_path = path.resolve()
    deps = [config_path]
    config_dir = config_path.parent
    for name in _MODULAR_CONFIG_FILES:
        fragment = config_dir / name
        if fragment.exists():
            deps.append(fragment.resolve())
    return deps


def _merge_modular_config(path: Path, raw: dict[str, Any]) -> dict[str, Any]:
    merged = dict(raw)
    for fragment in config_dependencies(path)[1:]:
        merged = _deep_merge(merged, _load_yaml_mapping(fragment))
    return merged


def _normalize_output_paths(raw: dict[str, Any]) -> dict[str, Any]:
    io_d = raw.get("io")
    if not isinstance(io_d, dict):
        io_d = {}
        raw["io"] = io_d

    paths_d = raw.get("paths")
    if not isinstance(paths_d, dict):
        paths_d = {}
        raw["paths"] = paths_d

    paths_out_dir = paths_d.get("out_dir")
    if paths_out_dir is not None and io_d.get("out_dir") is None:
        io_d["out_dir"] = paths_out_dir

    out_dir = io_d.get("out_dir")
    if out_dir is None:
        return raw

    out_dir_path = Path(str(out_dir))
    paths_d.setdefault("out_dir", str(out_dir_path))

    if paths_d.get("epoch_dir") is not None and io_d.get("epoch_dir") is None:
        io_d["epoch_dir"] = paths_d["epoch_dir"]

    io_d.setdefault("epoch_dir", str(out_dir_path / "epochs"))
    paths_d.setdefault("epoch_dir", io_d["epoch_dir"])

    paths_d.setdefault("beh_dir", str(out_dir_path / "beh"))

    return raw


def load_raw_config(path: Path) -> dict[str, Any]:
    raw = _load_yaml_mapping(path)
    merged = _merge_modular_config(path, raw)
    return _normalize_output_paths(merged)


def load_config(path: Path) -> TurntakingConfig:
    raw = load_raw_config(path)
    return TurntakingConfig.from_dict(raw)
