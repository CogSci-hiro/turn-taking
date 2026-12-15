"""Portable, fail-closed contract for the eLife v1 release workflow."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from turntaking.release.acquisition_cohort import validate_acquisition_cohort

STAGES = (
    "preflight",
    "preprocessing",
    "eeg_preprocessing",
    "features",
    "main_trf",
    "epochs",
    "decoder_inputs",
    "step1",
    "epochs_and_freeze",
    "full_lmm",
    "primary_statistics",
    "speech_act_followup",
    "statistics",
    "reference_decoding",
    "decoding",
    "figures",
    "additional_figures",
    "editorial",
    "claims",
    "acquisition",
    "release",
)
ROUTES = ("cache", "sources")
_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def sha256_file(path: Path, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expand_string(value: str, variables: Mapping[str, str], *, strict: bool) -> str:
    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in variables:
            return variables[key]
        if strict:
            raise ValueError(f"Unresolved release variable: ${{{key}}}")
        return match.group(0)

    return _VARIABLE.sub(replace, value)


def _walk(value: Any, function) -> Any:
    if isinstance(value, dict):
        return {key: _walk(item, function) for key, item in value.items()}
    if isinstance(value, list):
        return [_walk(item, function) for item in value]
    if isinstance(value, str):
        return function(value)
    return value


def load_release_config(
    path: Path, *, strict: bool = True, route: str | None = None
) -> dict[str, Any]:
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Release config must be a YAML mapping: {path}")
    repo_root = path.parents[1] if path.parent.name == "configs" else Path.cwd().resolve()
    profile = raw["release"]
    raw_output = Path(str(profile["paths"]["output_root"]))
    if not raw_output.is_absolute():
        raw_output = repo_root / raw_output
    variables = {key: value for key, value in os.environ.items()}
    variables.update(
        {
            "REPO_ROOT": str(repo_root),
            "RELEASE_CONFIG": str(path),
            "RELEASE_OUTPUT_ROOT": str(raw_output.resolve()),
            "RESOLVED_CONFIG_ROOT": str(raw_output.resolve() / "resolved_configs"),
        }
    )
    if route == "sources":
        # A leftover cache binding must fail even when the caller has a cache
        # environment variable set for an earlier audit.
        variables["TURNTAKING_CACHE_ROOT"] = str(raw_output.resolve() / ".unbound-cache-inputs")
        for key in ("artifacts", "commands"):
            profile.get(key, {}).pop("cache", None)
        profile["paths"].pop("cache_root", None)
    expanded = _walk(raw, lambda value: _expand_string(value, variables, strict=strict))
    release = expanded.get("release", {})
    if release.get("schema_version") != 1:
        raise ValueError("release.schema_version must equal 1")
    output_root = Path(str(release["paths"]["output_root"]))
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    release["paths"]["output_root"] = str(output_root.resolve())
    release["paths"]["repo_root"] = str(repo_root)
    return expanded


def source_products(release: Mapping[str, Any]) -> dict[str, list[str]]:
    manifest = release.get("products_manifest")
    if manifest is None:
        return {}
    path = Path(release["paths"]["repo_root"]) / manifest
    declarations = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _validate_stage_files(declarations, str(path))


def source_handoffs(release: Mapping[str, Any]) -> dict[str, list[str]]:
    """Files consumed by downstream stages that are outside the manuscript inventory."""
    declarations = _validate_stage_files(release.get("source_handoffs", {}), "release.source_handoffs")
    products = {name for names in source_products(release).values() for name in names}
    if products.intersection(name for names in declarations.values() for name in names):
        raise ValueError("Source handoffs must be separate from manuscript products")
    return declarations


def _validate_stage_files(declarations: Any, source: str) -> dict[str, list[str]]:
    if not isinstance(declarations, dict) or set(declarations) - set(STAGES):
        raise ValueError(f"Unknown stages in file manifest: {source}")
    files = [Path(name) for names in declarations.values() for name in names]
    if any(name.is_absolute() or ".." in name.parts or not name.parts for name in files):
        raise ValueError(f"Declared files must be relative to the output root: {source}")
    if len(files) != len(set(files)):
        raise ValueError(f"Every declared file must have one producing stage: {source}")
    return declarations


def _rewrite_string(value: str, rewrites: Sequence[tuple[str, str]]) -> str:
    for old, new in rewrites:
        if value == old or value.startswith(old.rstrip("/") + "/"):
            return new.rstrip("/") + value[len(old.rstrip("/")) :]
    return value


def _set_nested(mapping: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    current = mapping
    for key in keys[:-1]:
        child = current.get(key)
        if not isinstance(child, dict):
            child = {}
            current[key] = child
        current = child
    current[keys[-1]] = value


def _read_site_bindings(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != 1
        or not isinstance(value.get("config_overrides"), dict)
        or not isinstance(value.get("selection"), dict)
    ):
        raise ValueError(f"Invalid TURN site bindings: {path}")
    return value


def load_site_bindings(definition: Mapping[str, str]) -> dict[str, Any]:
    path = Path(definition["path"])
    if sha256_file(path) != definition["sha256"]:
        raise ValueError(f"TURN site bindings SHA-256 mismatch: {path}")
    return _read_site_bindings(path)


@lru_cache(maxsize=4)
def _load_selection(path: str, digest: str) -> dict[str, Any]:
    return load_site_bindings({"path": path, "sha256": digest})["selection"]


def site_selection(name: str) -> Any:
    """Read an approved recording selector from release preflight's site file."""
    path = os.environ.get("TURNTAKING_SITE_BINDINGS")
    digest = os.environ.get("TURNTAKING_SITE_BINDINGS_SHA256")
    if not path or not digest:
        raise ValueError("A verified TURN site bindings file is required for recording selection")
    return _load_selection(path, digest)[name]


def materialize_frozen_configs(config_path: Path, *, route: str | None = None) -> list[Path]:
    """Write portable copies of frozen YAMLs without modifying their originals."""
    config = load_release_config(config_path, route=route)
    release = config["release"]
    repo_root = Path(release["paths"]["repo_root"])
    output_root = Path(release["paths"]["output_root"])
    destination_root = output_root / "resolved_configs"
    rewrites = [
        (str(item["from"]), str(item["to"]))
        for item in release.get("path_rewrites", [])
    ]
    variables = {key: value for key, value in os.environ.items()}
    variables.update(
        {
            "REPO_ROOT": str(repo_root),
            "RELEASE_OUTPUT_ROOT": str(output_root),
            "RESOLVED_CONFIG_ROOT": str(destination_root),
        }
    )
    if route == "sources":
        variables["TURNTAKING_CACHE_ROOT"] = str(output_root / ".unbound-cache-inputs")
    overrides = release.get("config_overrides", {})
    definition = release.get("site_bindings")
    site_overrides = load_site_bindings(definition)["config_overrides"] if definition else {}
    if set(site_overrides) - set(release.get("frozen_configs", [])):
        raise ValueError("TURN site bindings refer to a configuration outside the release")
    written: list[Path] = []
    for relative in release.get("frozen_configs", []):
        source = repo_root / str(relative)
        if not source.is_file():
            raise FileNotFoundError(f"Frozen config is missing: {source}")
        value = yaml.safe_load(source.read_text(encoding="utf-8"))
        resolved = _walk(value, lambda text: _rewrite_string(text, rewrites))
        resolved = _walk(resolved, lambda text: _expand_string(text, variables, strict=True))
        local_overrides = {**overrides.get(str(relative), {}), **site_overrides.get(str(relative), {})}
        for dotted_key, override_value in local_overrides.items():
            expanded_override = _walk(
                override_value,
                lambda text: _expand_string(text, variables, strict=True),
            )
            _set_nested(resolved, str(dotted_key), expanded_override)
        destination = destination_root / str(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.suffix.lower() == ".json":
            destination.write_text(
                json.dumps(resolved, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        else:
            destination.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
        written.append(destination)
    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "release_config": str(Path(config_path).resolve()),
        "release_config_sha256": sha256_file(Path(config_path).resolve()),
        "files": [
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "source": str(repo_root / path.relative_to(destination_root)),
            }
            for path in written
        ],
        "statement": "Frozen source configs are unchanged; these are site-resolved execution copies.",
    }
    destination_root.mkdir(parents=True, exist_ok=True)
    (destination_root / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return written


def _artifact_path(item: Mapping[str, Any], release: Mapping[str, Any]) -> Path:
    path = Path(str(item["path"]))
    if not path.is_absolute():
        path = Path(release["paths"]["repo_root"]) / path
    return path.resolve()


def validate_artifacts(
    release: Mapping[str, Any], route: str, stage: str
) -> list[dict[str, Any]]:
    declarations = release.get("artifacts", {}).get(route, {}).get(stage, [])
    checks: list[dict[str, Any]] = []
    for item in declarations:
        path = _artifact_path(item, release)
        kind = str(item.get("kind", "file"))
        exists = path.is_file() if kind == "file" else path.is_dir()
        check: dict[str, Any] = {
            "name": str(item.get("name", path.name)),
            "path": str(path),
            "kind": kind,
            "exists": exists,
        }
        expected_hash = item.get("sha256")
        if exists and expected_hash and kind == "file":
            check["expected_sha256"] = str(expected_hash)
            check["actual_sha256"] = sha256_file(path)
            check["hash_matches"] = check["actual_sha256"] == check["expected_sha256"]
        checks.append(check)
    failures = [
        row
        for row in checks
        if not row["exists"] or row.get("hash_matches") is False
    ]
    if failures:
        raise RuntimeError(f"Release artifact validation failed for {route}/{stage}: {failures}")
    for item, check in zip(declarations, checks, strict=True):
        if item.get("schema") == "turn_acquisition_cohort_v1":
            check.update(validate_acquisition_cohort(Path(check["path"])))
    return checks


def _assert_path_isolation(release: Mapping[str, Any]) -> None:
    output = Path(release["paths"]["output_root"]).resolve()
    for key, value in release["paths"].items():
        if key in {"output_root", "repo_root"}:
            continue
        candidate = Path(str(value)).resolve()
        if output == candidate or output in candidate.parents or candidate in output.parents:
            raise ValueError(
                f"Release output/input overlap is prohibited: output={output}, {key}={candidate}"
            )


def _resolved_command(command: Sequence[str], release: Mapping[str, Any]) -> list[str]:
    variables = {
        "REPO_ROOT": str(release["paths"]["repo_root"]),
        "RELEASE_OUTPUT_ROOT": str(release["paths"]["output_root"]),
        "RESOLVED_CONFIG_ROOT": str(Path(release["paths"]["output_root"]) / "resolved_configs"),
    }
    return [_expand_string(str(part), variables, strict=True) for part in command]


def _assert_source_config_paths(release: Mapping[str, Any], configs: Sequence[str]) -> None:
    """Reject stand-alone analysis defaults that still name old results."""
    roots = release["paths"]
    repo = Path(roots["repo_root"])
    output = Path(roots["output_root"])
    private_inputs = [
        Path(roots[key]).absolute()
        for key in ("source_root", "pretrained_ica_root", "model_root")
        if key in roots
    ]
    old_results = (repo / "outputs", repo / "results", output / ".unbound-cache-inputs")
    materialized = set(configs)
    command_inputs = {
        part
        for commands in release.get("commands", {}).get("sources", {}).values()
        for command in commands
        for part in command if part in materialized
    }
    bad_paths: set[str] = set()
    checked_configs: set[str] = set()

    def check(value: str) -> str:
        if value in materialized and value not in checked_configs:
            command_inputs.add(value)
        if not value.startswith(("/", "~/", "./", "../", "outputs/", "results/")):
            return value
        path = Path(os.path.abspath(repo / Path(value).expanduser()))
        if path.is_relative_to(output) and not path.is_relative_to(old_results[-1]):
            return value
        if not any(path.is_relative_to(root) for root in old_results) and (
            path.is_relative_to(repo) or any(path.is_relative_to(root) for root in private_inputs)
        ):
            return value
        bad_paths.add(value)
        return value

    while command_inputs:
        path = command_inputs.pop()
        checked_configs.add(path)
        settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        # These paths name files inside pinned Git objects.
        for section in ("authoritative", "authoritative_step1"):
            settings.get(section, {}).pop("manifest_repository_path", None)
        _walk(settings, check)
    if bad_paths:
        details = "\n".join(f"  {path}" for path in sorted(bad_paths))
        raise RuntimeError(f"Source workflow has unbound or historical analysis paths:\n{details}")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _stage_products(
    output_root: Path, names: Sequence[str], stage: str
) -> list[dict[str, Any]]:
    missing = [name for name in names if not (output_root / name).is_file()]
    if missing:
        raise RuntimeError(f"Source stage {stage} did not produce: {', '.join(missing)}")
    for name in names:
        path = output_root / name
        if not path.resolve().is_relative_to(output_root) or path.stat().st_size == 0:
            raise RuntimeError(f"Invalid source product {stage}/{name}")
    return [
        {
            "path": name,
            "bytes": (output_root / name).stat().st_size,
            "sha256": sha256_file(output_root / name),
        }
        for name in names
    ]


def source_stage_record(output_root: Path, stage: str) -> dict[str, Any]:
    path = output_root / "workflow" / "sources" / f"{stage}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("route"), record.get("stage"), record.get("status")) != ("sources", stage, "passed"):
        raise ValueError(f"Invalid source stage verification record: {path}")
    return record


def verify_source_product(output_root: Path, stage: str, path: Path) -> str:
    relative = path.resolve().relative_to(output_root.resolve()).as_posix()
    record = source_stage_record(output_root, stage)
    records = [*record["products"], *record.get("handoffs", [])]
    declared = {row["path"]: row["sha256"] for row in records}
    actual = sha256_file(path)
    if declared.get(relative) != actual:
        raise ValueError(f"{path} does not match the verified source product of {stage}")
    return actual


def verify_resolved_config(output_root: Path, path: Path) -> str:
    root = (output_root / "resolved_configs").resolve()
    path = path.resolve()
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    declared = {row["path"]: row["sha256"] for row in manifest["files"]}
    if not path.is_relative_to(root) or str(path) not in declared:
        raise ValueError(f"Configuration is not a materialized release config: {path}")
    actual = sha256_file(path)
    if declared[str(path)] != actual:
        raise ValueError(f"Configuration changed after release preflight: {path}")
    return actual


def step1_epoch_directory(manifest: Mapping[str, Any]) -> Path:
    roots = manifest["authoritative_roots"]
    return Path(roots["main_epoch_files"]) if "main_epoch_files" in roots else Path(roots["main_epochs"]) / "epochs"


def _package_source_products(
    output_root: Path, declarations: Mapping[str, Sequence[str]]
) -> None:
    records = []
    for stage, names in declarations.items():
        if stage == "release":
            continue
        checks = _stage_products(output_root, names, stage)
        recorded = source_stage_record(output_root, stage)
        if recorded.get("products") != checks:
            raise RuntimeError(f"Manuscript products changed after stage validation: {stage}")
        records.extend(dict(row, stage=stage) for row in checks)
    _atomic_json(output_root / "MANUSCRIPT_PRODUCTS.json", {"route": "sources", "files": records})


def _stage_editorial(release: Mapping[str, Any]) -> None:
    definition = release["editorial"]
    manifest_path = Path(definition["manifest"])
    if sha256_file(manifest_path) != definition["manifest_sha256"]:
        raise ValueError(f"Editorial manifest hash mismatch: {manifest_path}")
    records = {
        item["path"]: item["sha256"]
        for item in json.loads(manifest_path.read_text(encoding="utf-8"))["artifacts"]
    }
    expected_names = definition["files"]
    if set(records) != set(expected_names):
        raise ValueError("Editorial manifest does not describe the requested artwork and tables")
    output_root = Path(release["paths"]["output_root"])
    for name in expected_names:
        source = manifest_path.parent / name
        if sha256_file(source) != records[name]:
            raise ValueError(f"Editorial file hash mismatch: {source}")
    for name, relative in expected_names.items():
        destination = output_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copyfile(manifest_path.parent / name, temporary)
        os.replace(temporary, destination)


def _stage_acquisition(checks: Sequence[Mapping[str, Any]], output_root: Path) -> None:
    approved = [check for check in checks if "approval_evidence_sha256" in check]
    if len(approved) != 1:
        raise RuntimeError("The acquisition stage requires one verified custodian approval")
    destination = output_root / "tables/acquisition_cohort.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    shutil.copyfile(approved[0]["path"], temporary)
    if sha256_file(temporary) != approved[0]["actual_sha256"]:
        raise RuntimeError("Acquisition record changed during copying")
    os.replace(temporary, destination)


def run_stage(config_path: Path, route: str, stage: str, output: Path) -> dict[str, Any]:
    if route not in ROUTES:
        raise ValueError(f"Unknown release route: {route}")
    if stage not in STAGES:
        raise ValueError(f"Unknown release stage: {stage}")
    config = load_release_config(config_path, route=route)
    release = config["release"]
    _assert_path_isolation(release)
    products = source_products(release) if route == "sources" else {}
    handoffs = source_handoffs(release) if route == "sources" else {}
    output_root = Path(release["paths"]["output_root"])
    checks = validate_artifacts(release, route, stage)
    materialized: list[str] = []
    if stage == "preflight":
        materialized = [str(path) for path in materialize_frozen_configs(config_path, route=route)]
        if route == "sources":
            _assert_source_config_paths(release, materialized)
    if route == "sources" and stage == "editorial":
        _stage_editorial(release)
    if route == "sources" and stage == "acquisition":
        _stage_acquisition(checks, output_root)
    commands = release.get("commands", {}).get(route, {}).get(stage, [])
    executed: list[list[str]] = []
    if commands:
        if route == "sources" and not release.get("execution", {}).get("allow_expensive", False):
            raise RuntimeError(
                "Source computation is disabled. Set release.execution.allow_expensive=true "
                "only for an intentional full reconstruction."
            )
        env = dict(os.environ)
        if definition := release.get("site_bindings"):
            env["TURNTAKING_SITE_BINDINGS"] = definition["path"]
            env["TURNTAKING_SITE_BINDINGS_SHA256"] = definition["sha256"]
        env["PYTHONPATH"] = str(Path(release["paths"]["repo_root"]) / "src") + os.pathsep + env.get("PYTHONPATH", "")
        env["TURNTAKING_SNAKEMAKE_CONFIG"] = str(
            Path(release["paths"]["output_root"])
            / "resolved_configs"
            / "configs"
            / "release_v1_legacy.yaml"
        )
        if route == "sources":
            env.pop("TURNTAKING_CACHE_ROOT", None)
            for variable, name in (
                ("MPLCONFIGDIR", "matplotlib"),
                ("NUMBA_CACHE_DIR", "numba"),
            ):
                env[variable] = str(output_root / ".runtime" / name)
            env["MNE_DONTWRITE_HOME"] = "true"
        for thread_variable in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            env[thread_variable] = str(release.get("execution", {}).get("numerical_threads", 1))
        for command in commands:
            argv = _resolved_command(command, release)
            if argv[0] == "python":
                argv[0] = sys.executable
            subprocess.run(argv, cwd=release["paths"]["repo_root"], env=env, check=True)
            executed.append(argv)
    if route == "sources" and stage == "release" and products:
        if "acquisition" in products:
            current = validate_artifacts(release, route, "acquisition")
            approved = source_stage_record(output_root, "acquisition")["checks"]
            if not current or current != approved:
                raise RuntimeError("Acquisition approval changed before release packaging")
        _package_source_products(output_root, products)
    record = {
        "status": "passed",
        "created_at": datetime.now(UTC).isoformat(),
        "route": route,
        "stage": stage,
        "release_config": str(Path(config_path).resolve()),
        "release_config_sha256": sha256_file(Path(config_path).resolve()),
        "checks": checks,
        "materialized_configs": materialized,
        "commands_executed": executed,
        "products": _stage_products(output_root, products.get(stage, []), stage),
        "handoffs": _stage_products(output_root, handoffs.get(stage, []), stage),
    }
    _atomic_json(output, record)
    return record
