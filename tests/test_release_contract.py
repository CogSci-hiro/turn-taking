from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from turntaking.release.contract import load_release_config, materialize_frozen_configs, run_stage, sha256_file


def write_config(root: Path, *, output: Path, cache: Path, allow_expensive: bool = False) -> Path:
    configs = root / "configs"
    configs.mkdir(parents=True)
    (configs / "frozen.yaml").write_text("path: /old/cache/input.txt\n", encoding="utf-8")
    value = {
        "release": {
            "schema_version": 1,
            "paths": {
                "output_root": str(output),
                "cache_root": str(cache),
            },
            "execution": {"allow_expensive": allow_expensive},
            "path_rewrites": [{"from": "/old/cache", "to": str(cache)}],
            "frozen_configs": ["configs/frozen.yaml"],
            "artifacts": {
                "cache": {
                    "preflight": [{"name": "input", "path": str(cache / "input.txt"), "kind": "file"}],
                    "release": [],
                },
                "sources": {"preflight": [], "features": []},
            },
            "commands": {"cache": {}, "sources": {"features": [["python", "-c", "print('x')"]]}},
        }
    }
    path = configs / "release_v1.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    return path


def test_cache_stage_and_materialized_config(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "input.txt").write_text("verified\n", encoding="utf-8")
    config = write_config(tmp_path, output=tmp_path / "release", cache=cache)
    marker = tmp_path / "release" / "preflight.json"
    record = run_stage(config, "cache", "preflight", marker)
    assert record["status"] == "passed"
    assert marker.is_file()
    resolved = tmp_path / "release" / "resolved_configs" / "configs" / "frozen.yaml"
    assert yaml.safe_load(resolved.read_text())["path"] == str(cache / "input.txt")


def test_s2_materialized_config_uses_verified_source_metadata(tmp_path: Path) -> None:
    from turntaking.revision.supplementary_figure_s2_conversational_state_sensitivity import (
        _load_plotting_config,
    )

    root = tmp_path / "release"
    step1 = root / "step1_input_freeze/v1/authoritative_input_manifest.json"
    metadata = root / "upstream/epochs/v1/paired_event_metadata.csv"
    receipts = root / "workflow/sources"
    receipts.mkdir(parents=True)
    for stage, product in (("step1", step1), ("epochs", metadata)):
        product.parent.mkdir(parents=True)
        product.write_text(stage, encoding="utf-8")
        receipt = {
            "route": "sources", "stage": stage, "status": "passed",
            "products": [{"path": product.relative_to(root).as_posix(), "sha256": sha256_file(product)}],
        }
        (receipts / f"{stage}.json").write_text(json.dumps(receipt), encoding="utf-8")
    resolved = root / "resolved_configs"
    config_path = resolved / "configs/revision/s2.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(yaml.safe_dump({
        "paths": {"step1_manifest": str(step1), "paired_metadata": str(metadata)},
        "verified_sha256": {"step1_manifest": "archived", "paired_metadata": "archived"},
    }), encoding="utf-8")
    (resolved / "MANIFEST.json").write_text(json.dumps({
        "files": [{"path": str(config_path), "sha256": sha256_file(config_path)}],
    }), encoding="utf-8")

    assert _load_plotting_config(config_path)["verified_sha256"] == {
        "step1_manifest": sha256_file(step1), "paired_metadata": sha256_file(metadata),
    }
    metadata.write_text("changed after verification", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match the verified source product of epochs"):
        _load_plotting_config(config_path)


def test_output_input_overlap_fails_closed(tmp_path: Path) -> None:
    cache = tmp_path / "release" / "cache"
    cache.mkdir(parents=True)
    (cache / "input.txt").write_text("x\n", encoding="utf-8")
    config = write_config(tmp_path, output=tmp_path / "release", cache=cache)
    with pytest.raises(ValueError, match="overlap"):
        run_stage(config, "cache", "preflight", tmp_path / "marker.json")


def test_source_execution_requires_explicit_enable(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "input.txt").write_text("x\n", encoding="utf-8")
    config = write_config(tmp_path, output=tmp_path / "release", cache=cache)
    with pytest.raises(RuntimeError, match="disabled"):
        run_stage(config, "sources", "features", tmp_path / "marker.json")


def test_source_preflight_rejects_an_inherited_cache_path(tmp_path: Path, monkeypatch) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "input.txt").write_text("unavailable to the source build\n")
    output = tmp_path / "release"
    config = write_config(tmp_path, output=output, cache=cache)
    value = yaml.safe_load(config.read_text())
    release = value["release"]
    release["path_rewrites"] = [{"from": "/old/cache", "to": "${TURNTAKING_CACHE_ROOT}"}]
    release["commands"]["sources"]["features"] = [
        ["python", "generate.py", "--config", "${RESOLVED_CONFIG_ROOT}/configs/frozen.yaml"]
    ]
    config.write_text(yaml.safe_dump(value))
    monkeypatch.setenv("TURNTAKING_CACHE_ROOT", str(cache))
    with pytest.raises(RuntimeError, match=r"unbound-cache-inputs/input\.txt"):
        run_stage(config, "sources", "preflight", output / "preflight.json")
    assert not (output / "preflight.json").exists()


def test_source_stage_requires_the_declared_manuscript_file(tmp_path: Path) -> None:
    output = tmp_path / "release"
    config = write_config(tmp_path, output=output, cache=tmp_path / "saved", allow_expensive=True)
    value = yaml.safe_load(config.read_text())
    value["release"]["products_manifest"] = "configs/products.yaml"
    config.write_text(yaml.safe_dump(value))
    (config.parent / "products.yaml").write_text("features: [features.tsv]\n")
    marker = output / "features.json"
    with pytest.raises(RuntimeError, match="did not produce: features.tsv"):
        run_stage(config, "sources", "features", marker)
    assert not marker.exists()


def test_load_release_config_sets_repo_root(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "input.txt").write_text("x\n", encoding="utf-8")
    config = write_config(tmp_path, output=tmp_path / "release", cache=cache)
    loaded = load_release_config(config)
    assert loaded["release"]["paths"]["repo_root"] == str(tmp_path)
    assert materialize_frozen_configs(config)


def test_json_configs_remain_json_and_receive_overrides(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "input.txt").write_text("x\n", encoding="utf-8")
    config = write_config(tmp_path, output=tmp_path / "release", cache=cache)
    frozen = tmp_path / "configs" / "frozen.json"
    frozen.write_text(json.dumps({"paths": {"output": "/old/cache/old"}}), encoding="utf-8")
    value = yaml.safe_load(config.read_text())
    value["release"]["frozen_configs"] = ["configs/frozen.json"]
    value["release"]["config_overrides"] = {
        "configs/frozen.json": {"paths.output": str(tmp_path / "release" / "new")}
    }
    config.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    destination = materialize_frozen_configs(config)[0]
    assert json.loads(destination.read_text())["paths"]["output"].endswith("release/new")


def test_public_manuscript_figure_routes() -> None:
    root = Path(__file__).resolve().parents[1]
    profile = yaml.safe_load((root / "configs/release_v1.yaml").read_text())["release"]
    figures = yaml.safe_load((root / profile["products_manifest"]).read_text())["figures"]
    main = {
        "F3_behavior_histograms_self_speech_act_v2",
        "Figure_4_pre_review_TRF_adjusted_v1",
        "Figure_5_self_speech_act_voltage_followup_v4_requested_times",
        "Figure_6_duration_association_alternatives_v1",
        "Figure_7_run_heldout_duration_latency_PuOr_r",
    }
    assert main <= {Path(name).stem for name in figures}
    supplementary = [Path(name).name for name in figures if Path(name).suffix == ".png" and "Supplementary_Figure_" in name]
    assert len(supplementary) == 6
    assert {name.split("_")[2] for name in supplementary} == {f"S{n}" for n in range(1, 7)}
    assert next(name for name in supplementary if "_S6_" in name) == "Supplementary_Figure_S6_decoding_sensitivity_v1.png"
    additional = profile["source_handoffs"]["additional_figures"]
    assert all(name.startswith("figures/additional/alpha_beta_predictive/") for name in additional)
    assert not set(figures).intersection(additional)
    source_figures = profile["commands"]["sources"]["figures"]
    assert [command for command in source_figures if any("self_speech_act_voltage_followup" in arg for arg in command)]
    assert profile["default_route"] == "sources"


def test_site_bindings_are_pinned(tmp_path: Path) -> None:
    from turntaking.release.contract import load_site_bindings, sha256_file

    path = tmp_path / "bindings.json"
    path.write_text('{"schema_version": 1, "config_overrides": {}, "selection": {}}')
    item = {"path": str(path), "sha256": sha256_file(path)}
    assert load_site_bindings(item)["selection"] == {}
    path.write_text('{"schema_version": 1, "config_overrides": {}, "selection": {"example": "changed"}}')
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_site_bindings(item)
