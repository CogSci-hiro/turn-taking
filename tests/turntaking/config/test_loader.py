from __future__ import annotations

"""Tests for strict YAML-to-dataclass config loading."""

from pathlib import Path

import pytest
import yaml

from turntaking.config.loader import load_config, load_raw_config


def _valid_config_dict() -> dict:
    return {
        "io": {
            "epoch_dir": "/data/epochs",
            "epoch_pattern": "{subject}_task-{task}_run-{run}_epochs-epo.fif",
            "out_dir": "/data/out",
        },
        "dataset": {
            "subjects": {"mode": "from_epochs", "exclude": ["sub-001"], "include": []},
            "tasks": ["conversation"],
            "runs": [1, 2],
            "invalid_subject_run": [["sub-004", "1"]],
        },
        "constraints": {
            "min_latency": -1.0,
            "max_latency": 1.0,
            "min_response_duration": 0.01,
        },
        "analysis": {
            "contrasts": ["duration", "latency"],
            "bands": ["alpha"],
            "erp": {
                "left_margin": 0.2,
                "right_margin": 0.5,
                "sfreq": 512,
                "n_permutations": 10,
                "stats_method": "tfce",
                "threshold": None,
                "tfce": {"start": 0.0, "step": 0.25, "h_power": 2.0, "e_power": 0.5},
            },
            "tfr": {
                "left_margin": 0.2,
                "right_margin": 0.5,
                "method": "hilbert",
                "sfreq": 128,
                "n_permutations": 10,
                "stats_method": "cluster",
                "threshold": None,
            },
            "mixed": {
                "tw1": [-1.3, -0.8],
                "tw2": [-0.7, 0.0],
                "baseline": [-2.0, 0.0],
                "selection": {
                    "min_latency": 0.05,
                    "max_latency": 2.0,
                    "min_self_duration": 0.10,
                },
            },
            "decoding": {
                "sfreq": 64,
                "n_splits": 10,
                "stats_method": "cluster",
                "cluster_tmin_s": -2.0,
                "cluster_tmax_s": 0.0,
            },
        },
        "execution": {
            "threads_light": 1,
            "threads_heavy": 4,
            "mem_mb_light": 512,
            "mem_mb_heavy": 4096,
        },
        "viz": {
            "erp_timecourse": {
                "duration_long_fif": "/out/a.fif",
                "duration_short_fif": "/out/b.fif",
                "latency_fast_fif": "/out/c.fif",
                "latency_slow_fif": "/out/d.fif",
                "out_base": "/out/fig.tif",
                "xlim_ms": [-1500, 500],
                "ylim_uv": [-2.8, 1.9],
            },
            "behavior": {
                "duration_offsets_csv": "/out/duration_offsets.csv",
                "latency_offsets_csv": "/out/latency_offsets.csv",
                "turn_table_csv": "/out/turn_table.csv",
                "out_base": "/out/behavior",
                "n_bins": 100,
            },
            "decoding": {
                "out_base": "/out/decoding",
                "p_threshold": 0.05,
                "figure_profile": "jneuro_2col",
                "ymax": 0.65,
                "lim": 0.04,
            },
            "erp_topo": {
                "duration_cluster_hdf5": "/out/duration_cluster.h5",
                "latency_cluster_hdf5": "/out/latency_cluster.h5",
                "info_source_fif": "/out/info.fif",
                "out_duration": "/out/duration.tif",
                "out_latency": "/out/latency.tif",
                "tmin_s": -2.0,
                "tmax_s": 0.0,
                "step_ms": 100,
            },
            "erp_topomaps": {
                "template_svg": "workflow/templates/ERP-timeline.svg",
                "parts_dir": "workflow/results/parts_erp_topomaps",
                "out_svg": "workflow/results/F_erp_topomaps.svg",
                "info_source_fif": "/out/info.fif",
                "duration_cluster_hdf5": "/out/duration_cluster.h5",
                "latency_cluster_hdf5": "/out/latency_cluster.h5",
            },
            "tfr_topomaps": {
                "template_svg": "workflow/templates/TF-timeline.svg",
                "parts_dir": "workflow/results/parts_tfr_topomaps",
                "out_svg": "workflow/results/F_tfr_topomaps.svg",
                "info_source_fif": "/out/info.fif",
                "alpha_cluster_hdf5": "/out/alpha_cluster.h5",
                "beta_cluster_hdf5": "/out/beta_cluster.h5",
            },
        },
    }


def _write_yaml(path: Path, payload: dict) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def test_load_config_parses_types_and_nested_sections(tmp_path):
    """Validates full schema parsing so CLI/analysis layers can rely on typed config objects."""
    cfg_path = tmp_path / "config.yaml"
    _write_yaml(cfg_path, _valid_config_dict())
    cfg = load_config(cfg_path)

    assert cfg.dataset.subjects.mode == "from_epochs"
    assert cfg.dataset.runs == [1, 2]
    assert cfg.dataset.invalid_subject_run == [("sub-004", "1")]
    assert cfg.analysis.decoding.sfreq == 64
    assert cfg.analysis.erp.stats_method == "tfce"
    assert cfg.analysis.erp.tfce.step == 0.25
    assert cfg.analysis.decoding.stats_method == "cluster"
    assert cfg.analysis.decoding.cluster_tmin_s == -2.0
    assert cfg.analysis.decoding.cluster_tmax_s == 0.0
    assert cfg.viz.erp_topomaps.n_latency_maps == 3
    assert cfg.io.epoch_dir == Path("/data/epochs")


def test_load_config_rejects_non_mapping_yaml_root(tmp_path):
    """Defends against malformed YAML roots that cannot be interpreted as configuration mappings."""
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text("- a\n- b\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Config file must be a YAML mapping"):
        load_config(cfg_path)


def test_load_config_rejects_invalid_subject_mode(tmp_path):
    """Ensures subject-mode validation prevents unsupported selection behavior."""
    payload = _valid_config_dict()
    payload["dataset"]["subjects"]["mode"] = "invalid"
    cfg_path = tmp_path / "bad_mode.yaml"
    _write_yaml(cfg_path, payload)

    with pytest.raises(ValueError, match="dataset.subjects.mode"):
        load_config(cfg_path)


def test_load_config_rejects_missing_required_key(tmp_path):
    """Checks strict required-key enforcement to fail fast on incomplete configs."""
    payload = _valid_config_dict()
    del payload["analysis"]["erp"]["sfreq"]
    cfg_path = tmp_path / "missing_key.yaml"
    _write_yaml(cfg_path, payload)

    with pytest.raises(KeyError, match="Missing required key 'sfreq'"):
        load_config(cfg_path)


def test_load_config_rejects_invalid_stats_method(tmp_path):
    """Prevents unsupported stats mode names from silently falling through to cluster code."""
    payload = _valid_config_dict()
    payload["analysis"]["erp"]["stats_method"] = "bogus"
    cfg_path = tmp_path / "bad_stats_method.yaml"
    _write_yaml(cfg_path, payload)

    with pytest.raises(ValueError, match="analysis\\.erp\\.stats_method"):
        load_config(cfg_path)


def test_load_raw_config_merges_modular_fragments(tmp_path):
    """Allows config consumers to read a split config tree through the same entrypoint."""
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "io": {"epoch_pattern": "{subject}_task-{task}_run-{run}_epochs-epo.fif"},
                "analysis": {"contrasts": ["duration", "latency"], "bands": ["alpha"]},
                "execution": {
                    "threads_light": 1,
                    "threads_heavy": 4,
                    "mem_mb_light": 512,
                    "mem_mb_heavy": 4096,
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "paths.yaml").write_text(
        yaml.safe_dump({"paths": {"out_dir": "/data/out", "bids_root": "/data/bids"}}, sort_keys=False),
        encoding="utf-8",
    )
    (tmp_path / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "dataset": {
                    "subjects": {"mode": "from_epochs", "exclude": ["sub-001"], "include": []},
                    "tasks": ["conversation"],
                    "runs": [1, 2],
                    "invalid_subject_run": [["sub-004", "1"]],
                },
                "constraints": {
                    "min_latency": -1.0,
                    "max_latency": 1.0,
                    "min_response_duration": 0.01,
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "erp.yaml").write_text(
        yaml.safe_dump(
            {"analysis": {"erp": {"left_margin": 0.2, "right_margin": 0.5, "sfreq": 512, "n_permutations": 10}}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "tfr.yaml").write_text(
        yaml.safe_dump(
            {
                "analysis": {
                    "tfr": {
                        "left_margin": 0.2,
                        "right_margin": 0.5,
                        "method": "hilbert",
                        "sfreq": 128,
                        "n_permutations": 10,
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "mixed.yaml").write_text(
        yaml.safe_dump(
            {
                "analysis": {
                    "mixed": {
                        "tw1": [-1.3, -0.8],
                        "tw2": [-0.7, 0.0],
                        "baseline": [-2.0, 0.0],
                        "selection": {
                            "min_latency": 0.05,
                            "max_latency": 2.0,
                            "min_self_duration": 0.10,
                        },
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / "decoding.yaml").write_text(
        yaml.safe_dump({"analysis": {"decoding": {"sfreq": 64, "n_splits": 10}}}, sort_keys=False),
        encoding="utf-8",
    )
    (tmp_path / "viz.yaml").write_text(
        yaml.safe_dump(
            {
                "viz": {
                    "erp_timecourse": {"xlim_ms": [-1500, 500], "ylim_uv": [-2.8, 1.9]},
                    "behavior": {"n_bins": 100},
                    "erp_topo": {"tmin_s": -2.0, "tmax_s": 0.0, "step_ms": 100},
                    "decoding": {},
                    "erp_topomaps": {"template_svg": "workflow/templates/ERP-timeline.svg"},
                    "tfr_topomaps": {"template_svg": "workflow/templates/TF-timeline.svg"},
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    raw = load_raw_config(tmp_path / "config.yaml")

    assert raw["io"]["out_dir"] == "/data/out"
    assert raw["io"]["epoch_dir"] == "/data/out/epochs"
    assert raw["paths"]["beh_dir"] == "/data/out/beh"
    assert raw["analysis"]["erp"]["sfreq"] == 512
