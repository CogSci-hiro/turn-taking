from __future__ import annotations

import argparse
from pathlib import Path

from turntaking.cli.commands import preprocess
from turntaking.cli.main import main


def test_downsample_cli_accepts_a_preprocessing_only_config(tmp_path, monkeypatch):
    config = tmp_path / "preprocess.yaml"
    config.write_text("preprocessing:\n  eeg: {target_sfreq_hz: 512, montage: biosemi64}\n")
    calls = []
    monkeypatch.setattr(preprocess, "downsample_edf_to_fif", lambda **kwargs: calls.append(kwargs))
    main([
        "preprocess", "--config", str(config), "downsample",
        "--in-edf", str(tmp_path / "input.edf"),
        "--channels", str(tmp_path / "channels.tsv"),
        "--out", str(tmp_path / "output.fif"),
    ])
    assert len(calls) == 1
    assert calls[0]["target_sfreq_hz"] == 512
    assert calls[0]["input_edf_path"] == tmp_path / "input.edf"


def _epoch_args(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "config": "configs/preproc.yaml",
        "preprocess_step": "epoch",
        "raw": "/tmp/raw.fif",
        "events": "/tmp/events.npy",
        "metadata": "/tmp/metadata.tsv",
        "tmin": None,
        "tmax": None,
        "detrend": None,
        "baseline": None,
        "baseline_start": None,
        "baseline_end": None,
        "reject_by_annotation": None,
        "out": "/tmp/out-epo.fif",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_epoch_uses_config_baseline_toggle_false(monkeypatch):
    calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        preprocess,
        "load_raw_config",
        lambda _path: {
            "preprocessing": {
                "epoching": {
                    "tmin_s": -2.2,
                    "tmax_s": 0.5,
                    "detrend": 1,
                    "baseline": False,
                    "baseline_start_s": -2.2,
                    "baseline_end_s": 0.5,
                    "reject_by_annotation": False,
                }
            }
        },
    )
    monkeypatch.setattr(preprocess, "make_epochs_fif_to_fif", lambda **kwargs: calls.append(kwargs))

    preprocess.run(_epoch_args(), cfg=None)

    assert len(calls) == 1
    assert calls[0]["baseline"] is None


def test_epoch_defaults_to_no_baseline_when_only_deferred_flags_exist(monkeypatch):
    calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        preprocess,
        "load_raw_config",
        lambda _path: {
            "preprocessing": {
                "epoching": {
                    "tmin_s": -2.2,
                    "tmax_s": 0.5,
                    "detrend": 1,
                    "baseline_erp": True,
                    "baseline_decoding": False,
                    "baseline_start_s": -2.2,
                    "baseline_end_s": 0.5,
                    "reject_by_annotation": False,
                }
            }
        },
    )
    monkeypatch.setattr(preprocess, "make_epochs_fif_to_fif", lambda **kwargs: calls.append(kwargs))

    preprocess.run(_epoch_args(), cfg=None)

    assert len(calls) == 1
    assert calls[0]["baseline"] is None


def test_epoch_uses_config_baseline_toggle_true(monkeypatch):
    calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        preprocess,
        "load_raw_config",
        lambda _path: {
            "preprocessing": {
                "epoching": {
                    "tmin_s": -2.2,
                    "tmax_s": 0.5,
                    "detrend": 1,
                    "baseline": True,
                    "baseline_start_s": -2.2,
                    "baseline_end_s": 0.5,
                    "reject_by_annotation": False,
                }
            }
        },
    )
    monkeypatch.setattr(preprocess, "make_epochs_fif_to_fif", lambda **kwargs: calls.append(kwargs))

    preprocess.run(_epoch_args(), cfg=None)

    assert len(calls) == 1
    assert calls[0]["baseline"] == (-2.2, 0.5)


def test_epoch_cli_flag_overrides_config_baseline_toggle(monkeypatch):
    calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        preprocess,
        "load_raw_config",
        lambda _path: {
            "preprocessing": {
                "epoching": {
                    "tmin_s": -2.2,
                    "tmax_s": 0.5,
                    "detrend": 1,
                    "baseline": True,
                    "baseline_start_s": -2.2,
                    "baseline_end_s": 0.5,
                    "reject_by_annotation": False,
                }
            }
        },
    )
    monkeypatch.setattr(preprocess, "make_epochs_fif_to_fif", lambda **kwargs: calls.append(kwargs))

    preprocess.run(_epoch_args(baseline=False), cfg=None)

    assert len(calls) == 1
    assert calls[0]["baseline"] is None
    assert calls[0]["raw_fif_path"] == Path("/tmp/raw.fif")
