from __future__ import annotations

import argparse
from pathlib import Path

from turntaking.cli.commands import preprocess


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
