#!/usr/bin/env python3
"""Use the approved label builder with Step 1 products from the source build."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from turntaking.release.contract import verify_source_product
from turntaking.revision_statistics.original_decoding_trf_replication import freeze


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", required=True, type=Path)
    parser.add_argument("--label-config", required=True, type=Path)
    parser.add_argument("--decoder-config", required=True, type=Path)
    args = parser.parse_args()

    labels = yaml.safe_load(args.label_config.read_text(encoding="utf-8"))
    decoder = yaml.safe_load(args.decoder_config.read_text(encoding="utf-8"))
    location = Path(labels["paths"]["cohort_manifest"])
    cohort = yaml.safe_load(location.read_text(encoding="utf-8"))
    hashes = {"cohort_manifest": verify_source_product(args.release_root, "epochs", location)}
    for key in ("paired_epochs_h5", "paired_event_metadata_csv"):
        hashes[key] = verify_source_product(args.release_root, "epochs", Path(cohort["paths"][key]))
    decoder["paths"]["expected_sha256"] = hashes.copy()
    hashes["step1_manifest"] = verify_source_product(
        args.release_root, "step1", Path(labels["paths"]["step1_manifest"])
    )
    labels["paths"]["expected_sha256"] = hashes
    verify_source_product(args.release_root, "step1", Path(labels["paths"]["decoder_cache_manifest"]))

    output = Path(labels["paths"]["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    label_config = output / "label_configuration.yaml"
    label_config.write_text(yaml.safe_dump(labels, sort_keys=False), encoding="utf-8")
    (output / "run_heldout_configuration.yaml").write_text(
        yaml.safe_dump(decoder, sort_keys=False), encoding="utf-8"
    )
    freeze(label_config, labels)
