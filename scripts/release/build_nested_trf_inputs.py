#!/usr/bin/env python3
"""Rebuild the target-independent nested TRF inputs from this checkout's cohort."""

from __future__ import annotations

from turntaking.release.contract import site_selection

import argparse
import json
import shutil
from pathlib import Path

from turntaking.revision_statistics import temporal_generalisation_full_cohort as full
from turntaking.revision_statistics import temporal_generalisation_pilot as pilot


def write_frozen_json(path: Path, payload: dict) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise RuntimeError(f"Frozen nested TRF inputs have changed: {path}")
        return
    pilot._atomic_json(path, payload)


def build(pilot_config: Path, full_config: Path) -> None:
    pilot_inputs = pilot.load_inputs(pilot_config)
    pilot_frozen = pilot_inputs.output_root / "frozen"
    if not (pilot_frozen / "preflight_summary.json").is_file():
        pilot.preflight(pilot_config)
    hashes = json.loads((pilot_frozen / "input_hashes.json").read_text(encoding="utf-8"))
    current_hashes = {
        "configuration": pilot._sha256_file(pilot_config),
        "paired_epochs_h5": pilot_inputs.cohort_manifest["expected_sha256"]["paired_epochs_h5"],
        "paired_event_metadata": pilot_inputs.cohort_manifest["expected_sha256"]["paired_event_metadata_csv"],
    }
    for name in ("cohort_manifest", "stream_a_config", "stream_a_execution_manifest",
                 "stream_a_fold_manifest", "stream_a_source_module"):
        current_hashes[name] = pilot._sha256_file(Path(pilot_inputs.config["paths"][name]))
    if current_hashes != hashes:
        raise RuntimeError("The pilot TRF input hashes changed after source preflight")

    pilot_subjects = pilot._selected_subjects(pilot_inputs)
    if set(pilot_subjects) != set(site_selection("duration_latency_pilot_participants")):
        raise ValueError(f"Pilot TRF participant selection changed: {pilot_subjects}")
    pilot_implementation = pilot._sha256_file(Path(pilot.__file__))
    write_frozen_json(
        pilot_frozen / "protocol_freeze.json",
        {
            "status": "frozen_target_independent_trf_cache",
            "implementation_sha256": pilot_implementation,
            "selected_participants": list(pilot_subjects),
            "configuration_sha256": hashes["configuration"],
        },
    )

    full_inputs = full.load_full_inputs(full_config)
    if not all(full._scientific_parity(full_inputs.config, pilot_inputs.config).values()):
        raise ValueError("Full-cohort TRF settings differ from the frozen pilot settings")
    selection = full._availability_selection(full_inputs)
    subjects = selection.loc[selection["decision"].eq("selected"), "subject_id"].tolist()
    full_frozen = full_inputs.output_root / "frozen"
    full_frozen.mkdir(parents=True, exist_ok=True)
    full_hashes = dict(
        hashes,
        configuration=pilot._sha256_file(full_config),
        pilot_configuration=hashes["configuration"],
        pilot_implementation=pilot_implementation,
        implementation=pilot._sha256_file(Path(full.__file__)),
    )
    write_frozen_json(full_frozen / "input_hashes.json", full_hashes)
    shutil.copyfile(full_config, full_frozen / "configuration.yaml")
    pilot._atomic_csv(full_frozen / "participant_selection.csv", selection)
    pilot._atomic_csv(
        full_frozen / "pilot_reuse_manifest.csv",
        selection.loc[selection["subject_id"].isin(pilot_subjects), ["subject_id"]].assign(
            source=str(pilot_inputs.output_root), role="same_build_target_independent_trf"
        ),
    )
    write_frozen_json(
        full_frozen / "observed_protocol.json",
        {
            "status": "frozen_target_independent_trf_cache",
            "participants": subjects,
            "configuration_sha256": full_hashes["configuration"],
        },
    )

    summaries = []
    for subject in subjects:
        source = pilot_inputs if subject in pilot_subjects else full_inputs
        summaries.append(pilot._build_subject_trf_cache(source, subject))
    pilot._atomic_json(
        full_inputs.output_root / "validation/trf_cache_verification.json",
        {
            "status": "nested_trf_input_build_complete",
            "participants": summaries,
            "legacy_decoder_models_and_nulls_run": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-config", required=True, type=Path)
    parser.add_argument("--full-config", required=True, type=Path)
    args = parser.parse_args()
    build(args.pilot_config, args.full_config)
