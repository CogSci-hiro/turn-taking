"""Validate the custodian-approved aggregate acquisition record for TURN v1."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import date
from pathlib import Path
from typing import Any


COUNT_FIELDS = {
    "recruitment": ("participants_enrolled", "dyads_enrolled", "demographics_n", "male_n", "left_handed_n"),
    "acquisition": ("eeg_participants", "eeg_dyads", "audio_participants", "audio_dyads"),
    "protocol": (
        "eeg_channels", "emg_channels", "eeg_sampling_hz", "audio_sampling_hz",
        "audio_bit_depth", "conversation_blocks", "conversation_block_seconds",
        "rest_block_seconds",
    ),
}


def _read_record(path: Path) -> tuple[dict[str, Any], str]:
    def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f"Duplicate acquisition field: {key}")
            fields[key] = value
        return fields

    raw = path.read_bytes()
    value = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(value, dict) or type(value.get("schema_version")) is not int or value["schema_version"] != 1:
        raise ValueError("Acquisition record requires schema_version 1")
    return value, hashlib.sha256(raw).hexdigest()


def validate_acquisition_cohort(path: Path) -> dict[str, str]:
    value, digest = _read_record(path)
    approval = value.get("approval", {})
    if not isinstance(approval, dict) or approval.get("status") != "approved":
        raise ValueError("Acquisition cohort requires documented custodian approval")
    try:
        if not isinstance(approval["custodian"], str) or not approval["custodian"].strip():
            raise ValueError("A named acquisition custodian is required")
        date.fromisoformat(approval["approved_on"])
        evidence = Path(approval["evidence_file"])
        if evidence.is_absolute() or ".." in evidence.parts or not evidence.parts:
            raise ValueError("Acquisition approval evidence must be a site-relative file")
        evidence = path.parent / evidence
        approved_hash = approval["evidence_sha256"]
        if (
            evidence.resolve() == path.resolve()
            or not re.fullmatch(r"[a-f0-9]{64}", approved_hash)
            or hashlib.sha256(evidence.read_bytes()).hexdigest() != approved_hash
        ):
            raise ValueError("Acquisition approval evidence does not match its SHA-256")

        for group, fields in COUNT_FIELDS.items():
            for name in fields:
                cell = value[group][name]
                if type(cell) is not int or cell < 0:
                    raise ValueError(f"{group}.{name} requires a non-negative integer")
        recruitment, acquisition, protocol = (value[group] for group in COUNT_FIELDS)
        enrolled = recruitment["participants_enrolled"]
        dyads = recruitment["dyads_enrolled"]
        demographics_n = recruitment["demographics_n"]
        if not (0 < dyads <= enrolled <= 2 * dyads and 0 < demographics_n <= enrolled):
            raise ValueError("Recruitment counts are inconsistent")
        for field in ("male_n", "left_handed_n"):
            if recruitment[field] > demographics_n:
                raise ValueError(f"{field} exceeds the demographic denominator")
        for field in ("age_mean_years", "age_sd_years", "compensation_amount"):
            number = recruitment[field]
            if type(number) not in (int, float) or not math.isfinite(number) or number < 0:
                raise ValueError(f"Invalid recruitment.{field}")
        if not re.fullmatch(r"[A-Z]{3}", recruitment["compensation_currency"]):
            raise ValueError("Compensation currency must be a three-letter code")
        for modality in ("eeg", "audio"):
            n = acquisition[f"{modality}_participants"]
            pairs = acquisition[f"{modality}_dyads"]
            if not (0 < pairs <= min(dyads, n) and n <= min(enrolled, 2 * pairs)):
                raise ValueError(f"Inconsistent recorded counts for {modality}")
        exclusions = acquisition["recording_exclusions"]
        if not isinstance(exclusions, list) or not all(isinstance(item, dict) for item in exclusions):
            raise ValueError("Supply the recording exclusions as a list, possibly empty")
        for item in exclusions:
            if (
                item["modality"] not in {"eeg", "audio", "both"}
                or type(item["participants"]) is not int
                or not 1 <= item["participants"] <= enrolled
                or not isinstance(item["reason"], str)
                or not item["reason"].strip()
            ):
                raise ValueError("Invalid acquisition exclusion")
        if any(protocol[key] <= 0 for key in COUNT_FIELDS["protocol"]):
            raise ValueError("Acquisition protocol settings must be positive")
        for group, field in (
            ("recruitment", "eligibility_consent_and_ethics"),
            ("acquisition", "scope_and_missing_recordings"),
            ("protocol", "equipment_task_and_recording"),
        ):
            if not isinstance(value[group][field], str) or not value[group][field].strip():
                raise ValueError(f"Missing acquisition narrative field {group}.{field}")
        for group in COUNT_FIELDS:
            if not isinstance(value["sources"][group], str) or not value["sources"][group].strip():
                raise ValueError(f"Missing provenance for {group}")
        payload = {key: value[key] for key in (*COUNT_FIELDS, "sources")}
        payload_bytes = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        if hashlib.sha256(payload_bytes).hexdigest() != approval["approved_payload_sha256"]:
            raise ValueError("Acquisition fields differ from the approved payload SHA-256")
    except (KeyError, TypeError) as error:
        raise ValueError(f"Missing or malformed acquisition field: {error}") from error
    return {
        "actual_sha256": digest,
        "approval_evidence_sha256": approved_hash,
        "approval_custodian": approval["custodian"],
        "approved_on": approval["approved_on"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate_acquisition_cohort(args.record), indent=2))


if __name__ == "__main__":
    main()
