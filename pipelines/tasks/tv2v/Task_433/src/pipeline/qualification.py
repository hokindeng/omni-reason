"""Source-bound engineering eligibility, separate from human Gate B review.

A matching digest proves record identity, not visual legibility. PASS records
must come from actual inspection of the bound Input frames; never synthesize
PASS from bbox size, track duration, official labels, or a codec oracle.
"""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from .config import PROMPT

POLICY = "task433-window-jersey-evidence/1"
# Remains unsealed until genuine per-window evidence has been inspected.
QUALIFICATION_SHA256: str | None = None
QUALIFICATION_PATH = Path(__file__).resolve().parents[2] / "source_manifests/window_qualification.json"

class QualificationError(ValueError):
    pass

def candidate_sha256(candidate):
    return hashlib.sha256(json.dumps(dict(candidate), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def read_qualification(catalog_path: Path | None = None, catalog_sha256: str | None = None):
    if catalog_path is None and catalog_sha256 is None:
        if QUALIFICATION_SHA256 is None:
            raise QualificationError("WINDOW_QUALIFICATION_UNSEALED: supply an inspected six-second catalog")
        catalog_path, catalog_sha256 = QUALIFICATION_PATH, QUALIFICATION_SHA256
    if catalog_path is None or catalog_sha256 is None:
        raise QualificationError("WINDOW_QUALIFICATION_REQUIRES_PATH_AND_SHA256")
    if not isinstance(catalog_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", catalog_sha256) is None:
        raise QualificationError("WINDOW_QUALIFICATION_INVALID_SHA256")
    payload = Path(catalog_path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != catalog_sha256:
        raise QualificationError("WINDOW_QUALIFICATION_DIGEST_MISMATCH")
    result = json.loads(payload)
    if result.get("policy") != POLICY or result.get("prompt_sha256") != hashlib.sha256(PROMPT.encode()).hexdigest():
        raise QualificationError("WINDOW_QUALIFICATION_POLICY_OR_PROMPT_MISMATCH")
    if not isinstance(result.get("windows"), dict):
        raise QualificationError("WINDOW_QUALIFICATION_INVALID_RECORDS")
    return result["windows"]

def require_qualified_window(window, records):
    """Reject the entire window before writing any sample; never edit Target.

    Witness frame indices are zero-based within the 150-frame Input. Each
    non-null (display ID, jersey) pair needs an actual in-window observation.
    The sealed inspection record is trusted for the visual reading; this
    function verifies its binding and completeness, not OCR accuracy.
    """
    if window.input_frame_bytes or window.input_frame_relative_paths or window.context_people:
        raise QualificationError("SYNCHRONIZED_INPUT_REQUIRED")
    candidate = window.candidate
    record = records.get(candidate["logical_source_id"])
    if not isinstance(record, dict):
        raise QualificationError("WINDOW_QUALIFICATION_MISSING")
    if record.get("candidate_sha256") != candidate_sha256(candidate):
        raise QualificationError("WINDOW_QUALIFICATION_SOURCE_MISMATCH")
    if record.get("status") != "PASS":
        raise QualificationError("WINDOW_QUALIFICATION_NOT_PASS")
    if not isinstance(record.get("inspection_note"), str) or not record["inspection_note"].strip():
        raise QualificationError("WINDOW_QUALIFICATION_INSPECTION_MISSING")
    required = {(row["display_id"], row["jersey"]) for frame in window.public_frames
                for row in frame if row["jersey"] is not None}
    witnesses = record.get("jersey_evidence")
    if not isinstance(witnesses, list):
        raise QualificationError("WINDOW_QUALIFICATION_WITNESSES_MISSING")
    covered = set()
    for witness in witnesses:
        if not isinstance(witness, dict):
            raise QualificationError("WINDOW_QUALIFICATION_INVALID_WITNESS")
        frame = witness.get("frame_index")
        display = witness.get("display_id")
        number = witness.get("observed_jersey")
        if type(frame) is not int or not 0 <= frame < len(window.public_frames) or type(display) is not int or not isinstance(number, str):
            raise QualificationError("WINDOW_QUALIFICATION_INVALID_WITNESS")
        pair = (display, number)
        if pair not in required or not any((row["display_id"], row["jersey"]) == pair for row in window.public_frames[frame]):
            raise QualificationError("WINDOW_QUALIFICATION_WRONG_PERSON_OR_NUMBER")
        if witness.get("frame_sha256") != window.frame_sha256[frame]:
            raise QualificationError("WINDOW_QUALIFICATION_FRAME_MISMATCH")
        covered.add(pair)
    if covered != required:
        raise QualificationError("WINDOW_QUALIFICATION_INCOMPLETE")
