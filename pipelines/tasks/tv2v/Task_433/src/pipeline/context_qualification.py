"""Fail-closed qualification for the complete thirty-second Input.

Old six-second observations remain historical evidence. They are never promoted
to this policy merely by changing a field or a digest.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .context import CONTEXT_PROMPT_TEMPLATE, context_identity, context_prompt, validate_context
from .qualification import QualificationError, candidate_sha256

POLICY = 'task433-context-jersey-evidence/1'
QUALIFICATION_SHA256: str | None = 'd0b068c6ab215db039c5df96bb76782b7219a1f24379fb2fa5064ad86b67265c'
QUALIFICATION_PATH = Path(__file__).resolve().parents[2] / 'source_manifests/context_qualification.json'


def read_qualification(catalog_path: Path | None = None, catalog_sha256: str | None = None):
    if QUALIFICATION_SHA256 is None:
        raise QualificationError('CONTEXT_QUALIFICATION_UNSEALED')
    payload = QUALIFICATION_PATH.read_bytes()
    if hashlib.sha256(payload).hexdigest() != QUALIFICATION_SHA256:
        raise QualificationError('CONTEXT_QUALIFICATION_DIGEST_MISMATCH')
    result = json.loads(payload)
    if (result.get('policy') != POLICY or result.get('prompt_template_sha256')
            != hashlib.sha256(CONTEXT_PROMPT_TEMPLATE.encode()).hexdigest()):
        raise QualificationError('CONTEXT_QUALIFICATION_POLICY_OR_PROMPT_MISMATCH')
    if not isinstance(result.get('windows'), dict):
        raise QualificationError('CONTEXT_QUALIFICATION_INVALID_RECORDS')
    baseline = result['windows']
    if catalog_path is None and catalog_sha256 is None:
        return baseline
    if catalog_path is None or catalog_sha256 is None:
        raise QualificationError('CONTEXT_CATALOG_REQUIRES_PATH_AND_SHA256')
    if not isinstance(catalog_sha256, str) or re.fullmatch(r'[0-9a-f]{64}', catalog_sha256) is None:
        raise QualificationError('CONTEXT_CATALOG_INVALID_SHA256')
    payload = Path(catalog_path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != catalog_sha256:
        raise QualificationError('CONTEXT_CATALOG_DIGEST_MISMATCH')
    catalog = json.loads(payload)
    if (not isinstance(catalog, dict) or catalog.get('policy') != POLICY
            or catalog.get('prompt_template_sha256') != result['prompt_template_sha256']
            or catalog.get('base_qualification_sha256') != QUALIFICATION_SHA256):
        raise QualificationError('CONTEXT_CATALOG_POLICY_OR_BASE_MISMATCH')
    windows = catalog.get('windows')
    if not isinstance(windows, dict):
        raise QualificationError('CONTEXT_CATALOG_INVALID_RECORDS')
    # Runtime evidence may extend qualification, never alter reviewed PASS facts.
    for source_id, record in baseline.items():
        if record.get('status') == 'PASS' and windows.get(source_id) != record:
            raise QualificationError('CONTEXT_CATALOG_BASE_PASS_CHANGED')
    # These are observations, not an exemption: every selected window still
    # passes require_qualified_window against its actual decoded Raw identity.
    return windows


def require_qualified_window(window, records):
    try:
        validate_context(window, required=True)
    except ValueError as exc:
        raise QualificationError(str(exc)) from exc
    candidate = window.candidate
    record = records.get(candidate['logical_source_id'])
    if not isinstance(record, dict):
        raise QualificationError('CONTEXT_QUALIFICATION_MISSING')
    if (record.get('candidate_sha256') != candidate_sha256(candidate)
            or record.get('context_identity_sha256') != context_identity(window)
            or record.get('prompt_sha256') != hashlib.sha256(context_prompt(candidate).encode()).hexdigest()):
        raise QualificationError('CONTEXT_QUALIFICATION_IDENTITY_MISMATCH')
    if record.get('status') != 'PASS':
        raise QualificationError('CONTEXT_QUALIFICATION_NOT_PASS')
    if not isinstance(record.get('inspection_note'), str) or not record['inspection_note'].strip():
        raise QualificationError('CONTEXT_QUALIFICATION_INSPECTION_MISSING')
    required = {(p['display_id'], p['jersey']) for f in window.public_frames
                for p in f if p['jersey'] is not None}
    witnesses = record.get('jersey_evidence')
    if not isinstance(witnesses, list):
        raise QualificationError('CONTEXT_QUALIFICATION_WITNESSES_MISSING')
    covered = set()
    for witness in witnesses:
        if not isinstance(witness, dict):
            raise QualificationError('CONTEXT_QUALIFICATION_INVALID_WITNESS')
        frame = witness.get('absolute_frame_index')
        display, number = witness.get('display_id'), witness.get('observed_jersey')
        if (type(frame) is not int or not 0 <= frame < len(window.context_people)
                or type(display) is not int or not isinstance(number, str)):
            raise QualificationError('CONTEXT_QUALIFICATION_INVALID_WITNESS')
        pair = (display, number)
        if pair not in required or not any((p['display_id'], p['jersey']) == pair for p in window.context_people[frame]):
            raise QualificationError('CONTEXT_QUALIFICATION_WRONG_PERSON_OR_NUMBER')
        if witness.get('frame_sha256') != window.input_frame_sha256[frame]:
            raise QualificationError('CONTEXT_QUALIFICATION_FRAME_MISMATCH')
        covered.add(pair)
    if covered != required:
        raise QualificationError('CONTEXT_QUALIFICATION_INCOMPLETE')
