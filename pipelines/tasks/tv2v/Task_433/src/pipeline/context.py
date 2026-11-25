"""Thirty-second pixel context with an explicit six-second Target interval.

The legacy six-second loader remains available for historical diagnostics.
Formal generation explicitly requests complete context and cannot fall back.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import PurePosixPath

from .config import EXPECTED_FRAMES_PER_SEQUENCE, PROMPT, SOURCE_FPS, WINDOW_FRAMES

CONTEXT_PROMPT_TEMPLATE = (
    'Use this entire 30-second single-camera soccer broadcast video as visual context. '
    'Reconstruct only input frames {start} through {last} (zero-based), corresponding '
    'to [{start_seconds}, {end_seconds}) seconds, as a top-down pitch minimap. '
    'Output frame 0 must correspond to input frame {start}. '
    'For each requested frame, place only the people present at their ground-plane '
    'foot positions, inferred from the pitch markings and camera view. Use the full '
    'input to identify a person, but do not add them to frames where they are absent. '
    'Keep each visible trajectory temporally consistent. Use a horizontal '
    "105-by-68-metre pitch in the broadcast camera's left-to-right orientation. "
    'Assign canonical display IDs by first appearance within the requested output '
    'interval, breaking same-frame ties from top to bottom then left to right on '
    "the output pitch, followed by the first-appearance frame's role order player, "
    'goalkeeper, referee, other; team order left, right, no-team; then missing jersey '
    'before ascending jersey number. Here left and right denote the teams defending '
    "the camera-left and camera-right goals, not a person's current position. "
    'Use circles for players, diamonds for goalkeepers, squares for referees, and '
    'triangles for other people; fill left-team markers blue, right-team markers '
    'red, and no-team markers gray. Put the canonical display ID inside each marker. '
    "Add a black J-number tag when that person's jersey number can be identified "
    'in this 30-second input; otherwise omit it. Output exactly 150 minimap frames '
    'at 25 fps for the requested interval. Do not output the other input frames, '
    'copy broadcast pixels, interpolate missing people, or invent off-camera people. '
    'Do not rely on annotations, database identifiers, or videos outside this input.'
)


def context_prompt(candidate):
    start = candidate['start_frame_index']
    end = candidate['end_frame_index_exclusive']
    if (type(start) is not int or type(end) is not int or start < 0
            or end > EXPECTED_FRAMES_PER_SEQUENCE or end - start != WINDOW_FRAMES
            or start % WINDOW_FRAMES):
        raise ValueError('CONTEXT_TARGET_INTERVAL_INVALID')
    return CONTEXT_PROMPT_TEMPLATE.format(
        start=start, last=end - 1, start_seconds=f'{start / SOURCE_FPS:g}',
        end_seconds=f'{end / SOURCE_FPS:g}')


def input_count(window):
    return EXPECTED_FRAMES_PER_SEQUENCE if window.input_frame_bytes else WINDOW_FRAMES


def prompt_for(window):
    if window.input_frame_bytes:
        return context_prompt(window.candidate)  # historical diagnostics only
    from .team_prompt import prompt_for_window
    return prompt_for_window(window)


def input_bindings(window):
    return [{'path': p, 'sha256': h} for p, h in zip(
        window.input_frame_relative_paths, window.input_frame_sha256, strict=True)]


def context_identity(window):
    """Bind the exact candidate, full Input, and actual interval-specific Prompt."""
    value = {'candidate': dict(window.candidate), 'input_frames': input_bindings(window),
             'prompt': context_prompt(window.candidate)}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_context(window, *, required=False):
    fields = (window.input_frame_relative_paths, window.input_frame_bytes,
              window.input_frame_sha256, window.context_people)
    if not any(fields):
        if required:
            raise ValueError('FULL_CONTEXT_INPUT_REQUIRED')
        return
    if any(len(x) != EXPECTED_FRAMES_PER_SEQUENCE for x in fields):
        raise ValueError('CONTEXT_INPUT_BINDINGS_INCOMPLETE')
    row = window.candidate
    context_prompt(row)
    for i, (path, content, digest) in enumerate(zip(*fields[:3], strict=True)):
        prefix = f"{row['split']}/{row['sequence']}"
        accepted = {f'{prefix}/{i+1:06d}.jpg', f'{prefix}/img1/{i+1:06d}.jpg'}
        if PurePosixPath(path).as_posix() not in accepted or path not in accepted:
            raise ValueError('CONTEXT_INPUT_PATH_MISMATCH')
        if not isinstance(content, bytes) or not content or hashlib.sha256(content).hexdigest() != digest:
            raise ValueError('CONTEXT_INPUT_HASH_MISMATCH')
    start, end = row['start_frame_index'], row['end_frame_index_exclusive']
    if (window.input_frame_relative_paths[start:end] != window.frame_relative_paths
            or window.input_frame_sha256[start:end] != window.frame_sha256
            or window.input_frame_bytes[start:end] != window.frame_bytes):
        raise ValueError('CONTEXT_TARGET_INPUT_SLICE_MISMATCH')
    displays = {p['display_id'] for f in window.public_frames for p in f}
    for frame in window.context_people:
        seen = set()
        for person in frame:
            if (set(person) != {'display_id', 'jersey'}
                    or type(person['display_id']) is not int
                    or person['display_id'] not in displays
                    or person['display_id'] in seen):
                raise ValueError('CONTEXT_PERSON_JOIN_INVALID')
            number = person['jersey']
            if number is not None and (not isinstance(number, str) or not number.isdecimal()
                                       or str(int(number)) != number or not 0 <= int(number) <= 99):
                raise ValueError('CONTEXT_PERSON_NUMBER_INVALID')
            seen.add(person['display_id'])
    for offset, frame in enumerate(window.public_frames):
        expected = {(p['display_id'], p['jersey']) for p in frame}
        observed = {(p['display_id'], p['jersey']) for p in window.context_people[start+offset]}
        if observed != expected:
            raise ValueError('CONTEXT_TARGET_PERSON_JOIN_MISMATCH')
