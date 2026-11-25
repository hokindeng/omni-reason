"""One grounded Target design per source window, before candidate rendering."""
from __future__ import annotations
from release_catalog import GAMES


def validate_source_selection(plan):
    if plan.get('schema') != 'task428-source-selection/2':
        raise ValueError('Use an explicit source-grounded, one-Target-per-Input selection')
    rows = plan.get('sources', [])
    if not rows:
        raise ValueError('Empty source selection')
    seen = set()
    for row in rows:
        if row.get('game') not in GAMES or type(row.get('trial')) is not int or not 0 <= row['trial'] < 8:
            raise ValueError('Selection exceeds the existing eight-trial source boundary')
        if row.get('window_start') not in (0, 81, 162, 243):
            raise ValueError('Select a complete original 81-frame window')
        if type(row.get('domain')) is not int or row['domain'] not in (1, 2, 3, 4):
            raise ValueError('Unknown renderer design')
        key = (row['game'], row['trial'], row['window_start'])
        if key in seen:
            raise ValueError('Same Input has multiple candidate Targets')
        seen.add(key)
        # This is a planning fact, not a claim that a future render passed.
        reason = row.get('source_grounded_design_reason', '')
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('Choose a design for this source scene, not by theme rotation')
    return rows
