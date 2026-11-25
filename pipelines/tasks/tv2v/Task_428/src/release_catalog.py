"""Fail closed when a bounded diagnostic pool is mistaken for a Full inventory."""
from __future__ import annotations
import hashlib
import json
import re

GAMES=('bigfish','bossfight','caveflyer','chaser','climber','coinrun','dodgeball','fruitbot','heist','jumper','leaper','maze','miner','ninja','plunder','starpilot')
TASK_NAME='same_time_background_and_scenery_replacement'

def validate_release_catalog(catalog):
    if catalog.get('schema')!='task428-qualified-release-catalog/1' or catalog.get('status')!='FROZEN':
        raise ValueError('A bounded discovery/preview list is not a frozen qualified release inventory')
    if catalog.get('source_games')!=list(GAMES) or catalog.get('census_complete') is not True:
        raise ValueError('The complete registered source scope must be accounted for')
    if not re.fullmatch('[0-9a-f]{64}',catalog.get('source_inventory_sha256','')):
        raise ValueError('Missing exact source inventory binding')
    rows=catalog.get('candidates',[])
    if not rows:raise ValueError('Empty release census')
    if {row['game'] for row in rows}!=set(GAMES):raise ValueError('Every registered game needs explicit census results, including rejections')
    seen=set();qualified=[];groups={};input_windows=set();input_pixels=set()
    for index,row in enumerate(rows):
        key=row['candidate_id']
        if key in seen:raise ValueError('Duplicate candidate identity')
        seen.add(key)
        if row['game'] not in GAMES:raise ValueError('Unknown source game')
        if row['status']=='REJECTED':
            if not row.get('reasons'):raise ValueError('Rejection needs an explicit reason')
            continue
        if row['status']!='QUALIFIED':raise ValueError('Unresolved semantic or machine eligibility')
        if row.get('window_num_frames')!=81 or row.get('target_num_frames')!=81:raise ValueError('Wrong frame count')
        if row.get('source_frame_ids')!=row.get('target_frame_ids') or len(row.get('source_frame_ids',[]))!=81:raise ValueError('Not same-time paired observations')
        start=row['source_frame_ids'][0]
        if row['source_frame_ids']!=list(range(start,start+81)):raise ValueError('Noncontiguous window')
        # A second design is not a second sample. This rule applies to the Full
        # catalog, not only the eight review examples.
        input_window=(row['split_group'],tuple(row['source_frame_ids']))
        if input_window in input_windows:raise ValueError('Same Input window has multiple qualified Targets')
        input_windows.add(input_window)
        pixel_hashes=row.get('input_decoded_frame_sha256',[])
        if len(pixel_hashes)!=81 or any(not re.fullmatch('[0-9a-f]{64}',v) for v in pixel_hashes):
            raise ValueError('Full Input deduplication requires all 81 decoded frame hashes')
        pixel_key=tuple(pixel_hashes)
        if pixel_key in input_pixels:raise ValueError('Duplicate decoded Input under a different source identity')
        input_pixels.add(pixel_key)
        for field in ('native_audit_sha256','decoded_audit_sha256','scene_annotation_sha256','renderer_design_sha256'):
            if not re.fullmatch('[0-9a-f]{64}',row.get(field,'')):raise ValueError('Missing '+field)
        group=row['split_group'];split=row['split']
        if split not in ('train','val','test') or group in groups and groups[group]!=split:raise ValueError('Trajectory split leakage')
        groups[group]=split
        qualified.append((f'Task_428_{TASK_NAME}_{index:09d}',row))
    if not qualified:raise ValueError('No qualified release units')
    if catalog.get('expected_full_units')!=len(qualified):raise ValueError('Count must equal the actual qualified inventory')
    return qualified

def catalog_digest(catalog):
    validate_release_catalog(catalog)
    return hashlib.sha256(json.dumps(catalog,sort_keys=True,separators=(',',':')).encode()).hexdigest()
