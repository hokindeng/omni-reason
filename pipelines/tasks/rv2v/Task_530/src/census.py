"""One deterministic query per division anchor; no sliding-window inflation.

This is a source/quality census, not a Full generation or human PASS. Source
sequence is the indivisible split group, including overlapping query families.
"""
from collections import Counter
import math

import cv2
import numpy as np

from .source import family_of, inspect

POLICY = {
    'version': 'task530-hela-census/2',
    'source': 'CTC_Fluo-N2DL-HeLa',
    'source_split': 'official-training-only',
    'one_query_per': 'sequence + mother track ID; no sliding windows',
    'pre_division_frames': 8,
    'post_division_frames': 16,
    'recursive_extension': 'if possible extend to 8 frames after first descendant division',
    'maximum_frames': 48,
    'source_end_policy': 'shift a 24-frame window left at sequence end; retain >=8 frames after division',
    'extended_QC_fallback': 'if extension fails pixel QA, try the single base window; never emit both',
    'minimum_lineage_gray': 60,
    'minimum_initial_unrelated_centroid_distance_exclusive': 28,
    'minimum_pairwise_lineage_centroid_distance': 23,
    'relevant_marker_connected_components': 1,
    'split_group': 'entire source sequence, not random samples or windows',
    'formal_human_review_inferred': False,
}


def branch_problem(tracks, children, mother, start, end):
    if mother not in tracks or not tracks[mother][0] <= start <= tracks[mother][1] < end:
        return 'mother_not_present_at_start_or_no_division'
    for ident in family_of(mother, children):
        begin, last, _ = tracks[ident]
        if begin <= end and last < end:
            ds = children.get(ident, [])
            if len(ds) != 2:
                return 'incomplete_or_nonbinary_visible_branch'
            if any(tracks[d][0] != last + 1 for d in ds):
                return 'nonadjacent_daughter_birth'
    return None


def enumerate_windows(sequence, tracks, children, available):
    """Every annotated parent is accepted or excluded exactly once, with reason."""
    candidates, rejected = [], []
    for mother in sorted(children, key=lambda i: (tracks[i][1], i)):
        begin, last, _ = tracks[mother]
        start, end = last - 7, last + 16
        if end > max(available):
            end = max(available)
            start = end - 23
        base = {'sequence': sequence, 'mother': mother, 'division_frame': last + 1}
        if start < begin:
            rejected.append(dict(base, reason='insufficient_predivision_lifetime'))
            continue
        if end - last < 8 or not set(range(start, end + 1)) <= available:
            rejected.append(dict(base, reason='incomplete_source_or_TRA_window'))
            continue
        problem = branch_problem(tracks, children, mother, start, end)
        if problem:
            rejected.append(dict(base, reason=problem))
            continue
        descendants = family_of(mother, children) - {mother}
        later_divisions = sorted(tracks[i][1] for i in descendants if i in children)
        extended = False
        base_end = end
        if later_divisions:
            proposed = max(end, later_divisions[0] + 8)
            if (proposed > end and proposed - start + 1 <= POLICY['maximum_frames']
                    and set(range(start, proposed + 1)) <= available
                    and branch_problem(tracks, children, mother, start, proposed) is None):
                end, extended = proposed, True
        strata = ['source-sequence:' + sequence,
                  'recursive-lineage' if any(tracks[i][1] < end for i in descendants)
                  else 'single-division']
        candidates.append(dict(base, start=start, end=end, base_end=base_end, extended=extended, strata=strata,
                               source_split_group='Fluo-N2DL-HeLa/' + sequence))
    return candidates, rejected


def rejection_from_metrics(case, minimum_pairwise, connected):
    reasons = []
    if case['visibility_min'] < POLICY['minimum_lineage_gray']:
        reasons.append('low_lineage_visibility')
    if case['first_frame_unrelated_distance'] <= POLICY['minimum_initial_unrelated_centroid_distance_exclusive']:
        reasons.append('ambiguous_initial_query')
    if minimum_pairwise < POLICY['minimum_pairwise_lineage_centroid_distance']:
        reasons.append('severe_lineage_circle_overlap')
    if not connected:
        reasons.append('disconnected_relevant_TRA_marker')
    return reasons


def marker_is_connected(labels, ident):
    mask = np.uint8(labels == ident)
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return False
    return cv2.connectedComponents(mask[y:y+h, x:x+w], connectivity=8)[0] == 2


def assess_window(seq, candidate, connectivity_cache):
    try:
        case = inspect(seq, candidate['mother'], candidate['start'], candidate['end'])
    except AssertionError as error:
        # Border rejection is implicit in the existing inspection implementation.
        # Precheck it explicitly so an unexplained assertion never masquerades as QC.
        family = family_of(candidate['mother'], seq.children)
        border = any(not (16 <= x < 1084 and 16 <= y < 684)
                     for t in range(candidate['start'], candidate['end']+1)
                     for i, (x,y) in seq.frame(t)[2].items()
                     if i in family)
        if border:
            return dict(candidate, accepted=False, reasons=['lineage_circle_clipped_at_border'])
        raise RuntimeError('Unclassified source assertion; not a normal candidate rejection') from error
    distances = [math.hypot(a['x']-b['x'], a['y']-b['y'])
                 for f in case['frames'] for j,a in enumerate(f['marks']) for b in f['marks'][j+1:]]
    if not distances:
        raise ValueError('Census query has no multi-cell frame')
    connected = True
    for f in case['frames']:
        for ident in f['active_ids']:
            key = f['source_frame'], ident
            if key not in connectivity_cache:
                connectivity_cache[key] = marker_is_connected(seq.frame(key[0])[1], ident)
            connected = connected and connectivity_cache[key]
    minimum = min(distances)
    reasons = rejection_from_metrics(case, minimum, connected)
    if not all(int(seq.frame(f['source_frame'])[1][round(m['y']),round(m['x'])]) == m['track_id']
               for f in case['frames'] for m in f['marks']):
        reasons.append('rounded_centroid_outside_official_marker')
    return dict(candidate, accepted=not reasons, reasons=reasons,
                metrics={'frame_count': case['frame_count'],
                         'max_simultaneous_lineage': max(len(f['active_ids']) for f in case['frames']),
                         'visibility_min': case['visibility_min'],
                         'first_frame_unrelated_distance': case['first_frame_unrelated_distance'],
                         'minimum_pairwise_lineage_distance': minimum,
                         'relevant_markers_connected': connected})


def assess_candidate(seq, candidate, connectivity_cache):
    result = assess_window(seq, candidate, connectivity_cache)
    if result['accepted'] or not candidate['extended']:
        return result
    # Preserve a good short example if added later frames become unreadable.
    # This is a declared deterministic fallback, not repeated random cherry-picking.
    fallback = dict(candidate, end=candidate['base_end'], extended=False)
    descendants = family_of(candidate['mother'], seq.children) - {candidate['mother']}
    fallback['strata'] = ['source-sequence:' + seq.seq,
                         'recursive-lineage' if any(seq.tracks[i][1] < fallback['end'] for i in descendants)
                         else 'single-division']
    short = assess_window(seq, fallback, connectivity_cache)
    short['rejected_extension'] = {'start':candidate['start'], 'end':candidate['end'],
                                  'reasons':result['reasons']}
    return short


def summarize(rows, semantic_rejections):
    passing = [r for r in rows if r['accepted']]
    return {'annotated_parents': len(rows)+len(semantic_rejections),
            'annotation_eligible': len(rows), 'pixel_QC_pass': len(passing),
            'pixel_QC_reject': len(rows)-len(passing),
            'annotation_rejections': dict(Counter(r['reason'] for r in semantic_rejections)),
            'pixel_rejection_reasons_overlapping': dict(Counter(reason for r in rows for reason in r['reasons'])),
            'unique_windows_passing': len({(r['sequence'],r['start'],r['end']) for r in passing}),
            'recursive_queries_passing': sum('recursive-lineage' in r['strata'] for r in passing),
            'source_frame_pairs_in_passing_queries': sum(r['end']-r['start']+1 for r in passing)}
