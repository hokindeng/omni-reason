"""Independent coverage, spatial grounding, and RGB audit of JSON model inputs."""
import numpy as np
from .color_reference import validate_color_reference


def verify_reference(masks, palette, reference):
    validate_color_reference(reference)
    expected_top = {'schema_version', 'description', 'video', 'coordinates', 'objects', 'backgrounds', 'unlabeled'}
    if set(reference) != expected_top or reference['schema_version'] != 'task575-color-reference/1':
        raise ValueError('Unexpected Reference schema')
    if reference['unlabeled'] != {'description': 'Source-unannotated regions use black.', 'color_rgb': [0, 0, 0]}:
        raise ValueError('VOID assignment differs')
    labels = {row['native_label_id']: row for row in palette['labels'] if row['kind'] != 'void'}
    by_id = {}
    for group, kind in [('objects', 'thing'), ('backgrounds', 'stuff')]:
        records = reference[group]
        if not isinstance(records, list) or [x['id'] for x in records] != sorted(x['id'] for x in records):
            raise ValueError('Reference entries are not canonically ordered')
        for record in records:
            if set(record) != {'id', 'category', 'description', 'color_rgb', 'locations'}:
                raise ValueError('Reference must contain only declared conditioning fields')
            key = record['id']
            if key in by_id or not record['locations'] or not record['description'].strip():
                raise ValueError('Duplicate or ungrounded Reference identity')
            by_id[key] = (record, kind)
    native_to_entry = {}
    for native, label in labels.items():
        key = ('object_' + str(label['category_id']).zfill(3) + '_' + str(label['canonical_instance_index']).zfill(3)
               if label['kind'] == 'thing' else 'background_' + str(label['category_id']).zfill(3))
        if key not in by_id:
            raise ValueError('Missing Reference instance/category')
        entry, kind = by_id[key]
        if kind != label['kind'] or entry['category'] != label['category_name'] or entry['color_rgb'] != label['rgb']:
            raise ValueError('Reference category or color differs from source palette')
        native_to_entry[native] = entry
    if len(native_to_entry) != len(by_id):
        raise ValueError('Reference includes an unknown identity')
    seen = {native: 0 for native in labels}
    frame_count = 0
    location_count = 0
    video = reference['video']
    for frame_index, mask in enumerate(masks):
        if mask.shape != (video['height'], video['width']):
            raise ValueError('Reference/Input geometry differs')
        present = set(map(int, np.unique(mask))) - {0}
        if not present.issubset(labels):
            raise ValueError('Source frame contains an unreferenced label')
        for native, entry in native_to_entry.items():
            position = seen[native]
            locations = entry['locations']
            next_location = locations[position] if position < len(locations) else None
            if native not in present:
                if next_location is not None and next_location['frame_index'] <= frame_index:
                    raise ValueError('Reference claims identity while not visible')
                continue
            if next_location is None or set(next_location) != {'frame_index', 'time_seconds', 'bbox_xyxy', 'point_xy'}:
                raise ValueError('Missing or malformed per-frame identity anchor')
            if next_location['frame_index'] != frame_index or next_location['time_seconds'] != frame_index / video['fps']:
                raise ValueError('Reference time alignment differs')
            selected = np.argwhere(mask == native)
            ymin, xmin = selected.min(axis=0)
            ymax, xmax = selected.max(axis=0)
            if next_location['bbox_xyxy'] != [int(xmin), int(ymin), int(xmax + 1), int(ymax + 1)]:
                raise ValueError('Reference box differs from source visible extent')
            point = next_location['point_xy']
            if (len(point) != 2 or any(type(v) is not int for v in point)
                    or not (0 <= point[0] < video['width'] and 0 <= point[1] < video['height'])
                    or int(mask[point[1], point[0]]) != native):
                raise ValueError('Reference point does not identify the declared source region')
            seen[native] += 1
            location_count += 1
        frame_count += 1
    if frame_count != video['num_frames'] or any(seen[n] != len(e['locations']) for n, e in native_to_entry.items()):
        raise ValueError('Reference frame/visibility coverage differs')
    return {'status': 'PASS', 'frames': frame_count, 'objects': len(reference['objects']),
            'background_categories': len(reference['backgrounds']), 'visible_frame_anchors': location_count,
            'late_objects': sum(x['locations'][0]['frame_index'] > 0 for x in reference['objects']),
            'complete_visible_identity_coverage': 'PASS', 'inside_region_points_and_boxes': 'PASS',
            'reference_rgb_matches_target_palette': 'PASS', 'additional_source_exclusions': 0}
