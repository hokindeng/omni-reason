"""Explicit textual color and coarse identity conditioning for every visible track."""
import hashlib
import json
import re

import numpy as np

REFERENCE_PATH = 'reference/color_map.json'
REFERENCE_SCHEMA = 'task575-color-reference/1'


def validate_color_reference(reference):
    if (not isinstance(reference, dict) or set(reference) != {
            'schema_version', 'description', 'video', 'coordinates', 'objects', 'backgrounds', 'unlabeled'}
            or reference['schema_version'] != REFERENCE_SCHEMA):
        raise ValueError('Unexpected color Reference schema')
    video = reference['video']
    if set(video) != {'width', 'height', 'fps', 'num_frames'}:
        raise ValueError('Unexpected Reference video fields')
    for key in ('width', 'height', 'num_frames'):
        if type(video[key]) is not int or video[key] <= 0:
            raise ValueError('Invalid Reference dimensions/frame count')
    if type(video['fps']) not in (int, float) or not 0 < video['fps'] < float('inf'):
        raise ValueError('Invalid Reference FPS')
    for key in ('description', 'coordinates'):
        if not isinstance(reference[key], str) or not reference[key].strip():
            raise ValueError('Missing Reference explanation')
    if reference['unlabeled'] != {'description': 'Source-unannotated regions use black.', 'color_rgb': [0, 0, 0]}:
        raise ValueError('Invalid unannotated-region color')
    ids, colors = set(), set()
    for group, pattern in [('objects', r'object_[0-9]{3}_[0-9]{3}'), ('backgrounds', r'background_[0-9]{3}')]:
        entries = reference[group]
        if not isinstance(entries, list):
            raise ValueError('Reference entries must be arrays')
        if [entry['id'] for entry in entries] != sorted(entry['id'] for entry in entries):
            raise ValueError('Reference entries must be ordered')
        for entry in entries:
            if set(entry) != {'id', 'category', 'description', 'color_rgb', 'locations'}:
                raise ValueError('Unexpected Reference entry fields')
            key = entry['id']
            if not isinstance(key, str) or not re.fullmatch(pattern, key) or key in ids:
                raise ValueError('Invalid or duplicate Reference identity')
            ids.add(key)
            if any(not isinstance(entry[k], str) or not entry[k].strip() for k in ('category', 'description')):
                raise ValueError('Missing natural-language identity description')
            rgb = entry['color_rgb']
            if (not isinstance(rgb, list) or len(rgb) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in rgb)
                    or tuple(rgb) in colors or rgb == [0, 0, 0]):
                raise ValueError('Invalid or ambiguous assigned color')
            colors.add(tuple(rgb))
            locations = entry['locations']
            if not isinstance(locations, list) or not locations:
                raise ValueError('Reference identity must have observable locations')
            previous = -1
            for location in locations:
                if set(location) != {'frame_index', 'time_seconds', 'bbox_xyxy', 'point_xy'}:
                    raise ValueError('Unexpected Reference location fields')
                frame = location['frame_index']
                if type(frame) is not int or not previous < frame < video['num_frames']:
                    raise ValueError('Reference frame indices must be ordered and in range')
                previous = frame
                if type(location['time_seconds']) not in (int, float) or location['time_seconds'] != frame / video['fps']:
                    raise ValueError('Reference timestamp differs from frame')
                box, point = location['bbox_xyxy'], location['point_xy']
                if (not isinstance(box, list) or len(box) != 4 or not isinstance(point, list) or len(point) != 2
                        or any(type(v) is not int for v in box + point)):
                    raise ValueError('Reference box and point must use integer pixels')
                left, top, right, bottom = box
                if not (0 <= left <= point[0] < right <= video['width'] and 0 <= top <= point[1] < bottom <= video['height']):
                    raise ValueError('Reference point/box is outside the video')
    if not ids:
        raise ValueError('Reference cannot be empty')


def reference_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def reference_asset(value):
    data = reference_bytes(value)
    return {'path': REFERENCE_PATH, 'mime_type': 'application/json', 'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest(), 'properties': {}}


def reference_id(label):
    if label['kind'] == 'thing':
        return 'object_%03d_%03d' % (label['category_id'], label['canonical_instance_index'])
    return 'background_%03d' % label['category_id']


class ReferenceBuilder:
    def __init__(self, fps):
        self.fps = fps
        self.frames = 0
        self.shape = None
        self.locations = {}

    def observe(self, mask):
        if mask.ndim != 2 or mask.dtype != np.uint16 or not mask.size:
            raise ValueError('Reference requires a non-empty native uint16 mask')
        if self.shape is None:
            self.shape = mask.shape
        if self.shape != mask.shape:
            raise ValueError('Reference geometry changed within a video')
        for native_id in np.unique(mask):
            native_id = int(native_id)
            if native_id == 0:
                continue
            ys, xs = np.nonzero(mask == native_id)
            xmin, xmax, ymin, ymax = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            # Nearest actual foreground pixel to the bounding-box center; integer distances
            # and row-major argmin are deterministic even for holes and disconnected parts.
            distances = (2 * xs - xmin - xmax) ** 2 + (2 * ys - ymin - ymax) ** 2
            selected = int(np.argmin(distances))
            location = {'frame_index': self.frames, 'time_seconds': self.frames / self.fps,
                        'bbox_xyxy': [xmin, ymin, xmax + 1, ymax + 1],
                        'point_xy': [int(xs[selected]), int(ys[selected])]}
            self.locations.setdefault(native_id, []).append(location)
        self.frames += 1

    def build(self, palette):
        labels = {row['native_label_id']: row for row in palette['labels'] if row['kind'] != 'void'}
        if self.frames == 0 or not labels or set(labels) != set(self.locations):
            raise ValueError('Reference must cover every non-VOID source label')
        objects, backgrounds = [], []
        for native_id, label in sorted(labels.items(), key=lambda item: reference_id(item[1])):
            locations = self.locations[native_id]
            first = locations[0]
            x, y = first['point_xy']
            category = label['category_name']
            if label['kind'] == 'thing':
                description = (f'The {category} instance containing point ({x}, {y}) in input '
                               f'frame {first["frame_index"]}. The locations below identify '
                               'this same instance whenever it is visible.')
            else:
                description = (f'All regions of the background category {category}. '
                               'The locations below give one category region example per visible frame.')
            record = {'id': reference_id(label), 'category': category,
                      'description': description, 'color_rgb': list(label['rgb']),
                      'locations': locations}
            (objects if label['kind'] == 'thing' else backgrounds).append(record)
        height, width = self.shape
        result = {'schema_version': REFERENCE_SCHEMA,
                'description': 'Use these supplied object and background color assignments to segment the input video.',
                'video': {'width': width, 'height': height, 'fps': float(self.fps), 'num_frames': self.frames},
                'coordinates': 'Frame indices start at zero in input_video.mp4. Pixel coordinates use the native image grid, with x rightward and y downward from the top-left. Bounding boxes are [left, top, right-exclusive, bottom-exclusive]. Each point is inside the visible annotated region; boxes and points identify regions and are not segmentation boundaries.',
                'objects': objects, 'backgrounds': backgrounds,
                'unlabeled': {'description': 'Source-unannotated regions use black.', 'color_rgb': [0, 0, 0]}}
        validate_color_reference(result)
        return result
