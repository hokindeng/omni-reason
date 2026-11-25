"""Apply one publisher-confirmed VIPSeg correction without mutating Raw."""
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

SOURCE_ID = '353_-5sqmCF8OFU'
AUTHORITY = 'https://github.com/VIPSeg-Dataset/VIPSeg-Dataset/issues/1#issuecomment-1250594418'


def corrected_mask(mask, source_id):
    if mask.ndim != 2 or mask.dtype != np.uint16:
        raise ValueError('Errata requires native two-dimensional uint16 masks')
    affected = mask == 200
    if not affected.any():
        return mask
    if source_id != SOURCE_ID:
        raise ValueError('Label 200 outside the publisher-confirmed erratum scope')
    corrected = mask.copy()
    corrected[affected] = 0
    return corrected


def correction_record(raw_root, row):
    if row['source_id'] != SOURCE_ID:
        return []
    frames = []
    for frame in row['frames']:
        path = Path(raw_root) / 'panomasks' / SOURCE_ID / (frame['stem'] + '.png')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != frame['mask_sha256']:
            raise ValueError('Errata audit mask differs from pinned archive')
        with Image.open(io.BytesIO(data)) as image:
            native = np.asarray(image)
        corrected = corrected_mask(native, SOURCE_ID)
        # Independently verify exactly the publisher-specified pixels change.
        count = int(np.count_nonzero(native == 200))
        if (not np.array_equal(native[native != 200], corrected[native != 200])
                or np.any(corrected[native == 200] != 0)
                or int(np.count_nonzero(native != corrected)) != count):
            raise ValueError('Errata changed pixels outside the confirmed correction')
        if count:
            frames.append({'source_frame_id': frame['stem'], 'pixels': count,
                           'original_mask_sha256': frame['mask_sha256']})
    if not frames:
        return []
    return [{'source_id': SOURCE_ID, 'authority_url': AUTHORITY,
             'from_native_label': 200, 'to_native_label': 0,
             'reason': 'Dataset author confirms 200 is erroneous and must be VOID (0).',
             'raw_files_modified': False, 'sequence_or_frame_exclusions': 0,
             'corrected_pixels': sum(frame['pixels'] for frame in frames),
             'frames': frames}]
