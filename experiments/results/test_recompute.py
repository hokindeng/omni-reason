"""Behavioral regressions using memory overlays; no source files are modified."""
from pathlib import Path
from unittest.mock import patch
import csv
import hashlib
import io
import json
import unittest
import recompute

ROOT = Path(__file__).resolve().parent


def csv_change(raw, change):
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    change(rows)
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def missing_inputs():
    files = json.loads((ROOT / 'manifest.json').read_text())['files']
    return [rel for rel in files if not (ROOT / rel).is_file()]


@unittest.skipIf(missing_inputs(), 'numerical inputs are not restored here; run reproduce.py')
class Checks(unittest.TestCase):
    def altered(self, rel, transform, expected_error, update_manifest=True):
        path = ROOT / rel
        modified = transform(path.read_bytes())
        manifest = json.loads((ROOT / 'manifest.json').read_text())
        if update_manifest:
            manifest['files'][rel] = {'sha256': hashlib.sha256(modified).hexdigest(), 'bytes': len(modified)}
        overlay = {path: modified, ROOT / 'manifest.json': json.dumps(manifest).encode()}
        old_bytes, old_text, old_open = Path.read_bytes, Path.read_text, Path.open

        def rb(p):
            return overlay[p] if p in overlay else old_bytes(p)

        def rt(p, *args, **kwargs):
            return overlay[p].decode() if p in overlay else old_text(p, *args, **kwargs)

        def op(p, *args, **kwargs):
            return io.StringIO(overlay[p].decode()) if p in overlay else old_open(p, *args, **kwargs)

        with patch.object(Path, 'read_bytes', rb), patch.object(Path, 'read_text', rt), patch.object(Path, 'open', op):
            with self.assertRaisesRegex(ValueError, expected_error):
                recompute.recompute(ROOT)

    def test_integrity_tamper_rejected(self):
        self.altered('data/raw-judgments.csv', lambda raw: raw + b'\n', 'file integrity mismatch', False)

    def test_duplicate_identity_rejected_even_with_updated_hash(self):
        self.altered('data/raw-judgments.csv', lambda raw: csv_change(raw, lambda rows: rows.append(dict(rows[0]))), 'duplicate identity')

    def test_unsupported_not_normal_fail(self):
        def change(rows):
            next(r for r in rows if r['outcome'] == 'unsupported')['outcome'] = 'Fail'
        self.altered('data/data-scale-samples.csv', lambda raw: csv_change(raw, change), 'raw judgment differs')

    def test_mini_mask_not_inherited_from_full(self):
        def change(raw):
            data = json.loads(raw)
            row = next(r for r in data['roster'] if r['retained_mini123'] and not r['retained_full142'])
            row['retained_mini123'] = False
            return json.dumps(data).encode()
        self.altered('data/supplementary/adapter-sensitivity.json', change, 'Mini diagnostic roster')

    def test_fixed_draw_pairing_enforced(self):
        def change(rows):
            next(r for r in rows if r['point'] == '400000')['noise_sha256'] = '0' * 64
        self.altered('data/validation-per-draw.csv', lambda raw: csv_change(raw, change), 'loss paired draw mismatch')

    def test_psnr_requires_the_same_output_bytes(self):
        def change(rows):
            rows[0]['prediction_sha256'] = '0' * 64
        self.altered('data/training-psnr-per-sample.csv', lambda raw: csv_change(raw, change), 'training PSNR output hash differs')

    def test_closed_mini_requires_bound_output(self):
        def change(rows):
            rows[0]['output_sha256'] = '0' * 64
        self.altered('data/closed-mini-judgments.csv', lambda raw: csv_change(raw, change), 'closed Mini output binding')

    def test_official_exclusions_are_not_silently_dropped(self):
        def change(raw):
            rows = json.loads(raw)
            row = next(r for r in rows if r['static_exclusions'])
            row['static_exclusions'] = row['static_exclusions'][1:]
            return json.dumps(rows).encode()
        self.altered('data/external-per-video.json', change, 'external duplicate/missing/exclusion coverage')


if __name__ == '__main__':
    unittest.main()
