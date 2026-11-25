from pathlib import Path
import json

def test_task_files_exist():
    root = Path(__file__).parents[1]
    assert (root / 'README.md').exists()
    assert (root / 'scripts' / 'generate.py').exists()
    assert (root / 'core' / 'base.py').exists()


def test_v2_manifest_has_two_temporal_directions():
    root = Path(__file__).parents[1]
    manifest = json.loads((root / 'assets' / 'pilot-12-v2.json').read_text())
    assert len(manifest['samples']) == 12
    directions = [sample['direction'] for sample in manifest['samples']]
    assert directions.count('to_future') == 6
    assert directions.count('to_past') == 6
    assert len({sample['sample_id'] for sample in manifest['samples']}) == 12
