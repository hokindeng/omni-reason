from pathlib import Path
import io
import json
import zipfile
import cv2
import numpy as np
import pytest
from PIL import Image

from src.pipeline.inventory import build_inventory
from src.pipeline.pipeline import generate
from core.base import validate_sample_directory


ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = Path('/tmp/task537-source')


@pytest.mark.skipif(not ARCHIVES.exists(), reason='local TartanAir smoke archives are not present')
def test_inventory_modalities_are_frame_aligned(tmp_path):
    value = build_inventory(ARCHIVES, tmp_path / 'source-inventory.json')
    assert value['frame_count'] == 500
    assert value['trajectories']['P000']['count'] == 66
    assert value['trajectories']['P006']['count'] == 68
    assert len(value['frames']) == 500


@pytest.mark.skipif(not ARCHIVES.exists(), reason='local TartanAir smoke archives are not present')
def test_generate_writes_rv2v_sample_with_reference_and_metadata(tmp_path):
    sample_id = generate(ARCHIVES, tmp_path, 'P000', 0, 4, '403ef3bb00000000000000000000000000000000')
    sample = tmp_path / sample_id
    assert sorted(p.name for p in sample.iterdir()) == ['input_video.mp4', 'metadata.json', 'prompt.txt', 'reference', 'target_video.mp4']
    metadata = json.loads((sample / 'metadata.json').read_text())
    assert metadata['schema_version'] == '1.0'
    assert metadata['task']['modality'] == 'rv2v'
    assert [asset['path'] for asset in metadata['reference']['assets']] == [
        'reference/semantic_label_legend.json', 'reference/source_freeze.json'
    ]
    legend = json.loads((sample / 'reference' / 'semantic_label_legend.json').read_text())
    assert legend['source_map_sha256'] == json.loads((ROOT / 'reference' / 'source-freeze.json').read_text())['semantic_map']['sha256']
    assert len(legend['labels']) == 56
    assert {tuple(row['rgb']) for row in legend['labels']} == {
        ((row['id'] * 73) % 256, (row['id'] * 151) % 256, (row['id'] * 199) % 256)
        for row in legend['labels']
    }
    assert metadata['media']['input']['width'] == 1280
    assert metadata['media']['target']['width'] == 640
    assert metadata['media']['input']['num_frames'] == 4
    inventory = build_inventory(ARCHIVES, tmp_path / 'source-check.json')
    source_frame = next(row for row in inventory['frames'] if row['trajectory'] == 'P000' and row['frame_id'] == 0)
    with zipfile.ZipFile(ARCHIVES / 'seg_lcam_front.zip') as source:
        labels = np.asarray(Image.open(io.BytesIO(source.read(source_frame['seg']))).convert('L'))
    expected = np.zeros((640, 640, 3), dtype=np.uint8)
    for row in legend['labels']:
        expected[labels == row['id']] = row['rgb']
    media = cv2.VideoCapture(str(sample / 'input_video.mp4'))
    decoded, bgr = media.read()
    media.release()
    assert decoded
    assert np.array_equal(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)[:, :640], expected)
    assert validate_sample_directory(sample)['reference_object_count'] == 2
    with pytest.raises(FileExistsError):
        generate(ARCHIVES, tmp_path, 'P000', 0, 4, '403ef3bb00000000000000000000000000000000')
    assert validate_sample_directory(sample)['valid']


def test_archive_names_are_canonical():
    assert 'image_lcam_front.zip' == 'image_lcam_front.zip'
    assert 'depth_lcam_front.zip' == 'depth_lcam_front.zip'
    assert 'seg_lcam_front.zip' == 'seg_lcam_front.zip'
