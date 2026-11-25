from __future__ import annotations
import io, json, zipfile, hashlib, shutil, subprocess
from pathlib import Path
import cv2, numpy as np
import imageio_ffmpeg
from PIL import Image
from core.base import compute_sample_fingerprint, validate_metadata
from .config import *
from .inventory import build_inventory

TASK_ROOT = Path(__file__).resolve().parents[2]

def _depth(data: bytes) -> np.ndarray:
    rgba = np.asarray(Image.open(io.BytesIO(data)), dtype=np.uint8)
    return rgba.view('<f4').reshape(rgba.shape[:2])

def _write_video(frames, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{width}x{height}', '-r', str(FPS), '-i', '-',
        '-an', '-c:v', 'libx264rgb', '-crf', '0', '-preset', 'medium',
        '-pix_fmt', 'rgb24', str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in frames:
            process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        process.stdin.close()
        stderr = process.stderr.read().decode('utf-8', errors='replace')
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        raise
    if return_code:
        raise RuntimeError(f'ffmpeg failed with exit code {return_code}: {stderr[-2000:]}')

def generate(archive_root: Path, output_root: Path, trajectory: str, start: int, length: int, commit: str, sample_index: int | None = None) -> str:
    ordinal = start if sample_index is None else sample_index
    sample_id = f'{TASK_ID}_{TASK_NAME}_{ordinal:09d}'
    dest = output_root / sample_id
    if dest.exists():
        raise FileExistsError(f'sample already exists: {dest}')
    inventory = build_inventory(archive_root, output_root / 'verification' / 'source-inventory.json')
    rows = [r for r in inventory['frames'] if r['trajectory'] == trajectory and start <= r['frame_id'] < start + length]
    if len(rows) != length: raise ValueError('requested window is not fully available')
    archives = {m: zipfile.ZipFile(archive(archive_root, m)) for m in ('image', 'depth', 'seg')}
    inputs, targets = [], []
    for row in rows:
        rgb = np.asarray(Image.open(io.BytesIO(archives['image'].read(row['image']))).convert('RGB'))
        depth = _depth(archives['depth'].read(row['depth']))
        seg = np.asarray(Image.open(io.BytesIO(archives['seg'].read(row['seg']))).convert('L'))
        unknown_labels = set(np.unique(seg).tolist()) - SEMANTIC_COLORS.keys()
        if unknown_labels:
            raise ValueError(f'labels absent from frozen semantic legend: {sorted(unknown_labels)}')
        semantic = np.zeros((*seg.shape, 3), dtype=np.uint8)
        for label, color in SEMANTIC_COLORS.items(): semantic[seg == label] = color
        depth_norm = np.clip((depth - DEPTH_MIN_METERS) / (DEPTH_MAX_METERS - DEPTH_MIN_METERS), 0, 1)
        depth_rgb = cv2.cvtColor((depth_norm * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        inputs.append(np.concatenate([semantic, depth_rgb], axis=1)); targets.append(rgb)
    _write_video(inputs, dest / 'input_video.mp4'); _write_video(targets, dest / 'target_video.mp4')
    prompt = ('Generate the complete natural RGB video corresponding to the input '
              'semantic-segmentation and metric-depth videos. Use the semantic labels '
              'and metric-depth ordering and scale to reconstruct scene appearance, '
              'geometry, occlusions, motion, and camera trajectory consistently across '
              'all frames. Follow the provided semantic-label reference; do not render '
              'the output as a depth colormap. Preserve object identity, texture, and '
              'color across frames.')
    (dest / 'prompt.txt').write_text(prompt + '\n')
    (dest / 'reference').mkdir()
    legend_path = dest / 'reference' / 'semantic_label_legend.json'
    shutil.copyfile(SEMANTIC_LEGEND, legend_path)
    reference_path = dest / 'reference' / 'source_freeze.json'
    shutil.copyfile(TASK_ROOT / 'reference' / 'source-freeze.json', reference_path)
    reference_assets = [
        {'path': f'reference/{path.name}', 'mime_type': 'application/json',
         'bytes': path.stat().st_size, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
         'properties': {}}
        for path in (legend_path, reference_path)
    ]
    metadata = {'schema_version':'1.0','sample_id':sample_id,'task':{'id':TASK_ID,'name':TASK_NAME,'modality':'rv2v'},'source':{'dataset':'TartanAir V2','split':f'{ENVIRONMENT}/{DIFFICULTY}','sample_id':f'{trajectory}:frames-{start:06d}-{start+length-1:06d}','uri':'s3://__OMNI_RV2V_BUCKET__/raw/taxonomy/Task_537_semantic_depth_to_rgb_video_synthesis_data-pipeline/'},'media':{'input':{'file':'input_video.mp4','width':1280,'height':640,'fps':FPS,'num_frames':length},'target':{'file':'target_video.mp4','width':WIDTH,'height':HEIGHT,'fps':FPS,'num_frames':length}},'reference':{'directory':'reference','assets':reference_assets},'pipeline':{'name':PIPELINE_NAME,'version':PIPELINE_VERSION,'commit':commit},'optional':{'environment':ENVIRONMENT,'difficulty':DIFFICULTY,'camera':CAMERA,'depth_range_meters':[DEPTH_MIN_METERS,DEPTH_MAX_METERS],'semantic_color_table':'Task-537-v1'},'identity':{'sample_fingerprint':''}}
    metadata['identity']['sample_fingerprint'] = compute_sample_fingerprint(metadata)
    validate_metadata(metadata, sample_id=sample_id)
    (dest / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return sample_id
