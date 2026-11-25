#!/usr/bin/env python3
# B (green-screen -> real background): INPUT = subject on a green screen (DAVIS real mask),
# TARGET = the ORIGINAL DAVIS video (real footage, real GT). Fully self-contained from DAVIS,
# no external backgrounds. Emits the 4-file sample box per sample. Runs on winnie-task15-b EC2.
import os, io, json
from remotezip import RemoteZip
from PIL import Image, ImageFilter
import numpy as np
import imageio.v2 as imageio

OUT = os.path.expanduser('~/out'); os.makedirs(OUT, exist_ok=True)
DAVIS = dict(l.rstrip('\n').split('|', 1) for l in open(os.path.expanduser('~/presigned_davis.txt')))['DAVIS']
NF, W = 48, 640
GREEN = np.array([0, 177, 64], dtype='float32')   # standard chroma-key green
SUBS = ['blackswan', 'dog', 'camel']
# English background descriptions (preview: hand-written from QA of the real DAVIS footage;
# batch: auto-caption each target clip with an image-captioning model such as BLIP-2).
SPEC = {
    'blackswan': dict(subject='a black swan gliding on water',
        scene=('a calm natural pond in a park. The swan floats on dark, gently rippling water near the far bank; '
               'dense green foliage and leafy shrubs line the shore behind it, a pale concrete-edged waterline runs '
               'across the middle, and soft reflections of the greenery shimmer on the water surface.')),
    'dog': dict(subject='a golden-retriever puppy running',
        scene=('an open outdoor field of dry, sun-bleached tan grass with a few green blades at the edges. The ground '
               'streaks past with natural motion blur as the puppy bounds forward, bright daylight, shallow depth of field.')),
    'camel': dict(subject='a Bactrian (two-hump) camel walking',
        scene=('a sandy outdoor zoo enclosure. A rustic wooden post-and-rail fence runs horizontally behind the camel, '
               'with green trees and bushes beyond it and a thatched straw roof at the upper right; the ground is pale '
               'packed dirt with a few scattered stones.')),
}

def seq_of(n): return os.path.basename(os.path.dirname(n))
def even(im): w, h = im.size; return im.crop((0, 0, w-(w % 2), h-(h % 2)))
def rw(im): w, h = im.size; return even(im.resize((W, int(round(h*W/w))), Image.LANCZOS))
def mp4(path, frames, fps=12):
    wr = imageio.get_writer(path, fps=fps, codec='libx264', quality=7, macro_block_size=1, pixelformat='yuv420p')
    for f in frames: wr.append_data(f)
    wr.close()

print('opening DAVIS central directory...')
z = RemoteZip(DAVIS)
jpgs = [n for n in z.namelist() if '/JPEGImages/' in n and n.lower().endswith('.jpg')]
pngs = [n for n in z.namelist() if '/Annotations/' in n and n.lower().endswith('.png')]
def frames_of(seq, kind):
    src = jpgs if kind == 'jpg' else pngs
    return sorted(n for n in src if seq_of(n) == seq)[:NF]
def load_rgb(n): return rw(Image.open(io.BytesIO(z.read(n))).convert('RGB'))
def load_mask(n, size):
    a = np.array(Image.open(io.BytesIO(z.read(n))))
    if a.ndim == 3: a = a.sum(2)
    m = Image.fromarray((a > 0).astype('uint8')*255).resize(size, Image.NEAREST)
    return np.asarray(m.filter(ImageFilter.GaussianBlur(0.8))).astype('float32')/255.0

for i, seq in enumerate(SUBS):
    d = os.path.join(OUT, f'sample_{i:02d}'); os.makedirs(d, exist_ok=True)
    sf, af = frames_of(seq, 'jpg'), frames_of(seq, 'png')
    n = min(len(sf), len(af)); sf, af = sf[:n], af[:n]
    if n == 0: print('!! no frames for', seq); continue
    orig = [load_rgb(x) for x in sf]; size = orig[0].size
    green = []
    for fr, an in zip(orig, af):
        m = load_mask(an, size)[..., None]
        green.append((np.asarray(fr).astype('float32')*m + GREEN*(1-m)).clip(0, 255).astype('uint8'))
    # ---- 4-file sample box ----
    mp4(os.path.join(d, 'input.mp4'), green)                                  # 输入①: 绿幕+主体(合成)
    mp4(os.path.join(d, 'target.mp4'), [np.asarray(x) for x in orig])         # 答案: 原视频(真实素材!)
    # 输入②: 英文 prompt,详细描述要生成的背景(= 原视频背景 → target 成为唯一答案)。
    # SUBJECT/SCENE 见 SPEC(preview 手写;批量对 target 用 caption 模型如 BLIP-2 自动生成)。
    subj = SPEC.get(seq, {}).get('subject', f'a {seq}')
    scene = SPEC.get(seq, {}).get('scene', 'the real-world scene from the target video')
    prompt = (f"Input: {subj}, filmed against a solid green screen (chroma-key green).\n"
              f"Task: replace the green background with the real-world scene described below, while keeping "
              f"the subject's silhouette, position, scale and motion identical in every frame — regenerate "
              f"only the background, do not alter the subject.\n"
              f"Background to generate: {scene}\n")
    open(os.path.join(d, 'prompt.txt'), 'w').write(prompt)
    meta = {
        'schema': 'v2v-task/1.0', 'task': 'Task_15_background_replacement', 'method': 'B_greenscreen_to_real (text-conditioned)',
        'inputs': [
            {'role': 'greenscreen_video', 'file': 'input.mp4', 'desc': 'subject on a solid green screen (composited with the DAVIS ground-truth mask)'},
            {'role': 'text_prompt', 'file': 'prompt.txt', 'desc': 'describes the target background scene to generate behind the subject'}],
        'target': {'file': 'target.mp4', 'desc': 'the original DAVIS video (subject on its real background) — real footage, no compositing; because the prompt describes THIS background, the target is the unique correct answer'},
        'prompt_file': 'prompt.txt',
        'metadata': {
            'schema': 'v2v-metadata/2.0',
            'subject_source': {'dataset': 'DAVIS-2017', 'sequence': seq, 'mask': 'ground-truth per-frame segmentation'},
            'green_screen': {'rgb': [0, 177, 64], 'composite': 'input = subject*mask + green*(1-mask)', 'feather_px': 0.8,
                             'note': 'green only marks where the model must paint background; the subject region is untouched'},
            'background_prompt': {'subject': subj, 'scene': scene,
                                  'source': 'described from the real DAVIS footage (the target); batch stage will auto-caption per clip (e.g. BLIP-2)'},
            'note': 'B direction: synthesized side (green screen) is the INPUT, real footage is the TARGET. The prompt names the actual background, so this is text-conditioned reconstruction — the real target video is the unique ground truth.',
            'frames': n, 'size': f'{size[0]}x{size[1]}', 'fps': 12, 'pipeline_version': 'task15-b-preview-0.2'}}
    json.dump(meta, open(os.path.join(d, 'metadata.json'), 'w'), ensure_ascii=False, indent=2)
    imageio.imwrite(os.path.join(d, 'qa_input.png'), green[len(green)//2])
    imageio.imwrite(os.path.join(d, 'qa_target.png'), np.asarray(orig[len(orig)//2]))
    print(f'sample_{i:02d}: {seq}  ({n} frames, {size[0]}x{size[1]})  input=greenscreen target=real')
print('DONE ->', OUT)
