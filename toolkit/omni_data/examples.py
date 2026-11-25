"""Self-generated teaching tasks and independent decoded-media semantic checks."""
from pathlib import Path
from . import media

WIDTH, HEIGHT, FPS, FRAMES = 96, 64, 6, 12
BACKGROUND, WHITE, CYAN = (18, 24, 34), (230, 230, 230), (30, 190, 235)
TV_PROMPT = 'Color only the moving square cyan. Preserve the circle, background, positions and motion.'
RV_PROMPT = 'Match the shape shown in the reference image and color only that moving object cyan. Preserve the other object, background, positions and motion.'
TV_TASK = {'id': 'DemoTV', 'name': 'cyan-square', 'modality': 'tv2v',
           'description': 'Select the square by instruction, preserve the scene and its motion.'}
RV_TASK = {'id': 'DemoRV', 'name': 'reference-shape', 'modality': 'rv2v',
           'description': 'Select an object by the reference silhouette, then recolor it.',
           'reference_role': 'A static silhouette selects square or circle; it does not show the answer video.'}


def draw_shape(frame, shape, x, y, color, radius=7):
    for yy in range(y - radius, y + radius + 1):
        for xx in range(x - radius, x + radius + 1):
            if shape == 'square' or (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2:
                if 0 <= xx < WIDTH and 0 <= yy < HEIGHT:
                    offset = (yy * WIDTH + xx) * 3
                    frame[offset:offset + 3] = bytes(color)


def build(mode, index, seed):
    selected = 'square' if mode == 'tv2v' or (index + seed) % 2 == 0 else 'circle'
    x0 = 15 + (index * 7 + seed) % 19
    speed = 1 + (index + seed) % 2
    inputs, targets = [], []
    for frame_id in range(FRAMES):
        inp = bytearray(bytes(BACKGROUND) * (WIDTH * HEIGHT))
        out = bytearray(inp)
        for shape, x, y in [('square', x0 + speed * frame_id, 17), ('circle', 77 - frame_id, 47)]:
            draw_shape(inp, shape, x, y, WHITE)
            draw_shape(out, shape, x, y, CYAN if shape == selected else WHITE)
        inputs.append(bytes(inp))
        targets.append(bytes(out))
    reference = {}
    if mode == 'rv2v':
        frame = bytearray(bytes(BACKGROUND) * (WIDTH * HEIGHT))
        draw_shape(frame, selected, WIDTH // 2, HEIGHT // 2, WHITE)
        reference = {'reference/selection.png': {'bytes': media.png(bytes(frame), WIDTH, HEIGHT),
                     'mime_type': 'image/png', 'properties': {'width': WIDTH, 'height': HEIGHT}}}
    return {'width': WIDTH, 'height': HEIGHT, 'fps': FPS, 'input': inputs, 'target': targets,
            'prompt': TV_PROMPT if mode == 'tv2v' else RV_PROMPT, 'reference': reference,
            'facts': {'selected_shape': selected, 'x0': x0, 'square_speed': speed,
                      'selection_rule': 'instruction' if mode == 'tv2v' else 'reference_silhouette'}}


def components(frame):
    foreground = {i for i in range(WIDTH * HEIGHT) if min(frame[i * 3:i * 3 + 3]) > 150}
    found = []
    while foreground:
        first = foreground.pop()
        component, pending = {first}, [first]
        while pending:
            value = pending.pop()
            x, y = value % WIDTH, value // WIDTH
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                xx, yy = x + dx, y + dy
                other = yy * WIDTH + xx
                if 0 <= xx < WIDTH and 0 <= yy < HEIGHT and other in foreground:
                    foreground.remove(other)
                    component.add(other)
                    pending.append(other)
        if len(component) > 50:
            found.append(component)
    return found


def shape_of(component):
    xs, ys = [i % WIDTH for i in component], [i // WIDTH for i in component]
    fill = len(component) / ((max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1))
    return 'square' if fill > 0.90 else 'circle'


def centroid(component):
    return (sum(i % WIDTH for i in component) / len(component), sum(i // WIDTH for i in component) / len(component))


def semantic_check(sample, metadata):
    errors = []
    sample = Path(sample)
    mode = metadata['task']['modality']
    selected = 'square'
    if mode == 'rv2v':
        ref = media.decode(sample / 'reference/selection.png', WIDTH, HEIGHT)
        objects = components(ref[0])
        if len(objects) != 1:
            return ['Reference must contain exactly one recognizable silhouette']
        selected = shape_of(objects[0])
    expected_prompt = TV_PROMPT if mode == 'tv2v' else RV_PROMPT
    if (sample / 'prompt.txt').read_text().strip() != expected_prompt:
        errors.append('instruction does not match this example task definition')
    if selected != metadata['optional']['semantic_facts']['selected_shape']:
        errors.append('Reference selection and recorded task facts disagree')
    inp = media.decode(sample / 'input_video.mp4', WIDTH, HEIGHT)
    out = media.decode(sample / 'target_video.mp4', WIDTH, HEIGHT)
    if len(inp) != len(out) or len(inp) != FRAMES:
        return errors + ['Input and Target must have the expected aligned frames']
    centers = []
    for frame_id, (a, b) in enumerate(zip(inp, out)):
        objects = components(a)
        by_shape = {shape_of(c): c for c in objects}
        if len(objects) != 2 or set(by_shape) != {'square', 'circle'}:
            errors.append(f'frame {frame_id}: Input must contain one square and one circle')
            continue
        wanted = by_shape[selected]
        cyan = {i for i in range(WIDTH * HEIGHT) if b[i * 3] < 100 and b[i * 3 + 1] > 130 and b[i * 3 + 2] > 160}
        iou = len(cyan & wanted) / max(1, len(cyan | wanted))
        if iou < 0.80:
            errors.append(f'frame {frame_id}: highlighted shape does not match instruction/Reference')
        if cyan:
            ca, cb = centroid(wanted), centroid(cyan)
            if abs(ca[0] - cb[0]) > 1 or abs(ca[1] - cb[1]) > 1:
                errors.append(f'frame {frame_id}: selected object moved relative to Input')
        centers.append(centroid(wanted))
        # Exclude only a narrow compression boundary around the selected object.
        excluded = {yy * WIDTH + xx for i in wanted for xx in range(max(0, i % WIDTH - 3), min(WIDTH, i % WIDTH + 4))
                    for yy in range(max(0, i // WIDTH - 3), min(HEIGHT, i // WIDTH + 4))}
        outside = [i for i in range(WIDTH * HEIGHT) if i not in excluded]
        mae = sum(abs(a[i * 3 + c] - b[i * 3 + c]) for i in outside for c in range(3)) / (len(outside) * 3)
        if mae > 4:
            errors.append(f'frame {frame_id}: unrelated content changed (MAE {mae:.2f})')
    if centers and abs(centers[-1][0] - centers[0][0]) < 8:
        errors.append('Input does not demonstrate the expected motion')
    return errors
