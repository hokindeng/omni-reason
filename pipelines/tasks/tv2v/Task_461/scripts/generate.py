from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((HERE / "source_manifest.json").read_text())
PROMPT_PREFIX = "Watch the video and answer the question. Render the answer in a separate panel below the video: "


def probe(path: Path) -> dict:
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    data = json.loads(subprocess.check_output(cmd, text=True))
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    fps_n, fps_d = (int(x) for x in video["r_frame_rate"].split("/"))
    return {"width": int(video["width"]), "height": int(video["height"]),
            "fps": fps_n / fps_d, "num_frames": int(video.get("nb_frames") or 0),
            "audio_streams": sum(s.get("codec_type") == "audio" for s in data["streams"]),
            "codec": video.get("codec_name"), "pix_fmt": video.get("pix_fmt")}


def font_pair(size: int):
    candidates = [
        ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ]
    for normal, bold in candidates:
        if Path(normal).exists() and Path(bold).exists():
            return ImageFont.truetype(normal, size), ImageFont.truetype(bold, size)
    raise RuntimeError("No deterministic TrueType font found")


def wrap(draw, text: str, font, width: int, margin: int):
    lines, line = [], ""
    for word in text.split():
        candidate = (line + " " + word).strip()
        if line and draw.textlength(candidate, font=font) > width - 2 * margin:
            lines.append(line)
            line = word
        else:
            line = candidate
    lines.append(line)
    return lines


def normalize(src: Path, dst: Path):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-map", "0:v:0", "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], check=True)


def render(src: Path, dst: Path, answer: str):
    info = probe(src)
    w, h, fps = info["width"], info["height"], info["fps"]
    # Review renders each pair in a roughly 700px-wide column.  Derive source
    # pixels from that display width so a 540px portrait source and a 1420px
    # landscape source have the same visible typography after CSS resizing.
    review_column_width = 700.0
    display_font_size = 56.0
    scale = w / review_column_width
    margin = max(22, round(28 * scale))
    font, bold = font_pair(max(40, round(display_font_size * scale)))
    reader = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    probe_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    title_lines = wrap(probe_draw, "MODEL ANSWER — SEPARATE PANEL", bold, w, margin)
    answer_lines = wrap(probe_draw, answer, font, w, margin)
    # Keep wrapped answers compact so the panel remains readable without
    # introducing excessive vertical whitespace between lines.
    line_gap = max(42, round(1.12 * font.size))
    title_gap = max(58, round(1.18 * bold.size))
    separator_h = max(26, round(28 * scale))
    panel_h = margin + len(title_lines) * title_gap + margin // 2 + len(answer_lines) * line_gap + margin
    panel_h += panel_h % 2
    total_h = h + separator_h + panel_h
    if total_h % 2:
        panel_h += 1
        total_h += 1
    writer = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", f"{w}x{total_h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)], stdin=subprocess.PIPE)
    frame_bytes = w * h * 3
    while True:
        raw = reader.stdout.read(frame_bytes)
        if len(raw) != frame_bytes:
            break
        frame = Image.frombytes("RGB", (w, h), raw)
        canvas = Image.new("RGB", (w, total_h), "black")
        canvas.paste(frame, (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, h, w, h + separator_h), fill=(57, 107, 131))
        y = h + separator_h + margin
        for line in title_lines:
            draw.text((margin, y), line, fill="white", font=bold)
            y += title_gap
        y += margin // 2
        for line in answer_lines:
            draw.text((margin, y), line, fill="white", font=font)
            y += line_gap
        writer.stdin.write(canvas.tobytes())
    reader.wait(); writer.stdin.close(); writer.wait()
    if reader.returncode or writer.returncode:
        raise RuntimeError("ffmpeg render failed")


def fingerprint(task, source, optional):
    payload = json.dumps({"task": task, "source": source, "optional": optional}, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--expected-commit", required=True)
    args = ap.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    task = {"id": "Task_461", "name": "funqa", "modality": "v2v"}
    for index, item in enumerate(MANIFEST):
        sample_id = f"Task_461_funqa_{index:09d}"
        out = args.output_root / sample_id
        out.mkdir(parents=True, exist_ok=True)
        existing = {p.name for p in out.iterdir()}
        if existing == {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}:
            prior = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            if prior.get("pipeline", {}).get("commit") != args.expected_commit:
                raise RuntimeError(f"refusing to reuse sample with a different commit: {sample_id}")
            continue
        if existing:
            raise RuntimeError(f"refusing partial sample overwrite: {sample_id}")
        src = args.source_root / item["file"]
        if not src.exists():
            raise FileNotFoundError(src)
        normalized = out / "input_video.mp4"
        normalize(src, normalized)
        render(normalized, out / "target_video.mp4", item["answer"])
        (out / "prompt.txt").write_text(PROMPT_PREFIX + item["question"], encoding="utf-8")
        source = {"dataset": "FunQA", "split": item["subset"], "sample_id": item["file"],
                  "uri": "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_461_funqa_data-pipeline/"}
        optional = {"subset": item["subset"], "question_task": item["task"], "answer": item["answer"]}
        metadata = {"schema_version": "1.2", "sample_id": sample_id, "task": task, "source": source,
                    "media": {"input": {"file": "input_video.mp4", **probe(normalized)},
                              "target": {"file": "target_video.mp4", **probe(out / "target_video.mp4")}},
                    "pipeline": {"name": "Task_461_funqa", "version": "0.1.0", "commit": args.expected_commit},
                    "optional": optional, "identity": {"sample_fingerprint": fingerprint(task, source, optional)}}
        for role in ("input", "target"):
            metadata["media"][role].pop("audio_streams", None); metadata["media"][role].pop("codec", None); metadata["media"][role].pop("pix_fmt", None)
        (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        assert probe(normalized)["audio_streams"] == 0 and probe(out / "target_video.mp4")["audio_streams"] == 0


if __name__ == "__main__":
    main()
