#!/usr/bin/env python3
"""Build a local, explicitly noncanonical Task_289 semantic-window preview."""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import boto3
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import sha256_file, video_metadata  # noqa: E402
from scripts.audit_samples import audit_media, require_video_only  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    ENCODER_PRESET,
    INPUT_CRF,
    PROMPT,
    VIDEO_FPS,
)
from src.pipeline.manifest import load_manifest  # noqa: E402
from src.pipeline.pipeline import status_bar_metadata, validate_raw_head  # noqa: E402
from src.pipeline.render import render_video  # noqa: E402
from src.pipeline.s3io import download_raw_clip  # noqa: E402
from src.pipeline.semantic import (  # noqa: E402
    SemanticWindowConfig,
    build_semantic_state_runs,
    plan_semantic_windows,
    slice_annotation_segments,
    summarize_window_plan,
)

PREVIEW_SCHEMA = "task289-semantic-window-design-preview/1"
DEFAULT_SOURCE_ID = (
    "nusar-2021_action_both_9023-c09c_9023_user_id_2021-02-03_133550::e1"
)


def frames(seconds: float) -> int:
    value = round(seconds * VIDEO_FPS)
    if value <= 0:
        raise ValueError("preview durations must map to positive frame counts")
    return value


def extract_frame_window(source: Path, destination: Path, start: int, end: int) -> None:
    if not 0 <= start < end:
        raise ValueError("invalid preview extraction window")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vf",
        (
            f"trim=start_frame={start}:end_frame={end},"
            f"setpts=N/({VIDEO_FPS}*TB)"
        ),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        ENCODER_PRESET,
        "-crf",
        str(INPUT_CRF),
        "-pix_fmt",
        "yuv420p",
        "-fps_mode",
        "cfr",
        "-r",
        str(VIDEO_FPS),
        "-movflags",
        "+faststart",
        "-threads",
        "2",
        str(destination),
    ]
    subprocess.run(command, check=True)
    observed = video_metadata(destination)
    if int(observed["num_frames"]) != end - start:
        destination.unlink(missing_ok=True)
        raise ValueError("preview Input extraction frame count drift")


def choose_preview_windows(windows: list[dict[str, Any]], limit: int) -> list[int]:
    selectors = [
        lambda window: "stable-neutral-midpoint"
        in {window["left_boundary_reason"], window["right_boundary_reason"]}
        and int(window["facts"]["correction_gray_frames"]) == 0,
        lambda window: int(window["facts"]["correction_gray_frames"]) > 0,
        lambda window: "state-boundary-fallback"
        in {window["left_boundary_reason"], window["right_boundary_reason"]}
        and window["facts"]["visible_transition_count"] > 0,
    ]
    selected: list[int] = []
    for selector in selectors:
        match = next(
            (
                int(window["window_index"])
                for window in windows
                if int(window["window_index"]) not in selected and selector(window)
            ),
            None,
        )
        if match is not None:
            selected.append(match)
        if len(selected) >= limit:
            return selected
    for window in windows:
        index = int(window["window_index"])
        if index not in selected:
            selected.append(index)
        if len(selected) >= limit:
            break
    return selected


def project_manifest_population(
    manifest: dict[str, Any], config: SemanticWindowConfig
) -> dict[str, Any]:
    process_view_counts = Counter(
        int(candidate["process_index"])
        for candidate in manifest["source_candidates"]
    )
    durations: list[int] = []
    boundaries: Counter[str] = Counter()
    base_frames = 0
    source_frames = 0
    forced_windows = 0
    gray_only_windows = 0
    for process_index, view_count in sorted(process_view_counts.items()):
        process = manifest["processes"][process_index]
        total_frames = int(process["expected_num_frames"])
        runs = build_semantic_state_runs(
            process["fine_segments"], process["mistake_segments"], total_frames
        )
        windows = plan_semantic_windows(runs, total_frames=total_frames, config=config)
        for window in windows:
            durations.extend([int(window["num_frames"])] * view_count)
            base_frames += int(window["base_num_frames"]) * view_count
            source_frames += int(window["num_frames"]) * view_count
            forced_windows += int(bool(window["requires_confirmation"])) * view_count
            gray_only_windows += int(
                set(window["facts"]["status_frame_counts"]) == {"none"}
            ) * view_count
            if window["right_boundary_reason"] != "process-end":
                boundaries[str(window["right_boundary_reason"])] += view_count
    durations.sort()

    def percentile(fraction: float) -> float:
        position = round((len(durations) - 1) * fraction)
        return durations[position] / VIDEO_FPS

    return {
        "candidate_count": len(manifest["candidates"]),
        "process_count": len(process_view_counts),
        "window_count": len(durations),
        "windows_per_candidate": len(durations) / len(manifest["candidates"]),
        "duration_seconds": {
            "minimum": min(durations) / VIDEO_FPS,
            "median": percentile(0.5),
            "p90": percentile(0.9),
            "maximum": max(durations) / VIDEO_FPS,
        },
        "interior_cut_counts": dict(sorted(boundaries.items())),
        "forced_window_count": forced_windows,
        "gray_only_window_count": gray_only_windows,
        "context_frame_increase_ratio": source_frames / base_frames,
        "extra_context_hours": (source_frames - base_frames) / VIDEO_FPS / 3600,
    }


def review_focus(sample: dict[str, Any]) -> str:
    facts = sample["facts"]
    reasons = {sample["left_boundary_reason"], sample["right_boundary_reason"]}
    if int(facts["correction_gray_frames"]) > 0:
        return "correction 内的灰段保留在片内，没有当作安全切点"
    if "stable-neutral-midpoint" in reasons:
        return "在持续至少 0.5 秒的安全灰段中点切分"
    if "state-boundary-fallback" in reasons:
        return "附近没有安全灰段：贴官方状态边界切，并保留两侧上下文"
    return "强制长度 fallback：需排除或人工确认"


def viewing_cue(sample: dict[str, Any]) -> str:
    metadata = sample["metadata"]
    gray_correction = [
        run
        for run in metadata["window"]["state_runs"]
        if run["status"] == "none"
        and "correction" in run.get("active_source_labels", [])
    ]
    if gray_correction:
        intervals = ", ".join(
            (
                f"{int(run['start_frame']) / VIDEO_FPS:.2f}–"
                f"{int(run['end_frame_exclusive']) / VIDEO_FPS:.2f}s"
            )
            for run in gray_correction
        )
        return f"重点拖到 {intervals}：这些灰帧属于 correction，应留在片内。"
    reasons = {sample["left_boundary_reason"], sample["right_boundary_reason"]}
    if "stable-neutral-midpoint" in reasons:
        return "看开头和结尾的灰色余量：切点位于稳定灰段中部，没有截断中间动作。"
    if "state-boundary-fallback" in reasons:
        return "看末尾从红色 MISTAKE 转为绿色 OK；额外 0.5 秒让转场不贴着片尾。"
    return "检查强制切点两侧是否仍有足够语义；不清楚则排除此窗口。"


def render_timeline(metadata: dict[str, Any]) -> str:
    window = metadata["window"]
    total = int(window["num_frames"])
    parts: list[str] = []
    for run in window["state_runs"]:
        duration = int(run["end_frame_exclusive"]) - int(run["start_frame"])
        labels = ", ".join(run.get("action_labels", [])) or "no fine action"
        title = (
            f"{run['status']} · frames {run['start_frame']}–"
            f"{run['end_frame_exclusive']} · {labels}"
        )
        parts.append(
            f'<span class="segment status-{html.escape(str(run["status"]))}" '
            f'style="width:{100 * duration / total:.6f}%" '
            f'title="{html.escape(title, quote=True)}"></span>'
        )
    return "".join(parts)


def git_identity() -> tuple[str, bool]:
    repository = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    head = subprocess.run(
        ["git", "-C", repository, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", repository, "status", "--porcelain=v1"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        ).stdout
    )
    return head, dirty


def render_html(payload: dict[str, Any]) -> str:
    cards: list[str] = []
    for sample in payload["samples"]:
        facts = sample["facts"]
        metadata = sample["metadata"]
        audit = metadata["media_audit"]
        errors = ", ".join(facts["error_types"]) or "none"
        statuses = ", ".join(facts["status_frame_counts"])
        exact_metadata = html.escape(
            json.dumps(metadata, ensure_ascii=False, indent=2)
        )
        exact_prompt = html.escape(sample["prompt"])
        cards.append(
            f"""
            <section class="card">
              <h2>{html.escape(sample['preview_sample_id'])} · {sample['duration_seconds']:.2f}s</h2>
              <p class="focus"><strong>这段看什么：</strong>{html.escape(review_focus(sample))}</p>
              <p><strong>选择原因：</strong>{html.escape(review_focus(sample))}<br>
                 <strong>来源：</strong>{html.escape(payload['source_id'])}，frames {sample['source_start_frame']}–{sample['source_end_frame_exclusive']}<br>
                 <strong>切点：</strong>{html.escape(sample['left_boundary_reason'])} → {html.escape(sample['right_boundary_reason'])}；
                 左/右上下文 {sample['left_context_overlap_frames'] / VIDEO_FPS:.2f}s / {sample['right_context_overlap_frames'] / VIDEO_FPS:.2f}s</p>
              <p><strong>Status:</strong> {html.escape(statuses)} &nbsp;
                 <strong>Visible transitions:</strong> {facts['visible_transition_count']} &nbsp;
                 <strong>Correction-gray:</strong> {facts['correction_gray_frames'] / VIDEO_FPS:.2f}s &nbsp;
                 <strong>Error types:</strong> {html.escape(errors)}</p>
              <div class="timeline" aria-label="gray, green and red status timeline">{render_timeline(metadata)}</div>
              <p class="cue"><strong>观看提示：</strong>{html.escape(viewing_cue(sample))}</p>
              <div class="pair">
                <figure><figcaption>Input</figcaption><video controls preload="metadata" src="{sample['directory']}/input_video.mp4"></video></figure>
                <figure><figcaption>Target</figcaption><video controls preload="metadata" src="{sample['directory']}/target_video.mp4"></video></figure>
              </div>
              <h3>完整 exact Prompt</h3>
              <pre class="prompt">{exact_prompt}</pre>
              <p class="pass"><strong>自动检查 PASS：</strong>{audit['decoded_frames']} 帧逐帧同步；
                 状态色最大通道误差 {audit['status_color_max_channel_error']:.3f}；
                 状态条外抽样 PSNR {audit['outside_bar_sampled_psnr_db']:.3f} dB。</p>
              <details><summary>展开完整 preview metadata 与 audit</summary><pre>{exact_metadata}</pre></details>
              <p><a href="{sample['directory']}/preview.json">下载同一份 exact preview.json</a> ·
                 <a href="{sample['directory']}/prompt.txt">下载 exact prompt.txt</a></p>
            </section>
            """
        )
    summary = payload["plan_summary"]
    parameters = payload["parameters_seconds"]
    projection = payload["manifest_projection"]
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Task 289 semantic-window design preview</title>
<style>
body{{font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:0;background:#f4f6f8;color:#18212b}}
main{{max-width:1180px;margin:auto;padding:28px}} .warning{{background:#fff3cd;border:1px solid #e3bd56;padding:14px 18px;border-radius:10px}}
.card{{background:white;border:1px solid #d9e0e7;border-radius:12px;padding:18px;margin:20px 0;box-shadow:0 2px 8px #0001}}
.focus{{border-left:4px solid #3569c8;background:#eef4ff;padding:8px 12px}}
.identity{{width:100%;border-collapse:collapse;margin:18px 0;background:#fff}} .identity th,.identity td{{border:1px solid #d9e0e7;padding:8px;text-align:left;vertical-align:top}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} figure{{margin:0}} figcaption{{font-weight:700;margin-bottom:7px}}
video{{display:block;width:100%;background:#111;border-radius:8px}} code{{background:#edf1f5;padding:2px 5px;border-radius:4px;overflow-wrap:anywhere}}
.timeline{{height:18px;display:flex;overflow:hidden;border:1px solid #71808f;border-radius:5px;background:#777}} .segment{{height:100%}} .status-none{{background:#77818b}} .status-ok{{background:#19ad59}} .status-mistake{{background:#e8413b}}
.cue{{font-size:.95rem;color:#34485c}} pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#101820;color:#e8eef4;padding:14px;border-radius:8px;max-height:520px;overflow:auto}}
.pass{{background:#e8f7ed;border:1px solid #7ec795;padding:10px 12px;border-radius:8px}} details{{margin-top:14px}} summary{{cursor:pointer;font-weight:700}}
@media(max-width:760px){{.pair{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>Task 289 语义切片效果预览</h1>
<div class="warning"><strong>NON-CANONICAL DESIGN PREVIEW：</strong>这是未提交、未发布到 Validation/Final、未继承旧 Gate B PASS 的设计预览；不能作为 Owner 或 Human Evaluator 的正式 Gate 决定。</div>
<table class="identity"><tbody>
<tr><th>Workflow</th><td>engineering-workflow/3.5.0</td><th>Preview Stage</th><td>Design pilot outside formal Gate B</td></tr>
<tr><th>Current formal PR</th><td><a href="https://github.com/example-org/tv2v-reasoning/pull/{payload['pr_number']}">#{payload['pr_number']}</a></td><th>Full head</th><td><code>{html.escape(payload['repository_head'])}</code></td></tr>
<tr><th>Implementation binding</th><td colspan="3">Uncommitted noncanonical working-tree preview on top of the listed head (dirty={str(payload['repository_dirty']).lower()})</td></tr>
<tr><th>Evidence identity</th><td colspan="3"><code>{html.escape(payload['plan_sha256'])}</code> · <a href="window_plan.json">完整 window plan</a></td></tr>
<tr><th>Review scale</th><td colspan="3">{len(payload['samples'])}/{summary['window_count']} selected windows from one frozen source clip；{2 * len(payload['samples'])} videos；完整源流程 {payload['source_duration_seconds']:.2f}s</td></tr>
<tr><th>Population impact</th><td colspan="3">只规划不生成媒体的全清单试算：{projection['candidate_count']} 条长 clip → {projection['window_count']:,} 个短窗，平均 {projection['windows_per_candidate']:.2f} 窗/clip；中位 {projection['duration_seconds']['median']:.2f}s；上下文使帧量增加 {(projection['context_frame_increase_ratio'] - 1) * 100:.2f}%（约 {projection['extra_context_hours']:.2f} 小时）。</td></tr>
<tr><th>Publication boundary</th><td colspan="3">只公开这 {len(payload['samples'])} 组派生 Input/Target、Prompt、preview metadata 和完整 window plan；不公开完整 Raw，不写 canonical Validation/Final/S3。</td></tr>
</tbody></table>
<p>来源：<code>{html.escape(payload['source_id'])}</code>。临时参数：目标 {parameters['target']:.1f}s、范围 {parameters['minimum']:.1f}–{parameters['maximum']:.1f}s、灰段至少 {parameters['neutral_gap']:.1f}s、fallback 边界两侧各保留 {parameters['boundary_context']:.1f}s。</p>
<p>该完整流程被规划为 {summary['window_count']} 段；中位 {summary['duration_seconds']['median']:.2f}s，P90 {summary['duration_seconds']['p90']:.2f}s；含 mistake 的窗口 {summary['mistake_window_count']} 段，需进一步确认的 forced 窗口 {summary['forced_window_count']} 段。</p>
{''.join(cards)}
</main></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "manifests" / "selected_manifest_v3.json"
    )
    parser.add_argument("--source-id", default=DEFAULT_SOURCE_ID)
    parser.add_argument("--raw-video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--target-seconds", type=float, default=6.0)
    parser.add_argument("--min-seconds", type=float, default=3.0)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--neutral-gap-seconds", type=float, default=0.5)
    parser.add_argument("--boundary-context-seconds", type=float, default=0.5)
    parser.add_argument("--preview-count", type=int, default=3)
    parser.add_argument("--window-indices", nargs="+", type=int)
    parser.add_argument("--pr-number", type=int, default=582)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; preview generation refuses overwrite")
    if args.preview_count <= 0:
        parser.error("preview-count must be positive")

    config = SemanticWindowConfig(
        target_frames=frames(args.target_seconds),
        min_frames=frames(args.min_seconds),
        max_frames=frames(args.max_seconds),
        neutral_min_frames=frames(args.neutral_gap_seconds),
        boundary_context_frames=frames(args.boundary_context_seconds),
    )
    manifest = load_manifest(args.manifest)
    candidate = next(
        (
            item
            for item in manifest["source_candidates"]
            if item["source_id"] == args.source_id
        ),
        None,
    )
    if candidate is None:
        parser.error(f"unknown source-id: {args.source_id}")
    process = manifest["processes"][candidate["process_index"]]
    state_runs = build_semantic_state_runs(
        process["fine_segments"],
        process["mistake_segments"],
        int(process["expected_num_frames"]),
    )
    windows = plan_semantic_windows(
        state_runs,
        total_frames=int(process["expected_num_frames"]),
        config=config,
    )
    summary = summarize_window_plan(windows, VIDEO_FPS)
    manifest_projection = project_manifest_population(manifest, config)
    selected_indices = (
        list(args.window_indices)
        if args.window_indices
        else choose_preview_windows(windows, args.preview_count)
    )
    if len(selected_indices) != len(set(selected_indices)):
        parser.error("window-indices contain duplicates")
    by_index = {int(window["window_index"]): window for window in windows}
    missing = sorted(set(selected_indices) - set(by_index))
    if missing:
        parser.error(f"unknown window indices: {missing}")

    args.output.mkdir(parents=True)
    plan_payload = {
        "schema": PREVIEW_SCHEMA,
        "status": "NON_CANONICAL_DESIGN_PREVIEW",
        "source_manifest": args.manifest.name,
        "source_manifest_sha256": sha256_file(args.manifest),
        "source_id": candidate["source_id"],
        "parent_sample_id": candidate["sample_id"],
        "sequence_id": candidate["sequence_id"],
        "view": candidate["view"],
        "group_key": candidate["sequence_id"],
        "parameters_frames": config.to_dict(),
        "parameters_seconds": {
            "target": config.target_frames / VIDEO_FPS,
            "minimum": config.min_frames / VIDEO_FPS,
            "maximum": config.max_frames / VIDEO_FPS,
            "neutral_gap": config.neutral_min_frames / VIDEO_FPS,
            "boundary_context": config.boundary_context_frames / VIDEO_FPS,
        },
        "plan_summary": summary,
        "manifest_projection": manifest_projection,
        "selected_window_indices": selected_indices,
        "windows": windows,
    }
    (args.output / "window_plan.json").write_text(
        json.dumps(plan_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.plan_only:
        print(json.dumps({"output": str(args.output), "summary": summary}, sort_keys=True))
        return

    with tempfile.TemporaryDirectory(prefix="task289-semantic-preview-") as temporary_name:
        raw_video = Path(temporary_name) / "raw.mp4"
        if args.raw_video:
            raw_video = args.raw_video
            if not raw_video.is_file():
                raise FileNotFoundError(raw_video)
        else:
            session = (
                boto3.Session(profile_name=args.aws_profile)
                if args.aws_profile
                else boto3.Session()
            )
            raw_head = download_raw_clip(session.client("s3"), candidate["raw_clip_uri"], raw_video)
            clip_sha = validate_raw_head(raw_head, candidate, process)
            if sha256_file(raw_video) != clip_sha:
                raise ValueError("downloaded preview Raw clip SHA-256 mismatch")
        observed_raw = video_metadata(raw_video)
        if int(observed_raw["num_frames"]) != int(process["expected_num_frames"]):
            raise ValueError("preview Raw frame count differs from manifest")

        samples: list[dict[str, Any]] = []
        for index in selected_indices:
            window = by_index[index]
            directory_name = f"window_{index:04d}"
            directory = args.output / directory_name
            directory.mkdir()
            input_video = directory / "input_video.mp4"
            target_video = directory / "target_video.mp4"
            extract_frame_window(
                raw_video,
                input_video,
                int(window["source_start_frame"]),
                int(window["source_end_frame_exclusive"]),
            )
            input_media = video_metadata(input_video)
            render_result = render_video(
                input_video,
                target_video,
                window["state_runs"],
                expected_num_frames=int(window["num_frames"]),
            )
            target_media = render_result["media"]
            require_video_only(input_video)
            require_video_only(target_video)
            audit_metadata = {
                "media": {"input": input_media, "target": target_media},
                "optional": {
                    "state_runs": window["state_runs"],
                    "status_bar": status_bar_metadata(input_media),
                },
            }
            media_audit = audit_media(directory, audit_metadata)
            preview_metadata = {
                "schema": PREVIEW_SCHEMA,
                "status": "NON_CANONICAL_DESIGN_PREVIEW",
                "source_id": candidate["source_id"],
                "parent_sample_id": candidate["sample_id"],
                "group_key": candidate["sequence_id"],
                "window": window,
                "fine_segments": slice_annotation_segments(
                    process["fine_segments"],
                    int(window["source_start_frame"]),
                    int(window["source_end_frame_exclusive"]),
                ),
                "mistake_segments": slice_annotation_segments(
                    process["mistake_segments"],
                    int(window["source_start_frame"]),
                    int(window["source_end_frame_exclusive"]),
                ),
                "prompt": PROMPT,
                "media": {"input": input_media, "target": target_media},
                "media_audit": media_audit,
                "files": {
                    name: {
                        "size": (directory / name).stat().st_size,
                        "sha256": sha256_file(directory / name),
                    }
                    for name in ("input_video.mp4", "target_video.mp4")
                },
            }
            (directory / "preview.json").write_text(
                json.dumps(preview_metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            (directory / "prompt.txt").write_text(PROMPT + "\n", encoding="utf-8")
            samples.append(
                {
                    "directory": directory_name,
                    "preview_sample_id": (
                        f"{candidate['sample_id']}__semantic_window_{index:04d}"
                    ),
                    "window_index": index,
                    "duration_seconds": int(window["num_frames"]) / VIDEO_FPS,
                    "source_start_frame": window["source_start_frame"],
                    "source_end_frame_exclusive": window["source_end_frame_exclusive"],
                    "left_boundary_reason": window["left_boundary_reason"],
                    "right_boundary_reason": window["right_boundary_reason"],
                    "left_context_overlap_frames": window[
                        "left_context_overlap_frames"
                    ],
                    "right_context_overlap_frames": window[
                        "right_context_overlap_frames"
                    ],
                    "facts": window["facts"],
                    "prompt": PROMPT,
                    "metadata": preview_metadata,
                }
            )

    repository_head, repository_dirty = git_identity()
    page_payload = {
        "source_id": candidate["source_id"],
        "source_duration_seconds": int(process["expected_num_frames"]) / VIDEO_FPS,
        "pr_number": args.pr_number,
        "repository_head": repository_head,
        "repository_dirty": repository_dirty,
        "plan_sha256": sha256_file(args.output / "window_plan.json"),
        "parameters_seconds": plan_payload["parameters_seconds"],
        "plan_summary": summary,
        "manifest_projection": manifest_projection,
        "samples": samples,
    }
    (args.output / "index.html").write_text(render_html(page_payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "selected_window_indices": selected_indices,
                "summary": summary,
                "status": "PASS",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
