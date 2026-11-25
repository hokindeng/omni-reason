from __future__ import annotations

import asyncio
import importlib.metadata
import json
import os
import platform
import tempfile
import time
import uuid
from pathlib import Path

from agents.models.openai_provider import OpenAIProvider
from filelock import FileLock
from openai import APIError, AsyncOpenAI

from .agent import HumanReviewRequired, usage_summary
from .api_concurrency import AdaptiveAPIClient
from .media import stage
from .models import Config, Sample, load_dataset
from .prompts import instructions, task_messages
from .protocols import EvaluationContext, load_protocol, protocol_hash
from .sandbox import DockerSandbox, capacity, cleanup_run, preflight
from .scheduler import RetryExhaustedError, Store, TerminalJobError, schedule
from .sdk import run_config as sdk_run_config
from .trajectory import Recorder, digest, write_json

ASSETS = Path(__file__).parent / "assets"


def source_hash() -> str:
    root = Path(__file__).parent
    return digest(
        "\n".join(p.name + ":" + p.read_text(encoding="utf-8") for p in sorted(root.glob("*.py")))
    )


def initialize(
    dataset: Path,
    output: Path,
    config: Config,
    *,
    skill: Path | None = None,
    policy: Path | None = None,
    review: Path | None = None,
    task_skills: Path | None = None,
) -> None:
    samples = load_dataset(dataset)
    protocol = load_protocol(config.protocol)
    # Never reuse a run folder accidentally.
    output.mkdir(parents=True, exist_ok=False)
    snapshots = output / "snapshots"
    snapshots.mkdir()
    hashes = {}
    for name, custom in (("policy.json", policy), ("review.md", review)):
        text = (custom or ASSETS / name).read_text(encoding="utf-8")
        (snapshots / name).write_text(text, encoding="utf-8")
        hashes[name] = digest(text)
    # The mode owns its instruction file and any data it needs; the core only
    # stores and hash-binds what the mode declares.
    getter = getattr(protocol, "instruction_file", None)
    instruction_name = getter() if callable(getter) else "INSTRUCTIONS.md"
    default = getattr(protocol, "default_instruction", None)
    instruction_text = (
        skill.read_text(encoding="utf-8") if skill else (default() if callable(default) else "")
    )
    if not instruction_text.strip():
        raise ValueError(
            "The selected mode provides no instruction text; a mode must supply its own "
            "instructions or be given one with --skill"
        )
    (snapshots / instruction_name).write_text(instruction_text, encoding="utf-8")
    hashes[instruction_name] = digest(instruction_text)
    extra = getattr(protocol, "snapshots", None)
    for name, text in (extra(config) if callable(extra) else {}).items():
        (snapshots / name).write_text(text, encoding="utf-8")
        hashes[name] = digest(text)
    task_skill_map = {}
    if task_skills:
        for task_id, location in json.loads(task_skills.read_text(encoding="utf-8")).items():
            text = (task_skills.parent / location).read_text(encoding="utf-8")
            name = f"task-{digest(task_id)[:16]}.md"
            (snapshots / name).write_text(text, encoding="utf-8")
            hashes[name] = digest(text)
            task_skill_map[task_id] = name
    manifest = {
        "run_id": uuid.uuid4().hex,
        "dataset_base": str(dataset.resolve().parent),
        "config": config.model_dump(),
        "snapshots": hashes,
        "task_skills": task_skill_map,
        "source_sha256": source_hash(),
        "protocol_sha256": protocol_hash(protocol),
        "protocol": {
            "name": protocol.name,
            "version": protocol.version,
            "spec": config.protocol,
        },
        "instruction_file": instruction_name,
        "environment": {
            "python": platform.python_version(),
            "openai-agents": importlib.metadata.version("openai-agents"),
            "openai": importlib.metadata.version("openai"),
        },
    }
    write_json(output / "run.json", manifest)
    store = Store(output / "state.sqlite")
    try:
        # Only persist the known evaluation schema, never arbitrary labels or secret metadata.
        store.add((s.key, s.model_dump(include=set(Sample.model_fields))) for s in samples)
    finally:
        store.close()


async def run(
    output: Path,
    *,
    resume=False,
    retry_failed=False,
    sandbox_factory=DockerSandbox,
    check_environment=True,
) -> None:
    with FileLock(output / "run.lock", timeout=0):
        manifest = json.loads((output / "run.json").read_text(encoding="utf-8"))
        config = Config.model_validate(manifest["config"])
        protocol = load_protocol(config.protocol)
        if manifest["source_sha256"] != source_hash():
            raise ValueError("Implementation changed; create a new run for reproducible comparison")
        if protocol_hash(protocol) != manifest["protocol_sha256"]:
            raise ValueError("Protocol changed; create a new run")
        texts = {}
        for name, expected in manifest["snapshots"].items():
            texts[name] = (output / "snapshots" / name).read_text(encoding="utf-8")
            if digest(texts[name]) != expected:
                raise ValueError(f"Run snapshot modified: {name}")
        if check_environment:
            if not os.environ.get("OPENAI_API_KEY"):
                raise ValueError("Set OPENAI_API_KEY on the scheduler host; never in the sandbox")
            image_id = await preflight(config)
            if manifest.get("image_id") not in {None, image_id}:
                raise ValueError("Sandbox image changed; create a new run")
            manifest["image_id"] = image_id
            # Execute the inspected immutable image, even if its tag moves during a long run.
            config.image = image_id
            write_json(output / "run.json", manifest)
            if resume:
                await cleanup_run(manifest["run_id"])
        workers = 32 if config.workers == "auto" else config.workers
        if check_environment:
            plan = await capacity(config)
            manifest["concurrency"] = plan
            workers = plan["workers"]
        manifest["effective_workers"] = workers
        write_json(output / "run.json", manifest)
        client = (
            AsyncOpenAI(max_retries=0, http_client=AdaptiveAPIClient(concurrency=workers))
            if check_environment
            else None
        )
        run_settings = (
            sdk_run_config(config, OpenAIProvider(openai_client=client)) if client else None
        )

        async def execute(data: dict, attempt: int) -> dict:
            sample = Sample.model_validate(data)
            folder = output / "samples" / sample.key / f"attempt-{attempt:04d}"
            recorder = Recorder(folder)
            started = time.monotonic()
            recorder.emit(
                "started",
                task_id=sample.task_id,
                sample_id=sample.sample_id,
                attempt=attempt,
                config=config,
                snapshots=manifest["snapshots"],
                environment=manifest["environment"],
                image_id=manifest.get("image_id"),
                protocol=manifest["protocol"],
            )
            try:
                with tempfile.TemporaryDirectory(prefix="videoeval-input-") as temporary:
                    input_dir = Path(temporary)
                    # Docker's unprivileged user needs directory traversal after bind mount.
                    input_dir.chmod(0o755)
                    staging = asyncio.create_task(
                        asyncio.to_thread(
                            stage,
                            sample,
                            Path(manifest["dataset_base"]),
                            input_dir,
                            config.max_media_mb * 1048576,
                        )
                    )
                    try:
                        payload, media_manifest = await asyncio.shield(staging)
                    except asyncio.CancelledError:
                        # Do not remove a directory while a copy thread is still writing into it.
                        await staging
                        raise
                    recorder.emit("task", payload=payload, media=media_manifest)
                    fingerprint_path = output / "samples" / sample.key / "media.json"
                    if fingerprint_path.exists():
                        previous = json.loads(fingerprint_path.read_text(encoding="utf-8"))
                        if previous != media_manifest:
                            raise TerminalJobError("Source media changed between attempts")
                    else:
                        write_json(fingerprint_path, media_manifest)
                    task_skill_name = manifest.get("task_skills", {}).get(sample.task_id)
                    task_skill_text = texts[task_skill_name] if task_skill_name else None
                    base = texts[manifest["instruction_file"]]
                    skill = instructions(base, task_skill_text)
                    # A mode may supply the instructions it will really use, so a
                    # run never stages another mode's instruction file.
                    context = EvaluationContext(
                        payload,
                        None,
                        recorder,
                        config,
                        skill,
                        json.loads(texts["policy.json"]),
                        texts["review.md"],
                        texts,
                        task_skill_text,
                        run_settings,
                    )
                    provider = getattr(protocol, "instructions", None)
                    if callable(provider):
                        composed = provider(context)
                        if composed:
                            skill = composed
                            context.skill = composed
                    # Inject context up front and retain the same content as read-only task files.
                    for directory in (input_dir, folder):
                        (directory / manifest["instruction_file"]).write_text(
                            skill, encoding="utf-8"
                        )
                        write_json(directory / "task.json", payload)
                        write_json(directory / "files.json", media_manifest)
                    write_json(
                        folder / "prompt.json",
                        {"instructions": skill, "messages": task_messages(payload)},
                    )
                    async with sandbox_factory(config, input_dir, manifest["run_id"]) as sandbox:
                        context.sandbox = sandbox
                        result = await protocol.evaluate(context)
                        recorder.emit("artifacts", files=await sandbox.manifest())
                return {
                    "task_id": sample.task_id,
                    "sample_id": sample.sample_id,
                    "protocol": protocol.name,
                    "evaluation": result,
                    "stats": {
                        **usage_summary(recorder, config),
                        "seconds": time.monotonic() - started,
                    },
                    "trajectory": str(folder.relative_to(output)).replace("\\", "/"),
                }
            except APIError as exc:
                recorder.emit("api_failed", error_type=type(exc).__name__, reason=str(exc))
                raise RetryExhaustedError(str(exc)) from exc
            except HumanReviewRequired as exc:
                recorder.emit(
                    "human_review_required", reason=str(exc), task_terminated=True, retry=False
                )
                raise TerminalJobError(str(exc)) from exc
            except BaseException as exc:
                recorder.emit("error", error_type=type(exc).__name__, reason=str(exc))
                raise
            finally:
                recorder.emit(
                    "finished",
                    seconds=time.monotonic() - started,
                    usage=usage_summary(recorder, config),
                )

        store = Store(output / "state.sqlite")
        try:
            await schedule(
                store,
                execute,
                workers=workers,
                retries=config.retries,
                timeout=config.timeout,
                resume=resume,
                retry_failed=retry_failed,
            )
        finally:
            try:
                export_results(output, store.rows())
            finally:
                store.close()
                if client:
                    await client.close()


def export_results(output: Path, rows: list[dict]) -> None:
    from .trajectory import redact

    target = output / "results.jsonl"
    temporary = target.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            result = {
                "task_id": row["payload"]["task_id"],
                "sample_id": row["payload"]["sample_id"],
                "status": row["status"],
                "attempts": row["attempts"],
                "error": row["error"],
                "human_required": bool(row["terminal"]),
                **(row["result"] or {}),
            }
            stream.write(json.dumps(redact(result), ensure_ascii=False) + "\n")
    temporary.replace(target)
