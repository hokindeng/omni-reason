from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import optimizer
from .models import Config, load_dataset
from .report import events, export, report
from .runtime import ASSETS, initialize, run
from .sandbox import docker


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="videoeval", description="Isolated video evaluation agents")
    commands = root.add_subparsers(dest="command", required=True)
    install = commands.add_parser("install", help="Build the shared preinstalled Docker image")
    install.add_argument("--image", default="videoeval-sandbox:0.1.0")
    validate = commands.add_parser(
        "validate", help="Validate dataset schema, without API or Docker"
    )
    validate.add_argument("dataset", type=Path)
    start = commands.add_parser("run", help="Start a fresh run")
    start.add_argument("dataset", type=Path)
    start.add_argument("--output", type=Path, required=True)
    start.add_argument("--config", type=Path)
    start.add_argument("--skill", type=Path)
    start.add_argument("--task-skills", type=Path, help="JSON mapping task_id to skill file")
    start.add_argument("--policy", type=Path)
    start.add_argument("--review-prompt", type=Path)
    start.add_argument(
        "--protocol-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Option for the selected scoring mode, e.g. --protocol-option pack=/path/pack.json",
    )
    for option in ("model", "reasoning_effort", "review_model", "protocol", "image", "runtime"):
        start.add_argument("--" + option.replace("_", "-"), default=argparse.SUPPRESS)
    start.add_argument("--workers", default=argparse.SUPPRESS, metavar="auto|N")
    start.add_argument(
        "--prompt-cache-ttl", choices=("30m", "12h", "provider"), default=argparse.SUPPRESS
    )
    for option in (
        "memory_mb",
        "work_mb",
        "pids",
        "max_turns",
        "retries",
        "api_retries",
        "max_media_mb",
    ):
        start.add_argument("--" + option.replace("_", "-"), type=int, default=argparse.SUPPRESS)
    for option in (
        "cpus",
        "timeout",
        "command_timeout",
        "input_price",
        "cached_input_price",
        "output_price",
        "review_input_price",
        "review_cached_input_price",
        "review_output_price",
    ):
        start.add_argument("--" + option.replace("_", "-"), type=float, default=argparse.SUPPRESS)
    for name in ("resume", "report", "status", "export", "trace", "security", "optimize"):
        command = commands.add_parser(name)
        command.add_argument("run", type=Path)
        if name == "resume":
            command.add_argument(
                "--retry-failed",
                action="store_true",
                help="Retry ordinary failed jobs; never human-review blocks",
            )
        if name in {"trace", "security"}:
            command.add_argument("--sample")
            command.add_argument("--task")
    comparison = commands.add_parser("compare")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("--labels", type=Path)
    experiment = commands.add_parser("experiment", help="Prepare same-sample skill experiment")
    experiment.add_argument("baseline", type=Path)
    experiment.add_argument("--skill", type=Path, required=True)
    experiment.add_argument("--output", type=Path, required=True)
    return root


def print_json(data):
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main():
    args = parser().parse_args()
    try:
        command = args.command
        if hasattr(args, "run") and not (args.run / "run.json").is_file():
            raise ValueError("Run directory does not contain run.json")
        if command == "install":
            result = asyncio.run(docker("build", "-t", args.image, str(ASSETS), timeout=1800))
            print(result["stdout"] + result["stderr"])
        elif command == "validate":
            samples = load_dataset(args.dataset)
            print_json({"samples": len(samples), "tasks": len({s.task_id for s in samples})})
        elif command == "run":
            options = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
            options.update(
                {k: v for k, v in vars(args).items() if k in Config.model_fields and v is not None}
            )
            options["protocol_options"] = {
                **options.get("protocol_options", {}),
                **dict(item.split("=", 1) for item in args.protocol_option),
            }
            initialize(
                args.dataset,
                args.output,
                Config.model_validate(options),
                skill=args.skill,
                policy=args.policy,
                review=args.review_prompt,
                task_skills=args.task_skills,
            )
            asyncio.run(run(args.output))
            print_json(report(args.output))
        elif command == "resume":
            asyncio.run(run(args.run, resume=True, retry_failed=args.retry_failed))
            print_json(report(args.run))
        elif command in {"report", "status"}:
            print_json(report(args.run))
        elif command == "export":
            export(args.run)
            print(args.run / "results.jsonl")
        elif command in {"trace", "security"}:
            security_kinds = {"security", "review_input", "review_output", "human_review_required"}
            for event in events(args.run, args.sample, args.task):
                if command == "trace" or event["kind"] in security_kinds:
                    print(json.dumps(event, ensure_ascii=False))
        elif command == "optimize":
            print(optimizer.optimize(args.run))
        elif command == "compare":
            print_json(optimizer.compare(args.baseline, args.candidate, args.labels))
        elif command == "experiment":
            optimizer.experiment(args.baseline, args.skill, args.output)
            print(f"Prepared {args.output}. Start explicitly with videoeval resume {args.output}")
    except KeyboardInterrupt:
        print("Interrupted. Use videoeval resume to continue unfinished samples.", file=sys.stderr)
        raise SystemExit(130) from None
    except Exception as exc:
        from .trajectory import redact

        print(redact(f"{type(exc).__name__}: {exc}"), file=sys.stderr)
        raise SystemExit(1) from None
