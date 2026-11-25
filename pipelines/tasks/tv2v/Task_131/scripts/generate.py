from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import PipelineConfig, TaskPipeline  # noqa: E402
from src.pipeline.validation_store import ValidationStore  # noqa: E402


MAXIMUM_PROVISIONAL_PILOT_EPISODES = 500


def parse_episode_indices(value: str | None) -> set[int] | None:
    if value is None:
        return None
    indices = {int(item) for item in value.split(",") if item.strip()}
    if not indices or min(indices) < 0:
        raise argparse.ArgumentTypeError("episode indices must be nonnegative")
    return indices


def validate_provisional_scope(
    *,
    episode_indices: set[int] | None,
    num_samples: int | None,
    source_alignment_audit: bool,
    publish_uri: str | None,
    full_generation_approved: bool,
) -> str | None:
    if source_alignment_audit:
        return None
    if full_generation_approved:
        if episode_indices is not None or num_samples is not None:
            return (
                "--full-generation-approved requires the complete source scope; "
                "do not combine it with --episode-indices or --num-samples"
            )
        if publish_uri is not None:
            return (
                "approved full generation must stage locally for audit; "
                "direct --publish-uri is disabled"
            )
        return None
    if episode_indices is None:
        return (
            "pipeline 0.4.0 requires explicit --episode-indices until "
            "exact-head Gate B approval is merged; the merged-code production "
            "run must also set --full-generation-approved"
        )
    if len(episode_indices) > MAXIMUM_PROVISIONAL_PILOT_EPISODES:
        return (
            "provisional Gate A runs are limited to "
            f"{MAXIMUM_PROVISIONAL_PILOT_EPISODES} explicit episodes"
        )
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--episode-indices")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--source-alignment-audit", action="store_true")
    parser.add_argument("--audit-report", type=Path)
    parser.add_argument("--publish-uri")
    parser.add_argument("--expected-head-sha")
    parser.add_argument(
        "--full-generation-approved",
        action="store_true",
        help=(
            "after exact-head Gate B approval and merge, generate the complete "
            "source scope into local staging; direct publication remains disabled"
        ),
    )
    args = parser.parse_args()
    pipeline = TaskPipeline(
        PipelineConfig(
            output_root=args.output_root,
            cache_root=args.cache_root,
        )
    )
    episode_indices = parse_episode_indices(args.episode_indices)
    scope_error = validate_provisional_scope(
        episode_indices=episode_indices,
        num_samples=args.num_samples,
        source_alignment_audit=args.source_alignment_audit,
        publish_uri=args.publish_uri,
        full_generation_approved=args.full_generation_approved,
    )
    if scope_error is not None:
        parser.error(scope_error)
    if args.audit_only or args.source_alignment_audit:
        report = (
            pipeline.audit_source_alignment()
            if args.source_alignment_audit
            else pipeline.audit_candidates(episode_indices=episode_indices)
        )
        if args.audit_report is not None:
            args.audit_report.parent.mkdir(parents=True, exist_ok=True)
            args.audit_report.write_text(
                json.dumps(report, indent=2) + "\n",
                encoding="utf-8",
            )
        summary = {
            key: value
            for key, value in report.items()
            if key not in {
                "candidate_episode_indices",
                "candidate_records",
                "rejection_records",
            }
        }
        if not args.source_alignment_audit:
            summary["candidate_episode_index_count"] = len(
                report["candidate_episode_indices"]
            )
            summary["candidate_record_count"] = len(
                report["candidate_records"]
            )
            summary["rejection_record_count"] = len(
                report["rejection_records"]
            )
        print(json.dumps(summary, indent=2))
        return
    summary = pipeline.generate(
        num_samples=args.num_samples,
        episode_indices=episode_indices,
    )
    result = asdict(summary)
    if args.publish_uri is not None:
        if args.expected_head_sha is None:
            parser.error("--expected-head-sha is required with --publish-uri")
        store = ValidationStore(
            args.publish_uri,
            expected_head_sha=args.expected_head_sha,
            region=pipeline.config.region,
        )
        result["validation_sync"] = {
            sample_id: {
                "status": store.sync(args.output_root / sample_id),
                "uri": store.uri_for(sample_id),
            }
            for sample_id in summary.generated_or_reused
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
