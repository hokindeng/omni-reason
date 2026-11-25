#!/usr/bin/env python3
"""Plan or run unsealed sequential Task 279 source payload observations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.full_source_audit import (  # noqa: E402
    build_aggregate,
    load_trusted_formal_inputs,
    pinned_source_url,
    process_episode,
    write_create_only_json,
)


class _Urllib3Response:
    def __init__(self, response: object):
        self._response = response
        self.status_code = response.status
        self.headers = response.headers

    def iter_content(self, *, chunk_size: int):
        yield from self._response.stream(chunk_size)

    def close(self) -> None:
        try:
            self._response.release_conn()
        finally:
            self._response.close()


class _Urllib3Session:
    """Small adapter around the explicitly locked urllib3 dependency."""

    def __init__(self, urllib3_module: object):
        self._urllib3 = urllib3_module
        self._pool = urllib3_module.PoolManager()

    def __enter__(self):
        return self

    def __exit__(self, *_: object) -> None:
        self._pool.clear()

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        stream: bool,
        allow_redirects: bool,
        timeout: tuple[float, float],
    ) -> _Urllib3Response:
        if stream is not True or allow_redirects is not False:
            raise ValueError("source transport requires manual redirect validation")
        response = self._pool.request(
            "GET",
            url,
            headers=headers,
            preload_content=False,
            redirect=False,
            timeout=self._urllib3.Timeout(connect=timeout[0], read=timeout[1]),
        )
        return _Urllib3Response(response)


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--upstream-pointer-census", type=Path, required=True)
    parser.add_argument("--formal-episode-evidence", type=Path, required=True)
    parser.add_argument("--work-directory", type=Path)
    parser.add_argument("--receipt-directory", type=Path)
    parser.add_argument("--aggregate-output", type=Path)
    parser.add_argument(
        "--max-episodes",
        type=_positive_int,
        help="Process only the canonical first N episodes (bounded safe run)",
    )
    parser.add_argument(
        "--execute-downloads",
        action="store_true",
        help="Explicitly permit network payload GETs; otherwise this is plan-only",
    )
    parser.add_argument(
        "--keep-payloads",
        action="store_true",
        help="Keep verified local .part payloads instead of deleting after receipts",
    )
    args = parser.parse_args()

    evidence, all_episodes = load_trusted_formal_inputs(
        annotation_path=args.annotation,
        upstream_pointer_census_path=args.upstream_pointer_census,
        formal_episode_evidence_path=args.formal_episode_evidence,
    )
    if args.max_episodes is not None and args.max_episodes > len(all_episodes):
        raise ValueError("--max-episodes exceeds the exact 197-episode scope")
    requested_count = args.max_episodes or len(all_episodes)
    episodes = all_episodes[:requested_count]
    plan = {
        "mode": "execute" if args.execute_downloads else "plan-only",
        "source_revision": evidence["source_revision"],
        "formal_episode_evidence_sha256": evidence[
            "formal_episode_evidence_sha256"
        ],
        "requested_episode_count": len(episodes),
        "full_scope_episode_count": len(all_episodes),
        "requested_payload_bytes": sum(
            episode.source_pointer.size_bytes for episode in episodes
        ),
        "first_episode_id": episodes[0].episode_id,
        "last_episode_id": episodes[-1].episode_id,
        "first_source_url": pinned_source_url(
            episodes[0].source_pointer.relative_path
        ),
        "network_performed": False,
        "formal_ready": False,
    }
    if not args.execute_downloads:
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True))
        return 0

    required_paths = {
        "--work-directory": args.work_directory,
        "--receipt-directory": args.receipt_directory,
        "--aggregate-output": args.aggregate_output,
    }
    missing = [name for name, path in required_paths.items() if path is None]
    if missing:
        parser.error(
            "execution requires " + ", ".join(missing)
        )

    try:
        import urllib3
    except ImportError as error:
        raise ValueError("execution requires the locked urllib3 dependency") from error

    with _Urllib3Session(urllib3) as session:
        for episode in episodes:
            process_episode(
                episode,
                work_directory=args.work_directory,
                receipt_directory=args.receipt_directory,
                formal_episode_evidence_sha256=evidence[
                    "formal_episode_evidence_sha256"
                ],
                session=session,
                cleanup_payload=not args.keep_payloads,
            )
    aggregate = build_aggregate(
        episodes,
        receipt_directory=args.receipt_directory,
        formal_episode_evidence_sha256=evidence[
            "formal_episode_evidence_sha256"
        ],
        full_scope_episode_count=len(all_episodes),
    )
    write_create_only_json(
        args.aggregate_output, aggregate, label="local source progress index"
    )
    print(
        json.dumps(
            {
                "mode": "execute",
                "requested_episode_count": len(episodes),
                "full_scope_episode_count": len(all_episodes),
                "local_progress_index_sha256": aggregate[
                    "local_progress_index_sha256"
                ],
                "network_performed": True,
                "observation_status": "unsealed-local-progress-index",
                "formal_ready": False,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        FileExistsError,
        OSError,
        TypeError,
        UnicodeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
