from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config as defaults


@dataclass(frozen=True)
class OnsetDecision:
    source_id: str
    disposition: str
    details: dict[str, Any]


class OnsetManifest:
    """Versioned human decisions. Unlisted archives fail closed as pending review."""

    def __init__(self, path: Path = defaults.MANIFEST_PATH) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != "task83-onset-manifest/1.1.0":
            raise ValueError("unsupported Task 83 onset manifest version")
        if payload.get("authoritative_timebase") != "timestamped_jpeg_offsets":
            raise ValueError("Task 83 requires timestamped JPEG offsets")
        self.path = Path(path)
        self.schema_version = payload["schema_version"]
        self.default_disposition = payload.get("default_disposition", "pending_review")
        self.decisions = payload.get("decisions", {})

    def decision_for(self, source_id: str) -> OnsetDecision:
        details = dict(self.decisions.get(source_id, {}))
        disposition = details.get("disposition", self.default_disposition)
        if disposition not in {"accepted", "excluded", "pending_review"}:
            raise ValueError(f"invalid disposition for {source_id}: {disposition}")
        return OnsetDecision(source_id, disposition, details)
