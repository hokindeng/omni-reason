"""Deterministic candidate-level acceptance and exclusion ledger."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


class CandidateLedger:
    def __init__(self, path: Path) -> None:
        self.path = path
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("schema") != "task16-candidate-ledger/1":
                raise ValueError("candidate ledger schema mismatch")
            self._records = {
                record["ordinal"]: record for record in payload.get("records", [])
            }
        else:
            self._records: dict[int, dict[str, Any]] = {}

    def record(
        self,
        *,
        ordinal: int,
        clip_id: str,
        status: str,
        reason_codes: list[str],
        sample_id: str | None = None,
        detector_binding: dict[str, Any] | None = None,
    ) -> None:
        record: dict[str, Any] = {
            "ordinal": ordinal,
            "clip_id": clip_id,
            "status": status,
            "reason_codes": sorted(set(reason_codes)),
        }
        if sample_id is not None:
            record["sample_id"] = sample_id
        if detector_binding is not None:
            record["detector_binding"] = detector_binding
        existing = self._records.get(ordinal)
        if existing is not None and existing != record:
            raise ValueError(
                f"refusing to change prior ledger decision for ordinal {ordinal}"
            )
        self._records[ordinal] = record
        self._write()

    def _write(self) -> None:
        records = [self._records[key] for key in sorted(self._records)]
        summary = {
            "processed": len(records),
            "accepted": sum(record["status"] == "accepted" for record in records),
            "rejected": sum(record["status"] == "rejected" for record in records),
            "reason_counts": {
                code: sum(code in record["reason_codes"] for record in records)
                for code in sorted(
                    {code for record in records for code in record["reason_codes"]}
                )
            },
        }
        payload = {
            "schema": "task16-candidate-ledger/1",
            "summary": summary,
            "records": records,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.path.parent, prefix=".ledger-", delete=False
        ) as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            temporary = Path(handle.name)
        os.replace(temporary, self.path)
