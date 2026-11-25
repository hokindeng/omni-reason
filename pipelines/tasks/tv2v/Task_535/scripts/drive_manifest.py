#!/usr/bin/env python3
"""Read-only manifest extraction for the published STSVD Drive folders."""

from __future__ import annotations

import argparse
import json
import re
import ssl
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

try:
    import certifi
except ImportError:  # pragma: no cover - system CA is sufficient on most hosts
    certifi = None


FOLDERS = {
    "img_dir": "14k7DOUOdr_TZrC9fktaMVPURm20CNUh5",
    "clean_dir": "1UOUn5pZni7vo__yIuD2b0_mnIRt486e1",
    "ann_dir": "1PONFeGaKRihUz-3l06xxZgrupkUoF61w",
}
ENTRY = re.compile(
    r'"([A-Za-z0-9_-]{20,})",\["([A-Za-z0-9_-]{20,})"\],"([^"]+)","([^"]+)"'
)


def fetch(folder_id: str) -> str:
    req = Request(
        f"https://drive.google.com/drive/folders/{folder_id}",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    context = ssl.create_default_context(cafile=certifi.where()) if certifi else None
    return urlopen(req, timeout=30, context=context).read().decode("utf-8", errors="replace")


def parse(folder_name: str, folder_id: str, html: str) -> list[dict[str, str]]:
    # Drive embeds the file list in a JS string using hexadecimal escapes.
    text = html.replace(r"\x22", '"').replace(r"\x5b", "[").replace(r"\x5d", "]")
    rows = []
    seen = set()
    for file_id, parent_id, name, mime in ENTRY.findall(text):
        if parent_id != folder_id or file_id in seen:
            continue
        seen.add(file_id)
        rows.append(
            {"folder": folder_name, "folder_id": folder_id, "file_id": file_id,
             "name": name, "mime": mime.replace(r"\/", "/")}
        )
    return sorted(rows, key=lambda row: row["name"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gdown-json", type=Path, help="Use gdown --json output for complete recursive listing")
    args = parser.parse_args()
    if args.gdown_json:
        rows = json.loads(args.gdown_json.read_text())
        files = [
            {"folder": "/".join(row["path"].split("/")[:-1]),
             "file_id": row["url"].split("id=", 1)[1],
             "name": row["path"].split("/")[-1], "mime": "video/mp4", "url": row["url"]}
            for row in rows
        ]
        complete = True
    else:
        files = []
        queue = list(FOLDERS.items())
        visited = set()
        while queue:
            name, folder_id = queue.pop(0)
            if folder_id in visited:
                continue
            visited.add(folder_id)
            rows = parse(name, folder_id, fetch(folder_id))
            files.extend(rows)
            for row in rows:
                if row["mime"] == "application/vnd.google-apps.folder":
                    queue.append((f"{name}/{row['name']}", row["file_id"]))
        complete = False
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "https://drive.google.com/drive/folders/1LRBvJNVl-d2yFvnLwfNMXzJY1xq8fOPN",
        "folders": FOLDERS,
        "files": files,
        "visible_file_count": len(files),
        "complete_listing": complete,
        "note": "Complete listings use gdown recursive traversal; direct web parsing records only entries exposed by paginated listing pages.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(files)} visible entries to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
