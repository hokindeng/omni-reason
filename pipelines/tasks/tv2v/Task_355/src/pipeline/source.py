"""Immutable PopSign catalog parsing, deterministic selection, and tar streaming."""

from __future__ import annotations

import ast
import hashlib
import html as html_module
import http.client
import json
import re
import shutil
import tarfile
import tempfile
import time
import urllib.request
import urllib.error
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from .config import (
    CLIPS_PER_LABEL,
    DATASET,
    DATASET_ROOT,
    DISPLAY_LABEL_OVERRIDES,
    GAME_INDEX_URL,
    LABEL_COUNT,
    MAX_CLIPS_PER_PARTICIPANT_PER_LABEL,
)

INVENTORY_SCHEMA = "task355-popsign-source-inventory/1"
USER_AGENT = "task355-popsign-inventory/1"


def _request(url: str, *, method: str = "GET") -> urllib.request.Request:
    return urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})


def fetch_text(url: str) -> str:
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(_request(url), timeout=60) as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}: {url}")
                return response.read().decode("utf-8")
        except (OSError, UnicodeError, urllib.error.URLError, http.client.IncompleteRead) as error:
            last_error = error
            if attempt < 3:
                time.sleep(2**attempt)
    raise ValueError(f"unable to read complete UTF-8 source page: {url}") from last_error


def parse_game_slugs(page: str) -> list[str]:
    pattern = r"/view/datasets/popsign_v1_0/game/([a-z0-9]+)/index\.html"
    slugs = sorted(set(re.findall(pattern, page)))
    if len(slugs) != 250:
        raise ValueError(f"expected 250 PopSign game labels, found {len(slugs)}")
    return slugs


def choose_evenly(values: list[str], count: int) -> list[str]:
    if count <= 0 or count > len(values):
        raise ValueError("invalid evenly-spaced selection count")
    indices = [(index * len(values)) // count for index in range(count)]
    result = [values[index] for index in indices]
    if len(result) != len(set(result)):
        raise ValueError("evenly-spaced selection contains duplicates")
    return result


def parse_sign_page(page: str) -> tuple[str, dict[str, Any]]:
    heading = re.search(r"<h1[^>]*>(.*?)</h1>", page, flags=re.IGNORECASE | re.DOTALL)
    if not heading:
        raise ValueError("sign page has no h1 label")
    display = re.sub(r"<[^>]+>", "", heading.group(1))
    display = " ".join(html_module.unescape(display).split())
    expression = re.search(
        r"sourceMap=JSON\.parse\((?P<literal>'(?:\\.|[^'])*')\)", page
    )
    if not expression:
        raise ValueError("sign page has no sourceMap")
    encoded = ast.literal_eval(expression.group("literal"))
    source_map = json.loads(encoded)
    if not isinstance(source_map, dict) or "train" not in source_map:
        raise ValueError("sign page sourceMap has no train split")
    return display, source_map


def _indexed_values(value: Any, field: str) -> list[str]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{field} must be a non-empty object")
    keys = sorted(value, key=lambda item: int(item))
    if keys != [str(index) for index in range(len(keys))]:
        raise ValueError(f"{field} indices are not contiguous")
    result = [value[key] for key in keys]
    if any(not isinstance(item, str) or not item for item in result):
        raise ValueError(f"{field} contains an invalid filename")
    return result


def source_records(source_map: dict[str, Any], slug: str) -> list[dict[str, Any]]:
    train = source_map["train"]
    originals = _indexed_values(train.get("orig_name"), "train.orig_name")
    previews = _indexed_values(train.get("prev_name"), "train.prev_name")
    if len(originals) != len(previews):
        raise ValueError("original/preview sourceMap sizes differ")
    records = []
    for source_index, (original, preview) in enumerate(zip(originals, previews)):
        basename = PurePosixPath(original).name
        if basename != original or not basename.lower().endswith(".mp4"):
            raise ValueError(f"unsafe original member: {original}")
        participant = basename.split("-", 1)[0]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.]*", participant):
            raise ValueError(f"invalid anonymous participant ID: {participant}")
        records.append(
            {
                "source_index": source_index,
                "original_member": original,
                "preview_name": preview,
                "participant_id": participant,
                "slug": slug,
            }
        )
    return records


def select_balanced(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record["participant_id"]].append(record)
    for items in groups.values():
        items.sort(key=lambda item: (item["original_member"], item["source_index"]))
    selected: list[dict[str, Any]] = []
    for round_index in range(MAX_CLIPS_PER_PARTICIPANT_PER_LABEL):
        for participant in sorted(groups):
            items = groups[participant]
            if round_index < len(items):
                selected.append(items[round_index])
                if len(selected) == count:
                    return selected
    raise ValueError(f"only {len(selected)} balanced clips available; need {count}")


def _head_identity(url: str) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(_request(url, method="HEAD"), timeout=60) as response:
                length = int(response.headers.get("Content-Length", "0"))
                etag = response.headers.get("ETag", "").strip('"')
                modified = response.headers.get("Last-Modified", "")
            break
        except (OSError, urllib.error.URLError, http.client.HTTPException) as error:
            last_error = error
            if attempt < 3:
                time.sleep(2**attempt)
    else:
        raise ValueError(f"unable to read tar identity: {url}") from last_error
    if length <= 0 or not etag or not modified:
        raise ValueError(f"incomplete immutable HTTP identity: {url}")
    return {"content_length": length, "etag": etag, "last_modified": modified}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_inventory() -> dict[str, Any]:
    index_page = fetch_text(GAME_INDEX_URL)
    catalog_sha256 = hashlib.sha256(index_page.encode("utf-8")).hexdigest()
    chosen = choose_evenly(parse_game_slugs(index_page), LABEL_COUNT)
    labels = []
    ordinal = 0
    for label_index, slug in enumerate(chosen):
        page_url = f"{DATASET_ROOT}/view/datasets/popsign_v1_0/game/{slug}/index.html"
        page = fetch_text(page_url)
        display, source_map = parse_sign_page(page)
        selected = select_balanced(source_records(source_map, slug), CLIPS_PER_LABEL)
        for record in selected:
            record["ordinal"] = ordinal
            ordinal += 1
        tar_url = f"{DATASET_ROOT}/data/popsign_v1_0/game/train/{slug}.tar"
        labels.append(
            {
                "label_index": label_index,
                "slug": slug,
                "source_display_label": display,
                "display_label": DISPLAY_LABEL_OVERRIDES.get(slug, display.upper()),
                "page_url": page_url,
                "page_sha256": hashlib.sha256(page.encode("utf-8")).hexdigest(),
                "split": "train",
                "tar_url": tar_url,
                "tar_identity": _head_identity(tar_url),
                "selected": selected,
            }
        )
    if ordinal != LABEL_COUNT * CLIPS_PER_LABEL:
        raise ValueError("inventory unit count differs from frozen Full scope")
    return {
        "schema_version": INVENTORY_SCHEMA,
        "dataset": DATASET,
        "dataset_page": GAME_INDEX_URL,
        "catalog_sha256": catalog_sha256,
        "selection": {
            "label_rule": "alphabetically sorted 250-label catalog; floor(i*250/50)",
            "label_count": LABEL_COUNT,
            "clips_per_label": CLIPS_PER_LABEL,
            "participant_rule": "participant-sorted round robin; at most ten clips per participant per label",
            "expected_full_units": ordinal,
        },
        "labels": labels,
    }


def stream_selected_members(
    label: dict[str, Any], wanted_ordinals: set[int], destination: Path
) -> dict[int, Path]:
    wanted = {
        item["original_member"]: item
        for item in label["selected"]
        if item["ordinal"] in wanted_ordinals
    }
    if not wanted:
        return {}
    destination.mkdir(parents=True, exist_ok=True)
    results: dict[int, Path] = {}
    with urllib.request.urlopen(_request(label["tar_url"]), timeout=300) as response:
        observed_length = int(response.headers.get("Content-Length", "0"))
        if observed_length != label["tar_identity"]["content_length"]:
            raise ValueError("tar Content-Length drift")
        observed_etag = response.headers.get("ETag", "").strip('"')
        if observed_etag != label["tar_identity"]["etag"]:
            raise ValueError("tar ETag drift")
        observed_modified = response.headers.get("Last-Modified", "")
        if observed_modified != label["tar_identity"]["last_modified"]:
            raise ValueError("tar Last-Modified drift")
        seen_wanted_members: set[str] = set()
        with tarfile.open(fileobj=response, mode="r|") as archive:
            for member in archive:
                name = PurePosixPath(member.name).name
                if name not in wanted or not member.isfile():
                    continue
                if name in seen_wanted_members:
                    raise ValueError(f"tar repeats selected member basename: {name}")
                seen_wanted_members.add(name)
                record = wanted[name]
                output = destination / f"{record['ordinal']:09d}.mp4"
                extracted: BinaryIO | None = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"cannot stream tar member: {name}")
                temporary_path: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(dir=destination, delete=False) as temporary:
                        shutil.copyfileobj(extracted, temporary)
                        temporary_path = Path(temporary.name)
                    if temporary_path.stat().st_size != member.size:
                        raise ValueError(f"incomplete streamed tar member: {name}")
                    if output.exists():
                        if output.stat().st_size != member.size or _sha256_file(
                            output
                        ) != _sha256_file(temporary_path):
                            raise ValueError(f"cached source differs from immutable tar member: {name}")
                        temporary_path.unlink()
                    else:
                        temporary_path.replace(output)
                    temporary_path = None
                finally:
                    if temporary_path is not None and temporary_path.exists():
                        temporary_path.unlink()
                results[record["ordinal"]] = output
                if len(results) == len(wanted):
                    break
    missing = sorted(set(item["ordinal"] for item in wanted.values()) - set(results))
    if missing:
        raise ValueError(f"tar omitted selected ordinals: {missing}")
    return results
