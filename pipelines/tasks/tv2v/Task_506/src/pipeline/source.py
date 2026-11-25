"""Official annotations are the sole answer authority; the catalog only screens sources."""

import collections
import hashlib
import json
import pathlib
import re
from .config import TASK_ID, TASK_NAME, sha256

HEADER = [
    "record_id",
    "vid_id",
    "vid_filename",
    "perspective",
    "q_body",
    "q_type",
    "option0",
    "option1",
    "option2",
    "option3",
    "answer",
]


def source_group(filename):
    stem = pathlib.PurePosixPath(filename).stem
    if re.fullmatch(r"[by]_.+_clip_?\d+", stem):
        return re.sub(r"_part\d+$", "", re.split(r"_clip_?\d+$", stem)[0])
    if re.fullmatch(r"c_.+_\d+", stem):
        return stem.rsplit("_", 1)[0]
    raise ValueError("unresolved original-source filename group")


def load_official(source_root, cfg):
    source_root = pathlib.Path(source_root)
    for name, digest in cfg["source"]["file_sha256"].items():
        if sha256(source_root / name) != digest:
            raise ValueError("official annotation checksum mismatch: " + name)
    mapping = json.loads((source_root / "vid_id_to_filename.json").read_text())
    reverse_mapping = json.loads((source_root / "vid_filename_to_id.json").read_text())
    result = {}
    for split in ("train", "test"):
        name = f"R2_{split}.jsonl"
        with (source_root / name).open() as f:
            if json.loads(next(f)) != HEADER:
                raise ValueError("official annotation header mismatch")
            for line in f:
                values = json.loads(line)
                if len(values) != len(HEADER):
                    raise ValueError("official annotation row shape mismatch")
                row = dict(zip(HEADER, values))
                rid = row["record_id"]
                if type(rid) is not int or rid < 0 or rid in result:
                    raise ValueError("invalid or duplicate official record ID")
                if type(row["answer"]) is not int or row["answer"] not in range(4):
                    raise ValueError("invalid official answer index")
                if row["perspective"] not in (1, 3):
                    raise ValueError("unknown official perspective")
                if mapping.get(str(row["vid_id"])) != row["vid_filename"] or str(
                    reverse_mapping.get(row["vid_filename"])
                ) != str(row["vid_id"]):
                    raise ValueError("official video mapping mismatch")
                row.update(official_split=split, annotation_file=name)
                result[rid] = row
    return result


def deduplicate_official(rows):
    """Collapse identical model-visible QA; reject conflicting official supervision."""
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[(row["vid_id"], row["q_body"])].append(row)
    canonical = []
    aliases = {}
    conflicts = set()
    for group in grouped.values():
        answers = {row["option" + str(row["answer"])] for row in group}
        types = {row["q_type"] for row in group}
        if len(answers) != 1 or len(types) != 1:
            conflicts.update(row["record_id"] for row in group)
            continue
        row = min(group, key=lambda x: x["record_id"])
        canonical.append(row)
        for old in group:
            aliases[old["record_id"]] = row["record_id"]
    return sorted(canonical, key=lambda x: x["record_id"]), aliases, conflicts


def load_candidates(catalog_path, source_root, cfg):
    catalog = json.loads(pathlib.Path(catalog_path).read_text())
    if catalog.get("schema") != "task506-screened-source-catalog/1":
        raise ValueError("unsupported source catalog")
    if catalog.get("status") != "OWNER_AGENT_SCREENED":
        raise ValueError("source catalog is not ready for formal generation")
    official = load_official(source_root, cfg)
    canonical, aliases, conflicts = deduplicate_official(list(official.values()))
    canonical_by_id = {row["record_id"]: row for row in canonical}
    lineage = collections.defaultdict(list)
    for original, chosen in aliases.items():
        lineage[chosen].append(original)
    seen_canonical = set()
    videos = {}
    seen_records = set()
    rejected = collections.Counter()
    for item in catalog["videos"]:
        name = item["filename"]
        if pathlib.PurePosixPath(name).name != name or name in videos:
            raise ValueError("unsafe or duplicate source filename")
        if item["camera_mode"] not in ("first_person_dashcam", "fixed_surveillance"):
            raise ValueError("unsupported verified camera mode")
        required_checks = (
            "all_frames_overlay_screened",
            "continuous_event",
            "crop_preserves_question_evidence",
            "pairing_verified",
        )
        if any(item["screening"].get(k) is not True for k in required_checks):
            raise ValueError("incomplete source screening evidence")
        if not item["screening"].get("evidence_sha256") or not item["screening"].get(
            "evidence_uri"
        ):
            raise ValueError("screening lacks an immutable evidence binding")
        expected_prefix = f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{TASK_ID}_{TASK_NAME}_data-pipeline/source-intake/sha256/"
        if item["uri"] != expected_prefix + item["sha256"] + "/" + name or not item.get(
            "version_id"
        ):
            raise ValueError("source is not bound to verified versioned Raw")
        evidence_relative = pathlib.PurePosixPath(
            item["screening"]["evidence_relative_path"]
        )
        if evidence_relative.is_absolute() or ".." in evidence_relative.parts:
            raise ValueError("unsafe screening evidence path")
        evidence_path = (pathlib.Path(source_root) / str(evidence_relative)).resolve()
        if not evidence_path.is_relative_to(pathlib.Path(source_root).resolve()):
            raise ValueError("screening evidence escapes the source root")
        if sha256(evidence_path) != item["screening"]["evidence_sha256"]:
            raise ValueError("screening evidence integrity mismatch")
        evidence = json.loads(evidence_path.read_text())
        if (
            evidence.get("schema") != "task506-source-screen/1"
            or evidence.get("status") != "OWNER_AGENT_SCREENED"
        ):
            raise ValueError("screening evidence is incomplete")
        if (
            evidence["source_sha256"] != item["sha256"]
            or evidence["roi"] != item["roi"]
            or evidence["camera_mode"] != item["camera_mode"]
        ):
            raise ValueError("screening/source/ROI identity differs")
        if set(evidence["accepted_record_ids"]) != set(item["record_ids"]):
            raise ValueError("catalog questions differ from the screened questions")
        group = source_group(name)
        rows = []
        for rid in item["record_ids"]:
            if type(rid) is not int or rid in seen_records:
                raise ValueError("duplicate catalog question")
            seen_records.add(rid)
            if rid in conflicts:
                rejected["conflicting_official_supervision"] += 1
                continue
            canonical_id = aliases.get(rid)
            if canonical_id in seen_canonical:
                rejected["duplicate_model_pair"] += 1
                continue
            row = canonical_by_id.get(canonical_id)
            if row is None or row["vid_filename"] != name:
                raise ValueError("official question/video pairing mismatch")
            seen_canonical.add(canonical_id)
            typ = row["q_type"]
            answer = row["option" + str(row["answer"])]
            if typ not in cfg["filters"]["allowed_question_types"]:
                rejected["excluded_question_type"] += 1
                continue
            if row["q_body"] not in cfg["filters"]["exact_question_allowlist"][typ]:
                rejected["descriptive_question"] += 1
                continue
            if not answer.strip() or len(answer.split()) > 12:
                rejected["answer_length"] += 1
                continue
            if re.search(
                r"\b(all|none|both)\b.*\b(above|options|statements)\b", answer, re.I
            ):
                rejected["option_dependent_answer"] += 1
                continue
            fact = dict(row, source_item=item, source_group=group, answer_text=answer)
            fact["duplicate_official_record_ids"] = sorted(lineage[canonical_id])
            rows.append(fact)
        videos[name] = rows
    chosen = []
    for rows in videos.values():
        queues = {
            t: sorted(
                (x for x in rows if x["q_type"] == t), key=lambda x: x["record_id"]
            )
            for t in cfg["selection"]["per_video_order"]
        }
        selected = []
        while len(selected) < 3 and any(queues.values()):
            for queue in queues.values():
                if queue and len(selected) < 3:
                    selected.append(queue.pop(0))
        rejected["per_video_K3"] += len(rows) - len(selected)
        chosen.extend(selected)
    chosen.sort(key=lambda x: (x["vid_id"], x["record_id"]))
    if not chosen:
        raise ValueError("no qualified candidates")
    for row in chosen:
        row["sample_id"] = f"{TASK_ID}_{TASK_NAME}_{row['record_id']:09d}"
        value = (
            int(
                hashlib.sha256(
                    (
                        cfg["selection"]["split_salt"] + ":" + row["source_group"]
                    ).encode()
                ).hexdigest()[:8],
                16,
            )
            % 100
        )
        row["assigned_split"] = (
            "train" if value < 80 else "validation" if value < 90 else "test"
        )
    return chosen, dict(rejected), catalog


def resolve_video(source_root, item):
    root = pathlib.Path(source_root).resolve()
    relative = pathlib.PurePosixPath(item["relative_path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("unsafe source-relative path")
    path = (root / str(relative)).resolve()
    if (
        not path.is_relative_to(root)
        or not path.is_file()
        or path.name != item["filename"]
    ):
        raise ValueError("missing or unsafe source video")
    if sha256(path) != item["sha256"]:
        raise ValueError("source video checksum mismatch")
    return path
