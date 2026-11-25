#!/usr/bin/env python3
"""Read-only official annotation census. Never generate answers or task samples."""

import argparse
import collections
import hashlib
import json
import pathlib
import re


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        header = json.loads(next(handle))
        required = [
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
        if header != required:
            raise ValueError("official annotation header mismatch")
        result = []
        for line_no, line in enumerate(handle, 2):
            values = json.loads(line)
            if len(values) != len(header):
                raise ValueError(f"malformed row {line_no}")
            row = dict(zip(header, values))
            if type(row["answer"]) is not int or row["answer"] not in range(4):
                raise ValueError(f"invalid official answer index {line_no}")
            if row["perspective"] not in (1, 3):
                raise ValueError(f"unknown perspective {line_no}")
            result.append(row)
        return result


def source_group(filename):
    stem = pathlib.PurePosixPath(filename).stem
    if re.fullmatch(r"[by]_.+_clip_?\d+", stem):
        return re.sub(r"_part\d+$", "", re.split(r"_clip_?\d+$", stem)[0])
    if re.fullmatch(r"c_.+_\d+", stem):
        return stem.rsplit("_", 1)[0]
    raise ValueError("unrecognized source filename family: " + filename)


def inspect(root, config):
    for name, digest in config["source"].get("file_sha256", {}).items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("official source checksum mismatch: " + name)
    train, test, all_rows = [
        read_rows(root / f"R2_{s}.jsonl") for s in ("train", "test", "all")
    ]
    union = train + test
    ids = [r["record_id"] for r in union]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate record IDs in authoritative train/test union")
    all_by_id = {r["record_id"]: r for r in all_rows}
    by_id = {r["record_id"]: r for r in union}
    if len(all_by_id) != len(all_rows):
        raise ValueError("duplicate record IDs in R2_all")
    if any(all_by_id[k] != by_id[k] for k in all_by_id.keys() & by_id.keys()):
        raise ValueError("annotation files disagree on shared records")
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    from src.pipeline.source import deduplicate_official

    canonical, aliases, conflicts = deduplicate_official(union)
    allow = config["filters"]["exact_question_allowlist"]
    rejected = collections.Counter(
        {
            "conflicting_official_supervision_rows": len(conflicts),
            "duplicate_model_pair_rows": len(aliases) - len(canonical),
        }
    )
    eligible = []
    for row in canonical:
        qtype = row["q_type"]
        answer = row["option" + str(row["answer"])]
        if qtype not in config["filters"]["allowed_question_types"]:
            rejected["basic_understanding"] += 1
        elif row["q_body"] not in allow[qtype]:
            rejected["descriptive_or_not_explicit_reasoning"] += 1
        elif not answer.strip():
            rejected["empty_answer"] += 1
        elif len(answer.split()) > config["filters"]["max_answer_words"]:
            rejected["answer_over_12_words"] += 1
        elif re.search(
            r"\b(all|none|both)\b.*\b(above|options|statements)\b", answer, re.I
        ):
            rejected["option_dependent_answer"] += 1
        else:
            try:
                source_group(row["vid_filename"])
            except ValueError:
                rejected["unresolved_original_source_group"] += 1
                continue
            eligible.append(row)
    videos = collections.defaultdict(list)
    for row in eligible:
        videos[row["vid_id"]].append(row)
    chosen = []
    for vid, rows in sorted(videos.items()):
        queues = {
            t: sorted(
                (r for r in rows if r["q_type"] == t), key=lambda r: r["record_id"]
            )
            for t in config["selection"]["per_video_order"]
        }
        picked = []
        while len(picked) < config["filters"]["max_questions_per_video"] and any(
            queues.values()
        ):
            for queue in queues.values():
                if queue and len(picked) < config["filters"]["max_questions_per_video"]:
                    picked.append(queue.pop(0))
        chosen.extend(picked)
    chosen.sort(key=lambda r: (r["vid_id"], r["record_id"]))
    rejected["per_video_K3"] = len(eligible) - len(chosen)
    split_counts = collections.Counter()
    group_splits = {}
    for row in chosen:
        group = source_group(row["vid_filename"])
        value = (
            int(
                hashlib.sha256(
                    (config["selection"]["split_salt"] + ":" + group).encode()
                ).hexdigest()[:8],
                16,
            )
            % 100
        )
        split = "train" if value < 80 else "validation" if value < 90 else "test"
        if group in group_splits and group_splits[group] != split:
            raise AssertionError("source group crosses proposed splits")
        group_splits[group] = split
        split_counts[split] += 1
    identity = [(r["vid_id"], r["record_id"]) for r in chosen]
    return {
        "status": "ANNOTATION_ONLY; media eligibility and task-definition acceptance pending",
        "official_rows": {
            "train": len(train),
            "test": len(test),
            "all": len(all_rows),
            "union": len(union),
        },
        "canonical_nonconflicting_qa_rows": len(canonical),
        "all_missing_record_ids": sorted(by_id.keys() - all_by_id.keys()),
        "official_train_test_shared_videos": len(
            {r["vid_id"] for r in train} & {r["vid_id"] for r in test}
        ),
        "exclusions_before_media": dict(rejected),
        "candidates_before_K": len(eligible),
        "candidates_after_K": len(chosen),
        "candidate_videos": len(videos),
        "candidate_filename_source_groups": len(group_splits),
        "source_group_status": "conservative filename grouping; cross-file near-duplicate audit pending",
        "question_types": dict(collections.Counter(r["q_type"] for r in chosen)),
        "perspectives": dict(collections.Counter(r["perspective"] for r in chosen)),
        "proposed_splits": dict(split_counts),
        "candidate_order_sha256": hashlib.sha256(
            json.dumps(identity, separators=(",", ":")).encode()
        ).hexdigest(),
        "qualified_samples": None,
        "generated_samples": 0,
        "remaining_media_checks": [
            "source text overlays",
            "fixed third-person camera",
            "temporal answer visibility",
            "answer correctness in video",
            "duplicate/near-duplicate source groups",
            "banner readability and outside-banner preservation",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=pathlib.Path, required=True)
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    result = inspect(args.source_root, json.loads(args.config.read_text()))
    content = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(content)
    print(content, end="")


if __name__ == "__main__":
    main()
