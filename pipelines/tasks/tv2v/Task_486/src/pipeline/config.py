"""Frozen Task 486 candidate identity and conservative instruction-template splits."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import re

TASK_ID = "Task_486"
TASK_NAME = "mobile_ui_next_action_prediction"
VERSION = "0.5.0"
WIDTH, HEIGHT, FPS = 720, 1600, 10
SCREEN_FRAMES, TAIL_FRAMES = 10, 20
MAX_VIDEO_SECONDS = 60
MAX_HISTORY_SCREENS = (MAX_VIDEO_SECONDS * FPS - TAIL_FRAMES) // SCREEN_FRAMES


def require_bounded_history(row):
    """Keep the complete episode prefix; reject a target longer than one minute."""
    n = len(row["history_records"])
    if not 1 <= n <= MAX_HISTORY_SCREENS:
        raise ValueError(
            "history exceeds allowed duration; target must be <=60 seconds"
        )


PROMPT = (
    "The goal on this phone is: {instruction} Watch the sequence of screens so far and predict "
    "the user's next tap. Extend the video on the current screen and render an expanding "
    "ring centered at the exact true tap position. Keep everything else on the screen unchanged."
)


def require_tap_target(row):
    """Reject non-spatial actions and swipes even when their mode label is forged."""
    points = (row["yx_touch"], row["yx_lift"])
    if any(
        len(point) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in point)
        for point in points
    ):
        raise ValueError("invalid normalized source coordinate")
    if (
        row.get("action_type") != 4
        or row.get("mode") != "tap"
        or math.dist(*points) > 0.04
    ):
        raise ValueError("tap-only targets require true DUAL_POINT tap coordinates")


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def normalize_instruction(text):
    return " ".join(text.casefold().split())


def template(text):
    text = normalize_instruction(text)
    text = re.sub(r'"[^"]*"|“[^”]*”', "<subject>", text)
    text = re.sub(
        r"\b(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|org|net|edu)\b", "<domain>", text
    )
    text = re.sub(r"\b\d+(?:\.\d+)?\b", "<number>", text)
    return text


def intent_family(text):
    # Deliberately coarser than a template: entire command families stay together,
    # including product/city/app substitutions that are not explicitly quoted.
    text = template(text)
    text = re.sub(
        r"^(?:please |can you |could you |i want to |i would like to )+", "", text
    )
    families = {
        "search": {"search", "find", "look", "lookup", "locate"},
        "open": {"open", "launch", "start", "visit", "navigate", "go"},
        "configure": {"set", "change", "adjust", "configure", "customize"},
        "toggle": {"turn", "enable", "disable", "allow", "block", "stop"},
        "add": {"add", "put", "save", "bookmark", "create"},
        "remove": {"remove", "delete", "clear", "uninstall"},
        "install": {"install", "download", "update"},
    }
    first = re.findall(r"[a-z]+", text)
    if not first:
        return "other"
    for family, words in families.items():
        if first[0] in words:
            return family
    return "other"


def split_for_group(group):
    # Stable family groups, not per-episode randomness.
    value = (
        int(hashlib.sha256(("Task486/split/v1/" + group).encode()).hexdigest()[:8], 16)
        % 10
    )
    return "test" if value == 0 else "validation" if value == 1 else "train"


def length_bin(n):
    return "short" if n <= 5 else "medium" if n <= 15 else "long"


def freeze_candidates(census, split_assignment=None, episode_cap=3):
    if census["status"] != "CAPACITY_GO" or len(census["candidates"]) < 1000:
        raise ValueError(
            "Gate A requires at least 1000 eligible candidates after selection"
        )
    strata = collections.defaultdict(list)
    for original in census["candidates"]:
        require_tap_target(original)
        require_bounded_history(original)
        r = dict(original)
        r.pop("excluded", None)
        r["instruction_template"] = template(r["instruction"])
        r["split_group"] = intent_family(r["instruction"])
        r["split"] = (
            split_assignment[r["split_group"]]
            if split_assignment is not None
            else split_for_group(r["split_group"])
        )
        r["history_bin"] = length_bin(len(r["history_records"]))
        r["logical_id"] = digest([r["subset"], r["episode_id"], r["step_id"]])
        strata[(r["subset"], r["mode"], r["history_bin"])].append(r)
    for group in strata.values():
        group.sort(key=lambda r: r["logical_id"])
    # Fixed round-robin strata ordering makes every first-N deterministic.
    result = []
    for i in range(max(map(len, strata.values()))):
        for key in sorted(strata):
            if i < len(strata[key]):
                row = strata[key][i]
                row["sample_id"] = f"{TASK_ID}_{TASK_NAME}_{len(result) + 1:09d}"
                result.append(row)
    audit_population(result, episode_cap=episode_cap)
    return result


def audit_population(rows, episode_cap=3):
    if episode_cap is not None and (
        not isinstance(episode_cap, int) or episode_cap < 1
    ):
        raise ValueError("episode cap must be a positive integer or None")
    for row in rows:
        require_tap_target(row)
        require_bounded_history(row)
        history = row["history_records"]
        if [h["step_id"] for h in history] != list(range(row["step_id"] + 1)):
            raise ValueError("history does not end exactly at current step")
        if (
            history[-1]["source_shard"] != row["source_shard"]
            or history[-1]["image_sha256"] != row["image_sha256"]
        ):
            raise ValueError("current screen/source differs from history boundary")
        if not row["instruction"].strip():
            raise ValueError("empty task instruction")

    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate sample identity")
    if len({r["logical_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate source episode/step")
    for field in ("episode_id", "instruction_template", "split_group"):
        seen = collections.defaultdict(set)
        for row in rows:
            seen[row[field]].add(row["split"])
        if any(len(splits) != 1 for splits in seen.values()):
            raise ValueError("split leakage: " + field)
    instruction_episodes = collections.defaultdict(set)
    for r in rows:
        instruction_episodes[normalize_instruction(r["instruction"])].add(
            r["episode_id"]
        )
    if (
        episode_cap is not None
        and max(map(len, instruction_episodes.values())) > episode_cap
    ):
        raise ValueError("instruction episode cap exceeded")


def review_tags(r):
    touch, lift = r["yx_touch"], r["yx_lift"]
    tags = {
        "subset:" + r["subset"],
        "mode:" + r["mode"],
        "history:" + r["history_bin"],
        "split:" + r["split"],
        f"resolution:{r['width']}x{r['height']}",
    }
    if min(touch + lift) < 0.08 or max(touch + lift) > 0.92:
        tags.add("edge")
    return tags


def select_review(rows):
    # A bounded exhaustive search over diverse representatives covers eight native
    # resolutions as well as the material action/source/timing risks in eight rows.
    required = set().union(*(review_tags(r) for r in rows))
    buckets = collections.defaultdict(list)
    for r in rows:
        buckets[(r["width"], r["height"])].append(r)
    if len(buckets) > 8:
        raise ValueError("eight-sample review cannot cover all resolution transforms")
    longest = min(rows, key=lambda r: (-len(r["history_records"]), r["sample_id"]))
    longest_geometry = (longest["width"], longest["height"])
    representatives = {}
    for key, group in buckets.items():
        if key == longest_geometry:
            representatives[key] = [longest]
            continue
        by_tags = {}
        for r in group:
            tags = frozenset(review_tags(r))
            by_tags.setdefault(tags, r)
        representatives[key] = list(by_tags.values())
    # Deterministic beam search: eight stages, limited to 2000 coverage states.
    states = [(frozenset(), [])]
    for key in sorted(representatives):
        next_states = {}
        for covered, chosen in states:
            for r in representatives[key]:
                tags = covered | review_tags(r)
                candidate = chosen + [r]
                old = next_states.get(tags)
                if old is None or [x["sample_id"] for x in candidate] < [
                    x["sample_id"] for x in old
                ]:
                    next_states[tags] = candidate
        states = sorted(
            next_states.items(),
            key=lambda p: (-len(p[0]), [r["sample_id"] for r in p[1]]),
        )[:2000]
    for covered, chosen in states:
        if required <= covered and len(chosen) == 8:
            return chosen
    missing = sorted(required - set(states[0][0]))
    raise ValueError("exact-eight risk coverage conflict: " + ", ".join(missing))


def balanced_split_assignment(rows):
    """Keep entire intent families together; approximate 70/15/15 without label-level splitting."""
    import itertools

    counts = collections.Counter(intent_family(r["instruction"]) for r in rows)
    groups = sorted(counts)
    total = sum(counts.values())
    labels = ("train", "validation", "test")
    best = None
    for destinations in itertools.product(labels, repeat=len(groups)):
        if set(destinations) != set(labels):
            continue
        assigned = dict(zip(groups, destinations))
        measured = collections.Counter()
        for group, split in assigned.items():
            measured[split] += counts[group]
        score = sum(
            (measured[split] / total - target) ** 2
            for split, target in zip(labels, (0.70, 0.15, 0.15))
        )
        rank = (score, digest(assigned))
        if best is None or rank < best[0]:
            best = (rank, assigned)
    if best is None:
        raise ValueError("insufficient independent intent groups for three splits")
    return best[1]


def read_json(path):
    import gzip
    from pathlib import Path

    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value):
    """Exclusive, deterministic compressed manifests keep the EC2 disk bounded."""
    import gzip
    import io
    from pathlib import Path

    path = Path(path)
    with path.open("xb") as raw:
        if path.suffix == ".gz":
            with (
                gzip.GzipFile(
                    filename="", fileobj=raw, mode="wb", mtime=0
                ) as compressed,
                io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as stream,
            ):
                json.dump(value, stream, ensure_ascii=False, separators=(",", ":"))
                stream.write("\n")
        else:
            raw.write(
                (
                    json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
                ).encode()
            )
