#!/usr/bin/env python3
"""Audit the scene-level Prompt policy across all canonical candidates."""

from __future__ import annotations

import argparse
import json
import string
import sys
from collections import Counter
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.pipeline import config  # noqa: E402
from src.pipeline.grounding import prompt_for_record, prompt_sha256  # noqa: E402
from src.pipeline.inventory import (  # noqa: E402
    load_gate_b_selection,
    load_inventory,
    sha256_file,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = load_inventory(args.candidate_inventory)
    placeholders = {
        field_name
        for _, field_name, _, _ in string.Formatter().parse(config.PROMPT_TEMPLATE)
        if field_name is not None
    }
    domain_counts: Counter[str] = Counter()
    prompt_lengths: list[int] = []
    prompt_hashes: Counter[str] = Counter()
    selected_ids = set(
        load_gate_b_selection(PIPELINE_ROOT / "config" / "validation_selection.json")
    )
    selected_examples = []
    failures = []
    retired_instruction_terms = {
        "force",
        "arrow",
        "circle",
        "marker",
        "direction",
        "magnitude",
    }
    prompts_with_retired_terms = []
    object_selector_terms = {
        "ball",
        "domino",
        "initially centered",
        "ordered from",
        "% from the left",
        "% from the top",
    }
    prompts_with_object_selectors = []
    for row in rows:
        try:
            prompt = prompt_for_record(row)
            prompt_hash = prompt_sha256(row)
            domain_counts[str(row["domain"])] += 1
            prompt_lengths.append(len((prompt + "\n").encode("utf-8")))
            prompt_hashes[prompt_hash] += 1
            hits = sorted(
                term for term in retired_instruction_terms if term in prompt.lower()
            )
            if hits:
                prompts_with_retired_terms.append(
                    {"sample_id": row["sample_id"], "terms": hits}
                )
            selector_hits = sorted(
                term for term in object_selector_terms if term in prompt.lower()
            )
            if selector_hits:
                prompts_with_object_selectors.append(
                    {"sample_id": row["sample_id"], "terms": selector_hits}
                )
            if str(row["sample_id"]) in selected_ids:
                selected_examples.append(
                    {
                        "sample_id": row["sample_id"],
                        "ordinal": row["ordinal"],
                        "domain": row["domain"],
                        "prompt": prompt,
                        "prompt_sha256": prompt_hash,
                    }
                )
        except (KeyError, TypeError, ValueError) as error:
            failures.append({"sample_id": row.get("sample_id"), "error": str(error)})
    selected_examples.sort(key=lambda item: item["ordinal"])
    checks = {
        "canonical_inventory_sha256": sha256_file(args.candidate_inventory)
        == config.CANDIDATE_INVENTORY_SHA256,
        "official_goal_force_candidate_population_exact": len(rows)
        == config.EXPECTED_GOAL_FORCE_CANDIDATE_COUNT,
        "canonical_domain_counts_exact": dict(domain_counts)
        == config.EXPECTED_CANDIDATE_DOMAIN_COUNTS,
        "all_candidate_rows_retained": len(rows)
        == config.EXPECTED_GENERATION_COUNT,
        "all_prompts_constructed": not failures,
        "template_has_no_placeholders": not placeholders,
        "all_prompts_identical_scene_level": len(prompt_hashes) == 1,
        "policy_scope_is_scene_level": config.prompt_policy_config()["scope"]
        == "scene_level",
        "policy_does_not_specify_object": config.prompt_policy_config()[
            "specifies_object"
        ]
        is False,
        "object_type_not_disclosed": config.prompt_policy_config()[
            "object_type_disclosed"
        ]
        is False,
        "object_position_not_disclosed": config.prompt_policy_config()[
            "object_position_disclosed"
        ]
        is False,
        "object_ordinal_not_disclosed": config.prompt_policy_config()[
            "object_ordinal_disclosed"
        ]
        is False,
        "direction_not_disclosed": config.prompt_policy_config()[
            "force_direction_disclosed"
        ]
        is False,
        "magnitude_not_disclosed": config.prompt_policy_config()[
            "force_magnitude_disclosed"
        ]
        is False,
        "force_annotation_not_requested": config.prompt_policy_config()[
            "force_annotation_requested"
        ]
        is False,
        "no_retired_force_or_marker_terms_in_any_prompt": not (
            prompts_with_retired_terms
        ),
        "no_object_selector_terms_in_any_prompt": not prompts_with_object_selectors,
        "gate_b_examples_complete": len(selected_examples)
        == config.FORMAL_VALIDATION_COUNT,
    }
    report = {
        "schema_version": "task332-scene-level-prompt-audit/5",
        "task_id": config.TASK_ID,
        "candidate_inventory_sha256": config.CANDIDATE_INVENTORY_SHA256,
        "prompt_policy_version": config.PROMPT_POLICY_VERSION,
        "prompt_policy_sha256": config.PROMPT_POLICY_SHA256,
        "candidate_count": len(rows),
        "retained_count": len(rows),
        "excluded_count": 0,
        "domain_counts": dict(domain_counts),
        "prompt_bytes_min_max": [min(prompt_lengths), max(prompt_lengths)],
        "unique_prompt_sha256_count": len(prompt_hashes),
        "prompt_sha256_counts": dict(prompt_hashes),
        "failure_count": len(failures),
        "failures": failures,
        "prompts_with_retired_terms": prompts_with_retired_terms,
        "prompts_with_object_selectors": prompts_with_object_selectors,
        "gate_b_examples": selected_examples,
        "checks": checks,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "status": report["status"]}))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
