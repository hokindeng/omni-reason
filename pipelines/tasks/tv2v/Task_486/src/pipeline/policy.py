"""Bind representative Validation and later maximum-coverage Full to one reviewed policy."""

from .config import digest, require_bounded_history, require_tap_target


def validate_generation_scope(
    manifest, policy, approved_sources, scope, selected_count, explicit_selection
):
    if policy.get("schema") != "task486-maximum-coverage-policy/4":
        raise ValueError("unsupported generation policy")
    if policy.get("allowed_target_modes") != ["tap"]:
        raise ValueError("policy must restrict targets to tap")
    if manifest.get("selection_policy", {}).get("allowed_target_modes") != ["tap"]:
        raise ValueError("manifest must restrict targets to tap")
    if policy.get("episode_cap_per_instruction") is not None:
        raise ValueError("maximum coverage policy must not cap episodes")
    if (
        manifest.get("selection_policy", {}).get("episode_cap_per_instruction", 3)
        is not None
    ):
        raise ValueError("manifest still applies an episode cap")
    if digest(approved_sources) != policy["full_source_inventory_digest"]:
        raise ValueError("approved source inventory changed")
    if scope == "validation":
        if manifest["candidate_digest"] != policy["validation_candidate_digest"]:
            raise ValueError(
                "Validation population differs from reviewed configuration"
            )
        if (
            not explicit_selection
            or not 1 <= selected_count <= policy["max_validation_generation_samples"]
        ):
            raise ValueError("Validation requires an explicit bounded sample selection")
    elif scope == "full":
        if (
            not manifest.get("source_intake_complete")
            or manifest.get("source_inventory_digest")
            != policy["full_source_inventory_digest"]
            or manifest.get("source_shard_count") != policy["full_source_shard_count"]
        ):
            raise ValueError(
                "Full requires complete approved source census, not a Validation subset"
            )
    else:
        raise ValueError("unknown generation scope")
    lookup = {r["name"]: r for r in approved_sources}
    for row in manifest["rows"]:
        require_tap_target(row)
        require_bounded_history(row)
        if (
            row["source_shard"] not in lookup
            or row["source_generation"] != lookup[row["source_shard"]]["generation"]
        ):
            raise ValueError("unapproved source generation")
        if not {r["source_shard"] for r in row["history_records"]} <= lookup.keys():
            raise ValueError("unapproved history source")
