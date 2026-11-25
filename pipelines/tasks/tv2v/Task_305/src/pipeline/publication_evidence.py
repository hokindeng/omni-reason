"""Owner-Agent publication disposition; never a human media review."""
from __future__ import annotations

def candidate_binding(candidate):
    content = candidate["content"]
    screen = candidate["privacy_technical_screen"]
    if screen["status"] != "screen-complete" or screen["frames_screened"] != content["window_frame_count"]:
        raise ValueError("incomplete source screen")
    count = screen["face_candidate_box_count"] + screen["plate_candidate_box_count"]
    if count != candidate["privacy_candidate_box_count"]:
        raise ValueError("candidate detector counts disagree")
    return {
        "logical_id": candidate["logical_id"],
        "archive_sha256": candidate["archive_sha256"],
        "archive_version_id": candidate["archive_version_id"],
        "selected_frame_paths_sha256": content["selected_frame_paths_sha256"],
        "selected_frame_content_sha256": content["selected_frame_content_sha256"],
        "frames_screened": screen["frames_screened"],
        "technical_candidate_box_count": count,
    }

def validate_publication_audit(audit, *, population=None):
    if (not isinstance(audit, dict)
        or audit.get("schema_version") != "task305-agent-publication-audit/1"
        or audit.get("task_id") != "Task_305"
        or audit.get("actor_role") != "owner-agent"
        or audit.get("human_review_claimed") is not False
        or audit.get("disposition") != "public-display-authorized-with-detector-candidates-retained"
        or audit.get("detector_candidates_adjudicated") is not False
        or audit.get("status") != "PASS"
        or not isinstance(audit.get("candidates"), list)
        or not audit["candidates"]):
        raise ValueError("invalid engineering publication audit; human PASS is not accepted")
    rows = audit["candidates"]
    if len({r["logical_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate publication audit candidate")
    if (audit.get("candidate_count") != len(rows)
        or audit.get("frames_screened") != sum(r["frames_screened"] for r in rows)
        or audit.get("technical_candidate_box_count") != sum(r["technical_candidate_box_count"] for r in rows)):
        raise ValueError("publication audit totals disagree")
    if population is not None:
        if (audit.get("population_sha256") != population["population_sha256"]
            or audit.get("detector_sha256") != population["detector_sha256"]
            or audit.get("archive_count") != population["archive_count"]
            or rows != [candidate_binding(c) for c in population["candidates"]]):
            raise ValueError("publication audit does not exactly bind the sealed population")
    return audit

def verify_candidate_publication(privacy, candidate, *, task_root, load_record):
    audit = validate_publication_audit(load_record(
        task_root, privacy["engineering_audit"], field="Owner-Agent publication audit"))
    grant = load_record(task_root, audit["publication_authorization"],
                        field="Owner public-display authorization")
    if (grant.get("schema_version") != "task305-public-display-scope/1"
        or grant.get("task_id") != "Task_305"
        or grant.get("decision_owner") != "Task Owner"
        or grant.get("basis") != "user-supplied-repository-standing-instruction"
        or grant.get("allowed_content") != ["raw-derived", "people", "faces", "license-plates"]
        or grant.get("excluded_content") != ["credentials", "login-state"]
        or grant.get("status") != "AUTHORIZED"):
        raise ValueError("missing or invalid explicit public-display authorization")
    binding = {k: privacy[k] for k in (
        "logical_id", "archive_sha256", "archive_version_id",
        "selected_frame_paths_sha256", "selected_frame_content_sha256",
        "frames_screened", "technical_candidate_box_count")}
    matches = [r for r in audit["candidates"] if r["logical_id"] == candidate.logical_id]
    if (matches != [binding] or audit["population_sha256"] != privacy["population_sha256"]
        or privacy["archive_version_id"] != candidate.archive.version_id):
        raise ValueError("engineering publication disposition does not bind candidate")
