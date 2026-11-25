"""Owner-selected eight-unit review identities; Full population is unchanged."""
import json
from .config import TASK_ROOT, load_config

def select_review(manifest, manifest_sha256):
    config = load_config()
    if manifest_sha256 != config["raw_manifest"]["sha256"]:
        raise ValueError("review source manifest identity mismatch")
    cohort = json.loads((TASK_ROOT / "config/review-cohort.json").read_text())
    if [r["base_ordinal"] for r in cohort] != config["review"]["ordinals"]:
        raise ValueError("review cohort/config identity mismatch")
    selected = []
    for row in cohort:
        window = manifest["windows"][row["base_ordinal"]]
        if window["sample_id"] != row["base_sample_id"] or any(
            window[key] != row[key] for key in ("city", "date", "source_release", "split", "start_frame")
        ):
            raise ValueError("review cohort differs from the canonical population")
        selected.append(dict(window, strata=row["strata"], selection_reason=row["selection_reason"]))
    if len(selected) != 8 or len({r["sample_id"] for r in selected}) != 8:
        raise ValueError("human review requires exactly eight unique samples")
    for key, expected in (("source_release", {2020, 2021, 2022}), ("split", {"train", "validation", "test"})):
        if {r[key] for r in selected} != expected:
            raise ValueError("review coverage incomplete: " + key)
    return {"schema": "task488-review-selection/1", "selection_version": config["review"]["selection_version"],
            "source_manifest_sha256": manifest_sha256, "count": 8,
            "candidate_population": len(manifest["windows"]), "samples": selected}
