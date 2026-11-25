"""Report task-Core decisions while preserving insufficient evidence and run errors."""

from collections import Counter, defaultdict


def summarize(rows, mode):
    groups = defaultdict(list)
    for row in rows:
        groups[row["payload"]["task_id"]].append(row)
    tasks = {}
    for task, items in groups.items():
        evaluations = [
            item["result"]["evaluation"] for item in items if item["status"] == "Completed"
        ]
        verdicts = Counter(e["verdict"] for e in evaluations if is_judged(e))
        judged = sum(verdicts.values())
        tasks[task] = {
            "samples": len(items),
            "states": dict(Counter(item["status"] for item in items)),
            "verdicts": dict(verdicts),
            "judged": judged,
            "insufficient_evidence": sum(
                not is_judged(e) for e in evaluations
            ),
            "pass_rate_judged": verdicts["Pass"] / judged if judged else None,
        }
    return {
        "mode": mode,
        "states": dict(Counter(row["status"] for row in rows)),
        "tasks": tasks,
        "attempts": sum(row["attempts"] for row in rows),
        "human_required": sum(row["terminal"] for row in rows),
    }


def is_judged(evaluation):
    return evaluation["verdict"] in {"Pass", "Fail"}


def compare_summary(pairs, truth):
    judged = [(a, b) for a, b in pairs if all(
        is_judged(row["evaluation"]) for row in (a, b)
    )]
    labeled = [a for a, _ in judged if (a["task_id"], a["sample_id"]) in truth]
    return {
        "judged_pairs": len(judged),
        "verdict_agreement": sum(
            a["evaluation"]["verdict"] == b["evaluation"]["verdict"] for a, b in judged
        ) / len(judged) if judged else None,
        "accuracy": sum(
            a["evaluation"]["verdict"] == truth[(a["task_id"], a["sample_id"])] for a in labeled
        ) / len(labeled) if labeled else None,
    }
