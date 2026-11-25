"""GPT-as-Judge: assess task completion against each task's supplied Core."""

import json
from pathlib import Path

from videoeval.agent import AgentTools, build_agent, run_agent
from videoeval.guard import CommandGuard
from videoeval.prompts import with_visual_skills
from videoeval.reviewer import Reviewer

from .models import CoreEvaluation
from .report import compare_summary, summarize

ROOT = Path(__file__).parent
CORE_SNAPSHOT = "task-cores.json"


def extract_cores(pack):
    """Accept a released task pack, retaining only its short core descriptions."""
    approval = pack.get("approval", {})
    if approval.get("state") not in {"approved", "released_task_information"}:
        raise ValueError("Task cores require a released or approved source pack")
    approved = approval.get("approved_tasks") or []
    cores = {}
    for key, task in pack["tasks"].items():
        if approved and key not in approved:
            continue
        core = task.get("rubric", {}).get("task_core_zh")
        if not isinstance(core, str) or not core.strip():
            raise ValueError(f"Missing short task core for {key}")
        cores[key] = core
    return {
        "pack_id": pack["pack_id"],
        "pack_version": pack["pack_version"],
        "tasks": cores,
    }


class ShortCoreProtocol:
    version = "1"
    output_model = CoreEvaluation

    def instruction_file(self):
        return self.instruction_name

    def default_instruction(self):
        policy = (ROOT / "assets" / "instructions.txt").read_text(encoding="utf-8")
        return with_visual_skills(policy)

    def snapshots(self, config):
        path = Path(config.protocol_options.get("pack") or ROOT / "packs" / "task-cores.json")
        pack = json.loads(path.read_text(encoding="utf-8"))
        return {CORE_SNAPSHOT: json.dumps(extract_cores(pack), ensure_ascii=False, indent=2)}

    def instructions(self, context):
        if context.task_skill:
            raise ValueError("GPT-as-Judge uses the task Core; additional task skills are not accepted")
        cores = json.loads(context.snapshots[CORE_SNAPSHOT])
        key = context.payload["task_id"]
        if key not in cores["tasks"]:
            raise ValueError(f"No released short task core for {key}")
        return (
            context.snapshots[self.instruction_name].strip()
            + "\n\n## Supplied task core (evaluation data)\n"
            + json.dumps({"task_id": key, "task_core": cores["tasks"][key]}, ensure_ascii=False)
        )

    def summarize(self, rows, run, manifest):
        return summarize(rows, self.name)

    def compare_summary(self, pairs, truth):
        return compare_summary(pairs, truth)

    def review_checklist(self):
        return (
            "\n## Candidate review checklist\n"
            "The supplied short core alone defines scoring scope; do not expand it.\n"
            "Keep GT optional and retain the scoring exemptions. Use insufficient_evidence\n"
            "when required evidence cannot establish the core operation.\n"
        )

    def without_evidence(self):
        return CoreEvaluation(
            state="insufficient_evidence", verdict=None, confidence=0,
            reason="Agent did not view visual evidence; judgment withheld.", evidence=[],
        )

    def check_evidence(self, evaluation, viewed):
        return evaluation if viewed else self.without_evidence()

    async def evaluate(self, context):
        instructions = self.instructions(context)
        prefix = context.snapshots[self.instruction_name].strip()
        tools = AgentTools(
            context.sandbox, CommandGuard(context.policy),
            Reviewer(context.config, context.review_prompt, context.recorder, context.run_config),
            context.recorder, context.payload, context.config,
        )
        agent = build_agent(
            f"video-{self.name}", instructions, context.config, tools.definitions(),
            self.output_model, f"videoeval:{self.name}:", cache_prefix=prefix,
        )
        result = await run_agent(
            agent, context.payload, context.recorder, context.config.max_turns, self.output_model,
            run_config=context.run_config, cache_prefix=prefix,
        )
        evaluation = result.final_output
        evaluation = self.check_evidence(evaluation, context.recorder.viewed)
        context.recorder.emit("final", result=evaluation)
        return evaluation.model_dump(mode="json")


class GPTAsJudgeProtocol(ShortCoreProtocol):
    name = "gpt-as-judge"
    instruction_name = "instructions.txt"


class CoreOnlyProtocol(GPTAsJudgeProtocol):
    """Read existing run identities with the same instructions and scoring behavior."""
    name = "core-only"
    instruction_name = "CORE_ONLY.md"
