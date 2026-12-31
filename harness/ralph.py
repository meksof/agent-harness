"""Ralph loop: detect polite agent stops mid-task, evaluate whether the
goal is met, force continuation in a fresh context if work remains.

Two-stage evaluation:
1. Cheap check — does plan.md have open items? If yes, work remains.
2. Expensive check — semantic evaluation via TypeSafe System One noul.
   Catches the "plan looks done but the goal isn't" case. Ambiguous
   probabilities (in [0.30, 0.70]) are logged to
   ./harness/ambiguous_ralph_decisions.log and defaulted to NOT_DONE for
   human evaluation.

When Ralph decides to force continuation, it doesn't just inject a
message — it clears the context entirely, re-runs session-start
bootstrap (which loads plan.md, status.json, and AGENTS.md), and injects
a synthetic 'continue' user message. The persistent state survives; the
polluted context does not.
"""

import csv
import os
from datetime import datetime, timezone

import requests

from harness.config import (
    TYPE_SAFE_API_KEY,
    TYPE_SAFE_MODEL,
    TYPE_SAFE_BASE_URL,
    TYPE_SAFE_AMBIGUOUS_LO,
    TYPE_SAFE_AMBIGUOUS_HI,
    TYPE_SAFE_AMBIGUOUS_LOG_PATH,
)
from harness.planning import load_plan_for_injection, mark_verification_command_unexecutable
from harness.verification import verify_tasks


def _summarize_recent(messages: list, max_chars: int = 2000) -> str:
    """Produce a compact summary of the last few turns for Ralph's semantic check.

    Not a full compaction — just enough context for the evaluator to judge
    whether the goal was met. Takes the last N assistant messages and
    truncates.
    """
    # Grab the last few assistant messages — they contain the agent's
    # claimed work. Skip tool results (too verbose for this purpose).
    assistant_texts = []
    for msg in reversed(messages):
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
        content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
        if role == "assistant" and content:
            assistant_texts.append(content)
            if len(assistant_texts) >= 3:
                break

    combined = "\n---\n".join(reversed(assistant_texts))
    if len(combined) > max_chars:
        combined = combined[:max_chars] + "\n[truncated]"
    return combined or "(no recent assistant messages)"


def _typesafe_task_check(
    goal: str,
    task_result: dict,
    messages: list,
) -> tuple[bool, str]:
    """Ask JEV/SystemOne whether one objective-passing task is complete."""
    if not TYPE_SAFE_API_KEY:
        return False, "TYPE_SAFE_API_KEY is not set"

    task_description = task_result.get("task_description") or task_result.get("task")
    acceptance_criteria = task_result.get("acceptance_criteria") or task_result.get("criteria") or []
    objective_verdicts = task_result.get("objective_verdicts") or task_result
    recent_summary = _summarize_recent(messages)

    state = {
        "goal": goal,
        "task_id": task_result.get("task_id"),
        "task_description": task_description,
        "acceptance_criteria": acceptance_criteria,
        "objective_verdicts": objective_verdicts,
        "recent_assistant_messages": {
            "status": "supplementary_claims_only",
            "summary": recent_summary,
        },
    }

    payload = {
        "model": TYPE_SAFE_MODEL,
        "state": state,
        "questions": {
            "task_met": {
                "type": "noul",
                "instructions": (
                    "Has this one task been fully completed? Answer yes only when "
                    "the task description and every acceptance criterion are satisfied "
                    "by the objective verdict. Answer no for "
                    "partial work, missing evidence, failed verification, or contradicting claims. "
                    "Recent assistant messages are supplementary claims only."
                ),
            }
        },
    }

    try:
        resp = requests.post(
            f"{TYPE_SAFE_BASE_URL}/v1/systemone",
            headers={
                "Authorization": f"Bearer {TYPE_SAFE_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        noul = data["answers"]["task_met"]["noul"]
        if not isinstance(noul, (int, float)):
            raise ValueError("JEV response noul is not numeric")
    except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
        return False, f"typesafe task {task_description!r}: JEV error: {exc}"

    if noul > TYPE_SAFE_AMBIGUOUS_HI:
        return True, f"typesafe task {task_description!r} noul={noul:.2f}: task met"
    if noul < TYPE_SAFE_AMBIGUOUS_LO:
        return False, f"typesafe task {task_description!r} noul={noul:.2f}: task not met"

    _log_ambiguous_decision(
        goal,
        noul,
        recent_summary,
        load_plan_for_injection() or "(no plan)",
        task_description=task_description,
        acceptance_criteria=acceptance_criteria,
        objective_verdicts=objective_verdicts,
    )
    return False, f"typesafe ambiguous task {task_description!r} noul={noul:.2f}: defaulted to NOT_DONE"


def _typesafe_semantic_check(goal: str, messages: list, objective=None) -> tuple[bool, str]:
    """Compatibility entry point that runs JEV once per objective-passing task."""
    if objective is None:
        objective = verify_tasks()
    if objective.status != "PASS":
        return False, f"objective verification: {objective.reason}"

    failures = []
    passed_tasks = 0
    for task_result in objective.task_results:
        task_description = task_result.get("task_description") or task_result.get("task")
        if task_result.get("status") != "PASS":
            failures.append(
                f"task {task_description!r}: objective {task_result.get('status')}"
            )
            continue

        is_done, reason = _typesafe_task_check(goal, task_result, messages)
        if not is_done:
            failures.append(reason)
        else:
            passed_tasks += 1

    if failures:
        return False, "; ".join(failures)
    if passed_tasks != len(objective.task_results):
        return False, "objective verification: no task verdict available"
    return True, f"all {passed_tasks} task(s) passed objective and typesafe verification"


def _log_ambiguous_decision(
    goal: str,
    noul: float,
    recent_summary: str,
    plan: str,
    task_description: str | None = None,
    acceptance_criteria: list[str] | None = None,
    objective_verdicts: dict | None = None,
) -> None:
    """Append a task-specific ambiguous decision for human evaluation."""
    log_path = TYPE_SAFE_AMBIGUOUS_LOG_PATH
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    entry = [
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "NOT_DONE",
        f"{noul:.4f}",
        goal,
        task_description or "",
        acceptance_criteria or [],
        objective_verdicts or {},
        plan,
        recent_summary,
    ]
    write_header = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "ts",
                "decision",
                "noul",
                "goal",
                "task_description",
                "acceptance_criteria",
                "objective_verdicts",
                "plan",
                "last_3_assistant_messages",
            ])
        writer.writerow(entry)


def is_goal_met(goal: str, messages: list) -> tuple[bool, str]:
    """Evaluate separated task status, per-task verification, then TypeSafe."""
    objective = verify_tasks()
    for task_result in objective.task_results:
        objective_verdicts = task_result.get("objective_verdicts", {})
        for failure in objective_verdicts.get("failures", []):
            if not failure.get("not_executable"):
                continue
            command = failure.get("command")
            if not command:
                continue
            reason = (
                failure.get("stderr")
                or failure.get("stdout")
                or failure.get("error")
                or f"exit code {failure.get('exit_code', 'unknown')}"
            )
            mark_verification_command_unexecutable(
                task_result.get("task_id") or task_result.get("task_description") or task_result.get("task"),
                command,
                reason,
            )
    if objective.status == "BLOCKED":
        return False, f"blocked: {objective.reason}"
    if objective.status != "PASS":
        return False, f"objective verification: {objective.reason}"

    is_done, reason = _typesafe_semantic_check(goal, messages, objective)
    if is_done:
        return True, f"{reason}; objective verification passed"
    return False, reason


def should_fire(goal: str | None) -> bool:
    """Ralph fires only when explicitly invoked via /ralph AND when a
    substantive user goal has been captured.

    In the user-invoked design, the gate isn't plan.md existence — it's
    whether Ralph was actually asked to run. This function is called
    from the /ralph command handler in agent.py to guard against the
    edge case where the user typed /ralph with no prior task.

    The plan.md existence check happens in the command handler (which
    refuses invocation entirely if no plan exists), not here.
    """
    return goal is not None


def build_no_plan_refusal() -> str:
    """Message shown when /ralph is invoked but plan.md doesn't exist."""
    return (
        "[Ralph] No plan.md exists — invoke /ralph only after a plan has "
        "been created. Ask the agent to draw up a detailed plan first, "
        "then re-invoke."
    )


def build_no_goal_refusal() -> str:
    """Message shown when /ralph is invoked with no prior substantive input."""
    return (
        "[Ralph] No task in flight — send the agent a real task first, "
        "then invoke /ralph to have it drive the task to completion."
    )


def build_continuation_notice(iteration: int, reason: str) -> str:
    """The user-visible message printed when Ralph forces a continuation."""
    return (
        f"[Ralph continuation #{iteration}] Agent stopped but work remains. "
        f"Reason: {reason}. Restarting session with fresh context and continuing."
    )


def build_cap_hit_notice(max_continuations: int) -> str:
    """The user-visible message printed when Ralph hits the continuation cap."""
    return (
        f"[Ralph] Continuation cap ({max_continuations}) reached. Work still "
        f"appears to remain — please investigate before continuing. The agent "
        f"may be stuck in a loop it can't resolve, or the goal may be "
        f"underspecified. Check plan.md and recent output."
    )