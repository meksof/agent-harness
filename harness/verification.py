"""Task-specific objective verification for Ralph."""

import subprocess
from dataclasses import dataclass

from harness.config import WORKSPACE
from harness.planning import (
    _parse_tasks,
    ensure_status_for_plan,
    load_plan,
)
from harness.progress import load_status, read_progress, append_progress


@dataclass(frozen=True)
class TaskVerification:
    task: str
    status: str
    reason: str
    evidence: dict


@dataclass(frozen=True)
class VerificationSummary:
    status: str
    reason: str
    task_results: list[dict]


def verify_tasks() -> VerificationSummary:
    plan = load_plan()
    if not plan:
        return VerificationSummary("NOT_DONE", "plan.md does not exist", [])

    reconciled_state = ensure_status_for_plan()
    tasks = _parse_tasks(plan)
    if not tasks:
        return VerificationSummary("NOT_DONE", "plan.md has no task contracts", [])

    if reconciled_state.get("status_file_error"):
        return VerificationSummary("BLOCKED", reconciled_state["status_file_error"], [])
    warnings = reconciled_state.get("reconciliation_warnings", [])
    if warnings:
        return VerificationSummary(
            "NOT_DONE",
            "; ".join(warnings),
            [{"reconciliation_warnings": warnings}],
        )

    state = load_status()
    if state.get("status_file_error"):
        return VerificationSummary("BLOCKED", state["status_file_error"], [])

    task_state = state.get("tasks", {})
    missing_status = [
        task.get("id", task["text"])
        for task in tasks
        if task.get("id", task["text"]) not in task_state
    ]
    if missing_status:
        return VerificationSummary("NOT_DONE", "status state missing task(s)", [{"missing_tasks": missing_status}])

    results = []
    failures = []
    for task in tasks:
        name = task["text"]
        task_id = task.get("id", name)
        status_entry = task_state[task_id]
        mutable_status = status_entry.get("status", "pending")

        if mutable_status == "blocked":
            reason = status_entry.get("blocker") or "task is blocked"
            result = {
                "task": name,
                "task_id": task_id,
                "task_description": name,
                "status": "BLOCKED",
                "reason": reason,
                "criteria": task["acceptance_criteria"],
                "acceptance_criteria": task["acceptance_criteria"],
                "objective_verdicts": {
                    "status": "BLOCKED",
                    "reason": reason,
                    "mutable_status": mutable_status,
                    "blocker": reason,
                    "evidence": status_entry.get("evidence", []),
                },
            }
            results.append(result)
            failures.append(result)
            continue

        if mutable_status != "done":
            reason = f"status is {mutable_status}"
            result = {
                "task": name,
                "task_id": task_id,
                "task_description": name,
                "status": "NOT_DONE",
                "reason": reason,
                "criteria": task["acceptance_criteria"],
                "acceptance_criteria": task["acceptance_criteria"],
                "objective_verdicts": {
                    "status": "NOT_DONE",
                    "reason": reason,
                    "mutable_status": mutable_status,
                    "blocker": status_entry.get("blocker"),
                    "evidence": status_entry.get("evidence", []),
                },
            }
            results.append(result)
            failures.append(result)
            continue

        command_results = []
        command_failures = []
        for planned_command in task["verification_commands"]:
            if isinstance(planned_command, dict) and planned_command.get("not_executable"):
                command = planned_command["command"]
                command_failure = {
                    "command": command,
                    "not_executable": True,
                    "reason": planned_command.get("reason", "marked not executable in plan.md"),
                }
                command_results.append(command_failure)
                command_failures.append(command_failure)
                continue

            command = planned_command
            syntax = subprocess.run(
                ["bash", "-n", "-c", command],
                cwd=WORKSPACE,
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if syntax.returncode != 0:
                command_failure = {
                    "command": command,
                    "not_executable": True,
                    "reason": syntax.stderr.strip() or f"shell syntax check exited {syntax.returncode}",
                    "exit_code": syntax.returncode,
                    "stderr": syntax.stderr[-2000:],
                    "stdout": syntax.stdout[-2000:],
                }
                command_results.append(command_failure)
                command_failures.append(command_failure)
                append_progress("task-verification", task=name, **command_failure)
                continue
            try:
                completed = subprocess.run(
                    ["bash", "-lc", command],
                    cwd=WORKSPACE,
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                command_failures.append({"command": command, "error": str(exc), "not_executable": True})
                continue

            command_result = {
                "command": command,
                "exit_code": completed.returncode,
                "stdout": completed.stdout[-2000:],
                "stderr": completed.stderr[-2000:],
            }
            command_results.append(command_result)
            append_progress("task-verification", task=name, **command_result)
            if completed.returncode != 0:
                if completed.returncode == 127:
                    command_result["not_executable"] = True
                    command_result["reason"] = completed.stderr.strip() or "command not found"
                command_failures.append(command_result)

        if command_failures:
            result = {
                "task": name,
                "task_id": task_id,
                "task_description": name,
                "status": "NOT_DONE",
                "reason": "task verification command(s) failed",
                "failures": command_failures,
                "criteria": task["acceptance_criteria"],
                "acceptance_criteria": task["acceptance_criteria"],
                "objective_verdicts": {
                    "status": "NOT_DONE",
                    "reason": "task verification command(s) failed",
                    "mutable_status": mutable_status,
                    "blocker": None,
                    "commands": command_results,
                    "failures": command_failures,
                    "evidence": status_entry.get("evidence", []),
                },
            }
            results.append(result)
            failures.append(result)
        else:
            results.append({
                "task": name,
                "task_id": task_id,
                "task_description": name,
                "status": "PASS",
                "reason": "task status and verification passed",
                "criteria": task["acceptance_criteria"],
                "acceptance_criteria": task["acceptance_criteria"],
                "objective_verdicts": {
                    "status": "PASS",
                    "reason": "task status and verification passed",
                    "mutable_status": mutable_status,
                    "blocker": None,
                    "commands": command_results,
                    "failures": [],
                    "evidence": status_entry.get("evidence", []),
                },
            })

    if any(result["status"] == "BLOCKED" for result in results):
        return VerificationSummary("BLOCKED", "one or more tasks are blocked", results)
    if failures:
        return VerificationSummary("NOT_DONE", "one or more tasks are incomplete or failed verification", results)

    append_progress("objective-verification", status="passed", task_count=len(tasks))
    return VerificationSummary("PASS", "all task statuses and verification commands passed", results)


def verification_summary_text() -> str:
    progress = read_progress()
    return "\n".join(str(entry) for entry in progress[-30:]) if progress else "(no progress evidence recorded)"
