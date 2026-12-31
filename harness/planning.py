"""Planning support: a persistent plan.md file that the agent maintains
via the dedicated update_plan tool.
The harness owns three things:
1. The plan.md format (strict markdown checkbox list)
2. The session-start injection (loads plan.md into context on turn 1)
3. Periodic update reminders (nudges the agent every N turns)
The model owns two things:
1. When to create the plan (decides a task warrants planning)
2. What tasks belong in the plan (decomposition is a model responsibility)
"""

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

from harness.config import (
    PLAN_FILENAME,
    PLAN_REMINDER_INTERVAL,
    PLAN_INJECTION_MAX_CHARS,
    WORKSPACE,
)
from harness.progress import append_progress, initialize_status, load_status, reconcile_status
from harness.tools.registry import tool


def _plan_path() -> Path:
    """Absolute path to workspace/plan.md."""
    return WORKSPACE / PLAN_FILENAME


def _now_iso() -> str:
    """UTC timestamp in ISO-8601 for log entries."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _empty_plan(goal: str = "New task") -> str:
    """The initial plan.md content when the file is created for the first time."""
    return (
        f"# Plan: {goal}\n\n"
        f"## Status: in progress\n\n"
        f"## Tasks\n\n"
        f"## Log\n"
        f"- {_now_iso()} — Plan created\n"
    )


def _parse_tasks(plan_text: str) -> list[dict]:
    """Parse task contracts without interpreting status from plan.md."""
    tasks = []
    current = None
    section = None

    for line in plan_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("### "):
            heading = stripped[4:].strip()
            match = re.match(r"^(T\d+)\.\s+(.+)$", heading)
            if match:
                task_id, text = match.groups()
            else:
                text = heading.split(".", 1)[1].strip() if "." in heading else heading
                task_id = f"T{len(tasks) + 1:02d}"
            current = {
                "id": task_id,
                "text": text,
                "acceptance_criteria": [],
                "manual_acceptance": [],
                "verification_commands": [],
            }
            tasks.append(current)
            section = None
            continue
        if stripped.startswith("#### Acceptance Criteria"):
            section = "acceptance"
            continue
        if stripped.startswith("#### Manual Acceptance"):
            section = "manual"
            continue
        if stripped.startswith("#### Verification Commands"):
            section = "verification"
            continue
        if stripped.startswith("#### "):
            section = None
            continue
        if stripped.startswith("## "):
            section = None
            continue
        if current and section and stripped.startswith("- "):
            item = stripped[2:].strip()
            if section == "acceptance":
                current["acceptance_criteria"].append(item)
            elif section == "manual":
                current["manual_acceptance"].append(item)
            elif section == "verification" and item.lower() != "none":
                if item.startswith("[shell] "):
                    item = item[len("[shell] "):].strip()
                elif item.startswith("`") and item.endswith("`"):
                    item = item[1:-1]
                if item.startswith("[NOT EXECUTABLE] "):
                    command, _, detail = item[len("[NOT EXECUTABLE] "):].partition(" <!-- ")
                    if detail.endswith(" -->"):
                        detail = detail[:-4]
                    current["verification_commands"].append({
                        "command": command.strip(),
                        "not_executable": True,
                        "reason": detail.strip(),
                    })
                elif not stripped[2:].strip().startswith(("[shell] ", "`")):
                    current["verification_commands"].append({
                        "command": item,
                        "not_executable": True,
                        "reason": "mark shell commands with [shell] or inline code; move prose to Manual Acceptance",
                    })
                else:
                    current["verification_commands"].append(item)

    return tasks


def _render_plan(goal: str, tasks: list[dict], log_entries: list[str] | None = None) -> str:
    """Render plan.md as immutable goal/task contracts, never mutable status."""
    lines = [f"# Plan: {goal}", "", "## Goal", "", goal, "", "## Tasks", ""]
    for index, task in enumerate(tasks, start=1):
        task_id = task.get("id") or f"T{index:02d}"
        lines.append(f"### {task_id}. {task['text']}")
        lines.extend(["", "#### Acceptance Criteria"])
        for criterion in task["acceptance_criteria"]:
            lines.append(f"- {criterion}")
        manual_acceptance = task.get("manual_acceptance", [])
        if manual_acceptance:
            lines.extend(["", "#### Manual Acceptance"])
            for criterion in manual_acceptance:
                lines.append(f"- {criterion}")
        lines.extend(["", "#### Verification Commands"])
        commands = task["verification_commands"]
        if commands:
            for command in commands:
                if isinstance(command, dict) and command.get("not_executable"):
                    detail = " ".join(str(command.get("reason", "")).split())
                    lines.append(
                        f"- [NOT EXECUTABLE] {command['command']} <!-- {detail} -->"
                    )
                else:
                    lines.append(f"- [shell] {command}")
        else:
            lines.append("- none")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _extract_goal(plan_text: str) -> str:
    """Extract the goal from the plan's first heading. Falls back to 'New task'."""
    for line in plan_text.splitlines():
        if line.startswith("# Plan: "):
            return line[len("# Plan: "):].strip()
    return "New task"


def _extract_log(plan_text: str) -> list[str]:
    """Extract log entries from the plan. Falls back to empty list."""
    entries = []
    in_log = False
    for line in plan_text.splitlines():
        if line.strip() == "## Log":
            in_log = True
            continue
        if in_log and line.strip().startswith("- "):
            entries.append(line.strip()[2:])
    return entries


def has_open_items() -> bool:
    """True if separate status state has at least one non-done task."""
    state = ensure_status_for_plan()
    if state.get("status_file_error") or state.get("reconciliation_warnings"):
        return True
    tasks = state.get("tasks", {})
    return any(item.get("status") != "done" for item in tasks.values())


def load_plan() -> str | None:
    """Return the complete plan contract for parsing and reconciliation."""
    path = _plan_path()
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def load_plan_for_injection() -> str | None:
    """Return a context-sized plan excerpt for model injection."""
    content = load_plan()
    if content is None:
        return None
    if len(content) > PLAN_INJECTION_MAX_CHARS:
        truncated = content[:PLAN_INJECTION_MAX_CHARS]
        return truncated + f"\n\n[Truncated at {PLAN_INJECTION_MAX_CHARS} chars]"
    return content


def build_reminder_message() -> str:
    """The system message the harness injects when the reminder fires."""
    return (
        "[Planning reminder] You have open tasks in the Ralph status state. "
        "Use update_task_status(task_id, status, blocker?, evidence?) with a stable task ID when work progresses. "
        "Use update_plan only to change acceptance criteria, manual acceptance, or verification commands."
    )


@tool
def update_task_status(task_id: str, status: str, blocker: str | None = None, evidence: str | None = None) -> str:
    """Update one task by stable ID in .ralph/status.json; never write the state file directly."""
    from harness.progress import set_task_status
    return set_task_status(task_id, status, blocker=blocker, evidence=evidence)


@tool
def update_plan(
    task: str,
    acceptance_criteria: list[str] | None = None,
    verification_commands: list[str] | None = None,
    manual_acceptance: list[str] | None = None,
) -> str:
    """Update immutable acceptance or verification contract for one task."""
    path = _plan_path()
    if not path.exists():
        return "error: plan.md does not exist; call create_plan first"

    existing_text = path.read_text()
    goal = _extract_goal(existing_text)
    tasks = _parse_tasks(existing_text)
    matching = next((item for item in tasks if item["text"] == task or item["id"] == task), None)
    if matching is None:
        return f"error: unknown task {task!r}"
    if acceptance_criteria is not None:
        matching["acceptance_criteria"] = [item.strip() for item in acceptance_criteria if item.strip()]
    if manual_acceptance is not None:
        matching["manual_acceptance"] = [item.strip() for item in manual_acceptance if item.strip()]
    if verification_commands is not None:
        matching["verification_commands"] = [item.strip() for item in verification_commands if item.strip() and item.lower() != "none"]

    path.write_text(_render_plan(goal, tasks))
    return f"[update_plan] updated contract for {task!r}"


def mark_verification_command_unexecutable(task: str, command: str, reason: str) -> bool:
    """Persist a failed verification command in plan.md so it is not rerun blindly."""
    path = _plan_path()
    if not path.exists():
        return False

    plan_text = path.read_text()
    goal = _extract_goal(plan_text)
    tasks = _parse_tasks(plan_text)
    matching = next(
        (item for item in tasks if item["text"] == task or item["id"] == task),
        None,
    )
    if matching is None:
        return False

    commands = matching["verification_commands"]
    for index, planned_command in enumerate(commands):
        if isinstance(planned_command, dict):
            continue
        if planned_command == command:
            detail = " ".join(str(reason).split())[:240] or "verification failed"
            commands[index] = {
                "command": command,
                "not_executable": True,
                "reason": detail,
            }
            path.write_text(_render_plan(goal, tasks), encoding="utf-8")
            append_progress(
                "verification-command-marked-not-executable",
                task=matching["id"],
                command=command,
                reason=detail,
            )
            return True
    return False


class PlanTask(TypedDict):
    text: str
    acceptance_criteria: list[str]
    manual_acceptance: list[str]
    verification_commands: list[str]


@tool
def create_plan(goal: str, tasks: list[PlanTask]) -> str:
    """Create plan.md with immutable task contracts and initialize separate task status."""
    goal = goal.strip()
    normalized = []
    for item in tasks:
        text = item.get("text", "").strip()
        criteria = [criterion.strip() for criterion in item.get("acceptance_criteria", []) if criterion.strip()] if item else []
        commands = [command.strip() for command in item.get("verification_commands", []) if command.strip() and command.lower() != "none"] if item else []
        if not text:
            return "error: every task must have non-empty text"
        if not criteria:
            return f"error: task {text!r} must have acceptance_criteria"
        manual_criteria = [
            criterion.strip()
            for criterion in item.get("manual_acceptance", [])
            if criterion.strip()
        ]
        normalized.append({
            "id": f"T{len(normalized) + 1:02d}",
            "text": text,
            "acceptance_criteria": criteria,
            "manual_acceptance": manual_criteria,
            "verification_commands": commands,
        })

    if not goal:
        return "error: goal must not be empty"
    if not normalized:
        return "error: tasks must contain at least one task"

    path = _plan_path()
    if path.exists():
        return "error: plan.md already exists; use update_plan to change task contracts"

    path.write_text(_render_plan(goal, normalized))
    initialize_status(goal, normalized)
    return f"[create_plan] created immutable plan with {len(normalized)} task(s)"


def ensure_status_for_plan() -> dict:
    """Create or reconcile status.json from the current plan.md contract."""
    plan = load_plan()
    if plan is None:
        return load_status()
    goal = _extract_goal(plan)
    tasks = _parse_tasks(plan)
    if not tasks:
        return load_status()
    return reconcile_status(goal, tasks, source="lifecycle_sync")