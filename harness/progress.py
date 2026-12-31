"""Mutable Ralph task state and append-only execution evidence."""

import json
import os
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from harness.config import WORKSPACE

VALID_STATUSES = {"pending", "in_progress", "done", "blocked"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ralph_dir() -> Path:
    return WORKSPACE / ".ralph"


def _status_path() -> Path:
    return _ralph_dir() / "status.json"


def _progress_path() -> Path:
    return _ralph_dir() / "progress.jsonl"


@contextmanager
def _status_lock() -> Iterator[None]:
    """Serialize status read-modify-write operations across processes."""
    lock_path = _ralph_dir() / "status.json.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            if lock_file.read(1) == b"":
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _write_status(state: dict) -> None:
    """Atomically replace status.json so readers never observe partial JSON."""
    status_path = _status_path()
    status_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_path = tempfile.mkstemp(
        prefix=".status-",
        suffix=".tmp",
        dir=status_path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary_file:
            json.dump(state, temporary_file, indent=2, ensure_ascii=False)
            temporary_file.write("\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, status_path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def append_progress(kind: str, **data: object) -> None:
    ralph_dir = _ralph_dir()
    ralph_dir.mkdir(parents=True, exist_ok=True)
    entry = {"ts": _now(), "kind": kind, **data}
    with (_progress_path()).open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def read_progress() -> list[dict]:
    progress_path = _progress_path()
    if not progress_path.exists():
        return []
    entries = []
    for line in progress_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                entries.append({"kind": "invalid-entry", "raw": line})
    return entries


def load_status() -> dict:
    status_path = _status_path()
    if not status_path.exists():
        return {"goal": None, "tasks": {}, "updated_at": None}
    try:
        return json.loads(status_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"goal": None, "tasks": {}, "updated_at": None, "status_file_error": "invalid JSON"}


def format_status_for_injection(state: dict | None = None) -> str:
    """Serialize the persisted task state for agent context."""
    return json.dumps(state if state is not None else load_status(), indent=2, ensure_ascii=False)


def initialize_status(goal: str, tasks: list[dict], source: str = "plan_creation") -> dict:
    return reconcile_status(goal, tasks, source=source)


def reconcile_status(
    goal: str,
    tasks: list[dict],
    source: str = "plan_reconciliation",
) -> dict:
    """Reconcile plan tasks without deleting task status or evidence."""
    tasks = [
        task if task.get("id") else {**task, "id": f"T{index:02d}"}
        for index, task in enumerate(tasks, start=1)
    ]
    with _status_lock():
        existing = load_status()
        if existing.get("status_file_error"):
            return existing

        existing_tasks = existing.get("tasks", {})
        retired_tasks = existing.get("retired_tasks", {})
        if not isinstance(existing_tasks, dict) or not isinstance(retired_tasks, dict):
            return {
                **existing,
                "status_file_error": "status tasks and retired_tasks must be JSON objects",
            }

        task_ids = [task.get("id") for task in tasks]
        if any(not isinstance(task_id, str) or not re.fullmatch(r"T\d+", task_id) for task_id in task_ids):
            return {**existing, "status_file_error": "plan tasks require stable IDs such as T01"}
        if len(set(task_ids)) != len(task_ids):
            return {**existing, "status_file_error": "plan contains duplicate task IDs"}

        current_ids = set(task_ids)
        reconciled_tasks = {}
        consumed_keys = set()
        added_task_ids = []
        restored_task_ids = []
        conflicts = []

        for task in tasks:
            task_id = task["id"]
            name = task["text"]
            old_key = task_id if task_id in existing_tasks else name if name in existing_tasks else None
            if old_key is not None:
                old = existing_tasks[old_key]
                if not isinstance(old, dict):
                    conflicts.append(f"{task_id} has invalid status entry")
                    continue
                old_name = old.get("task")
                if old_name and old_name != name:
                    conflicts.append(f"{task_id} is already assigned to {old_name!r}, not {name!r}")
                    continue
                consumed_keys.add(old_key)
                entry = dict(old)
            elif task_id in retired_tasks:
                old = retired_tasks[task_id]
                if not isinstance(old, dict):
                    conflicts.append(f"retired task {task_id} has invalid status entry")
                    continue
                old_name = old.get("task")
                if old_name and old_name != name:
                    conflicts.append(f"retired {task_id} is assigned to {old_name!r}, not {name!r}")
                    continue
                entry = dict(old)
                entry.pop("retired_at", None)
                restored_task_ids.append(task_id)
            else:
                entry = {
                    "status": "pending",
                    "blocker": None,
                    "evidence": [],
                    "updated_at": _now(),
                }
                added_task_ids.append(task_id)

            entry["task_id"] = task_id
            entry["task"] = name
            entry.setdefault("status", "pending")
            entry.setdefault("blocker", None)
            entry.setdefault("evidence", [])
            entry.setdefault("updated_at", _now())
            reconciled_tasks[task_id] = entry

        if conflicts:
            reason = "task ID conflict: " + "; ".join(conflicts)
            append_progress(
                "status-reconciliation-conflict",
                goal=goal,
                source=source,
                conflicts=conflicts,
            )
            return {**existing, "status_file_error": reason}

        removed_task_ids = []
        for old_key, old_entry in existing_tasks.items():
            if old_key in consumed_keys or old_key in current_ids:
                continue
            entry = dict(old_entry) if isinstance(old_entry, dict) else {"legacy_value": old_entry}
            task_id = entry.get("task_id", old_key)
            if task_id in current_ids:
                continue
            entry.setdefault("task_id", task_id)
            entry.setdefault("task", old_key)
            entry.setdefault("retired_at", _now())
            retired_tasks[task_id] = entry
            removed_task_ids.append(task_id)

        for task_id in restored_task_ids:
            retired_tasks.pop(task_id, None)

        warnings = []
        if removed_task_ids:
            warnings.append(
                "Tasks removed from plan were archived, not deleted: "
                + ", ".join(sorted(removed_task_ids))
            )

        state = {
            "goal": goal,
            "tasks": reconciled_tasks,
            "retired_tasks": retired_tasks,
            "updated_at": _now(),
        }
        _write_status(state)

    append_progress(
        "status-reconciled",
        goal=goal,
        source=source,
        previous_task_ids=sorted(existing_tasks),
        current_task_ids=sorted(current_ids),
        added_task_ids=added_task_ids,
        removed_task_ids=removed_task_ids,
        restored_task_ids=restored_task_ids,
        task_count=len(tasks),
        warnings=warnings,
    )
    if warnings:
        state["reconciliation_warnings"] = warnings
    return state


def set_task_status(task_id: str, status: str, blocker: str | None = None, evidence: str | None = None) -> str:
    if status not in VALID_STATUSES:
        return f"error: invalid status {status!r}. Valid statuses: {sorted(VALID_STATUSES)}"
    if not re.fullmatch(r"T\d+", task_id):
        return "error: task must be a stable task ID such as T01"

    normalized_blocker = blocker.strip() if blocker and blocker.strip().lower() not in {"none", "null"} else None
    with _status_lock():
        state = load_status()
        if state.get("status_file_error"):
            return f"error: {state['status_file_error']}"
        tasks = state.get("tasks", {})
        if task_id not in tasks:
            return f"error: unknown task ID {task_id!r}"

        entry = tasks[task_id]
        old_status = entry.get("status", "pending")
        entry["status"] = status
        entry["blocker"] = normalized_blocker
        entry["updated_at"] = _now()
        if evidence:
            entry.setdefault("evidence", []).append(evidence)
        state["updated_at"] = _now()
        _write_status(state)

    append_progress(
        "task-status",
        task=entry.get("task", task_id),
        task_id=task_id,
        old_status=old_status,
        status=status,
        blocker=normalized_blocker,
        evidence=evidence,
    )
    return f"[progress] {task_id!r}: {old_status} → {status}"


def progress_summary(max_entries: int = 30) -> str:
    entries = read_progress()
    if not entries:
        return "(no progress evidence recorded)"
    return "\n".join(json.dumps(entry, sort_keys=True) for entry in entries[-max_entries:])
