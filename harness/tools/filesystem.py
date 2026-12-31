"""Filesystem tools: read, write, list, delete — all bounded to the workspace."""

from pathlib import Path
from harness.tools.registry import tool
from harness.config import WORKSPACE, PLAN_FILENAME


def _resolve_path(path: str) -> Path:
    """
    Resolve `path` against the workspace and confirm it stays inside.

    Raises ValueError if the resolved path escapes WORKSPACE — this is the
    hard constraint that prevents the agent from reading or modifying
    anything outside its sandbox.
    """
    # Step 1: join the user-supplied path against the workspace, then canonicalize.
    # Canonicalization expands `..` segments — without it, `../../../etc/passwd`
    # would slip past the check below.
    target = (WORKSPACE / path).resolve()

    # Step 2: confirm the canonical path is still inside WORKSPACE.
    # If `..` walked the path out of the workspace, this catches it.
    if not target.is_relative_to(WORKSPACE):
        raise ValueError(f"path escapes workspace: {path}")

    return target


def _managed_file_restriction(target: Path, operation: str) -> str | None:
    """Describe why a harness-owned file cannot be changed by this operation."""
    restrictions = (
        (
            (WORKSPACE / "AGENTS.md").resolve(),
            "AGENTS.md is managed memory. Use remember(category, entry) to update it.",
        ),
        (
            (WORKSPACE / PLAN_FILENAME).resolve(),
            f"{PLAN_FILENAME} is managed plan data. Use update_plan(task, ...) to change its contract.",
        ),
        (
            (WORKSPACE / ".ralph" / "status.json").resolve(),
            ".ralph/status.json is managed task state. Use update_task_status(task_id, ...) to update one task.",
        ),
        (
            (WORKSPACE / ".ralph" / "status.json.lock").resolve(),
            ".ralph/status.json.lock is an internal harness lock file.",
        ),
    )
    for managed_path, reason in restrictions:
        if target == managed_path:
            return f"[filesystem] Cannot {operation} {managed_path.name}: {reason}"
    return None


@tool
def read(path: str) -> str:
    """Read the contents of a file from the workspace, by path."""
    # Resolve safely, then read the file's text content in one call.
    return _resolve_path(path).read_text()


@tool
def write(path: str, content: str) -> str:
    """Write content to a file in the workspace.
    Overwrites the file if it exists; creates it (and any parent
    directories) if it doesn't. Path is relative to the workspace root.
    Harness-owned files are restricted to their respective management tools.
    """
    resolved = _resolve_path(path)
    restriction = _managed_file_restriction(resolved, "write to")
    if restriction:
        return restriction

    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(content)
    return f"wrote {path}"


@tool
def list(path: str = ".") -> str:
    """List the files and directories at the given path inside the workspace.
    Defaults to the workspace root. Returns one entry per line."""
    # Step 1: resolve the path safely. Defaults to workspace root.
    target = _resolve_path(path)

    # Step 2: refuse if the target isn't a directory — return an error string.
    if not target.is_dir():
        return f"error: not a directory: {path}"

    # Step 3: sort entries for deterministic output; append `/` to directories
    # so the model can distinguish them from files at a glance.
    entries = sorted(target.iterdir())
    return "\n".join(e.name + ("/" if e.is_dir() else "") for e in entries)

@tool
def mkdir(path: str) -> str:
    """Create a directory in the workspace, including any parent directories.
    No error if the directory already exists."""
    # Step 1: resolve the target path safely.
    target = _resolve_path(path)

    # Step 2: create the directory tree. `parents=True` builds the full chain
    # so the agent can create nested paths in one call. `exist_ok=True` makes
    # re-creating an existing directory a no-op rather than an error.
    target.mkdir(parents=True, exist_ok=True)

    return f"created directory {path}"

@tool
def delete(path: str) -> str:
    """Delete an ordinary workspace file, but not harness-managed files."""
    # Step 1: resolve the path safely.
    target = _resolve_path(path)

    restriction = _managed_file_restriction(target, "delete")
    if restriction:
        return restriction

    # Step 2: refuse directories — recursive delete is too high blast-radius
    # for Chapter 3 (workspace is on the host). The constraint loosens in Chapter 5.
    if target.is_dir():
        return f"error: refusing to delete directory: {path}"

    # Step 3: delete the file and confirm.
    target.unlink()
    return f"deleted {path}"