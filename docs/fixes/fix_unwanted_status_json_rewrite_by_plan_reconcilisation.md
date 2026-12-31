# Fix: Unwanted `status.json` Rewrites During Plan Reconciliation

## Problem

`.ralph/status.json` is mutable execution state, but it can currently be overwritten through the generic workspace `write` tool and rewritten by plan reconciliation. Reconciliation replaces the active task map with exactly the tasks parsed from `plan.md`; any status entries not present in the current plan are silently discarded.

## Incident Evidence

The progress log shows this sequence on 2026-12-03:

- At 14:30:44Z, plan reconciliation had five tasks (T01–T05).
- At 14:33:43Z, the model called the generic `write` tool on `.ralph/status.json` with all eleven task IDs (T01–T11). This bypassed the task-scoped status tool.
- At 14:36Z, reconciliation again saw five plan tasks. The direct write did not persist as the active state because reconciliation rebuilt the task map from the plan.
- At 14:38:08Z, reconciliation saw seven tasks and recorded T06 and T07 as new. T08–T11 were absent from that plan and were dropped from the active status map.
- At 14:40Z, individual `update_task_status` calls updated T01–T07. No corresponding status updates were made for T08–T11.

The direct write was an unsafe model tool choice, but it did not cause the final seven-task state. The plan/status mismatch and destructive reconciliation did. The current plan has eleven tasks while the attached status state contains only seven.

## Root Causes

1. `write(path, content)` blocks writes to `AGENTS.md` and `plan.md`, but not `.ralph/status.json`.
2. `reconcile_status()` builds a new task dictionary from the current plan and replaces the old dictionary. Removed plan tasks are silently deleted from status.
3. Reconciliation logs added task IDs, but not removed IDs or the previous task count, making accidental shrinkage hard to diagnose.
4. A status update is exposed as a tool, but there is no filesystem-level guard requiring the model to use it.
5. `ensure_status_for_plan()` parsed `load_plan_for_injection()`, which truncates plans at 5,000 characters. The current plan is 8,750 characters, so reconciliation saw only T01–T07 even though T08–T11 were present in `plan.md`.

## Design Rule

The model may update one task's status through `update_task_status(task_id, status, blocker?, evidence?)`. The model must not author or replace `.ralph/status.json` directly.

The status tool may serialize the full JSON document internally; that is an implementation detail. The important guarantee is that the tool accepts a task ID and changes only that task's entry while preserving every other task and its evidence. For durability, write the updated document atomically (temporary file plus replace) and use a lock if multiple harness processes may update the same workspace.

## Proposed Fix

### 1. Guard status state from generic filesystem writes

- Resolve the requested workspace path before checking protected paths, so aliases such as `.ralph/../.ralph/status.json` cannot bypass the check.
- Refuse generic `write()` and `delete()` operations whose resolved target is `.ralph/status.json`.
- Return an actionable message directing the caller to `update_task_status` and the task ID.
- Keep status ownership in the progress module; do not make `plan.md` or the model responsible for writing the state document.

The shell tool remains a separate escape hatch if its policy permits arbitrary writes. Keep the system prompt explicit, and consider adding a shell-policy rule for commands that directly overwrite status state if the policy can enforce it reliably. Do not claim filesystem guards make shell writes impossible unless that path is also controlled.

### 2. Make reconciliation non-destructive

- Preserve task entries that disappear from the current plan in a `retired_tasks` map (or equivalent archived state) with their last status, blocker, evidence, and retirement timestamp.
- If a retired task ID returns to the plan, restore its existing state rather than initializing it as pending or losing its history.
- If a task ID is reused with a different task description, do not silently transfer the old status. Report an ID/description conflict and require an explicit new ID or migration.
- Reconciliation may add new plan tasks as `pending`, but must not silently erase status or evidence.
- Log `previous_task_ids`, `current_task_ids`, `added_task_ids`, `removed_task_ids`, and the reconciliation source. If tasks are removed, surface a warning in the result rather than reporting reconciliation as an ordinary success.
- Parse/reconcile the complete on-disk plan. Apply the prompt-injection character limit only to the copy sent to the model.

### 3. Keep task updates explicitly scoped

- Require a stable task ID for `update_task_status`; reject unknown IDs and invalid statuses without changing the file.
- Update only the selected entry's `status`, `blocker`, timestamp, and appended evidence.
- Ensure `blocker` is normalized to `null` when clearing a blocker; do not store the string `"none"`.
- Record the task ID and old/new status in progress evidence.
- Do not let a call to update one task implicitly reconcile or reset unrelated task entries. Run reconciliation only at explicit lifecycle points and make its effects auditable.

### 4. Recover the current workspace state

After landing the safeguards, reconcile the current eleven-task plan without discarding existing records:

- Preserve T01–T07 exactly, including their evidence and current status.
- Add T08–T11 as pending unless their prior status/evidence can be recovered from an archive or prior status snapshot.
- Preserve any extra old task entries in the archive instead of deleting them.
- Record this as an explicit migration/recovery event in `progress.jsonl`.

## Acceptance Tests

- Generic `write()` and `delete()` refuse `.ralph/status.json`, including normalized path aliases.
- Updating T03 changes T03 only; T01–T02 and T04–T11 remain byte-for-byte equivalent at the data level, with evidence preserved.
- Reconciliation from eleven tasks to seven archives T08–T11 and reports the removed IDs.
- Reintroducing an archived task restores its history and status.
- Reusing T03 for a different description produces a conflict instead of inheriting T03's prior `done` state.
- Adding a new task creates only that task as pending.
- Invalid status updates and unknown IDs leave `status.json` unchanged.
- Progress evidence clearly distinguishes `task-status` updates from `status-reconciled` migrations and records removed IDs.
- A plan longer than `PLAN_INJECTION_MAX_CHARS` still reconciles every task after the injection truncation point.

## Files Likely to Change

- `harness/tools/filesystem.py`: reject direct writes/deletes of status state using resolved paths.
- `harness/progress.py`: task-scoped atomic updates, non-destructive reconciliation, archived tasks, and detailed reconciliation events.
- `harness/planning.py`: call reconciliation only at intended lifecycle points; status updates should not trigger a destructive plan sync.
- `harness/prompts/system.txt`: explicitly prohibit writing `.ralph/status.json` and require `update_task_status` with a task ID.
- `tests/`: filesystem guard, task update isolation, reconciliation/archive, restore, and ID-conflict coverage.

## Implementation and Recovery

- Generic filesystem `write()` and `delete()` now protect the normalized status-file path and its lock file.
- Status updates require a stable task ID, update only that entry, normalize a cleared blocker to `null`, and record old/new status. Writes are atomic and serialized across processes.
- Reconciliation archives removed tasks, restores reintroduced tasks, rejects task-ID/description conflicts, logs full task-ID sets and source, and surfaces an archive warning.
- Parsing and verification now use the complete plan; only prompt injection uses the 5,000-character cap.
- Regression coverage passes: 23 tests.
- Recovery source `manual_recovery_after_full_plan_parse_fix` added T08–T11 without changing T01–T07. T08/T09 are `in_progress` based on historical implementation evidence; their browser acceptance remains unverified. T10/T11 are `pending` because current container and integration-test evidence is absent.

The generic shell remains a separate write surface. The system prompt explicitly forbids direct status-file edits, but the filesystem tool guard does not prevent arbitrary shell commands from modifying workspace files.
