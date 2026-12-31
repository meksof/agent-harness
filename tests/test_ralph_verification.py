import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from harness.planning import (
    _parse_tasks,
    _render_plan,
    create_plan,
    ensure_status_for_plan,
    load_plan_for_injection,
    update_task_status,
)
from harness.progress import (
    format_status_for_injection,
    initialize_status,
    load_status,
    reconcile_status,
    set_task_status,
)
from harness.tools.filesystem import delete as filesystem_delete
from harness.tools.filesystem import write as filesystem_write


class SeparationTests(unittest.TestCase):
    def test_rendered_plan_has_no_status_checkbox(self):
        plan = _render_plan("Test goal", [{
            "text": "Implement feature",
            "acceptance_criteria": ["Feature exists"],
            "verification_commands": ["true"],
        }])
        self.assertIn("#### Acceptance Criteria", plan)
        self.assertIn("#### Verification Commands", plan)
        self.assertNotIn("- [ ]", plan)
        self.assertNotIn("- [x]", plan)

    def test_task_contract_round_trip(self):
        plan = _render_plan("Test goal", [{
            "text": "Implement feature",
            "acceptance_criteria": ["Feature exists"],
            "verification_commands": ["true"],
        }])
        tasks = _parse_tasks(plan)
        self.assertEqual(tasks[0]["id"], "T01")
        self.assertEqual(tasks[0]["text"], "Implement feature")
        self.assertEqual(tasks[0]["acceptance_criteria"], ["Feature exists"])
        self.assertEqual(tasks[0]["verification_commands"], ["true"])

    def test_status_is_separate_from_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            with patch("harness.progress.WORKSPACE", workspace):
                state = initialize_status("Test goal", [{"text": "Implement feature"}])
                self.assertEqual(state["tasks"]["T01"]["status"], "pending")
                result = set_task_status("T01", "done", evidence="tests passed")
                self.assertIn("→ done", result)
                status = load_status()
                self.assertEqual(status["tasks"]["T01"]["status"], "done")
                set_task_status("T01", "in_progress")
                self.assertEqual(load_status()["tasks"]["T01"]["status"], "in_progress")
                self.assertTrue((workspace / ".ralph" / "status.json").exists())

    def test_status_context_serializes_progress_and_evidence(self):
        state = {
            "goal": "Test goal",
            "task_description": "Implement feature",
            "acceptance_criteria": ["Feature exists"],
            "objective_verdicts": {
                "status": "PASS",
                "mutable_status": "in_progress",
                "blocker": None,
                "evidence": ["implementation started"],
                "commands": [],
                "failures": [],
            },
            "recent_assistant_messages": {
                "status": "supplementary_claims_only",
                "summary": "Implementation started",
            },
        }
        rendered = format_status_for_injection(state)
        self.assertIn('"task_description": "Implement feature"', rendered)
        self.assertIn('"acceptance_criteria": [', rendered)
        self.assertIn('"mutable_status": "in_progress"', rendered)
        self.assertIn('"evidence": [', rendered)
        self.assertIn("implementation started", rendered)

    def test_create_plan_requires_per_task_criteria(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            with patch("harness.planning.WORKSPACE", workspace), patch("harness.progress.WORKSPACE", workspace):
                result = create_plan("Test goal", [{
                    "text": "Implement feature",
                    "acceptance_criteria": [],
                    "verification_commands": ["true"],
                }])
        self.assertIn("acceptance_criteria", result)

    def test_missing_status_is_created_from_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            plan = _render_plan("Test goal", [{
                "text": "Implement feature",
                "acceptance_criteria": ["Feature exists"],
                "verification_commands": ["true"],
            }])
            (workspace / "plan.md").write_text(plan)
            with patch("harness.planning.WORKSPACE", workspace), patch("harness.progress.WORKSPACE", workspace):
                state = ensure_status_for_plan()
            status_path = workspace / ".ralph" / "status.json"
            self.assertTrue(status_path.exists())
            self.assertEqual(state["tasks"]["T01"]["status"], "pending")

    def test_reconciliation_reads_full_plan_beyond_injection_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            tasks = [
                {
                    "id": f"T{index:02d}",
                    "text": f"Task {index} " + ("details " * 20),
                    "acceptance_criteria": ["Complete it"],
                    "verification_commands": [],
                }
                for index in range(1, 5)
            ]
            (workspace / "plan.md").write_text(_render_plan("Test goal", tasks))
            with patch("harness.planning.WORKSPACE", workspace), \
                    patch("harness.progress.WORKSPACE", workspace), \
                    patch("harness.planning.PLAN_INJECTION_MAX_CHARS", 100):
                injected_plan = load_plan_for_injection()
                state = ensure_status_for_plan()

            self.assertIn("[Truncated at 100 chars]", injected_plan)
            self.assertEqual(set(state["tasks"]), {"T01", "T02", "T03", "T04"})

    def test_reconciliation_removes_stale_tasks_and_preserves_existing(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            with patch("harness.progress.WORKSPACE", workspace):
                initialize_status("Test goal", [
                    {"id": "T01", "text": "Current task"},
                    {"id": "T02", "text": "Stale task"},
                ])
                set_task_status("T01", "done", evidence="current passed")
                set_task_status("T02", "blocked", blocker="dependency unavailable", evidence="keep this")
                state = reconcile_status("Test goal", [{"id": "T01", "text": "Current task"}])

            self.assertEqual(set(state["tasks"]), {"T01"})
            self.assertEqual(state["tasks"]["T01"]["status"], "done")
            self.assertIn("T02", state["retired_tasks"])
            self.assertEqual(state["retired_tasks"]["T02"]["status"], "blocked")
            self.assertEqual(state["retired_tasks"]["T02"]["evidence"], ["keep this"])
            self.assertTrue(state["reconciliation_warnings"])

    def test_reintroduced_task_restores_archived_state(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            with patch("harness.progress.WORKSPACE", workspace):
                initialize_status("Test goal", [
                    {"id": "T01", "text": "Current task"},
                    {"id": "T02", "text": "Return later"},
                ])
                set_task_status("T02", "done", evidence="historical evidence")
                reconcile_status("Test goal", [{"id": "T01", "text": "Current task"}])
                restored = reconcile_status("Test goal", [
                    {"id": "T01", "text": "Current task"},
                    {"id": "T02", "text": "Return later"},
                ])

            self.assertEqual(restored["tasks"]["T02"]["status"], "done")
            self.assertEqual(restored["tasks"]["T02"]["evidence"], ["historical evidence"])
            self.assertNotIn("T02", restored["retired_tasks"])
            self.assertEqual(restored.get("reconciliation_warnings", []), [])

    def test_reusing_task_id_for_different_description_is_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            with patch("harness.progress.WORKSPACE", workspace):
                initialize_status("Test goal", [{"id": "T01", "text": "Original task"}])
                set_task_status("T01", "done", evidence="original evidence")
                before = (workspace / ".ralph" / "status.json").read_bytes()
                result = reconcile_status("Test goal", [{"id": "T01", "text": "Different task"}])
                after = (workspace / ".ralph" / "status.json").read_bytes()

            self.assertIn("task ID conflict", result["status_file_error"])
            self.assertEqual(before, after)

    def test_status_update_requires_id_and_changes_only_selected_task(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            with patch("harness.progress.WORKSPACE", workspace):
                initialize_status("Test goal", [
                    {"id": "T01", "text": "First"},
                    {"id": "T02", "text": "Second"},
                ])
                before = load_status()
                result = set_task_status("T01", "blocked", blocker="none", evidence="first evidence")
                after = load_status()
                unknown_result = set_task_status("First", "done")

            self.assertIn("T01", result)
            self.assertEqual(after["tasks"]["T01"]["status"], "blocked")
            self.assertIsNone(after["tasks"]["T01"]["blocker"])
            self.assertEqual(after["tasks"]["T01"]["evidence"], ["first evidence"])
            self.assertEqual(after["tasks"]["T02"], before["tasks"]["T02"])
            self.assertIn("stable task ID", unknown_result)

    def test_status_tool_does_not_reconcile_or_remove_other_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            with patch("harness.progress.WORKSPACE", workspace):
                initialize_status("Test goal", [
                    {"id": "T01", "text": "First"},
                    {"id": "T02", "text": "Second"},
                ])
                set_task_status("T02", "in_progress", evidence="preserve me")
                result = update_task_status("T01", "done", evidence="first is done")
                state = load_status()

            self.assertIn("T01", result)
            self.assertEqual(set(state["tasks"]), {"T01", "T02"})
            self.assertEqual(state["tasks"]["T01"]["status"], "done")
            self.assertEqual(state["tasks"]["T02"]["status"], "in_progress")
            self.assertEqual(state["tasks"]["T02"]["evidence"], ["preserve me"])

    def test_verification_surfaces_plan_reconciliation_warning(self):
        from harness.verification import verify_tasks

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            original_plan = _render_plan("Test goal", [
                {
                    "id": "T01",
                    "text": "Keep this task",
                    "acceptance_criteria": ["Keep it"],
                    "verification_commands": [],
                },
                {
                    "id": "T02",
                    "text": "Archive this task",
                    "acceptance_criteria": ["Archive it"],
                    "verification_commands": [],
                },
            ])
            (workspace / "plan.md").write_text(original_plan)
            with patch("harness.planning.WORKSPACE", workspace), \
                    patch("harness.progress.WORKSPACE", workspace), \
                    patch("harness.verification.WORKSPACE", workspace):
                initialize_status("Test goal", _parse_tasks(original_plan))
                (workspace / "plan.md").write_text(_render_plan("Test goal", [_parse_tasks(original_plan)[0]]))
                result = verify_tasks()

        self.assertEqual(result.status, "NOT_DONE")
        self.assertIn("T02", result.reason)

    def test_filesystem_refuses_direct_status_write_and_delete_aliases(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            status_path = workspace / ".ralph" / "status.json"
            status_path.parent.mkdir()
            status_path.write_text('{"tasks":{"T01":{"status":"pending"}}}')
            protected_files = [
                (".ralph/../.ralph/status.json", "update_task_status"),
                (".ralph/status.json.lock", "internal harness lock file"),
                ("docs/../plan.md", "update_plan"),
                ("nested/../AGENTS.md", "remember"),
            ]
            with patch("harness.tools.filesystem.WORKSPACE", workspace):
                results = [
                    (
                        filesystem_write(path, "replacement"),
                        filesystem_delete(path),
                        expected_owner,
                    )
                    for path, expected_owner in protected_files
                ]

            for write_result, delete_result, expected_owner in results:
                self.assertIn(expected_owner, write_result)
                self.assertIn(expected_owner, delete_result)
            self.assertEqual(status_path.read_text(), '{"tasks":{"T01":{"status":"pending"}}}')

    def test_manual_acceptance_round_trips_separately_from_commands(self):
        plan = _render_plan("Test goal", [{
            "id": "T04",
            "text": "Use the feature in a browser",
            "acceptance_criteria": ["The page is protected"],
            "manual_acceptance": ["Visit /groups without a token and confirm redirect to /login"],
            "verification_commands": ["npm run e2e"],
        }])

        task = _parse_tasks(plan)[0]
        self.assertEqual(task["id"], "T04")
        self.assertEqual(task["manual_acceptance"], ["Visit /groups without a token and confirm redirect to /login"])
        self.assertEqual(task["verification_commands"], ["npm run e2e"])

    def test_parser_removes_markdown_backticks_from_commands(self):
        plan = """# Plan: Test

## Tasks

### T01. Build

#### Acceptance Criteria
- It builds

#### Verification Commands
- `npm run build`
"""
        self.assertEqual(_parse_tasks(plan)[0]["verification_commands"], ["npm run build"])

    def test_parser_classifies_descriptive_verification_text_as_not_executable(self):
        plan = """# Plan: Test

## Tasks

### T01. Check auth

#### Acceptance Criteria
- Auth works

#### Verification Commands
- Browser navigation to /groups without a token redirects to /login
"""
        command = _parse_tasks(plan)[0]["verification_commands"][0]
        self.assertTrue(command["not_executable"])
        self.assertIn("Manual Acceptance", command["reason"])

    def test_reconcile_migrates_legacy_task_name_key_to_id(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            state_path = workspace / ".ralph" / "status.json"
            state_path.parent.mkdir()
            state_path.write_text(
                '{"goal":"Test goal","tasks":{"Implement feature":{"status":"done","evidence":["passed"]}}}'
            )
            with patch("harness.progress.WORKSPACE", workspace):
                state = initialize_status("Test goal", [{"id": "T01", "text": "Implement feature"}])
            self.assertEqual(state["tasks"]["T01"]["status"], "done")
            self.assertEqual(state["tasks"]["T01"]["task"], "Implement feature")

    def test_verifier_marks_failed_command_in_plan_and_does_not_rerun_it(self):
        from harness.ralph import is_goal_met
        from harness.verification import verify_tasks

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            plan = _render_plan("Test goal", [{
                "id": "T01",
                "text": "Run a failing check",
                "acceptance_criteria": ["The check passes"],
                "verification_commands": ["if then"],
            }])
            (workspace / "plan.md").write_text(plan)
            with patch("harness.planning.WORKSPACE", workspace), \
                    patch("harness.progress.WORKSPACE", workspace), \
                    patch("harness.verification.WORKSPACE", workspace), \
                    patch("harness.ralph.TYPE_SAFE_API_KEY", ""):
                initialize_status("Test goal", [{"id": "T01", "text": "Run a failing check"}])
                set_task_status("T01", "done")
                first, _ = is_goal_met("Test goal", [])
                marked_plan = (workspace / "plan.md").read_text()
                with patch("harness.verification.subprocess.run") as run:
                    second, _ = is_goal_met("Test goal", [])
                    run.assert_not_called()

        self.assertFalse(first)
        self.assertIn("[NOT EXECUTABLE] if then", marked_plan)
        self.assertFalse(second)

    def test_executable_check_failure_stays_retryable(self):
        from harness.ralph import is_goal_met

        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            plan = _render_plan("Test goal", [{
                "id": "T01",
                "text": "Run a failing assertion",
                "acceptance_criteria": ["The assertion passes"],
                "verification_commands": ["false"],
            }])
            (workspace / "plan.md").write_text(plan)
            with patch("harness.planning.WORKSPACE", workspace), \
                    patch("harness.progress.WORKSPACE", workspace), \
                    patch("harness.verification.WORKSPACE", workspace), \
                    patch("harness.ralph.TYPE_SAFE_API_KEY", ""):
                initialize_status("Test goal", [{"id": "T01", "text": "Run a failing assertion"}])
                set_task_status("T01", "done")
                result, _ = is_goal_met("Test goal", [])
                current_plan = (workspace / "plan.md").read_text()

        self.assertFalse(result)
        self.assertNotIn("[NOT EXECUTABLE]", current_plan)
        self.assertIn("[shell] false", current_plan)


class PerTaskJevTests(unittest.TestCase):
    def _objective(self):
        from harness.verification import VerificationSummary

        return VerificationSummary("PASS", "all passed", [
            {
                "task": "Task A",
                "task_description": "Task A",
                "status": "PASS",
                "reason": "task status and verification passed",
                "acceptance_criteria": ["A exists"],
                "objective_verdicts": {
                    "status": "PASS",
                    "reason": "task status and verification passed",
                    "mutable_status": "done",
                    "commands": [{"command": "true", "exit_code": 0}],
                    "failures": [],
                    "evidence": ["tests passed"],
                },
            },
            {
                "task": "Task B",
                "task_description": "Task B",
                "status": "PASS",
                "reason": "task status and verification passed",
                "acceptance_criteria": ["B exists"],
                "objective_verdicts": {
                    "status": "PASS",
                    "reason": "task status and verification passed",
                    "mutable_status": "done",
                    "commands": [{"command": "true", "exit_code": 0}],
                    "failures": [],
                    "evidence": ["build passed"],
                },
            },
        ])

    def test_semantic_check_invokes_jev_once_per_task(self):
        from harness.ralph import _typesafe_semantic_check

        responses = []
        for _ in range(2):
            response = Mock()
            response.raise_for_status.return_value = None
            response.json.return_value = {"answers": {"task_met": {"noul": 0.95}}}
            responses.append(response)

        with patch("harness.ralph.TYPE_SAFE_API_KEY", "test-key"), patch(
            "harness.ralph.requests.post", side_effect=responses
        ) as post:
            is_done, reason = _typesafe_semantic_check(
                "Ship the feature", [{"role": "assistant", "content": "Done"}], self._objective()
            )

        self.assertTrue(is_done)
        self.assertEqual(post.call_count, 2)
        self.assertIn("all 2 task", reason)

        payloads = [call.kwargs["json"] for call in post.call_args_list]
        for payload, task_name in zip(payloads, ("Task A", "Task B")):
            state = payload["state"]
            self.assertEqual(state["goal"], "Ship the feature")
            self.assertEqual(state["task_description"], task_name)
            self.assertIn("acceptance_criteria", state)
            self.assertIn("objective_verdicts", state)
            self.assertIn("evidence", state["objective_verdicts"])
            self.assertEqual(state["recent_assistant_messages"]["status"], "supplementary_claims_only")
            self.assertNotIn(
                "Task B" if task_name == "Task A" else "Task A",
                repr(state["acceptance_criteria"]),
            )

    def test_failed_task_prevents_semantic_done_without_extra_jev(self):
        from harness.ralph import _typesafe_semantic_check

        objective = self._objective()
        objective.task_results[1]["status"] = "NOT_DONE"
        objective.task_results[1]["objective_verdicts"] = {
            "status": "NOT_DONE",
            "reason": "status is pending",
            "mutable_status": "pending",
            "evidence": [],
        }

        with patch("harness.ralph.TYPE_SAFE_API_KEY", "test-key"), patch(
            "harness.ralph.requests.post"
        ) as post:
            is_done, reason = _typesafe_semantic_check(
                "Ship the feature", [], objective
            )

        self.assertFalse(is_done)
        self.assertIn("Task B", reason)
        self.assertIn("objective NOT_DONE", reason)
        self.assertEqual(post.call_count, 1)

    def test_payload_contains_only_one_tasks_contract(self):
        from harness.ralph import _typesafe_task_check

        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"answers": {"task_met": {"noul": 0.9}}}
        task = self._objective().task_results[0]

        with patch("harness.ralph.TYPE_SAFE_API_KEY", "test-key"), patch(
            "harness.ralph.requests.post", return_value=response
        ) as post:
            is_done, _ = _typesafe_task_check("Goal", task, [])

        self.assertTrue(is_done)
        payload = post.call_args.kwargs["json"]
        state = payload["state"]
        self.assertEqual(state["task_description"], "Task A")
        self.assertEqual(state["acceptance_criteria"], ["A exists"])
        self.assertEqual(payload["questions"]["task_met"]["type"], "noul")


if __name__ == "__main__":
    unittest.main()
