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
bootstrap (which loads plan.md and AGENTS.md), and injects a synthetic
'continue' user message. The persistent state survives; the polluted
context does not.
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
from harness.planning import has_open_items, load_plan_for_injection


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


def _typesafe_semantic_check(goal: str, messages: list) -> tuple[bool, str]:
    """Ask TypeSafe System One whether the goal has been met.

    Uses a noul (yes/no probability) question. Returns (is_done, reason).
    Ambiguous probabilities in [TYPE_SAFE_AMBIGUOUS_LO, TYPE_SAFE_AMBIGUOUS_HI]
    are logged to TYPE_SAFE_AMBIGUOUS_LOG_PATH and defaulted to NOT_DONE.
    """
    if not TYPE_SAFE_API_KEY:
        raise RuntimeError(
            "TYPE_SAFE_API_KEY is not set. Configure it in .env to use Ralph."
        )

    plan = load_plan_for_injection() or "(no plan)"
    recent_summary = _summarize_recent(messages)

    state = {
        "goal": goal,
        "plan": plan,
        "recent_assistant_messages": recent_summary,
    }

    payload = {
        "model": TYPE_SAFE_MODEL,
        "state": state,
        "questions": {
            "goal_met": {
                "type": "noul",
                "instructions": (
                    "Has the agent fully completed the user's stated goal? "
                    "Answer yes only if the goal is completely satisfied with "
                    "no meaningful work remaining. Answer no if the work is "
                    "partial, incomplete, unverified, or if open plan items remain."
                ),
            }
        },
    }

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

    noul = data["answers"]["goal_met"]["noul"]

    if noul > TYPE_SAFE_AMBIGUOUS_HI:
        return True, f"typesafe noul={noul:.2f}: goal met"
    if noul < TYPE_SAFE_AMBIGUOUS_LO:
        return False, f"typesafe noul={noul:.2f}: goal not met"

    # Ambiguous band — log for human evaluation, default to NOT_DONE.
    _log_ambiguous_decision(goal, noul, recent_summary, plan)
    return False, f"typesafe ambiguous noul={noul:.2f}: defaulted to NOT_DONE"


def _log_ambiguous_decision(
    goal: str, noul: float, recent_summary: str, plan: str
) -> None:
    """Append an ambiguous decision to the CSV log for human evaluation."""
    log_path = TYPE_SAFE_AMBIGUOUS_LOG_PATH
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    entry = [
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "NOT_DONE",
        f"{noul:.4f}",
        goal,
        plan,
        recent_summary,
    ]
    write_header = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                ["ts", "decision", "noul", "goal", "plan", "last_3_assistant_messages"]
            )
        writer.writerow(entry)


def is_goal_met(goal: str, messages: list) -> tuple[bool, str]:
    """Two-stage evaluation: plan-check first, TypeSafe semantic check second.

    Returns (is_done, reason). Reason is for logging/debugging.
    """
    # Stage 1: cheap check. If plan.md has open items, we're definitely
    # not done — no need for the model call.
    if has_open_items():
        return False, "plan.md has open items"

    # Stage 2: expensive check. Plan claims completion; verify semantically
    # via TypeSafe System One. No fallback — errors propagate.
    return _typesafe_semantic_check(goal, messages)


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