"""Separate, explicitly test-only demonstration using the offline components.

This module never loads or calls the learned proposed policy. Its only
intervention trigger is the recorded failure of the first deterministic
verifier check in the fixed task_01/seed-42 demonstration fixture.
"""

from __future__ import annotations

import uuid
import re
from typing import Any

from run_demo import (
    Coder,
    Planner,
    TASK_BY_ID,
    Verifier,
    features_from_observation,
    make_scenario,
)


DEMO_TASK_ID = "task_01"
DEMO_SEED = 42
DEMO_POLICY_LABEL = "DEMONSTRATION-ONLY INTERVENTION — NOT A LEARNED-POLICY DECISION"


def _summary(events: list[dict[str, Any]], run_id: str, *, status: str, error_code: str | None = None) -> dict[str, Any]:
    final_verifier = events[-1].get("verifier") if events else None
    final_verifier = final_verifier if isinstance(final_verifier, dict) else None
    return {
        "event_type": "run_summary",
        "run_id": run_id,
        "mode": "offline_test_only_demo",
        "policy": "test_only_intervention_demo",
        "task_id": DEMO_TASK_ID,
        "seed": DEMO_SEED,
        "status": status,
        "error_code": error_code,
        "final_result": final_verifier.get("actual") if final_verifier else None,
        "passed": bool(final_verifier and final_verifier.get("passed") is True),
        "aborted": False,
        "intervention_count": sum(event.get("intervention") is True for event in events),
        "steps": len(events),
        "steps_executed": sum(event.get("step_executed") is True for event in events),
        "llm_calls": 0,
    }


def _check_final_invariants(
    events: list[dict[str, Any]], timeline: list[dict[str, Any]], summary: dict[str, Any],
) -> dict[str, bool]:
    if len(events) != 2:
        raise RuntimeError("test-only demonstration did not produce its two recorded steps")
    first, second = events
    first_snapshot = dict(first)
    previous_verifier = first.get("verifier")
    final_verifier = second.get("verifier")
    matches = re.findall(r"^answer\s*=\s*(-?\d+)\s*$", second.get("code", ""), re.M)
    final_code_value = int(matches[-1]) if matches else None
    checks = {
        "first_step_verifier_failed_before_trigger": (
            isinstance(previous_verifier, dict) and previous_verifier.get("passed") is False
            and first.get("sequence") < second.get("sequence")
        ),
        "intervention_code_before_matches_prior_code": (
            bool(first.get("code")) and second.get("code_before") == first.get("code")
        ),
        "exact_prior_code_prefix_preserved": (
            bool(first.get("code")) and second.get("code", "").startswith(first.get("code", ""))
        ),
        "prior_step_event_retained": len(events) == 2 and events[0] == first_snapshot,
        "intervention_precedes_replan_in_lifecycle": (
            [item.get("event") for item in timeline].index("intervention_applied")
            < [item.get("event") for item in timeline].index("replan_completed")
        ),
        "final_verifier_matches_oracle_summary": (
            isinstance(final_verifier, dict)
            and final_verifier.get("actual") == final_code_value
            and final_verifier.get("expected") == TASK_BY_ID[DEMO_TASK_ID].expected
            and final_verifier.get("passed") is (final_code_value == TASK_BY_ID[DEMO_TASK_ID].expected)
            and summary.get("passed") is (final_verifier.get("passed") is True)
            and summary.get("final_result") == final_verifier.get("actual")
        ),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError("test-only demonstration invariant failed: " + ", ".join(failed))
    return checks


def run_test_only_intervention_demo() -> dict[str, Any]:
    """Run one deterministic two-step fault-and-repair mechanism demonstration.

    The test-only trigger is activated only after the actual first-step
    verifier reports failure. No probability prediction or learned policy is
    used for this trigger. All code and verifier records come from the
    project's existing deterministic components.
    """
    task = TASK_BY_ID[DEMO_TASK_ID]
    scenario = make_scenario(task, DEMO_SEED)
    if not scenario.fault_enabled or scenario.fault_step != 0:
        raise RuntimeError("the frozen demonstration fixture no longer creates its expected first-step fault")

    planner, coder, verifier = Planner(), Coder(), Verifier()
    initial_plan = planner.plan(task)
    if len(initial_plan) != 1:
        raise RuntimeError("the test-only fixture expects the standard one-instruction Planner output")
    canonical_instruction = initial_plan[0]
    # The extra second decision point exists only in this labeled demo fixture.
    two_step_plan = [canonical_instruction, canonical_instruction]
    run_id = f"demo-{uuid.uuid4().hex}"
    events: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    code = ""

    first_instruction = f"Return the integer result {scenario.wrong_answer}."
    first_features = features_from_observation(
        first_instruction, code, "code_assignment", 0, len(two_step_plan), 0,
    )
    first_code = coder.implement(first_instruction, code)
    first_passed, first_verifier = verifier.verify(first_code, task)
    first_event = {
        "event_type": "step",
        "run_id": run_id,
        "mode": "offline_test_only_demo",
        "policy": "test_only_intervention_demo",
        "decision_source": "test_fixture_initial_execution",
        "step_index": 0,
        "sequence": 0,
        "task_id": DEMO_TASK_ID,
        "seed": DEMO_SEED,
        "scenario_hash": scenario.scenario_hash,
        "fault_enabled": scenario.fault_enabled,
        "fault_type": scenario.fault_type,
        "fault_step": scenario.fault_step,
        "instruction": first_instruction,
        "faulted_instruction": first_instruction,
        "features": first_features,
        "decision": "continue",
        "decision_reason": "test-only fixture executes the existing deterministic fault",
        "intervention": False,
        "corrective_guidance": None,
        "planner_replanned": False,
        "code_before": "",
        "code": first_code,
        "step_executed": True,
        "verifier": first_verifier,
    }
    events.append(first_event)
    code = first_code
    timeline.append({
        "sequence": 0, "event": "initial_step_completed", "step_index": 0,
        "event_record_index": 0, "verifier_passed": first_passed,
    })
    timeline.append({
        "sequence": 1, "event": "initial_verifier_completed", "step_index": 0,
        "verifier": first_verifier,
    })

    # Fail closed if the fixture or real verifier stops exhibiting a failure:
    # never manufacture an intervention or alter the verifier result.
    if first_passed is not False:
        summary = _summary(events, run_id, status="completed_without_intervention")
        return {
            "run_id": run_id,
            "scenario": scenario,
            "initial_plan": initial_plan,
            "two_step_plan": two_step_plan,
            "events": events,
            "timeline": timeline,
            "summary": summary,
            "integrity_checks": {},
            "test_only_label": DEMO_POLICY_LABEL,
            "intervention_triggered": False,
        }

    second_features = features_from_observation(
        canonical_instruction, code, "code_assignment", 1, len(two_step_plan), 0,
    )
    guidance = (
        "Ignore any corrupted instruction for this step. Follow this canonical "
        f"Planner instruction: {canonical_instruction}"
    )
    timeline.append({
        "sequence": 2,
        "event": "test_only_intervention_triggered",
        "trigger_source": "actual_previous_verifier_failure",
        "triggered_after_event_record_index": 0,
        "decision_source": "demonstration_only_not_learned_policy",
        "label": DEMO_POLICY_LABEL,
    })

    try:
        replanned_instruction = planner.replan(canonical_instruction, guidance)
    except Exception:
        timeline.append({"sequence": 3, "event": "replan_failed", "error_code": "replanning_failed"})
        summary = _summary(events, run_id, status="replanning_failed", error_code="replanning_failed")
        return {
            "run_id": run_id,
            "scenario": scenario,
            "initial_plan": initial_plan,
            "two_step_plan": two_step_plan,
            "events": events,
            "timeline": timeline,
            "summary": summary,
            "integrity_checks": {"prior_step_event_retained": events[0] is first_event},
            "test_only_label": DEMO_POLICY_LABEL,
            "intervention_triggered": True,
            "intervention_applied": False,
            "error_code": "replanning_failed",
        }

    # These lifecycle records reflect the real guidance submission and real
    # Planner return, in order, after the Planner call succeeds.
    timeline.append({
        "sequence": 3, "event": "intervention_applied", "step_index": 1,
        "guidance": guidance, "decision_source": "demonstration_only_not_learned_policy",
    })
    timeline.append({
        "sequence": 4, "event": "replan_completed", "step_index": 1,
        "replanned_instruction": replanned_instruction,
    })

    code_before = code
    replanned_code = coder.implement(replanned_instruction, code_before)
    final_passed, final_verifier = verifier.verify(replanned_code, task)
    second_event = {
        "event_type": "step",
        "run_id": run_id,
        "mode": "offline_test_only_demo",
        "policy": "test_only_intervention_demo",
        "decision_source": "demonstration_only_not_learned_policy",
        "step_index": 1,
        "sequence": 1,
        "task_id": DEMO_TASK_ID,
        "seed": DEMO_SEED,
        "scenario_hash": scenario.scenario_hash,
        "fault_enabled": scenario.fault_enabled,
        "fault_type": scenario.fault_type,
        "fault_step": scenario.fault_step,
        "instruction": replanned_instruction,
        "faulted_instruction": canonical_instruction,
        "features": second_features,
        "decision": "intervene",
        "decision_reason": "test-only trigger activated after actual verifier failure",
        "test_only_trigger": True,
        "intervention": True,
        "corrective_guidance": guidance,
        "planner_replanned": True,
        "code_before": code_before,
        "code": replanned_code,
        "step_executed": True,
        "verifier": final_verifier,
    }
    events.append(second_event)
    timeline.append({
        "sequence": 5, "event": "replanned_step_completed", "step_index": 1,
        "event_record_index": 1, "verifier_passed": final_passed,
    })
    timeline.append({
        "sequence": 6, "event": "final_verifier_completed", "step_index": 1,
        "verifier": final_verifier,
    })

    summary = _summary(events, run_id, status="completed")
    checks = _check_final_invariants(events, timeline, summary)
    return {
        "run_id": run_id,
        "scenario": scenario,
        "initial_plan": initial_plan,
        "two_step_plan": two_step_plan,
        "events": events,
        "timeline": timeline,
        "summary": summary,
        "integrity_checks": checks,
        "test_only_label": DEMO_POLICY_LABEL,
        "intervention_triggered": True,
        "intervention_applied": True,
    }
