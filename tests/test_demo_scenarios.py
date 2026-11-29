import unittest
from unittest.mock import patch

from dashboard.demo_scenarios import (
    DEMO_POLICY_LABEL,
    DEMO_SEED,
    DEMO_TASK_ID,
    run_test_only_intervention_demo,
)
from run_demo import Coder, Planner, TASK_BY_ID, Verifier, make_scenario


class TestOnlyInterventionDemoTests(unittest.TestCase):
    def test_deterministic_fault_triggers_actual_replan_and_preserves_history(self):
        first_planner = Planner().plan(TASK_BY_ID[DEMO_TASK_ID])
        scenario_a = make_scenario(TASK_BY_ID[DEMO_TASK_ID], DEMO_SEED)
        result = run_test_only_intervention_demo()
        replay = run_test_only_intervention_demo()

        self.assertEqual(first_planner, result["initial_plan"])
        self.assertTrue(scenario_a.fault_enabled)
        self.assertTrue(result["intervention_applied"])
        self.assertEqual(result["summary"]["intervention_count"], 1)
        self.assertEqual(result["summary"]["steps_executed"], 2)
        self.assertFalse(result["events"][0]["verifier"]["passed"])
        self.assertEqual(result["events"][0]["code"], result["events"][1]["code_before"])
        self.assertTrue(result["events"][1]["code"].startswith(result["events"][0]["code"]))
        self.assertEqual(len(result["events"]), 2)
        self.assertLess(
            next(i for i, item in enumerate(result["timeline"]) if item["event"] == "intervention_applied"),
            next(i for i, item in enumerate(result["timeline"]) if item["event"] == "replan_completed"),
        )
        self.assertEqual(result["events"][1]["verifier"]["passed"], result["summary"]["passed"])
        self.assertEqual(result["summary"]["passed"], result["events"][-1]["verifier"]["actual"] == TASK_BY_ID[DEMO_TASK_ID].expected)
        self.assertTrue(all(result["integrity_checks"].values()))
        self.assertEqual(
            [event["code"] for event in result["events"]],
            [event["code"] for event in replay["events"]],
        )
        self.assertEqual(result["test_only_label"], DEMO_POLICY_LABEL)

    def test_uses_real_planner_coder_and_verifier_and_never_calls_learned_policy(self):
        real_replan = Planner.replan
        real_implement = Coder.implement
        real_verify = Verifier.verify
        with (
            patch("dashboard.demo_scenarios.Planner.replan", autospec=True, side_effect=real_replan) as replan,
            patch("dashboard.demo_scenarios.Coder.implement", autospec=True, side_effect=real_implement) as implement,
            patch("dashboard.demo_scenarios.Verifier.verify", autospec=True, side_effect=real_verify) as verify,
            patch("policy.proposed.ProposedPolicy.decide", side_effect=AssertionError("learned policy called")) as decide,
        ):
            result = run_test_only_intervention_demo()

        self.assertEqual(replan.call_count, 1)
        self.assertEqual(implement.call_count, 2)
        self.assertEqual(verify.call_count, 2)
        self.assertEqual(implement.call_args_list[1].args[2], result["events"][0]["code"])
        self.assertEqual(decide.call_count, 0)
        self.assertTrue(result["summary"]["passed"])

    def test_failed_replanning_keeps_first_failure_and_does_not_claim_applied_repair(self):
        with patch("dashboard.demo_scenarios.Planner.replan", side_effect=RuntimeError("offline fixture failure")):
            result = run_test_only_intervention_demo()
        self.assertEqual(result["summary"]["status"], "replanning_failed")
        self.assertFalse(result["intervention_applied"])
        self.assertEqual(len(result["events"]), 1)
        self.assertFalse(result["events"][0]["verifier"]["passed"])
        self.assertTrue(result["integrity_checks"]["prior_step_event_retained"])


if __name__ == "__main__":
    unittest.main()
