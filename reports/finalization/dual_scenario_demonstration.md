# Dual-Scenario Academic Demonstration

## Purpose and research boundary

The **Demonstration Lab** gives a side-by-side view of two different behaviors in the existing offline application:

1. An actual run of the saved Phase 4 proposed policy, which is free to choose its learned action.
2. A separately labeled, test-only intervention demonstration that is triggered only after the real first-step verifier reports failure.

The second workflow is a mechanism demonstration, not a learned-policy decision and not evidence that the learned policy can intervene effectively. Both use local deterministic Planner, Coder, Verifier, and task-oracle code. No Gemini/provider request is involved. This page does not run or modify the Phase 9.8 pilot.

## Scenario A — actual learned-policy CONTINUE

- Task: `task_01` — “Compute 19 + 23 and return the integer result.”
- Seed: `42`.
- Policy: the actual saved Phase 4 `proposed` policy, loaded through the existing offline runner.
- Decision-time feature values are shown from the run record. The actual classifier helpful-intervention probability was `0.5`; expected continue and intervene costs were both `1.5`; the existing strict-lower-cost rule selected `continue` on the tie.
- The actual Coder output was `answer = 40`. The actual Verifier reported expected `42`, actual `40`, `passed=false`; the final task oracle reported `FAIL`. Applied intervention count: `0`.

These values were observed in the completed local run and are rendered from its records; the UI does not hardcode the action or outcome.

## Scenario B — test-only intervention and replan

- Task: `task_01`, seed `42`, using the deterministic fault fixture already defined by the offline application.
- The real Planner creates the canonical instruction. The existing seeded fixture supplies the misleading first instruction; the real Coder executes it and the real Verifier records `expected=42`, `actual=40`, `passed=false`.
- Only after that actual verifier failure, a separate demonstration-only trigger submits this corrective guidance to the existing `Planner.replan()` method:

  > Ignore any corrupted instruction for this step. Follow this canonical Planner instruction: Compute 19 + 23; store the result in a variable named answer.

- The actual replanned instruction is passed to the real Coder together with the accumulated prior code. `code_before` is `answer = 40\n`; the new code is `answer = 40\nanswer = 42\n`.
- The actual final Verifier reports `expected=42`, `actual=42`, `passed=true`; the run summary/oracle reports `PASS`.

The demonstration checks these invariants in code before presenting success: first-step verifier failure precedes the trigger; the intervention's `code_before` equals the prior code; the new output preserves the exact prior-code prefix; the first event remains in the event list; the intervention lifecycle entry precedes replan completion; and the final verifier record, final code, and oracle summary agree. If replanning fails, the prior failure remains recorded and the result does not claim that an intervention was applied.

This test-only trigger is based on an observed verifier failure and is not passed to or used by the learned policy. It demonstrates the application mechanism only; it does not establish that the learned policy selected, caused, or would benefit from this intervention.

## Dashboard use

From PowerShell in the project directory, launch the optional dashboard:

```powershell
cd "D:\Capstone Project"
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.headless=true --server.address=127.0.0.1 --server.port=8765 --browser.gatherUsageStats=false
```

Open `http://127.0.0.1:8765`, choose **Demonstration Lab**, then click either **Run learned-policy scenario** or **Run test-only intervention**. Each result is stored separately in Streamlit session state, so navigating away and back does not execute it again. Clicking a Run button again intentionally starts another run. The learned-policy trace is written to a unique OS temporary path; the test-only trace is held in session memory. Neither path overwrites research results.

### Recommended seven-minute presentation

1. **0:00–0:45 — Frame the distinction.** Explain that both cases use offline deterministic components, but only Scenario A uses the saved learned policy. Scenario B is explicitly test-only.
2. **0:45–2:20 — Run Scenario A.** Click **Run learned-policy scenario**. Show the task and Planner instruction, the four actual features, the classifier's 0.5 helpfulness estimate, the tied 1.5/1.5 costs, and the resulting CONTINUE decision. Then show code `answer = 40`, verifier FAIL, and oracle FAIL.
3. **2:20–2:45 — State the limitation.** The learned policy does not intervene in this scenario; do not describe the next card as its action.
4. **2:45–5:40 — Run Scenario B.** Click **Run test-only intervention**. Show the genuine first verifier failure, the DEMONSTRATION-ONLY label, corrective guidance, actual replan, and Coder's accumulated output. Expand the event records and integrity checks to show the original code and event remain.
5. **5:40–6:20 — Verify the result.** Show the real final verifier and oracle PASS, and distinguish this actual executed repair demonstration from Phase 9.8 counterfactual outcomes.
6. **6:20–7:00 — Close with scope.** Explain that the arithmetic fixture is small and synthetic. The successful repair demonstrates the mechanism, not realistic critic quality or learned-policy superiority.

## Verification performed

The focused command was:

```powershell
.\.venv\Scripts\python.exe -B -m unittest tests.test_demo_scenarios tests.test_dashboard -v
```

Result: **20 tests passed**. Streamlit AppTest navigated into Demonstration Lab, executed both buttons through the UI, observed the saved policy continue and fail, observed the separate test-only workflow pass after preserving history, navigated away and back, and confirmed the stored run IDs remained unchanged (no navigation-triggered duplicate execution). AppTest emitted non-fatal Streamlit context/deprecation warnings for the current test environment.

The focused tests also cover direct deterministic replay, use of the actual Planner/Coder/Verifier, no learned-policy invocation by the test-only mode, lifecycle ordering, preserved code/event history, and graceful replan failure. No Phase 9.8 run or result was generated, no model was trained, and no provider/API request was made.

## Limitations

- The task is a tiny arithmetic fixture with deterministic code generation and verification; it does not represent a general multi-agent LLM workload.
- Scenario B's intervention trigger observes a verifier failure. It is deliberately not a learned-policy trigger.
- Scenario A reflects the current saved model and fixed feature behavior only for this task/seed. It is not a claim of general policy performance.
- Local AppTest validated rendered Streamlit elements and interactions. It does not establish cross-browser, responsive viewport, or live-provider behavior.
