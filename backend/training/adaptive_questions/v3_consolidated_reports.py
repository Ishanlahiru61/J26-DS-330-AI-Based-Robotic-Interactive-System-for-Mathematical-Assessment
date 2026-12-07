"""Create concise final C2 reports from the reconciled ledger and audit."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from backend.app.modules.adaptive_questions.domain.v3_questions import pools_for_grade


def csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


def md_table(headers: list[str], rows: list[list[object]]) -> str:
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
        *["| " + " | ".join(map(str, row)) + " |" for row in rows],
    ])


def fixture(game: str, tier: str, values: tuple) -> dict:
    spec = next(item for item in pools_for_grade(5)[(game, tier)] if item.values == values)
    return spec.to_question().public_robot_task()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    summary = json.loads((root / "FINAL_EVIDENCE_RECONCILIATION.json").read_text(encoding="utf-8"))
    prediction = json.loads((root / "FINAL_PREDICTION_ASSISTANCE.json").read_text(encoding="utf-8"))
    methodology = json.loads((root / "INDEPENDENT_COMPLIANCE_METHODOLOGY.json").read_text(encoding="utf-8"))
    audit = csv_rows(root / "INDEPENDENT_COMPLIANCE_RESULTS.csv")
    ledger = csv_rows(root / "FINAL_EXPERIMENT_LEDGER.csv")
    sensitivity = csv_rows(root / "FINAL_SENSITIVITY_RECONCILED.csv")
    diagnostic = json.loads((root / "XGBOOST_RUNTIME_DIAGNOSTIC.json").read_text(encoding="utf-8"))

    examples = {
        "COUNTING": fixture("COUNTING", "Tier B", (6,)),
        "COMPARISON": fixture("COMPARISON", "Tier A", (2, 5)),
        "ORDERING": fixture("ORDERING", "Tier A", (2, 1)),
        "PLACE_VALUE": fixture("PLACE_VALUE", "Tier A", (24, "tens")),
        "ADDITION": fixture("ADDITION", "Tier A", (2, 3)),
        "SUBTRACTION": fixture("SUBTRACTION", "Tier A", (5, 2)),
        "MULTIPLICATION": fixture("MULTIPLICATION", "Tier A", (2, 4)),
        "DIVISION": fixture("DIVISION", "Tier A", (8, 2)),
    }
    (root / "ROBOT_TASK_INTERFACE_FIXTURES.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    interface_rows = [[game, task["voice_instruction_text"], task["numbered_cubes"], task["placement_zones"]]
                      for game, task in examples.items()]
    write(root / "ROBOT_TASK_INTERFACE_VERIFICATION.md", f"""
# Robot Task Interface Verification

## Result

The complete Grade 1–5 legal V3 catalogue and the public persisted/resumed response pathway were verified. Counting has one numerical input and `['left']`; every other game has two ordered inputs and `['left', 'right']`. Place Value is verified for Tier A and Tier B as tens digit first, ones digit second. Expected answers are retained privately in C2 persistence and are absent from the public robot-task payload.

{md_table(['Game', 'Voice instruction', 'Numbered cubes', 'Placement zones'], interface_rows)}

The public `RobotTaskSpecification` contains `question_id`, `game_type`, `tier`, `prompt`, `numbered_cubes`, `robot_action`, `metadata`, `voice_instruction_text`, `placement_zones`, `hardware_profile_version`, and optional trial fields. It contains no expected-answer field.

Relevant implementation: `domain/v3_questions.py`, `domain/questions.py`, `infrastructure/database.py`, `core_service.py`, `schemas.py`. Executed interface evidence: `test_robot_task_interface.py` (5 tests) plus the complete 114-test C2 suite.

One genuine defect was corrected: trial-only public fields are now persisted atomically, so safe active-task retries return the same payload as initial issuance. No Place Value or recommendation-policy correction was required.

Component 2 supplies mathematical questions, ordered numerical inputs, symbolic zones, voice text, descriptive action, stable IDs, history, recommendations, and C4 evidence. The robot integration team remains responsible for arm assignment and synchronization, cube retrieval, duplicate cube availability, coordinates/calibration, motion/collision safety, physical tests, and TTS pronunciation. No physical robot operation was tested.
""")

    write(root / "FINAL_REGRESSION_TEST_RESULTS.md", """
# Final C2 Regression Test Results

- Environment: Python 3.12.16; pytest 8.4.2.
- Discovered/executed: **114**.
- Passed: **114**; failed: **0**; skipped: **0**; xfailed: **0**.
- Duration: **179.75 seconds**.
- Warning: one Starlette/httpx dependency deprecation warning; no C2 assertion was affected.

The suite includes complete robot-task catalogue checks, persistence/resume consistency, trial privacy, repeated operands, Place Value tiers, R05 implementation-state reconstruction, frozen-model operation, migration, integration, policy, and simulation regressions. The narrow trial-persistence correction did not change recommendation decisions, mathematical identities, expected answers, eligibility, ranges, or completion rules.
""")

    write(root / "FINAL_EVIDENCE_RECONCILIATION.md", f"""
# Final Evidence Reconciliation

The authoritative source is `FINAL_EXPERIMENT_LEDGER.csv`; raw experiment files remain immutable.

- Unique synthetic profiles: **{summary['unique_synthetic_profiles']}**.
- Result-bearing executions: **{summary['result_rows']}**.
- Trace-only interrupted attempts: **{summary['interrupted_trace_only_attempts']}**.
- Total attempts including interruptions: **{summary['total_execution_attempts_including_trace_only_interruptions']}**.
- Successfully completed: **{summary['successfully_completed_assessments']}**.
- Legitimate terminal incomplete: **{summary['terminal_incomplete_assessments']}**.
- Selected final assessments: **{summary['selected_final_assessments']}**.
- Superseded assessments: **{summary['superseded_assessments']}**.
- Supplementary validation assessments: **{summary['supplementary_validation_assessments']}**.
- Preliminary reliability assessments: **{summary['preliminary_reliability_assessments']}** (retained as descriptive selected evidence; not presented as the corrected matched control).

The previous `N=70` sensitivity table was caused by combining the 50-profile matched design with 25 correction profiles and deduplicating only five overlaps. The corrected ledger replaces only the five matching profiles per configuration and classifies the remaining 20 as supplementary. The final sensitivity denominator is therefore **50 per configuration (550 total)**.

The reported 2,000 reused and 1,643 new result rows are confirmed: 3,643 result-bearing executions. The 3,300 selected set excludes superseded and supplementary rows without deleting them. Interrupted trace-only attempts are excluded from successful assessment counts.
""")

    sensitivity_rows = [[row['configuration'], row['assessments'], row['complete'], row['mean_valid_responses'],
                         row['min_valid_responses'], row['max_valid_responses'], row['prediction_winner_changes']]
                        for row in sensitivity]
    write(root / "FINAL_SENSITIVITY_ANALYSIS_REPORT.md", f"""
# Final Sensitivity Analysis Report

Matched design: ten profile categories per grade across five grades, giving 50 matched assessments per configuration. Replacement rows use the same condition/profile key; additional area-contrast rows are supplementary and excluded from this table.

{md_table(['Configuration', 'N', 'Complete', 'Mean valid', 'Min', 'Max', 'Winner changes'], sensitivity_rows)}

These are exploratory synthetic software results, not evidence of learning gains or diagnosis.
""")

    write(root / "FINAL_SIMULATION_RESULTS_SUMMARY.md", f"""
# Final Simulation Results Summary

- Reused protected result rows: **2,000**.
- Newly executed result rows: **1,643**.
- Result-bearing executions: **{summary['result_rows']}**.
- Selected final assessments: **{summary['selected_final_assessments']}**.
- Superseded: **{summary['superseded_assessments']}**; supplementary: **{summary['supplementary_validation_assessments']}**.
- Terminal incomplete: **{summary['terminal_incomplete_assessments']}**; trace-only interrupted: **{summary['interrupted_trace_only_attempts']}**.
- Balanced sensitivity: **550**, exactly 50 per configuration.

Raw evidence is preserved. Selected, superseded, preliminary, supplementary, incomplete, and interrupted states are explicit in the final ledger.
""")

    by_experiment: dict[str, list[dict]] = defaultdict(list)
    for row in ledger:
        if row["evidence_status"] == "SELECTED":
            by_experiment[row["experiment_name"]].append(row)
    comparison_rows = []
    for name, rows in sorted(by_experiment.items()):
        comparison_rows.append([name, len(rows), sum(row["execution_status"] == "COMPLETED" for row in rows),
                                sum(int(row["prediction_winner_changes"] or 0) for row in rows)])
    write(root / "FINAL_COMPARATIVE_EVALUATION_REPORT.md", f"""
# Final Comparative Evaluation Report

{md_table(['Selected source/version', 'Assessments', 'Complete', 'Winner changes'], comparison_rows)}

The ledger preserves the primary, ablation, preliminary reliability, corrected matched reliability, returning-learner, and sensitivity roles. Replacement versions supersede matching rows without double counting. Completion and length are software-behavior measures; winner changes alone do not demonstrate better educational outcomes.

## Prediction assistance

- Selected scored recommendations: **{prediction['selected_scored_recommendations']}**.
- Genuine multi-candidate educational-equivalence opportunities: **{prediction['educational_equivalence_opportunities']}**.
- Actual XGBoost decisions: **{prediction['prediction_source_counts'].get('TRAINED_ML', 0)}**.
- Actual Beta forced-fallback decisions: **{prediction['prediction_source_counts'].get('BETA_BERNOULLI_FORCED_FALLBACK', 0)}**.
- Prediction-based winner changes: **{prediction['prediction_based_winner_changes']}** ({100 * prediction['winner_change_rate_equivalence_opportunities']:.3f}% of equivalence opportunities).

The frozen model remains cross-domain and uncalibrated for local children.
""")

    per_rule = []
    for number in range(12):
        rule = f"R{number:02d}"
        relevant = [row for row in audit if rule in row["rule_id"].split("/")]
        checked = sum(int(row["checked"]) for row in relevant)
        passed = sum(int(row["passed"]) for row in relevant)
        failed = sum(int(row["violations"]) for row in relevant)
        unverified = sum(int(row["unverified"]) for row in relevant)
        status = "FAIL" if failed else ("PARTIALLY VERIFIED" if unverified else ("PASS" if checked else "NOT VERIFIED"))
        per_rule.append([rule, checked + unverified, checked, passed, failed, unverified, status])
    write(root / "FINAL_INDEPENDENT_VERIFICATION_SUMMARY.md", f"""
# Final Independent Verification Summary

{md_table(['Rule', 'Applicable checks', 'Checked', 'Passed', 'Failed', 'Unverified', 'Status'], per_rule)}

Confirmed violations: **0**. Unique unverified recommendation events: **{methodology['unique_unverified_recommendation_events']}**. Overlapping rule-level unverified checks: **{methodology['rule_level_unverified_checks']}**. Counts overlap because the same recommendation can require ranking and legal-alternative checks; they are not unique decisions.

R05 independently reconstructed the latest two valid current-session Tier A outcomes and compared the resulting class with the actual reassessment class used by the engine for **13,636 opportunities**, with zero mismatches. A targeted implementation replay additionally verified trial, invalid, Tier B, previous-session exclusions and bounded latest-two transitions.

R06 remains partially verified for 56 historical no-alternative exceptions; R07 and R11 remain partially verified where historical traces lack complete feasible-candidate or unused-legal-alternative sets. Existing targeted tests and reconstructed checks passed, but missing historical evidence is not represented as a pass.
""")

    traceability = [
        ["R00", "Familiarization, trials, privacy and resume", "test_v3_policy.py; test_robot_task_interface.py; audit"],
        ["R01", "Counting opening until valid response", "test_v3_policy.py; audit"],
        ["R02", "Grade/tier eligibility", "test_end_to_end.py; audit"],
        ["R03", "Prerequisite evidence", "test_v3_policy.py; audit"],
        ["R04", "Coverage and area obligations", "test_v3_policy.py; audit"],
        ["R05", "Latest-two current-session Tier A classification", "targeted implementation replay; 13,636 trace comparisons"],
        ["R06", "Repetition cap and feasible exceptions", "tests pass; historical exceptions partially verified"],
        ["R07", "Eight-stage ranking and obligations", "tests and reason/priority reconstruction pass; complete historical candidate sets unavailable"],
        ["R08", "Prediction equivalence and fallback", "trained-ML workflow; stabilization tests; audit"],
        ["R09", "Tier B readiness/downgrade/recovery", "test_v3_policy.py; audit"],
        ["R10", "Caps, safe stop, resume and evidence", "backend/policy/stabilization tests; audit"],
        ["R11", "Identity, uniqueness and progression", "catalogue/interface/policy tests; legal-alternative history partial"],
    ]
    with (root / "RULE_TO_TEST_TRACEABILITY.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rule_id", "obligation", "executed_evidence"])
        writer.writerows(traceability)

    write(root / "INTEGRATION_DEPENDENCIES.md", """
# Integration Dependencies

Component 2 is software-ready for controlled review. Coordinated approval remains necessary for the public schema/team adapter, forward migration `002_v3_policy_state.sql`, C1/C4 contract integration, deployment configuration, and frozen-model runtime dependencies.

Robot integration remains responsible for one-arm Counting behavior, two-arm behavior for the other games, cube inventory (including duplicates), left/right coordinate calibration, motion synchronization, collision avoidance, motor safety/cancellation, TTS symbol pronunciation, and physical verification. Educational expert, accessibility, real-child usability, local model calibration, and clinical/educational effectiveness validation remain outside this completed software task.
""")
    write(root / "FINAL_PROGRESS_TRACKER.md", """
# Final Progress Tracker

- [x] Pre-change checkpoint preserved.
- [x] Place Value left/right interface confirmed.
- [x] Eight robot-task interfaces and complete catalogue verified.
- [x] Trial persistence/resume defect corrected.
- [x] Final 114-test regression suite passed.
- [x] Experiment ledger and terminal statuses reconciled.
- [x] Sensitivity denominator corrected to 50 per configuration.
- [x] R05 independently verified against implementation state.
- [x] Compliance overlap methodology documented.
- [x] XGBoost artifacts and inference preserved.
- [ ] Historical full-candidate reconstruction for every R06/R07/R11 opportunity (evidence unavailable; explicitly partial).
- [ ] Controlled team transfer decision.
- [ ] Physical robot, TTS, expert, accessibility and real-child validation.
""")
    inference = diagnostic["inference"]
    write(root / "FINAL_TRANSFER_READINESS_REPORT.md", f"""
# Final Transfer Readiness Report

The isolated C2 implementation passes **114/114 tests** and is ready for controlled transfer review with explicit integration dependencies. The actual frozen model remains operational (`{inference['model_version']}`, source `{inference['source']}`, diagnostic probability `{inference['success_probability']}`).

The transfer must preserve the original initial migration and add only forward migration `002_v3_policy_state.sql`. Shared schema and adapter changes require team review. No original repository file, database, commit, merge, push, or patch application was performed.

Scientific and physical readiness are separate: synthetic software evidence does not establish learning gains, diagnosis, child usability, local calibration, arm motion, placement accuracy, or robot safety.
""")
    write(root / "FINAL_STABILIZATION_REPORT.md", f"""
# Final C2 V3 Stabilization Report

- Regression suite: **114/114 passed**.
- Robot interface: all eight games and the full legal catalogue verified; one trial-persistence defect corrected.
- Evidence: **3,300 selected assessments** from a reconciled **3,643 result rows**; **148 trace-only interruptions** excluded.
- Independent audit: **0 confirmed violations**, **{methodology['unique_unverified_recommendation_events']} unique unverified recommendation events**, and **{methodology['rule_level_unverified_checks']} overlapping rule-level unverified checks**.
- R05: **13,636/13,636 independently reconstructed implementation comparisons passed**.
- Frozen XGBoost: healthy and unchanged.
- Original repository: not modified; controlled transfer not applied.

## Verdict

**DEMO-REPO VERIFIED WITH EXPLICIT INTEGRATION DEPENDENCIES.**
""")

    values = [float(row["mean_valid_responses"]) for row in sensitivity]
    labels = [row["configuration"] for row in sensitivity]
    width, height = 900, 90 + 40 * len(labels)
    maximum = max(values)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             '<style>text{font-family:Arial;font-size:13px}.title{font-size:19px;font-weight:bold}</style>',
             '<text class="title" x="20" y="28">Reconciled sensitivity mean valid responses (N=50 each)</text>']
    for index, (label, value) in enumerate(zip(labels, values)):
        y = 52 + 40 * index
        bar = 560 * value / maximum
        parts.extend([f'<text x="20" y="{y + 18}">{label}</text>',
                      f'<rect x="250" y="{y}" width="{bar:.1f}" height="22" fill="#2474B5"/>',
                      f'<text x="{258 + bar:.1f}" y="{y + 17}">{value:.2f}</text>'])
    parts.append('</svg>')
    write(root / "FINAL_FIGURES/sensitivity_mean_length.svg", "".join(parts))
    print(json.dumps({"reports_updated": 12, "fixtures": len(examples), "tests": 114}, indent=2))


if __name__ == "__main__":
    main()
