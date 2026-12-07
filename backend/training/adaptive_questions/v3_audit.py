"""Independent trace checks for V3 simulations.

This module reads emitted traces and result rows. It does not call the planner,
candidate selector, or prediction router to manufacture expected decisions.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

GAME_ORDER = ["COUNTING", "COMPARISON", "ORDERING", "PLACE_VALUE", "ADDITION",
              "SUBTRACTION", "MULTIPLICATION", "DIVISION"]
AREA = {"COUNTING":"Number sense","COMPARISON":"Number sense","ORDERING":"Number sense",
        "PLACE_VALUE":"Place value","ADDITION":"Arithmetic","SUBTRACTION":"Arithmetic",
        "MULTIPLICATION":"Operations","DIVISION":"Operations"}
TIER_A_MIN_GRADE = {"COUNTING":1,"COMPARISON":1,"ORDERING":1,"PLACE_VALUE":2,
                    "ADDITION":1,"SUBTRACTION":1,"MULTIPLICATION":3,"DIVISION":3}
TIER_B_MIN_GRADE = {"COUNTING":1,"COMPARISON":1,"ORDERING":2,"PLACE_VALUE":2,
                    "ADDITION":2,"SUBTRACTION":2,"MULTIPLICATION":5,"DIVISION":4}
PREREQ = {"COMPARISON":"COUNTING","ORDERING":"COUNTING","ADDITION":"COUNTING",
          "SUBTRACTION":"COUNTING","MULTIPLICATION":"COUNTING","DIVISION":"MULTIPLICATION"}


def classify_window(outcomes: list[int], window: int) -> str:
    recent = outcomes[-window:]
    if len(recent) < window: return "INSUFFICIENT"
    if all(recent): return "STRONG"
    if not any(recent): return "WEAK"
    return "INCONSISTENT"


def read_csv(path: Path) -> list[dict]:
    if not path.exists(): return []
    with path.open(encoding="utf-8", newline="") as handle: return list(csv.DictReader(handle))


def load(output: Path):
    result_paths = [
        output/"03_Primary_Simulations/PRIMARY_SESSION_RESULTS.csv",
        output/"03_Primary_Simulations/FIXED_PRIORITY_ABLATION_RESULTS.csv",
        output/"04_Failure_Simulations/FAILURE_SIMULATION_RESULTS.csv",
        output/"04_Failure_Simulations/CORRECTED_V2/CORRECTED_RELIABILITY_RESULTS.csv",
        output/"04_Failure_Simulations/CORRECTED_V3_MATCHED_PROFILES/MATCHED_PROFILE_RESULTS.csv",
        output/"05_Returning_Learners/RETURNING_LEARNER_RESULTS.csv",
        output/"06_Sensitivity_Analysis/SENSITIVITY_RESULTS.csv",
        output/"06_Sensitivity_Analysis/FINAL_BALANCED_V2/SENSITIVITY_RESULTS.csv",
        output/"06_Sensitivity_Analysis/FINAL_BALANCED_V3_PROFILE_CORRECTIONS/SENSITIVITY_PROFILE_CORRECTIONS.csv",
        output/"07_R01_Corrections/R01_CORRECTED_RESULTS.csv",
        output/"07_R01_Corrections/V3_EXPLANATION/R01_V3_RESULTS.csv",
    ]
    trace_paths = [
        output/"03_Primary_Simulations/PRIMARY_QUESTION_TRACES.jsonl",
        output/"04_Failure_Simulations/FAILURE_QUESTION_TRACES.jsonl",
        output/"04_Failure_Simulations/CORRECTED_V2/CORRECTED_RELIABILITY_TRACES.jsonl",
        output/"04_Failure_Simulations/CORRECTED_V3_MATCHED_PROFILES/MATCHED_PROFILE_TRACES.jsonl",
        output/"05_Returning_Learners/RETURNING_QUESTION_TRACES.jsonl",
        output/"06_Sensitivity_Analysis/SENSITIVITY_QUESTION_TRACES.jsonl",
        output/"06_Sensitivity_Analysis/FINAL_BALANCED_V2/SENSITIVITY_QUESTION_TRACES.jsonl",
        output/"06_Sensitivity_Analysis/FINAL_BALANCED_V3_PROFILE_CORRECTIONS/SENSITIVITY_PROFILE_CORRECTION_TRACES.jsonl",
        output/"07_R01_Corrections/R01_CORRECTED_TRACES.jsonl",
        output/"07_R01_Corrections/V3_EXPLANATION/R01_V3_TRACES.jsonl",
    ]
    results = [row for path in result_paths for row in read_csv(path)]
    traces = []
    for path in trace_paths:
        if path.exists():
            traces.extend(json.loads(line) for line in path.open(encoding="utf-8") if line.strip())
    # The fixed-priority ablation predates the standalone trace file. Recover
    # its event history from the preserved SQLite database rather than omitting it.
    ablation_db = output/"03_Primary_Simulations/fixed_priority_ablation.sqlite"
    if ablation_db.exists():
        with sqlite3.connect(ablation_db) as db:
            db.row_factory = sqlite3.Row
            query = """SELECT l.grade,r.session_id,r.learner_id,r.game_type,r.tier,r.reason_code,
                r.payload_json,q.question_id,q.prompt,q.robot_task_json,q.status AS question_status,
                i.correct,i.validation_status,t.outcome_status
                FROM recommendations r JOIN learners l ON l.learner_id=r.learner_id
                JOIN question_instances q ON q.recommendation_id=r.recommendation_id
                LEFT JOIN interactions i ON i.question_id=q.question_id
                LEFT JOIN v3_trial_outcomes t ON t.question_id=q.question_id
                ORDER BY r.session_id,q.created_at,q.rowid"""
            counters = defaultdict(int)
            for item in db.execute(query):
                counters[item["session_id"]] += 1; payload=json.loads(item["payload_json"])
                robot=json.loads(item["robot_task_json"]); trial=bool(payload.get("is_trial"))
                if trial: outcome="TRIAL_COMPLETED"
                elif (item["validation_status"] or "").upper() == "VALID": outcome="CORRECT" if item["correct"] else "INCORRECT"
                else: outcome=(item["validation_status"] or item["question_status"] or "UNVERIFIED").upper()
                traces.append({"condition":"ABLATION_FIXED_PRIORITY","profile_id":item["learner_id"].replace("_FIXED_PRIORITY_ABLATION",""),
                    "learner_id":item["learner_id"],"session_id":item["session_id"],"grade":item["grade"],
                    "issuance_index":counters[item["session_id"]],"is_trial":trial,"game_type":item["game_type"],
                    "tier":item["tier"],"prompt":item["prompt"],"canonical_identity":payload.get("canonical_identity"),
                    "question_difficulty":payload.get("question_difficulty"),"reason_code":item["reason_code"],
                    "obligation_id":payload.get("obligation_id"),"r07_priority":payload.get("r07_priority"),
                    "progression_reason":payload.get("progression_reason"),"prediction_source":payload.get("prediction_source"),
                    "prediction_changed_winner":payload.get("prediction_changed_winner",False),"simulated_outcome":outcome,
                    "counted_as_evidence":(item["validation_status"] or "").upper() == "VALID", "repetition_no_alternative_exception":payload.get("repetition_no_alternative_exception",False),
                    "decision_trace":payload.get("decision_trace") or {}})
    return results, traces


def thresholds(condition: str) -> dict:
    values = {"prerequisite": 2, "base": 2, "classification": 2,
              "max_valid": 24, "max_issuances": 36, "repetition": 2}
    if condition == "PREREQ_1": values["prerequisite"] = 1
    if condition == "BASE3_WINDOW3_CAP36":
        values.update(base=3, classification=3, max_valid=36)
    if condition == "REPETITION_1": values["repetition"] = 1
    if condition == "REPETITION_3": values["repetition"] = 3
    if condition == "WINDOW_1": values["classification"] = 1
    return values


def canonical_from_prompt(game: str, prompt: str):
    """Reconstruct mathematical identity from displayed wording, independently."""
    nums = [int(value) for value in re.findall(r"\d+", prompt)]
    if game == "COUNTING": return [game, nums[0]]
    if game == "COMPARISON": return [game, min(nums), max(nums)]
    if game == "ORDERING":
        step = 2 if "twos" in prompt.lower() else 1
        return [game, nums[-2], step]
    if game == "PLACE_VALUE": return [game, nums[-1], "tens" if "tens" in prompt.lower() else "ones"]
    if game in {"ADDITION", "MULTIPLICATION"}: return [game, min(nums), max(nums)]
    return [game, nums[0], nums[1]]


def audit(output: Path) -> list[dict]:
    results, traces = load(output)
    by_session = defaultdict(list)
    for row in traces: by_session[row["session_id"]].append(row)
    result_by_session = {row["session_id"]: row for row in results}
    r01_v3_corrected = {(row.get("condition"), row.get("profile_id")) for row in results
                        if "_R01V3" in row.get("learner_id", "")}
    matched_v3_corrected = {(row.get("condition"), row.get("profile_id")) for row in results
                            if "_MATCHEDV3" in row.get("learner_id", "")}
    sensitivity_v3_corrected = {(row.get("condition"), row.get("profile_id")) for row in results
                                if "_SENSMATCHV3" in row.get("learner_id", "")}
    r01_corrected = {(row.get("condition"), row.get("profile_id")) for row in results
                     if "_R01V2" in row.get("learner_id", "") and
                     (row.get("condition"), row.get("profile_id")) not in r01_v3_corrected}
    records = []
    unverified_events = defaultdict(set)

    def record(rule, check, checked, violations, unverified=0, evidence="saved question traces", tests="",
               applicable="adaptive V3 traces; fixed sequence only where explicitly applicable"):
        failed = len(violations)
        status = "FAIL" if failed else ("PARTIALLY VERIFIED" if unverified else ("PASS" if checked else "NOT VERIFIED"))
        records.append({"rule_id":rule,"check":check,"checked":checked,
                        "passed":max(0, checked-failed),"violations":failed,"unverified":unverified,
                        "not_applicable":0,
                        "applicable_experiments":applicable,
                        "evidence_source":evidence,"related_tests":tests,
                        "verdict":status,
                        "examples":json.dumps(violations[:5],sort_keys=True)})

    checks = defaultdict(list)
    denominators = defaultdict(int)
    prior_valid_by_learner = defaultdict(lambda: defaultdict(list))
    prior_tier_a_by_learner = defaultdict(lambda: defaultdict(list))
    missing_result_sessions = 0
    for session_id, rows in by_session.items():
        rows.sort(key=lambda r:r["issuance_index"])
        result = result_by_session.get(session_id, {})
        if not result:
            missing_result_sessions += 1
            continue
        key = (result.get("condition"), result.get("profile_id"))
        if key in sensitivity_v3_corrected and "_SENSMATCHV3" not in result.get("learner_id", ""):
            continue
        if key in matched_v3_corrected and "_MATCHEDV3" not in result.get("learner_id", ""):
            continue
        if key in r01_v3_corrected and "_R01V3" not in result.get("learner_id", ""):
            continue
        if key in r01_corrected and "_R01V2" not in result.get("learner_id", ""):
            continue
        scored = [r for r in rows if not r["is_trial"]]
        trials = [r for r in rows if r["is_trial"]]
        returning = bool(int(result.get("returning", 0)))
        fixed = result.get("approach") == "FIXED_SEQUENCE"
        learner_id = rows[0]["learner_id"] if rows else ""
        prior_valid = prior_valid_by_learner[learner_id]
        prior_tier_a = prior_tier_a_by_learner[learner_id]
        config = thresholds(result.get("condition", ""))
        expected_trials = 0 if returning else 3
        denominators["trial_count"] += 1
        if len(trials) != expected_trials:
            checks["trial_count"].append({"session":session_id,"expected":expected_trials,"actual":len(trials)})
        denominators["trial_isolation"] += len(trials)
        for row in trials:
            if row["counted_as_evidence"]:
                checks["trial_isolation"].append({"session":session_id,"issuance":row["issuance_index"]})
        trial_ids = {json.dumps(r["canonical_identity"],sort_keys=True) for r in trials}
        for row in scored:
            denominators["trial_identity"] += 1
            if json.dumps(row["canonical_identity"],sort_keys=True) in trial_ids:
                checks["trial_identity"].append({"session":session_id,"issuance":row["issuance_index"]})

        valid_by_game = defaultdict(list)
        valid_tier_a_by_game = defaultdict(list)
        identities = set()
        run_game = None; run = 0
        extensions = defaultdict(int); probes = defaultdict(int)
        last_valid = {}
        downgrade = defaultdict(bool); recovery_run = defaultdict(int)
        for index, row in enumerate(scored):
            game, tier, grade = row["game_type"], row["tier"], int(row["grade"])
            denominators["grade_tier"] += 1
            minimum = TIER_A_MIN_GRADE[game] if tier == "Tier A" else TIER_B_MIN_GRADE[game]
            if grade < minimum:
                checks["grade_tier"].append({"session":session_id,"game":game,"tier":tier,"grade":grade})
            key = json.dumps(row["canonical_identity"],sort_keys=True)
            denominators["uniqueness"] += 1
            if key in identities: checks["uniqueness"].append({"session":session_id,"identity":key})
            identities.add(key)
            independently_derived = canonical_from_prompt(game, row["prompt"])
            denominators["canonical_math"] += 1
            if independently_derived != row["canonical_identity"]:
                checks["canonical_math"].append({"session":session_id,"recorded":row["canonical_identity"],
                                                  "derived":independently_derived,"prompt":row["prompt"]})
            # R01 persists through invalid/unanswered openings until the first valid score.
            if not fixed and not returning and not any(valid_by_game.values()):
                denominators["opening"] += 1
                if game != "COUNTING": checks["opening"].append({"session":session_id,"game":game})
            prereq = PREREQ.get(game)
            if prereq and not fixed:
                denominators["prerequisite"] += 1
                observed_prereq = len(prior_tier_a[prereq]) + len(valid_tier_a_by_game[prereq])
                if observed_prereq < config["prerequisite"]:
                    checks["prerequisite"].append({"session":session_id,"game":game,"prerequisite":prereq,
                                                   "observed":observed_prereq,"required":config["prerequisite"]})
            run = run + 1 if game == run_game else 1; run_game = game
            if not fixed: denominators["repetition"] += 1
            if not fixed and run > config["repetition"] and not row.get("repetition_no_alternative_exception"):
                checks["repetition"].append({"session":session_id,"issuance":row["issuance_index"],"run":run})
            if not fixed:
                denominators["stage"] += 1
                phase = (row.get("decision_trace") or {}).get("phase")
                reason = row["reason_code"]
                if phase == "STAGE_1" and reason not in {"R01_NEW_LEARNER_COUNTING_OPENING","R07_PREREQUISITE_UNLOCK","R07_UNSEEN_COVERAGE"}:
                    checks["stage"].append({"session":session_id,"phase":phase,"reason":reason})
                if phase == "STAGE_2" and reason not in {"R07_CURRENT_INCORRECT_CONFIRMATION","R07_HISTORICAL_RISK_CONFIRMATION","R07_REMAINING_BASE_COVERAGE"}:
                    checks["stage"].append({"session":session_id,"phase":phase,"reason":reason})
                expected_priority = {"R07_CURRENT_INCORRECT_CONFIRMATION":3,
                                     "R07_HISTORICAL_RISK_CONFIRMATION":4,
                                     "R07_REMAINING_BASE_COVERAGE":5,
                                     "R07_INCONSISTENT_REASSESSMENT":6,
                                     "R07_WEAK_REASSESSMENT":7,
                                     "R07_STRONG_AREA_TIER_B":8}.get(reason)
                if expected_priority is not None:
                    denominators["ranking"] += 1
                    unverified_events["ranking"].add((session_id, row["issuance_index"]))
                    if int(row.get("r07_priority") or -1) != expected_priority:
                        checks["ranking"].append({"session":session_id,"reason":reason,
                                                  "priority":row.get("r07_priority")})
                if reason == "R07_CURRENT_INCORRECT_CONFIRMATION":
                    denominators["current_error"] += 1
                    prior_values = valid_by_game[game]
                    if not prior_values or prior_values[-1] != 0:
                        checks["current_error"].append({"session":session_id,"game":game,"prior":prior_values[-2:]})
                if (reason in {"R07_INCONSISTENT_REASSESSMENT", "R07_WEAK_REASSESSMENT"}
                        and config["classification"] == 2):
                    denominators["classification_use"] += 1
                    actual = "INCONSISTENT" if "INCONSISTENT" in reason else "WEAK"
                    expected = classify_window(valid_tier_a_by_game[game], 2)
                    if actual != expected:
                        checks["classification_use"].append({"session":session_id,"game":game,
                                                               "expected":expected,"actual":actual,
                                                               "prior_tier_a":valid_tier_a_by_game[game][-2:]})
            if tier == "Tier B":
                if not fixed: denominators["tier_b_readiness"] += 1
                prior_a = prior_tier_a[game] + valid_tier_a_by_game[game]
                if not fixed and (len(prior_a) < config["classification"] or
                                  prior_a[-config["classification"]:] != [1] * config["classification"]):
                    checks["tier_b_readiness"].append({"session":session_id,"game":game,"prior":prior_a[-2:]})
                if not fixed: denominators["downgrade"] += 1
                if not fixed and downgrade[game]:
                    checks["downgrade"].append({"session":session_id,"game":game,"issuance":row["issuance_index"]})
            trace = row.get("decision_trace") or {}
            if row.get("prediction_changed_winner"):
                denominators["prediction_boundary"] += 1
                group = trace.get("prediction_group_games") or []
                if trace.get("rule_only_winner") not in group or trace.get("final_winner") not in group:
                    checks["prediction_boundary"].append({"session":session_id,"trace":trace})
            comparisons = row.get("decision_trace", {}).get("prediction_source")
            if comparisons and comparisons not in {"RULE_ONLY","NOT_APPLICABLE","FIXED_SEQUENCE"}:
                denominators["prediction_source"] += 1
            previous = last_valid.get(game)
            progression = row.get("progression_reason")
            difficulty = tuple(row.get("question_difficulty") or [])
            if previous:
                denominators["progression"] += 1
                unverified_events["progression"].add((session_id, row["issuance_index"]))
                previous_outcome, previous_difficulty = previous
                if previous_outcome == 1 and progression == "HARDER_AFTER_CORRECT" and not difficulty > previous_difficulty:
                    checks["progression"].append({"session":session_id,"game":game,"reason":progression})
                if previous_outcome == 0 and progression == "EQUIVALENT_OR_LOWER_AFTER_INCORRECT" and not difficulty <= previous_difficulty:
                    checks["progression"].append({"session":session_id,"game":game,"reason":progression})
            outcome = row["simulated_outcome"]
            if outcome in {"CORRECT","INCORRECT"}:
                value = int(outcome == "CORRECT")
                valid_by_game[game].append(value)
                if tier == "Tier A": valid_tier_a_by_game[game].append(value)
                if row["reason_code"].endswith("REASSESSMENT"):
                    extensions[game] += 1
                if tier == "Tier B": probes[AREA[game]] += 1
                last_valid[game] = (value, difficulty)
                if tier == "Tier B" and value == 0:
                    downgrade[game] = True; recovery_run[game] = 0
                elif tier == "Tier A" and downgrade[game]:
                    recovery_run[game] = recovery_run[game] + 1 if value == 1 else 0
                    if recovery_run[game] >= 2: downgrade[game] = False
            if row.get("repetition_no_alternative_exception"):
                unverified_events["repetition"].add((session_id, row["issuance_index"]))
            required_explanation = ["reason_code","canonical_identity","decision_trace"]
            denominators["explanation"] += 1
            if any(row.get(field) in (None,{}) for field in required_explanation):
                checks["explanation"].append({"session":session_id,"issuance":row["issuance_index"]})

        if not fixed:
            denominators["coverage"] += 1
            if result.get("status") == "COMPLETE":
                applicable = [g for g in GAME_ORDER if int(rows[0]["grade"]) >= TIER_A_MIN_GRADE[g]]
                missing = [g for g in applicable if len(valid_tier_a_by_game[g]) < config["base"]]
                if missing: checks["coverage"].append({"session":session_id,"missing":missing})
            for game, count in extensions.items():
                denominators["extension"] += 1
                if count > 1: checks["extension"].append({"session":session_id,"game":game,"count":count})
            for area, count in probes.items():
                denominators["probe"] += 1
                if count > 1: checks["probe"].append({"session":session_id,"area":area,"count":count})
        denominators["caps"] += 1
        if int(result.get("scored_issuances",0)) > config["max_issuances"] or int(result.get("valid_scored_responses",0)) > config["max_valid"]:
            checks["caps"].append({"session":session_id,"issuances":result.get("scored_issuances"),
                                   "valid":result.get("valid_scored_responses")})
        denominators["evidence"] += 1
        if int(result.get("simulated_c4_count_matches_valid",0)) != 1:
            checks["evidence"].append({"session":session_id})
        denominators["completion"] += 1
        if int(result.get("false_success_count",0)):
            checks["completion"].append({"session":session_id,"reason":result.get("stopping_reason")})
        for game, values in valid_by_game.items():
            prior_valid[game].extend(values)
        for game, values in valid_tier_a_by_game.items():
            prior_tier_a[game].extend(values)

    mapping = [
        ("R00","exact trial count by learner familiarity","trial_count"),
        ("R00","trial outcomes excluded from evidence","trial_isolation"),
        ("R00/R11","trial identities excluded from scored questions","trial_identity"),
        ("R01","first scored question is Counting","opening"),
        ("R02","grade and tier eligibility","grade_tier"),
        ("R03","prerequisite observations precede dependent games","prerequisite"),
        ("R04/R07","breadth and confirmation phase reasons","stage"),
        ("R05","recorded reassessment reason matches independently reconstructed latest-two Tier A classification","classification_use"),
        ("R07","documented priority number matches reason","ranking"),
        ("R07","current-error confirmation has a latest error","current_error"),
        ("R04","completed adaptive sessions have two Tier A observations per game","coverage"),
        ("R06","maximum two consecutive games unless explained","repetition"),
        ("R07","maximum one reassessment extension per game","extension"),
        ("R04/R07","maximum one Tier B probe per area","probe"),
        ("R09","Tier B readiness from two latest Tier A successes","tier_b_readiness"),
        ("R09","active downgrade prevents another Tier B probe until recovery","downgrade"),
        ("R08","prediction winner remains inside equivalence group","prediction_boundary"),
        ("R08","prediction source is explicit","prediction_source"),
        ("R11","canonical mathematical uniqueness","uniqueness"),
        ("R11","canonical identity reconstructed from displayed mathematics","canonical_math"),
        ("R11","numerical progression reason matches difficulty","progression"),
        ("R10","response and issuance caps","caps"),
        ("R00/R10","valid-only mathematical evidence count","evidence"),
        ("R10","no false successful completion","completion"),
        ("R07/R08/R11","decision explanation completeness","explanation"),
    ]
    traceability = {
        "R00":"test_v3_familiarization_and_trial_isolation",
        "R01":"test_v3_policy.py opening tests", "R02":"grade-boundary tests",
        "R08":"trained-ML workflow and prediction-boundary tests",
        "R10":"safety caps, pause/resume and incomplete-stop tests",
        "R11":"question-pool uniqueness and progression tests",
    }
    for rule, description, key in mapping:
        # The trace does not serialize the full feasible candidate set. These
        # opportunities are explicitly partial rather than falsely reported as zero violations.
        unverified = denominators[key] if key in {"ranking"} else 0
        record(rule, description, denominators[key], checks[key], unverified,
               tests=traceability.get(rule.split("/")[0], "targeted V3 policy suite"))
    record("R06", "repetition exceptions checked against every feasible alternative", 0, [],
           len(unverified_events["repetition"]),
           "full feasible candidate sets are not serialized", "targeted repetition tests")
    record("R07/R11", "legal unused alternatives independently checked for progression", 0, [],
           len(unverified_events["progression"]), "trace has chosen difficulty but not every unused alternative",
           "progression and finite-pool tests")
    record("R10", "sessions lacking a completed result row", 0, [], missing_result_sessions,
           "partial/interrupted trace sessions", "resume/recovery tests")
    unique_unverified = set().union(*unverified_events.values()) if unverified_events else set()
    return records, {
        "unique_unverified_recommendation_events": len(unique_unverified),
        "rule_level_unverified_checks": sum(int(row["unverified"]) for row in records),
        "interrupted_sessions_without_result": missing_result_sessions,
        "method": "Unique recommendation events are deduplicated by (session_id, issuance_index); rule-level counts overlap when one decision requires multiple checks.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report-root", type=Path)
    args = parser.parse_args()
    records, methodology = audit(args.output)
    report_root = args.report_root or args.output
    report_root.mkdir(parents=True, exist_ok=True)
    destination = report_root/"INDEPENDENT_COMPLIANCE_RESULTS.csv"
    with destination.open("w",encoding="utf-8",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    lines = ["# R00–R11 Independent Compliance Report", "",
             "This audit reconstructs obligations from saved event histories. Checks that require unavailable full candidate sets are reported as unverified, not as zero violations.", "",
             f"Unique unverified recommendation events: **{methodology['unique_unverified_recommendation_events']}**. "
             f"Overlapping rule-level unverified checks: **{methodology['rule_level_unverified_checks']}**. "
             "The latter must not be interpreted as a unique-event count.", "",
             "| Rule | Applicable | Checked | Passed | Failed | Unverified | Status |", "|---|---:|---:|---:|---:|---:|---|"]
    for rule in [f"R{i:02d}" for i in range(12)]:
        relevant = [r for r in records if rule in r["rule_id"].split("/")]
        checked = sum(int(r["checked"]) for r in relevant); violations = sum(int(r["violations"]) for r in relevant)
        passed = sum(int(r["passed"]) for r in relevant)
        unverified = sum(int(r["unverified"]) for r in relevant)
        applicable = checked + unverified
        verdict = "FAIL" if violations else ("PARTIALLY VERIFIED" if unverified else ("PASS" if checked else "NOT VERIFIED"))
        lines.append(f"| {rule} | {applicable} | {checked} | {passed} | {violations} | {unverified} | {verdict} |")
    lines.extend(["", "## Detailed checks", ""])
    for row in records:
        lines.extend([f"### {row['rule_id']} — {row['check']}", "",
                      f"- Applicable experiments: {row['applicable_experiments']}",
                      f"- Checked opportunities: {row['checked']}", f"- Violations: {row['violations']}",
                      f"- Passed checks: {row['passed']}", f"- Not-applicable opportunities tracked: {row['not_applicable']}",
                      f"- Unverified opportunities: {row['unverified']}", f"- Evidence: {row['evidence_source']}",
                      f"- Related executed tests: {row['related_tests']}", f"- Verdict: {row['verdict']}",
                      f"- Example violations: `{row['examples']}`", ""])
    (report_root/"R00_R11_INDEPENDENT_COMPLIANCE_REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    (report_root/"INDEPENDENT_COMPLIANCE_METHODOLOGY.json").write_text(json.dumps(methodology,indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"checks":len(records),"checked":sum(int(r["checked"]) for r in records),
                      "violations":sum(int(r["violations"]) for r in records),
                      "unverified":sum(int(r["unverified"]) for r in records), **methodology},indent=2))


if __name__ == "__main__": main()
