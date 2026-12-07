"""Reconcile V3 experiment attempts without changing immutable raw evidence."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    evidence = root / "FINAL_EVALUATION"

    sources = [
        ("PRIMARY", "03_Primary_Simulations/PRIMARY_SESSION_RESULTS.csv", "PRIMARY", True),
        ("FIXED_PRIORITY_ABLATION", "03_Primary_Simulations/FIXED_PRIORITY_ABLATION_RESULTS.csv", "ABLATION", True),
        ("PRELIMINARY_RELIABILITY", "04_Failure_Simulations/FAILURE_SIMULATION_RESULTS.csv", "PRELIMINARY", True),
        ("CORRECTED_RELIABILITY", "04_Failure_Simulations/CORRECTED_V2/CORRECTED_RELIABILITY_RESULTS.csv", "RELIABILITY", True),
        ("MATCHED_RELIABILITY_CORRECTION", "04_Failure_Simulations/CORRECTED_V3_MATCHED_PROFILES/MATCHED_PROFILE_RESULTS.csv", "CORRECTION", False),
        ("RETURNING_LEARNERS", "05_Returning_Learners/RETURNING_LEARNER_RESULTS.csv", "RETURNING", True),
        ("BALANCED_SENSITIVITY", "06_Sensitivity_Analysis/FINAL_BALANCED_V2/SENSITIVITY_RESULTS.csv", "SENSITIVITY", True),
        ("SENSITIVITY_PROFILE_CORRECTION", "06_Sensitivity_Analysis/FINAL_BALANCED_V3_PROFILE_CORRECTIONS/SENSITIVITY_PROFILE_CORRECTIONS.csv", "CORRECTION", False),
        ("R01_CORRECTION_V2", "07_R01_Corrections/R01_CORRECTED_RESULTS.csv", "CORRECTION", False),
        ("R01_CORRECTION_V3", "07_R01_Corrections/V3_EXPLANATION/R01_V3_RESULTS.csv", "CORRECTION", False),
    ]
    profiles = read_csv(evidence / "03_Primary_Simulations/SYNTHETIC_LEARNER_PROFILES.csv")
    seeds = {row["profile_id"]: row.get("seed", "") for row in profiles}
    ledger: list[dict] = []
    by_source: dict[str, list[dict]] = {}

    for experiment, relative, role, initially_selected in sources:
        source_rows = []
        for raw in read_csv(evidence / relative):
            status = raw.get("status", "")
            execution = "COMPLETED" if status == "COMPLETE" else "TERMINAL_INCOMPLETE"
            row = {
                "experiment_name": experiment,
                "configuration": raw.get("condition", ""),
                "policy_mode": raw.get("approach", ""),
                "grade": raw.get("grade", ""),
                "profile_id": raw.get("profile_id", ""),
                "session_id": raw.get("session_id", ""),
                "seed": seeds.get(raw.get("profile_id", ""), ""),
                "source_version": experiment,
                "execution_status": execution,
                "engine_status": status,
                "evidence_status": "SELECTED" if initially_selected else "UNCLASSIFIED",
                "study_role": role,
                "selection_reason": "Core final evidence set" if initially_selected else "Pending correction reconciliation",
                "associated_evidence_source": relative.replace("/", "\\"),
                "valid_scored_responses": raw.get("valid_scored_responses", ""),
                "scored_issuances": raw.get("scored_issuances", ""),
                "prediction_winner_changes": raw.get("prediction_winner_changes", ""),
                "prediction_sources": raw.get("prediction_sources", ""),
            }
            row["_raw"] = raw
            ledger.append(row)
            source_rows.append(row)
        by_source[experiment] = source_rows

    def selected_match(condition: str, profile_id: str) -> list[dict]:
        return [row for row in ledger if row["evidence_status"] == "SELECTED"
                and row["configuration"] == condition and row["profile_id"] == profile_id]

    def replace(row: dict, reason: str) -> bool:
        matches = selected_match(row["configuration"], row["profile_id"])
        if not matches:
            return False
        inherited_roles = {old["study_role"] for old in matches}
        for old in matches:
            old["evidence_status"] = "SUPERSEDED"
            old["selection_reason"] = f"Replaced by {row['experiment_name']}: {reason}"
        row["evidence_status"] = "SELECTED"
        if len(inherited_roles) == 1:
            row["study_role"] = inherited_roles.pop()
        row["selection_reason"] = reason
        return True

    for row in by_source["MATCHED_RELIABILITY_CORRECTION"]:
        if not replace(row, "Matched-profile reliability replacement"):
            row["evidence_status"] = "SUPPLEMENTARY"
            row["selection_reason"] = "No selected condition/profile predecessor"

    sensitivity_pairs = {
        (row["configuration"], row["profile_id"])
        for row in by_source["BALANCED_SENSITIVITY"]
    }
    for row in by_source["SENSITIVITY_PROFILE_CORRECTION"]:
        key = (row["configuration"], row["profile_id"])
        if key in sensitivity_pairs:
            replace(row, "Replacement for the same matched balanced sensitivity profile")
        else:
            row["evidence_status"] = "SUPPLEMENTARY"
            row["selection_reason"] = "Additional area-contrast profile outside the 50-profile matched design"

    for row in by_source["R01_CORRECTION_V2"]:
        row["evidence_status"] = "SUPERSEDED"
        row["selection_reason"] = "Superseded by the explanatory V3 R01 correction"
    for row in by_source["R01_CORRECTION_V3"]:
        if not replace(row, "Latest narrow R01 explanatory replacement"):
            row["evidence_status"] = "SUPPLEMENTARY"
            row["selection_reason"] = "Targeted R01 validation without a selected predecessor"

    trace_sources = [
        "03_Primary_Simulations/PRIMARY_QUESTION_TRACES.jsonl",
        "04_Failure_Simulations/FAILURE_QUESTION_TRACES.jsonl",
        "04_Failure_Simulations/CORRECTED_V2/CORRECTED_RELIABILITY_TRACES.jsonl",
        "04_Failure_Simulations/CORRECTED_V3_MATCHED_PROFILES/MATCHED_PROFILE_TRACES.jsonl",
        "05_Returning_Learners/RETURNING_QUESTION_TRACES.jsonl",
        "06_Sensitivity_Analysis/SENSITIVITY_QUESTION_TRACES.jsonl",
        "06_Sensitivity_Analysis/FINAL_BALANCED_V2/SENSITIVITY_QUESTION_TRACES.jsonl",
        "06_Sensitivity_Analysis/FINAL_BALANCED_V3_PROFILE_CORRECTIONS/SENSITIVITY_PROFILE_CORRECTION_TRACES.jsonl",
        "07_R01_Corrections/R01_CORRECTED_TRACES.jsonl",
        "07_R01_Corrections/V3_EXPLANATION/R01_V3_TRACES.jsonl",
    ]
    result_sessions = {row["session_id"] for row in ledger}
    all_traces: list[dict] = []
    trace_source_by_session: dict[str, str] = {}
    trace_first: dict[str, dict] = {}
    for relative in trace_sources:
        for trace in read_jsonl(evidence / relative):
            all_traces.append(trace)
            trace_source_by_session.setdefault(trace["session_id"], relative.replace("/", "\\"))
            trace_first.setdefault(trace["session_id"], trace)
    for session_id in sorted(set(trace_first) - result_sessions):
        trace = trace_first[session_id]
        ledger.append({
            "experiment_name": "TRACE_ONLY_INTERRUPTION",
            "configuration": trace.get("condition", ""),
            "policy_mode": "",
            "grade": trace.get("grade", ""),
            "profile_id": trace.get("profile_id", ""),
            "session_id": session_id,
            "seed": seeds.get(trace.get("profile_id", ""), ""),
            "source_version": "TRACE_ONLY",
            "execution_status": "INTERRUPTED",
            "engine_status": "MISSING_SESSION_RESULT",
            "evidence_status": "EXCLUDED",
            "study_role": "PRELIMINARY",
            "selection_reason": "Trace exists without a completed session-result row",
            "associated_evidence_source": trace_source_by_session[session_id],
            "valid_scored_responses": "",
            "scored_issuances": "",
            "prediction_winner_changes": "",
            "prediction_sources": "",
        })

    selected_sessions = {row["session_id"] for row in ledger if row["evidence_status"] == "SELECTED"}
    selected_traces = [row for row in all_traces if row["session_id"] in selected_sessions and not row.get("is_trial")]
    equivalence = [row for row in selected_traces if len((row.get("decision_trace") or {}).get("prediction_group_games") or []) > 1]
    source_counts = Counter(row.get("prediction_source") or "UNSPECIFIED" for row in selected_traces)
    winner_changes = sum(bool(row.get("prediction_changed_winner")) for row in selected_traces)

    fields = [
        "experiment_name", "configuration", "policy_mode", "grade", "profile_id", "session_id", "seed",
        "source_version", "execution_status", "engine_status", "evidence_status", "study_role",
        "selection_reason", "associated_evidence_source", "valid_scored_responses", "scored_issuances",
        "prediction_winner_changes", "prediction_sources",
    ]
    public_ledger = [{key: value for key, value in row.items() if key != "_raw"} for row in ledger]
    write_csv(root / "FINAL_EXPERIMENT_LEDGER.csv", public_ledger, fields)

    counts = Counter(row["evidence_status"] for row in ledger)
    execution = Counter(row["execution_status"] for row in ledger)
    selected = [row for row in ledger if row["evidence_status"] == "SELECTED"]
    selected_sensitivity = [row for row in selected if row["study_role"] == "SENSITIVITY"]
    sensitivity_summary = []
    for condition in sorted({row["configuration"] for row in selected_sensitivity}):
        group = [row for row in selected_sensitivity if row["configuration"] == condition]
        values = [int(row["valid_scored_responses"]) for row in group]
        sensitivity_summary.append({
            "configuration": condition,
            "assessments": len(group),
            "complete": sum(row["execution_status"] == "COMPLETED" for row in group),
            "mean_valid_responses": round(statistics.mean(values), 3),
            "min_valid_responses": min(values),
            "max_valid_responses": max(values),
            "prediction_winner_changes": sum(int(row["prediction_winner_changes"] or 0) for row in group),
        })
    write_csv(root / "FINAL_SENSITIVITY_RECONCILED.csv", sensitivity_summary, list(sensitivity_summary[0]))

    prediction = {
        "selected_scored_recommendations": len(selected_traces),
        "educational_equivalence_opportunities": len(equivalence),
        "prediction_source_counts": dict(sorted(source_counts.items())),
        "prediction_based_winner_changes": winner_changes,
        "winner_change_rate_all_selected_recommendations": winner_changes / len(selected_traces) if selected_traces else 0,
        "winner_change_rate_equivalence_opportunities": winner_changes / len(equivalence) if equivalence else 0,
    }
    (root / "FINAL_PREDICTION_ASSISTANCE.json").write_text(json.dumps(prediction, indent=2) + "\n", encoding="utf-8")

    summary = {
        "unique_synthetic_profiles": len({row["profile_id"] for row in ledger if row["profile_id"]}),
        "total_execution_attempts_including_trace_only_interruptions": len(ledger),
        "result_rows": len(ledger) - execution["INTERRUPTED"],
        "successfully_completed_assessments": execution["COMPLETED"],
        "terminal_incomplete_assessments": execution["TERMINAL_INCOMPLETE"],
        "interrupted_trace_only_attempts": execution["INTERRUPTED"],
        "selected_final_assessments": counts["SELECTED"],
        "superseded_assessments": counts["SUPERSEDED"],
        "supplementary_validation_assessments": counts["SUPPLEMENTARY"],
        "excluded_trace_only_attempts": counts["EXCLUDED"],
        "preliminary_reliability_assessments": sum(row["experiment_name"] == "PRELIMINARY_RELIABILITY" for row in ledger),
        "selected_sensitivity_assessments": len(selected_sensitivity),
        "selected_sensitivity_per_configuration": dict(Counter(row["configuration"] for row in selected_sensitivity)),
    }
    (root / "FINAL_EVIDENCE_RECONCILIATION.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**summary, **prediction}, indent=2))


if __name__ == "__main__":
    main()
