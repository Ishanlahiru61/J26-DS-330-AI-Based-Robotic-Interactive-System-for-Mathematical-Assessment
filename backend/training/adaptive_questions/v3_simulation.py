"""Reproducible synthetic evaluation of the authoritative Component2Service V3 path.

Synthetic outcomes test software behavior only. They are not child data and do
not establish educational, diagnostic or clinical effectiveness.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from backend.app.modules.adaptive_questions.core_service import Component2Service
from backend.app.modules.adaptive_questions.recommendation.coverage import GAME_ORDER, GAME_TO_AREA, GAME_TO_SKILL

PROFILE_TYPES = (
    "CONSISTENTLY_STRONG", "CONSISTENTLY_WEAK", "AVERAGE", "INCONSISTENT",
    "SPECIFIC_GAME_WEAKNESS", "AREA_CONTRAST", "IMPROVING", "DECLINING",
    "NOISY_VARIABLE", "INVALID_UNANSWERED_BEHAVIOR",
)


def stable_uniform(*parts) -> float:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def profiles() -> list[dict]:
    rows = []
    for grade in range(1,6):
        applicable = [g for g in GAME_ORDER if (grade >= 3 or g not in {"MULTIPLICATION","DIVISION"}) and (grade >= 2 or g != "PLACE_VALUE")]
        for index in range(50):
            kind = PROFILE_TYPES[index // 5]
            seed = 20270300 + grade * 100 + index
            rng = random.Random(seed)
            base = {"CONSISTENTLY_STRONG":.90,"CONSISTENTLY_WEAK":.30,"AVERAGE":.65,"INCONSISTENT":.55,
                    "SPECIFIC_GAME_WEAKNESS":.75,"AREA_CONTRAST":.62,"IMPROVING":.45,"DECLINING":.82,
                    "NOISY_VARIABLE":.60,"INVALID_UNANSWERED_BEHAVIOR":.65}[kind]
            ability = {g:max(.08,min(.95,base+rng.uniform(-.06,.06))) for g in applicable}
            weakness = rng.choice(applicable)
            strong_area = GAME_TO_AREA[rng.choice(applicable)]
            weak_areas = sorted(a for a in {GAME_TO_AREA[g] for g in applicable} if a != strong_area)
            weak_area = rng.choice(weak_areas) if weak_areas else strong_area
            if kind == "SPECIFIC_GAME_WEAKNESS": ability[weakness] = .22
            if kind == "AREA_CONTRAST":
                for g in applicable:
                    if GAME_TO_AREA[g] == strong_area: ability[g] = .88
                    if GAME_TO_AREA[g] == weak_area: ability[g] = .28
            row = {"profile_id":f"G{grade}_P{index+1:02d}","grade":grade,"profile_type":kind,"seed":seed,
                   "weakness_game":weakness if kind == "SPECIFIC_GAME_WEAKNESS" else "",
                   "strong_area":strong_area if kind == "AREA_CONTRAST" else "",
                   "weak_area":weak_area if kind == "AREA_CONTRAST" else "",
                   "invalid_rate":.18 if kind == "INVALID_UNANSWERED_BEHAVIOR" else .0,
                   "variability":.24 if kind in {"INCONSISTENT","NOISY_VARIABLE"} else .06}
            for g in GAME_ORDER: row[f"ability_{g.lower()}"] = round(ability.get(g,0),4)
            rows.append(row)
    return rows


def response_probability(profile: dict, rec: dict, scored_index: int) -> float:
    game = rec["game_type"]; p = float(profile[f"ability_{game.lower()}"])
    if profile["profile_type"] == "IMPROVING": p += min(.30, .018 * scored_index)
    if profile["profile_type"] == "DECLINING": p -= min(.38, .018 * scored_index)
    if profile["profile_type"] == "INCONSISTENT": p += .22 if scored_index % 2 == 0 else -.22
    if rec["tier"] == "Tier B": p -= .16
    difficulty = rec.get("question_difficulty") or [1]
    p -= min(.12, .008 * max(int(x) for x in difficulty if isinstance(x,(int,float))))
    noise = (stable_uniform(profile["seed"], "noise", scored_index, game) - .5) * 2 * float(profile["variability"])
    return max(.03,min(.97,p+noise))


def run_session(service: Component2Service, profile: dict, learner_id: str, condition: str,
                trace_handle=None, returning=False) -> dict:
    if not returning: service.register_learner(learner_id, learner_id, int(profile["grade"]))
    sid = service.start_or_resume(learner_id)["session_id"]
    state = service.db.v3_state(sid)
    if not state["demonstration_completed"]:
        service.complete_demonstration(sid)
        state = service.db.v3_state(sid)
    if not state["instruction_acknowledged"]:
        service.acknowledge_cube_instruction(sid)
    started = time.perf_counter(); scored_index = invalid = unanswered = 0
    # Common random numbers make policy comparisons paired: approaches or
    # failure packages receive the same step-level variate for a given profile.
    draw_family = ("CORRECTED_RELIABILITY" if condition in {"RULE_ONLY_MATCHED_CONTROL", "SIMULTANEOUS_FAILURE_CORRECTED"} else
                   "PRIMARY" if condition.startswith("PRIMARY_") else
                   "FAILURE" if condition in {"XGB_FAILURE_BETA_AVAILABLE","BETA_FAILURE_XGB_ROUTE","SIMULTANEOUS_FAILURE"} else
                   "SENSITIVITY" if condition not in {"RETURNING_RULE_ONLY"} else "RETURNING")
    identities=[]; games=[]; tiers=[]; source_counts=Counter(); winner_changes=0
    while True:
        task = service.next_task(sid)
        if not task.get("question_id"): status=task["recommendation"]["assessment_status"]; break
        rec=task["recommendation"]; q=service.db.question(sid,task["question_id"])
        is_trial=bool(rec.get("is_trial")); outcome="TRIAL_COMPLETED"; correct=None; probability=None
        if is_trial:
            result=service.submit(sid,task["question_id"],q["expected_answer"])
        else:
            scored_index += 1; identities.append(rec["canonical_identity_key"]); games.append(rec["game_type"]); tiers.append(rec["tier"])
            source_counts[rec.get("prediction_source") or "RULE_ONLY"] += 1
            winner_changes += int(bool(rec.get("prediction_changed_winner")))
            invalid_draw=stable_uniform(profile["seed"],draw_family,"invalid",scored_index)
            if invalid_draw < float(profile["invalid_rate"]):
                outcome="INVALID" if scored_index % 2 else "UNANSWERED"; invalid += outcome=="INVALID"; unanswered += outcome=="UNANSWERED"
                result=service.record_non_scoring(sid,task["question_id"],outcome)
            else:
                probability=response_probability(profile,rec,scored_index)
                correct=stable_uniform(profile["seed"],draw_family,"correct",scored_index) < probability
                answer=q["expected_answer"] if correct else (1 if q["expected_answer"] != 1 else 2)
                result=service.submit(sid,task["question_id"],answer)
        if trace_handle:
            trace_handle.write(json.dumps({"condition":condition,"profile_id":profile["profile_id"],"learner_id":learner_id,
                "session_id":sid,"grade":profile["grade"],"issuance_index":len(service.db.v3_issuances(sid)),"is_trial":is_trial,
                "game_type":rec["game_type"],"tier":rec["tier"],"prompt":q["prompt"],"canonical_identity":rec["canonical_identity"],
                "question_difficulty":rec.get("question_difficulty"),
                "reason_code":rec["reason_code"],"obligation_id":rec.get("obligation_id"),"r07_priority":rec.get("r07_priority"),
                "progression_reason":rec.get("progression_reason"),"prediction_source":rec.get("prediction_source"),
                "prediction_changed_winner":rec.get("prediction_changed_winner"),"probability_correct":probability,
                "simulated_outcome":outcome if correct is None else ("CORRECT" if correct else "INCORRECT"),
                "counted_as_evidence":not is_trial and correct is not None,
                "repetition_no_alternative_exception":rec.get("repetition_no_alternative_exception",False),
                "decision_trace":rec.get("decision_trace")},sort_keys=True)+"\n")
        if len(service.db.v3_issuances(sid)) > 45: raise RuntimeError(f"nonterminating session {learner_id}")
    final=status
    issues=service.db.v3_issuances(sid,scored_only=True)
    run=max_run=0; last=None
    for row in issues:
        run=run+1 if row["game_type"]==last else 1; last=row["game_type"]; max_run=max(max_run,run)
    duplicate_count=len(identities)-len(set(identities))
    with service.db.connect() as db:
        trial_count=int(db.execute("SELECT COUNT(*) FROM v3_trial_outcomes WHERE session_id=?",(sid,)).fetchone()[0])
    # A lightweight simulated-C4 boundary check uses the same sanitized evidence
    # reader as export_c4 without storing hundreds of large duplicate payloads.
    evidence=service.db.evidence_events(learner_id,sid)
    false_success=int(bool(service.v3.approach != "FIXED_SEQUENCE" and final["status"]=="COMPLETE"
                           and (final["missing_base_observations"] or final["outstanding_obligations"])))
    row={"condition":condition,"approach":service.v3.approach,"profile_id":profile["profile_id"],"learner_id":learner_id,
         "grade":profile["grade"],"profile_type":profile["profile_type"],"session_id":sid,"returning":int(returning),
         "status":final["status"],"stopping_reason":final["stopping_reason"],"valid_scored_responses":final["total_valid_interactions"],
         "scored_issuances":final["scored_task_issuances"],"trial_count":trial_count,"invalid_count":invalid,"unanswered_count":unanswered,
         "distinct_games":len(set(games)),"tier_b_issuances":sum(t=="Tier B" for t in tiers),"duplicate_identity_count":duplicate_count,
         "maximum_same_game_run":max_run,"false_success_count":false_success,"trial_contamination_count":len([e for e in evidence if e["task_id"] in {r["question_id"] for r in service.db.v3_issuances(sid) if json.loads(r["recommendation_payload"]).get("is_trial")}]),
         "simulated_c4_evidence_count":len(evidence),
         "simulated_c4_count_matches_valid":int(len(evidence)==final["total_valid_interactions"]),
         "prediction_winner_changes":winner_changes,"prediction_sources":json.dumps(source_counts,sort_keys=True),
         "computation_seconds":round(time.perf_counter()-started,5)}
    service.end(sid)
    return row


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: return
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def append_csv(path: Path, row: dict):
    """Durably append one completed assessment without replacing prior evidence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def balanced_sensitivity_profiles(all_profiles: list[dict]) -> list[dict]:
    """One deterministic profile from each category for every grade (50 total)."""
    selected = []
    for grade in range(1, 6):
        grade_rows = [p for p in all_profiles if int(p["grade"]) == grade]
        for kind in PROFILE_TYPES:
            selected.append(next(p for p in grade_rows if p["profile_type"] == kind))
    return selected


def sensitivity_packages() -> dict[str, dict]:
    """Matched, internally coherent exploratory packages; approved config is untouched."""
    return {
        "BASELINE": {},
        "PREREQ_1": {"prerequisite_observations": 1},
        "BASE3_WINDOW3_CAP36": {"base_observations_per_game": 3, "classification_window": 3,
                                "maximum_valid_scored_responses": 36},
        "REPETITION_1": {"maximum_consecutive_game_issuances": 1},
        "REPETITION_3": {"maximum_consecutive_game_issuances": 3},
        "TARGET_055": {"prediction_target": .55},
        "TARGET_065": {"prediction_target": .65},
        "TARGET_075": {"prediction_target": .75},
        "WINDOW_1": {"classification_window": 1},
        "PREDICTION_ACTIVATION_11": {"prediction_activation_prior_interactions": 11},
        "NON_PROGRESSIVE": {"progression_mode": "NON_PROGRESSIVE"},
    }


def run_sensitivity_resumable(output: Path, selected: list[str] | None = None) -> list[dict]:
    """Run only balanced sensitivity packages with per-assessment checkpoints.

    Existing databases, traces, and completed rows are never deleted or overwritten.
    A process interruption leaves a RUNNING manifest entry; the next invocation starts
    a new learner attempt for only that profile and preserves the interrupted session.
    """
    root = output / "06_Sensitivity_Analysis" / "FINAL_BALANCED_V2"
    root.mkdir(parents=True, exist_ok=True)
    all_profiles = profiles()
    sample = balanced_sensitivity_profiles(all_profiles)
    write_csv(root / "BALANCED_SYNTHETIC_PROFILES.csv", sample)
    packages = sensitivity_packages()
    names = selected or list(packages)
    unknown = sorted(set(names) - set(packages))
    if unknown:
        raise ValueError(f"unknown sensitivity configurations: {unknown}")
    result_path = root / "SENSITIVITY_RESULTS.csv"
    trace_path = root / "SENSITIVITY_QUESTION_TRACES.jsonl"
    manifest_path = root / "SENSITIVITY_CHECKPOINT_MANIFEST.json"
    existing = read_csv_rows(result_path)
    completed = {(r["condition"], r["profile_id"]) for r in existing}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "design": "10 profiles/grade; one per profile category; matched across configurations",
        "approach": "HYBRID", "expected_per_configuration": 50, "configurations": {},
    }
    with trace_path.open("a", encoding="utf-8") as traces:
        for name in names:
            overrides = packages[name]
            state = manifest["configurations"].setdefault(name, {
                "overrides": overrides, "status": "PENDING", "completed_profile_ids": [],
                "interrupted_attempts": [],
            })
            db = root / f"{name.lower()}.sqlite"
            service = Component2Service(db, approach="HYBRID", policy_overrides=overrides, simulation_fast=True)
            for profile in sample:
                key = (name, profile["profile_id"])
                if key in completed:
                    continue
                previous = state.get("active_profile")
                if previous:
                    state["interrupted_attempts"].append(previous)
                attempt = 1 + sum(1 for item in state["interrupted_attempts"]
                                  if item.get("profile_id") == profile["profile_id"])
                learner_id = f"{profile['profile_id']}_{name}_BALANCED_A{attempt}"
                state.update({"status": "RUNNING", "active_profile": {
                    "profile_id": profile["profile_id"], "learner_id": learner_id, "attempt": attempt}})
                manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
                row = run_session(service, profile, learner_id, name, traces)
                append_csv(result_path, row)
                traces.flush()
                completed.add(key)
                state["completed_profile_ids"].append(profile["profile_id"])
                state["active_profile"] = None
                state["completed_count"] = len(set(state["completed_profile_ids"]))
                state["status"] = "COMPLETE" if state["completed_count"] == len(sample) else "RUNNING"
                manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    rows = read_csv_rows(result_path)
    write_csv(root / "SENSITIVITY_SUMMARY.csv", summarize(rows, "condition"))
    return rows


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(rows: list[dict], key="approach") -> list[dict]:
    result=[]
    for value in sorted({r[key] for r in rows}):
        group=[r for r in rows if r[key]==value]; lengths=[int(r["valid_scored_responses"]) for r in group]
        result.append({key:value,"assessments":len(group),"complete":sum(r["status"]=="COMPLETE" for r in group),
            "complete_rate":round(sum(r["status"]=="COMPLETE" for r in group)/len(group),4),
            "mean_valid_responses":round(statistics.mean(lengths),3),"median_valid_responses":statistics.median(lengths),
            "min_valid_responses":min(lengths),"max_valid_responses":max(lengths),
            "duplicates":sum(int(r["duplicate_identity_count"]) for r in group),
            "trial_contamination":sum(int(r["trial_contamination_count"]) for r in group),
            "false_success":sum(int(r["false_success_count"]) for r in group),
            "winner_changes":sum(int(r["prediction_winner_changes"]) for r in group)})
    return result


def beta_provider(service):
    def provider(session_id,games):
        learner=service.db.session(session_id)["learner_id"]; history=service.db.history(learner)
        out={}
        for game in set(games):
            rows=[r for r in history if r["game_type"]==game]
            out[game]={"probability":(1+sum(r["correct"] for r in rows))/(2+len(rows)) if len(rows)>=2 else None,"source":"BETA_BERNOULLI_FORCED_FALLBACK"}
        return out
    return provider


def xgb_only_provider(service):
    """Use the frozen trained model only; Beta is genuinely unavailable."""
    def provider(session_id, games):
        learner = service.db.session(session_id)["learner_id"]
        grade = service.db.learner(learner)["grade"]
        output = {}
        for game in dict.fromkeys(games):
            state = service._state(learner, grade, GAME_TO_SKILL[game], session_id)
            prediction = service.predictor.trained.predict(state, GAME_TO_SKILL[game])
            probability = prediction.get("success_probability")
            output[game] = {
                "probability": probability if prediction.get("valid") else None,
                "source": "TRAINED_ML" if prediction.get("valid") else "ABSTAIN",
                "model_version": prediction.get("model_version"),
                "abstention_reason": prediction.get("abstention_reason"),
            }
        return output
    return provider


def run_corrected_reliability_resumable(output: Path, selected: list[str] | None = None) -> list[dict]:
    """Versioned corrections; preserves all preliminary reliability evidence."""
    root = output / "04_Failure_Simulations" / "CORRECTED_V2"
    root.mkdir(parents=True, exist_ok=True)
    conditions = selected or ["BETA_FAILURE_XGB_ONLY_CORRECTED", "RULE_ONLY_MATCHED_CONTROL",
                              "SIMULTANEOUS_FAILURE_CORRECTED"]
    allowed = {"BETA_FAILURE_XGB_ONLY_CORRECTED", "RULE_ONLY_MATCHED_CONTROL", "SIMULTANEOUS_FAILURE_CORRECTED"}
    if set(conditions) - allowed:
        raise ValueError(f"unknown corrected reliability conditions: {sorted(set(conditions)-allowed)}")
    result_path = root / "CORRECTED_RELIABILITY_RESULTS.csv"
    trace_path = root / "CORRECTED_RELIABILITY_TRACES.jsonl"
    manifest_path = root / "CORRECTED_RELIABILITY_CHECKPOINT.json"
    existing = read_csv_rows(result_path)
    completed = {(r["condition"], r["profile_id"]) for r in existing}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "matched_random_stream": "RULE_ONLY_MATCHED_CONTROL and SIMULTANEOUS_FAILURE_CORRECTED",
        "conditions": {}}
    with trace_path.open("a", encoding="utf-8") as traces:
        for condition in conditions:
            state = manifest["conditions"].setdefault(condition, {"completed_profile_ids": [], "interrupted_attempts": []})
            db = root / f"{condition.lower()}.sqlite"
            approach = "RULE_ONLY" if condition == "RULE_ONLY_MATCHED_CONTROL" else "HYBRID"
            service = Component2Service(db, approach=approach, simulation_fast=True)
            if condition == "BETA_FAILURE_XGB_ONLY_CORRECTED":
                service.v3.prediction_provider = xgb_only_provider(service)
            elif condition == "SIMULTANEOUS_FAILURE_CORRECTED":
                service.v3.prediction_provider = lambda *_: {}
            for profile in profiles():
                key = (condition, profile["profile_id"])
                if key in completed: continue
                previous = state.get("active_profile")
                if previous: state["interrupted_attempts"].append(previous)
                attempt = 1 + sum(1 for x in state["interrupted_attempts"] if x.get("profile_id") == profile["profile_id"])
                learner_id = f"{profile['profile_id']}_{condition}_A{attempt}"
                state["active_profile"] = {"profile_id": profile["profile_id"], "learner_id": learner_id}
                manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
                row = run_session(service, profile, learner_id, condition, traces)
                append_csv(result_path, row); traces.flush(); completed.add(key)
                state["completed_profile_ids"].append(profile["profile_id"]); state["active_profile"] = None
                state["completed_count"] = len(set(state["completed_profile_ids"]))
                state["status"] = "COMPLETE" if state["completed_count"] == 250 else "RUNNING"
                manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    rows = read_csv_rows(result_path)
    write_csv(root / "CORRECTED_RELIABILITY_SUMMARY.csv", summarize(rows, "condition"))
    return rows


def run_r01_corrections(output: Path) -> list[dict]:
    """Rerun only saved sessions proven affected by the pre-fix R01 edge case."""
    root = output / "07_R01_Corrections"
    root.mkdir(parents=True, exist_ok=True)
    affected = [
        ("G5_P46", "PRIMARY_RULE_ONLY", "RULE_ONLY"),
        ("G5_P46", "PRIMARY_HYBRID", "HYBRID"),
        ("G3_P49", "XGB_FAILURE_BETA_AVAILABLE", "HYBRID"),
        ("G3_P49", "BETA_FAILURE_XGB_ROUTE", "HYBRID"),
        ("G3_P49", "SIMULTANEOUS_FAILURE", "HYBRID"),
        ("G2_P48", "RULE_ONLY_MATCHED_CONTROL", "RULE_ONLY"),
    ]
    profile_map = {p["profile_id"]:p for p in profiles()}
    result_path=root/"R01_CORRECTED_RESULTS.csv"; trace_path=root/"R01_CORRECTED_TRACES.jsonl"
    completed={(r["condition"],r["profile_id"]) for r in read_csv_rows(result_path)}
    with trace_path.open("a",encoding="utf-8") as traces:
        for profile_id,condition,approach in affected:
            if (condition,profile_id) in completed: continue
            db=root/f"{condition.lower()}_{profile_id.lower()}.sqlite"
            service=Component2Service(db,approach=approach,simulation_fast=True)
            if condition=="XGB_FAILURE_BETA_AVAILABLE": service.v3.prediction_provider=beta_provider(service)
            elif condition=="SIMULTANEOUS_FAILURE": service.v3.prediction_provider=lambda *_: {}
            row=run_session(service,profile_map[profile_id],f"{profile_id}_{condition}_R01V2",condition,traces)
            append_csv(result_path,row); traces.flush()
    return read_csv_rows(result_path)


def run_r01_v3_explanation_corrections(output: Path) -> list[dict]:
    """Rerun only sessions needing the explicit R06 exception on hard R01 openings."""
    root=output/"07_R01_Corrections/V3_EXPLANATION"; root.mkdir(parents=True,exist_ok=True)
    affected=[
      ("G5_P46","PRIMARY_RULE_ONLY","RULE_ONLY"),("G5_P46","PRIMARY_HYBRID","HYBRID"),
      ("G3_P49","XGB_FAILURE_BETA_AVAILABLE","HYBRID"),("G3_P49","BETA_FAILURE_XGB_ROUTE","HYBRID"),
      ("G3_P49","SIMULTANEOUS_FAILURE","HYBRID"),
      ("G2_P48","RULE_ONLY_MATCHED_CONTROL","RULE_ONLY"),("G3_P47","RULE_ONLY_MATCHED_CONTROL","RULE_ONLY"),
      ("G4_P50","RULE_ONLY_MATCHED_CONTROL","RULE_ONLY"),
      ("G2_P48","SIMULTANEOUS_FAILURE_CORRECTED","HYBRID"),("G3_P47","SIMULTANEOUS_FAILURE_CORRECTED","HYBRID"),
      ("G4_P50","SIMULTANEOUS_FAILURE_CORRECTED","HYBRID"),]
    profile_map={p["profile_id"]:p for p in profiles()}; result_path=root/"R01_V3_RESULTS.csv"; trace_path=root/"R01_V3_TRACES.jsonl"
    completed={(r["condition"],r["profile_id"]) for r in read_csv_rows(result_path)}
    with trace_path.open("a",encoding="utf-8") as traces:
      for profile_id,condition,approach in affected:
        if (condition,profile_id) in completed: continue
        service=Component2Service(root/f"{condition.lower()}_{profile_id.lower()}.sqlite",approach=approach,simulation_fast=True)
        if condition=="XGB_FAILURE_BETA_AVAILABLE": service.v3.prediction_provider=beta_provider(service)
        elif condition in {"SIMULTANEOUS_FAILURE","SIMULTANEOUS_FAILURE_CORRECTED"}: service.v3.prediction_provider=lambda *_: {}
        row=run_session(service,profile_map[profile_id],f"{profile_id}_{condition}_R01V3",condition,traces)
        append_csv(result_path,row); traces.flush()
      returning_key=("RETURNING_RULE_ONLY","G5_P46")
      if returning_key not in {(r["condition"],r["profile_id"]) for r in read_csv_rows(result_path)}:
        profile=profile_map["G5_P46"]; learner_id="G5_P46_PRIMARY_RULE_ONLY_R01V3"
        service=Component2Service(root/"primary_rule_only_g5_p46.sqlite",approach="RULE_ONLY",simulation_fast=True)
        row=run_session(service,profile,learner_id,"RETURNING_RULE_ONLY",traces,returning=True)
        append_csv(result_path,row); traces.flush()
    return read_csv_rows(result_path)


def run_matched_profile_corrections(output: Path) -> list[dict]:
    """Rerun only AREA_CONTRAST profiles affected by pre-fix unordered set iteration."""
    root=output/"04_Failure_Simulations/CORRECTED_V3_MATCHED_PROFILES"; root.mkdir(parents=True,exist_ok=True)
    result_path=root/"MATCHED_PROFILE_RESULTS.csv"; trace_path=root/"MATCHED_PROFILE_TRACES.jsonl"
    sample=[p for p in profiles() if p["profile_type"]=="AREA_CONTRAST"]
    completed={(r["condition"],r["profile_id"]) for r in read_csv_rows(result_path)}
    with trace_path.open("a",encoding="utf-8") as traces:
      for condition,approach in (("RULE_ONLY_MATCHED_CONTROL","RULE_ONLY"),("SIMULTANEOUS_FAILURE_CORRECTED","HYBRID")):
        service=Component2Service(root/f"{condition.lower()}.sqlite",approach=approach,simulation_fast=True)
        if condition=="SIMULTANEOUS_FAILURE_CORRECTED": service.v3.prediction_provider=lambda *_: {}
        for profile in sample:
          if (condition,profile["profile_id"]) in completed: continue
          row=run_session(service,profile,f"{profile['profile_id']}_{condition}_MATCHEDV3",condition,traces)
          append_csv(result_path,row); traces.flush()
    return read_csv_rows(result_path)


def run_sensitivity_profile_corrections(output: Path) -> list[dict]:
    """Rerun only AREA_CONTRAST rows affected by unordered profile construction."""
    root=output/"06_Sensitivity_Analysis/FINAL_BALANCED_V3_PROFILE_CORRECTIONS"; root.mkdir(parents=True,exist_ok=True)
    result_path=root/"SENSITIVITY_PROFILE_CORRECTIONS.csv"; trace_path=root/"SENSITIVITY_PROFILE_CORRECTION_TRACES.jsonl"
    sample=[p for p in profiles() if p["profile_type"]=="AREA_CONTRAST"]
    completed={(r["condition"],r["profile_id"]) for r in read_csv_rows(result_path)}
    with trace_path.open("a",encoding="utf-8") as traces:
      for condition,overrides in sensitivity_packages().items():
        service=Component2Service(root/f"{condition.lower()}.sqlite",approach="HYBRID",policy_overrides=overrides,simulation_fast=True)
        for profile in sample:
          if (condition,profile["profile_id"]) in completed: continue
          row=run_session(service,profile,f"{profile['profile_id']}_{condition}_SENSMATCHV3",condition,traces)
          append_csv(result_path,row); traces.flush()
    return read_csv_rows(result_path)


def run(output: Path, include_sensitivity=True):
    output.mkdir(parents=True,exist_ok=True); ps=profiles()
    write_csv(output/"03_Primary_Simulations/SYNTHETIC_LEARNER_PROFILES.csv",ps)
    config={"seed_basis":20270300,"profiles_per_grade":50,"grades":[1,2,3,4,5],"profile_types":list(PROFILE_TYPES),
            "approaches":["FIXED_SEQUENCE","RULE_ONLY","HYBRID"],"action_dependent":True,
            "common_random_numbers":"profile seed + experiment family + scored step; selected game/tier/item still changes probability",
            "sensitivity_profiles_per_grade":10,"synthetic_not_child_data":True}
    (output/"03_Primary_Simulations/SIMULATION_CONFIGURATION.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    primary=[]; services={}
    trace_path=output/"03_Primary_Simulations/PRIMARY_QUESTION_TRACES.jsonl"; trace_path.parent.mkdir(parents=True,exist_ok=True)
    with trace_path.open("w",encoding="utf-8") as traces:
        for approach in ("FIXED_SEQUENCE","RULE_ONLY","HYBRID"):
            db=output/"03_Primary_Simulations"/f"primary_{approach.lower()}.sqlite"; db.unlink(missing_ok=True)
            service=Component2Service(db,approach=approach,simulation_fast=True); services[approach]=service
            for p in ps: primary.append(run_session(service,p,f"{p['profile_id']}_{approach}",f"PRIMARY_{approach}",traces))
    write_csv(output/"03_Primary_Simulations/PRIMARY_SESSION_RESULTS.csv",primary)
    comparison=summarize(primary); write_csv(output/"03_Primary_Simulations/PRIMARY_POLICY_COMPARISON.csv",comparison)

    ablation=[]
    db=output/"03_Primary_Simulations"/"fixed_priority_ablation.sqlite"; db.unlink(missing_ok=True)
    ablation_service=Component2Service(db,approach="FIXED_PRIORITY_ABLATION",simulation_fast=True)
    for p in ps:
        ablation.append(run_session(ablation_service,p,f"{p['profile_id']}_FIXED_PRIORITY_ABLATION","ABLATION_FIXED_PRIORITY"))
    write_csv(output/"03_Primary_Simulations/FIXED_PRIORITY_ABLATION_RESULTS.csv",ablation)

    # Reliability: actual XGB/Beta route, forced XGB->Beta, and simultaneous failure.
    failure=[]
    failure_trace=output/"04_Failure_Simulations/FAILURE_QUESTION_TRACES.jsonl"; failure_trace.parent.mkdir(parents=True,exist_ok=True)
    with failure_trace.open("w",encoding="utf-8") as traces:
        for condition in ("XGB_FAILURE_BETA_AVAILABLE","BETA_FAILURE_XGB_ROUTE","SIMULTANEOUS_FAILURE"):
            db=output/"04_Failure_Simulations"/f"{condition.lower()}.sqlite"; db.parent.mkdir(parents=True,exist_ok=True); db.unlink(missing_ok=True)
            if condition=="SIMULTANEOUS_FAILURE": provider=lambda *_: {}
            else: provider=None
            service=Component2Service(db,approach="HYBRID",prediction_provider=provider,simulation_fast=True)
            if condition=="XGB_FAILURE_BETA_AVAILABLE": service.v3.prediction_provider=beta_provider(service)
            for p in ps: failure.append(run_session(service,p,f"{p['profile_id']}_{condition}",condition,traces))
    write_csv(output/"04_Failure_Simulations/FAILURE_SIMULATION_RESULTS.csv",failure)
    write_csv(output/"04_Failure_Simulations/PREDICTOR_USAGE_SUMMARY.csv",summarize(failure,"condition"))

    # Returning learners use the persisted rule-only primary histories.
    returning=[]; service=services["RULE_ONLY"]
    returning_trace=output/"05_Returning_Learners/RETURNING_QUESTION_TRACES.jsonl"; returning_trace.parent.mkdir(parents=True,exist_ok=True)
    with returning_trace.open("w",encoding="utf-8") as traces:
        for p in ps: returning.append(run_session(service,p,f"{p['profile_id']}_RULE_ONLY","RETURNING_RULE_ONLY",traces,returning=True))
    write_csv(output/"05_Returning_Learners/RETURNING_LEARNER_RESULTS.csv",returning)

    sensitivity=[]
    if include_sensitivity:
        sensitivity_profiles=[p for p in ps if int(p["profile_id"].split("P")[1]) <= 10]
        packages={
            "PREREQ_1":{"prerequisite_observations":1},"BASELINE":{},
            "BASE3_WINDOW3_CAP36":{"base_observations_per_game":3,"classification_window":3,"maximum_valid_scored_responses":36},
            "REPETITION_1":{"maximum_consecutive_game_issuances":1},"REPETITION_3":{"maximum_consecutive_game_issuances":3},
            "TARGET_055":{"prediction_target":.55},"TARGET_075":{"prediction_target":.75},
            "WINDOW_1":{"classification_window":1},"PREDICTION_ACTIVATION_11":{"prediction_activation_prior_interactions":11},
            "NON_PROGRESSIVE":{"progression_mode":"NON_PROGRESSIVE"},
        }
        sensitivity_trace=output/"06_Sensitivity_Analysis/SENSITIVITY_QUESTION_TRACES.jsonl"; sensitivity_trace.parent.mkdir(parents=True,exist_ok=True)
        with sensitivity_trace.open("w",encoding="utf-8") as traces:
            for name,overrides in packages.items():
                db=output/"06_Sensitivity_Analysis"/f"{name.lower()}.sqlite"; db.parent.mkdir(parents=True,exist_ok=True); db.unlink(missing_ok=True)
                service=Component2Service(db,approach="RULE_ONLY" if name not in {"TARGET_055","TARGET_075","PREDICTION_ACTIVATION_11"} else "HYBRID",policy_overrides=overrides,simulation_fast=True)
                for p in sensitivity_profiles: sensitivity.append(run_session(service,p,f"{p['profile_id']}_{name}",name,traces))
        write_csv(output/"06_Sensitivity_Analysis/SENSITIVITY_RESULTS.csv",sensitivity)
    return {"primary":primary,"comparison":comparison,"ablation":ablation,"failure":failure,"returning":returning,"sensitivity":sensitivity}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--output",type=Path,required=True); parser.add_argument("--skip-sensitivity",action="store_true")
    parser.add_argument("--experiment", choices=("all", "sensitivity", "corrected-reliability", "r01-corrections", "r01-v3-corrections", "matched-profile-corrections", "sensitivity-profile-corrections"), default="all")
    parser.add_argument("--config", action="append", help="Sensitivity configuration; repeat to select several")
    args=parser.parse_args()
    if args.experiment == "sensitivity":
        rows = run_sensitivity_resumable(args.output, args.config)
        print(json.dumps({"sensitivity_rows": len(rows)}, indent=2))
    elif args.experiment == "corrected-reliability":
        rows = run_corrected_reliability_resumable(args.output, args.config)
        print(json.dumps({"corrected_reliability_rows": len(rows)}, indent=2))
    elif args.experiment == "r01-corrections":
        rows = run_r01_corrections(args.output)
        print(json.dumps({"r01_corrected_rows": len(rows)}, indent=2))
    elif args.experiment == "r01-v3-corrections":
        rows = run_r01_v3_explanation_corrections(args.output)
        print(json.dumps({"r01_v3_corrected_rows": len(rows)}, indent=2))
    elif args.experiment == "matched-profile-corrections":
        rows = run_matched_profile_corrections(args.output)
        print(json.dumps({"matched_profile_corrected_rows": len(rows)}, indent=2))
    elif args.experiment == "sensitivity-profile-corrections":
        rows = run_sensitivity_profile_corrections(args.output)
        print(json.dumps({"sensitivity_profile_corrected_rows": len(rows)}, indent=2))
    else:
        result=run(args.output,not args.skip_sensitivity)
        print(json.dumps({k:len(v) for k,v in result.items()},indent=2))
