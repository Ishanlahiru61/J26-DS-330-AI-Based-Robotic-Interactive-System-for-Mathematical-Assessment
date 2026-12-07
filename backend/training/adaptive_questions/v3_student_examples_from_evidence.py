"""Extract ten readable demonstrations from completed V3 runtime evidence.

This utility does not simulate learners or change a database. It selects immutable
sessions from FINAL_EXPERIMENT_LEDGER.csv and their recorded JSONL traces.
"""
from __future__ import annotations

import argparse, csv, json, re
from collections import defaultdict
from pathlib import Path

CASES = [
    ("ST001", 1, "G1_P01", "PRIMARY_HYBRID", "Consistently strong"),
    ("ST002", 1, "G1_P21", "PRIMARY_HYBRID", "Specific game weakness (recorded profile: Comparison)"),
    ("ST003", 2, "G2_P11", "PRIMARY_HYBRID", "Average performance"),
    ("ST004", 2, "G2_P16", "PRIMARY_HYBRID", "Inconsistent performance"),
    ("ST005", 3, "G3_P28", "PRIMARY_HYBRID", "Area contrast: strong Number Sense, weak Multiplicative reasoning"),
    ("ST006", 3, "G3_P31", "PRIMARY_HYBRID", "Improving performance"),
    ("ST007", 4, "G4_P06", "PRIMARY_HYBRID", "Consistently weak"),
    ("ST008", 4, "G4_P02", "PRIMARY_HYBRID", "Strong learner with a recorded incorrect Tier B response"),
    ("ST009", 5, "G5_P01", "RETURNING_RULE_ONLY", "Returning learner with persisted history"),
    ("ST010", 5, "G5_P01", "SIMULTANEOUS_FAILURE", "Both prediction mechanisms unavailable"),
]

def expected(prompt: str, identity: list) -> int | None:
    nums = [int(x) for x in re.findall(r"\d+", prompt)]
    if not nums: return None
    if prompt.startswith("Place "): return nums[0]
    if "bigger" in prompt: return max(nums)
    if "between" in prompt: return (nums[-2] + nums[-1]) // 2
    if "tens" in prompt: return nums[-1] // 10
    if "ones" in prompt: return nums[-1] % 10
    if prompt.startswith("Add "): return nums[0] + nums[1]
    if prompt.startswith("Subtract "): return nums[0] - nums[1]
    if prompt.startswith("Multiply "): return nums[0] * nums[1]
    if prompt.startswith("Divide "): return nums[0] // nums[1]
    return None

def robot(prompt: str, game: str) -> dict:
    nums = [int(x) for x in re.findall(r"\d+", prompt)]
    if game == "PLACE_VALUE" and nums:
        nums = [nums[-1] // 10, nums[-1] % 10]
    return {"voice_instruction_text": prompt, "numbered_cubes": nums[:1] if game == "COUNTING" else nums[-2:],
            "placement_zones": ["left"] if game == "COUNTING" else ["left", "right"],
            "robot_action": "PRESENT_NUMBERED_CUBES"}

def classify(values: list[int]) -> str:
    if len(values) < 2: return "INSUFFICIENT"
    a = values[-2:]
    return "STRONG" if sum(a)==2 else "WEAK" if sum(a)==0 else "INCONSISTENT"

def main() -> None:
    ap=argparse.ArgumentParser(); ap.add_argument("--evidence-root", required=True); ap.add_argument("--output", required=True)
    a=ap.parse_args(); root=Path(a.evidence_root); out=Path(a.output); out.mkdir(parents=True, exist_ok=True)
    ledger=list(csv.DictReader((root/"FINAL_EXPERIMENT_LEDGER.csv").open(encoding="utf-8-sig")))
    sessions={}
    for sid,grade,pid,cfg,label in CASES:
        row=next(x for x in ledger if x["profile_id"]==pid and x["configuration"]==cfg and x["evidence_status"]=="SELECTED")
        sessions[row["session_id"]]=(sid,grade,pid,cfg,label,row)
    traces=defaultdict(list)
    for path in (root/"FINAL_EVALUATION").rglob("*.jsonl"):
        with path.open(encoding="utf-8") as f:
            for line in f:
                rec=json.loads(line); sess=rec.get("session_id")
                if sess in sessions: traces[sess].append(rec)
    fields=["student_id","grade","session_id","step","phase","assessment_stage","game","tier","question","robot_inputs","placement_zones","expected_answer","student_answer","outcome","performance_state","rule_ids","selection_reason","prediction_source","remaining_obligations"]
    rows=[]; public=[]; summaries=[]; profiles=[]
    for sess,(sid,grade,pid,cfg,label,lr) in sessions.items():
        hist=defaultdict(list); seen=set(); correct=incorrect=trial=0; games=set(); pred=defaultdict(int)
        ordered=sorted(traces[sess], key=lambda x:x.get("issuance_index",0))
        for i,t in enumerate(ordered,1):
            phase="trial" if t.get("is_trial") else "scored"; game=t["game_type"]; prompt=t["prompt"]; exp=expected(prompt,t.get("canonical_identity",[])); outcome=t.get("simulated_outcome","")
            ans=exp if outcome in {"CORRECT","TRIAL_COMPLETED"} else (exp+1 if exp is not None and outcome=="INCORRECT" else "")
            if phase=="trial": trial+=1
            else:
                games.add(game); seen.add(json.dumps(t.get("canonical_identity"),sort_keys=True))
                if outcome=="CORRECT": correct+=1
                if outcome=="INCORRECT": incorrect+=1
                if t.get("tier")=="Tier A" and outcome in {"CORRECT","INCORRECT"}: hist[game].append(int(outcome=="CORRECT"))
            state=classify(hist[game]); rb=robot(prompt,game); src=t.get("prediction_source") or "NOT_APPLICABLE"; pred[src]+=1
            reason=t.get("reason_code",""); stage="TRIAL" if phase=="trial" else ("BREADTH" if "COVERAGE" in reason or "OPENING" in reason else "CONFIRMATION" if "CONFIRMATION" in reason else "FOLLOW_UP")
            rows.append({"student_id":sid,"grade":grade,"session_id":sess,"step":i,"phase":phase,"assessment_stage":stage,"game":game,"tier":t.get("tier"),"question":prompt,"robot_inputs":json.dumps(rb["numbered_cubes"]),"placement_zones":json.dumps(rb["placement_zones"]),"expected_answer":exp,"student_answer":ans,"outcome":outcome,"performance_state":state,"rule_ids":"R00" if phase=="trial" else reason.split("_")[0],"selection_reason":reason,"prediction_source":src,"remaining_obligations":t.get("obligation_id","")})
            public.append({"student_id":sid,"session_id":sess,"step":i,"task_id":f"{sess}:{i}",**rb})
        summaries.append({"student_id":sid,"grade":grade,"profile":label,"source_profile":pid,"configuration":cfg,"session_id":sess,"trial_questions":trial,"scored_issuances":lr["scored_issuances"],"valid_scored_responses":lr["valid_scored_responses"],"correct":correct,"incorrect":incorrect,"games_assessed":";".join(sorted(games)),"duplicate_question_count":max(0,int(lr["scored_issuances"])-len(seen)),"prediction_sources":json.dumps(dict(pred),sort_keys=True),"final_status":lr["engine_status"]})
        profiles.append({"student_id":sid,"grade":grade,"description":label,"source_profile_id":pid,"source_configuration":cfg,"source_session_id":sess,"synthetic":True})
    with (out/"SAMPLE_10_STUDENT_QUESTIONS.csv").open("w",newline="",encoding="utf-8-sig") as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    with (out/"SAMPLE_10_STUDENT_SUMMARY.csv").open("w",newline="",encoding="utf-8-sig") as f: w=csv.DictWriter(f,fieldnames=summaries[0]); w.writeheader(); w.writerows(summaries)
    (out/"SAMPLE_10_STUDENT_PROFILES.json").write_text(json.dumps(profiles,indent=2),encoding="utf-8")
    with (out/"SAMPLE_10_STUDENT_TRACES.jsonl").open("w",encoding="utf-8") as f:
        for sess in sessions:
            for t in sorted(traces[sess],key=lambda x:x.get("issuance_index",0)): f.write(json.dumps({"student_id":sessions[sess][0],**t},sort_keys=True)+"\n")
    with (out/"SAMPLE_10_STUDENT_PUBLIC_ROBOT_PAYLOADS.jsonl").open("w",encoding="utf-8") as f:
        for p in public: f.write(json.dumps(p,sort_keys=True)+"\n")
    md=["# Ten C2 Student Demonstrations","","These are aliases over completed synthetic runtime sessions. No new simulation was run. Expected answers are research-only; the public payload file excludes them.",""]
    for s in summaries:
        md += [f"## {s['student_id']} - Grade {s['grade']}","",f"Profile: {s['profile']} (source `{s['source_profile']}`, `{s['configuration']}`). Session `{s['session_id']}`. Trials {s['trial_questions']}; scored {s['scored_issuances']}; valid {s['valid_scored_responses']}; correct {s['correct']}; incorrect {s['incorrect']}; status **{s['final_status']}**.","", "| Step | Phase | Game | Tier | Question | Outcome | Reason |","|---:|---|---|---|---|---|---|"]
        for r in [x for x in rows if x["student_id"]==s["student_id"]]: md.append(f"| {r['step']} | {r['phase']} | {r['game']} | {r['tier']} | {r['question']} | {r['outcome']} | {r['selection_reason']} |")
        md.append("")
    (out/"SAMPLE_10_STUDENT_ASSESSMENTS.md").write_text("\n".join(md),encoding="utf-8")
    print(f"Extracted {len(rows)} recorded questions across {len(summaries)} sessions to {out}")

if __name__ == "__main__": main()
