"""Authoritative, explainable R00-R11 planner for the isolated V3 implementation."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..domain.v3_questions import QuestionSpec, pools_for_grade, spec_by_identity
from .coverage import GAME_ORDER, GAME_TO_AREA, GAME_TO_SKILL, AREA_IDS

POLICY_PATH = Path(__file__).parents[1] / "config" / "v3_policy.json"

TIER_A_GRADES = {
    "COUNTING": range(1,6), "COMPARISON": range(1,6), "ORDERING": range(1,6),
    "PLACE_VALUE": range(2,6), "ADDITION": range(1,6), "SUBTRACTION": range(1,6),
    "MULTIPLICATION": range(3,6), "DIVISION": range(3,6),
}
TIER_B_GRADES = {
    "COUNTING": range(1,6), "COMPARISON": range(1,6), "ORDERING": range(2,6),
    "PLACE_VALUE": range(2,6), "ADDITION": range(2,6), "SUBTRACTION": range(2,6),
    "MULTIPLICATION": range(5,6), "DIVISION": range(4,6),
}
PREREQUISITE = {
    "COMPARISON":"COUNTING", "ORDERING":"COUNTING", "ADDITION":"COUNTING",
    "SUBTRACTION":"COUNTING", "MULTIPLICATION":"COUNTING", "DIVISION":"MULTIPLICATION",
}


def load_v3_policy(overrides: dict | None = None) -> dict:
    value = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    value.update(overrides or {})
    return value


def classify(outcomes: list[int], window: int = 2) -> str:
    recent = outcomes[-window:]
    if len(recent) < window: return "INSUFFICIENT"
    if all(recent): return "STRONG"
    if not any(recent): return "WEAK"
    return "INCONSISTENT"


@dataclass
class Candidate:
    game: str
    tier: str
    priority: int
    obligation_id: str
    reason_code: str
    spec: QuestionSpec
    progression_reason: str
    no_alternative_exception: bool = False


class V3Planner:
    def __init__(self, db, catalog: list[dict], *, approach: str = "HYBRID", overrides: dict | None = None,
                 prediction_provider: Callable[[str, list[str]], dict[str, dict]] | None = None):
        self.db = db
        self.catalog = catalog
        self.approach = approach.upper()
        self.config = load_v3_policy(overrides)
        self.prediction_provider = prediction_provider
        self.activity = {}
        for row in catalog:
            if str(row.get("active", "true")).lower() in {"true","1","yes"}:
                self.activity.setdefault((row["game_type"], row["tier"]), row)

    def applicable_games(self, grade: int) -> list[str]:
        return [g for g in GAME_ORDER if grade in TIER_A_GRADES[g] and (g,"Tier A") in self.activity]

    def fixed_sequence(self, grade: int) -> list[tuple[str, str]]:
        """Predetermined grade schedule; no performance-derived obligations."""
        games = self.applicable_games(grade)
        schedule = [(game, "Tier A") for game in games for _ in range(2)]
        for area in dict.fromkeys(GAME_TO_AREA[game] for game in games):
            eligible = [game for game in games if GAME_TO_AREA[game] == area
                        and grade in TIER_B_GRADES[game] and (game, "Tier B") in self.activity]
            if eligible:
                schedule.append((eligible[0], "Tier B"))
        return schedule

    def _events(self, learner_id: str, session_id: str | None = None, tier: str | None = None) -> list[dict]:
        rows = self.db.history(learner_id, session_id)
        return [r for r in rows if tier is None or r["tier"] == tier]

    def classifications(self, learner_id: str, session_id: str) -> dict[str,str]:
        by = defaultdict(list)
        for row in self._events(learner_id, session_id, "Tier A"):
            by[row["game_type"]].append(row["correct"])
        return {g:classify(by[g], int(self.config["classification_window"])) for g in GAME_ORDER}

    def historical_risk(self, learner_id: str, session_id: str) -> set[str]:
        current_ids = {r["event_id"] for r in self._events(learner_id, session_id)}
        by = defaultdict(list)
        for row in self._events(learner_id, None, "Tier A"):
            if row["event_id"] not in current_ids:
                by[row["game_type"]].append(row["correct"])
        return {g for g, values in by.items() if classify(values, int(self.config["classification_window"])) in {"WEAK","INCONSISTENT"}}

    def downgrade_active(self, learner_id: str, game: str) -> bool:
        history = [r for r in self._events(learner_id) if r["game_type"] == game]
        failures = [i for i,r in enumerate(history) if r["tier"] == "Tier B" and r["correct"] == 0]
        if not failures: return False
        after = [r for r in history[failures[-1]+1:] if r["tier"] == "Tier A"]
        recovered = any(after[i - 1]["correct"] == after[i]["correct"] == 1 for i in range(1, len(after)))
        return not recovered

    def _valid_tier_a_counts(self, learner_id: str, session_id: str | None) -> Counter:
        return Counter(r["game_type"] for r in self._events(learner_id, session_id, "Tier A"))

    def _last_outcome(self, session_id: str, game: str) -> tuple[int | None, tuple[int,...] | None]:
        rows = [r for r in self.db.v3_issuances(session_id, scored_only=True) if r["game_type"] == game and r["validation_status"] == "VALID"]
        if not rows: return None, None
        row = rows[-1]; payload = json.loads(row["recommendation_payload"])
        difficulty = payload.get("question_difficulty")
        return row["correct"], tuple(difficulty) if difficulty is not None else None

    def _select_spec(self, grade: int, session_id: str, game: str, tier: str) -> tuple[QuestionSpec | None,str,list[str]]:
        used = self.db.v3_used_identity_keys(session_id)
        legal = [s for s in pools_for_grade(grade).get((game,tier), []) if s.identity_key not in used]
        rejected = sorted(used & {s.identity_key for s in pools_for_grade(grade).get((game,tier), [])})
        if not legal: return None, "ALL_IDENTITIES_EXHAUSTED", rejected
        outcome, previous = self._last_outcome(session_id, game)
        legal.sort(key=lambda s:(s.difficulty,s.identity_key))
        if self.config.get("progression_mode") == "NON_PROGRESSIVE":
            return legal[0], "NON_PROGRESSIVE_ABLATION_FIRST_UNUSED", rejected
        if outcome == 1 and previous is not None:
            harder = [s for s in legal if s.difficulty > previous]
            if harder: return harder[0], "HARDER_AFTER_CORRECT", rejected
            return legal[-1], "HARDEST_REMAINING_NO_HARDER_AVAILABLE", rejected
        if outcome == 0 and previous is not None:
            lower = [s for s in legal if s.difficulty <= previous]
            if lower: return lower[-1], "EQUIVALENT_OR_LOWER_AFTER_INCORRECT", rejected
            return legal[0], "LOWEST_REMAINING_AFTER_INCORRECT", rejected
        return legal[0], "DETERMINISTIC_FIRST_UNUSED", rejected

    def _sync_obligations(self, learner: dict, session_id: str) -> tuple[dict,list[dict]]:
        state = self.db.v3_state(session_id)
        obligations = state["obligations"]
        if obligations:
            consumed_ids = set()
            for row in self.db.v3_issuances(session_id, scored_only=True):
                if row["validation_status"] == "VALID":
                    oid = json.loads(row["recommendation_payload"]).get("obligation_id")
                    if oid: consumed_ids.add(oid)
            changed = False
            for item in obligations:
                if item["id"] in consumed_ids and item["status"] == "OUTSTANDING":
                    item["status"] = "CONSUMED"; changed = True
            if changed: self.db.update_v3_state(session_id, obligations=obligations)
        counts = self._valid_tier_a_counts(learner["learner_id"], session_id)
        applicable = self.applicable_games(learner["grade"])
        base = int(self.config["base_observations_per_game"])
        if not state["stage3_initialized"] and applicable and all(counts[g] >= base for g in applicable):
            classes = self.classifications(learner["learner_id"], session_id)
            obligations = []
            for game in applicable:
                if classes[game] in {"WEAK","INCONSISTENT"}:
                    obligations.append({"id":f"REASSESS:{game}","type":"TIER_A_REASSESSMENT","game":game,"classification":classes[game],"status":"OUTSTANDING"})
            for area in dict.fromkeys(GAME_TO_AREA[g] for g in applicable):
                ready = [g for g in applicable if GAME_TO_AREA[g] == area and classes[g] == "STRONG"
                         and learner["grade"] in TIER_B_GRADES[g] and (g,"Tier B") in self.activity
                         and not self.downgrade_active(learner["learner_id"], g)]
                if ready:
                    obligations.append({"id":f"PROBE:{area}","type":"TIER_B_AREA_PROBE","area":area,"ready_games":ready,"status":"OUTSTANDING"})
            self.db.update_v3_state(session_id, stage3_initialized=True, obligations=obligations)
            state = self.db.v3_state(session_id)
        return state, obligations

    def status(self, learner: dict, session_id: str) -> dict:
        if self.approach == "FIXED_SEQUENCE":
            state = self.db.v3_state(session_id)
            applicable = self.applicable_games(learner["grade"])
            counts = self._valid_tier_a_counts(learner["learner_id"], session_id)
            valid = len(self._events(learner["learner_id"], session_id))
            issuances = len(self.db.v3_issuances(session_id, scored_only=True))
            schedule = self.fixed_sequence(learner["grade"])
            familiarized = bool(state["demonstration_completed"] and state["instruction_acknowledged"]
                                and state["trial_index"] >= int(self.config["trial_count"]))
            if state["supervisor_stop_reason"]:
                stored = state["supervisor_stop_reason"]
                code = "STOPPED_INCOMPLETE_EVIDENCE" if stored.startswith("INCOMPLETE:") else "STOPPED_SAFETY"
                reason = stored.split(":", 1)[1] if stored.startswith("INCOMPLETE:") else stored
            elif familiarized and issuances >= len(schedule):
                code, reason = "COMPLETE", "PREDETERMINED_FIXED_SEQUENCE_FINISHED"
            elif issuances >= int(self.config["maximum_scored_task_issuances"]):
                code, reason = "STOPPED_INCOMPLETE_EVIDENCE", "MAXIMUM_SCORED_ISSUANCES_BEFORE_FIXED_SEQUENCE_FINISHED"
            else:
                code, reason = "IN_PROGRESS", None
            missing = [{"game_type": game, "observed": counts[game], "required": 2}
                       for game in applicable if counts[game] < 2]
            return {"status": code, "stopping_reason": reason, "policy_version": self.config["policy_id"],
                    "phase": "FIXED_SEQUENCE", "demonstration_completed": bool(state["demonstration_completed"]),
                    "instruction_acknowledged": bool(state["instruction_acknowledged"]),
                    "familiarization_complete": familiarized, "repeat_familiarization": bool(state["repeat_familiarization"]),
                    "trial_count_completed": state["trial_index"], "trial_count_required": int(self.config["trial_count"]),
                    "total_valid_interactions": valid, "scored_task_issuances": issuances,
                    "maximum_valid_scored_responses": int(self.config["maximum_valid_scored_responses"]),
                    "maximum_scored_task_issuances": int(self.config["maximum_scored_task_issuances"]),
                    "fixed_sequence_length": len(schedule), "fixed_sequence_position": min(issuances, len(schedule)),
                    "applicable_games": applicable, "missing_base_observations": missing,
                    "outstanding_obligations": [], "all_obligations": [],
                    "classifications": self.classifications(learner["learner_id"], session_id),
                    "overall_time_cap_minutes": None}
        state, obligations = self._sync_obligations(learner, session_id)
        applicable = self.applicable_games(learner["grade"])
        counts = self._valid_tier_a_counts(learner["learner_id"], session_id)
        valid = len(self._events(learner["learner_id"], session_id))
        issuances = len(self.db.v3_issuances(session_id, scored_only=True))
        missing_base = [{"game_type":g,"observed":counts[g],"required":int(self.config["base_observations_per_game"])} for g in applicable if counts[g] < int(self.config["base_observations_per_game"])]
        outstanding = [o for o in obligations if o["status"] == "OUTSTANDING"]
        intro_complete = bool(state["demonstration_completed"] and state["instruction_acknowledged"])
        trials_complete = state["trial_index"] >= int(self.config["trial_count"])
        success = intro_complete and trials_complete and state["stage3_initialized"] and not missing_base and not outstanding
        if state["supervisor_stop_reason"]:
            stored = state["supervisor_stop_reason"]
            if stored.startswith("INCOMPLETE:"):
                code, reason = "STOPPED_INCOMPLETE_EVIDENCE", stored.split(":",1)[1]
            else:
                code, reason = "STOPPED_SAFETY", stored
        elif success:
            code, reason = "COMPLETE", "ALL_INITIALIZED_OBLIGATIONS_CONSUMED"
        elif valid >= int(self.config["maximum_valid_scored_responses"]):
            code, reason = "STOPPED_INCOMPLETE_EVIDENCE", "MAXIMUM_VALID_RESPONSES_WITH_OUTSTANDING_OBLIGATIONS"
        elif issuances >= int(self.config["maximum_scored_task_issuances"]):
            code, reason = "STOPPED_INCOMPLETE_EVIDENCE", "MAXIMUM_SCORED_ISSUANCES_WITH_OUTSTANDING_OBLIGATIONS"
        else:
            code, reason = "IN_PROGRESS", None
        return {"status":code,"stopping_reason":reason,"policy_version":self.config["policy_id"],
                "phase":("DEMONSTRATION" if not state["demonstration_completed"] else
                         "INSTRUCTION" if not state["instruction_acknowledged"] else
                         "TRIAL" if not trials_complete else ("STAGE_3" if state["stage3_initialized"] else "BASE_COVERAGE")),
                "demonstration_completed":bool(state["demonstration_completed"]),
                "instruction_acknowledged":bool(state["instruction_acknowledged"]),
                "familiarization_complete":bool(intro_complete and trials_complete),
                "repeat_familiarization":bool(state["repeat_familiarization"]),
                "trial_count_completed":state["trial_index"],"trial_count_required":int(self.config["trial_count"]),
                "total_valid_interactions":valid,"scored_task_issuances":issuances,
                "maximum_valid_scored_responses":int(self.config["maximum_valid_scored_responses"]),
                "maximum_scored_task_issuances":int(self.config["maximum_scored_task_issuances"]),
                "applicable_games":applicable,"missing_base_observations":missing_base,
                "outstanding_obligations":outstanding,"all_obligations":obligations,
                "classifications":self.classifications(learner["learner_id"], session_id),
                "overall_time_cap_minutes":None}

    def trial(self, learner: dict, session_id: str) -> tuple[QuestionSpec,dict] | None:
        state = self.db.v3_state(session_id); index = int(state["trial_index"])
        if not state["demonstration_completed"] or not state["instruction_acknowledged"]: return None
        if index >= int(self.config["trial_count"]): return None
        item = self.config["trial_questions"][index]
        spec = spec_by_identity(learner["grade"], tuple(item["identity"]))
        recommendation = self._recommendation_base(learner, session_id, spec, "TRIAL", f"TRIAL:{index+1}", "R00_TRIAL_ISOLATION")
        recommendation.update({"is_trial":True,"trial_number":index+1,"one_time_instruction":None,
                               "decision_type":"TRIAL","rule_ids":["R00","R11"],"assessment_status":self.status(learner,session_id)})
        return spec, recommendation

    def _recommendation_base(self, learner: dict, session_id: str, spec: QuestionSpec, mode: str, obligation: str, reason: str) -> dict:
        row = self.activity.get((spec.game_type,spec.tier), {})
        return {"learner_id":learner["learner_id"],"session_id":session_id,
                "recommended_activity_id":row.get("activity_id",f"V3_{spec.game_type}_{spec.tier[-1]}"),
                "activity_name":row.get("activity_name",spec.game_type.title()),"game_type":spec.game_type,
                "area":GAME_TO_AREA[spec.game_type],"area_id":AREA_IDS[GAME_TO_AREA[spec.game_type]],
                "project_skill":GAME_TO_SKILL[spec.game_type],"tier":spec.tier,"recommendation_mode":mode,
                "reason_code":reason,"policy_transition_reason":reason,"policy_version":self.config["policy_id"],
                "obligation_id":obligation,"canonical_identity":list(spec.identity),"canonical_identity_key":spec.identity_key,
                "question_difficulty":list(spec.difficulty),"grade":learner["grade"],"curriculum_eligible":True,
                "fallback_level":None,"abstained":False,"abstention_reason":None,"predicted_probability":None,
                "model_version":None,"research_model_version":None,"model_support_status":"NOT_INVOKED",
                "history_count":len(self._events(learner["learner_id"])),"catalog_version":"c2_eight_game_catalog_v2"}

    def _candidate_specs(self, learner: dict, session_id: str) -> tuple[list[Candidate],list[dict],str]:
        lid, grade = learner["learner_id"], learner["grade"]
        applicable = self.applicable_games(grade); counts = self._valid_tier_a_counts(lid, session_id)
        prior_counts = self._valid_tier_a_counts(lid, None); current = defaultdict(list)
        for r in self._events(lid, session_id, "Tier A"): current[r["game_type"]].append(r["correct"])
        historical = self.historical_risk(lid, session_id); classes = self.classifications(lid, session_id)
        excluded, raw = [], []
        base = int(self.config["base_observations_per_game"]); prereq_n = int(self.config["prerequisite_observations"])
        state, obligations = self._sync_obligations(learner, session_id)
        # R01 is a hard opening obligation, not merely the first preference.
        # Invalid and unanswered issuances do not satisfy it, so no other game
        # becomes eligible until the learner has one valid scored response.
        if not self._events(lid):
            if ("COUNTING", "Tier A") not in self.activity:
                return [], [{"game_type":"COUNTING", "tier":"Tier A", "reason":"NO_ACTIVE_ACTIVITY"}], "NO_ELIGIBLE_CANDIDATE"
            spec, progression, rejected = self._select_spec(grade, session_id, "COUNTING", "Tier A")
            if spec is None:
                return [], [{"game_type":"COUNTING", "tier":"Tier A", "reason":progression,
                             "rejected_identity_keys":rejected}], "ALL_IDENTITIES_EXHAUSTED"
            opening_candidate = Candidate("COUNTING", "Tier A", 1, "OPENING:COUNTING",
                                          "R01_NEW_LEARNER_COUNTING_OPENING", spec, progression)
            issued = self.db.v3_issuances(session_id, scored_only=True)
            limit = int(self.config["maximum_consecutive_game_issuances"])
            consecutive = 0
            for row in reversed(issued):
                if row["game_type"] != "COUNTING": break
                consecutive += 1
            if consecutive >= limit:
                opening_candidate.no_alternative_exception = True
            return [opening_candidate], [], ""
        if not state["stage3_initialized"]:
            unseen = [g for g in applicable if counts[g] == 0]
            # A blocked unseen game creates a prerequisite-unlock priority candidate.
            needed = []
            for game in unseen:
                prereq = PREREQUISITE.get(game)
                if prereq and prior_counts[prereq] < prereq_n and prereq in applicable:
                    needed.append(prereq)
            for game in dict.fromkeys(needed):
                parent = PREREQUISITE.get(game)
                if not parent or prior_counts[parent] >= prereq_n:
                    opening = len(self._events(lid)) == 0 and game == "COUNTING"
                    raw.append((game,"Tier A",1,f"PREREQUISITE:{game}","R01_NEW_LEARNER_COUNTING_OPENING" if opening else "R07_PREREQUISITE_UNLOCK"))
                else:
                    excluded.append({"game_type":game,"tier":"Tier A","reason":"PREREQUISITE_CHAIN_NOT_MET"})
            for game in unseen:
                prereq = PREREQUISITE.get(game)
                if not prereq or prior_counts[prereq] >= prereq_n:
                    raw.append((game,"Tier A",2,f"COVERAGE_1:{game}","R07_UNSEEN_COVERAGE"))
                else: excluded.append({"game_type":game,"tier":"Tier A","reason":"PREREQUISITE_NOT_MET"})
            if not unseen:
                for game in applicable:
                    if counts[game] < base:
                        latest = current[game][-1] if current[game] else None
                        priority, reason = (3,"R07_CURRENT_INCORRECT_CONFIRMATION") if latest == 0 else ((4,"R07_HISTORICAL_RISK_CONFIRMATION") if game in historical else (5,"R07_REMAINING_BASE_COVERAGE"))
                        raw.append((game,"Tier A",priority,f"COVERAGE_2:{game}",reason))
        else:
            for item in obligations:
                if item["status"] != "OUTSTANDING": continue
                if item["type"] == "TIER_A_REASSESSMENT":
                    p = 6 if item["classification"] == "INCONSISTENT" else 7
                    raw.append((item["game"],"Tier A",p,item["id"],f"R07_{item['classification']}_REASSESSMENT"))
                else:
                    for game in item["ready_games"]:
                        if self.downgrade_active(lid, game):
                            excluded.append({"game_type":game,"tier":"Tier B","reason":"PERSISTENT_DOWNGRADE"}); continue
                        if any(r["game_type"] == game and r["tier"] == "Tier B" for r in self._events(lid, session_id)):
                            excluded.append({"game_type":game,"tier":"Tier B","reason":"NO_SAME_SESSION_TIER_B_RETRY"}); continue
                        raw.append((game,"Tier B",8,item["id"],"R07_STRONG_AREA_TIER_B"))
        candidates = []
        for game,tier,priority,oid,reason in raw:
            spec, progression, rejected = self._select_spec(grade, session_id, game, tier)
            if spec is None:
                excluded.append({"game_type":game,"tier":tier,"reason":progression,"rejected_identity_keys":rejected})
            else: candidates.append(Candidate(game,tier,priority,oid,reason,spec,progression))
        if not candidates: return [], excluded, "ALL_IDENTITIES_EXHAUSTED" if any(x.get("reason") == "ALL_IDENTITIES_EXHAUSTED" for x in excluded) else "NO_ELIGIBLE_CANDIDATE"
        # R06: filter the current run only if an actual alternative candidate exists.
        issued = self.db.v3_issuances(session_id, scored_only=True); run_game, run = None, 0
        for row in reversed(issued):
            if run_game is None: run_game = row["game_type"]
            if row["game_type"] != run_game: break
            run += 1
        limit = int(self.config["maximum_consecutive_game_issuances"])
        if run_game and run >= limit:
            alternatives = [c for c in candidates if c.game != run_game]
            if alternatives:
                excluded.extend({"game_type":c.game,"tier":c.tier,"reason":"R06_MAX_CONSECUTIVE_GAME"} for c in candidates if c.game == run_game)
                candidates = alternatives
            else:
                for c in candidates: c.no_alternative_exception = True
        phase = "STAGE_3" if state["stage3_initialized"] else ("STAGE_1" if any(counts[g] == 0 for g in applicable) else "STAGE_2")
        return candidates, excluded, phase

    def choose(self, learner: dict, session_id: str) -> tuple[QuestionSpec,dict] | tuple[None,dict]:
        if self.approach == "FIXED_SEQUENCE":
            issued = self.db.v3_issuances(session_id, scored_only=True)
            schedule = self.fixed_sequence(learner["grade"])
            if len(issued) >= len(schedule):
                return None, {"reason": "PREDETERMINED_FIXED_SEQUENCE_FINISHED", "excluded": []}
            game, tier = schedule[len(issued)]
            prereq = PREREQUISITE.get(game)
            prior = self._valid_tier_a_counts(learner["learner_id"], None)
            reason = "FIXED_SEQUENCE_PREDETERMINED"
            if prereq and prior[prereq] < int(self.config["prerequisite_observations"]):
                game, tier, reason = prereq, "Tier A", "FIXED_SEQUENCE_PREREQUISITE_SAFETY"
            spec, progression, rejected = self._select_spec(learner["grade"], session_id, game, tier)
            if spec is None:
                return None, {"reason": progression, "excluded": [{"game_type": game, "tier": tier,
                                                                     "reason": progression,
                                                                     "rejected_identity_keys": rejected}]}
            rec = self._recommendation_base(learner, session_id, spec, "FIXED_SEQUENCE", f"FIXED:{len(issued)+1}", reason)
            rec.update({"decision_type": "RECOMMEND", "session_phase": "FIXED_SEQUENCE",
                        "rule_ids": ["R00", "R02", "R03", "R10", "R11"],
                        "progression_reason": progression, "prediction_source": "NOT_APPLICABLE",
                        "prediction_comparisons": {}, "prediction_changed_winner": False,
                        "eligible_candidates": [{"game_type": game, "tier": tier, "identity": list(spec.identity)}],
                        "excluded_candidates": [], "decision_trace": {"phase": "FIXED_SEQUENCE",
                            "schedule_position": len(issued)+1, "scheduled_length": len(schedule),
                            "final_winner": game, "prediction_source": "NOT_APPLICABLE",
                            "canonical_identity": list(spec.identity), "progression_reason": progression},
                        "assessment_status": self.status(learner, session_id)})
            return spec, rec
        candidates, excluded, phase = self._candidate_specs(learner, session_id)
        if not candidates:
            return None, {"reason":phase if phase in {"ALL_IDENTITIES_EXHAUSTED","NO_ELIGIBLE_CANDIDATE"} else "NO_ELIGIBLE_CANDIDATE","excluded":excluded}
        priority = min(c.priority for c in candidates)
        # The comparison baseline uses a grade-appropriate stable game order and
        # deliberately ignores performance-derived R07 priority among currently
        # legal candidates. Eligibility, prerequisites, uniqueness and safeguards
        # remain shared for a fair executable comparison.
        group = candidates if self.approach in {"FIXED", "FIXED_PRIORITY_ABLATION"} else [c for c in candidates if c.priority == priority]
        issued = self.db.v3_issuances(session_id, scored_only=True)
        recent_index = {g:-1 for g in GAME_ORDER}
        for i,row in enumerate(issued): recent_index[row["game_type"]] = i
        rule_winner = min(group, key=lambda c:(recent_index[c.game], GAME_ORDER.index(c.game), c.spec.identity_key))
        def equivalence_key(candidate: Candidate) -> tuple:
            obligation_class = candidate.obligation_id.split(":", 1)[0]
            area = GAME_TO_AREA[candidate.game] if obligation_class == "PROBE" else None
            return (candidate.priority, candidate.reason_code, candidate.tier, obligation_class, area)
        prediction_group = [c for c in group if equivalence_key(c) == equivalence_key(rule_winner)]
        winner, prediction_source, predictions, changed, abstention = rule_winner, "RULE_ONLY", {}, False, None
        if self.approach in {"FIXED", "FIXED_PRIORITY_ABLATION"}:
            winner = min(group, key=lambda c:(GAME_ORDER.index(c.game), c.tier, c.spec.identity_key)); prediction_source = "FIXED_SEQUENCE"
            priority = winner.priority
        elif (self.approach == "HYBRID" and len(prediction_group) > 1 and self.prediction_provider
              and len(self._events(learner["learner_id"])) >= int(self.config.get("prediction_activation_prior_interactions",1))):
            try:
                predictions = self.prediction_provider(session_id, [c.game for c in prediction_group])
                games = {c.game for c in prediction_group}
                probabilities_valid = predictions and all(
                    g in predictions
                    and isinstance(predictions[g].get("probability"), (int, float))
                    and math.isfinite(float(predictions[g]["probability"]))
                    and 0 <= float(predictions[g]["probability"]) <= 1
                    for g in games
                )
                sources = {predictions[g].get("source") for g in games} if probabilities_valid else set()
                if probabilities_valid and len(sources) == 1 and None not in sources and "ABSTAIN" not in sources:
                    target = float(self.config["prediction_target"])
                    winner = min(prediction_group, key=lambda c:(abs(float(predictions[c.game]["probability"])-target), recent_index[c.game], GAME_ORDER.index(c.game)))
                    prediction_source = predictions[winner.game].get("source","PREDICTION")
                    changed = winner != rule_winner
                else: abstention = "INCOMPARABLE_PARTIAL_INVALID_OR_MIXED_SOURCE_PREDICTIONS"
            except Exception as exc:
                abstention = f"PREDICTION_FAILURE:{type(exc).__name__}"
        rec = self._recommendation_base(learner, session_id, winner.spec, self.approach, winner.obligation_id, winner.reason_code)
        rec.update({"decision_type":"RECOMMEND","session_phase":phase,"r07_priority":priority,
                    "progression_reason":winner.progression_reason,"rule_ids":["R01","R02","R03","R04","R05","R06","R07","R08","R09","R10","R11"],
                    "deterministic_rule_only_winner":rule_winner.game,"prediction_source":prediction_source,
                    "prediction_comparisons":predictions,"prediction_changed_winner":changed,"abstention_reason":abstention,
                    "model_support_status":"USED" if prediction_source not in {"RULE_ONLY","FIXED_SEQUENCE"} else "NOT_INVOKED",
                    "repetition_no_alternative_exception":winner.no_alternative_exception,
                    "eligible_candidates":[{"game_type":c.game,"tier":c.tier,"priority":c.priority,"obligation_id":c.obligation_id,"identity":list(c.spec.identity)} for c in candidates],
                    "excluded_candidates":excluded,"decision_trace":{"phase":phase,"priority":priority,"obligation_id":winner.obligation_id,
                        "rule_only_winner":rule_winner.game,"final_winner":winner.game,"prediction_source":prediction_source,
                        "prediction_changed_winner":changed,"prediction_abstention":abstention,"excluded_candidates":excluded,
                        "educational_equivalence_key":list(equivalence_key(rule_winner)),
                        "prediction_group_games":[c.game for c in prediction_group],
                        "canonical_identity":list(winner.spec.identity),"progression_reason":winner.progression_reason},
                    "assessment_status":self.status(learner,session_id)})
        return winner.spec, rec
