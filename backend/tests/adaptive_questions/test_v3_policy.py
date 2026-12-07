from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from backend.app.modules.adaptive_questions.core_service import Component2Service
from backend.app.modules.adaptive_questions.domain.v3_questions import pool_audit, pools_for_grade
from backend.app.modules.adaptive_questions.recommendation.v3_engine import (
    TIER_A_GRADES, TIER_B_GRADES, classify,
)


class V3PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def service(self, grade=3, approach="RULE_ONLY", complete_intro=True, **kwargs):
        service = Component2Service(Path(self.tmp.name) / f"{grade}-{approach}.sqlite", approach=approach, **kwargs)
        service.register_learner("L", "Learner", grade)
        sid = service.start_or_resume("L")["session_id"]
        if complete_intro:
            service.complete_demonstration(sid)
            service.acknowledge_cube_instruction(sid)
        return service, sid

    @staticmethod
    def answer_active(service, sid, correct=True):
        task = service.next_task(sid)
        if task.get("question_id") is None:
            return task
        q = service.db.question(sid, task["question_id"])
        answer = q["expected_answer"] if correct else (1 if q["expected_answer"] != 1 else 2)
        service.submit(sid, task["question_id"], answer)
        return task

    def complete_trials(self, service, sid):
        return [self.answer_active(service, sid) for _ in range(3)]

    def test_r00_demo_instruction_trial_lifecycle_is_explicit(self):
        s, sid = self.service(complete_intro=False)
        demo = s.next_task(sid)
        self.assertEqual(demo["recommendation"]["reason_code"], "DEMONSTRATION_REQUIRED")
        s.complete_demonstration(sid)
        instruction = s.next_task(sid)
        self.assertEqual(instruction["recommendation"]["reason_code"], "CUBE_INSTRUCTION_REQUIRED")
        self.assertEqual(instruction["recommendation"]["one_time_instruction"], s.v3.config["one_time_instruction"])
        s.acknowledge_cube_instruction(sid)
        self.assertEqual(s.next_task(sid)["recommendation"]["trial_number"], 1)

    def test_r00_exactly_three_trials_are_not_scored_or_exported(self):
        s, sid = self.service()
        tasks = self.complete_trials(s, sid)
        self.assertEqual([t["recommendation"]["trial_number"] for t in tasks], [1,2,3])
        self.assertEqual(s.db.history("L", sid), [])
        self.assertEqual(s.db.evidence_events("L", sid), [])
        self.assertEqual(s.assessment_status("L", sid)["trial_count_completed"], 3)

    def test_r00_trial_outcomes_do_not_change_first_scored_recommendation(self):
        db = Path(self.tmp.name) / "trial-invariance.sqlite"
        s = Component2Service(db, approach="RULE_ONLY")
        winners = []
        for learner_id, trial_correct in (("A", True), ("B", False)):
            s.register_learner(learner_id, learner_id, 3)
            sid = s.start_or_resume(learner_id)["session_id"]
            s.complete_demonstration(sid); s.acknowledge_cube_instruction(sid)
            identities = []
            for _ in range(3):
                task = s.next_task(sid); identities.append(task["recommendation"]["canonical_identity_key"])
                q = s.db.question(sid, task["question_id"])
                answer = q["expected_answer"] if trial_correct else (1 if q["expected_answer"] != 1 else 2)
                s.submit(sid, task["question_id"], answer)
            scored = s.next_task(sid)
            winners.append((identities, scored["recommendation"]["canonical_identity_key"], s.db.history(learner_id, sid)))
        self.assertEqual(winners[0][0], winners[1][0])
        self.assertEqual(winners[0][1], winners[1][1])
        self.assertEqual(winners[0][2], winners[1][2])

    def test_r00_returning_learner_skips_familiarization_unless_repeated(self):
        s, sid = self.service(); self.complete_trials(s, sid); s.end(sid)
        returning = s.start_or_resume("L")["session_id"]
        self.assertEqual(s.next_task(returning)["recommendation"]["decision_type"], "RECOMMEND")
        s.end(returning)
        repeated = s.start_or_resume("L", repeat_familiarization=True)["session_id"]
        self.assertEqual(s.next_task(repeated)["recommendation"]["reason_code"], "DEMONSTRATION_REQUIRED")

    def test_r00_interrupted_familiarization_resumes_without_inventing_trials(self):
        s, sid = self.service(complete_intro=False)
        s.complete_demonstration(sid); s.acknowledge_cube_instruction(sid)
        first = s.next_task(sid); q = s.db.question(sid, first["question_id"])
        s.submit(sid, first["question_id"], q["expected_answer"])
        s.end(sid)
        resumed = s.start_or_resume("L")["session_id"]
        task = s.next_task(resumed)
        self.assertEqual(task["recommendation"]["trial_number"], 2)
        self.assertEqual(s.db.v3_state(resumed)["trial_index"], 1)

    def test_r00_trial_identities_enter_uniqueness_registry(self):
        s, sid = self.service(); trials = self.complete_trials(s, sid)
        used = s.db.v3_used_identity_keys(sid)
        self.assertEqual(len(used), 3)
        self.assertNotIn(trials[0]["recommendation"]["canonical_identity_key"], [
            self.answer_active(s, sid)["recommendation"]["canonical_identity_key"]])

    def test_r00_external_c1_trial_is_also_isolated(self):
        from datetime import datetime, timezone
        s, sid = self.service(); task=s.next_task(sid); rec=task["recommendation"]
        result=s.ingest_c1({"event_id":"trial-c1","learner_id":"L","activity_id":rec["recommended_activity_id"],
            "session_id":sid,"question_id":task["question_id"],"correct":1,"attempt_count":1,
            "timestamp":datetime.now(timezone.utc).isoformat()})
        self.assertEqual(result["status"],"trial_recorded")
        self.assertEqual(s.db.history("L",sid),[])

    def test_r00_external_c1_trial_still_validates_context(self):
        from datetime import datetime, timezone
        from backend.app.modules.adaptive_questions.infrastructure.errors import IntegrationError
        s,sid=self.service(); task=s.next_task(sid); rec=task["recommendation"]
        payload={"event_id":"bad-trial","learner_id":"other","activity_id":rec["recommended_activity_id"],
            "session_id":sid,"question_id":task["question_id"],"correct":1,"attempt_count":1,
            "timestamp":datetime.now(timezone.utc).isoformat()}
        with self.assertRaises(IntegrationError): s.ingest_c1(payload)
        self.assertEqual(s.db.v3_state(sid)["trial_index"],0)

    def test_r00_ending_during_trial_does_not_create_scored_event(self):
        s,sid=self.service(); s.next_task(sid); s.end(sid)
        self.assertEqual(s.db.history("L",sid),[])
        self.assertEqual(s.db.evidence_events("L",sid),[])

    def test_r01_new_learner_opens_with_counting(self):
        s, sid = self.service(); self.complete_trials(s, sid)
        task = s.next_task(sid)
        self.assertEqual(task["recommendation"]["game_type"], "COUNTING")
        self.assertEqual(task["recommendation"]["reason_code"], "R01_NEW_LEARNER_COUNTING_OPENING")

    def test_r02_grade_tier_matrix(self):
        expected_a = {1:5, 2:6, 3:8, 4:8, 5:8}
        expected_b = {1:2, 2:6, 3:6, 4:7, 5:8}
        for grade in range(1,6):
            self.assertEqual(sum(grade in grades for grades in TIER_A_GRADES.values()), expected_a[grade])
            self.assertEqual(sum(grade in grades for grades in TIER_B_GRADES.values()), expected_b[grade])

    def test_r03_prerequisite_chain_never_exposes_multiplication_early(self):
        s, sid = self.service(); self.complete_trials(s, sid)
        first = self.answer_active(s, sid)
        second = self.answer_active(s, sid)
        third = s.next_task(sid)
        self.assertEqual(first["recommendation"]["game_type"], "COUNTING")
        self.assertEqual(second["recommendation"]["game_type"], "COUNTING")
        self.assertEqual(third["recommendation"]["game_type"], "MULTIPLICATION")

    def test_r04_all_correct_grade3_initializes_one_probe_per_ready_area(self):
        s, sid = self.service(); self.complete_trials(s, sid)
        while not s.db.v3_state(sid)["stage3_initialized"]:
            self.answer_active(s, sid, True)
        obligations = s.db.v3_state(sid)["obligations"]
        probes = [o for o in obligations if o["type"] == "TIER_B_AREA_PROBE"]
        self.assertEqual(len(probes), 3)
        self.assertEqual(len({o["area"] for o in probes}), 3)

    def test_r05_all_classification_transitions(self):
        self.assertEqual(classify([]), "INSUFFICIENT")
        self.assertEqual(classify([1]), "INSUFFICIENT")
        self.assertEqual(classify([1,1]), "STRONG")
        self.assertEqual(classify([0,0]), "WEAK")
        self.assertEqual(classify([1,0]), "INCONSISTENT")
        self.assertEqual(classify([0,1]), "INCONSISTENT")
        self.assertEqual(classify([0,0,1,1]), "STRONG")

    def test_r05_actual_engine_state_uses_latest_two_current_session_valid_tier_a_only(self):
        s, sid = self.service()
        self.complete_trials(s, sid)
        self.assertEqual(s.v3.classifications("L", sid)["COUNTING"], "INSUFFICIENT")

        tier_a = pools_for_grade(3)[("COUNTING", "Tier A")]
        recommendation = {
            "learner_id": "L", "recommended_activity_id": "G1_COUNT_A",
            "game_type": "COUNTING", "area": "Number sense", "tier": "Tier A",
            "recommendation_mode": "RULE_ONLY", "reason_code": "R05_TARGETED_REPLAY",
            "policy_version": "C2_RECOMMENDATION_POLICY_PP2_V3_OWNER_APPROVED",
        }
        expected_states = ("INSUFFICIENT", "WEAK", "INCONSISTENT", "STRONG")
        for spec, correct, expected in zip(tier_a[:4], (False, False, True, True), expected_states):
            question = spec.to_question()
            s.db.save_task(sid, recommendation, question)
            answer = question.expected_answer if correct else (1 if question.expected_answer != 1 else 2)
            s.submit(sid, question.question_id, answer)
            self.assertEqual(s.v3.classifications("L", sid)["COUNTING"], expected)

        invalid = tier_a[4].to_question()
        s.db.save_task(sid, recommendation, invalid)
        s.record_non_scoring(sid, invalid.question_id, "INVALID")
        self.assertEqual(s.v3.classifications("L", sid)["COUNTING"], "STRONG")

        tier_b = pools_for_grade(3)[("COUNTING", "Tier B")][0].to_question()
        s.db.save_task(sid, {**recommendation, "tier": "Tier B"}, tier_b)
        s.submit(sid, tier_b.question_id, 1 if tier_b.expected_answer != 1 else 2)
        self.assertEqual(s.v3.classifications("L", sid)["COUNTING"], "STRONG")

        s.end(sid)
        returning_sid = s.start_or_resume("L")["session_id"]
        self.assertEqual(s.v3.classifications("L", returning_sid)["COUNTING"], "INSUFFICIENT")

    def test_r06_no_more_than_two_consecutive_when_alternative_exists(self):
        s, sid = self.service(); self.complete_trials(s, sid)
        for _ in range(16): self.answer_active(s, sid, True)
        games = [r["game_type"] for r in s.db.v3_issuances(sid, scored_only=True)]
        for i in range(len(games)-2):
            self.assertFalse(games[i] == games[i+1] == games[i+2])

    def test_r07_current_error_confirmation_precedes_remaining_base(self):
        s, sid = self.service(grade=1); self.complete_trials(s, sid)
        # Complete Stage 1 with one Ordering error and all other outcomes correct.
        while True:
            task = s.next_task(sid); rec = task["recommendation"]
            if rec.get("session_phase") == "STAGE_2":
                self.assertEqual(rec["game_type"], "ORDERING")
                self.assertEqual(rec["r07_priority"], 3)
                break
            q = s.db.question(sid, task["question_id"])
            correct = rec["game_type"] != "ORDERING"
            s.submit(sid, task["question_id"], q["expected_answer"] if correct else (1 if q["expected_answer"] != 1 else 2))

    def test_r08_prediction_not_called_for_single_candidate(self):
        calls = []
        def provider(session_id, games): calls.append(games); return {g:{"probability":.65,"source":"TEST"} for g in games}
        s, sid = self.service(approach="HYBRID", prediction_provider=provider)
        self.complete_trials(s, sid); task = s.next_task(sid)
        self.assertEqual(task["recommendation"]["game_type"], "COUNTING")
        self.assertEqual(calls, [])

    def test_r08_prediction_failure_falls_back_without_stopping(self):
        def provider(*_): raise RuntimeError("forced")
        s, sid = self.service(approach="HYBRID", prediction_provider=provider)
        self.complete_trials(s, sid)
        for _ in range(4): self.answer_active(s, sid, True)
        task = s.next_task(sid)
        self.assertIsNotNone(task["question_id"])

    def test_r09_tier_b_failure_creates_persistent_downgrade_and_recovery(self):
        s, sid = self.service(grade=3); self.complete_trials(s, sid)
        while True:
            task = s.next_task(sid)
            if task["recommendation"].get("tier") == "Tier B":
                game = task["recommendation"]["game_type"]; q = s.db.question(sid,task["question_id"])
                s.submit(sid,task["question_id"],1 if q["expected_answer"] != 1 else 2); break
            q=s.db.question(sid,task["question_id"]); s.submit(sid,task["question_id"],q["expected_answer"])
        self.assertTrue(s.v3.downgrade_active("L", game))
        # Recovery can span later sessions; insert two new Tier A correct via normal DB fixtures.
        s.end(sid); sid2=s.start_or_resume("L")["session_id"]
        for _ in range(40):
            task=s.next_task(sid2)
            if not task.get("question_id"): break
            q=s.db.question(sid2,task["question_id"])
            s.submit(sid2,task["question_id"],q["expected_answer"])
            if sum(r["game_type"]==game and r["tier"]=="Tier A" for r in s.db.history("L",sid2)) >= 2: break
        self.assertFalse(s.v3.downgrade_active("L", game))

    def test_r09_recovered_downgrade_is_not_reactivated_by_later_tier_a_error(self):
        s, sid = self.service(); self.complete_trials(s, sid)
        # Exercise the authoritative downgrade logic with persisted chronological
        # events created through the normal service path.
        while True:
            task = s.next_task(sid); q = s.db.question(sid, task["question_id"])
            if task["recommendation"]["tier"] == "Tier B":
                game = task["recommendation"]["game_type"]
                s.submit(sid, task["question_id"], 1 if q["expected_answer"] != 1 else 2)
                break
            s.submit(sid, task["question_id"], q["expected_answer"])
        s.end(sid); sid2 = s.start_or_resume("L")["session_id"]
        seen = 0
        for _ in range(36):
            task = s.next_task(sid2)
            if not task.get("question_id"): break
            q = s.db.question(sid2, task["question_id"])
            if task["recommendation"]["game_type"] == game and task["recommendation"]["tier"] == "Tier A":
                seen += 1
                correct = seen <= 2
                s.submit(sid2, task["question_id"], q["expected_answer"] if correct else (1 if q["expected_answer"] != 1 else 2))
                if seen == 2: break
            else:
                s.submit(sid2, task["question_id"], q["expected_answer"])
        self.assertEqual(seen, 2)
        spec, _, _ = s.v3._select_spec(3, sid2, game, "Tier A")
        rec = s.v3._recommendation_base(s.db.learner("L"), sid2, spec, "RULE_ONLY", "RECOVERY_AUDIT", "RECOVERY_AUDIT")
        task = s.db.save_task(sid2, rec, spec.to_question())
        q = s.db.question(sid2, task["question_id"])
        s.submit(sid2, task["question_id"], 1 if q["expected_answer"] != 1 else 2)
        self.assertFalse(s.v3.downgrade_active("L", game))

    def test_r10_success_is_checked_at_valid_response_24(self):
        s, sid = self.service(); self.complete_trials(s, sid)
        while s.assessment_status("L", sid)["status"] == "IN_PROGRESS":
            self.answer_active(s, sid, False)
        status = s.assessment_status("L", sid)
        self.assertEqual(status["total_valid_interactions"], 24)
        self.assertEqual(status["status"], "COMPLETE")

    def test_r10_pool_exhaustion_is_durable_incomplete_status(self):
        s,sid=self.service(grade=1); self.complete_trials(s,sid)
        # Counting target 1 is consumed by the trial; consume all four remaining
        # identities as non-scoring issuances so no valid opening evidence exists.
        for _ in range(4):
            task=s.next_task(sid); self.assertEqual(task["recommendation"]["game_type"],"COUNTING")
            s.record_non_scoring(sid,task["question_id"],"INVALID")
        terminal=s.next_task(sid)
        self.assertIsNone(terminal["question_id"])
        later=s.assessment_status("L",sid)
        self.assertEqual(later["status"],"STOPPED_INCOMPLETE_EVIDENCE")
        self.assertEqual(later["stopping_reason"],"ALL_IDENTITIES_EXHAUSTED")

    def test_r11_no_duplicate_identities_in_complete_run(self):
        s, sid = self.service(); self.complete_trials(s, sid)
        while s.assessment_status("L", sid)["status"] == "IN_PROGRESS": self.answer_active(s,sid,True)
        keys = [json.loads(r["recommendation_payload"])["canonical_identity_key"] for r in s.db.v3_issuances(sid)]
        self.assertEqual(len(keys), len(set(keys)))

    def test_r11_invalid_issuance_still_consumes_identity(self):
        s, sid = self.service(); self.complete_trials(s,sid)
        task=s.next_task(sid); key=task["recommendation"]["canonical_identity_key"]
        s.record_non_scoring(sid,task["question_id"],"INVALID")
        task2=s.next_task(sid)
        self.assertNotEqual(key,task2["recommendation"]["canonical_identity_key"])

    def test_question_pool_cardinalities_and_cross_tier_overlap(self):
        expected = {
            "COUNTING":(5,4,0,9), "COMPARISON":(6,8,0,14), "ORDERING":(7,5,0,12),
            "PLACE_VALUE":(45,162,45,162), "ADDITION":(15,20,0,35), "SUBTRACTION":(15,21,0,36),
            "MULTIPLICATION":(5,9,3,11), "DIVISION":(4,5,0,9),
        }
        for row in pool_audit():
            self.assertEqual((row["tier_a"],row["tier_b"],row["overlap"],row["combined"]), expected[row["game_type"]])

    def test_v14_prompts_and_answer_hiding(self):
        pools=pools_for_grade(5)
        expected_prefix={"COUNTING":"Place ","COMPARISON":"Which is bigger, ","ORDERING":"What comes between ",
                         "PLACE_VALUE":"How many ","ADDITION":"Add ","SUBTRACTION":"Subtract ",
                         "MULTIPLICATION":"Multiply ","DIVISION":"Divide "}
        for game,prefix in expected_prefix.items():
            q=pools[(game,"Tier A")][0].to_question(); public=q.public_robot_task()
            self.assertTrue(q.prompt.startswith(prefix)); self.assertNotIn("expected_answer",public)
            self.assertNotIn("Place that many",q.prompt)


if __name__ == "__main__":
    unittest.main()
