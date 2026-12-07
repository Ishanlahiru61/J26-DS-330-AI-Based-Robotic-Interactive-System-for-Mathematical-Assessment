from __future__ import annotations

import json
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from backend.app.modules.adaptive_questions.core_service import Component2Service
from backend.app.modules.adaptive_questions.infrastructure.errors import IntegrationError
from backend.training.adaptive_questions.v3_simulation import (
    PROFILE_TYPES, balanced_sensitivity_profiles, sensitivity_packages,
    profiles as simulation_profiles,
)


class StabilizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp.cleanup()

    def ready(self, *, grade=3, approach="RULE_ONLY", provider=None):
        service = Component2Service(Path(self.temp.name)/f"{approach}-{grade}.sqlite3",
                                    approach=approach, prediction_provider=provider)
        service.register_learner("L", "Learner", grade)
        sid = service.start_or_resume("L")["session_id"]
        service.complete_demonstration(sid); service.acknowledge_cube_instruction(sid)
        for _ in range(3):
            task = service.next_task(sid); q = service.db.question(sid, task["question_id"])
            service.submit(sid, task["question_id"], q["expected_answer"])
        return service, sid

    @staticmethod
    def answer(service, sid, correct=True):
        task = service.next_task(sid)
        q = service.db.question(sid, task["question_id"])
        service.submit(sid, task["question_id"], q["expected_answer"] if correct else (1 if q["expected_answer"] != 1 else 2))
        return task

    def test_forward_migration_preserves_legacy_records_and_is_repeatable(self):
        path = Path(self.temp.name)/"legacy.sqlite3"
        migration = Path("backend/app/modules/adaptive_questions/migrations/001_initial.sql")
        with closing(sqlite3.connect(path)) as db:
            db.executescript(migration.read_text(encoding="utf-8"))
            db.execute("INSERT INTO learners VALUES('legacy','Legacy',3,0,'2026-01-01T00:00:00+00:00')")
            db.execute("INSERT INTO sessions VALUES('legacy-session','legacy','ENDED','2026-01-01T00:00:00+00:00','2026-01-01T00:00:00+00:00','2026-01-01T00:01:00+00:00')")
            db.commit()
        first = Component2Service(path)
        second = Component2Service(path)
        self.assertEqual(first.db.learner("legacy")["grade"], 3)
        with second.db.connect() as db:
            self.assertEqual({row[0] for row in db.execute("SELECT version FROM schema_migrations")}, {1,2})
            self.assertIsNotNone(db.execute("SELECT * FROM learner_familiarization WHERE learner_id='legacy'").fetchone())

    def test_migrated_legacy_learner_does_not_receive_invented_trial_history(self):
        path = Path(self.temp.name)/"legacy.sqlite3"
        with closing(sqlite3.connect(path)) as db:
            db.executescript(Path("backend/app/modules/adaptive_questions/migrations/001_initial.sql").read_text(encoding="utf-8"))
            db.execute("INSERT INTO learners VALUES('legacy','Legacy',3,0,'2026-01-01T00:00:00+00:00')")
            db.commit()
        service = Component2Service(path)
        sid = service.start_or_resume("legacy")["session_id"]
        self.assertEqual(service.db.v3_state(sid)["trial_index"], 0)
        self.assertEqual(service.next_task(sid)["recommendation"]["reason_code"], "DEMONSTRATION_REQUIRED")

    def test_c4_export_contains_valid_math_only_and_separate_operational_metadata(self):
        service, sid = self.ready(grade=1)
        self.answer(service, sid, True)
        invalid = service.next_task(sid)
        service.record_non_scoring(sid, invalid["question_id"], "INVALID")
        self.answer(service, sid, False)
        export = service.export_c4("L", sid)
        evidence = export["profile"]["response_evidence"]
        operational = export["profile"]["operational_response_metadata"]
        self.assertEqual(len(evidence), 2)
        self.assertTrue(all(row["evidence_type"] == "VALID_FIRST_ATTEMPT_MATHEMATICAL_OBSERVATION" for row in evidence))
        self.assertEqual(len(operational), 1)
        self.assertFalse(operational[0]["counts_as_mathematical_evidence"])
        trial_ids = {row["question_id"] for row in service.db.v3_issuances(sid) if json.loads(row["recommendation_payload"]).get("is_trial")}
        self.assertFalse(trial_ids & {row["task_id"] for row in evidence})

    def test_public_task_hides_expected_answer(self):
        service, sid = self.ready()
        task = service.next_task(sid)
        self.assertNotIn("expected_answer", task["robot_task"])
        self.assertNotIn("expected_answer", json.dumps(task["recommendation"]))

    def test_r01_counting_opening_persists_until_first_valid_score(self):
        service, sid = self.ready(grade=3)
        first = service.next_task(sid)
        self.assertEqual(first["recommendation"]["game_type"], "COUNTING")
        service.record_non_scoring(sid, first["question_id"], "INVALID")
        second = service.next_task(sid)
        self.assertEqual(second["recommendation"]["game_type"], "COUNTING")
        service.record_non_scoring(sid, second["question_id"], "UNANSWERED")
        third = service.next_task(sid)
        self.assertEqual(third["recommendation"]["game_type"], "COUNTING")
        self.assertEqual(third["recommendation"]["reason_code"], "R01_NEW_LEARNER_COUNTING_OPENING")
        self.assertTrue(third["recommendation"]["repetition_no_alternative_exception"])

    def test_prediction_changes_winner_only_inside_equivalence_group(self):
        calls = []
        def provider(_sid, games):
            calls.append(list(games))
            target = games[-1]
            return {game:{"probability":.65 if game == target else .05, "source":"CONTROLLED"} for game in games}
        service, sid = self.ready(approach="HYBRID", provider=provider)
        for _ in range(12):
            task = service.next_task(sid)
            if calls: break
            q=service.db.question(sid,task["question_id"]); service.submit(sid,task["question_id"],q["expected_answer"])
        trace = task["recommendation"]["decision_trace"]
        self.assertTrue(task["recommendation"]["prediction_changed_winner"])
        self.assertEqual(task["recommendation"]["game_type"], calls[-1][-1])
        self.assertIn(trace["final_winner"], trace["prediction_group_games"])
        self.assertIn(trace["rule_only_winner"], trace["prediction_group_games"])
        self.assertTrue(calls)

    def test_invalid_partial_or_mixed_predictions_cannot_change_winner(self):
        factories = (
            lambda calls: lambda _sid, games:(calls.append(games) or {game:{"probability":math.nan,"source":"XGB"} for game in games}),
            lambda calls: lambda _sid, games:(calls.append(games) or {game:{"probability":.5,"source":"XGB" if i == 0 else "BETA"} for i,game in enumerate(games)}),
            lambda calls: lambda _sid, games:(calls.append(games) or {game:{"probability":.5 if i == 0 else None,"source":"XGB"} for i,game in enumerate(games)}),
            lambda calls: lambda _sid, games:(calls.append(games) or {game:{"probability":1.1,"source":"XGB"} for game in games}),
        )
        for index, factory in enumerate(factories):
            with self.subTest(index=index):
                calls=[]; provider=factory(calls)
                service = Component2Service(Path(self.temp.name)/f"invalid-{index}.sqlite3", approach="HYBRID", prediction_provider=provider)
                service.register_learner("L", "Learner", 3); sid=service.start_or_resume("L")["session_id"]
                service.complete_demonstration(sid); service.acknowledge_cube_instruction(sid)
                for _ in range(3):
                    t=service.next_task(sid); q=service.db.question(sid,t["question_id"]); service.submit(sid,t["question_id"],q["expected_answer"])
                for _ in range(12):
                    task=service.next_task(sid)
                    if calls: break
                    q=service.db.question(sid,task["question_id"]); service.submit(sid,task["question_id"],q["expected_answer"])
                self.assertFalse(task["recommendation"]["prediction_changed_winner"])
                self.assertEqual(task["recommendation"]["prediction_source"],"RULE_ONLY")
                self.assertIsNotNone(task["recommendation"]["abstention_reason"])

    def test_late_response_after_terminal_session_is_rejected(self):
        service, sid = self.ready(grade=1)
        active = service.next_task(sid)
        service.end(sid)
        q = service.db.question(sid, active["question_id"])
        with self.assertRaises(IntegrationError):
            service.submit(sid, active["question_id"], q["expected_answer"])

    def test_fixed_sequence_is_predetermined_and_uses_no_prediction(self):
        calls=[]
        service, sid = self.ready(grade=3, approach="FIXED_SEQUENCE", provider=lambda *_: calls.append(1))
        expected = service.v3.fixed_sequence(3)
        observed=[]
        while True:
            task=service.next_task(sid)
            if not task.get("question_id"): break
            observed.append((task["recommendation"]["game_type"],task["recommendation"]["tier"]))
            q=service.db.question(sid,task["question_id"]); service.submit(sid,task["question_id"],q["expected_answer"])
        self.assertEqual(observed, expected)
        self.assertEqual(calls, [])
        self.assertEqual(service.assessment_status("L",sid)["stopping_reason"],"PREDETERMINED_FIXED_SEQUENCE_FINISHED")

    def test_sensitivity_sample_is_balanced_and_matched(self):
        selected = balanced_sensitivity_profiles(simulation_profiles())
        self.assertEqual(len(selected), 50)
        for grade in range(1, 6):
            grade_rows = [row for row in selected if row["grade"] == grade]
            self.assertEqual(len(grade_rows), 10)
            self.assertEqual({row["profile_type"] for row in grade_rows}, set(PROFILE_TYPES))

    def test_sensitivity_packages_include_hybrid_target_baseline(self):
        packages = sensitivity_packages()
        self.assertEqual(packages["BASELINE"], {})
        self.assertEqual(packages["TARGET_065"]["prediction_target"], .65)
        self.assertEqual(packages["PREDICTION_ACTIVATION_11"]["prediction_activation_prior_interactions"], 11)
        self.assertEqual(len(packages), 11)

    def test_simulation_profiles_are_hash_seed_reproducible(self):
        code = ("import json; from backend.training.adaptive_questions.v3_simulation import profiles; "
                "print(json.dumps(profiles(), sort_keys=True))")
        outputs=[]
        for seed in ("1", "777"):
            env=os.environ.copy(); env["PYTHONHASHSEED"]=seed
            outputs.append(subprocess.check_output([sys.executable,"-c",code],cwd=Path.cwd(),env=env,text=True))
        self.assertEqual(outputs[0], outputs[1])


if __name__ == "__main__": unittest.main()
