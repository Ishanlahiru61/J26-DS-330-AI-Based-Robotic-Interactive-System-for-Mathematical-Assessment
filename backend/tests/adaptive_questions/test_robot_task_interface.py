from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from backend.app.modules.adaptive_questions.core_service import Component2Service
from backend.app.modules.adaptive_questions.domain.v3_questions import pools_for_grade
from backend.app.modules.adaptive_questions.schemas import RobotTaskSpecification


GAMES = (
    "COUNTING",
    "COMPARISON",
    "ORDERING",
    "PLACE_VALUE",
    "ADDITION",
    "SUBTRACTION",
    "MULTIPLICATION",
    "DIVISION",
)


class RobotTaskInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _spec(grade: int, game: str, tier: str, values: tuple):
        return next(spec for spec in pools_for_grade(grade)[(game, tier)] if spec.values == values)

    def test_approved_examples_have_exact_inputs_zones_and_wording(self):
        fixtures = (
            ("COUNTING", "Tier B", (6,), [6], ["left"], "Place 6 cubes."),
            ("COMPARISON", "Tier A", (2, 5), [2, 5], ["left", "right"], "Which is bigger, 2 or 5?"),
            ("ORDERING", "Tier A", (2, 1), [2, 4], ["left", "right"], "What comes between 2 and 4?"),
            ("PLACE_VALUE", "Tier A", (24, "tens"), [2, 4], ["left", "right"], "How many tens in 24?"),
            ("ADDITION", "Tier A", (2, 3), [2, 3], ["left", "right"], "Add 2 + 3."),
            ("SUBTRACTION", "Tier A", (5, 2), [5, 2], ["left", "right"], "Subtract 5 − 2."),
            ("MULTIPLICATION", "Tier A", (2, 4), [2, 4], ["left", "right"], "Multiply 2 × 4."),
            ("DIVISION", "Tier A", (8, 2), [8, 2], ["left", "right"], "Divide 8 ÷ 2."),
        )
        for game, tier, values, cubes, zones, wording in fixtures:
            with self.subTest(game=game):
                public = self._spec(5, game, tier, values).to_question().public_robot_task()
                self.assertEqual(public["numbered_cubes"], cubes)
                self.assertEqual(public["placement_zones"], zones)
                self.assertEqual(public["voice_instruction_text"], wording)
                self.assertNotIn("expected_answer", public)
                RobotTaskSpecification.model_validate(public)

    def test_complete_legal_catalogue_obeys_robot_interface_contract(self):
        for grade in range(1, 6):
            for (game, tier), specs in pools_for_grade(grade).items():
                for spec in specs:
                    with self.subTest(grade=grade, game=game, tier=tier, values=spec.values):
                        task = spec.to_question().public_robot_task()
                        expected_count = 1 if game == "COUNTING" else 2
                        expected_zones = ["left"] if game == "COUNTING" else ["left", "right"]
                        self.assertEqual(len(task["numbered_cubes"]), expected_count)
                        self.assertEqual(task["placement_zones"], expected_zones)
                        self.assertEqual(len(task["placement_zones"]), len(task["numbered_cubes"]))
                        self.assertEqual(task["voice_instruction_text"], task["prompt"])
                        self.assertEqual(task["game_type"], game)
                        self.assertEqual(task["tier"], tier)
                        self.assertNotIn("expected_answer", json.dumps(task))
                        if game == "PLACE_VALUE":
                            number = int(spec.values[0])
                            self.assertEqual(task["numbered_cubes"], [number // 10, number % 10])
                        elif game == "ORDERING":
                            start, step = map(int, spec.values)
                            self.assertEqual(task["numbered_cubes"], [start, start + 2 * step])
                        elif game != "COUNTING":
                            self.assertEqual(task["numbered_cubes"], [int(spec.values[0]), int(spec.values[1])])
                        RobotTaskSpecification.model_validate(task)

    def test_repeated_operands_are_not_deduplicated(self):
        for game, values in (("ADDITION", (2, 2)), ("MULTIPLICATION", (3, 3))):
            spec = self._spec(5, game, "Tier A" if game == "ADDITION" else "Tier B", values)
            self.assertEqual(spec.to_question().public_robot_task()["numbered_cubes"], list(values))

    def test_persisted_public_response_and_safe_resume_are_identical_and_private(self):
        service = Component2Service(Path(self.temp.name) / "persisted.sqlite3", approach="RULE_ONLY")
        service.register_learner("L", "Learner", 5)
        sid = service.start_or_resume("L")["session_id"]
        service.complete_demonstration(sid)
        service.acknowledge_cube_instruction(sid)
        recommendation = {
            "learner_id": "L",
            "recommended_activity_id": "G3_PV_A",
            "game_type": "PLACE_VALUE",
            "area": "Number Sense",
            "tier": "Tier A",
            "recommendation_mode": "RULE_ONLY",
            "reason_code": "INTERFACE_FIXTURE",
            "policy_version": "C2_RECOMMENDATION_POLICY_PP2_V3_OWNER_APPROVED",
        }
        question = self._spec(5, "PLACE_VALUE", "Tier A", (24, "tens")).to_question()
        issued = service.db.save_task(sid, recommendation, question)
        persisted = json.loads(service.db.question(sid, question.question_id)["robot_task_json"])
        resumed = service.next_task(sid)
        self.assertEqual(issued["robot_task"], persisted)
        self.assertEqual(resumed["robot_task"], persisted)
        self.assertTrue(resumed["resumed"])
        self.assertEqual(persisted["numbered_cubes"], [2, 4])
        self.assertEqual(persisted["placement_zones"], ["left", "right"])
        self.assertNotIn("expected_answer", json.dumps(issued))
        self.assertNotIn("expected_answer", json.dumps(resumed))

    def test_actual_trial_payload_is_private_and_resume_stable(self):
        service = Component2Service(Path(self.temp.name) / "trial.sqlite3", approach="RULE_ONLY")
        service.register_learner("L", "Learner", 3)
        sid = service.start_or_resume("L")["session_id"]
        service.complete_demonstration(sid)
        service.acknowledge_cube_instruction(sid)
        trial = service.next_task(sid)
        resumed = service.next_task(sid)
        self.assertEqual(trial["robot_task"], resumed["robot_task"])
        self.assertEqual(trial["robot_task"]["phase"], "TRIAL")
        self.assertNotIn("expected_answer", json.dumps(trial))
        self.assertIn(len(trial["robot_task"]["numbered_cubes"]), (1, 2))
        self.assertEqual(
            len(trial["robot_task"]["numbered_cubes"]),
            len(trial["robot_task"]["placement_zones"]),
        )


if __name__ == "__main__":
    unittest.main()
