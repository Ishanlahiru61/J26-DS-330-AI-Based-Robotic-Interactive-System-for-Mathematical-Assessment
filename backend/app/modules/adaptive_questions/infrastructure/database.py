from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .errors import IntegrationError
from .event_store import parse_timestamp, validate_event
from ..recommendation.coverage import GAME_ORDER, GAME_TO_AREA
from .paths import DEFAULT_DB_PATH, MIGRATION_PATH


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    def __init__(self, path: str | Path = DEFAULT_DB_PATH, *, fast_mode: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fast_mode = fast_mode
        self._persistent = None
        if fast_mode:
            self._persistent = sqlite3.connect(self.path)
            self._persistent.row_factory = sqlite3.Row
            self._persistent.execute("PRAGMA foreign_keys=ON")
            self._persistent.execute("PRAGMA journal_mode=MEMORY")
            self._persistent.execute("PRAGMA synchronous=OFF")
        self.initialize()

    @contextmanager
    def connect(self):
        connection = self._persistent or sqlite3.connect(self.path)
        if self._persistent is None:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys=ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            if self._persistent is None:
                connection.close()

    def initialize(self) -> None:
        with self.connect() as db:
            migration_dir = MIGRATION_PATH.parent
            for migration in sorted(migration_dir.glob("[0-9][0-9][0-9]_*.sql")):
                db.executescript(migration.read_text(encoding="utf-8"))
            # The pre-stabilization Demo schema already contained the V3 table
            # before migration 002 existed. Add only missing forward columns so
            # that disposable copies of that schema upgrade safely as well.
            columns = {row[1] for row in db.execute("PRAGMA table_info(v3_session_state)")}
            additions = {
                "repeat_familiarization": "INTEGER NOT NULL DEFAULT 0 CHECK(repeat_familiarization IN (0,1))",
                "demonstration_completed": "INTEGER NOT NULL DEFAULT 0 CHECK(demonstration_completed IN (0,1))",
                "instruction_acknowledged": "INTEGER NOT NULL DEFAULT 0 CHECK(instruction_acknowledged IN (0,1))",
            }
            for name, declaration in additions.items():
                if name not in columns:
                    db.execute(f"ALTER TABLE v3_session_state ADD COLUMN {name} {declaration}")
            stamp = now_iso()
            db.execute(
                """INSERT OR IGNORE INTO learner_familiarization(
                       learner_id,demonstration_completed,instruction_acknowledged,
                       trials_completed,familiarized_at,updated_at)
                   SELECT learner_id,0,0,0,NULL,? FROM learners""",
                (stamp,),
            )

    def upsert_learner(self, learner_id: str, display_name: str, grade: int, synthetic: bool = False) -> None:
        if not isinstance(learner_id, str) or not learner_id.strip() or type(grade) is not int or not 1 <= grade <= 5:
            raise IntegrationError("INVALID_LEARNER", "learner id and grade 1-5 are required")
        with self.connect() as db:
            previous = db.execute('SELECT grade FROM learners WHERE learner_id=?', (learner_id,)).fetchone()
            if previous and previous['grade'] != grade and db.execute("SELECT 1 FROM sessions WHERE learner_id=? AND status IN ('ACTIVE','PAUSED')", (learner_id,)).fetchone():
                raise IntegrationError('ACTIVE_SESSION_GRADE_CHANGE', 'End the current session before changing grade')
            db.execute("INSERT INTO learners VALUES(?,?,?,?,?) ON CONFLICT(learner_id) DO UPDATE SET display_name=excluded.display_name,grade=excluded.grade", (learner_id, display_name, grade, int(synthetic), now_iso()))
            db.execute(
                "INSERT OR IGNORE INTO learner_familiarization VALUES(?,?,?,?,?,?)",
                (learner_id, 0, 0, 0, None, now_iso()),
            )
            for game in GAME_ORDER:
                db.execute("INSERT OR IGNORE INTO skill_profiles VALUES(?,?,?,?,?,?,?,?)", (learner_id, game, GAME_TO_AREA[game], 0, 0, None, None, now_iso()))

    def learners(self) -> list[dict]:
        with self.connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM learners ORDER BY learner_id")]

    def learner(self, learner_id: str) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT * FROM learners WHERE learner_id=?", (learner_id,)).fetchone()
        if not row: raise IntegrationError("MISSING_LEARNER_ID", "learner does not exist")
        return dict(row)

    def create_or_resume_session(self, learner_id: str, *, repeat_familiarization: bool = False) -> dict:
        self.learner(learner_id)
        with self.connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE learner_id=? AND status IN ('ACTIVE','PAUSED') ORDER BY started_at DESC LIMIT 1", (learner_id,)).fetchone()
            stamp = now_iso()
            if row:
                db.execute("UPDATE sessions SET status='ACTIVE',updated_at=? WHERE session_id=?", (stamp, row["session_id"]))
                return {**dict(row), "status": "ACTIVE", "resumed": True}
            sid = str(uuid.uuid4())
            db.execute("INSERT INTO sessions VALUES(?,?,?,?,?,NULL)", (sid, learner_id, "ACTIVE", stamp, stamp))
            familiar = db.execute("SELECT * FROM learner_familiarization WHERE learner_id=?", (learner_id,)).fetchone()
            completed = bool(familiar and familiar["familiarized_at"])
            trial_index = 0 if repeat_familiarization else int(familiar["trials_completed"] if familiar else 0)
            demonstration = 0 if repeat_familiarization else int(familiar["demonstration_completed"] if familiar else 0)
            instruction = 0 if repeat_familiarization else int(familiar["instruction_acknowledged"] if familiar else 0)
            if completed and not repeat_familiarization:
                trial_index, demonstration, instruction = 3, 1, 1
            db.execute(
                """INSERT INTO v3_session_state(
                       session_id,trial_index,stage3_initialized,obligations_json,
                       supervisor_stop_reason,repeat_familiarization,
                       demonstration_completed,instruction_acknowledged,created_at,updated_at)
                   VALUES(?,?,0,'[]',NULL,?,?,?,?,?)""",
                (sid, trial_index, int(repeat_familiarization), demonstration, instruction, stamp, stamp),
            )
            return {"session_id": sid, "learner_id": learner_id, "status": "ACTIVE", "started_at": stamp,
                    "resumed": False, "repeat_familiarization": bool(repeat_familiarization)}

    def v3_state(self, session_id: str) -> dict:
        stamp = now_iso()
        with self.connect() as db:
            session = db.execute("SELECT learner_id FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            if not session:
                raise IntegrationError("MISSING_SESSION", "session does not exist")
            familiar = db.execute("SELECT * FROM learner_familiarization WHERE learner_id=?", (session["learner_id"],)).fetchone()
            trial_index = 3 if familiar and familiar["familiarized_at"] else int(familiar["trials_completed"] if familiar else 0)
            demo = int(familiar["demonstration_completed"] if familiar else 0)
            instruction = int(familiar["instruction_acknowledged"] if familiar else 0)
            db.execute(
                """INSERT OR IGNORE INTO v3_session_state(
                       session_id,trial_index,stage3_initialized,obligations_json,
                       supervisor_stop_reason,repeat_familiarization,
                       demonstration_completed,instruction_acknowledged,created_at,updated_at)
                   VALUES(?,?,0,'[]',NULL,0,?,?,?,?)""",
                (session_id, trial_index, demo, instruction, stamp, stamp),
            )
            row = db.execute("SELECT * FROM v3_session_state WHERE session_id=?", (session_id,)).fetchone()
        value = dict(row)
        value["obligations"] = json.loads(value.pop("obligations_json"))
        return value

    def complete_demonstration(self, session_id: str) -> dict:
        stamp = now_iso()
        session = self.session(session_id)
        if session["status"] != "ACTIVE":
            raise IntegrationError("INVALID_SESSION", "session is not active")
        with self.connect() as db:
            db.execute("UPDATE v3_session_state SET demonstration_completed=1,updated_at=? WHERE session_id=?", (stamp, session_id))
            db.execute("UPDATE learner_familiarization SET demonstration_completed=1,updated_at=? WHERE learner_id=?", (stamp, session["learner_id"]))
        return {"demonstration_completed": True, "instruction_required": True}

    def acknowledge_cube_instruction(self, session_id: str) -> dict:
        stamp = now_iso()
        session = self.session(session_id)
        state = self.v3_state(session_id)
        if session["status"] != "ACTIVE" or not state["demonstration_completed"]:
            raise IntegrationError("FAMILIARIZATION_ORDER", "complete the demonstration before acknowledging the instruction")
        with self.connect() as db:
            db.execute("UPDATE v3_session_state SET instruction_acknowledged=1,updated_at=? WHERE session_id=?", (stamp, session_id))
            db.execute("UPDATE learner_familiarization SET instruction_acknowledged=1,updated_at=? WHERE learner_id=?", (stamp, session["learner_id"]))
        return {"instruction_acknowledged": True, "instruction": "For every question, show your answer using coloured cubes."}

    def update_v3_state(self, session_id: str, *, trial_index: int | None = None,
                        stage3_initialized: bool | None = None,
                        obligations: list[dict] | None = None,
                        supervisor_stop_reason: str | None = None,
                        set_stop: bool = False) -> None:
        current = self.v3_state(session_id)
        values = (
            current["trial_index"] if trial_index is None else trial_index,
            current["stage3_initialized"] if stage3_initialized is None else int(stage3_initialized),
            json.dumps(current["obligations"] if obligations is None else obligations, sort_keys=True),
            supervisor_stop_reason if set_stop else current["supervisor_stop_reason"],
            now_iso(), session_id,
        )
        with self.connect() as db:
            db.execute("UPDATE v3_session_state SET trial_index=?,stage3_initialized=?,obligations_json=?,supervisor_stop_reason=?,updated_at=? WHERE session_id=?", values)

    def v3_issuances(self, session_id: str, *, scored_only: bool = False) -> list[dict]:
        query = """SELECT q.*,r.mode,r.reason_code,r.payload_json AS recommendation_payload,
                          i.correct,i.validation_status,i.timestamp AS outcome_timestamp
                   FROM question_instances q JOIN recommendations r USING(recommendation_id)
                   LEFT JOIN interactions i USING(question_id) WHERE q.session_id=?"""
        if scored_only:
            query += " AND r.mode!='TRIAL'"
        query += " ORDER BY q.created_at,q.question_id"
        with self.connect() as db:
            return [dict(r) for r in db.execute(query, (session_id,))]

    def v3_used_identity_keys(self, session_id: str) -> set[str]:
        result = set()
        for row in self.v3_issuances(session_id):
            payload = json.loads(row["recommendation_payload"])
            key = payload.get("canonical_identity_key")
            if key:
                result.add(key)
        return result

    def record_trial(self, session_id: str, question_id: str, outcome_status: str = "COMPLETED",
                     event_id: str | None = None, timestamp: str | None = None) -> dict:
        """Finish a trial without inserting mathematical evidence into interactions."""
        stamp, eid = timestamp or now_iso(), event_id or str(uuid.uuid4())
        with self.connect() as db:
            existing = db.execute("SELECT * FROM v3_trial_outcomes WHERE trial_event_id=?", (eid,)).fetchone()
            if existing:
                if existing["session_id"] == session_id and existing["question_id"] == question_id and existing["outcome_status"] == outcome_status:
                    return {"status":"duplicate_ignored","trial_number":existing["trial_number"],"counted":False,"correct":None,"event_id":eid}
                raise IntegrationError("DUPLICATE_EVENT", "trial event_id already exists with a different payload")
            q = db.execute("""SELECT q.*,r.payload_json FROM question_instances q
                              JOIN recommendations r USING(recommendation_id)
                              WHERE q.session_id=? AND q.question_id=?""", (session_id, question_id)).fetchone()
            if not q or q["status"] != "ACTIVE":
                raise IntegrationError("INVALID_TRIAL", "trial question is not active")
            payload = json.loads(q["payload_json"])
            if not payload.get("is_trial"):
                raise IntegrationError("NOT_A_TRIAL", "question is scored")
            number = int(payload["trial_number"])
            db.execute("INSERT INTO v3_trial_outcomes VALUES(?,?,?,?,?,?)", (eid, session_id, question_id, number, outcome_status, stamp))
            db.execute("UPDATE question_instances SET status='ANSWERED',answered_at=? WHERE question_id=?", (stamp, question_id))
            if outcome_status == "COMPLETED":
                db.execute("UPDATE v3_session_state SET trial_index=MAX(trial_index,?),updated_at=? WHERE session_id=?", (number, stamp, session_id))
                learner_id = db.execute("SELECT learner_id FROM sessions WHERE session_id=?", (session_id,)).fetchone()[0]
                db.execute(
                    """UPDATE learner_familiarization
                       SET trials_completed=MAX(trials_completed,?),
                           familiarized_at=CASE WHEN ?>=3 THEN ? ELSE familiarized_at END,
                           updated_at=? WHERE learner_id=?""",
                    (number, number, stamp, stamp, learner_id),
                )
        return {"status":"trial_recorded","trial_number":number,"counted":False,"correct":None,"event_id":eid}

    def session(self, session_id: str) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if not row: raise IntegrationError("MISSING_SESSION", "session does not exist")
        return dict(row)

    def latest_session(self, learner_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM sessions WHERE learner_id=? ORDER BY started_at DESC,session_id DESC LIMIT 1",
                (learner_id,),
            ).fetchone()
        return dict(row) if row else None

    def set_session_status(self, session_id: str, status: str) -> None:
        if status not in {"ACTIVE", "PAUSED", "ENDED"}: raise ValueError(status)
        if status == 'ENDED':
            active = self.active_question(session_id)
            if active:
                payload = json.loads(active.get('recommendation_payload') or '{}')
                if payload.get('is_trial'):
                    self.record_trial(session_id, active['question_id'], 'UNANSWERED')
                else:
                    self.record_non_scoring(session_id, active['question_id'], 'UNANSWERED')
        stamp = now_iso()
        with self.connect() as db:
            db.execute("UPDATE sessions SET status=?,updated_at=?,ended_at=CASE WHEN ?='ENDED' THEN ? ELSE ended_at END WHERE session_id=?", (status, stamp, status, stamp, session_id))
            if status == "ENDED": db.execute("UPDATE question_instances SET status='CANCELLED' WHERE session_id=? AND status='ACTIVE'", (session_id,))

    def history(self, learner_id: str, session_id: str | None = None) -> list[dict]:
        query = "SELECT i.*,q.game_type,q.tier FROM interactions i JOIN question_instances q USING(question_id) WHERE i.learner_id=? AND i.validation_status='VALID' AND i.attempt_count=1 AND i.correct IN (0,1)"
        params: list[str] = [learner_id]
        if session_id is not None:
            query += " AND i.session_id=?"
            params.append(session_id)
        with self.connect() as db:
            rows = db.execute(query, params).fetchall()
        cutoff = datetime.now(timezone.utc)
        safe = []
        for row in rows:
            try:
                stamp = parse_timestamp(row['timestamp'])
            except IntegrationError:
                continue
            if stamp <= cutoff:
                safe.append(dict(row))
        return sorted(safe, key=lambda r: (parse_timestamp(r['timestamp']), r['event_id']))

    def recent_game_history(self, learner_id: str, session_id: str | None = None) -> list[dict]:
        return [{k: row[k] for k in ('game_type', 'correct', 'timestamp')} for row in self.history(learner_id, session_id)]

    def profiles(self, learner_id: str, session_id: str | None = None) -> list[dict]:
        history = self.history(learner_id, session_id)
        result = []
        for game in GAME_ORDER:
            rows = [r for r in history if r['game_type'] == game]
            n, correct = len(rows), sum(r['correct'] for r in rows)
            result.append({'learner_id': learner_id, 'game_type': game, 'area': GAME_TO_AREA[game],
                           'valid_interactions': n, 'correct_interactions': correct,
                           'skill_index': 100 * correct / n if n else None,
                           'last_assessed_at': rows[-1]['timestamp'] if n else None})
        return result

    def session_activity_counts(self, session_id: str) -> dict:
        with self.connect() as db:
            issued = db.execute("SELECT COUNT(*) FROM question_instances WHERE session_id=?", (session_id,)).fetchone()[0]
            non_scoring = db.execute("SELECT COUNT(*) FROM interactions WHERE session_id=? AND validation_status!='VALID'", (session_id,)).fetchone()[0]
        return {"task_issuances": int(issued), "non_scoring_interactions": int(non_scoring)}

    def recommendation_history(self, learner_id: str, session_id: str | None = None) -> list[dict]:
        """Return stored public decision metadata; answer keys are never selected."""
        query = "SELECT recommendation_id,session_id,activity_id,game_type,area,tier,mode,reason_code,fallback_rule,policy_version,created_at,payload_json FROM recommendations WHERE learner_id=?"
        params: list[str] = [learner_id]
        if session_id is not None:
            query += " AND session_id=?"
            params.append(session_id)
        query += " ORDER BY created_at,recommendation_id"
        with self.connect() as db:
            rows = db.execute(query, params).fetchall()
        result = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            result.append({
                "recommendation_id": row["recommendation_id"], "session_id": row["session_id"],
                "activity_id": row["activity_id"], "game_type": row["game_type"],
                "area": row["area"], "tier": row["tier"], "mode": row["mode"],
                "decision_type": payload.get("decision_type"), "reason_code": row["reason_code"],
                "fallback_reason": payload.get("abstention_reason"),
                "predicted_probability": payload.get("predicted_probability"),
                "model_version": payload.get("model_version"), "created_at": row["created_at"],
            })
        return result

    def evidence_events(self, learner_id: str, session_id: str | None = None) -> list[dict]:
        """Return sanitized question-level mathematical evidence for C4."""

        query = """SELECT i.*,q.game_type,q.tier,q.expected_answer
                   FROM interactions i JOIN question_instances q USING(question_id)
                   WHERE i.learner_id=? AND i.validation_status='VALID'
                     AND i.attempt_count=1 AND i.correct IN (0,1)"""
        params: list[str] = [learner_id]
        if session_id is not None:
            query += " AND i.session_id=?"
            params.append(session_id)
        query += " ORDER BY i.timestamp,i.event_id"
        with self.connect() as db:
            rows = db.execute(query, params).fetchall()
        result = []
        for row in rows:
            payload = json.loads(row["payload_json"])
            cube = (payload.get("c1_context") or {}).get("cube_result") or {}
            result.append({
                "evidence_type": "VALID_FIRST_ATTEMPT_MATHEMATICAL_OBSERVATION",
                "event_id": row["event_id"],
                "session_id": row["session_id"],
                "task_id": row["question_id"],
                "activity_id": row["activity_id"],
                "game_type": row["game_type"],
                "tier": row["tier"],
                "detected_answer": cube.get("detected_answer", row["answer"]),
                "expected_answer": row["expected_answer"],
                "correct": row["correct"],
                "attempt_count": row["attempt_count"],
                "hint_count": cube.get("hint_count"),
                "response_time_ms": row["response_ms"],
                "detection_confidence": cube.get("detection_confidence"),
                "validation_status": row["validation_status"],
                "timestamp": row["timestamp"],
            })
        return result

    def operational_events(self, learner_id: str, session_id: str | None = None) -> list[dict]:
        """Return non-mathematical response metadata, never scored as evidence."""
        query = """SELECT i.event_id,i.session_id,i.question_id,i.activity_id,
                          i.attempt_count,i.response_ms,i.validation_status,i.timestamp
                   FROM interactions i
                   WHERE i.learner_id=? AND NOT (
                     i.validation_status='VALID' AND i.attempt_count=1 AND i.correct IN (0,1)
                   )"""
        params: list[str] = [learner_id]
        if session_id is not None:
            query += " AND i.session_id=?"
            params.append(session_id)
        query += " ORDER BY i.timestamp,i.event_id"
        with self.connect() as db:
            rows = db.execute(query, params).fetchall()
        return [{
            "event_id": row["event_id"], "session_id": row["session_id"],
            "task_id": row["question_id"], "activity_id": row["activity_id"],
            "attempt_count": row["attempt_count"], "response_time_ms": row["response_ms"],
            "validation_status": row["validation_status"], "timestamp": row["timestamp"],
            "evidence_type": "NON_MATHEMATICAL_OPERATIONAL_METADATA",
            "counts_as_mathematical_evidence": False,
        } for row in rows]

    def active_question(self, session_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT q.*,r.payload_json AS recommendation_payload FROM question_instances q JOIN recommendations r USING(recommendation_id) WHERE q.session_id=? AND q.status='ACTIVE'", (session_id,)).fetchone()
        return dict(row) if row else None

    def question(self, session_id: str, question_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT * FROM question_instances WHERE session_id=? AND question_id=?",
                (session_id, question_id),
            ).fetchone()
        return dict(row) if row else None

    def interaction_payload(self, event_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT payload_json FROM interactions WHERE event_id=?",
                (event_id,),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def save_task(self, session_id: str, recommendation: dict, question, timestamp: str | None = None,
                  robot_task_overrides: dict | None = None) -> dict:
        rid, stamp = str(uuid.uuid4()), timestamp or now_iso()
        robot_task = question.public_robot_task()
        if robot_task_overrides:
            robot_task.update(robot_task_overrides)
        with self.connect() as db:
            db.execute("INSERT INTO recommendations VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (rid, session_id, recommendation["learner_id"], recommendation["recommended_activity_id"], recommendation["game_type"], recommendation["area"], recommendation["tier"], recommendation["recommendation_mode"], recommendation["reason_code"], recommendation.get("fallback_level"), recommendation["policy_version"], stamp, json.dumps(recommendation, sort_keys=True)))
            db.execute("INSERT INTO question_instances VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (question.question_id, rid, session_id, recommendation["recommended_activity_id"], question.game_type, question.tier, question.prompt, json.dumps(robot_task, sort_keys=True), question.expected_answer, "ACTIVE", stamp, None))
        return {"recommendation_id": rid, "question_id": question.question_id, "robot_task": robot_task, "recommendation": recommendation}

    def record_answer(self, session_id: str, question_id: str, answer: int | None, event_id: str | None = None, response_ms: int | None = None, timestamp: str | None = None, *, validated_correctness: int | None = None, c1_context: dict | None = None) -> dict:
        stamp, eid = timestamp or now_iso(), event_id or str(uuid.uuid4())
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            existing = db.execute("SELECT payload_json FROM interactions WHERE event_id=?", (eid,)).fetchone()
            if existing:
                payload = json.loads(existing[0])
                if payload.get("session_id") == session_id and payload.get("question_id") == question_id and payload.get("answer") == answer and (validated_correctness is None or payload['correct'] == validated_correctness) and payload.get('c1_context') == c1_context:
                    return {"status":"duplicate_ignored","event_id":eid,"correct":payload["correct"]}
                raise IntegrationError("DUPLICATE_EVENT", "event_id already exists with a different payload")
            session = db.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            if not session or session["status"] != "ACTIVE": raise IntegrationError("INVALID_SESSION", "session is not active")
            q = db.execute("SELECT * FROM question_instances WHERE question_id=? AND session_id=?", (question_id, session_id)).fetchone()
            if not q or q["status"] != "ACTIVE": raise IntegrationError("INVALID_QUESTION", "question is not active")
            if validated_correctness is None:
                if type(answer) is not int or not 0 <= answer <= 25: raise IntegrationError("INVALID_ANSWER", "detected answer-cube count must be an integer from 0 to 25")
                correct = int(answer == q['expected_answer'])
            else:
                if type(validated_correctness) is not int or validated_correctness not in (0, 1):
                    raise IntegrationError('INVALID_CORRECTNESS', 'correctness must be integer 0 or 1')
                correct = validated_correctness
                if not c1_context or c1_context.get('learner_id') != session['learner_id'] or c1_context.get('activity_id') != q['activity_id']:
                    raise IntegrationError('C1_CONTEXT_MISMATCH', 'learner and activity must match the issued question')
            if response_ms is not None and (type(response_ms) is not int or response_ms < 0):
                raise IntegrationError('INVALID_RESPONSE_TIME', 'optional response_ms must be a nonnegative integer')
            instant = parse_timestamp(stamp)
            if instant > datetime.now(timezone.utc):
                raise IntegrationError('FUTURE_EVENT', 'response timestamp cannot be in the future')
            if instant < parse_timestamp(q['created_at']):
                raise IntegrationError('PRE_QUESTION_EVENT', 'response predates question presentation')
            prior = db.execute('SELECT timestamp FROM interactions WHERE learner_id=?', (session['learner_id'],)).fetchall()
            if any(instant < parse_timestamp(r['timestamp']) for r in prior):
                raise IntegrationError('NON_CHRONOLOGICAL_EVENT', 'response predates learner history')
            stamp = instant.astimezone(timezone.utc).isoformat()
            event = validate_event({"event_id":eid,"learner_id":session["learner_id"],"activity_id":q["activity_id"],"correct":correct,"attempt_count":1,"timestamp":stamp}, allow_retry=False)
            learner_grade = db.execute('SELECT grade FROM learners WHERE learner_id=?', (session['learner_id'],)).fetchone()[0]
            payload = {**event,"session_id":session_id,"question_id":question_id,"answer":answer,"response_ms":response_ms,
                       'grade': learner_grade, 'tier': q['tier'], 'game_type': q['game_type'], 'c1_context': c1_context}
            db.execute("INSERT INTO interactions VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (eid, session_id, question_id, event["learner_id"], event["activity_id"], answer, correct, 1, event["timestamp"], response_ms, "VALID", json.dumps(payload, sort_keys=True)))
            db.execute("UPDATE question_instances SET status='ANSWERED',answered_at=? WHERE question_id=?", (event["timestamp"], question_id))
            db.execute("UPDATE skill_profiles SET valid_interactions=valid_interactions+1,correct_interactions=correct_interactions+?,skill_index=100.0*(correct_interactions+?)/(valid_interactions+1),last_assessed_at=?,updated_at=? WHERE learner_id=? AND game_type=?", (correct, correct, event["timestamp"], event["timestamp"], event["learner_id"], q["game_type"]))
        return {"status":"recorded","event_id":eid,"correct":correct,"expected_answer":q["expected_answer"]}

    def record_non_scoring(
        self,
        session_id: str,
        question_id: str,
        status: str,
        event_id: str | None = None,
        timestamp: str | None = None,
        context: dict | None = None,
    ) -> dict:
        allowed = {"INVALID", "UNANSWERED", "TIMEOUT", "UNCERTAIN", "INSUFFICIENT_VISIBILITY", "NO_HANDS_DETECTED", "RETRY_NOT_SCORED"}
        if status not in allowed: raise ValueError(status)
        eid, stamp = event_id or str(uuid.uuid4()), timestamp or now_iso()
        with self.connect() as db:
            existing = db.execute("SELECT payload_json FROM interactions WHERE event_id=?", (eid,)).fetchone()
            if existing:
                payload = json.loads(existing[0])
                if payload.get("session_id") == session_id and payload.get("question_id") == question_id and payload.get("validation_status") == status:
                    return {"status": "duplicate_ignored", "event_id": eid, "counted": False}
                raise IntegrationError("DUPLICATE_EVENT", "event_id already exists with a different payload")
            session = db.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            q = db.execute("SELECT * FROM question_instances WHERE question_id=? AND session_id=?", (question_id, session_id)).fetchone()
            if not session or not q or q["status"] != "ACTIVE": raise IntegrationError("INVALID_QUESTION", "question is not active")
            payload = {"event_id":eid,"session_id":session_id,"question_id":question_id,"learner_id":session["learner_id"],"activity_id":q["activity_id"],"answer":None,"correct":None,"attempt_count":int((context or {}).get("attempt_count", 1)),"timestamp":stamp,"validation_status":status,"c1_context":context}
            db.execute("INSERT INTO interactions VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (eid,session_id,question_id,session["learner_id"],q["activity_id"],None,None,payload["attempt_count"],stamp,(context or {}).get("response_time_ms"),status,json.dumps(payload,sort_keys=True)))
            db.execute("UPDATE question_instances SET status='CANCELLED',answered_at=? WHERE question_id=?", (stamp,question_id))
        return {"status":status,"event_id":eid,"counted":False}

    def reset_synthetic(self) -> None:
        with self.connect() as db:
            ids = [r[0] for r in db.execute("SELECT learner_id FROM learners WHERE synthetic=1")]
            for learner_id in ids:
                db.execute("DELETE FROM profile_exports WHERE learner_id=?", (learner_id,))
                db.execute("DELETE FROM interactions WHERE learner_id=?", (learner_id,))
                db.execute("DELETE FROM question_instances WHERE session_id IN (SELECT session_id FROM sessions WHERE learner_id=?)", (learner_id,))
                db.execute("DELETE FROM recommendations WHERE learner_id=?", (learner_id,))
                db.execute("DELETE FROM sessions WHERE learner_id=?", (learner_id,))
                db.execute("DELETE FROM skill_profiles WHERE learner_id=?", (learner_id,))
                db.execute("DELETE FROM learners WHERE learner_id=?", (learner_id,))

    def seed_synthetic(self) -> None:
        self.reset_synthetic()
        for lid, name, grade in (("DEMO_001","Cold start",3),("DEMO_002","Strong history",3),("DEMO_003","Needs reinforcement",3),("DEMO_004","Uneven profile",4)):
            self.upsert_learner(lid, name, grade, True)
        patterns = {
            "DEMO_002": [("COUNTING", 1)] * 3,
            "DEMO_003": [("COUNTING", 1)] * 3 + [("COMPARISON", 0)] * 3,
            "DEMO_004": [(game, int(game in {"COUNTING","PLACE_VALUE","ADDITION","MULTIPLICATION"})) for game in GAME_ORDER for _ in range(3)],
        }
        base = datetime.now(timezone.utc) - timedelta(days=1)
        for lid, entries in patterns.items():
            session = self.create_or_resume_session(lid)
            for index, (game, outcome) in enumerate(entries):
                activity = {"COUNTING":"CNT_A_01","COMPARISON":"CMP_A_01","ORDERING":"ORD_A_01","PLACE_VALUE":"PV_A_01","ADDITION":"ADD_A_02","SUBTRACTION":"SUB_A_01","MULTIPLICATION":"MUL_A_01","DIVISION":"DIV_A_01"}[game]
                recommendation = {"learner_id":lid,"recommended_activity_id":activity,"game_type":game,"area":GAME_TO_AREA[game],"tier":"Tier A","recommendation_mode":"SEED","reason_code":"SYNTHETIC_FIXTURE","fallback_level":None,"policy_version":"fixture-v1"}
                from ..domain.questions import QuestionFactory
                q = QuestionFactory.generate(game, "Tier A", f"{lid}-{index}")
                self.save_task(session["session_id"], recommendation, q, timestamp=(base + timedelta(minutes=index)).isoformat())
                answer = q.expected_answer if outcome else (q.expected_answer % 25) + 1
                self.record_answer(session["session_id"], q.question_id, answer, timestamp=(base + timedelta(minutes=index)).isoformat())
            self.set_session_status(session["session_id"], "ENDED")
