PRAGMA foreign_keys = ON;

CREATE INDEX IF NOT EXISTS interactions_learner_session_idx ON interactions(learner_id,session_id,timestamp);
CREATE INDEX IF NOT EXISTS interactions_question_idx ON interactions(question_id);
CREATE INDEX IF NOT EXISTS questions_session_idx ON question_instances(session_id,created_at);
CREATE INDEX IF NOT EXISTS recommendations_learner_session_idx ON recommendations(learner_id,session_id,created_at);

CREATE TABLE IF NOT EXISTS learner_familiarization(
  learner_id TEXT PRIMARY KEY REFERENCES learners(learner_id),
  demonstration_completed INTEGER NOT NULL DEFAULT 0 CHECK(demonstration_completed IN (0,1)),
  instruction_acknowledged INTEGER NOT NULL DEFAULT 0 CHECK(instruction_acknowledged IN (0,1)),
  trials_completed INTEGER NOT NULL DEFAULT 0 CHECK(trials_completed BETWEEN 0 AND 3),
  familiarized_at TEXT,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS v3_session_state(
  session_id TEXT PRIMARY KEY REFERENCES sessions(session_id),
  trial_index INTEGER NOT NULL DEFAULT 0,
  stage3_initialized INTEGER NOT NULL DEFAULT 0,
  obligations_json TEXT NOT NULL DEFAULT '[]',
  supervisor_stop_reason TEXT,
  repeat_familiarization INTEGER NOT NULL DEFAULT 0 CHECK(repeat_familiarization IN (0,1)),
  demonstration_completed INTEGER NOT NULL DEFAULT 0 CHECK(demonstration_completed IN (0,1)),
  instruction_acknowledged INTEGER NOT NULL DEFAULT 0 CHECK(instruction_acknowledged IN (0,1)),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS v3_trial_outcomes(
  trial_event_id TEXT PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(session_id),
  question_id TEXT NOT NULL REFERENCES question_instances(question_id),
  trial_number INTEGER NOT NULL CHECK(trial_number BETWEEN 1 AND 3),
  outcome_status TEXT NOT NULL,
  timestamp TEXT NOT NULL,
  UNIQUE(session_id,trial_number)
);

INSERT OR IGNORE INTO learner_familiarization(
  learner_id, demonstration_completed, instruction_acknowledged,
  trials_completed, familiarized_at, updated_at
)
SELECT learner_id, 0, 0, 0, NULL, datetime('now') FROM learners;

INSERT OR IGNORE INTO schema_migrations(version,applied_at) VALUES(2,datetime('now'));
