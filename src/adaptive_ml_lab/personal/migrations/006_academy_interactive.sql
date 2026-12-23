-- Migration 006: Versioned interactive Academy tables with composite foreign keys.
-- Preserves all 001..005 tables and personal learning/project history untouched.

CREATE TABLE academy_question(
  package TEXT NOT NULL,
  version INTEGER NOT NULL,
  question_id TEXT NOT NULL,
  topic TEXT NOT NULL REFERENCES topic(id),
  difficulty TEXT NOT NULL CHECK(difficulty IN ('Foundation','Application','Advanced','Engineering')),
  modality TEXT NOT NULL CHECK(modality IN ('numerical','conceptual_mcq','code_completion','debugging','design_analysis')),
  grading_mode TEXT NOT NULL CHECK(grading_mode IN ('objective_auto','rubric_human_review')),
  prompt TEXT NOT NULL,
  choices_json TEXT,
  code_context TEXT,
  estimated_prereqs_json TEXT NOT NULL DEFAULT '[]',
  PRIMARY KEY(package, version, question_id),
  FOREIGN KEY(package, version) REFERENCES academy(package, version)
);

CREATE INDEX academy_question_topic_idx ON academy_question(topic, package, version);

-- Server-side separated answer keys; NEVER serialized by student-facing GET APIs.
CREATE TABLE academy_answer_key(
  package TEXT NOT NULL,
  version INTEGER NOT NULL,
  question_id TEXT NOT NULL,
  correct_answer_json TEXT NOT NULL,
  numeric_tolerance REAL,
  evaluation_criteria_json TEXT,
  step_by_step_solution TEXT NOT NULL,
  common_mistakes_json TEXT NOT NULL DEFAULT '[]',
  PRIMARY KEY(package, version, question_id),
  FOREIGN KEY(package, version, question_id) REFERENCES academy_question(package, version, question_id)
);

-- One quiz_session = ONE assessment occasion linked to ONE activity(kind='attempt') row.
CREATE TABLE quiz_session(
  session_id TEXT PRIMARY KEY,
  activity_id TEXT NOT NULL UNIQUE REFERENCES activity(id),
  package TEXT NOT NULL,
  version INTEGER NOT NULL,
  topic TEXT NOT NULL REFERENCES topic(id),
  submitted_at TEXT NOT NULL,
  auto_score REAL NOT NULL,
  auto_possible REAL NOT NULL,
  human_review_count INTEGER NOT NULL DEFAULT 0,
  is_correlated_retry INTEGER NOT NULL DEFAULT 0 CHECK(is_correlated_retry IN (0,1)),
  FOREIGN KEY(package, version) REFERENCES academy(package, version)
);

CREATE INDEX quiz_session_topic_time_idx ON quiz_session(topic, submitted_at);

CREATE TABLE quiz_response(
  session_id TEXT NOT NULL REFERENCES quiz_session(session_id) ON DELETE CASCADE,
  package TEXT NOT NULL,
  version INTEGER NOT NULL,
  question_id TEXT NOT NULL,
  submitted_answer_json TEXT NOT NULL,
  is_correct INTEGER CHECK(is_correct IN (0,1) OR is_correct IS NULL),
  grading_mode TEXT NOT NULL CHECK(grading_mode IN ('objective_auto','rubric_human_review')),
  PRIMARY KEY(session_id, question_id),
  FOREIGN KEY(package, version, question_id) REFERENCES academy_question(package, version, question_id)
);

CREATE TABLE academy_lab(
  package TEXT NOT NULL,
  version INTEGER NOT NULL,
  lab_id TEXT NOT NULL,
  slug TEXT NOT NULL,
  title TEXT NOT NULL,
  topic_ids_json TEXT NOT NULL DEFAULT '[]',
  compute_tier TEXT NOT NULL CHECK(compute_tier IN ('cpu_only','cpu_core_optional_gpu')),
  estimated_minutes INTEGER NOT NULL DEFAULT 30,
  readme_md TEXT NOT NULL,
  starter_py TEXT NOT NULL,
  data_generator_py TEXT NOT NULL,
  test_lab_py TEXT NOT NULL,
  PRIMARY KEY(package, version, lab_id),
  FOREIGN KEY(package, version) REFERENCES academy(package, version)
);

CREATE TABLE lab_progress(
  package TEXT NOT NULL,
  version INTEGER NOT NULL,
  lab_id TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('not-started','downloaded','tests-passed','completed')),
  updated_at TEXT NOT NULL,
  notes TEXT NOT NULL DEFAULT '',
  PRIMARY KEY(package, version, lab_id),
  FOREIGN KEY(package, version, lab_id) REFERENCES academy_lab(package, version, lab_id)
);

CREATE TABLE academy_capstone(
  package TEXT NOT NULL,
  version INTEGER NOT NULL,
  capstone_id TEXT NOT NULL,
  slug TEXT NOT NULL,
  title TEXT NOT NULL,
  difficulty TEXT NOT NULL,
  topic_ids_json TEXT NOT NULL DEFAULT '[]',
  compute_tier TEXT NOT NULL,
  body_md TEXT NOT NULL,
  milestones_json TEXT NOT NULL DEFAULT '[]',
  PRIMARY KEY(package, version, capstone_id),
  FOREIGN KEY(package, version) REFERENCES academy(package, version)
);

-- Informational capstone-to-project link; NEVER mutates learning activity or mastery.
CREATE TABLE project_capstone(
  project TEXT PRIMARY KEY REFERENCES project(id) ON DELETE CASCADE,
  package TEXT NOT NULL,
  version INTEGER NOT NULL,
  capstone_id TEXT NOT NULL,
  FOREIGN KEY(package, version, capstone_id) REFERENCES academy_capstone(package, version, capstone_id)
);
