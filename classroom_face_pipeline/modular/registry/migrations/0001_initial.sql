PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    pipeline_mode TEXT NOT NULL,
    primary_video_uri TEXT NOT NULL,
    primary_video_checksum TEXT NOT NULL,
    primary_video_media_type TEXT NOT NULL,
    primary_video_size_bytes INTEGER,
    first_stage TEXT NOT NULL,
    last_stage TEXT NOT NULL,
    definition_json TEXT NOT NULL,
    definition_hash TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stage_definitions (
    stage_id TEXT NOT NULL,
    definition_version TEXT NOT NULL,
    definition_hash TEXT NOT NULL,
    definition_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    PRIMARY KEY (stage_id, definition_version),
    UNIQUE (definition_hash)
);

CREATE TABLE IF NOT EXISTS stage_attempts (
    attempt_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    stage_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    definition_version TEXT NOT NULL,
    definition_hash TEXT NOT NULL,
    execution_status TEXT NOT NULL,
    has_identity_failures INTEGER NOT NULL DEFAULT 0,
    created_at_utc TEXT NOT NULL,
    started_at_utc TEXT,
    finished_at_utc TEXT,
    failure_reason_code TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(run_id),
    UNIQUE (run_id, stage_id, version)
);

CREATE TABLE IF NOT EXISTS identity_executions (
    attempt_id TEXT NOT NULL,
    identity_key TEXT NOT NULL,
    execution_status TEXT NOT NULL,
    gate_status TEXT NOT NULL,
    result_hash TEXT,
    reason_codes_json TEXT NOT NULL DEFAULT '[]',
    started_at_utc TEXT,
    finished_at_utc TEXT,
    PRIMARY KEY (attempt_id, identity_key),
    FOREIGN KEY (attempt_id) REFERENCES stage_attempts(attempt_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS package_refs (
    run_id TEXT NOT NULL,
    stage_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    package_path TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    archive_hash TEXT NOT NULL,
    terminal_status TEXT NOT NULL,
    stage_definition_hash TEXT NOT NULL,
    schema_name TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    registered_at_utc TEXT NOT NULL,
    package_ref_json TEXT NOT NULL,
    PRIMARY KEY (run_id, stage_id, version),
    UNIQUE (package_path),
    FOREIGN KEY (run_id, stage_id, version)
        REFERENCES stage_attempts(run_id, stage_id, version)
);

CREATE TABLE IF NOT EXISTS audit_records (
    audit_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    stage_id TEXT,
    version INTEGER,
    identity_key TEXT,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT,
    payload_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

