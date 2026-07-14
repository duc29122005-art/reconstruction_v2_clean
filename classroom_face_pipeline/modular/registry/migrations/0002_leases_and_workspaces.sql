PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS workspaces (
    workspace_id TEXT PRIMARY KEY,
    attempt_id TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL,
    stage_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    relative_path TEXT NOT NULL UNIQUE,
    lifecycle_status TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    FOREIGN KEY (attempt_id) REFERENCES stage_attempts(attempt_id)
);

CREATE TABLE IF NOT EXISTS leases (
    workspace_id TEXT PRIMARY KEY,
    lease_id TEXT NOT NULL UNIQUE,
    owner_id TEXT NOT NULL,
    fencing_token INTEGER NOT NULL,
    issued_at_utc TEXT NOT NULL,
    expires_at_utc TEXT NOT NULL,
    last_heartbeat_utc TEXT NOT NULL,
    lease_status TEXT NOT NULL,
    FOREIGN KEY (workspace_id) REFERENCES workspaces(workspace_id)
);

CREATE INDEX IF NOT EXISTS idx_leases_expiry ON leases(expires_at_utc);

