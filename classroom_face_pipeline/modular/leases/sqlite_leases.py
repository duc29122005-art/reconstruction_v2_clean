from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from classroom_face_pipeline.modular.foundation import canonical_relative_path
from classroom_face_pipeline.modular.registry.base import StageAttemptRef
from classroom_face_pipeline.modular.registry.sqlite_registry import SqliteControlPlaneRegistry

from .base import (
    LeaseConflictError,
    LeaseExpiredError,
    LeaseRef,
    StaleFencingTokenError,
    WorkspaceNotFoundError,
)


class SqliteLeaseStore:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        SqliteControlPlaneRegistry(self.database_path)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=5.0, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    def create_workspace_record(
        self,
        *,
        attempt: StageAttemptRef,
        workspace_id: str,
        relative_path: str,
    ) -> None:
        relative_path = canonical_relative_path(relative_path)
        now = _utc_now()
        try:
            with self._connect() as connection:
                connection.execute(
                    """INSERT INTO workspaces(
                        workspace_id, attempt_id, run_id, stage_id, version,
                        relative_path, lifecycle_status, created_at_utc, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, 'allocated', ?, ?)""",
                    (
                        workspace_id,
                        attempt.attempt_id,
                        attempt.run_id,
                        attempt.stage_id,
                        attempt.version,
                        relative_path,
                        now,
                        now,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise LeaseConflictError(f"Workspace record already exists: {attempt.attempt_id}") from exc

    def set_workspace_status(
        self,
        *,
        workspace_id: str,
        expected_status: str,
        new_status: str,
        fencing_token: int | None = None,
    ) -> None:
        allowed = {
            "allocated": {"running", "abandoned"},
            "running": {"stale", "allocated", "finalizing", "abandoned"},
            "stale": {"running", "abandoned"},
            "finalizing": {"abandoned"},
            "abandoned": set(),
        }
        if new_status not in allowed.get(expected_status, set()):
            raise LeaseConflictError(f"Invalid workspace transition: {expected_status} -> {new_status}")
        if fencing_token is not None:
            self.validate_fencing_token(workspace_id=workspace_id, fencing_token=fencing_token)
        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE workspaces SET lifecycle_status=?, updated_at_utc=?
                   WHERE workspace_id=? AND lifecycle_status=?""",
                (new_status, _utc_now(), workspace_id, expected_status),
            )
        if cursor.rowcount != 1:
            raise LeaseConflictError(f"Workspace compare-and-set failed: {workspace_id}")

    def get_workspace(self, workspace_id: str) -> dict[str, object]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM workspaces WHERE workspace_id=?", (workspace_id,)
            ).fetchone()
        if row is None:
            raise WorkspaceNotFoundError(workspace_id)
        return dict(row)

    def list_workspaces(self, *, run_id: str | None = None) -> tuple[dict[str, object], ...]:
        query = "SELECT * FROM workspaces"
        parameters: tuple[object, ...] = ()
        if run_id is not None:
            query += " WHERE run_id=?"
            parameters = (run_id,)
        query += " ORDER BY run_id, stage_id, version"
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return tuple(dict(row) for row in rows)

    def get_lease_record(self, workspace_id: str) -> dict[str, object] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM leases WHERE workspace_id=?", (workspace_id,)
            ).fetchone()
        return None if row is None else dict(row)

    def mark_expired_active_leases_stale(self) -> tuple[str, ...]:
        now = _utc_now()
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT leases.workspace_id
                     FROM leases
                     JOIN workspaces ON workspaces.workspace_id = leases.workspace_id
                    WHERE leases.lease_status='active'
                      AND leases.expires_at_utc <= ?
                      AND workspaces.lifecycle_status='running'""",
                (now,),
            ).fetchall()
            workspace_ids = tuple(str(row["workspace_id"]) for row in rows)
            for workspace_id in workspace_ids:
                connection.execute(
                    "UPDATE workspaces SET lifecycle_status='stale', updated_at_utc=? WHERE workspace_id=?",
                    (now, workspace_id),
                )
        return workspace_ids

    def release_terminal_attempt_leases(self) -> tuple[str, ...]:
        now = _utc_now()
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT leases.workspace_id
                     FROM leases
                     JOIN workspaces ON workspaces.workspace_id = leases.workspace_id
                     JOIN stage_attempts ON stage_attempts.attempt_id = workspaces.attempt_id
                    WHERE leases.lease_status='active'
                      AND stage_attempts.execution_status IN ('succeeded', 'failed', 'skipped')"""
            ).fetchall()
            workspace_ids = tuple(str(row["workspace_id"]) for row in rows)
            for workspace_id in workspace_ids:
                connection.execute(
                    """UPDATE leases
                          SET lease_status='released', last_heartbeat_utc=?
                        WHERE workspace_id=? AND lease_status='active'""",
                    (now, workspace_id),
                )
        return workspace_ids

    def acquire(self, *, workspace_id: str, owner_id: str, ttl_seconds: int) -> LeaseRef:
        _validate_ttl_owner(ttl_seconds, owner_id)
        now = _utc_datetime()
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                workspace = connection.execute(
                    "SELECT lifecycle_status FROM workspaces WHERE workspace_id=?", (workspace_id,)
                ).fetchone()
                if workspace is None:
                    raise WorkspaceNotFoundError(workspace_id)
                if workspace["lifecycle_status"] in {"finalizing", "abandoned"}:
                    raise LeaseConflictError(
                        f"Workspace cannot be leased in {workspace['lifecycle_status']} state"
                    )
                previous = connection.execute(
                    "SELECT * FROM leases WHERE workspace_id=?", (workspace_id,)
                ).fetchone()
                if previous is not None and previous["lease_status"] == "active":
                    if _parse_utc(previous["expires_at_utc"]) > now:
                        raise LeaseConflictError(f"Workspace already has an active lease: {workspace_id}")
                    connection.execute(
                        "UPDATE workspaces SET lifecycle_status='stale', updated_at_utc=? WHERE workspace_id=?",
                        (_format_utc(now), workspace_id),
                    )
                token = 1 if previous is None else int(previous["fencing_token"]) + 1
                issued = _format_utc(now)
                expires = _format_utc(now + timedelta(seconds=ttl_seconds))
                lease_id = str(uuid.uuid4())
                connection.execute(
                    """INSERT INTO leases(
                        workspace_id, lease_id, owner_id, fencing_token,
                        issued_at_utc, expires_at_utc, last_heartbeat_utc, lease_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active')
                    ON CONFLICT(workspace_id) DO UPDATE SET
                        lease_id=excluded.lease_id,
                        owner_id=excluded.owner_id,
                        fencing_token=excluded.fencing_token,
                        issued_at_utc=excluded.issued_at_utc,
                        expires_at_utc=excluded.expires_at_utc,
                        last_heartbeat_utc=excluded.last_heartbeat_utc,
                        lease_status='active'
                    """,
                    (workspace_id, lease_id, owner_id, token, issued, expires, issued),
                )
                connection.execute(
                    "UPDATE workspaces SET lifecycle_status='running', updated_at_utc=? WHERE workspace_id=?",
                    (issued, workspace_id),
                )
                connection.commit()
                return LeaseRef(workspace_id, lease_id, owner_id, token, issued, expires)
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    def heartbeat(self, *, lease: LeaseRef, ttl_seconds: int) -> LeaseRef:
        _validate_ttl_owner(ttl_seconds, lease.owner_id)
        now = _utc_datetime()
        expires = now + timedelta(seconds=ttl_seconds)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM leases WHERE workspace_id=?", (lease.workspace_id,)
            ).fetchone()
            _validate_matching_lease(row, lease, now)
            cursor = connection.execute(
                """UPDATE leases SET expires_at_utc=?, last_heartbeat_utc=?
                   WHERE workspace_id=? AND lease_id=? AND owner_id=?
                     AND fencing_token=? AND lease_status='active'""",
                (
                    _format_utc(expires),
                    _format_utc(now),
                    lease.workspace_id,
                    lease.lease_id,
                    lease.owner_id,
                    lease.fencing_token,
                ),
            )
        if cursor.rowcount != 1:
            raise StaleFencingTokenError("SYSTEM_LEASE_LOST")
        return LeaseRef(
            lease.workspace_id,
            lease.lease_id,
            lease.owner_id,
            lease.fencing_token,
            lease.issued_at_utc,
            _format_utc(expires),
        )

    def release(self, *, lease: LeaseRef) -> None:
        now = _utc_datetime()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM leases WHERE workspace_id=?", (lease.workspace_id,)
            ).fetchone()
            _validate_matching_lease(row, lease, now, allow_expired=True)
            cursor = connection.execute(
                """UPDATE leases SET lease_status='released', last_heartbeat_utc=?
                   WHERE workspace_id=? AND lease_id=? AND owner_id=?
                     AND fencing_token=? AND lease_status='active'""",
                (
                    _format_utc(now),
                    lease.workspace_id,
                    lease.lease_id,
                    lease.owner_id,
                    lease.fencing_token,
                ),
            )
            if cursor.rowcount == 1:
                connection.execute(
                    """UPDATE workspaces SET lifecycle_status='allocated', updated_at_utc=?
                       WHERE workspace_id=? AND lifecycle_status='running'""",
                    (_format_utc(now), lease.workspace_id),
                )
        if cursor.rowcount != 1:
            raise LeaseConflictError("Lease release did not match current owner/token")

    def validate_fencing_token(self, *, workspace_id: str, fencing_token: int) -> None:
        now = _utc_datetime()
        with self._connect() as connection:
            row = connection.execute(
                "SELECT fencing_token, expires_at_utc, lease_status FROM leases WHERE workspace_id=?",
                (workspace_id,),
            ).fetchone()
        if row is None or row["lease_status"] != "active":
            raise LeaseExpiredError("SYSTEM_LEASE_EXPIRED")
        if int(row["fencing_token"]) != fencing_token:
            raise StaleFencingTokenError("SYSTEM_STALE_FENCING_TOKEN")
        if _parse_utc(row["expires_at_utc"]) <= now:
            raise LeaseExpiredError("SYSTEM_LEASE_EXPIRED")

    def is_active(self, workspace_id: str) -> bool:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT * FROM leases WHERE workspace_id=?", (workspace_id,)
                ).fetchone()
            return bool(
                row is not None
                and row["lease_status"] == "active"
                and _parse_utc(row["expires_at_utc"]) > _utc_datetime()
            )
        except (ValueError, TypeError):
            return False


def _validate_matching_lease(
    row: sqlite3.Row | None,
    lease: LeaseRef,
    now: datetime,
    *,
    allow_expired: bool = False,
) -> None:
    if row is None or row["lease_status"] != "active":
        raise LeaseExpiredError("SYSTEM_LEASE_EXPIRED")
    if (
        row["lease_id"] != lease.lease_id
        or row["owner_id"] != lease.owner_id
        or int(row["fencing_token"]) != lease.fencing_token
    ):
        raise StaleFencingTokenError("SYSTEM_STALE_FENCING_TOKEN")
    if not allow_expired and _parse_utc(row["expires_at_utc"]) <= now:
        raise LeaseExpiredError("SYSTEM_LEASE_EXPIRED")


def _validate_ttl_owner(ttl_seconds: int, owner_id: str) -> None:
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be positive")
    if not owner_id:
        raise ValueError("owner_id must not be empty")


def _utc_datetime() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now() -> str:
    return _format_utc(_utc_datetime())


def _format_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(timezone.utc)
