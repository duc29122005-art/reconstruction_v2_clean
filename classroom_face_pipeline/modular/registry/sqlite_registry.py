from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from classroom_face_pipeline.modular.foundation import (
    ExecutionStatus,
    GateStatus,
    PackageRef,
    PipelineMode,
    RunDefinition,
    StageDefinition,
    VideoInputRef,
    canonical_hash,
    canonical_json_bytes,
    canonical_relative_path,
    normalize_domain_object,
    validate_execution_gate,
)

from .base import (
    ConcurrentStateTransitionError,
    ImmutableRecordConflictError,
    InvalidStateTransitionError,
    PackageAlreadyRegisteredError,
    PackageNotFoundError,
    RegistryError,
    RunAlreadyExistsError,
    RunNotFoundError,
    StageAttemptNotFoundError,
    StageAttemptRef,
)
from .schema import SCHEMA_VERSION, migration_resource


_EXECUTION_TRANSITIONS = {
    ExecutionStatus.PENDING: {
        ExecutionStatus.RUNNING,
        ExecutionStatus.FAILED,
        ExecutionStatus.SKIPPED,
    },
    ExecutionStatus.RUNNING: {ExecutionStatus.SUCCEEDED, ExecutionStatus.FAILED},
    ExecutionStatus.SUCCEEDED: set(),
    ExecutionStatus.FAILED: set(),
    ExecutionStatus.SKIPPED: set(),
}


class SqliteControlPlaneRegistry:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path,
            timeout=5.0,
            isolation_level=None,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA synchronous = FULL")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            for version in range(1, SCHEMA_VERSION + 1):
                migration_path = Path(__file__).parent / migration_resource(version)
                sql = migration_path.read_text(encoding="utf-8")
                connection.executescript(sql)
                connection.execute(
                    "INSERT OR IGNORE INTO schema_migrations(version, applied_at_utc) VALUES (?, ?)",
                    (version, _utc_now()),
                )

    def create_run(self, run: RunDefinition) -> None:
        payload = canonical_json_bytes(run).decode("utf-8").strip()
        definition_hash = canonical_hash(run)
        try:
            with self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """
                    INSERT INTO runs(
                        run_id, pipeline_mode, primary_video_uri,
                        primary_video_checksum, primary_video_media_type,
                        primary_video_size_bytes, first_stage, last_stage,
                        definition_json, definition_hash, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run.run_id,
                        run.pipeline_mode.value,
                        run.primary_video.source_uri,
                        run.primary_video.checksum,
                        run.primary_video.media_type,
                        run.primary_video.size_bytes,
                        run.first_stage,
                        run.last_stage,
                        payload,
                        definition_hash,
                        _utc_now(),
                    ),
                )
                connection.commit()
        except sqlite3.IntegrityError as exc:
            raise RunAlreadyExistsError(run.run_id) from exc

    def get_run(self, run_id: str) -> RunDefinition:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        return RunDefinition(
            run_id=row["run_id"],
            pipeline_mode=PipelineMode(row["pipeline_mode"]),
            primary_video=VideoInputRef(
                source_uri=row["primary_video_uri"],
                checksum=row["primary_video_checksum"],
                media_type=row["primary_video_media_type"],
                size_bytes=row["primary_video_size_bytes"],
            ),
            first_stage=row["first_stage"],
            last_stage=row["last_stage"],
        )

    def register_stage_definition(
        self, definition: StageDefinition, definition_hash: str
    ) -> None:
        calculated = definition.definition_hash
        if definition_hash != calculated:
            raise ImmutableRecordConflictError("Stage definition hash does not match definition")
        payload = canonical_json_bytes(definition).decode("utf-8").strip()
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT definition_hash FROM stage_definitions WHERE stage_id=? AND definition_version=?",
                (definition.stage_id, definition.definition_version),
            ).fetchone()
            if existing is not None:
                if existing["definition_hash"] != definition_hash:
                    raise ImmutableRecordConflictError(
                        f"Immutable stage definition conflict: {definition.stage_id}/{definition.definition_version}"
                    )
                return
            try:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """INSERT INTO stage_definitions(
                        stage_id, definition_version, definition_hash,
                        definition_json, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?)""",
                    (
                        definition.stage_id,
                        definition.definition_version,
                        definition_hash,
                        payload,
                        _utc_now(),
                    ),
                )
                connection.commit()
            except sqlite3.IntegrityError as exc:
                raise ImmutableRecordConflictError(str(exc)) from exc

    def allocate_stage_attempt(
        self,
        *,
        run_id: str,
        stage_id: str,
        definition_version: str,
        definition_hash: str,
    ) -> StageAttemptRef:
        with self._connect() as connection:
            try:
                connection.execute("BEGIN IMMEDIATE")
                if connection.execute("SELECT 1 FROM runs WHERE run_id=?", (run_id,)).fetchone() is None:
                    raise RunNotFoundError(run_id)
                definition = connection.execute(
                    """SELECT 1 FROM stage_definitions
                       WHERE stage_id=? AND definition_version=? AND definition_hash=?""",
                    (stage_id, definition_version, definition_hash),
                ).fetchone()
                if definition is None:
                    raise ImmutableRecordConflictError("Stage definition is not registered or hash mismatched")
                row = connection.execute(
                    "SELECT COALESCE(MAX(version), 0) AS version FROM stage_attempts WHERE run_id=? AND stage_id=?",
                    (run_id, stage_id),
                ).fetchone()
                version = int(row["version"]) + 1
                attempt_id = _attempt_id(run_id, stage_id, version)
                connection.execute(
                    """INSERT INTO stage_attempts(
                        attempt_id, run_id, stage_id, version,
                        definition_version, definition_hash, execution_status,
                        created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        attempt_id,
                        run_id,
                        stage_id,
                        version,
                        definition_version,
                        definition_hash,
                        ExecutionStatus.PENDING.value,
                        _utc_now(),
                    ),
                )
                connection.commit()
                return StageAttemptRef(run_id, stage_id, version, attempt_id)
            except Exception:
                if connection.in_transaction:
                    connection.rollback()
                raise

    def update_stage_execution_status(
        self,
        *,
        attempt: StageAttemptRef,
        expected_status: ExecutionStatus,
        new_status: ExecutionStatus,
    ) -> None:
        _validate_transition(expected_status, new_status)
        started = _utc_now() if new_status == ExecutionStatus.RUNNING else None
        finished = _utc_now() if new_status in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.SKIPPED,
        } else None
        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE stage_attempts
                   SET execution_status=?,
                       started_at_utc=COALESCE(started_at_utc, ?),
                       finished_at_utc=COALESCE(finished_at_utc, ?)
                   WHERE attempt_id=? AND run_id=? AND stage_id=? AND version=?
                     AND execution_status=?""",
                (
                    new_status.value,
                    started,
                    finished,
                    attempt.attempt_id,
                    attempt.run_id,
                    attempt.stage_id,
                    attempt.version,
                    expected_status.value,
                ),
            )
        if cursor.rowcount != 1:
            raise ConcurrentStateTransitionError(
                f"Compare-and-set failed for {attempt.attempt_id}: expected {expected_status.value}"
            )

    def create_identity_execution(
        self, *, attempt: StageAttemptRef, identity_key: str
    ) -> None:
        if not identity_key:
            raise ValueError("identity_key must not be empty")
        try:
            with self._connect() as connection:
                connection.execute(
                    """INSERT INTO identity_executions(
                        attempt_id, identity_key, execution_status, gate_status
                    ) VALUES (?, ?, ?, ?)""",
                    (
                        attempt.attempt_id,
                        identity_key,
                        ExecutionStatus.PENDING.value,
                        GateStatus.NOT_EVALUATED.value,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ImmutableRecordConflictError(
                f"Identity execution already exists: {attempt.attempt_id}/{identity_key}"
            ) from exc

    def set_identity_execution_status(
        self,
        *,
        attempt: StageAttemptRef,
        identity_key: str,
        expected_status: ExecutionStatus,
        new_status: ExecutionStatus,
        reason_codes: tuple[str, ...] = (),
    ) -> None:
        _validate_transition(expected_status, new_status)
        validate_execution_gate(new_status, GateStatus.NOT_EVALUATED)
        started = _utc_now() if new_status == ExecutionStatus.RUNNING else None
        finished = _utc_now() if new_status in {
            ExecutionStatus.SUCCEEDED,
            ExecutionStatus.FAILED,
            ExecutionStatus.SKIPPED,
        } else None
        with self._connect() as connection:
            cursor = connection.execute(
                """UPDATE identity_executions
                   SET execution_status=?, reason_codes_json=?,
                       started_at_utc=COALESCE(started_at_utc, ?),
                       finished_at_utc=COALESCE(finished_at_utc, ?)
                   WHERE attempt_id=? AND identity_key=? AND execution_status=?""",
                (
                    new_status.value,
                    _canonical_json_text(reason_codes),
                    started,
                    finished,
                    attempt.attempt_id,
                    identity_key,
                    expected_status.value,
                ),
            )
        if cursor.rowcount != 1:
            raise ConcurrentStateTransitionError(
                f"Identity compare-and-set failed: {attempt.attempt_id}/{identity_key}"
            )

    def set_identity_gate_status(
        self,
        *,
        attempt: StageAttemptRef,
        identity_key: str,
        expected_status: GateStatus,
        new_status: GateStatus,
    ) -> None:
        if expected_status != GateStatus.NOT_EVALUATED or new_status == GateStatus.NOT_EVALUATED:
            raise InvalidStateTransitionError(
                f"Invalid identity gate transition: {expected_status.value} -> {new_status.value}"
            )
        with self._connect() as connection:
            row = connection.execute(
                "SELECT execution_status FROM identity_executions WHERE attempt_id=? AND identity_key=?",
                (attempt.attempt_id, identity_key),
            ).fetchone()
            if row is None:
                raise StageAttemptNotFoundError(f"Unknown identity: {identity_key}")
            validate_execution_gate(ExecutionStatus(row["execution_status"]), new_status)
            cursor = connection.execute(
                """UPDATE identity_executions SET gate_status=?
                   WHERE attempt_id=? AND identity_key=? AND gate_status=?""",
                (new_status.value, attempt.attempt_id, identity_key, expected_status.value),
            )
        if cursor.rowcount != 1:
            raise ConcurrentStateTransitionError(
                f"Identity gate compare-and-set failed: {attempt.attempt_id}/{identity_key}"
            )

    def register_package(self, package_ref: PackageRef) -> None:
        version = _parse_version(package_ref.version)
        canonical_path = canonical_relative_path(package_ref.package_path)
        if not package_ref.archive_hash:
            raise RegistryError("Package registration requires archive_hash")
        if not package_ref.stage_definition_hash:
            raise RegistryError("Package registration requires stage_definition_hash")
        if not package_ref.schema_name or not package_ref.schema_version:
            raise RegistryError("Package registration requires schema identity")
        with self._connect() as connection:
            attempt = connection.execute(
                """SELECT execution_status, definition_hash FROM stage_attempts
                   WHERE run_id=? AND stage_id=? AND version=?""",
                (package_ref.run_id, package_ref.stage_id, version),
            ).fetchone()
            if attempt is None:
                raise StageAttemptNotFoundError(
                    f"Unknown stage attempt: {package_ref.run_id}/{package_ref.stage_id}/v{version:03d}"
                )
            if attempt["execution_status"] != ExecutionStatus.SUCCEEDED.value:
                raise RegistryError("Only succeeded stage attempts may register packages")
            if attempt["definition_hash"] != package_ref.stage_definition_hash:
                raise ImmutableRecordConflictError("Package stage-definition hash does not match attempt")
            payload_value = normalize_domain_object(package_ref)
            payload_value["package_path"] = canonical_path
            payload = _canonical_json_text(payload_value)
            now = _utc_now()
            try:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    """INSERT INTO package_refs(
                        run_id, stage_id, version, package_path, content_hash,
                        archive_hash, terminal_status, stage_definition_hash,
                        schema_name, schema_version, created_at_utc,
                        registered_at_utc, package_ref_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        package_ref.run_id,
                        package_ref.stage_id,
                        version,
                        canonical_path,
                        package_ref.content_hash,
                        package_ref.archive_hash,
                        package_ref.terminal_status,
                        package_ref.stage_definition_hash,
                        package_ref.schema_name,
                        package_ref.schema_version,
                        now,
                        now,
                        payload,
                    ),
                )
                connection.commit()
            except sqlite3.IntegrityError as exc:
                raise PackageAlreadyRegisteredError(
                    f"Package already registered: {package_ref.run_id}/{package_ref.stage_id}/{package_ref.version}"
                ) from exc

    def get_package(self, *, run_id: str, stage_id: str, version: int) -> PackageRef:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM package_refs WHERE run_id=? AND stage_id=? AND version=?",
                (run_id, stage_id, version),
            ).fetchone()
        if row is None:
            raise PackageNotFoundError(f"{run_id}/{stage_id}/v{version:03d}")
        return PackageRef(
            run_id=row["run_id"],
            stage_id=row["stage_id"],
            version=f"v{int(row['version']):03d}",
            package_path=row["package_path"],
            content_hash=row["content_hash"],
            archive_hash=row["archive_hash"],
            terminal_status=row["terminal_status"],
            stage_definition_hash=row["stage_definition_hash"],
            schema_name=row["schema_name"],
            schema_version=row["schema_version"],
        )

    def package_exists(self, *, run_id: str, stage_id: str, version: int) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM package_refs WHERE run_id=? AND stage_id=? AND version=?",
                (run_id, stage_id, version),
            ).fetchone()
        return row is not None

    def list_package_refs(self, *, run_id: str | None = None) -> tuple[PackageRef, ...]:
        query = "SELECT * FROM package_refs"
        parameters: tuple[Any, ...] = ()
        if run_id is not None:
            query += " WHERE run_id=?"
            parameters = (run_id,)
        query += " ORDER BY run_id, stage_id, version"
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return tuple(
            PackageRef(
                run_id=row["run_id"],
                stage_id=row["stage_id"],
                version=f"v{int(row['version']):03d}",
                package_path=row["package_path"],
                content_hash=row["content_hash"],
                archive_hash=row["archive_hash"],
                terminal_status=row["terminal_status"],
                stage_definition_hash=row["stage_definition_hash"],
                schema_name=row["schema_name"],
                schema_version=row["schema_version"],
            )
            for row in rows
        )

    def get_stage_attempt_record(
        self, *, run_id: str, stage_id: str, version: int
    ) -> dict[str, Any]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM stage_attempts WHERE run_id=? AND stage_id=? AND version=?",
                (run_id, stage_id, version),
            ).fetchone()
        if row is None:
            raise StageAttemptNotFoundError(f"{run_id}/{stage_id}/v{version:03d}")
        return dict(row)

    def list_stage_attempts(self, *, run_id: str | None = None) -> tuple[dict[str, Any], ...]:
        query = "SELECT * FROM stage_attempts"
        parameters: tuple[Any, ...] = ()
        if run_id is not None:
            query += " WHERE run_id=?"
            parameters = (run_id,)
        query += " ORDER BY run_id, stage_id, version"
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return tuple(dict(row) for row in rows)

    def add_audit_record(
        self,
        *,
        run_id: str,
        action: str,
        actor: str,
        reason: str = "",
        payload: Any = None,
        stage_id: str | None = None,
        version: int | None = None,
        identity_key: str | None = None,
    ) -> str:
        audit_id = str(uuid.uuid4())
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO audit_records(
                    audit_id, run_id, stage_id, version, identity_key,
                    action, actor, reason, payload_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    audit_id,
                    run_id,
                    stage_id,
                    version,
                    identity_key,
                    action,
                    actor,
                    reason,
                    _canonical_json_text(payload or {}),
                    _utc_now(),
                ),
            )
        return audit_id

    def pragma(self, name: str) -> Any:
        if name not in {"foreign_keys", "journal_mode", "busy_timeout", "synchronous"}:
            raise ValueError(f"Unsupported pragma: {name}")
        with self._connect() as connection:
            return connection.execute(f"PRAGMA {name}").fetchone()[0]


def format_stage_version(version: int) -> str:
    if version < 1:
        raise ValueError("Stage version must be positive")
    return f"v{version:03d}"


def _validate_transition(expected: ExecutionStatus, new: ExecutionStatus) -> None:
    if new not in _EXECUTION_TRANSITIONS[expected]:
        raise InvalidStateTransitionError(f"Invalid execution transition: {expected.value} -> {new.value}")


def _attempt_id(run_id: str, stage_id: str, version: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"pipeline:{run_id}:{stage_id}:{version}"))


def _parse_version(value: str) -> int:
    if not value.startswith("v") or not value[1:].isdigit():
        raise ValueError(f"Invalid package version: {value}")
    return int(value[1:])


def _canonical_json_text(value: Any) -> str:
    return canonical_json_bytes(value).decode("utf-8").strip()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
