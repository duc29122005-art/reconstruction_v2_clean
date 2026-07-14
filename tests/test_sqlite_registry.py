import sqlite3

import pytest

from classroom_face_pipeline.modular.foundation import ExecutionStatus, GateStatus, PackageRef
from classroom_face_pipeline.modular.registry import (
    ConcurrentStateTransitionError,
    ImmutableRecordConflictError,
    InvalidStateTransitionError,
    PackageAlreadyRegisteredError,
    RegistryError,
    SqliteControlPlaneRegistry,
)

from registry_test_helpers import prepared_registry


def _attempt(registry, run, definition):
    return registry.allocate_stage_attempt(
        run_id=run.run_id,
        stage_id=definition.stage_id,
        definition_version=definition.definition_version,
        definition_hash=definition.definition_hash,
    )


def _succeed(registry, attempt) -> None:
    registry.update_stage_execution_status(
        attempt=attempt,
        expected_status=ExecutionStatus.PENDING,
        new_status=ExecutionStatus.RUNNING,
    )
    registry.update_stage_execution_status(
        attempt=attempt,
        expected_status=ExecutionStatus.RUNNING,
        new_status=ExecutionStatus.SUCCEEDED,
    )


def _package(run, definition, version=1, path="packages/run/stage/v001") -> PackageRef:
    return PackageRef(
        run_id=run.run_id,
        stage_id=definition.stage_id,
        version=f"v{version:03d}",
        package_path=path,
        content_hash="sha256:" + "b" * 64,
        archive_hash="sha256:" + "c" * 64,
        stage_definition_hash=definition.definition_hash,
        schema_name="video_index_package",
        schema_version="1.0.0",
    )


def test_stage_transition_uses_compare_and_set(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    attempt = _attempt(registry, run, definition)
    registry.update_stage_execution_status(
        attempt=attempt, expected_status=ExecutionStatus.PENDING,
        new_status=ExecutionStatus.RUNNING,
    )
    with pytest.raises(ConcurrentStateTransitionError):
        registry.update_stage_execution_status(
            attempt=attempt, expected_status=ExecutionStatus.PENDING,
            new_status=ExecutionStatus.RUNNING,
        )


def test_invalid_stage_transition_is_rejected(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    attempt = _attempt(registry, run, definition)
    with pytest.raises(InvalidStateTransitionError):
        registry.update_stage_execution_status(
            attempt=attempt, expected_status=ExecutionStatus.PENDING,
            new_status=ExecutionStatus.SUCCEEDED,
        )


def test_failed_identity_keeps_gate_not_evaluated(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    attempt = _attempt(registry, run, definition)
    registry.create_identity_execution(attempt=attempt, identity_key="person_0001")
    registry.set_identity_execution_status(
        attempt=attempt, identity_key="person_0001",
        expected_status=ExecutionStatus.PENDING, new_status=ExecutionStatus.FAILED,
        reason_codes=("MODEL_INFERENCE_FAILED",),
    )
    with pytest.raises(ValueError, match="Approved gate requires"):
        registry.set_identity_gate_status(
            attempt=attempt, identity_key="person_0001",
            expected_status=GateStatus.NOT_EVALUATED, new_status=GateStatus.APPROVED,
        )


def test_approved_identity_requires_succeeded_execution(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    attempt = _attempt(registry, run, definition)
    registry.create_identity_execution(attempt=attempt, identity_key="person_0001")
    registry.set_identity_execution_status(
        attempt=attempt, identity_key="person_0001",
        expected_status=ExecutionStatus.PENDING, new_status=ExecutionStatus.RUNNING,
    )
    registry.set_identity_execution_status(
        attempt=attempt, identity_key="person_0001",
        expected_status=ExecutionStatus.RUNNING, new_status=ExecutionStatus.SUCCEEDED,
    )
    registry.set_identity_gate_status(
        attempt=attempt, identity_key="person_0001",
        expected_status=GateStatus.NOT_EVALUATED, new_status=GateStatus.APPROVED,
    )


def test_package_ref_is_registered_immutably(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    attempt = _attempt(registry, run, definition)
    _succeed(registry, attempt)
    package = _package(run, definition)
    registry.register_package(package)
    assert registry.get_package(run_id=run.run_id, stage_id=definition.stage_id, version=1) == package


def test_duplicate_package_registration_fails(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    attempt = _attempt(registry, run, definition)
    _succeed(registry, attempt)
    package = _package(run, definition)
    registry.register_package(package)
    with pytest.raises(PackageAlreadyRegisteredError):
        registry.register_package(package)


def test_package_definition_hash_must_match_attempt(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    attempt = _attempt(registry, run, definition)
    _succeed(registry, attempt)
    package = PackageRef(
        **{**_package(run, definition).__dict__, "stage_definition_hash": "sha256:" + "d" * 64}
    )
    with pytest.raises(ImmutableRecordConflictError):
        registry.register_package(package)


def test_package_path_must_be_canonical_and_relative_to_store(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    attempt = _attempt(registry, run, definition)
    _succeed(registry, attempt)
    with pytest.raises(ValueError):
        registry.register_package(_package(run, definition, path="../escape/v001"))


def test_foreign_keys_are_enabled(tmp_path) -> None:
    registry = SqliteControlPlaneRegistry(tmp_path / "registry.sqlite3")
    assert registry.pragma("foreign_keys") == 1


def test_wal_mode_is_enabled(tmp_path) -> None:
    registry = SqliteControlPlaneRegistry(tmp_path / "registry.sqlite3")
    assert str(registry.pragma("journal_mode")).lower() == "wal"


def test_transaction_rolls_back_on_failure(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    with pytest.raises(ImmutableRecordConflictError):
        registry.allocate_stage_attempt(
            run_id=run.run_id,
            stage_id=definition.stage_id,
            definition_version=definition.definition_version,
            definition_hash="sha256:" + "e" * 64,
        )
    attempt = _attempt(registry, run, definition)
    assert attempt.version == 1

