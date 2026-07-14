import json

from classroom_face_pipeline.modular.foundation import ExecutionStatus, GateStatus

from registry_test_helpers import prepared_registry


def test_one_identity_failure_does_not_fail_entire_stage(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    attempt = registry.allocate_stage_attempt(
        run_id=run.run_id,
        stage_id=definition.stage_id,
        definition_version=definition.definition_version,
        definition_hash=definition.definition_hash,
    )
    registry.create_identity_execution(attempt=attempt, identity_key="identity_A")
    registry.create_identity_execution(attempt=attempt, identity_key="identity_B")

    registry.set_identity_execution_status(
        attempt=attempt,
        identity_key="identity_A",
        expected_status=ExecutionStatus.PENDING,
        new_status=ExecutionStatus.RUNNING,
    )
    registry.set_identity_execution_status(
        attempt=attempt,
        identity_key="identity_A",
        expected_status=ExecutionStatus.RUNNING,
        new_status=ExecutionStatus.SUCCEEDED,
    )
    registry.set_identity_gate_status(
        attempt=attempt,
        identity_key="identity_A",
        expected_status=GateStatus.NOT_EVALUATED,
        new_status=GateStatus.APPROVED,
    )
    registry.set_identity_execution_status(
        attempt=attempt,
        identity_key="identity_B",
        expected_status=ExecutionStatus.PENDING,
        new_status=ExecutionStatus.FAILED,
        reason_codes=("MODEL_FIXTURE_FAILURE",),
    )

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

    with registry._connect() as connection:
        rows = connection.execute(
            "SELECT identity_key, execution_status, gate_status FROM identity_executions ORDER BY identity_key"
        ).fetchall()

    assert [(row["identity_key"], row["execution_status"], row["gate_status"]) for row in rows] == [
        ("identity_A", "succeeded", "approved"),
        ("identity_B", "failed", "not_evaluated"),
    ]
