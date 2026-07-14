import json

import pytest

from classroom_face_pipeline.modular.foundation import ExecutionStatus
from classroom_face_pipeline.modular.workspace import WorkspaceAlreadyExistsError

from workspace_test_helpers import prepared_workspace


def test_workspace_uses_registry_allocated_version(tmp_path) -> None:
    _, _, definition, attempt, _, allocator, compatibility = prepared_workspace(tmp_path)
    allocated = allocator.allocate(
        attempt=attempt,
        stage_definition_hash=definition.definition_hash,
        checkpoint_compatibility=compatibility,
        owner_id="worker",
        ttl_seconds=60,
    )
    manifest = json.loads(
        (allocated.workspace.root_path / "workspace_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["version"] == attempt.version
    assert manifest["attempt_id"] == attempt.attempt_id


def test_workspace_path_is_vnnn_inprogress(tmp_path) -> None:
    _, _, definition, attempt, _, allocator, compatibility = prepared_workspace(tmp_path)
    allocated = allocator.allocate(
        attempt=attempt,
        stage_definition_hash=definition.definition_hash,
        checkpoint_compatibility=compatibility,
        owner_id="worker",
        ttl_seconds=60,
    )
    assert allocated.workspace.relative_path.endswith("/v001.inprogress")
    assert allocated.workspace.root_path.name == "v001.inprogress"


def test_existing_workspace_is_not_overwritten(tmp_path) -> None:
    _, run, definition, attempt, _, allocator, compatibility = prepared_workspace(tmp_path)
    existing = allocator.package_store / run.run_id / definition.stage_id / "v001.inprogress"
    existing.mkdir(parents=True)
    marker = existing / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(WorkspaceAlreadyExistsError):
        allocator.allocate(
            attempt=attempt,
            stage_definition_hash=definition.definition_hash,
            checkpoint_compatibility=compatibility,
            owner_id="worker",
            ttl_seconds=60,
        )
    assert marker.read_text(encoding="utf-8") == "keep"


def test_failed_workspace_creation_does_not_reuse_version(tmp_path) -> None:
    registry, run, definition, attempt, _, allocator, compatibility = prepared_workspace(tmp_path)
    path = allocator.package_store / run.run_id / definition.stage_id / "v001.inprogress"
    path.mkdir(parents=True)
    with pytest.raises(WorkspaceAlreadyExistsError):
        allocator.allocate(
            attempt=attempt,
            stage_definition_hash=definition.definition_hash,
            checkpoint_compatibility=compatibility,
            owner_id="worker",
            ttl_seconds=60,
        )
    next_attempt = registry.allocate_stage_attempt(
        run_id=run.run_id,
        stage_id=definition.stage_id,
        definition_version=definition.definition_version,
        definition_hash=definition.definition_hash,
    )
    assert next_attempt.version == 2

