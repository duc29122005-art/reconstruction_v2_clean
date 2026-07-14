from classroom_face_pipeline.modular.leases import SqliteLeaseStore
from classroom_face_pipeline.modular.workspace import (
    CheckpointCompatibility,
    LocalWorkspaceAllocator,
)

from registry_test_helpers import prepared_registry


HASH_A = "sha256:" + "1" * 64
HASH_B = "sha256:" + "2" * 64
HASH_C = "sha256:" + "3" * 64


def prepared_workspace(tmp_path):
    registry, run, definition = prepared_registry(tmp_path)
    attempt = registry.allocate_stage_attempt(
        run_id=run.run_id,
        stage_id=definition.stage_id,
        definition_version=definition.definition_version,
        definition_hash=definition.definition_hash,
    )
    leases = SqliteLeaseStore(tmp_path / "registry.sqlite3")
    allocator = LocalWorkspaceAllocator(
        package_store=tmp_path / "package_store",
        registry=registry,
        lease_store=leases,
    )
    compatibility = CheckpointCompatibility(HASH_A, HASH_B, HASH_C)
    return registry, run, definition, attempt, leases, allocator, compatibility

