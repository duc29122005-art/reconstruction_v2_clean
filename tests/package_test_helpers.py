from pathlib import Path

from classroom_face_pipeline.modular.foundation import ExecutionStatus, file_sha256
from classroom_face_pipeline.modular.leases import SqliteLeaseStore
from classroom_face_pipeline.modular.packages import (
    ArtifactDescriptor,
    ArtifactPolicy,
    AtomicPackageFinalizer,
    SemanticManifest,
)
from classroom_face_pipeline.modular.workspace import (
    CheckpointCompatibility,
    LocalWorkspaceAllocator,
)

from registry_test_helpers import prepared_registry
from workspace_test_helpers import HASH_A, HASH_B, HASH_C


def prepared_finalization(tmp_path):
    registry, run, definition = prepared_registry(tmp_path)
    attempt = registry.allocate_stage_attempt(
        run_id=run.run_id,
        stage_id=definition.stage_id,
        definition_version=definition.definition_version,
        definition_hash=definition.definition_hash,
    )
    registry.update_stage_execution_status(
        attempt=attempt,
        expected_status=ExecutionStatus.PENDING,
        new_status=ExecutionStatus.RUNNING,
    )
    leases = SqliteLeaseStore(tmp_path / "registry.sqlite3")
    package_store = tmp_path / "package_store"
    allocator = LocalWorkspaceAllocator(
        package_store=package_store,
        registry=registry,
        lease_store=leases,
    )
    allocated = allocator.allocate(
        attempt=attempt,
        stage_definition_hash=definition.definition_hash,
        checkpoint_compatibility=CheckpointCompatibility(HASH_A, HASH_B, HASH_C),
        owner_id="worker_1",
        ttl_seconds=300,
    )
    capability = allocator.capability(allocated=allocated, identity_key="person_0001")
    output = capability.write_bytes("outputs/result.bin", b"scientific-result")
    capability.write_text("checkpoints/state.json", "{}")
    root_capability = allocator.capability(allocated=allocated)
    root_capability.write_text("input_manifest.json", '{"source":"video"}\n')
    root_capability.write_text("config_manifest.json", '{"threshold":0.5}\n')
    root_capability.write_text("logs/runtime.jsonl", '{"event":"start"}\n')
    descriptor = ArtifactDescriptor(
        relative_path=output.relative_to(allocated.workspace.root_path).as_posix(),
        semantic_role="video_index_package",
        media_type="application/octet-stream",
        checksum=file_sha256(output),
        size_bytes=output.stat().st_size,
    )
    policy = ArtifactPolicy(required_roles=("video_index_package",))
    semantic = SemanticManifest(
        stage_definition_hash=definition.definition_hash,
        resolved_inputs=({"source_video_checksum": run.primary_video.checksum},),
        semantic_system_paths=("input_manifest.json", "config_manifest.json"),
    )
    finalizer = AtomicPackageFinalizer(
        package_store=package_store,
        registry=registry,
        lease_store=leases,
    )
    return {
        "registry": registry,
        "run": run,
        "definition": definition,
        "attempt": attempt,
        "leases": leases,
        "allocator": allocator,
        "allocated": allocated,
        "capability": capability,
        "descriptor": descriptor,
        "policy": policy,
        "semantic": semantic,
        "finalizer": finalizer,
        "package_store": package_store,
    }


def finalize_case(case, **overrides):
    arguments = {
        "attempt": case["attempt"],
        "workspace": case["allocated"].workspace,
        "lease": case["allocated"].lease,
        "descriptors": (case["descriptor"],),
        "policy": case["policy"],
        "semantic_manifest": case["semantic"],
        "output_schema_name": "video_index_package",
        "output_schema_version": "1.0.0",
    }
    arguments.update(overrides)
    return case["finalizer"].finalize(**arguments)

