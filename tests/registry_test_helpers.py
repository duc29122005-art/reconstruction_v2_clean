from pathlib import Path

from classroom_face_pipeline.modular.foundation import (
    ExecutionMode,
    GpuPolicy,
    PipelineMode,
    RunDefinition,
    StageDefinition,
    VideoInputRef,
)
from classroom_face_pipeline.modular.registry import SqliteControlPlaneRegistry


def make_run(run_id: str = "classroom_001") -> RunDefinition:
    return RunDefinition(
        run_id=run_id,
        pipeline_mode=PipelineMode.SYNTHETIC_PNG_GENERATION,
        primary_video=VideoInputRef(
            source_uri=f"D:/videos/{run_id}.mp4",
            checksum="sha256:" + "a" * 64,
            size_bytes=12345,
        ),
    )


def make_stage_01() -> StageDefinition:
    return StageDefinition(
        stage_id="01_video_index",
        name="video_index",
        definition_version="1.0.0",
        dependencies=(),
        input_schema={"primary_video": "run_definition@1"},
        output_schema={"video_index_package": "1.0.0"},
        execution_mode=ExecutionMode.GLOBAL,
        gpu_policy=GpuPolicy.CPU_METADATA_ONLY,
        gate_policy="video_index_gate@1",
        identity_isolated=False,
        accepts_primary_video=True,
    )


def prepared_registry(tmp_path: Path, run_id: str = "classroom_001"):
    registry = SqliteControlPlaneRegistry(tmp_path / "registry.sqlite3")
    run = make_run(run_id)
    definition = make_stage_01()
    registry.create_run(run)
    registry.register_stage_definition(definition, definition.definition_hash)
    return registry, run, definition

