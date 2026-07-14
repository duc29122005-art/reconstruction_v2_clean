import dataclasses

import pytest

from classroom_face_pipeline.modular.foundation import PipelineMode, RunDefinition, VideoInputRef
from classroom_face_pipeline.modular.registry import (
    RunAlreadyExistsError,
    SqliteControlPlaneRegistry,
)

from registry_test_helpers import make_run


def test_create_and_read_run_definition(tmp_path) -> None:
    registry = SqliteControlPlaneRegistry(tmp_path / "registry.sqlite3")
    run = make_run()
    registry.create_run(run)
    assert registry.get_run(run.run_id) == run


def test_run_definition_is_immutable(tmp_path) -> None:
    registry = SqliteControlPlaneRegistry(tmp_path / "registry.sqlite3")
    run = make_run()
    registry.create_run(run)
    with pytest.raises(RunAlreadyExistsError):
        registry.create_run(run)
    assert registry.get_run(run.run_id) == run


def test_duplicate_run_id_with_different_definition_fails(tmp_path) -> None:
    registry = SqliteControlPlaneRegistry(tmp_path / "registry.sqlite3")
    registry.create_run(make_run())
    changed = RunDefinition(
        run_id="classroom_001",
        pipeline_mode=PipelineMode.SYNTHETIC_PNG_GENERATION,
        primary_video=VideoInputRef(
            source_uri="D:/videos/other.mp4",
            checksum="sha256:" + "b" * 64,
        ),
    )
    with pytest.raises(RunAlreadyExistsError):
        registry.create_run(changed)


def test_video_checksum_survives_round_trip(tmp_path) -> None:
    registry = SqliteControlPlaneRegistry(tmp_path / "registry.sqlite3")
    run = make_run()
    registry.create_run(run)
    assert registry.get_run(run.run_id).primary_video.checksum == run.primary_video.checksum

