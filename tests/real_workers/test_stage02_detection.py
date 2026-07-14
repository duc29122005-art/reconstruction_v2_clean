import json

import pytest

from classroom_face_pipeline.modular.runtime import ExecutionProfile, FixtureWorkerForbiddenError

from real_worker_test_helpers import write_mp4
from real_stage02_test_helpers import (
    FakeDetectionAdapter,
    fake_detection,
    resource,
    service_with_stage01_stage02,
)


def test_real_stage01_to_stage02_through_control_plane(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), ((fake_detection(),),) * 4)
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="stage02", video_path=write_mp4(tmp_path / "tiny.mp4"))
    stage01 = service.run_stage(run_id=run.run_id, stage_id="01_video_index")

    stage02 = service.run_stage(run_id=run.run_id, stage_id="02_detection")

    assert stage02.schema_name == "detection_package"
    payload = _summary(tmp_path, stage02.package_path)
    assert payload["detection_count"] == 4
    assert stage01.stage_id == "01_video_index"


def test_fixture_adapter_is_rejected_in_production(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(fixture_only=True), ((fake_detection(),),), fixture_only=True)
    service = service_with_stage01_stage02(
        tmp_path,
        adapter,
        profile=ExecutionProfile.PRODUCTION,
    )
    run = service.create_run(run_id="prod_reject", video_path=write_mp4(tmp_path / "tiny.mp4"))
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")

    with pytest.raises(FixtureWorkerForbiddenError):
        service.run_stage(run_id=run.run_id, stage_id="02_detection")


def test_model_failure_does_not_create_placeholder_package(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), (), fail=True)
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="model_fail", video_path=write_mp4(tmp_path / "tiny.mp4"))
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")

    with pytest.raises(RuntimeError, match="MODEL_CHECKPOINT_LOAD_FAILED"):
        service.run_stage(run_id=run.run_id, stage_id="02_detection")

    assert not service.registry.package_exists(run_id=run.run_id, stage_id="02_detection", version=1)


def test_no_faces_produces_valid_package(tmp_path) -> None:
    adapter = FakeDetectionAdapter(resource(), ((),) * 4)
    service = service_with_stage01_stage02(tmp_path, adapter)
    run = service.create_run(run_id="no_faces", video_path=write_mp4(tmp_path / "tiny.mp4"))
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")

    stage02 = service.run_stage(run_id=run.run_id, stage_id="02_detection")

    assert _summary(tmp_path, stage02.package_path)["detection_count"] == 0


def _summary(tmp_path, package_path):
    return json.loads(
        (tmp_path / "packages" / package_path / "outputs" / "detection_package.json").read_text(
            encoding="utf-8"
        )
    )
