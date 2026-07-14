import json
from pathlib import Path

import cv2

from classroom_face_pipeline.modular.runtime import (
    ControlPlaneApplicationService,
    ExecutionProfile,
)


def test_fixture_video_runs_through_stage_17(tmp_path) -> None:
    video = _tiny_video(tmp_path)
    service = ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=ExecutionProfile.FIXTURE_INTEGRATION,
    )
    run = service.create_run(run_id="fixture_001", video_path=video)

    packages = service.run_pipeline(run_id=run.run_id)

    assert len(packages) == 17
    dataset = service.registry.get_package(run_id=run.run_id, stage_id="17_dataset", version=1)
    assert dataset.schema_name == "synthetic_dataset_package"
    for package_ref in packages:
        package_path = tmp_path / "packages" / package_ref.package_path
        assert (package_path / "SUCCESS").exists()
        assert package_ref.content_hash.startswith("sha256:")
        assert package_ref.archive_hash.startswith("sha256:")
        metrics = json.loads((package_path / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["fixture_only"] is True
        assert metrics["publication_eligible"] is False


def _tiny_video(tmp_path: Path) -> Path:
    path = tmp_path / "classroom_tiny.mp4"
    path.write_bytes(b"fixture mp4 placeholder")
    return path

