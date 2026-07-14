import cv2

from classroom_face_pipeline.modular.runtime import (
    ControlPlaneApplicationService,
    ExecutionProfile,
)

from .test_fixture_pipeline_01_17 import _tiny_video


def test_stage_13_outputs_15_decodeable_pngs(tmp_path) -> None:
    video = _tiny_video(tmp_path)
    service = ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=ExecutionProfile.FIXTURE_INTEGRATION,
    )
    run = service.create_run(run_id="fixture_png", video_path=video)
    service.run_pipeline(run_id=run.run_id, through_stage="13_rendering")

    package_ref = service.registry.get_package(run_id=run.run_id, stage_id="13_rendering", version=1)
    package_path = tmp_path / "packages" / package_ref.package_path
    pngs = sorted((package_path / "renders" / "rig_0001").rglob("*.png"))

    assert len(pngs) == 15
    fingerprints = set()
    for png in pngs:
        image = cv2.imread(str(png), cv2.IMREAD_COLOR)
        assert image is not None
        assert image.shape[:2] == (64, 64)
        assert png.stat().st_size > 0
        fingerprints.add(png.read_bytes())
        metadata = png.with_suffix(".json")
        assert metadata.exists()
    assert len(fingerprints) == 15

