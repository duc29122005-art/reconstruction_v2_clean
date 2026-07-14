import json

from classroom_face_pipeline.modular.runtime import ControlPlaneApplicationService, ExecutionProfile

from .test_fixture_pipeline_01_17 import _tiny_video


def test_stage_14_exercises_all_fixture_composite_modes(tmp_path) -> None:
    service = ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=ExecutionProfile.FIXTURE_INTEGRATION,
    )
    run = service.create_run(run_id="fixture_modes", video_path=_tiny_video(tmp_path))
    service.run_pipeline(run_id=run.run_id, through_stage="14_compositing")
    package = service.registry.get_package(run_id=run.run_id, stage_id="14_compositing", version=1)
    payload = json.loads(
        (
            tmp_path / "packages" / package.package_path / "outputs" / "context_composite_package.json"
        ).read_text(encoding="utf-8")
    )

    assert payload["composite_modes"] == [
        "nearest_pose",
        "small_warp",
        "face_only_fallback",
        "transparent_fallback",
    ]


def test_stage_15_creates_two_variants_for_one_semantic_base(tmp_path) -> None:
    service = ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=ExecutionProfile.FIXTURE_INTEGRATION,
    )
    run = service.create_run(run_id="fixture_variants", video_path=_tiny_video(tmp_path))
    service.run_pipeline(run_id=run.run_id, through_stage="15_domain_degradation")
    package = service.registry.get_package(run_id=run.run_id, stage_id="15_domain_degradation", version=1)
    payload = json.loads(
        (
            tmp_path / "packages" / package.package_path / "outputs" / "domain_degradation_package.json"
        ).read_text(encoding="utf-8")
    )

    assert {item["semantic_base_key"] for item in payload["variants"]} == {
        "fixture_semantic_base"
    }
    assert len({item["variant_key"] for item in payload["variants"]}) == 2

