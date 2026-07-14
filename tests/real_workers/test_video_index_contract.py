import json

from classroom_face_pipeline.modular.runtime import ExecutionProfile, WorkerRegistry
from classroom_face_pipeline.modular.real_workers import RealStage01VideoIndexWorker
from classroom_face_pipeline.modular.runtime import ControlPlaneApplicationService

from real_worker_test_helpers import write_mp4


def test_video_index_lazy_frame_access_descriptor(tmp_path) -> None:
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker())
    service = ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=ExecutionProfile.DEVELOPMENT,
        worker_registry=workers,
    )
    run = service.create_run(run_id="lazy", video_path=write_mp4(tmp_path / "tiny.mp4"))
    package = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    payload = json.loads(
        (tmp_path / "packages" / package.package_path / "outputs" / "video_index_package.json").read_text(
            encoding="utf-8"
        )
    )

    assert payload["frame_access"]["mode"] == "source_video_decode"
    assert payload["frame_access"]["decoder_adapter"] == "opencv_video_decoder"
