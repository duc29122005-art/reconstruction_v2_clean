import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from classroom_face_pipeline.modular.adapters.video_decoder import (
    DecodedFrameInfo,
    VideoStreamMetadata,
)
from classroom_face_pipeline.modular.foundation import PipelineMode
from classroom_face_pipeline.modular.runtime import (
    ControlPlaneApplicationService,
    ExecutionProfile,
    WorkerRegistry,
)
from classroom_face_pipeline.modular.real_workers import RealStage01VideoIndexWorker

from real_worker_test_helpers import write_mp4


def _service(tmp_path, decoder=None):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=ExecutionProfile.DEVELOPMENT,
        worker_registry=workers,
    )


def test_stage01_is_only_real_worker_receiving_primary_video(tmp_path) -> None:
    video = write_mp4(tmp_path / "tiny.mp4")
    service = _service(tmp_path)
    run = service.create_run(run_id="real01", video_path=video, mode=PipelineMode.SYNTHETIC_PNG_GENERATION)

    package = service.run_stage(run_id=run.run_id, stage_id="01_video_index")

    assert package.schema_name == "video_index_package"
    assert service.registry.get_stage_attempt_record(
        run_id=run.run_id,
        stage_id="01_video_index",
        version=1,
    )["execution_status"] == "succeeded"


def test_video_index_preserves_source_checksum(tmp_path) -> None:
    video = write_mp4(tmp_path / "tiny.mp4")
    service = _service(tmp_path)
    run = service.create_run(run_id="checksum", video_path=video)
    package = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    payload = _payload(tmp_path, package.package_path)

    assert payload["source_video"]["checksum"] == run.primary_video.checksum


def test_frame_timestamps_are_monotonic_when_source_is_valid(tmp_path) -> None:
    video = write_mp4(tmp_path / "tiny.mp4")
    service = _service(tmp_path)
    run = service.create_run(run_id="timestamps", video_path=video)
    package = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    payload = _payload(tmp_path, package.package_path)
    timestamps = [frame["timestamp_seconds"] for frame in payload["frames"]]

    assert timestamps == sorted(timestamps)


def test_variable_frame_rate_is_not_forced_to_constant_rate(tmp_path) -> None:
    video = write_mp4(tmp_path / "tiny.mp4")
    service = _service(tmp_path, decoder=_FakeDecoder(timestamps=(0.0, 0.1, 0.27)))
    run = service.create_run(run_id="vfr", video_path=video)
    package = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    payload = _payload(tmp_path, package.package_path)

    assert payload["vfr_cfr_information"]["classification"] == "variable_rate"
    assert payload["vfr_cfr_information"]["forced_constant_rate"] is False


def test_rotation_metadata_is_recorded(tmp_path) -> None:
    video = write_mp4(tmp_path / "tiny.mp4")
    service = _service(tmp_path, decoder=_FakeDecoder(rotation=90))
    run = service.create_run(run_id="rotation", video_path=video)
    package = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    payload = _payload(tmp_path, package.package_path)

    assert payload["stream_metadata"]["rotation_degrees"] == 90


def test_decode_failure_is_recorded_per_frame(tmp_path) -> None:
    video = write_mp4(tmp_path / "tiny.mp4")
    service = _service(tmp_path, decoder=_FakeDecoder(statuses=("decoded", "decode_failed", "decoded")))
    run = service.create_run(run_id="decode_failure", video_path=video)
    package = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    payload = _payload(tmp_path, package.package_path)

    assert payload["frames"][1]["decode_status"] == "decode_failed"


def test_stage01_does_not_emit_face_detection_roles(tmp_path) -> None:
    video = write_mp4(tmp_path / "tiny.mp4")
    service = _service(tmp_path)
    run = service.create_run(run_id="roles", video_path=video)
    package = service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    manifest = json.loads(
        (tmp_path / "packages" / package.package_path / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    roles = {artifact["semantic_role"] for artifact in manifest["artifacts"]}

    assert "detection_manifest" not in roles
    assert "video_index_package" in roles


def test_video_index_package_finalizes_through_real_control_plane(tmp_path) -> None:
    video = write_mp4(tmp_path / "tiny.mp4")
    service = _service(tmp_path)
    run = service.create_run(run_id="finalize", video_path=video)
    package = service.run_stage(run_id=run.run_id, stage_id="01_video_index")

    assert (tmp_path / "packages" / package.package_path / "SUCCESS").exists()
    assert package.archive_hash.startswith("sha256:")


def _payload(tmp_path: Path, package_path: str) -> dict:
    return json.loads(
        (tmp_path / "packages" / package_path / "outputs" / "video_index_package.json").read_text(
            encoding="utf-8"
        )
    )


@dataclass(frozen=True)
class _FakeDecoder:
    timestamps: tuple[float, ...] = (0.0, 0.1, 0.2)
    statuses: tuple[str, ...] = ("decoded", "decoded", "decoded")
    rotation: int = 0
    adapter_name: str = "fake_production_video_decoder"
    adapter_version: str = "1.0.0"
    fixture_only: bool = False

    def inspect(self, video_path: Path) -> VideoStreamMetadata:
        return VideoStreamMetadata(
            width=64,
            height=48,
            codec_name="mp4v",
            pixel_format="bgr24",
            time_base_numerator=1,
            time_base_denominator=1000,
            declared_frame_rate=None,
            rotation_degrees=self.rotation,
            duration_seconds=self.timestamps[-1] if self.timestamps else None,
        )

    def iterate_frame_info(self, video_path: Path):
        for idx, timestamp in enumerate(self.timestamps):
            status = self.statuses[idx] if idx < len(self.statuses) else "decoded"
            yield DecodedFrameInfo(
                frame_index=idx,
                presentation_timestamp=idx * 100,
                timestamp_seconds=timestamp,
                decode_status=status,
                frame_checksum=("sha256:" + f"{idx + 1:064x}") if status == "decoded" else None,
            )

    def decode_frame(self, video_path: Path, frame_index: int) -> object:
        return object()
