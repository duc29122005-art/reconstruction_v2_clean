from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")

import cv2
import numpy as np

from classroom_face_pipeline.modular.adapters import (
    DecaCanonicalShapeAdapter,
    DecaTemporalFittingAdapter,
    DetectionBatchResult,
    DeterministicNeutralRigAdapter,
    FaceDetection,
    InsightFaceAdapter,
    InsightFaceResourceManifest,
    ModelFileRef,
    TemporalSmoothingExpressionRefinementAdapter,
)
from classroom_face_pipeline.modular.real_workers import (
    RealStage01VideoIndexWorker,
    RealStage02DetectionWorker,
    RealStage03TrackingWorker,
    RealStage04CropContextWorker,
    RealStage05QualitySelectionWorker,
    RealStage06OriginalEvidenceWorker,
    RealStage07EnhancementWorker,
    RealStage08CanonicalShapeWorker,
    RealStage09TemporalFittingWorker,
    RealStage10ExpressionRefinementWorker,
    RealStage11NeutralRigWorker,
    RealStage12EmotionPresetWorker,
    RealStage13ControlledRenderWorker,
    RealStage14ContextCompositeWorker,
    RealStage15CameraDegradationWorker,
    RealStage16SampleQualityWorker,
    RealStage17DatasetAssemblyWorker,
)
from classroom_face_pipeline.modular.runtime import (
    ControlPlaneApplicationService,
    DeviceContext,
    ExecutionProfile,
    WorkerRegistry,
)
from classroom_face_pipeline.modular.package_resolution import (
    PackageResolutionError,
    resolve_latest_package,
)
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.tracking.policies import TrackingPolicy


CORE_STAGE_IDS = (
    "01_video_index",
    "02_detection",
    "03_tracking",
    "04_context_crops",
    "05_quality_selection",
    "06_original_branch",
    "07_enhancement",
    "08_canonical_shape",
    "09_temporal_fitting",
    "10_expression_refinement",
    "11_neutral_rig",
    "12_emotion_presets",
    "13_rendering",
    "14_compositing",
    "15_domain_degradation",
    "16_quality_gate",
    "17_dataset",
)


def _detection_resource_manifest(model_pack: str) -> InsightFaceResourceManifest:
    return InsightFaceResourceManifest(
        resource_name="insightface_detection_resource",
        resource_version="1.0.0",
        model_pack=model_pack,
        model_files=(
            ModelFileRef(
                logical_name=f"{model_pack}_resource",
                sha256="0" * 64,
                size_bytes=None,
            ),
        ),
        detector_name="scrfd",
        detector_input_size=(640, 640),
        embedding_dimension=512,
        allowed_execution_profiles=("development", "fixture_integration"),
        fixture_only=False,
    )


@dataclass(frozen=True)
class DeterministicDetectionAdapter:
    """Small fallback detector used for smoke tests and demo videos."""

    adapter_name: str = "deterministic_detection_adapter"
    adapter_version: str = "1.0.0"
    fixture_only: bool = False
    resource_manifest: InsightFaceResourceManifest = _detection_resource_manifest("deterministic_face_detector")

    def detect_batch(self, frames, *, device_context):
        return DetectionBatchResult(
            detections_by_frame=tuple(tuple(fake_detection(frame)) for frame in frames),
            provider="deterministic",
            device=device_context.device,
            precision=device_context.precision,
            model_manifest_hash=self.resource_manifest.manifest_hash,
        )


def fake_detection(frame: np.ndarray) -> list[FaceDetection]:
    height, width = frame.shape[:2]
    x1 = int(width * 0.31)
    y1 = int(height * 0.18)
    x2 = int(width * 0.69)
    y2 = int(height * 0.72)
    landmarks = (
        (width * 0.42, height * 0.38),
        (width * 0.58, height * 0.38),
        (width * 0.50, height * 0.50),
        (width * 0.44, height * 0.62),
        (width * 0.56, height * 0.62),
    )
    return [
        FaceDetection(
            bbox_xyxy=(x1, y1, x2, y2),
            landmarks_5_xy=landmarks,
            detection_score=0.99,
            embedding=tuple([0.0] * 512),
            embedding_valid=True,
            embedding_quality_reason=None,
            face_width_pixels=float(x2 - x1),
            face_height_pixels=float(y2 - y1),
        )
    ]


def build_service(
    output_root: Path,
    device: str,
    stage02_backend: str,
    stage08_backend: str,
    deca_repo: Path,
    stage08_device: str,
    stage09_backend: str,
    stage09_device: str,
    stage10_backend: str,
    stage02_sample_one_per_n_frames: int,
    stage02_first_minute_limit_seconds: float,
    stage02_sampling_timeline_fps: float,
) -> ControlPlaneApplicationService:
    if stage02_backend == "insightface":
        detection_adapter = InsightFaceAdapter(
            _detection_resource_manifest("buffalo_l")
        )
    else:
        detection_adapter = DeterministicDetectionAdapter()

    canonical_adapter = None
    if stage08_backend == "deca":
        canonical_adapter = DecaCanonicalShapeAdapter(
            deca_repo=deca_repo,
            device=stage08_device,
        )

    temporal_fitting_adapter = None
    if stage09_backend == "deca":
        temporal_fitting_adapter = DecaTemporalFittingAdapter(
            deca_repo=deca_repo,
            device=stage09_device,
        )

    expression_refinement_adapter = None
    if stage10_backend == "smoothing":
        expression_refinement_adapter = TemporalSmoothingExpressionRefinementAdapter()

    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker())
    workers.register(
        "02_detection",
        RealStage02DetectionWorker(
            detection_adapter=detection_adapter,
            sample_one_per_n_frames=stage02_sample_one_per_n_frames,
            first_minute_limit_seconds=stage02_first_minute_limit_seconds,
            sampling_timeline_fps=stage02_sampling_timeline_fps,
        ),
    )
    workers.register("03_tracking", RealStage03TrackingWorker(policy=TrackingPolicy()))
    workers.register("04_context_crops", RealStage04CropContextWorker())
    workers.register("05_quality_selection", RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", RealStage07EnhancementWorker())
    workers.register("08_canonical_shape", RealStage08CanonicalShapeWorker(shape_adapter=canonical_adapter))
    workers.register("09_temporal_fitting", RealStage09TemporalFittingWorker(fitting_adapter=temporal_fitting_adapter))
    workers.register("10_expression_refinement", RealStage10ExpressionRefinementWorker(refinement_adapter=expression_refinement_adapter))
    workers.register("11_neutral_rig", RealStage11NeutralRigWorker(neutral_rig_adapter=DeterministicNeutralRigAdapter()))
    workers.register("12_emotion_presets", RealStage12EmotionPresetWorker())
    workers.register("13_rendering", RealStage13ControlledRenderWorker())
    workers.register("14_compositing", RealStage14ContextCompositeWorker())
    workers.register("15_domain_degradation", RealStage15CameraDegradationWorker())
    workers.register("16_quality_gate", RealStage16SampleQualityWorker())
    workers.register("17_dataset", RealStage17DatasetAssemblyWorker())

    return ControlPlaneApplicationService(
        registry_path=output_root / "registry.sqlite3",
        package_store=output_root / "packages",
        execution_profile=ExecutionProfile.DEVELOPMENT,
        worker_registry=workers,
        device_context=DeviceContext(
            device=device,
            precision="fp32" if device == "cuda" else "cpu",
            allocation_id=f"{device}_pipeline",
            vram_budget_mb=8192 if device == "cuda" else 0,
        ),
    )


def write_demo_video(video_path: Path, frames: int = 20, fps: float = 10.0) -> None:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (320, 240),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {video_path}")
    for index in range(frames):
        frame = np.full((240, 320, 3), (28, 34, 43), dtype=np.uint8)
        center = (160 + int(18 * np.sin(index / 4)), 112)
        cv2.circle(frame, center, 54, (185, 170, 145), -1)
        cv2.circle(frame, (center[0] - 18, center[1] - 8), 5, (25, 30, 40), -1)
        cv2.circle(frame, (center[0] + 18, center[1] - 8), 5, (25, 30, 40), -1)
        cv2.ellipse(frame, (center[0], center[1] + 18), (18, 8), 0, 0, 180, (30, 35, 45), 2)
        cv2.putText(
            frame,
            f"frame {index:02d}",
            (12, 224),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        writer.write(frame)
    writer.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the modular classroom face pipeline.")
    parser.add_argument("--video", type=Path, default=Path("input/demo_face.mp4"))
    parser.add_argument("--input-dir", type=Path, default=Path("input"))
    parser.add_argument("--output-root", type=Path, default=Path("output/synthetic_dataset_run"))
    parser.add_argument("--run-id", default="synthetic_dataset_demo")
    parser.add_argument(
        "--stage02-backend",
        choices=("insightface", "deterministic"),
        default="insightface",
    )
    parser.add_argument("--stage02-sample-one-per-n-frames", type=int, default=1)
    parser.add_argument("--stage02-first-minute-limit-seconds", type=float, default=60.0)
    parser.add_argument("--stage02-sampling-timeline-fps", type=float, default=30.0)
    parser.add_argument(
        "--stage08-backend",
        choices=("deterministic", "deca"),
        default="deterministic",
    )
    parser.add_argument("--deca-repo", type=Path, default=Path("external/repos/deca"))
    parser.add_argument("--stage08-device", default="cuda")
    parser.add_argument(
        "--stage09-backend",
        choices=("deterministic", "deca"),
        default="deterministic",
    )
    parser.add_argument("--stage09-device", default="cuda")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--stage10-backend",
        choices=("deterministic", "smoothing"),
        default="deterministic",
    )
    parser.add_argument("--through-stage", choices=CORE_STAGE_IDS, default="17_dataset")
    parser.add_argument("--resume-existing-run", action="store_true")
    parser.add_argument("--demo-video", action="store_true")
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_root = args.output_root.resolve()
    video_path = args.video.resolve()

    output_root.mkdir(parents=True, exist_ok=True)
    input_dir.mkdir(parents=True, exist_ok=True)

    if args.demo_video:
        write_demo_video(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found: {video_path}. Pass --demo-video to generate a tiny demo input."
        )
    if args.stage08_backend == "deca" or args.stage09_backend == "deca":
        deca_repo = args.deca_repo.resolve()
        if not deca_repo.is_dir():
            raise FileNotFoundError(f"DECA repo not found: {deca_repo}")
    else:
        deca_repo = args.deca_repo.resolve()

    service = build_service(
        output_root=output_root,
        device=args.device,
        stage02_backend=args.stage02_backend,
        stage08_backend=args.stage08_backend,
        deca_repo=deca_repo,
        stage08_device=args.stage08_device,
        stage09_backend=args.stage09_backend,
        stage09_device=args.stage09_device,
        stage10_backend=args.stage10_backend,
        stage02_sample_one_per_n_frames=args.stage02_sample_one_per_n_frames,
        stage02_first_minute_limit_seconds=args.stage02_first_minute_limit_seconds,
        stage02_sampling_timeline_fps=args.stage02_sampling_timeline_fps,
    )

    if args.resume_existing_run:
        try:
            existing_run = service.registry.get_run(args.run_id)
        except Exception:
            service.create_run(run_id=args.run_id, video_path=video_path)
        else:
            if existing_run.primary_video.checksum != file_sha256(video_path):
                raise RuntimeError(
                    "Existing run input video checksum does not match the requested video"
                )
    else:
        service.create_run(run_id=args.run_id, video_path=video_path)

    stage_ids = CORE_STAGE_IDS[: CORE_STAGE_IDS.index(args.through_stage) + 1]
    for stage_id in stage_ids:
        if args.resume_existing_run:
            try:
                existing = resolve_latest_package(
                    output_root / "packages" / args.run_id,
                    stage_id,
                    allow_review_required=False,
                )
            except PackageResolutionError:
                pass
            else:
                print(f"=== Reusing {stage_id}: {existing.version} ===")
                continue
        print(f"=== Running {stage_id} ===")
        package = service.run_stage(stage_id=stage_id, run_id=args.run_id)
        print(f"{stage_id}: {output_root / 'packages' / package.package_path}")

    print("Pipeline complete.")
    print(f"Packages: {output_root / 'packages' / args.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
