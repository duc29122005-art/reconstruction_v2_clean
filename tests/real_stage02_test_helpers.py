from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from classroom_face_pipeline.modular.adapters import (
    DetectionBatchResult,
    FaceDetection,
    InsightFaceResourceManifest,
    ModelFileRef,
)
from classroom_face_pipeline.modular.policies import DetectionQualityPolicy
from classroom_face_pipeline.modular.runtime import (
    ControlPlaneApplicationService,
    ExecutionProfile,
    WorkerRegistry,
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


def resource(embedding_dimension=4, fixture_only=False):
    return InsightFaceResourceManifest(
        resource_name="insightface_detection",
        resource_version="1.0.0",
        model_pack="buffalo_l",
        model_files=(ModelFileRef("detector.onnx", "sha256:" + "2" * 64, 321),),
        detector_name="scrfd",
        detector_input_size=(640, 640),
        embedding_dimension=embedding_dimension,
        allowed_execution_profiles=("development", "production"),
        fixture_only=fixture_only,
    )


@dataclass
class FakeDetectionAdapter:
    resource_manifest: InsightFaceResourceManifest
    detections_per_frame: tuple[tuple[FaceDetection, ...], ...]
    fixture_only: bool = False
    fail: bool = False
    adapter_name: str = "fake_insightface_adapter"
    adapter_version: str = "1.0.0"

    def detect_batch(self, frames, *, device_context):
        if self.fail:
            raise RuntimeError("MODEL_CHECKPOINT_LOAD_FAILED")
        return DetectionBatchResult(
            detections_by_frame=self.detections_per_frame[: len(frames)],
            provider="CPUExecutionProvider",
            device=device_context.device,
            precision=device_context.precision,
            model_manifest_hash=self.resource_manifest.manifest_hash,
        )


def fake_detection(size=60.0, score=0.9, embedding_valid=False):
    policy = DetectionQualityPolicy()
    embedding = (0.1, 0.2, 0.3, 0.4) if embedding_valid else None
    return FaceDetection(
        bbox_xyxy=(10.0, 10.0, 10.0 + size, 10.0 + size),
        landmarks_5_xy=((20.0, 25.0), (55.0, 25.0), (40.0, 40.0), (25.0, 55.0), (55.0, 55.0)),
        detection_score=score,
        embedding=embedding,
        embedding_valid=embedding_valid,
        embedding_quality_reason=policy.embedding_reason(width=size, height=size, score=score),
        face_width_pixels=size,
        face_height_pixels=size,
        detection_valid=policy.detection_valid(width=size, height=size, score=score),
        landmarks_valid=True,
    )


def service_with_stage01_stage02(tmp_path, detection_adapter, decoder=None, profile=ExecutionProfile.DEVELOPMENT):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register(
        "02_detection",
        RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder),
    )
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_stage02_stage03(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register(
        "02_detection",
        RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder),
    )
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage04(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register(
        "02_detection",
        RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder),
    )
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage05(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register(
        "02_detection",
        RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder),
    )
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage06(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register(
        "02_detection",
        RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder),
    )
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage07(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
    enhancement_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register(
        "02_detection",
        RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder),
    )
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", enhancement_worker or RealStage07EnhancementWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage08(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
    enhancement_worker=None,
    shape_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register(
        "02_detection",
        RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder),
    )
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", enhancement_worker or RealStage07EnhancementWorker())
    workers.register("08_canonical_shape", shape_worker or RealStage08CanonicalShapeWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage09(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
    enhancement_worker=None,
    shape_worker=None,
    fitting_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register(
        "02_detection",
        RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder),
    )
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", enhancement_worker or RealStage07EnhancementWorker())
    workers.register("08_canonical_shape", shape_worker or RealStage08CanonicalShapeWorker())
    workers.register("09_temporal_fitting", fitting_worker or RealStage09TemporalFittingWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage10(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
    enhancement_worker=None,
    shape_worker=None,
    fitting_worker=None,
    refinement_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register(
        "02_detection",
        RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder),
    )
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", enhancement_worker or RealStage07EnhancementWorker())
    workers.register("08_canonical_shape", shape_worker or RealStage08CanonicalShapeWorker())
    workers.register("09_temporal_fitting", fitting_worker or RealStage09TemporalFittingWorker())
    workers.register("10_expression_refinement", refinement_worker or RealStage10ExpressionRefinementWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage11(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
    enhancement_worker=None,
    shape_worker=None,
    fitting_worker=None,
    refinement_worker=None,
    neutral_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register(
        "02_detection",
        RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder),
    )
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", enhancement_worker or RealStage07EnhancementWorker())
    workers.register("08_canonical_shape", shape_worker or RealStage08CanonicalShapeWorker())
    workers.register("09_temporal_fitting", fitting_worker or RealStage09TemporalFittingWorker())
    workers.register("10_expression_refinement", refinement_worker or RealStage10ExpressionRefinementWorker())
    workers.register("11_neutral_rig", neutral_worker or RealStage11NeutralRigWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage12(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
    enhancement_worker=None,
    shape_worker=None,
    fitting_worker=None,
    refinement_worker=None,
    neutral_worker=None,
    emotion_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register("02_detection", RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder))
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", enhancement_worker or RealStage07EnhancementWorker())
    workers.register("08_canonical_shape", shape_worker or RealStage08CanonicalShapeWorker())
    workers.register("09_temporal_fitting", fitting_worker or RealStage09TemporalFittingWorker())
    workers.register("10_expression_refinement", refinement_worker or RealStage10ExpressionRefinementWorker())
    workers.register("11_neutral_rig", neutral_worker or RealStage11NeutralRigWorker())
    workers.register("12_emotion_presets", emotion_worker or RealStage12EmotionPresetWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage13(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
    enhancement_worker=None,
    shape_worker=None,
    fitting_worker=None,
    refinement_worker=None,
    neutral_worker=None,
    emotion_worker=None,
    render_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register("02_detection", RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder))
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", enhancement_worker or RealStage07EnhancementWorker())
    workers.register("08_canonical_shape", shape_worker or RealStage08CanonicalShapeWorker())
    workers.register("09_temporal_fitting", fitting_worker or RealStage09TemporalFittingWorker())
    workers.register("10_expression_refinement", refinement_worker or RealStage10ExpressionRefinementWorker())
    workers.register("11_neutral_rig", neutral_worker or RealStage11NeutralRigWorker())
    workers.register("12_emotion_presets", emotion_worker or RealStage12EmotionPresetWorker())
    workers.register("13_rendering", render_worker or RealStage13ControlledRenderWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage14(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
    enhancement_worker=None,
    shape_worker=None,
    fitting_worker=None,
    refinement_worker=None,
    neutral_worker=None,
    emotion_worker=None,
    render_worker=None,
    composite_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register("02_detection", RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder))
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", enhancement_worker or RealStage07EnhancementWorker())
    workers.register("08_canonical_shape", shape_worker or RealStage08CanonicalShapeWorker())
    workers.register("09_temporal_fitting", fitting_worker or RealStage09TemporalFittingWorker())
    workers.register("10_expression_refinement", refinement_worker or RealStage10ExpressionRefinementWorker())
    workers.register("11_neutral_rig", neutral_worker or RealStage11NeutralRigWorker())
    workers.register("12_emotion_presets", emotion_worker or RealStage12EmotionPresetWorker())
    workers.register("13_rendering", render_worker or RealStage13ControlledRenderWorker())
    workers.register("14_compositing", composite_worker or RealStage14ContextCompositeWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage15(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
    enhancement_worker=None,
    shape_worker=None,
    fitting_worker=None,
    refinement_worker=None,
    neutral_worker=None,
    emotion_worker=None,
    render_worker=None,
    composite_worker=None,
    degradation_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register("02_detection", RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder))
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", enhancement_worker or RealStage07EnhancementWorker())
    workers.register("08_canonical_shape", shape_worker or RealStage08CanonicalShapeWorker())
    workers.register("09_temporal_fitting", fitting_worker or RealStage09TemporalFittingWorker())
    workers.register("10_expression_refinement", refinement_worker or RealStage10ExpressionRefinementWorker())
    workers.register("11_neutral_rig", neutral_worker or RealStage11NeutralRigWorker())
    workers.register("12_emotion_presets", emotion_worker or RealStage12EmotionPresetWorker())
    workers.register("13_rendering", render_worker or RealStage13ControlledRenderWorker())
    workers.register("14_compositing", composite_worker or RealStage14ContextCompositeWorker())
    workers.register("15_domain_degradation", degradation_worker or RealStage15CameraDegradationWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage16(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
    enhancement_worker=None,
    shape_worker=None,
    fitting_worker=None,
    refinement_worker=None,
    neutral_worker=None,
    emotion_worker=None,
    render_worker=None,
    composite_worker=None,
    degradation_worker=None,
    quality_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register("02_detection", RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder))
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", enhancement_worker or RealStage07EnhancementWorker())
    workers.register("08_canonical_shape", shape_worker or RealStage08CanonicalShapeWorker())
    workers.register("09_temporal_fitting", fitting_worker or RealStage09TemporalFittingWorker())
    workers.register("10_expression_refinement", refinement_worker or RealStage10ExpressionRefinementWorker())
    workers.register("11_neutral_rig", neutral_worker or RealStage11NeutralRigWorker())
    workers.register("12_emotion_presets", emotion_worker or RealStage12EmotionPresetWorker())
    workers.register("13_rendering", render_worker or RealStage13ControlledRenderWorker())
    workers.register("14_compositing", composite_worker or RealStage14ContextCompositeWorker())
    workers.register("15_domain_degradation", degradation_worker or RealStage15CameraDegradationWorker())
    workers.register("16_quality_gate", quality_worker or RealStage16SampleQualityWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )


def service_with_stage01_to_stage17(
    tmp_path,
    detection_adapter,
    decoder=None,
    profile=ExecutionProfile.DEVELOPMENT,
    tracking_worker=None,
    crop_worker=None,
    selection_worker=None,
    evidence_worker=None,
    enhancement_worker=None,
    shape_worker=None,
    fitting_worker=None,
    refinement_worker=None,
    neutral_worker=None,
    emotion_worker=None,
    render_worker=None,
    composite_worker=None,
    degradation_worker=None,
    quality_worker=None,
    dataset_worker=None,
):
    workers = WorkerRegistry()
    workers.register("01_video_index", RealStage01VideoIndexWorker(decoder=decoder))
    workers.register("02_detection", RealStage02DetectionWorker(detection_adapter=detection_adapter, decoder=decoder))
    workers.register("03_tracking", tracking_worker or RealStage03TrackingWorker())
    workers.register("04_context_crops", crop_worker or RealStage04CropContextWorker(decoder=decoder))
    workers.register("05_quality_selection", selection_worker or RealStage05QualitySelectionWorker())
    workers.register("06_original_branch", evidence_worker or RealStage06OriginalEvidenceWorker())
    workers.register("07_enhancement", enhancement_worker or RealStage07EnhancementWorker())
    workers.register("08_canonical_shape", shape_worker or RealStage08CanonicalShapeWorker())
    workers.register("09_temporal_fitting", fitting_worker or RealStage09TemporalFittingWorker())
    workers.register("10_expression_refinement", refinement_worker or RealStage10ExpressionRefinementWorker())
    workers.register("11_neutral_rig", neutral_worker or RealStage11NeutralRigWorker())
    workers.register("12_emotion_presets", emotion_worker or RealStage12EmotionPresetWorker())
    workers.register("13_rendering", render_worker or RealStage13ControlledRenderWorker())
    workers.register("14_compositing", composite_worker or RealStage14ContextCompositeWorker())
    workers.register("15_domain_degradation", degradation_worker or RealStage15CameraDegradationWorker())
    workers.register("16_quality_gate", quality_worker or RealStage16SampleQualityWorker())
    workers.register("17_dataset", dataset_worker or RealStage17DatasetAssemblyWorker())
    return ControlPlaneApplicationService(
        registry_path=tmp_path / "registry.sqlite3",
        package_store=tmp_path / "packages",
        execution_profile=profile,
        worker_registry=workers,
    )
