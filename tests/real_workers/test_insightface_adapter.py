import math

import pytest

from classroom_face_pipeline.modular.adapters import (
    DetectionAdapterOutputError,
    DetectionBatchResult,
    FaceDetection,
    InsightFaceResourceManifest,
    ModelFileRef,
    validate_detection_batch,
)


def test_adapter_normalizes_bbox_to_video_pixel_coordinates() -> None:
    resource = _resource()
    result = DetectionBatchResult(
        detections_by_frame=((_detection(),),),
        provider="CPUExecutionProvider",
        device="cpu",
        precision="fp32",
        model_manifest_hash=resource.manifest_hash,
    )

    validate_detection_batch(result, resource_manifest=resource, frame_shapes=((100, 100),))


def test_adapter_validates_embedding_dimension() -> None:
    resource = _resource(embedding_dimension=4)
    detection = _detection(embedding=(0.1, 0.2))
    result = DetectionBatchResult(
        detections_by_frame=((detection,),),
        provider="CPUExecutionProvider",
        device="cpu",
        precision="fp32",
        model_manifest_hash=resource.manifest_hash,
    )

    with pytest.raises(DetectionAdapterOutputError, match="DIMENSION"):
        validate_detection_batch(result, resource_manifest=resource, frame_shapes=((100, 100),))


def test_adapter_rejects_non_finite_outputs() -> None:
    resource = _resource()
    detection = _detection(score=math.nan)
    result = DetectionBatchResult(
        detections_by_frame=((detection,),),
        provider="CPUExecutionProvider",
        device="cpu",
        precision="fp32",
        model_manifest_hash=resource.manifest_hash,
    )

    with pytest.raises(DetectionAdapterOutputError, match="NON_FINITE"):
        validate_detection_batch(result, resource_manifest=resource, frame_shapes=((100, 100),))


def test_adapter_records_model_hashes() -> None:
    resource = _resource()

    assert resource.manifest_hash.startswith("sha256:")
    assert resource.model_files[0].sha256.startswith("sha256:")


def _resource(embedding_dimension=4):
    return InsightFaceResourceManifest(
        resource_name="insightface_detection",
        resource_version="1.0.0",
        model_pack="buffalo_l",
        model_files=(ModelFileRef("detector.onnx", "sha256:" + "1" * 64, 123),),
        detector_name="scrfd",
        detector_input_size=(640, 640),
        embedding_dimension=embedding_dimension,
        allowed_execution_profiles=("development", "production"),
        fixture_only=False,
    )


def _detection(score=0.9, embedding=(0.1, 0.2, 0.3, 0.4)):
    return FaceDetection(
        bbox_xyxy=(10.0, 10.0, 70.0, 70.0),
        landmarks_5_xy=((20.0, 25.0), (55.0, 25.0), (40.0, 40.0), (25.0, 55.0), (55.0, 55.0)),
        detection_score=score,
        embedding=embedding,
        embedding_valid=True,
        embedding_quality_reason=None,
        face_width_pixels=60.0,
        face_height_pixels=60.0,
    )

