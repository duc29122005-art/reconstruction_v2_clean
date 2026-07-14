import json

import cv2
import numpy as np

from classroom_face_pipeline.modular.cropping import CropPolicy
from classroom_face_pipeline.modular.cropping.transforms import compose
from classroom_face_pipeline.modular.real_workers import RealStage04CropContextWorker
from real_stage02_test_helpers import FakeDetectionAdapter, fake_detection, resource, service_with_stage01_to_stage04
from real_worker_test_helpers import write_mp4


def _run_to_stage04(tmp_path, *, detections_per_frame=None, policy=None):
    adapter = FakeDetectionAdapter(
        resource_manifest=resource(),
        detections_per_frame=detections_per_frame or ((fake_detection(),),) * 4,
    )
    service = service_with_stage01_to_stage04(
        tmp_path,
        adapter,
        crop_worker=RealStage04CropContextWorker(policy=policy) if policy else None,
    )
    run = service.create_run(run_id="crop_run", video_path=write_mp4(tmp_path / "tiny.mp4"))
    service.run_stage(run_id=run.run_id, stage_id="01_video_index")
    service.run_stage(run_id=run.run_id, stage_id="02_detection")
    service.run_stage(run_id=run.run_id, stage_id="03_tracking")
    package = service.run_stage(run_id=run.run_id, stage_id="04_context_crops")
    return tmp_path / "packages" / package.package_path, package


def _jsonl(path):
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def test_face_crop_matches_detection_bbox_and_policy(tmp_path):
    root, _ = _run_to_stage04(tmp_path)
    record = _jsonl(root / "manifests" / "crop_manifest.jsonl")[0]
    face = cv2.imread(str(root / record["face_crop_ref"]))
    context = cv2.imread(str(root / record["context_crop_ref"]))
    assert tuple(face.shape[:2][::-1]) == tuple(record["output_face_size"])
    assert tuple(context.shape[:2][::-1]) == tuple(record["output_context_size"])
    assert record["source_face_width"] == 60.0
    assert record["effective_face_upscale_factor"] > 1.0


def test_context_crop_contains_face_crop_region(tmp_path):
    root, _ = _run_to_stage04(tmp_path)
    rows = _jsonl(root / "transforms" / "crop_transforms.jsonl")
    by_name = {row["transform_name"]: row for row in rows if row["crop_id"] == rows[0]["crop_id"]}
    face_to_context = np.asarray(by_name["face_to_context"]["matrix_3x3"])
    corners = [
        face_to_context @ np.asarray([0, 0, 1]),
        face_to_context @ np.asarray([224, 224, 1]),
    ]
    assert all(-1 <= corner[0] <= 321 and -1 <= corner[1] <= 321 for corner in corners)


def test_out_of_frame_pixels_are_marked_in_validity_mask(tmp_path):
    tiny = fake_detection(size=30)
    shifted = tiny.__class__(
        bbox_xyxy=(-1.0, -1.0, 29.0, 29.0),
        landmarks_5_xy=tiny.landmarks_5_xy,
        detection_score=tiny.detection_score,
        embedding=tiny.embedding,
        embedding_valid=tiny.embedding_valid,
        embedding_quality_reason=tiny.embedding_quality_reason,
        face_width_pixels=30.0,
        face_height_pixels=30.0,
        detection_valid=True,
        landmarks_valid=True,
    )
    root, _ = _run_to_stage04(tmp_path, detections_per_frame=((shifted,),) * 4)
    record = _jsonl(root / "manifests" / "crop_manifest.jsonl")[0]
    mask = cv2.imread(str(root / record["context_mask_ref"]), cv2.IMREAD_GRAYSCALE)
    assert np.min(mask) == 0
    assert record["out_of_frame_ratio"] > 0


def test_crop_id_is_deterministic(tmp_path):
    root, _ = _run_to_stage04(tmp_path)
    first = _jsonl(root / "manifests" / "crop_manifest.jsonl")
    second = _jsonl(root / "manifests" / "crop_manifest.jsonl")
    assert [row["crop_id"] for row in first] == [row["crop_id"] for row in second]


def test_frame_face_transform_round_trip(tmp_path):
    root, _ = _run_to_stage04(tmp_path)
    rows = _jsonl(root / "transforms" / "crop_transforms.jsonl")
    frame_to_face = next(row for row in rows if row["transform_name"] == "frame_to_face")
    product = compose(tuple(tuple(v for v in row) for row in frame_to_face["matrix_3x3"]), tuple(tuple(v for v in row) for row in frame_to_face["inverse_matrix_3x3"]))
    assert max(abs(product[i][j] - (1.0 if i == j else 0.0)) for i in range(3) for j in range(3)) < 1e-5
    assert frame_to_face["round_trip_error"] < 1e-5


def test_face_context_transform_composition(tmp_path):
    root, _ = _run_to_stage04(tmp_path)
    rows = _jsonl(root / "transforms" / "crop_transforms.jsonl")
    first_crop = rows[0]["crop_id"]
    by_name = {row["transform_name"]: row for row in rows if row["crop_id"] == first_crop}
    expected = compose(
        tuple(tuple(v for v in row) for row in by_name["frame_to_context"]["matrix_3x3"]),
        tuple(tuple(v for v in row) for row in by_name["face_to_frame"]["matrix_3x3"]),
    )
    assert expected == tuple(tuple(v for v in row) for row in by_name["face_to_context"]["matrix_3x3"])


def test_every_crop_references_known_detection_tracklet_and_frame(tmp_path):
    root, _ = _run_to_stage04(tmp_path)
    records = _jsonl(root / "manifests" / "crop_manifest.jsonl")
    lineage = json.loads((root / "manifests" / "source_lineage.json").read_text())
    assert {lineage["stage01"]["stage_id"], lineage["stage02"]["stage_id"], lineage["stage03"]["stage_id"]} == {
        "01_video_index",
        "02_detection",
        "03_tracking",
    }
    assert all(row["detection_id"].startswith("det_") for row in records)
    assert all(row["tracklet_id"].startswith("track_") for row in records)
    assert all(str(row["frame_checksum"]).startswith("sha256:") for row in records)


def test_stage04_does_not_emit_selection_or_reconstruction_roles(tmp_path):
    root, _ = _run_to_stage04(tmp_path)
    artifact_manifest = json.loads((root / "artifact_manifest.json").read_text())
    roles = {artifact["semantic_role"] for artifact in artifact_manifest["artifacts"]}
    assert roles.isdisjoint(
        {
            "reconstruction_selection",
            "context_selection",
            "canonical_shape",
            "neutral_rig",
            "emotion_preset",
            "rendered_face",
        }
    )


def test_invalid_crop_for_one_observation_does_not_remove_other_crops(tmp_path):
    policy = CropPolicy(minimum_source_face_size=40.0, maximum_out_of_frame_ratio=1.0)
    small = fake_detection(size=20)
    normal = fake_detection(size=60)
    root, _ = _run_to_stage04(tmp_path, detections_per_frame=((small,), (normal,), (normal,), (normal,)), policy=policy)
    records = _jsonl(root / "manifests" / "crop_manifest.jsonl")
    assert len(records) == 4
    assert any(not row["crop_valid"] and row["invalid_reason"] == "QUALITY_SOURCE_FACE_TOO_SMALL" for row in records)
    assert any(row["crop_valid"] for row in records)


def test_stage04_finalizes_through_real_package_lifecycle(tmp_path):
    root, package = _run_to_stage04(tmp_path)
    assert package.schema_name == "crop_context_package"
    assert (root / "SUCCESS").exists()
    assert (root / "outputs" / "crop_context_package.json").exists()
