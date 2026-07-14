from classroom_face_pipeline.modular.contracts import SubjectRef


def test_detection_subject_can_reference_frame_parent() -> None:
    subject = SubjectRef(
        "detection",
        "det_000001",
        parent_refs={"video_id": "video_0001", "frame_id": "frame_000123"},
    )

    assert subject.parent_refs["frame_id"] == "frame_000123"

