from classroom_face_pipeline.modular.contracts import SubjectRef
from classroom_face_pipeline.modular.foundation import canonical_json_bytes


def test_subject_serialization_is_stable() -> None:
    left = SubjectRef("frame", "frame_0001", {"video_id": "video_0001"})
    right = SubjectRef("frame", "frame_0001", {"video_id": "video_0001"})

    assert canonical_json_bytes(left) == canonical_json_bytes(right)

