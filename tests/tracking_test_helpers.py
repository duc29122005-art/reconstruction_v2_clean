from classroom_face_pipeline.modular.tracking.association import DetectionObservation


def obs(det_id, frame, x, embedding=None, valid=True):
    return DetectionObservation(
        detection_id=det_id,
        frame_index=frame,
        timestamp_seconds=frame / 10.0,
        bbox_xyxy=(x, 10.0, x + 20.0, 30.0),
        landmarks_5_xy=((x + 5, 15), (x + 15, 15), (x + 10, 20), (x + 6, 26), (x + 14, 26)),
        detection_score=0.9,
        embedding=embedding,
        embedding_valid=valid and embedding is not None,
        frame_checksum="sha256:" + f"{frame:064d}"[-64:],
    )

