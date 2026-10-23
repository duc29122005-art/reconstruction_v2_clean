from __future__ import annotations

import math

from classroom_face_pipeline.modular.tracking.association import DetectionObservation
from classroom_face_pipeline.modular.tracking.policies import TrackingPolicy


def aggregate_embedding(
    detections: tuple[DetectionObservation, ...],
    policy: TrackingPolicy,
) -> tuple[tuple[float, ...] | None, bool, dict[str, float | int | str]]:
    valid = [
        (normalized, _quality_weight(item))
        for item in detections
        if item.embedding_valid
        and item.embedding
        and (normalized := _normalize(item.embedding)) is not None
    ]
    if not valid:
        return None, False, {
            "valid_embedding_count": 0,
            "total_observation_count": len(detections),
            "support_ratio": 0.0,
            "aggregation_method": "none",
            "dispersion": 1.0,
        }
    center = _weighted_center(valid)
    kept = [
        (vector, weight)
        for vector, weight in valid
        if center is not None and cosine_distance(vector, center) <= policy.embedding_outlier_distance
    ]
    if not kept:
        kept = valid[:1]
    mean = _weighted_center(kept)
    dispersion = (
        sum(cosine_distance(vector, mean) * weight for vector, weight in kept)
        / sum(weight for _, weight in kept)
        if mean is not None
        else 1.0
    )
    return mean, mean is not None, {
        "valid_embedding_count": len(valid),
        "used_embedding_count": len(kept),
        "total_observation_count": len(detections),
        "support_ratio": len(valid) / max(1, len(detections)),
        "aggregation_method": "quality_weighted_l2_normalized_trimmed_mean",
        "dispersion": round(float(dispersion), 6),
    }


def _quality_weight(item: DetectionObservation) -> float:
    width = max(1.0, item.bbox_xyxy[2] - item.bbox_xyxy[0])
    height = max(1.0, item.bbox_xyxy[3] - item.bbox_xyxy[1])
    face_size = min(width, height)
    frontalness = _frontalness(item.landmarks_5_xy)
    return max(1e-6, face_size * max(0.0, item.detection_score) * frontalness)


def _frontalness(landmarks: tuple[tuple[float, float], ...]) -> float:
    if len(landmarks) != 5:
        return 0.5
    left_eye, right_eye, nose, _, _ = landmarks
    eye_span = max(1e-6, abs(right_eye[0] - left_eye[0]))
    midpoint = (left_eye[0] + right_eye[0]) / 2.0
    offset = abs(nose[0] - midpoint) / eye_span
    return max(0.25, 1.0 - min(1.0, 2.0 * offset))


def _weighted_center(
    vectors: list[tuple[tuple[float, ...], float]],
) -> tuple[float, ...] | None:
    total_weight = sum(weight for _, weight in vectors)
    if total_weight <= 0.0:
        return None
    dimension = len(vectors[0][0])
    return _normalize(
        tuple(
            sum(vector[index] * weight for vector, weight in vectors) / total_weight
            for index in range(dimension)
        )
    )


def cosine_distance(a: tuple[float, ...], b: tuple[float, ...] | None) -> float:
    if b is None:
        return 1.0
    dot = sum(x * y for x, y in zip(a, b))
    similarity = max(-1.0, min(1.0, dot))
    return (1.0 - similarity) / 2.0


def _normalize(vector: tuple[float, ...] | None) -> tuple[float, ...] | None:
    if vector is None:
        return None
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return None
    return tuple(value / norm for value in vector)

