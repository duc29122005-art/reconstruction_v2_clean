from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionQualityPolicy:
    policy_name: str = "tiny_face_detection_quality"
    policy_version: str = "1.0.0"
    minimum_detection_size: int = 20
    minimum_embedding_size: int = 80
    minimum_detection_score: float = 0.3
    minimum_embedding_score: float = 0.5

    def detection_valid(self, *, width: float, height: float, score: float) -> bool:
        return (
            min(width, height) >= self.minimum_detection_size
            and score >= self.minimum_detection_score
        )

    def embedding_valid(self, *, width: float, height: float, score: float) -> bool:
        return (
            min(width, height) >= self.minimum_embedding_size
            and score >= self.minimum_embedding_score
        )

    def embedding_reason(self, *, width: float, height: float, score: float) -> str | None:
        if self.embedding_valid(width=width, height=height, score=score):
            return None
        if min(width, height) < self.minimum_embedding_size:
            return "QUALITY_FACE_TOO_SMALL_FOR_RELIABLE_EMBEDDING"
        return "QUALITY_EMBEDDING_SCORE_TOO_LOW"

