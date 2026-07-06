"""
Multi-identity observation store for unconstrained face videos.

This module is a conservative foundation for replacing the old single-target
tracker. It groups face observations into identity tracks while keeping all
per-frame evidence available for later reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np

from face_analysis.embedding import FaceEmbedder
from observations.face_observation import FaceObservation
from utils.logger import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class IdentityMatch:
    """
    Candidate match between an observation and an existing identity.

    Attributes:
        identity_id: Matched identity identifier.
        score: Combined association score.
        embedding_similarity: Cosine similarity, or 0 when unavailable.
        iou: Bbox IoU against the latest observation from the identity.
        time_gap_ms: Time since the latest observation in the identity.
    """

    identity_id: str
    score: float
    embedding_similarity: float
    iou: float
    time_gap_ms: float


@dataclass
class IdentityTrack:
    """
    Accumulated observations for one person.

    The embedding centroid is updated slowly because tiny 60 px faces can
    produce noisy recognition vectors.
    """

    identity_id: str
    observations: List[FaceObservation] = field(default_factory=list)
    embedding_centroid: Optional[np.ndarray] = field(default=None, repr=False)
    n_embedding_updates: int = 0

    def add_observation(self, observation: FaceObservation, embedding_alpha: float = 0.05) -> None:
        """Append an observation and update aggregate metadata."""
        observation.identity_id = self.identity_id
        self.observations.append(observation)
        if observation.embedding is not None:
            self._update_embedding(observation.embedding, embedding_alpha)

    @property
    def latest(self) -> Optional[FaceObservation]:
        """Most recent observation by insertion order."""
        return self.observations[-1] if self.observations else None

    @property
    def n_observations(self) -> int:
        """Number of observations in the identity."""
        return len(self.observations)

    @property
    def yaw_range(self) -> tuple[float, float]:
        """Minimum and maximum yaw seen for this identity."""
        if not self.observations:
            return 0.0, 0.0
        yaws = [obs.yaw for obs in self.observations]
        return float(min(yaws)), float(max(yaws))

    @property
    def mean_quality(self) -> float:
        """Mean observation quality."""
        if not self.observations:
            return 0.0
        return float(np.mean([obs.quality_score for obs in self.observations]))

    def quality_sorted(self) -> List[FaceObservation]:
        """Return observations sorted by quality descending."""
        return sorted(self.observations, key=lambda obs: obs.quality_score, reverse=True)

    def _update_embedding(self, embedding: np.ndarray, alpha: float) -> None:
        """Slowly update the normalized embedding centroid."""
        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-8:
            return
        emb = emb / norm

        if self.embedding_centroid is None:
            self.embedding_centroid = emb
        else:
            a = float(np.clip(alpha, 0.0, 1.0))
            updated = (1.0 - a) * self.embedding_centroid + a * emb
            updated_norm = float(np.linalg.norm(updated))
            if updated_norm > 1e-8:
                self.embedding_centroid = updated / updated_norm
        self.n_embedding_updates += 1


class IdentityObservationStore:
    """
    Manage identity tracks and assign incoming observations.

    Args:
        embedding_similarity_threshold: Minimum cosine similarity for embedding
            based association.
        iou_threshold: Fallback IoU threshold when embeddings are unavailable.
        max_time_gap_ms: Maximum temporal gap for IoU-only fallback matching.
        embedding_alpha: Slow centroid update rate.
    """

    def __init__(
        self,
        embedding_similarity_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_time_gap_ms: float = 1000.0,
        embedding_alpha: float = 0.05,
    ) -> None:
        self._embedding_threshold = float(embedding_similarity_threshold)
        self._iou_threshold = float(iou_threshold)
        self._max_time_gap_ms = float(max_time_gap_ms)
        self._embedding_alpha = float(embedding_alpha)
        self._tracks: Dict[str, IdentityTrack] = {}
        self._next_id = 1

    @property
    def tracks(self) -> Dict[str, IdentityTrack]:
        """Identity track mapping."""
        return self._tracks

    def add_observation(self, observation: FaceObservation) -> IdentityTrack:
        """
        Assign an observation to the best identity or create a new identity.

        Returns:
            The identity track that now owns the observation.
        """
        match = self.find_best_match(observation)
        if match is None:
            track = self._create_track()
            log.debug("Created identity %s for observation %s.", track.identity_id, observation.observation_id)
        else:
            track = self._tracks[match.identity_id]
            log.debug(
                "Assigned observation %s to %s (score=%.3f, sim=%.3f, iou=%.3f).",
                observation.observation_id,
                match.identity_id,
                match.score,
                match.embedding_similarity,
                match.iou,
            )

        track.add_observation(observation, embedding_alpha=self._embedding_alpha)
        return track

    def add_observations(self, observations: Iterable[FaceObservation]) -> List[IdentityTrack]:
        """Assign a sequence of observations."""
        assigned: List[IdentityTrack] = []
        for observation in observations:
            assigned.append(self.add_observation(observation))
        return assigned

    def find_best_match(self, observation: FaceObservation) -> Optional[IdentityMatch]:
        """Return the best acceptable identity match for an observation."""
        best: Optional[IdentityMatch] = None
        for track in self._tracks.values():
            candidate = self._score_track(observation, track)
            if candidate is None:
                continue
            if best is None or candidate.score > best.score:
                best = candidate
        return best

    def get_track(self, identity_id: str) -> IdentityTrack:
        """Return an identity track by id."""
        return self._tracks[identity_id]

    def _create_track(self) -> IdentityTrack:
        """Create and register a new identity track."""
        identity_id = f"id_{self._next_id:04d}"
        self._next_id += 1
        track = IdentityTrack(identity_id=identity_id)
        self._tracks[identity_id] = track
        return track

    def _score_track(
        self,
        observation: FaceObservation,
        track: IdentityTrack,
    ) -> Optional[IdentityMatch]:
        """Score whether an observation belongs to a track."""
        latest = track.latest
        if latest is None:
            return None

        sim = 0.0
        has_embedding_match = False
        embeddings_available = observation.embedding is not None and track.embedding_centroid is not None
        if embeddings_available:
            sim = FaceEmbedder.cosine_similarity(observation.embedding, track.embedding_centroid)
            has_embedding_match = sim >= self._embedding_threshold

        iou = self._bbox_iou(observation.bbox, latest.bbox)
        time_gap = abs(float(observation.timestamp_ms - latest.timestamp_ms))
        same_source = observation.source == latest.source
        temporal_ok = time_gap <= self._max_time_gap_ms
        iou_match = (
            not embeddings_available
            and same_source
            and temporal_ok
            and iou >= self._iou_threshold
        )

        if not has_embedding_match and not iou_match:
            return None

        sim_score = (sim + 1.0) * 0.5 if has_embedding_match else 0.0
        iou_score = iou if iou_match else 0.0
        recency = max(0.0, 1.0 - time_gap / max(self._max_time_gap_ms, 1.0))
        quality = observation.quality_score

        if has_embedding_match:
            score = 0.65 * sim_score + 0.15 * iou_score + 0.10 * recency + 0.10 * quality
        else:
            score = 0.70 * iou_score + 0.20 * recency + 0.10 * quality

        return IdentityMatch(
            identity_id=track.identity_id,
            score=float(score),
            embedding_similarity=float(sim),
            iou=float(iou),
            time_gap_ms=float(time_gap),
        )

    @staticmethod
    def _bbox_iou(a: np.ndarray, b: np.ndarray) -> float:
        """Compute IoU between two ``[x1, y1, x2, y2]`` boxes."""
        box_a = np.asarray(a, dtype=np.float64)
        box_b = np.asarray(b, dtype=np.float64)

        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter_w = max(0.0, x2 - x1)
        inter_h = max(0.0, y2 - y1)
        inter = inter_w * inter_h

        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        denom = area_a + area_b - inter
        if denom <= 1e-8:
            return 0.0
        return float(inter / denom)
