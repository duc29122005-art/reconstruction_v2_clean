"""
FaceTracker — track a single identity across video frames using embeddings.

When multiple people appear in a video, the tracker maintains a reference
embedding for the target person and filters out all other detections.

The first frame with a face is used to initialize the target identity.
Subsequent frames are matched to the reference using cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from utils.logger import get_logger
from face_analysis.detector import FaceDetection
from face_analysis.embedding import FaceEmbedder

log = get_logger(__name__)


@dataclass
class TrackedIdentity:
    """
    State maintained by :class:`FaceTracker` for the tracked person.

    Attributes:
        reference_embedding: L2-normalized mean embedding of the tracked person.
        confirmed_detections: All detections accepted for this identity.
        n_updated:            Number of times the reference was updated.
    """

    reference_embedding: np.ndarray
    confirmed_detections: List[FaceDetection] = field(default_factory=list)
    n_updated: int = 0

    def update_reference(
        self,
        new_embedding: np.ndarray,
        alpha: float = 0.05,
    ) -> None:
        """
        Exponential moving average update of the reference embedding.

        Keeps the reference from drifting too fast while adapting to
        gradual appearance changes (lighting, expression).

        Args:
            new_embedding: Incoming normalized embedding.
            alpha:         Blend weight for the new embedding (0 = no update).
        """
        updated = (1.0 - alpha) * self.reference_embedding + alpha * new_embedding
        norm = np.linalg.norm(updated)
        if norm > 1e-8:
            self.reference_embedding = updated / norm
        self.n_updated += 1


class FaceTracker:
    """
    Track a single face identity across frames using embedding similarity.

    Typical usage::

        tracker = FaceTracker(similarity_threshold=0.4)

        # Initialize with the first frame that has a face.
        tracker.initialize(first_detection)

        # For each subsequent frame:
        best = tracker.match(frame_detections)
        if best is not None:
            selected_frames.append(best)

    Args:
        similarity_threshold: Minimum cosine similarity to accept a detection
                              as belonging to the tracked identity.
        update_reference:     Whether to update the reference embedding with
                              accepted detections (EMA).
        update_alpha:         EMA blend weight (0.0–1.0).  Smaller = slower adaptation.
        max_tracked:          Maximum detections to store (0 = unlimited).
    """

    def __init__(
        self,
        similarity_threshold: float = 0.40,
        update_reference: bool = True,
        update_alpha: float = 0.05,
        max_tracked: int = 0,
    ) -> None:
        self._threshold = float(similarity_threshold)
        self._update_reference = update_reference
        self._update_alpha = float(update_alpha)
        self._max_tracked = max_tracked
        self._identity: Optional[TrackedIdentity] = None
        self._embedder = FaceEmbedder(similarity_threshold=similarity_threshold)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_initialized(self) -> bool:
        """Return True if the tracker has been initialized with a reference face."""
        return self._identity is not None

    @property
    def reference_embedding(self) -> Optional[np.ndarray]:
        """Return the current reference embedding, or None if not initialized."""
        return self._identity.reference_embedding if self._identity else None

    def initialize(self, detection: FaceDetection) -> None:
        """
        Initialize the tracker from a single reference detection.

        Args:
            detection: A :class:`FaceDetection` with a valid (non-None) embedding.

        Raises:
            ValueError: if *detection* has no embedding.
        """
        if detection.embedding is None:
            raise ValueError("Cannot initialize tracker: detection has no embedding.")

        ref_emb = detection.embedding.ravel().astype(np.float32)
        norm = np.linalg.norm(ref_emb)
        if norm > 1e-8:
            ref_emb /= norm

        self._identity = TrackedIdentity(
            reference_embedding=ref_emb,
            confirmed_detections=[detection],
        )
        log.info(
            "FaceTracker initialized. "
            "det_score=%.2f, yaw=%.1f°.",
            detection.det_score,
            detection.yaw,
        )

    def initialize_from_largest(
        self,
        detections: List[FaceDetection],
    ) -> Optional[FaceDetection]:
        """
        Initialize the tracker by selecting the largest face in *detections*.

        Args:
            detections: List of detections from the first frame.

        Returns:
            The selected reference detection, or None if list is empty or
            all detections lack embeddings.
        """
        if not detections:
            return None

        candidates = [d for d in detections if d.embedding is not None]
        if not candidates:
            log.warning("No detections with embeddings available for initialization.")
            return None

        # Prefer the detection with the largest bounding box and high score.
        best = max(candidates, key=lambda d: d.area * d.det_score)
        self.initialize(best)
        return best

    def match(
        self,
        detections: List[FaceDetection],
    ) -> Optional[FaceDetection]:
        """
        Return the detection that best matches the tracked identity.

        Args:
            detections: List of :class:`FaceDetection` from the current frame.

        Returns:
            The best-matching detection, or None if no match exceeds the threshold.

        Raises:
            RuntimeError: if the tracker has not been initialized.
        """
        if self._identity is None:
            raise RuntimeError(
                "FaceTracker must be initialized before calling match()."
            )

        if not detections:
            return None

        candidates = [d for d in detections if d.embedding is not None]
        if not candidates:
            return None

        best_det: Optional[FaceDetection] = None
        best_sim = -2.0

        for det in candidates:
            sim = self._embedder.cosine_similarity(
                det.embedding,
                self._identity.reference_embedding,
            )
            if sim > best_sim:
                best_sim = sim
                best_det = det

        if best_sim < self._threshold:
            log.debug(
                "No match found (best_sim=%.3f < threshold=%.3f).",
                best_sim,
                self._threshold,
            )
            return None

        log.debug("Match accepted: sim=%.3f, yaw=%.1f°.", best_sim, best_det.yaw)

        # Accumulate and optionally update reference.
        self._identity.confirmed_detections.append(best_det)
        if self._max_tracked > 0:
            self._identity.confirmed_detections = (
                self._identity.confirmed_detections[-self._max_tracked :]
            )

        if self._update_reference:
            self._identity.update_reference(best_det.embedding, alpha=self._update_alpha)

        return best_det

    def get_all_detections(self) -> List[FaceDetection]:
        """Return all accepted detections accumulated so far."""
        if self._identity is None:
            return []
        return list(self._identity.confirmed_detections)

    def reset(self) -> None:
        """Reset the tracker state (e.g. when processing a new video)."""
        self._identity = None
        log.debug("FaceTracker reset.")
