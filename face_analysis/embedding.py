"""
FaceEmbedder — extract and compare face recognition embeddings.

Uses the embedding produced by InsightFace FaceAnalysis (already included
in FaceDetection objects when compute_embeddings=True in FaceDetector).
This module provides utilities for embedding comparison and management.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from utils.logger import get_logger
from face_analysis.detector import FaceDetection

log = get_logger(__name__)

_EMBEDDING_DIM = 512  # InsightFace buffalo_l embedding dimensionality


class FaceEmbedder:
    """
    Utility class for face embedding extraction and comparison.

    InsightFace's FaceAnalysis already computes normalized embeddings.
    This class provides:
    - Cosine similarity computation
    - Embedding database management for identity tracking
    - Batch comparison utilities

    Note:
        Embeddings are already extracted by :class:`~face_analysis.detector.FaceDetector`
        when ``compute_embeddings=True`` (the default).  This class operates on those
        pre-extracted embeddings rather than running a separate model pass.
    """

    def __init__(self, similarity_threshold: float = 0.4) -> None:
        """
        Args:
            similarity_threshold: Minimum cosine similarity to consider two
                                  embeddings as belonging to the same identity.
        """
        self._threshold = float(similarity_threshold)

    # ------------------------------------------------------------------
    # Similarity
    # ------------------------------------------------------------------

    @staticmethod
    def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
        """
        Compute cosine similarity between two L2-normalized embeddings.

        Args:
            emb_a: First embedding vector (must be non-zero).
            emb_b: Second embedding vector (must be non-zero).

        Returns:
            Cosine similarity in [-1, 1].  InsightFace embeddings are already
            L2-normalized, so the dot product equals the cosine similarity.
        """
        emb_a = emb_a.ravel().astype(np.float32)
        emb_b = emb_b.ravel().astype(np.float32)

        norm_a = np.linalg.norm(emb_a)
        norm_b = np.linalg.norm(emb_b)
        if norm_a < 1e-8 or norm_b < 1e-8:
            return 0.0

        return float(np.dot(emb_a / norm_a, emb_b / norm_b))

    def is_same_identity(
        self,
        emb_a: np.ndarray,
        emb_b: np.ndarray,
    ) -> bool:
        """
        Return True if two embeddings exceed the similarity threshold.

        Args:
            emb_a: First embedding.
            emb_b: Second embedding.

        Returns:
            True if cosine similarity ≥ threshold.
        """
        return self.cosine_similarity(emb_a, emb_b) >= self._threshold

    def find_best_match(
        self,
        query: np.ndarray,
        gallery: List[np.ndarray],
    ) -> Tuple[int, float]:
        """
        Find the gallery embedding most similar to *query*.

        Args:
            query:   Query embedding vector.
            gallery: List of gallery embedding vectors.

        Returns:
            Tuple of (best_gallery_index, similarity_score).
            Returns (-1, 0.0) if gallery is empty.
        """
        if not gallery:
            return -1, 0.0

        query = query.ravel().astype(np.float32)
        norm_q = np.linalg.norm(query)
        if norm_q < 1e-8:
            return -1, 0.0
        query = query / norm_q

        best_idx = -1
        best_sim = -2.0

        for i, ref in enumerate(gallery):
            ref = ref.ravel().astype(np.float32)
            norm_r = np.linalg.norm(ref)
            if norm_r < 1e-8:
                continue
            ref = ref / norm_r
            sim = float(np.dot(query, ref))
            if sim > best_sim:
                best_sim = sim
                best_idx = i

        return best_idx, best_sim

    # ------------------------------------------------------------------
    # Embedding management
    # ------------------------------------------------------------------

    @staticmethod
    def aggregate_embeddings(embeddings: List[np.ndarray]) -> np.ndarray:
        """
        Compute a mean (centroid) embedding from a list of embeddings.

        The result is L2-normalized so it can be compared with cosine similarity.

        Args:
            embeddings: List of (D,) embedding arrays.

        Returns:
            (D,) L2-normalized mean embedding.

        Raises:
            ValueError: if *embeddings* is empty.
        """
        if not embeddings:
            raise ValueError("Cannot aggregate an empty list of embeddings.")

        stacked = np.stack([e.ravel() for e in embeddings], axis=0)
        mean_emb = stacked.mean(axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm < 1e-8:
            return mean_emb
        return mean_emb / norm

    @staticmethod
    def filter_outlier_embeddings(
        embeddings: List[np.ndarray],
        threshold: float = 0.3,
    ) -> List[np.ndarray]:
        """
        Remove embeddings that are far from the cluster centroid.

        Useful for removing noisy detections from the tracked identity's
        embedding set.

        Args:
            embeddings: List of embedding arrays.
            threshold:  Minimum cosine similarity to the centroid to keep.

        Returns:
            Filtered list of embeddings.
        """
        if len(embeddings) <= 2:
            return embeddings

        stacked = np.stack([e.ravel() for e in embeddings], axis=0).astype(np.float32)
        norms = np.linalg.norm(stacked, axis=1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        normalized = stacked / norms

        centroid = normalized.mean(axis=0)
        centroid /= (np.linalg.norm(centroid) + 1e-8)

        similarities = normalized @ centroid
        kept = [emb for emb, sim in zip(embeddings, similarities) if sim >= threshold]
        log.debug(
            "Embedding filtering: kept %d / %d (threshold=%.2f).",
            len(kept),
            len(embeddings),
            threshold,
        )
        return kept if kept else embeddings
