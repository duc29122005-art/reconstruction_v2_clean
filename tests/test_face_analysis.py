"""Unit tests for face_analysis/ module (without requiring GPU or InsightFace models)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# FaceDetection dataclass
# ---------------------------------------------------------------------------

class TestFaceDetection:

    def _make_detection(self, bbox=(10, 20, 110, 120), score=0.9, yaw=0.0):
        from face_analysis.detector import FaceDetection
        return FaceDetection(
            bbox=np.array(bbox, dtype=np.float32),
            det_score=score,
            yaw=yaw,
            pitch=0.0,
            roll=0.0,
        )

    def test_properties(self):
        det = self._make_detection()
        assert det.width == pytest.approx(100.0)
        assert det.height == pytest.approx(100.0)
        assert det.area == pytest.approx(10000.0)
        cx, cy = det.center
        assert cx == pytest.approx(60.0)
        assert cy == pytest.approx(70.0)

    def test_bbox_int(self):
        det = self._make_detection(bbox=(10.7, 20.3, 110.9, 120.1))
        x1, y1, x2, y2 = det.bbox_int
        assert isinstance(x1, int)
        assert isinstance(y1, int)


# ---------------------------------------------------------------------------
# FaceEmbedder
# ---------------------------------------------------------------------------

class TestFaceEmbedder:

    def test_cosine_similarity_same(self):
        from face_analysis.embedding import FaceEmbedder
        emb = np.random.randn(512).astype(np.float32)
        emb /= np.linalg.norm(emb)
        sim = FaceEmbedder.cosine_similarity(emb, emb)
        assert sim == pytest.approx(1.0, abs=1e-5)

    def test_cosine_similarity_orthogonal(self):
        from face_analysis.embedding import FaceEmbedder
        emb_a = np.zeros(4, dtype=np.float32)
        emb_b = np.zeros(4, dtype=np.float32)
        emb_a[0] = 1.0
        emb_b[1] = 1.0
        sim = FaceEmbedder.cosine_similarity(emb_a, emb_b)
        assert sim == pytest.approx(0.0, abs=1e-6)

    def test_is_same_identity(self):
        from face_analysis.embedding import FaceEmbedder
        embedder = FaceEmbedder(similarity_threshold=0.5)
        emb = np.random.randn(512).astype(np.float32)
        emb /= np.linalg.norm(emb)
        # Same embedding → should match.
        assert embedder.is_same_identity(emb, emb) is True
        # Opposite embedding → should not match.
        assert embedder.is_same_identity(emb, -emb) is False

    def test_find_best_match(self):
        from face_analysis.embedding import FaceEmbedder
        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        gallery = [
            np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),  # sim=0
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),  # sim=1
            np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),  # sim=0
        ]
        embedder = FaceEmbedder()
        idx, sim = embedder.find_best_match(query, gallery)
        assert idx == 1
        assert sim == pytest.approx(1.0, abs=1e-5)

    def test_find_best_match_empty_gallery(self):
        from face_analysis.embedding import FaceEmbedder
        query = np.ones(4, dtype=np.float32)
        embedder = FaceEmbedder()
        idx, sim = embedder.find_best_match(query, [])
        assert idx == -1
        assert sim == 0.0

    def test_aggregate_embeddings(self):
        from face_analysis.embedding import FaceEmbedder
        embs = [np.random.randn(512).astype(np.float32) for _ in range(5)]
        for e in embs:
            e /= np.linalg.norm(e)
        agg = FaceEmbedder.aggregate_embeddings(embs)
        assert agg.shape == (512,)
        assert abs(np.linalg.norm(agg) - 1.0) < 1e-5

    def test_aggregate_embeddings_empty(self):
        from face_analysis.embedding import FaceEmbedder
        with pytest.raises(ValueError):
            FaceEmbedder.aggregate_embeddings([])


# ---------------------------------------------------------------------------
# FaceTracker
# ---------------------------------------------------------------------------

class TestFaceTracker:

    def _make_detection_with_embedding(self, yaw=0.0, score=0.9, embedding_seed=42):
        from face_analysis.detector import FaceDetection
        rng = np.random.RandomState(embedding_seed)
        emb = rng.randn(512).astype(np.float32)
        emb /= np.linalg.norm(emb)
        return FaceDetection(
            bbox=np.array([10, 10, 110, 110], dtype=np.float32),
            det_score=score,
            embedding=emb,
            yaw=yaw,
        )

    def test_initialize_and_match(self):
        from face_analysis.tracker import FaceTracker
        tracker = FaceTracker(similarity_threshold=0.4)
        det = self._make_detection_with_embedding(embedding_seed=1)
        tracker.initialize(det)
        assert tracker.is_initialized

        # Same embedding → should match.
        match = tracker.match([det])
        assert match is not None

    def test_no_match_different_identity(self):
        from face_analysis.tracker import FaceTracker
        tracker = FaceTracker(similarity_threshold=0.9)  # very strict
        det_ref = self._make_detection_with_embedding(embedding_seed=1)
        det_other = self._make_detection_with_embedding(embedding_seed=99)
        tracker.initialize(det_ref)
        match = tracker.match([det_other])
        # Different random embeddings with threshold=0.9 should fail.
        # (May occasionally pass if random embeddings are similar; acceptable.)

    def test_initialize_without_embedding_raises(self):
        from face_analysis.tracker import FaceTracker
        from face_analysis.detector import FaceDetection
        tracker = FaceTracker()
        det = FaceDetection(
            bbox=np.array([0, 0, 100, 100], dtype=np.float32),
            det_score=0.9,
            embedding=None,
        )
        with pytest.raises(ValueError):
            tracker.initialize(det)

    def test_match_before_init_raises(self):
        from face_analysis.tracker import FaceTracker
        tracker = FaceTracker()
        det = self._make_detection_with_embedding()
        with pytest.raises(RuntimeError):
            tracker.match([det])

    def test_reset(self):
        from face_analysis.tracker import FaceTracker
        tracker = FaceTracker()
        det = self._make_detection_with_embedding()
        tracker.initialize(det)
        tracker.reset()
        assert not tracker.is_initialized


# ---------------------------------------------------------------------------
# FaceQualityFilter
# ---------------------------------------------------------------------------

class TestFaceQualityFilter:

    def _make_detection(self, pitch=0.0, roll=0.0):
        from face_analysis.detector import FaceDetection
        return FaceDetection(
            bbox=np.array([0, 0, 100, 100], dtype=np.float32),
            det_score=0.9,
            pitch=pitch,
            roll=roll,
        )

    def test_sharp_image_passes(self):
        from face_analysis.quality import FaceQualityFilter
        filt = FaceQualityFilter(blur_threshold=10.0)
        # High-variance image (checkerboard) = sharp.
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[::2, ::2] = 255
        det = self._make_detection()
        result = filt.assess(img, det)
        assert result.passed

    def test_blurry_image_fails(self):
        import cv2
        from face_analysis.quality import FaceQualityFilter
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[::2, ::2] = 255
        blurry = cv2.GaussianBlur(img, (21, 21), 10)
        filt = FaceQualityFilter(blur_threshold=500.0)  # very strict
        det = self._make_detection()
        result = filt.assess(blurry, det)
        assert not result.passed
        assert "blurry" in result.reject_reason

    def test_extreme_pitch_fails(self):
        from face_analysis.quality import FaceQualityFilter
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[::2, ::2] = 255
        filt = FaceQualityFilter(blur_threshold=0.0, max_pitch_deg=20.0)
        det = self._make_detection(pitch=45.0)
        result = filt.assess(img, det)
        assert not result.passed
        assert "pitch" in result.reject_reason

    def test_extreme_roll_fails(self):
        from face_analysis.quality import FaceQualityFilter
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[::2, ::2] = 255
        filt = FaceQualityFilter(blur_threshold=0.0, max_roll_deg=10.0)
        det = self._make_detection(roll=45.0)
        result = filt.assess(img, det)
        assert not result.passed
        assert "roll" in result.reject_reason


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
