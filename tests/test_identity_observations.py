"""Tests for identity-level observation and fusion-state foundations."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _embedding(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=512).astype(np.float32)
    emb /= np.linalg.norm(emb)
    return emb


def _observation(
    obs_id: str,
    frame_idx: int,
    yaw: float = 0.0,
    pitch: float = 0.0,
    embedding: np.ndarray | None = None,
    bbox: tuple[float, float, float, float] = (10, 10, 70, 70),
    timestamp_ms: float | None = None,
    quality_score: float = 0.8,
) -> "FaceObservation":
    from observations.face_observation import FaceObservation

    return FaceObservation(
        observation_id=obs_id,
        frame_idx=frame_idx,
        timestamp_ms=float(frame_idx * 100 if timestamp_ms is None else timestamp_ms),
        source="cam_a",
        bbox=np.array(bbox, dtype=np.float32),
        det_score=0.9,
        embedding=embedding,
        yaw=yaw,
        pitch=pitch,
        sharpness=20.0,
        quality_score=quality_score,
    )


def test_face_observation_normalizes_embedding_and_metadata() -> None:
    obs = _observation(
        "obs_1",
        frame_idx=1,
        embedding=np.ones(512, dtype=np.float32),
        bbox=(5, 10, 65, 90),
        quality_score=0.0,
    )

    assert obs.face_size == pytest.approx(60.0)
    assert obs.area == pytest.approx(4800.0)
    assert obs.embedding is not None
    assert np.linalg.norm(obs.embedding) == pytest.approx(1.0)
    meta = obs.to_metadata()
    assert meta["observation_id"] == "obs_1"
    assert "bbox" in meta


def test_identity_store_groups_same_embedding_and_splits_different() -> None:
    from identity.observation_store import IdentityObservationStore

    emb_a = _embedding(1)
    emb_b = _embedding(99)
    store = IdentityObservationStore(embedding_similarity_threshold=0.75)

    track_1 = store.add_observation(_observation("obs_1", 1, embedding=emb_a))
    track_2 = store.add_observation(_observation("obs_2", 2, embedding=emb_a))
    track_3 = store.add_observation(_observation("obs_3", 3, embedding=emb_b))

    assert track_1.identity_id == track_2.identity_id
    assert track_3.identity_id != track_1.identity_id
    assert len(store.tracks) == 2
    assert store.get_track(track_1.identity_id).n_observations == 2


def test_identity_store_iou_fallback_without_embedding() -> None:
    from identity.observation_store import IdentityObservationStore

    store = IdentityObservationStore(iou_threshold=0.3, max_time_gap_ms=500.0)
    track_1 = store.add_observation(
        _observation("obs_1", 1, embedding=None, bbox=(10, 10, 70, 70))
    )
    track_2 = store.add_observation(
        _observation("obs_2", 2, embedding=None, bbox=(12, 12, 72, 72))
    )

    assert track_1.identity_id == track_2.identity_id
    assert track_1.n_observations == 2


def test_coverage_selector_covers_pose_regions() -> None:
    from video.coverage_selector import CoverageAwareSelector, CoverageSelectionConfig

    observations = [
        _observation("front", 1, yaw=0.0, pitch=0.0),
        _observation("left", 2, yaw=-35.0, pitch=0.0),
        _observation("right", 3, yaw=35.0, pitch=0.0),
        _observation("upper", 4, yaw=0.0, pitch=-30.0),
        _observation("lower", 5, yaw=0.0, pitch=30.0),
        _observation("low_quality", 6, yaw=5.0, pitch=0.0, quality_score=0.01),
    ]
    selector = CoverageAwareSelector(
        CoverageSelectionConfig(max_total=5, max_per_region=1, min_quality_score=0.1)
    )

    selected = selector.select(observations)
    report = selector.report(observations, selected)

    assert len(selected) == 5
    assert report.missing_regions == []
    assert report.region_counts["frontal_nose"] == 1
    assert report.region_counts["yaw_left"] == 1
    assert report.region_counts["yaw_right"] == 1
    assert all(obs.observation_id != "low_quality" for obs in selected)


def test_identity_geometry_state_updates_vertices() -> None:
    from face_template.face_model import (
        CanonicalFaceTemplateConfig,
        ParametricFaceTemplateBuilder,
    )
    from fusion.identity_geometry_state import IdentityGeometryState

    template = ParametricFaceTemplateBuilder(
        CanonicalFaceTemplateConfig(rows=12, cols=10)
    ).build()
    state = IdentityGeometryState.from_template(template)

    indices = np.arange(20, dtype=np.int64)
    observed = template.vertices[indices].astype(np.float64)
    observed[:, 2] += 5.0
    confidence = np.linspace(1.0, 5.0, len(indices), dtype=np.float64)

    result = state.update_vertices(
        vertex_indices=indices,
        observed_points=observed,
        confidences=confidence,
        frame_idx=10,
        observation_id="obs_geometry",
        residual_blend=1.0,
        tangential_blend=0.0,
    )

    assert result.n_vertices_updated == len(indices)
    assert state.coverage_ratio > 0.0
    assert np.all(state.confidence[indices] > 0.0)
    assert np.all(state.visibility_count[indices] == 1)
    assert np.all(state.last_update_frame[indices] == 10)
    assert state.region_coverage()

