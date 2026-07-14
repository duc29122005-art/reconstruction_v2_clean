from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from classroom_face_pipeline.modular.tracking import (
    AssociationEvidence,
    DetectionObservation,
    IdentityCandidate,
    TrackingPolicy,
    aggregate_embedding,
    associate_detections,
    group_tracklets,
)
from classroom_face_pipeline.modular.tracking.association import Tracklet, with_aggregate_embedding


@dataclass(frozen=True)
class TrackingBatchResult:
    tracklets: tuple[Tracklet, ...]
    identity_candidates: tuple[IdentityCandidate, ...]
    association_evidence: tuple[AssociationEvidence, ...]
    split_merge_evidence: tuple[dict[str, object], ...]
    embedding_metrics: tuple[dict[str, object], ...]


class TrackingAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool

    def track(
        self,
        detections: tuple[DetectionObservation, ...],
        *,
        stage02_package_hash: str,
        policy: TrackingPolicy,
    ) -> TrackingBatchResult:
        ...


class BaselineTrackingAdapter:
    adapter_name = "baseline_tracking_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def track(
        self,
        detections: tuple[DetectionObservation, ...],
        *,
        stage02_package_hash: str,
        policy: TrackingPolicy,
    ) -> TrackingBatchResult:
        tracklets, association_evidence, detections_by_id = associate_detections(
            detections,
            stage02_package_hash=stage02_package_hash,
            policy=policy,
        )
        aggregate_metrics: list[dict[str, object]] = []
        with_embeddings = []
        for tracklet in tracklets:
            source_detections = tuple(detections_by_id[item.detection_id] for item in tracklet.observations)
            embedding, valid, metrics = aggregate_embedding(source_detections, policy)
            aggregate_metrics.append({"tracklet_id": tracklet.tracklet_id, **metrics})
            with_embeddings.append(with_aggregate_embedding(tracklet, embedding, valid))
        grouped_tracklets, identities, split_merge = group_tracklets(tuple(with_embeddings), policy=policy)
        return TrackingBatchResult(
            tracklets=grouped_tracklets,
            identity_candidates=identities,
            association_evidence=association_evidence,
            split_merge_evidence=split_merge,
            embedding_metrics=tuple(aggregate_metrics),
        )

