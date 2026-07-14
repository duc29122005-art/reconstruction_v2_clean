from __future__ import annotations

from dataclasses import dataclass

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.tracking.association import Tracklet, with_merge_candidates
from classroom_face_pipeline.modular.tracking.appearance import cosine_distance
from classroom_face_pipeline.modular.tracking.policies import TrackingPolicy


@dataclass(frozen=True)
class IdentityCandidate:
    identity_key: str
    member_tracklet_ids: tuple[str, ...]
    grouping_confidence: float
    grouping_evidence: tuple[str, ...]
    ambiguity_status: str


def group_tracklets(
    tracklets: tuple[Tracklet, ...],
    *,
    policy: TrackingPolicy,
) -> tuple[tuple[Tracklet, ...], tuple[IdentityCandidate, ...], tuple[dict[str, object], ...]]:
    merge_edges: dict[str, set[str]] = {track.tracklet_id: set() for track in tracklets}
    evidence_rows: list[dict[str, object]] = []
    for left in tracklets:
        for right in tracklets:
            if left.tracklet_id >= right.tracklet_id:
                continue
            if _overlap(left, right):
                evidence_rows.append(
                    {
                        "left_tracklet_id": left.tracklet_id,
                        "right_tracklet_id": right.tracklet_id,
                        "decision": "conflict_overlap",
                    }
                )
                continue
            distance = None
            if left.aggregate_embedding_valid and right.aggregate_embedding_valid:
                distance = cosine_distance(left.aggregate_embedding, right.aggregate_embedding)
            temporal_gap = max(0, max(left.start_frame, right.start_frame) - min(left.end_frame, right.end_frame))
            if distance is not None and distance <= policy.identity_grouping_threshold:
                merge_edges[left.tracklet_id].add(right.tracklet_id)
                merge_edges[right.tracklet_id].add(left.tracklet_id)
                evidence_rows.append(
                    {
                        "left_tracklet_id": left.tracklet_id,
                        "right_tracklet_id": right.tracklet_id,
                        "decision": "merge_candidate",
                        "embedding_distance": round(distance, 6),
                        "temporal_gap": temporal_gap,
                    }
                )
            else:
                evidence_rows.append(
                    {
                        "left_tracklet_id": left.tracklet_id,
                        "right_tracklet_id": right.tracklet_id,
                        "decision": "insufficient_evidence",
                        "embedding_distance": round(distance, 6) if distance is not None else None,
                        "temporal_gap": temporal_gap,
                    }
                )
    updated = tuple(
        with_merge_candidates(tracklet, tuple(sorted(merge_edges[tracklet.tracklet_id])))
        for tracklet in tracklets
    )
    groups = _connected_components(merge_edges)
    candidates = []
    for members in groups:
        member_tracklets = tuple(sorted(members))
        if len(member_tracklets) == 1:
            track = next(item for item in updated if item.tracklet_id == member_tracklets[0])
            status = "unambiguous" if track.status == "confirmed" else "insufficient_evidence"
            confidence = 0.75 if status == "unambiguous" else 0.25
        else:
            status = "review_required"
            confidence = 0.6
        identity_digest = canonical_hash(
            {
                "member_tracklet_ids": member_tracklets,
                "grouping_policy_hash": policy.policy_hash,
            }
        ).split(":", 1)[1]
        candidates.append(
            IdentityCandidate(
                identity_key=f"identity_{identity_digest[:16]}",
                member_tracklet_ids=member_tracklets,
                grouping_confidence=confidence,
                grouping_evidence=tuple(
                    row["decision"] for row in evidence_rows if row.get("decision") == "merge_candidate"
                ),
                ambiguity_status=status,
            )
        )
    return updated, tuple(sorted(candidates, key=lambda item: item.identity_key)), tuple(evidence_rows)


def _overlap(left: Tracklet, right: Tracklet) -> bool:
    return not (left.end_frame < right.start_frame or right.end_frame < left.start_frame)


def _connected_components(edges: dict[str, set[str]]) -> list[set[str]]:
    remaining = set(edges)
    groups: list[set[str]] = []
    while remaining:
        root = remaining.pop()
        group = {root}
        stack = [root]
        while stack:
            current = stack.pop()
            for neighbor in edges[current]:
                if neighbor not in group:
                    group.add(neighbor)
                    stack.append(neighbor)
                    remaining.discard(neighbor)
        groups.append(group)
    return groups

