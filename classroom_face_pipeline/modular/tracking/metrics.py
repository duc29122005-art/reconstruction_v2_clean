from __future__ import annotations

from classroom_face_pipeline.modular.tracking.association import Tracklet
from classroom_face_pipeline.modular.tracking.grouping import IdentityCandidate


def tracking_summary(
    *,
    detection_count: int,
    tracklets: tuple[Tracklet, ...],
    identities: tuple[IdentityCandidate, ...],
) -> dict[str, object]:
    lengths = [len(track.observations) for track in tracklets]
    return {
        "detections_consumed": detection_count,
        "unmatched_detections": sum(1 for track in tracklets if len(track.observations) == 1),
        "tracklet_count": len(tracklets),
        "confirmed_tracklet_count": sum(1 for track in tracklets if track.status == "confirmed"),
        "track_length_min": min(lengths) if lengths else 0,
        "track_length_max": max(lengths) if lengths else 0,
        "embedding_supported_tracklets": sum(1 for track in tracklets if track.aggregate_embedding_valid),
        "high_id_switch_risk_count": sum(1 for track in tracklets if track.id_switch_risk >= 0.75),
        "identity_candidate_count": len(identities),
        "ambiguous_grouping_count": sum(
            1 for identity in identities if identity.ambiguity_status != "unambiguous"
        ),
    }


def ambiguity_summary(tracklets: tuple[Tracklet, ...], identities: tuple[IdentityCandidate, ...]) -> dict[str, object]:
    return {
        "split_candidate_count": sum(1 for track in tracklets if track.split_evidence),
        "merge_candidate_count": sum(1 for track in tracklets if track.merge_candidates),
        "identity_status_counts": {
            status: sum(1 for identity in identities if identity.ambiguity_status == status)
            for status in sorted({identity.ambiguity_status for identity in identities})
        },
    }

