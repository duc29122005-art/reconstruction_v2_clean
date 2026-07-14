from classroom_face_pipeline.modular.adapters.tracking_adapter import BaselineTrackingAdapter
from classroom_face_pipeline.modular.tracking import TrackingPolicy
from tracking_test_helpers import obs


def test_simultaneous_tracklets_cannot_be_grouped_as_one_identity():
    adapter = BaselineTrackingAdapter()
    result = adapter.track(
        (obs("a", 0, 10, (1, 0)), obs("b", 0, 100, (1, 0))),
        stage02_package_hash="sha256:" + "1" * 64,
        policy=TrackingPolicy(minimum_track_length=1),
    )
    assert all(len(candidate.member_tracklet_ids) == 1 for candidate in result.identity_candidates)
    assert any(row["decision"] == "conflict_overlap" for row in result.split_merge_evidence)


def test_non_overlapping_tracklets_can_be_merge_candidates():
    adapter = BaselineTrackingAdapter()
    result = adapter.track(
        (obs("a", 0, 10, (1, 0)), obs("b", 5, 12, (1, 0))),
        stage02_package_hash="sha256:" + "1" * 64,
        policy=TrackingPolicy(max_frame_gap=1, minimum_track_length=1, identity_grouping_threshold=0.1),
    )
    assert any(row["decision"] == "merge_candidate" for row in result.split_merge_evidence)
    assert any(len(candidate.member_tracklet_ids) == 2 for candidate in result.identity_candidates)


def test_track_survives_without_aggregate_embedding():
    adapter = BaselineTrackingAdapter()
    result = adapter.track(
        (obs("a", 0, 10, None, False), obs("b", 1, 12, None, False)),
        stage02_package_hash="sha256:" + "1" * 64,
        policy=TrackingPolicy(maximum_association_cost=0.8),
    )
    assert len(result.tracklets) == 1
    assert result.tracklets[0].aggregate_embedding_valid is False
