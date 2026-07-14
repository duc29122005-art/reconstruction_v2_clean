from classroom_face_pipeline.modular.tracking import TrackingPolicy, associate_detections
from tracking_test_helpers import obs


def test_short_gap_keeps_track_lost_then_recovers():
    tracklets, _, _ = associate_detections(
        (obs("a", 0, 10), obs("b", 2, 12)),
        stage02_package_hash="sha256:" + "1" * 64,
        policy=TrackingPolicy(max_frame_gap=2, maximum_association_cost=0.8),
    )
    assert len(tracklets) == 1


def test_long_gap_terminates_track():
    tracklets, _, _ = associate_detections(
        (obs("a", 0, 10), obs("b", 5, 12)),
        stage02_package_hash="sha256:" + "1" * 64,
        policy=TrackingPolicy(max_frame_gap=1, maximum_association_cost=0.8),
    )
    assert len(tracklets) == 2


def test_unmatched_detection_creates_new_tracklet():
    tracklets, _, _ = associate_detections(
        (obs("a", 0, 10), obs("b", 1, 200)),
        stage02_package_hash="sha256:" + "1" * 64,
        policy=TrackingPolicy(maximum_association_cost=0.5),
    )
    assert len(tracklets) == 2
