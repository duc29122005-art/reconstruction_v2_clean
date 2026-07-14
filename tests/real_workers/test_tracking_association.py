from classroom_face_pipeline.modular.tracking import TrackingPolicy, associate_detections, association_cost
from tracking_test_helpers import obs


def test_same_face_is_associated_across_adjacent_frames():
    policy = TrackingPolicy(maximum_association_cost=0.8)
    tracklets, _, _ = associate_detections(
        (obs("a", 0, 10), obs("b", 1, 12)),
        stage02_package_hash="sha256:" + "1" * 64,
        policy=policy,
    )
    assert len(tracklets) == 1
    assert [item.detection_id for item in tracklets[0].observations] == ["a", "b"]


def test_embedding_invalid_detection_can_still_be_tracked():
    policy = TrackingPolicy(maximum_association_cost=0.8)
    tracklets, _, _ = associate_detections(
        (obs("a", 0, 10, None, False), obs("b", 1, 11, None, False)),
        stage02_package_hash="sha256:" + "1" * 64,
        policy=policy,
    )
    assert len(tracklets) == 1


def test_embedding_cost_is_only_used_when_both_embeddings_are_valid():
    policy = TrackingPolicy()
    cost = association_cost(obs("a", 0, 10, (1, 0), True), obs("b", 1, 11, None, False), policy)
    assert cost["appearance_cost"] is None


def test_assignment_is_independent_of_detection_input_order():
    policy = TrackingPolicy(maximum_association_cost=0.8)
    detections = (obs("a", 0, 10), obs("b", 0, 80), obs("c", 1, 12), obs("d", 1, 82))
    forward, _, _ = associate_detections(detections, stage02_package_hash="sha256:" + "1" * 64, policy=policy)
    shuffled, _, _ = associate_detections(tuple(reversed(detections)), stage02_package_hash="sha256:" + "1" * 64, policy=policy)
    assert [[o.detection_id for o in t.observations] for t in forward] == [
        [o.detection_id for o in t.observations] for t in shuffled
    ]


def test_stable_tie_break_produces_repeatable_membership():
    policy = TrackingPolicy(maximum_association_cost=0.8)
    detections = (obs("a", 0, 10), obs("b", 1, 12), obs("c", 1, 12))
    first, _, _ = associate_detections(detections, stage02_package_hash="sha256:" + "1" * 64, policy=policy)
    second, _, _ = associate_detections(detections, stage02_package_hash="sha256:" + "1" * 64, policy=policy)
    assert first == second
