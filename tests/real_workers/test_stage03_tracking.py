from classroom_face_pipeline.modular.adapters.tracking_adapter import BaselineTrackingAdapter
from classroom_face_pipeline.modular.tracking import TrackingPolicy
from tracking_test_helpers import obs


def test_aggregate_embedding_uses_only_valid_embeddings():
    result = BaselineTrackingAdapter().track(
        (
            obs("a", 0, 10, (1, 0), True),
            obs("b", 1, 11, None, False),
            obs("c", 2, 12, (1, 0), True),
        ),
        stage02_package_hash="sha256:" + "1" * 64,
        policy=TrackingPolicy(maximum_association_cost=0.8),
    )
    assert result.tracklets[0].aggregate_embedding_valid is True
    assert result.embedding_metrics[0]["valid_embedding_count"] == 2


def test_embedding_outlier_does_not_dominate_aggregate():
    result = BaselineTrackingAdapter().track(
        (
            obs("a", 0, 10, (1, 0), True),
            obs("b", 1, 11, (1, 0), True),
            obs("c", 2, 12, (-1, 0), True),
        ),
        stage02_package_hash="sha256:" + "1" * 64,
        policy=TrackingPolicy(maximum_association_cost=0.95, embedding_outlier_distance=0.2),
    )
    assert result.tracklets[0].aggregate_embedding[0] > 0.9
