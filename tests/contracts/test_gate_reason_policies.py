from classroom_face_pipeline.modular.contracts import (
    ReasonCodeCatalog,
    SampleDecision,
    SampleDecisionPolicy,
    ThresholdGatePolicy,
)
from classroom_face_pipeline.modular.foundation import GateStatus


def test_gate_policy_outputs_control_plane_gate() -> None:
    policy = ThresholdGatePolicy(
        policy_name="neutral_gate",
        policy_version="1.0.0",
        metric_name="confidence",
        minimum=0.8,
    )

    assert policy.evaluate({"confidence": 0.9}).gate_status == GateStatus.APPROVED
    assert policy.evaluate({"confidence": 0.5}).gate_status == GateStatus.REVIEW_REQUIRED


def test_sample_decision_is_separate_from_gate() -> None:
    policy = SampleDecisionPolicy(
        policy_name="sample_quality",
        policy_version="1.0.0",
        metric_name="teacher_agreement",
        accept_minimum=0.8,
        reject_below=0.4,
    )

    assert policy.evaluate({"teacher_agreement": 0.9}).decision == SampleDecision.ACCEPTED
    assert policy.evaluate({"teacher_agreement": 0.5}).decision == SampleDecision.UNCERTAIN
    assert policy.evaluate({"teacher_agreement": 0.2}).decision == SampleDecision.REJECTED


def test_reason_catalog_lookup_contains_retry_metadata() -> None:
    record = ReasonCodeCatalog.default().lookup("SYSTEM_FINALIZED_UNREGISTERED")

    assert record.retryable is True
    assert record.namespace == "SYSTEM"
