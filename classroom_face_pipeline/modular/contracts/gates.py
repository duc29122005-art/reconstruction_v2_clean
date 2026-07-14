from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Protocol

from classroom_face_pipeline.modular.foundation import GateStatus


@dataclass(frozen=True)
class GateEvaluation:
    gate_status: GateStatus
    reason_codes: tuple[str, ...]
    policy_name: str
    policy_version: str


class GatePolicy(Protocol):
    policy_name: str
    policy_version: str

    def evaluate(self, evidence: Mapping[str, object]) -> GateEvaluation: ...


class ThresholdGatePolicy:
    def __init__(
        self,
        *,
        policy_name: str,
        policy_version: str,
        metric_name: str,
        minimum: float,
    ) -> None:
        self.policy_name = policy_name
        self.policy_version = policy_version
        self.metric_name = metric_name
        self.minimum = minimum

    def evaluate(self, evidence: Mapping[str, object]) -> GateEvaluation:
        value = float(evidence.get(self.metric_name, 0.0))
        if value >= self.minimum:
            return GateEvaluation(GateStatus.APPROVED, (), self.policy_name, self.policy_version)
        return GateEvaluation(
            GateStatus.REVIEW_REQUIRED,
            ("QUALITY_THRESHOLD_NOT_MET",),
            self.policy_name,
            self.policy_version,
        )


class SampleDecision(str, Enum):
    ACCEPTED = "accepted"
    UNCERTAIN = "uncertain"
    REJECTED = "rejected"


@dataclass(frozen=True)
class SampleDecisionResult:
    decision: SampleDecision
    reason_codes: tuple[str, ...]
    policy_name: str
    policy_version: str


class SampleDecisionPolicy:
    def __init__(
        self,
        *,
        policy_name: str,
        policy_version: str,
        metric_name: str,
        accept_minimum: float,
        reject_below: float,
    ) -> None:
        self.policy_name = policy_name
        self.policy_version = policy_version
        self.metric_name = metric_name
        self.accept_minimum = accept_minimum
        self.reject_below = reject_below

    def evaluate(self, evidence: Mapping[str, object]) -> SampleDecisionResult:
        value = float(evidence.get(self.metric_name, 0.0))
        if value >= self.accept_minimum:
            return SampleDecisionResult(SampleDecision.ACCEPTED, (), self.policy_name, self.policy_version)
        if value < self.reject_below:
            return SampleDecisionResult(
                SampleDecision.REJECTED,
                ("QUALITY_SAMPLE_REJECTED",),
                self.policy_name,
                self.policy_version,
            )
        return SampleDecisionResult(
            SampleDecision.UNCERTAIN,
            ("QUALITY_SAMPLE_UNCERTAIN",),
            self.policy_name,
            self.policy_version,
        )

