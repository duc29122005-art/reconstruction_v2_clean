from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.runtime import DeviceContext


@dataclass(frozen=True)
class SampleQualityDecision:
    dataset_sample_candidate_key: str
    semantic_base_key: str
    variant_key: str
    identity_key: str
    emotion: str
    view: str
    source_degraded_image_ref: str
    decision: str
    decision_score: float
    quality: dict[str, float]
    reason_codes: tuple[str, ...]


@dataclass(frozen=True)
class SampleQualityResult:
    decisions: tuple[SampleQualityDecision, ...]
    teacher_evidence: tuple[dict[str, object], ...]
    adapter_manifest_hash: str


class SampleQualityAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    adapter_manifest_hash: str

    def evaluate(
        self,
        *,
        variant_records: object,
        policy: object,
        device_context: DeviceContext,
    ) -> SampleQualityResult: ...


class DeterministicSampleQualityAdapter:
    adapter_name = "deterministic_sample_quality_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        pose_quality: float = 0.9,
        emotion_clarity: float = 0.9,
        fail: bool = False,
    ) -> None:
        self.pose_quality = pose_quality
        self.emotion_clarity = emotion_clarity
        self.fail = fail
        self.adapter_manifest_hash = canonical_hash(
            {
                "adapter": self.adapter_name,
                "version": self.adapter_version,
                "pose_quality": pose_quality,
                "emotion_clarity": emotion_clarity,
            }
        )

    def evaluate(
        self,
        *,
        variant_records: object,
        policy: object,
        device_context: DeviceContext,
    ) -> SampleQualityResult:
        if self.fail:
            raise RuntimeError("MODEL_SAMPLE_QUALITY_TEACHER_FAILED")
        decisions: list[SampleQualityDecision] = []
        teacher_rows: list[dict[str, object]] = []
        for index, record in enumerate(variant_records):  # type: ignore[assignment]
            composite_quality = 0.7 if str(record.get("context_mode")) == "face_only_fallback" else 0.9
            domain_quality = float(record.get("degradation_quality_score", 0.0))
            quality = {
                "render_quality_score": float(record.get("render_quality_score", 0.9)),
                "pose_quality_score": float(self.pose_quality),
                "emotion_clarity_score": float(self.emotion_clarity),
                "composite_quality_score": composite_quality,
                "domain_quality_score": domain_quality,
                "lineage_quality_score": 1.0 if record.get("lineage_valid", True) else 0.0,
            }
            score = min(quality.values())
            decision, reasons = _decision(score, quality, policy)
            key = f"candidate_{record['semantic_base_key']}_v{int(record['variant_index']):03d}"
            decisions.append(
                SampleQualityDecision(
                    dataset_sample_candidate_key=key,
                    semantic_base_key=str(record["semantic_base_key"]),
                    variant_key=str(record["variant_key"]),
                    identity_key=str(record.get("identity_key", "identity_0001")),
                    emotion=str(record["emotion"]),
                    view=str(record["view"]),
                    source_degraded_image_ref=str(record["degraded_ref"]),
                    decision=decision,
                    decision_score=score,
                    quality=quality,
                    reason_codes=reasons,
                )
            )
            teacher_rows.append(
                {
                    "teacher_name": self.adapter_name,
                    "teacher_version": self.adapter_version,
                    "model_hash": self.adapter_manifest_hash,
                    "input_image_hash": record["degraded_hash"],
                    "variant_key": record["variant_key"],
                    "raw_score": score,
                    "calibration_version": policy.policy_version,
                    "threshold_version": policy.policy_hash,
                    "teacher_status": "available",
                }
            )
        return SampleQualityResult(tuple(decisions), tuple(teacher_rows), self.adapter_manifest_hash)


def _decision(score: float, quality: dict[str, float], policy: object) -> tuple[str, tuple[str, ...]]:
    if score < float(policy.minimum_overall_score):
        return "rejected", ("QUALITY_SAMPLE_REJECTED", _weakest_reason(quality))
    if score < float(policy.minimum_overall_score) + float(policy.uncertain_score_margin):
        return "uncertain", ("QUALITY_SAMPLE_UNCERTAIN", _weakest_reason(quality))
    return "accepted", ("QUALITY_SAMPLE_ACCEPTED",)


def _weakest_reason(quality: dict[str, float]) -> str:
    key = min(quality, key=lambda item: quality[item])
    return {
        "pose_quality_score": "QUALITY_POSE_SUPPORT_INSUFFICIENT",
        "emotion_clarity_score": "QUALITY_EMOTION_CLARITY_LOW",
        "composite_quality_score": "QUALITY_COMPOSITE_FALLBACK_USED",
        "domain_quality_score": "QUALITY_DOMAIN_DEGRADATION_TOO_STRONG",
        "lineage_quality_score": "QUALITY_LINEAGE_INVALID",
    }.get(key, "QUALITY_SAMPLE_SCORE_LOW")
