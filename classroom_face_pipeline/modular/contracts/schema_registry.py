from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .compatibility import Version, check_version_range
from .errors import ContractSchemaError


Validator = Callable[[Any], None]


class SchemaRegistry:
    def __init__(self) -> None:
        self._validators: dict[tuple[str, str], Validator] = {}

    def register_schema(self, schema_name: str, schema_version: str, validator: Validator) -> None:
        Version.parse(schema_version)
        self._validators[(schema_name, schema_version)] = validator

    def validate(self, schema_name: str, schema_version: str, payload: Any) -> None:
        try:
            validator = self._validators[(schema_name, schema_version)]
        except KeyError as exc:
            raise ContractSchemaError("CONTRACT_SCHEMA_NOT_REGISTERED") from exc
        validator(payload)

    def check_compatibility(
        self,
        schema_name: str,
        produced_version: str,
        accepted_range: str,
    ) -> None:
        registered_versions = [
            version for (name, version) in self._validators if name == schema_name
        ]
        if produced_version not in registered_versions:
            raise ContractSchemaError("CONTRACT_SCHEMA_NOT_REGISTERED")
        check_version_range(produced_version, accepted_range)

    @classmethod
    def with_stage_skeletons(cls) -> "SchemaRegistry":
        registry = cls()
        for schema_name in STAGE_PACKAGE_SCHEMAS:
            registry.register_schema(schema_name, "1.0.0", _require_mapping_schema_identity)
        return registry


STAGE_PACKAGE_SCHEMAS = (
    "video_index_package",
    "detection_package",
    "tracking_package",
    "crop_context_package",
    "quality_selection_package",
    "original_evidence_package",
    "enhanced_evidence_package",
    "canonical_shape_package",
    "temporal_fitting_package",
    "expression_refinement_package",
    "neutral_rig_package",
    "emotion_preset_package",
    "controlled_render_package",
    "context_composite_package",
    "domain_degradation_package",
    "sample_quality_package",
    "synthetic_dataset_package",
    "emotion_classifier_package",
    "evaluation_package",
    "continual_candidate_package",
)


def _require_mapping_schema_identity(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise ContractSchemaError("CONTRACT_SCHEMA_PAYLOAD_INVALID")
    if "schema_name" not in payload or "schema_version" not in payload:
        raise ContractSchemaError("CONTRACT_SCHEMA_PAYLOAD_INVALID")

