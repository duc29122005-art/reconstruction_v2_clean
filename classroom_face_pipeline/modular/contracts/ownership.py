from __future__ import annotations

from dataclasses import dataclass

from .errors import OwnershipPolicyError


@dataclass(frozen=True)
class StageOwnershipPolicy:
    stage_id: str
    allowed_roles: frozenset[str]
    forbidden_roles: frozenset[str]

    def validate_roles(self, roles: tuple[str, ...]) -> None:
        forbidden = sorted(set(roles) & self.forbidden_roles)
        if forbidden:
            raise OwnershipPolicyError(
                f"CONTRACT_FORBIDDEN_ARTIFACT_ROLE: {self.stage_id}: {', '.join(forbidden)}"
            )
        unknown = sorted(role for role in roles if role not in self.allowed_roles and role not in self.forbidden_roles)
        if unknown:
            raise OwnershipPolicyError(
                f"CONTRACT_UNKNOWN_ARTIFACT_ROLE: {self.stage_id}: {', '.join(unknown)}"
            )


class OwnershipCatalog:
    def __init__(self, policies: tuple[StageOwnershipPolicy, ...]) -> None:
        self._policies = {policy.stage_id: policy for policy in policies}

    def policy_for(self, stage_id: str) -> StageOwnershipPolicy:
        try:
            return self._policies[stage_id]
        except KeyError as exc:
            raise OwnershipPolicyError(f"No ownership policy for stage: {stage_id}") from exc

    def validate(self, stage_id: str, roles: tuple[str, ...]) -> None:
        self.policy_for(stage_id).validate_roles(roles)

    @property
    def semantic_roles(self) -> frozenset[str]:
        values: set[str] = set()
        for policy in self._policies.values():
            values.update(policy.allowed_roles)
            values.update(policy.forbidden_roles)
        return frozenset(values)


def default_ownership_catalog() -> OwnershipCatalog:
    return OwnershipCatalog(
        (
            StageOwnershipPolicy(
                stage_id="08_canonical_shape",
                allowed_roles=frozenset(
                    {
                        "canonical_shape_coefficients",
                        "canonical_base_mesh",
                        "shape_only_mesh",
                        "geometry_uncertainty",
                        "geometry_prior",
                        "frame_aggregation_weights",
                        "cross_branch_agreement",
                        "shape_model_provenance",
                    }
                ),
                forbidden_roles=frozenset(
                    {
                        "neutral_expression",
                        "neutral_jaw",
                        "neutral_rig",
                        "approved_neutral_rig",
                        "emotion_preset",
                        "temporal_expression",
                        "rendered_face",
                    }
                ),
            ),
            StageOwnershipPolicy(
                stage_id="09_temporal_fitting",
                allowed_roles=frozenset(
                    {
                        "temporal_expression_parameters",
                        "temporal_jaw_pose",
                        "temporal_head_pose",
                        "temporal_camera_parameters",
                        "temporal_fit_confidence",
                        "temporal_fit_failure_mask",
                        "temporal_reprojection_error",
                        "temporal_fit_validation_overlay",
                        "temporal_fit_metrics",
                        "temporal_fit_policy",
                        "effective_evidence_source_manifest",
                    }
                ),
                forbidden_roles=frozenset(
                    {
                        "canonical_shape_coefficients",
                        "canonical_shape_estimate",
                        "refined_shape",
                        "updated_shape",
                        "fitted_shape",
                        "neutral_expression",
                        "neutral_jaw",
                        "neutral_rig",
                        "emotion_preset",
                        "rendered_face",
                        "dataset_sample",
                    }
                ),
            ),
            StageOwnershipPolicy(
                stage_id="10_expression_refinement",
                allowed_roles=frozenset(
                    {
                        "refinement_delta",
                        "effective_refined_expression",
                        "regional_confidence",
                        "rollback_mask",
                        "rollback_evidence",
                        "refinement_metrics",
                        "effective_evidence_source_manifest",
                    }
                ),
                forbidden_roles=frozenset(
                    {
                        "canonical_shape_coefficients",
                        "canonical_shape_estimate",
                        "refined_shape",
                        "updated_shape",
                        "fitted_shape",
                        "neutral_expression",
                        "neutral_jaw",
                        "neutral_rig",
                        "emotion_preset",
                        "rendered_face",
                        "dataset_sample",
                    }
                ),
            ),
            StageOwnershipPolicy(
                stage_id="11_neutral_rig",
                allowed_roles=frozenset(
                    {
                        "neutral_expression",
                        "neutral_jaw_pose",
                        "neutral_candidate_manifest",
                        "neutral_validation_metrics",
                        "regional_uncertainty",
                        "neutral_preview_mesh",
                        "neutral_rig_descriptor",
                        "fallback_provenance",
                        "restriction_manifest",
                    }
                ),
                forbidden_roles=frozenset(
                    {
                        "canonical_shape_coefficients",
                        "canonical_shape_estimate",
                        "shape_estimate",
                        "temporal_fitting_sequence",
                        "emotion_delta",
                        "emotion_preset",
                        "rendered_face",
                        "dataset_sample",
                    }
                ),
            ),
            StageOwnershipPolicy(
                stage_id="12_emotion_presets",
                allowed_roles=frozenset(
                    {
                        "neutral_zero_delta_preset",
                        "happy_expression_delta",
                        "happy_jaw_delta",
                        "sad_expression_delta",
                        "sad_jaw_delta",
                        "au_composition",
                        "intensity_ranges",
                        "per_preset_validation",
                        "region_restrictions",
                        "emotion_preset_descriptor",
                        "emotion_preset_policy",
                    }
                ),
                forbidden_roles=frozenset(
                    {
                        "canonical_shape_coefficients",
                        "canonical_shape_estimate",
                        "neutral_expression",
                        "neutral_jaw_pose",
                        "neutral_rig",
                        "temporal_expression_sequence",
                        "expression_refinement",
                        "rendered_face",
                        "context_composite",
                        "dataset_sample",
                        "classifier_label",
                    }
                ),
            ),
            StageOwnershipPolicy(
                stage_id="13_rendering",
                allowed_roles=frozenset(
                    {
                        "clean_render_rgb",
                        "clean_render_alpha",
                        "clean_render_depth",
                        "clean_render_normal",
                        "projected_landmarks",
                        "render_visibility",
                        "self_occlusion_mask",
                        "render_pose_manifest",
                        "render_metrics",
                    }
                ),
                forbidden_roles=frozenset(
                    {
                        "context_composite",
                        "camera_degraded_sample",
                        "dataset_sample",
                        "classifier_label",
                        "neutral_rig",
                        "emotion_preset",
                        "canonical_shape_coefficients",
                        "canonical_shape_estimate",
                    }
                ),
            ),
            StageOwnershipPolicy(
                stage_id="14_compositing",
                allowed_roles=frozenset(
                    {
                        "context_composite_rgb",
                        "context_composite_alpha",
                        "composite_mask",
                        "context_source_manifest",
                        "nearest_pose_candidate_manifest",
                        "context_warp_parameters",
                        "blend_boundary_metrics",
                        "color_match_metrics",
                        "context_fallback_manifest",
                        "context_composite_metrics",
                    }
                ),
                forbidden_roles=frozenset(
                    {
                        "clean_render_rgb",
                        "camera_degraded_sample",
                        "dataset_sample",
                        "canonical_shape",
                        "neutral_rig",
                        "emotion_preset",
                        "classifier_label",
                    }
                ),
            ),
            StageOwnershipPolicy(
                stage_id="15_domain_degradation",
                allowed_roles=frozenset(
                    {
                        "camera_degraded_rgb",
                        "degradation_variant_manifest",
                        "camera_profile_manifest",
                        "degradation_operation_graph",
                        "degradation_parameters",
                        "degradation_metrics",
                    }
                ),
                forbidden_roles=frozenset(
                    {
                        "context_composite_rgb",
                        "clean_render_rgb",
                        "dataset_sample",
                        "sample_quality_decision",
                        "classifier_label",
                        "canonical_shape",
                        "neutral_rig",
                        "emotion_preset",
                    }
                ),
            ),
            StageOwnershipPolicy(
                stage_id="16_quality_gate",
                allowed_roles=frozenset(
                    {
                        "sample_quality_decision",
                        "sample_quality_evidence",
                        "render_quality_evidence",
                        "pose_quality_evidence",
                        "emotion_quality_evidence",
                        "composite_quality_evidence",
                        "domain_quality_evidence",
                        "lineage_quality_evidence",
                        "teacher_model_evidence",
                        "quality_decision_policy",
                        "quality_decision_metrics",
                    }
                ),
                forbidden_roles=frozenset(
                    {
                        "camera_degraded_rgb",
                        "context_composite_rgb",
                        "clean_render_rgb",
                        "dataset_sample",
                        "dataset_split",
                        "classifier_label",
                        "canonical_shape",
                        "neutral_rig",
                        "emotion_preset",
                    }
                ),
            ),
            StageOwnershipPolicy(
                stage_id="17_dataset",
                allowed_roles=frozenset(
                    {
                        "dataset_row_manifest",
                        "dataset_split_manifest",
                        "dataset_lineage_manifest",
                        "dataset_summary_metrics",
                        "quarantine_manifest",
                        "map_snapshot_manifest",
                    }
                ),
                forbidden_roles=frozenset(
                    {
                        "camera_degraded_rgb",
                        "context_composite_rgb",
                        "clean_render_rgb",
                        "sample_quality_decision",
                        "classifier_model",
                        "evaluation_report",
                        "canonical_shape",
                        "neutral_rig",
                        "emotion_preset",
                    }
                ),
            ),
        )
    )
