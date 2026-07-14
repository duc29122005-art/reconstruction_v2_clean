import pytest

from classroom_face_pipeline.modular.contracts import (
    CoordinateDescriptorRegistry,
    TransformChainDescriptor,
    default_ownership_catalog,
    validate_transform_chain,
)
from classroom_face_pipeline.modular.contracts.errors import CoordinatePolicyError, OwnershipPolicyError


def test_stage_11_cannot_publish_shape_coefficients() -> None:
    with pytest.raises(OwnershipPolicyError, match="FORBIDDEN"):
        default_ownership_catalog().validate(
            "11_neutral_rig",
            ("canonical_shape_coefficients",),
        )


def test_pose_descriptor_locks_camera_convention() -> None:
    descriptor = CoordinateDescriptorRegistry.with_defaults().require(
        "face_pose_camera_v1",
        "1.0.0",
    )

    assert descriptor.properties["rotation_order"] == "YXZ"
    assert descriptor.properties["camera_forward_axis"] == "-Z"


def test_transform_chain_inverse_consistency() -> None:
    registry = CoordinateDescriptorRegistry.with_defaults()
    chain = TransformChainDescriptor(
        "frame_to_face",
        "video_pixel_v1",
        "face_crop_pixel_v1",
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )
    inverse = TransformChainDescriptor(
        "face_to_frame",
        "face_crop_pixel_v1",
        "video_pixel_v1",
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )

    validate_transform_chain(chain, registry=registry, inverse=inverse)


def test_transform_chain_bad_inverse_fails() -> None:
    registry = CoordinateDescriptorRegistry.with_defaults()
    chain = TransformChainDescriptor(
        "frame_to_face",
        "video_pixel_v1",
        "face_crop_pixel_v1",
        ((2.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )
    inverse = TransformChainDescriptor(
        "face_to_frame",
        "face_crop_pixel_v1",
        "video_pixel_v1",
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )

    with pytest.raises(CoordinatePolicyError, match="inverse"):
        validate_transform_chain(chain, registry=registry, inverse=inverse)

