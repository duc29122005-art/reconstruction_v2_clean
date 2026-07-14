import pytest

from classroom_face_pipeline.modular.contracts import (
    ContractArtifactDescriptor,
    CoordinateDescriptorRegistry,
    CoordinateSystemRef,
    TensorDescriptor,
    validate_artifact_descriptor,
)
from classroom_face_pipeline.modular.contracts.errors import ContractValidationError
from classroom_face_pipeline.modular.foundation import file_sha256


def test_tensor_axis_semantics_match_rank() -> None:
    with pytest.raises(ValueError, match="rank"):
        TensorDescriptor(shape=(420, 68, 2), dtype="float32", axis_semantics=("frame",))


def test_artifact_checksum_is_required(tmp_path) -> None:
    artifact = tmp_path / "outputs" / "x.bin"
    artifact.parent.mkdir()
    artifact.write_bytes(b"x")
    descriptor = ContractArtifactDescriptor(
        relative_path="outputs/x.bin",
        media_type="application/octet-stream",
        semantic_role="video_index_manifest",
        checksum="",
        size_bytes=1,
    )

    with pytest.raises(ContractValidationError, match="CHECKSUM"):
        validate_artifact_descriptor(
            descriptor,
            package_root=tmp_path,
            semantic_role_catalog=frozenset({"video_index_manifest"}),
            coordinate_registry=CoordinateDescriptorRegistry.with_defaults(),
        )


def test_artifact_path_must_be_canonical() -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        ContractArtifactDescriptor(
            relative_path="../escape.bin",
            media_type="application/octet-stream",
            semantic_role="video_index_manifest",
            checksum="sha256:" + "1" * 64,
            size_bytes=1,
        )


def test_unknown_semantic_role_is_rejected(tmp_path) -> None:
    artifact = tmp_path / "outputs" / "x.bin"
    artifact.parent.mkdir()
    artifact.write_bytes(b"x")
    descriptor = ContractArtifactDescriptor(
        relative_path="outputs/x.bin",
        media_type="application/octet-stream",
        semantic_role="not_in_catalog",
        checksum=file_sha256(artifact),
        size_bytes=1,
    )

    with pytest.raises(ContractValidationError, match="UNKNOWN"):
        validate_artifact_descriptor(
            descriptor,
            package_root=tmp_path,
            semantic_role_catalog=frozenset({"video_index_manifest"}),
            coordinate_registry=CoordinateDescriptorRegistry.with_defaults(),
        )


def test_coordinate_descriptor_reference_is_validated(tmp_path) -> None:
    artifact = tmp_path / "outputs" / "landmarks.npy"
    artifact.parent.mkdir()
    artifact.write_bytes(b"fake-npy")
    descriptor = ContractArtifactDescriptor(
        relative_path="outputs/landmarks.npy",
        media_type="application/x-npy",
        semantic_role="original_face_landmarks",
        checksum=file_sha256(artifact),
        size_bytes=artifact.stat().st_size,
        tensor=TensorDescriptor(
            shape=(420, 68, 2),
            dtype="float32",
            axis_semantics=("frame", "landmark", "xy"),
        ),
        coordinate_system=CoordinateSystemRef(
            descriptor_name="missing_descriptor",
            descriptor_version="1.0.0",
        ),
    )

    with pytest.raises(Exception, match="Unknown coordinate"):
        validate_artifact_descriptor(
            descriptor,
            package_root=tmp_path,
            semantic_role_catalog=frozenset({"original_face_landmarks"}),
            coordinate_registry=CoordinateDescriptorRegistry.with_defaults(),
        )

