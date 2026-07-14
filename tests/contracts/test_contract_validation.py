import pytest

from classroom_face_pipeline.modular.contracts import (
    ContractArtifactDescriptor,
    ContractEnvelope,
    CoordinateDescriptorRegistry,
    SubjectRef,
    default_ownership_catalog,
    validate_contract_envelope,
)
from classroom_face_pipeline.modular.contracts.errors import OwnershipPolicyError
from classroom_face_pipeline.modular.foundation import PackageRef, file_sha256


def test_stage_08_forbidden_neutral_role_is_rejected(tmp_path) -> None:
    artifact = tmp_path / "outputs" / "neutral.npy"
    artifact.parent.mkdir()
    artifact.write_bytes(b"neutral")
    envelope = ContractEnvelope(
        schema_name="canonical_shape_package",
        schema_version="1.0.0",
        producer=PackageRef(
            run_id="run",
            stage_id="08_canonical_shape",
            version="v001",
            package_path="run/08_canonical_shape/v001",
            content_hash="sha256:" + "1" * 64,
            archive_hash="sha256:" + "2" * 64,
            stage_definition_hash="sha256:" + "3" * 64,
            schema_name="canonical_shape_package",
            schema_version="1.0.0",
        ),
        inputs=(),
        subject=SubjectRef("tracklet", "track_0007"),
        artifacts=(
            ContractArtifactDescriptor(
                relative_path="outputs/neutral.npy",
                media_type="application/x-npy",
                semantic_role="neutral_expression",
                checksum=file_sha256(artifact),
                size_bytes=artifact.stat().st_size,
            ),
        ),
    )

    with pytest.raises(OwnershipPolicyError, match="FORBIDDEN"):
        validate_contract_envelope(
            envelope,
            package_root=tmp_path,
            ownership_catalog=default_ownership_catalog(),
            coordinate_registry=CoordinateDescriptorRegistry.with_defaults(),
        )

