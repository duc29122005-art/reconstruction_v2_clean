from classroom_face_pipeline.modular.contracts import (
    ContractArtifactDescriptor,
    ContractEnvelope,
    SubjectRef,
    validate_contract_envelope,
)
from classroom_face_pipeline.modular.contracts.coordinate import CoordinateDescriptorRegistry
from classroom_face_pipeline.modular.contracts.ownership import default_ownership_catalog
from classroom_face_pipeline.modular.foundation import PackageRef, canonical_json_bytes, file_sha256


HASH = "sha256:" + "1" * 64


def _producer(stage_id="01_video_index", schema_name="video_index_package"):
    return PackageRef(
        run_id="classroom_001",
        stage_id=stage_id,
        version="v001",
        package_path=f"classroom_001/{stage_id}/v001",
        content_hash=HASH,
        archive_hash="sha256:" + "2" * 64,
        stage_definition_hash="sha256:" + "3" * 64,
        schema_name=schema_name,
        schema_version="1.0.0",
    )


def test_contract_round_trip_is_deterministic(tmp_path) -> None:
    artifact_path = tmp_path / "outputs" / "video_index.json"
    artifact_path.parent.mkdir()
    artifact_path.write_text("{}", encoding="utf-8")
    envelope = ContractEnvelope(
        schema_name="video_index_package",
        schema_version="1.0.0",
        producer=_producer(),
        inputs=(),
        subject=SubjectRef("video", "video_0001"),
        artifacts=(
            ContractArtifactDescriptor(
                relative_path="outputs/video_index.json",
                media_type="application/json",
                semantic_role="video_index_manifest",
                checksum=file_sha256(artifact_path),
                size_bytes=artifact_path.stat().st_size,
            ),
        ),
        metrics={"frames": 10},
        provenance={"decoder": "fixture"},
    )

    assert canonical_json_bytes(envelope) == canonical_json_bytes(envelope)
    validate_contract_envelope(
        envelope,
        package_root=tmp_path,
        ownership_catalog=default_ownership_catalog(),
        coordinate_registry=CoordinateDescriptorRegistry.with_defaults(),
    )


def test_stage_01_can_use_video_subject() -> None:
    subject = SubjectRef("video", "video_0001")

    assert subject.subject_type == "video"

