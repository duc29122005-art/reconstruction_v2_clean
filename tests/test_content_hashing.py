from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import (
    ArtifactDescriptor,
    SemanticManifest,
    build_artifact_manifest,
    calculate_content_hash,
)


def _root(tmp_path, name, payload=b"result"):
    root = tmp_path / name
    output = root / "outputs" / "result.bin"
    output.parent.mkdir(parents=True)
    output.write_bytes(payload)
    (root / "logs").mkdir()
    (root / "logs" / "runtime.log").write_text("volatile", encoding="utf-8")
    (root / "checkpoints").mkdir()
    (root / "checkpoints" / "state").write_text("checkpoint", encoding="utf-8")
    descriptor = ArtifactDescriptor(
        "outputs/result.bin",
        "scientific_output",
        "application/octet-stream",
        file_sha256(output),
        output.stat().st_size,
    )
    return root, build_artifact_manifest(root, (descriptor,))


def _hash(root, manifest, input_hash="sha256:" + "a" * 64):
    return calculate_content_hash(
        package_root=root,
        artifact_manifest=manifest,
        semantic_manifest=SemanticManifest(
            stage_definition_hash="sha256:" + "d" * 64,
            resolved_inputs=({"package_hash": input_hash},),
        ),
    )


def test_content_hash_is_stable_across_directory_order(tmp_path) -> None:
    first_root, first_manifest = _root(tmp_path, "first")
    second_root, second_manifest = _root(tmp_path, "second")
    assert _hash(first_root, first_manifest) == _hash(second_root, second_manifest)


def test_content_hash_ignores_volatile_logs(tmp_path) -> None:
    root, manifest = _root(tmp_path, "root")
    before = _hash(root, manifest)
    (root / "logs" / "runtime.log").write_text("changed", encoding="utf-8")
    assert _hash(root, manifest) == before


def test_content_hash_ignores_checkpoints(tmp_path) -> None:
    root, manifest = _root(tmp_path, "root")
    before = _hash(root, manifest)
    (root / "checkpoints" / "state").write_text("changed", encoding="utf-8")
    assert _hash(root, manifest) == before


def test_content_hash_changes_when_scientific_output_changes(tmp_path) -> None:
    first_root, first_manifest = _root(tmp_path, "first", b"one")
    second_root, second_manifest = _root(tmp_path, "second", b"two")
    assert _hash(first_root, first_manifest) != _hash(second_root, second_manifest)


def test_content_hash_changes_when_input_package_ref_changes(tmp_path) -> None:
    root, manifest = _root(tmp_path, "root")
    assert _hash(root, manifest, "sha256:" + "a" * 64) != _hash(
        root, manifest, "sha256:" + "b" * 64
    )


def test_windows_and_posix_separator_normalize_identically(tmp_path) -> None:
    root, _ = _root(tmp_path, "root")
    output = root / "outputs" / "result.bin"
    common = dict(
        semantic_role="scientific_output",
        media_type="application/octet-stream",
        checksum=file_sha256(output),
        size_bytes=output.stat().st_size,
    )
    windows = build_artifact_manifest(
        root, (ArtifactDescriptor(relative_path=r"outputs\result.bin", **common),)
    )
    posix = build_artifact_manifest(
        root, (ArtifactDescriptor(relative_path="outputs/result.bin", **common),)
    )
    assert _hash(root, windows) == _hash(root, posix)

