import json

import pytest

from classroom_face_pipeline.modular.packages import (
    PostFinalizationMutationError,
    calculate_archive_hash,
    verify_archive_hash,
)

from package_test_helpers import finalize_case, prepared_finalization


def test_archive_hash_includes_terminal_marker(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    result = finalize_case(case)
    before = calculate_archive_hash(result.final_path)
    marker = result.final_path / "SUCCESS"
    marker.write_text(marker.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert calculate_archive_hash(result.final_path) != before


def test_archive_hash_detects_post_finalize_mutation(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    result = finalize_case(case)
    output = result.final_path / result.artifact_manifest.artifacts[0].relative_path
    output.write_bytes(b"mutated")
    assert calculate_archive_hash(result.final_path) != result.package_ref.archive_hash
    with pytest.raises(PostFinalizationMutationError):
        verify_archive_hash(result.final_path, result.package_ref.archive_hash)


def test_archive_hash_is_not_written_inside_package(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    result = finalize_case(case)
    assert not (result.final_path / "archive_hash.json").exists()
    for path in result.final_path.rglob("*"):
        if path.is_file() and path.name != "SUCCESS":
            assert result.package_ref.archive_hash not in path.read_text(
                encoding="utf-8", errors="ignore"
            )
