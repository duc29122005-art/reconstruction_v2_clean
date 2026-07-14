import pytest

from classroom_face_pipeline.modular.packages import AtomicPackageFinalizer, FinalizationHooks

from package_test_helpers import finalize_case, prepared_finalization


@pytest.mark.parametrize(
    "boundary",
    [
        "after_artifact_manifest",
        "after_content_hash",
        "before_rename",
        "after_rename",
        "after_terminal_marker",
        "before_registration",
    ],
)
def test_finalization_crash_boundaries(tmp_path, boundary) -> None:
    case = prepared_finalization(tmp_path)

    def crash(current, _path):
        if current == boundary:
            raise RuntimeError(f"crash:{boundary}")

    with pytest.raises(RuntimeError, match=f"crash:{boundary}"):
        finalize_case(case, hooks=FinalizationHooks(crash))
    inprogress = case["allocated"].workspace.root_path
    final = case["package_store"] / case["run"].run_id / case["definition"].stage_id / "v001"
    if boundary in {"after_artifact_manifest", "after_content_hash", "before_rename"}:
        assert inprogress.exists()
        assert not final.exists()
    elif boundary == "after_rename":
        assert final.exists()
        assert not AtomicPackageFinalizer.is_visible_package(final)
    else:
        assert AtomicPackageFinalizer.is_visible_package(final)

