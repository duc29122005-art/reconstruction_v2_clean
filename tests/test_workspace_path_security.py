import os
import subprocess

import pytest

from classroom_face_pipeline.modular.workspace import WorkspacePathError, secure_resolve


def test_rejects_parent_path_escape(tmp_path) -> None:
    with pytest.raises((ValueError, WorkspacePathError)):
        secure_resolve(tmp_path, "../escape")


def test_rejects_absolute_path(tmp_path) -> None:
    with pytest.raises((ValueError, WorkspacePathError)):
        secure_resolve(tmp_path, str((tmp_path / "absolute").resolve()))


@pytest.mark.filesystem_acceptance
def test_rejects_symlink_escape(tmp_path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    link = root / "link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation is unavailable")
    with pytest.raises(WorkspacePathError):
        secure_resolve(root, "link/secret.txt")


@pytest.mark.windows_acceptance
@pytest.mark.skipif(os.name != "nt", reason="Windows junction semantics")
def test_rejects_windows_junction_escape(tmp_path) -> None:
    outside = tmp_path / "outside_junction"
    outside.mkdir()
    root = tmp_path / "root_junction"
    root.mkdir()
    junction = root / "junction"
    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction), str(outside)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.skip("Junction creation is unavailable")
    with pytest.raises(WorkspacePathError):
        secure_resolve(root, "junction/secret.txt")


def test_internal_paths_are_canonical_posix(tmp_path) -> None:
    resolved = secure_resolve(tmp_path, r"run\stage\v001.inprogress")
    assert resolved.relative_to(tmp_path).as_posix() == "run/stage/v001.inprogress"
