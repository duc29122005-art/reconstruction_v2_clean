from __future__ import annotations

import os
import stat
from pathlib import Path, PurePosixPath

from classroom_face_pipeline.modular.foundation import canonical_relative_path

from .base import WorkspacePathError


def workspace_relative_path(run_id: str, stage_id: str, version: int) -> str:
    if version < 1:
        raise ValueError("Workspace version must be positive")
    return canonical_relative_path(f"{run_id}/{stage_id}/v{version:03d}.inprogress")


def secure_resolve(root: Path, relative_path: str, *, allow_missing: bool = True) -> Path:
    canonical = canonical_relative_path(relative_path)
    root = root.resolve(strict=False)
    candidate = root.joinpath(*PurePosixPath(canonical).parts)
    _reject_reparse_components(root, candidate)
    resolved = candidate.resolve(strict=not allow_missing)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise WorkspacePathError(f"SYSTEM_WORKSPACE_PATH_INVALID: {relative_path}") from exc
    return candidate


def _reject_reparse_components(root: Path, candidate: Path) -> None:
    try:
        relative = candidate.relative_to(root)
    except ValueError as exc:
        raise WorkspacePathError("SYSTEM_WORKSPACE_PATH_INVALID") from exc
    current = root
    for part in relative.parts:
        current = current / part
        if not current.exists() and not current.is_symlink():
            continue
        if current.is_symlink() or _is_windows_reparse_point(current):
            raise WorkspacePathError(f"SYSTEM_WORKSPACE_PATH_INVALID: reparse point {current}")


def _is_windows_reparse_point(path: Path) -> bool:
    if os.name != "nt":
        return False
    try:
        attributes = os.lstat(path).st_file_attributes
    except (AttributeError, OSError):
        return False
    flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & flag)

