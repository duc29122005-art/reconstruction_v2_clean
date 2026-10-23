from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from classroom_face_pipeline.modular.foundation import file_sha256


_VERSION = re.compile(r"^v([0-9]{3,})$")
ACCEPTED_TERMINAL_MARKERS = ("SUCCESS", "PARTIAL_SUCCESS")


class PackageResolutionError(RuntimeError):
    pass


@dataclass(frozen=True)
class ResolvedPackage:
    stage_id: str
    version: str
    root: Path
    content_hash: str
    terminal_status: str


def next_version(stage_root: Path) -> str:
    versions = [
        int(match.group(1))
        for child in stage_root.iterdir()
        if child.is_dir() and (match := _VERSION.fullmatch(child.name))
    ] if stage_root.is_dir() else []
    return f"v{max(versions, default=0) + 1:03d}"


def resolve_latest_package(
    package_root: Path,
    stage_id: str,
    *,
    allow_review_required: bool = False,
) -> ResolvedPackage:
    stage_root = package_root / stage_id
    candidates = sorted(
        (
            (int(match.group(1)), child)
            for child in stage_root.iterdir()
            if child.is_dir() and (match := _VERSION.fullmatch(child.name))
        ),
        reverse=True,
    ) if stage_root.is_dir() else []
    errors: list[str] = []
    for _, root in candidates:
        try:
            return validate_package(root, stage_id=stage_id, allow_review_required=allow_review_required)
        except PackageResolutionError as exc:
            errors.append(f"{root.name}: {exc}")
    raise PackageResolutionError(
        f"No valid package for {stage_id} under {stage_root}. " + "; ".join(errors)
    )


def validate_package(
    root: Path,
    *,
    stage_id: str | None = None,
    allow_review_required: bool = False,
) -> ResolvedPackage:
    match = _VERSION.fullmatch(root.name)
    if not match:
        raise PackageResolutionError(f"Invalid package version directory: {root}")
    terminal_name = next((name for name in ACCEPTED_TERMINAL_MARKERS if (root / name).is_file()), None)
    if terminal_name is None:
        raise PackageResolutionError("terminal marker is missing")
    terminal = _read_json(root / terminal_name)
    terminal_status = str(terminal.get("terminal_status", terminal_name))
    if terminal_status not in {"SUCCESS", "PARTIAL_SUCCESS"}:
        raise PackageResolutionError(f"unsupported terminal status: {terminal_status}")
    gate = str(terminal.get("gate_status", terminal.get("recommendation", "approved")))
    if gate == "review_required" and not allow_review_required:
        raise PackageResolutionError("package requires review")
    artifact_path = root / "artifact_manifest.json"
    if not artifact_path.is_file():
        raise PackageResolutionError("artifact_manifest.json is missing")
    artifact_manifest = _read_json(artifact_path)
    for artifact in artifact_manifest.get("artifacts", []):
        relative = artifact.get("relative_path")
        expected = artifact.get("checksum")
        if not isinstance(relative, str) or not isinstance(expected, str):
            raise PackageResolutionError("artifact manifest row is invalid")
        path = (root / relative).resolve(strict=False)
        try:
            path.relative_to(root.resolve(strict=False))
        except ValueError as exc:
            raise PackageResolutionError(f"artifact escapes package: {relative}") from exc
        if not path.is_file():
            raise PackageResolutionError(f"artifact is missing: {relative}")
        if file_sha256(path) != expected:
            raise PackageResolutionError(f"artifact checksum mismatch: {relative}")
    manifest = _read_json(root / "package_manifest.json") if (root / "package_manifest.json").is_file() else {}
    actual_stage = str(manifest.get("stage_id", stage_id or root.parent.name))
    if stage_id and actual_stage != stage_id:
        raise PackageResolutionError(f"stage mismatch: expected {stage_id}, got {actual_stage}")
    content = _read_json(root / "content_hash.json") if (root / "content_hash.json").is_file() else {}
    content_hash = str(content.get("content_hash", terminal.get("content_hash", "")))
    if not content_hash.startswith("sha256:"):
        raise PackageResolutionError("content hash is missing")
    return ResolvedPackage(actual_stage, root.name, root, content_hash, terminal_status)


def _read_json(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PackageResolutionError(f"invalid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise PackageResolutionError(f"JSON object expected: {path}")
    return payload
