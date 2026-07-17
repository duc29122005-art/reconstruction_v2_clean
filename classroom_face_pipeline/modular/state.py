from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import yaml

from ..io_utils import ensure_dir, write_json


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_state(run_dir: str | Path, run_id: str) -> Dict[str, Any]:
    path = Path(run_dir) / "state.yaml"
    if not path.exists():
        return {
            "run_id": run_id,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "stages": {},
        }
    with path.open("r", encoding="utf-8") as f:
        state = yaml.safe_load(f) or {}
    state.setdefault("run_id", run_id)
    state.setdefault("created_at", utc_now())
    state.setdefault("stages", {})
    return state


def save_state(run_dir: str | Path, state: Dict[str, Any]) -> None:
    state["updated_at"] = utc_now()
    path = Path(run_dir) / "state.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        yaml.safe_dump(state, f, sort_keys=False, allow_unicode=False)
    tmp.replace(path)


def mark_stage_started(
    run_dir: str | Path,
    run_id: str,
    stage: str,
    version: str,
    stage_path: Path,
) -> Dict[str, Any]:
    state = load_state(run_dir, run_id)
    stage_state = state["stages"].setdefault(stage, {"versions": {}})
    stage_state["latest_version"] = version
    stage_state["latest_status"] = "running"
    stage_state["versions"][version] = {
        "status": "running",
        "path": str(stage_path),
        "started_at": utc_now(),
    }
    save_state(run_dir, state)
    return state


def mark_stage_finished(
    run_dir: str | Path,
    run_id: str,
    stage: str,
    version: str,
    *,
    status: str,
    metrics_path: str = "",
    report_path: str = "",
    message: str = "",
) -> Dict[str, Any]:
    state = load_state(run_dir, run_id)
    stage_state = state["stages"].setdefault(stage, {"versions": {}})
    version_state = stage_state["versions"].setdefault(version, {})
    version_state.update(
        {
            "status": status,
            "finished_at": utc_now(),
            "metrics_path": metrics_path,
            "report_path": report_path,
        }
    )
    if message:
        version_state["message"] = message
    stage_state["latest_version"] = version
    stage_state["latest_status"] = status
    save_state(run_dir, state)
    return state


def approve_stage(
    run_dir: str | Path,
    run_id: str,
    stage: str,
    version: str,
    note: str = "",
    reviewer: str = "manual",
) -> Dict[str, Any]:
    run_path = Path(run_dir)
    state = load_state(run_path, run_id)
    stage_state = _require_stage_version(state, stage, version)
    version_state = stage_state["versions"][version]
    if version_state.get("status") not in {"pending_approval", "approved"}:
        raise RuntimeError(f"Cannot approve {stage}/{version}; current status is {version_state.get('status')}.")

    version_state["status"] = "approved"
    version_state["approved_at"] = utc_now()
    version_state["approved_by"] = reviewer
    version_state["approval_note"] = note
    stage_state["latest_status"] = "approved"
    stage_state["approved_version"] = version
    save_state(run_path, state)

    approval_dir = ensure_dir(run_path / "approvals")
    write_json(
        approval_dir / f"{stage}_{version}_approved.json",
        {
            "run_id": run_id,
            "stage": stage,
            "version": version,
            "status": "approved",
            "reviewer": reviewer,
            "note": note,
            "approved_at": version_state["approved_at"],
        },
    )
    stage_path = Path(version_state.get("path", ""))
    if stage_path.exists():
        (stage_path / "APPROVED").write_text(note or "approved\n", encoding="utf-8")
    return state


def reject_stage(
    run_dir: str | Path,
    run_id: str,
    stage: str,
    version: str,
    note: str = "",
    reviewer: str = "manual",
) -> Dict[str, Any]:
    run_path = Path(run_dir)
    state = load_state(run_path, run_id)
    stage_state = _require_stage_version(state, stage, version)
    version_state = stage_state["versions"][version]
    if version_state.get("status") not in {"pending_approval", "approved", "rejected"}:
        raise RuntimeError(f"Cannot reject {stage}/{version}; current status is {version_state.get('status')}.")

    version_state["status"] = "rejected"
    version_state["rejected_at"] = utc_now()
    version_state["rejected_by"] = reviewer
    version_state["rejection_note"] = note
    stage_state["latest_status"] = "rejected"
    if stage_state.get("approved_version") == version:
        stage_state.pop("approved_version", None)
    save_state(run_path, state)

    approval_dir = ensure_dir(run_path / "approvals")
    write_json(
        approval_dir / f"{stage}_{version}_rejected.json",
        {
            "run_id": run_id,
            "stage": stage,
            "version": version,
            "status": "rejected",
            "reviewer": reviewer,
            "note": note,
            "rejected_at": version_state["rejected_at"],
        },
    )
    stage_path = Path(version_state.get("path", ""))
    if stage_path.exists():
        (stage_path / "REJECTED").write_text(note or "rejected\n", encoding="utf-8")
    return state


def approved_dependency_versions(state: Dict[str, Any], dependencies: tuple[str, ...]) -> Dict[str, str]:
    versions: Dict[str, str] = {}
    for dep in dependencies:
        stage_state = state.get("stages", {}).get(dep, {})
        approved_version = stage_state.get("approved_version")
        if not approved_version:
            raise RuntimeError(
                f"Dependency '{dep}' is not approved. Run inspect_stage, then approve_stage before continuing."
            )
        versions[dep] = str(approved_version)
    return versions


def latest_stage_version(state: Dict[str, Any], stage: str) -> str | None:
    stage_state = state.get("stages", {}).get(stage, {})
    latest = stage_state.get("latest_version")
    return str(latest) if latest else None


def _require_stage_version(state: Dict[str, Any], stage: str, version: str) -> Dict[str, Any]:
    stage_state = state.get("stages", {}).get(stage)
    if not stage_state or version not in stage_state.get("versions", {}):
        raise RuntimeError(f"Unknown stage version: {stage}/{version}")
    return stage_state
