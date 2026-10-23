from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from classroom_face_pipeline.modular.package_resolution import (
    PackageResolutionError,
    ResolvedPackage,
    next_version,
    resolve_latest_package,
)
from scripts.run_real_video_stage01_13_dataset import _assemble_stage13_dataset


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DECA_REPO = REPO_ROOT / "external" / "repos" / "deca"
PRODUCTION_VIDEO_LIMIT_SECONDS = 60.0
PRODUCTION_SAMPLE_ONE_PER_N_FRAMES = 30
PRODUCTION_SAMPLING_TIMELINE_FPS = 30.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Canonical offline real-video Stage 01-13 pipeline.")
    parser.add_argument("--input-video", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--deca-repo", type=Path, default=DEFAULT_DECA_REPO)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--assemble-stage13-dataset", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    video = args.input_video.resolve()
    output_root = args.output_root.resolve()
    run_id = args.run_id or video.stem
    package_root = output_root / "packages" / run_id
    _preflight(video=video, deca_repo=args.deca_repo.resolve(), device=args.device)
    output_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "threads;1")

    stage09 = _resolve_optional(package_root, "09_temporal_fitting")
    if stage09 is None:
        partial_run_exists = package_root.exists() and any(package_root.iterdir())
        if partial_run_exists:
            print(
                "Partial run detected; automatically resuming checksum-valid immutable packages.",
                flush=True,
            )
        _run(
            "scripts/run_deterministic_core_pipeline.py",
            "--video", str(video),
            "--output-root", str(output_root),
            "--run-id", run_id,
            "--stage02-backend", "insightface",
            "--stage02-sample-one-per-n-frames", str(PRODUCTION_SAMPLE_ONE_PER_N_FRAMES),
            "--stage02-first-minute-limit-seconds", str(PRODUCTION_VIDEO_LIMIT_SECONDS),
            "--stage02-sampling-timeline-fps", str(PRODUCTION_SAMPLING_TIMELINE_FPS),
            "--stage08-backend", "deca",
            "--deca-repo", str(args.deca_repo.resolve()),
            "--stage08-device", args.device,
            "--stage09-backend", "deca",
            "--stage09-device", args.device,
            "--device", args.device,
            "--through-stage", "09_temporal_fitting",
            *(("--resume-existing-run",) if partial_run_exists else ()),
        )
    stage08 = resolve_latest_package(package_root, "08_canonical_shape")
    stage09 = resolve_latest_package(package_root, "09_temporal_fitting")

    stage10 = _resolve_optional(package_root, "10_expression_refinement")
    if stage10 is not None and not _stage10_matches(stage10, stage09):
        stage10 = None
    if stage10 is None:
        version = next_version(package_root / "10_expression_refinement")
        _run(
            "scripts/run_stage10_from_stage09_package.py",
            "--output-root", str(output_root),
            "--run-id", run_id,
            "--reuse-package-root", str(package_root),
            "--stage09-version", stage09.version,
            "--package-version", version,
        )
        stage10 = resolve_latest_package(package_root, "10_expression_refinement")

    stage11 = _resolve_optional(package_root, "11_neutral_rig")
    if stage11 is not None and not _stage11_matches(stage11, stage08, stage09, stage10):
        stage11 = None
    if stage11 is None:
        version = next_version(package_root / "11_neutral_rig")
        _run(
            "scripts/run_stage11_from_packages.py",
            "--output-root", str(output_root),
            "--run-id", run_id,
            "--stage08-root", str(stage08.root),
            "--stage09-root", str(stage09.root),
            "--stage10-root", str(stage10.root),
            "--package-version", version,
        )
        stage11 = resolve_latest_package(package_root, "11_neutral_rig")

    stage12 = _resolve_optional(package_root, "12_emotion_presets", allow_review_required=True)
    stage13 = _resolve_optional(package_root, "13_rendering", allow_review_required=True)
    if (
        stage12 is None
        or not _stage12_matches(stage12, stage11)
        or stage13 is None
        or not _stage13_chain_matches(
        stage13,
        stage08=stage08,
        stage09=stage09,
        stage10=stage10,
        stage11=stage11,
        stage12=stage12,
        )
    ):
        version = _shared_next_version(package_root, ("12_emotion_presets", "13_rendering"))
        _run(
            "scripts/run_stage12_17_visual_packages.py",
            "--output-root", str(output_root),
            "--run-id", run_id,
            "--stage08-root", str(stage08.root),
            "--stage09-root", str(stage09.root),
            "--stage10-root", str(stage10.root),
            "--stage11-root", str(stage11.root),
            "--deca-repo", str(args.deca_repo.resolve()),
            "--flame-device", args.device,
            "--from-stage", "12_emotion_presets",
            "--through-stage", "13_rendering",
            "--package-version", version,
        )
        stage12 = resolve_latest_package(package_root, "12_emotion_presets", allow_review_required=True)
        stage13 = resolve_latest_package(package_root, "13_rendering", allow_review_required=True)

    dataset_root = None
    if args.assemble_stage13_dataset:
        dataset_version = next_version(package_root / "13_rendering_dataset")
        dataset_root = package_root / "13_rendering_dataset" / dataset_version
        _assemble_stage13_dataset(package_root=package_root, stage13=stage13.root, dataset_root=dataset_root)

    summary = {
        "schema_name": "stage01_13_run_summary",
        "schema_version": "1.0.0",
        "canonical_repository": str(REPO_ROOT),
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_video": str(video),
        "device": args.device,
        "input_policy": {
            "maximum_video_seconds": PRODUCTION_VIDEO_LIMIT_SECONDS,
            "sample_one_per_n_frames": PRODUCTION_SAMPLE_ONE_PER_N_FRAMES,
            "sampling_timeline_fps": PRODUCTION_SAMPLING_TIMELINE_FPS,
        },
        "dependencies": [_lineage(item) for item in (stage08, stage09, stage10, stage11, stage12, stage13)],
        "stage13_dataset": str(dataset_root) if dataset_root else None,
    }
    summary_path = package_root / "run_summary.json"
    if summary_path.exists():
        summary_path = package_root / f"run_summary_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _preflight(*, video: Path, deca_repo: Path, device: str) -> None:
    if not video.is_file():
        raise FileNotFoundError(f"Input video not found: {video}")
    if not deca_repo.is_dir():
        raise FileNotFoundError(f"DECA repository not found: {deca_repo}")
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required but torch.cuda.is_available() is false")


def _resolve_optional(
    package_root: Path,
    stage_id: str,
    *,
    allow_review_required: bool = False,
) -> ResolvedPackage | None:
    try:
        return resolve_latest_package(
            package_root,
            stage_id,
            allow_review_required=allow_review_required,
        )
    except PackageResolutionError:
        return None


def _shared_next_version(package_root: Path, stage_ids: tuple[str, ...]) -> str:
    numbers = [int(next_version(package_root / stage_id)[1:]) for stage_id in stage_ids]
    return f"v{max(numbers):03d}"


def _lineage(package: ResolvedPackage) -> dict[str, str]:
    return {
        "stage_id": package.stage_id,
        "version": package.version,
        "content_hash": package.content_hash,
        "terminal_status": package.terminal_status,
        "path": str(package.root),
    }


def _stage10_matches(stage10: ResolvedPackage, stage09: ResolvedPackage) -> bool:
    payload = _read_json_optional(stage10.root / "manifests" / "stage09_dependency_reference.json")
    return (
        _same_path(payload.get("source_package"), stage09.root)
        and payload.get("source_version") == stage09.version
        and payload.get("artifact_manifest_checksum") == _file_hash(stage09.root / "artifact_manifest.json")
    )


def _stage11_matches(
    stage11: ResolvedPackage,
    stage08: ResolvedPackage,
    stage09: ResolvedPackage,
    stage10: ResolvedPackage,
) -> bool:
    payload = _read_json_optional(stage11.root / "manifests" / "dependency_reference.json")
    return all(
        (
            _same_path(payload.get("stage08_package"), stage08.root),
            _same_path(payload.get("stage09_package"), stage09.root),
            _same_path(payload.get("stage10_package"), stage10.root),
        )
    )


def _stage13_chain_matches(
    stage13: ResolvedPackage,
    *,
    stage08: ResolvedPackage,
    stage09: ResolvedPackage,
    stage10: ResolvedPackage,
    stage11: ResolvedPackage,
    stage12: ResolvedPackage,
) -> bool:
    payload = _read_json_optional(stage13.root / "manifests" / "source_lineage.json")
    dependencies = payload.get("dependencies")
    if not isinstance(dependencies, dict):
        return False
    expected = {
        "stage08": stage08,
        "stage09": stage09,
        "stage10": stage10,
        "stage11": stage11,
        "stage12_emotion_presets": stage12,
    }
    for key, package in expected.items():
        row = dependencies.get(key)
        if not isinstance(row, dict):
            return False
        if not _same_path(row.get("path"), package.root):
            return False
        if row.get("content_hash") != package.content_hash:
            return False
    return True


def _stage12_matches(stage12: ResolvedPackage, stage11: ResolvedPackage) -> bool:
    payload = _read_json_optional(stage12.root / "manifests" / "source_lineage.json")
    dependencies = payload.get("dependencies")
    if not isinstance(dependencies, dict):
        return False
    row = dependencies.get("stage11_neutral_rig")
    return (
        isinstance(row, dict)
        and _same_path(row.get("path"), stage11.root)
        and row.get("content_hash") == stage11.content_hash
    )


def _read_json_optional(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _same_path(left: object, right: Path) -> bool:
    if not isinstance(left, str):
        return False
    return Path(left).resolve(strict=False) == right.resolve(strict=False)


def _file_hash(path: Path) -> str | None:
    if not path.is_file():
        return None
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _run(script: str, *arguments: str) -> None:
    command = [sys.executable, str(REPO_ROOT / script), *arguments]
    print("RUN", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


if __name__ == "__main__":
    raise SystemExit(main())
