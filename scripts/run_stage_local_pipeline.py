from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from classroom_face_pipeline.modular.package_resolution import (
    next_version,
    resolve_latest_package,
)


STAGES = (
    "10_expression_refinement",
    "11_neutral_rig",
    "12_emotion_presets",
    "13_rendering",
    "14_compositing",
    "15_domain_degradation",
    "16_quality_gate",
    "17_dataset",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run Stage 10-17 from immutable upstream packages without constructing "
            "or loading Stage 01-09 adapters such as InsightFace or DECA."
        )
    )
    parser.add_argument("--from-stage", choices=STAGES, required=True)
    parser.add_argument("--through-stage", choices=STAGES, required=True)
    parser.add_argument("--reuse-package-root", type=Path, required=True, help="Existing packages/<run_id> root containing completed dependencies.")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--package-version", default=None)
    args = parser.parse_args()

    start = STAGES.index(args.from_stage)
    end = STAGES.index(args.through_stage)
    if start > end:
        raise ValueError("--from-stage must be <= --through-stage")

    repo = Path(__file__).resolve().parents[1]
    reuse_root = args.reuse_package_root.resolve()
    output_root = args.output_root.resolve()
    run_root = output_root / "packages" / args.run_id
    run_root.mkdir(parents=True, exist_ok=True)

    stage08 = _require_package(reuse_root, "08_canonical_shape")
    stage09 = _require_package(reuse_root, "09_temporal_fitting")
    stage10 = None
    stage11 = None

    if start <= STAGES.index("10_expression_refinement") <= end:
        _run(
            repo,
            "scripts/run_stage10_from_stage09_package.py",
            "--output-root",
            str(output_root),
            "--run-id",
            args.run_id,
            "--reuse-package-root",
            str(reuse_root),
            "--stage10-backend",
            "temporal_smoothing",
            "--stage09-version",
            stage09.name,
            "--package-version",
            args.package_version or next_version(run_root / "10_expression_refinement"),
        )
        stage10 = _require_package(run_root, "10_expression_refinement")
    else:
        stage10 = _require_package(reuse_root, "10_expression_refinement")

    if start <= STAGES.index("11_neutral_rig") <= end:
        _run(
            repo,
            "scripts/run_stage11_from_packages.py",
            "--output-root",
            str(output_root),
            "--run-id",
            args.run_id,
            "--stage08-root",
            str(stage08),
            "--stage09-root",
            str(stage09),
            "--stage10-root",
            str(stage10),
            "--package-version",
            args.package_version or next_version(run_root / "11_neutral_rig"),
        )
        stage11 = _require_package(run_root, "11_neutral_rig")
    else:
        stage11 = _require_package(reuse_root, "11_neutral_rig")

    if start <= STAGES.index("17_dataset") and end >= STAGES.index("12_emotion_presets"):
        visual_start = STAGES[max(start, STAGES.index("12_emotion_presets"))]
        visual_end = STAGES[end]
        visual_version = args.package_version or _shared_next_version(
            run_root,
            STAGES[max(start, STAGES.index("12_emotion_presets")) : end + 1],
        )
        _run(
            repo,
            "scripts/run_stage12_17_visual_packages.py",
            "--output-root",
            str(output_root),
            "--run-id",
            args.run_id,
            "--stage08-root",
            str(stage08),
            "--stage09-root",
            str(stage09),
            "--stage10-root",
            str(stage10),
            "--stage11-root",
            str(stage11),
            "--from-stage",
            visual_start,
            "--through-stage",
            visual_end,
            "--package-version",
            visual_version,
        )

    print("Stage-local run complete.")
    print(f"Output packages: {run_root}")
    return 0


def _require_package(root: Path, stage_id: str) -> Path:
    return resolve_latest_package(root, stage_id, allow_review_required=False).root


def _shared_next_version(run_root: Path, stage_ids: tuple[str, ...]) -> str:
    numbers = [int(next_version(run_root / stage_id)[1:]) for stage_id in stage_ids]
    return f"v{max(numbers, default=1):03d}"


def _run(repo: Path, script: str, *args: str) -> None:
    command = [sys.executable, str(repo / script), *args]
    print("RUN", " ".join(command))
    subprocess.run(command, cwd=repo, check=True)


if __name__ == "__main__":
    raise SystemExit(main())
