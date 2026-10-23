from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DECA_REPO = REPO_ROOT / "external" / "repos" / "deca"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deprecated compatibility wrapper for the canonical Stage 01-13 runner."
    )
    parser.add_argument("--video", type=Path, default=Path("data/videos/classroom_input_h264.mp4"))
    parser.add_argument("--output-root", type=Path, default=Path("output/real_video_stage01_13"))
    parser.add_argument("--run-id", default="real_video_stage01_13")
    parser.add_argument("--deca-repo", type=Path, default=DEFAULT_DECA_REPO)
    parser.add_argument("--through-stage", default="13_rendering")
    args = parser.parse_args()

    if args.through_stage != "13_rendering":
        raise ValueError("Only Stage 01-13 is supported; invoke run_pipeline.py directly.")
    print("DEPRECATED: forwarding to run_pipeline.py", flush=True)
    command = [
        sys.executable,
        str(REPO_ROOT / "run_pipeline.py"),
        "--input-video",
        str(args.video.resolve()),
        "--output-root",
        str(args.output_root.resolve()),
        "--run-id",
        args.run_id,
        "--deca-repo",
        str(args.deca_repo.resolve()),
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
