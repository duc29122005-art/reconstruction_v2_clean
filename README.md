# Face3D Stage 01-13 Pipeline

Canonical repository: `D:\congviec\reconstruction_v2_stage10_clean`.
`D:\congviec\reconstruction_v2` is reference-only and must not receive new changes.

This offline pipeline detects and tracks every eligible identity in a real video,
fits DECA/FLAME geometry, creates per-identity synthetic expression presets, and
packages deterministic clay renders. Face crops and embeddings remain local.

Input processing is capped at the first 60 seconds of every video. Stage 02 uses
a 30 fps sampling timeline and sends one frame from each 30-frame interval to
the downstream pipeline, for at most about 60 sampled frames per video.

## Production Command

Use the CUDA-enabled Python 3.10 environment. The runner rejects missing CUDA,
DECA assets, input video, invalid manifests, and checksum mismatches.

```powershell
cd D:\congviec\reconstruction_v2_stage10_clean
$Python = "C:\Users\Admin\AppData\Local\Programs\Python\Python310\python.exe"
$env:OPENCV_FFMPEG_CAPTURE_OPTIONS = "threads;1"

& $Python run_pipeline.py `
  --input-video "data\videos\classroom_input_h264.mp4" `
  --output-root "output\production_stage01_13" `
  --run-id "classroom_stage01_13" `
  --assemble-stage13-dataset
```

Partial runs resume automatically by reusing the newest checksum-valid immutable
package for each completed dependency. `--resume` remains accepted for explicit
operator intent. Resume never deletes or overwrites an existing `vNNN`.

## Stage 13 Contract

Every complete identity has exactly 55 images:

- neutral: intensity `0.0`
- happy: intensities `0.5`, `0.8`, `1.0`, `1.3`, `1.5`
- sad: intensities `0.5`, `0.8`, `1.0`, `1.3`, `1.5`
- views: `front`, `right_15`, `left_15`, `up_15`, `down_15`

This is `11 states x 5 views = 55 images`. No train/validation/test split is
created. Happy and sad use `emotion_source=synthetic_flame_preset` and
`emotion_observed=false`; they are augmentation labels, not observed emotion.

## Package Rules

Versions are immutable: `v001`, `v002`, `v003`, and so on. Dependencies are
resolved through package manifests, terminal status, content hash, artifact
manifest, and per-file SHA-256 verification.

- `SUCCESS / approved`: every eligible identity is complete and geometry gates pass.
- `PARTIAL_SUCCESS / review_required`: usable output exists, but at least one
  identity or geometry evidence needs review.
- `incomplete`: an identity is missing or duplicates a required sample.
- `FAILED`: a system, schema, dependency, or package integrity failure occurred.

Missing trusted silhouette or landmark reprojection evidence remains
`review_required`; rendering all requested PNG files is not sufficient approval.

## Main Outputs

```text
<output>/packages/<run>/13_rendering/vNNN/
  renders/exact/<identity>/<emotion>/<intensity>/<view>/rgb.png
  geometry/camera_calibration_report.json
  geometry/geometry_acceptance.json
  previews/
  report.html

<output>/packages/<run>/13_rendering_dataset/vNNN/
  images/<identity>/<emotion>/
  metadata/samples.parquet
  metadata/completeness.parquet
  metadata/dataset_summary.json
  reports/stage13_dataset_gallery.html
  previews/all_identities_overview.png
```

Open the newest `vNNN` returned by the runner; do not assume `v001`.

## Runtime Requirements

- Python 3.10
- CUDA-enabled PyTorch; verified locally with PyTorch `2.5.1+cu121`
- NVIDIA GPU; verified locally with RTX 4050 Laptop GPU
- OpenCV, NumPy, InsightFace/ONNX Runtime dependencies
- DECA repository and licensed FLAME assets under `external/repos/deca`
- a local input video

The production command has no deterministic model or CPU fallback.

## Tests

Focused production contracts:

```powershell
$Python = "C:\Users\Admin\AppData\Local\Programs\Python\Python310\python.exe"
& $Python -m pytest `
  tests\test_production_package_resolution.py `
  tests\test_stage13_production_contract.py `
  tests\test_shared_camera.py -q
```

Full suite when the complete test tree is present:

```powershell
& $Python -m pytest tests -vv --durations=50
```

Every skip must have an explicit environment or dependency reason. A timeout is
reported as unverified, never as a passing test.
# reconstruction_v2_clean
# reconstruction_v2_clean
