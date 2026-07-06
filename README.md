# Face3D — 3D Face Reconstruction from Video

Reconstruct a 3D face model from a single video or synchronized dual-camera input.

The default single-video path is now **template-guided reconstruction**:
**InsightFace** detects/tracks the identity, small face crops are enhanced,
**DUSt3R** provides multi-view geometry, and a canonical face template fuses the
observed geometry into a complete, inspectable face mesh.

For identity-oriented geometry, the template backend can also be switched from
the built-in analytic template to **MICA**. MICA is optional because it requires
the external MICA repo, FLAME2020 assets, and the `mica.tar` checkpoint.

The legacy **DUSt3R point cloud + Open3D Poisson** path remains available via
`pipeline.mode: dust3r_poisson`.

---

## Pipeline Overview

```
Video(s)
  │
  ├─ VideoLoader + FrameExtractor        (OpenCV)
  ├─ [VideoSynchronizer]                 (dual-cam only)
  │
  ├─ FaceDetector + FaceAligner          (InsightFace)
  ├─ FaceEnhancer                        (small 60px face crop detail)
  ├─ FaceTracker + FaceQualityFilter
  ├─ FrameSelector (yaw diversity)
  │
  ├─ PairGenerator
  ├─ DUSt3RInference                     (DUSt3R official API)
  ├─ GlobalAligner                       (DUSt3R global_aligner)
  │
  ├─ FaceModelBackend                   (analytic fallback or optional MICA)
  ├─ FaceGeometryFuser                   (DUSt3R points → template residuals)
  ├─ ReconstructionQualityEvaluator
  │
  └─ Output: OBJ · PLY · GLB · cameras.json · quality_report.json
             Open3D Viewer
```

---

## Requirements

- Python 3.10 (verified on 3.10.11; 3.11 also supported)
- CUDA 11.8+ (optional; falls back to CPU). Verified on CUDA 12.1 (torch 2.5.1+cu121).
- ~6 GB VRAM recommended for DUSt3R ViT-Large (verified on RTX 4050 Laptop, 6 GB)

---

## Installation

### 1. Create environment

```bash
conda create -n face3d python=3.10
conda activate face3d
```

### 2. Install PyTorch (CUDA 12.1)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only:
```bash
pip install torch torchvision
```

### 3. Install DUSt3R

DUSt3R is not on PyPI — install from source:

```bash
git clone --recursive https://github.com/naver/dust3r.git
cd dust3r
pip install -e .
cd ..
```

### 4. Install remaining dependencies

```bash
pip install -r requirements.txt
```

### 5. Download model checkpoints

#### InsightFace (buffalo_l)

Downloaded automatically on first run.  Manual download:
```bash
python -c "from insightface.app import FaceAnalysis; app = FaceAnalysis(name='buffalo_l'); app.prepare(ctx_id=-1)"
```

#### DUSt3R (ViT-Large)

Downloaded automatically from HuggingFace on first run, or download manually:
```bash
mkdir -p checkpoints/dust3r
wget https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth \
     -O checkpoints/dust3r/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth
```

Then set in `config/config.yaml`:
```yaml
dust3r:
  checkpoint_path: checkpoints/dust3r/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth
```

#### Optional MICA face-model backend

MICA is not bundled. To use it as the canonical identity-shape backend:

1. Clone the official MICA repository: https://github.com/Zielon/MICA
2. Install MICA in its own environment.
3. Download FLAME2020 from the FLAME website and place it under
   `MICA/data/pretrained/FLAME2020/`.
4. Download `mica.tar` and place it at `MICA/data/pretrained/mica.tar`, or set
   `face_model.mica.checkpoint_path`.
5. Set `MICA_ROOT` or `face_model.mica.root`.

MICA is useful as a stronger neutral identity-shape prior. It does not create
bank-grade fine geometry from a single 60px face crop by itself; the pipeline
still needs many stable observations and the quality report must be inspected.

---

## Usage

### Single video

```bash
python main.py --video path/to/face_video.mp4
```

### Dual camera

```bash
python main.py --video1 cam1.mp4 --video2 cam2.mp4
```

### With options

```bash
# Custom output directory
python main.py --video face.mp4 --output results/my_face/

# CPU-only mode
python main.py --video face.mp4 --device cpu

# Override FPS extraction
python main.py --video face.mp4 --fps 5

# Skip interactive viewer
python main.py --video face.mp4 --no-viewer

# Debug logging
python main.py --video face.mp4 --verbose

# Custom config
python main.py --video face.mp4 --config config/config.yaml
```

### Reconstruction mode

The default mode in `config/config.yaml` is:

```yaml
pipeline:
  mode: "template_fusion"
```

Use this mode for small faces and complete single-video face meshes. To compare
against the previous raw point cloud + Poisson pipeline, set:

```yaml
pipeline:
  mode: "dust3r_poisson"
```

### MICA face-model backend

The default backend is the always-available analytic template:

```yaml
face_model:
  backend: "analytic"
```

To use MICA:

```yaml
face_model:
  backend: "mica"
  mica:
    root: "D:/congviec/MICA"
    checkpoint_path: "D:/congviec/MICA/data/pretrained/mica.tar"
    python_executable: "D:/miniconda/envs/mica/python.exe"
    fallback_to_analytic: false
```

Keep `fallback_to_analytic: false` when you want the run to fail loudly if MICA
assets are missing. Keep it `true` only for development smoke tests.

---

## Project Structure

```
Face3D/
├── config/
│   └── config.yaml             # All pipeline parameters
├── video/
│   ├── video_loader.py         # Open video files (mp4/avi/mov/mkv)
│   ├── extract_frames.py       # Extract frames at N FPS
│   ├── frame_selector.py       # Select diverse frames by head pose
│   ├── coverage_selector.py    # Select per-identity observations by pose/region coverage
│   └── sync_video.py           # Synchronize dual-camera timestamps
├── face_analysis/              # InsightFace wrappers
│   ├── detector.py             # Detection + 106-pt landmarks + embedding
│   ├── align.py                # Affine face alignment
│   ├── embedding.py            # Embedding comparison utilities
│   ├── tracker.py              # Identity tracking across frames
│   └── quality.py              # Blur / eye-close / pose quality filter
├── observations/
│   └── face_observation.py     # Rich per-frame face observation records
├── identity/
│   └── observation_store.py    # Multi-identity observation grouping
├── enhancement/
│   └── face_enhancer.py        # Deterministic crop enhancement for tiny faces
├── face_template/
│   ├── face_model.py           # Canonical face template fallback
│   └── mica_adapter.py         # Optional external MICA backend adapter
├── fusion/
│   ├── geometry_fusion.py      # Template-space residual geometry fusion
│   └── identity_geometry_state.py # Persistent per-vertex identity fusion state
├── evaluation/
│   └── reconstruction_metrics.py # Mesh/point-cloud quality report
├── dust3r_module/              # DUSt3R wrappers
│   ├── pair_generator.py       # Generate image pairs
│   ├── infer_pair.py           # DUSt3R inference wrapper
│   ├── pointmap.py             # Extract point clouds from DUSt3R output
│   ├── global_alignment.py     # Global alignment via dust3r.cloud_opt
│   └── camera.py               # Camera intrinsics/extrinsics extraction
├── reconstruction/
│   ├── pointcloud.py           # Filter, downsample, normal estimation
│   ├── mesh.py                 # Poisson surface reconstruction
│   ├── texture.py              # Vertex colorization from source images
│   ├── postprocess.py          # Legacy DUSt3R + Poisson reconstruction
│   └── template_postprocess.py # Template-guided reconstruction output
├── utils/
│   ├── logger.py               # Logging setup
│   ├── geometry.py             # Rotation/euler/projection utilities
│   └── image.py                # Blur, EAR, resize, normalize
├── visualization/
│   └── viewer.py               # Open3D interactive viewer
├── tests/
│   ├── test_utils.py
│   ├── test_video.py
│   ├── test_face_analysis.py
│   ├── test_dust3r.py
│   ├── test_reconstruction.py
│   ├── test_template_fusion.py
│   └── test_identity_observations.py
├── docs/
│   └── ekyc_style_reconstruction_plan.md # Implementation plan for multi-observation reconstruction
├── output/                     # Default output directory
├── main.py                     # CLI entry point
├── requirements.txt
├── CLAUDE.md                   # Architecture notes + change history
└── README.md
```

> **Note on naming**: directories `face_analysis/` and `dust3r_module/` are intentionally
> named to avoid shadowing the installed Python packages `insightface` and `dust3r`.

---

## Configuration

Edit `config/config.yaml` to tune the pipeline.  Key settings:

| Setting | Default | Description |
|---|---|---|
| `pipeline.mode` | `template_fusion` | Default single-video reconstruction mode. Use `dust3r_poisson` for the legacy point-cloud/Poisson pipeline |
| `video.fps_extract` | 10 | Frame extraction rate |
| `video.max_frames` | 600 | Max frames extracted per video |
| `face.crop_size` | 512 | Face crop size (DUSt3R input) |
| `face.confidence_threshold` | 0.65 | Min detection score |
| `face.min_face_size` | 60 | Min face size (px). **Do not lower** — small thresholds make the detector lock onto background noise (see CLAUDE.md) |
| `enhancement.enabled` | true | Apply deterministic local enhancement to tiny face crops |
| `enhancement.method` | `opencv_detail` | Lanczos + CLAHE + unsharp fallback; no external face hallucination model required |
| `face_model.backend` | `analytic` | Canonical face model backend. Use `mica` only after configuring external MICA assets |
| `face_model.mica.root` | empty | Local clone of `Zielon/MICA`, or set `MICA_ROOT` |
| `face_model.mica.fallback_to_analytic` | true | If true, missing MICA assets fall back to the analytic template; set false for production validation |
| `quality.blur_threshold` | 3.0 | Laplacian variance threshold (tuned low for small faces in wide-angle cams) |
| `selection.min_yaw_diff_deg` | 10.0 | Min yaw gap between frames |
| `selection.max_total_frames` | 40 | Frame selection cap |
| `dust3r.global_align.niter` | 300 | Alignment iterations |
| `dust3r.global_align.min_conf_thr` | 1.5 | Min confidence to keep a point (lowered for textureless skin) |
| `texture.use_aligned_crop_colors` | true | Color template vertices from aligned/enhanced face crops for recognizable face details |
| `texture.save_uv_texture` | true | Export Blender-friendly OBJ with `.mtl` and `.png` UV texture instead of relying only on vertex colors |
| `template.rows`, `template.cols` | 96, 72 | Canonical face template resolution |
| `fusion.residual_blend` | 0.55 | How strongly DUSt3R geometry updates the template |
| `fusion.max_displacement_mm` | 18.0 | Per-vertex displacement clamp to avoid distorted faces |
| `pointcloud.enable_radius_outlier` | false | Radius outlier pass (off — too strict for sparse face clouds) |
| `pointcloud.stat_outlier_std` | 3.0 | Statistical outlier std ratio |
| `mesh.poisson_depth` | 9 | Reconstruction detail (8–11) |
| `mesh.min_component_ratio` | 0.05 | Drop mesh components < 5% of largest (removes noise blobs) |
| `evaluation.min_template_coverage` | 0.15 | Warn when too little DUSt3R geometry was fused into the template |

---

## Expected Output

After a successful run, `output/` contains:

```
output/
├── face_pointcloud_template_space.ply # DUSt3R points normalized to template space
├── face_mesh.ply           # Reconstructed template-fused mesh
├── face_mesh.obj           # Blender-friendly UV textured OBJ
├── face_mesh.mtl           # OBJ material file
├── face_mesh_texture.png   # Canonical face texture atlas from aligned crops
├── blender_import/         # Clean Blender package: import only face_mesh.obj here
├── face_mesh.glb           # Mesh (GLB for web viewers)
├── cameras.json            # Camera poses + intrinsics
├── quality_report.json     # Mesh/coverage/depth quality metrics
└── face3d.log              # Run log
```

For Blender, import only:

```text
output/blender_import/face_mesh.obj
```

Keep `face_mesh.mtl` and `face_mesh_texture.png` in the same folder. Do not
import `face_mesh.obj`, `face_mesh.ply`, `face_mesh.glb`, and
`face_pointcloud_template_space.ply` together in one Blender scene: they are
alternative or diagnostic exports and will overlap each other.

---

## Run Tests

```bash
# Install the test runner (dev dependency, not in requirements.txt core)
pip install pytest

# All tests (83 tests, no GPU/checkpoints required)
pytest tests/ -v

# Specific module
pytest tests/test_utils.py -v
pytest tests/test_video.py -v
pytest tests/test_face_analysis.py -v
pytest tests/test_dust3r.py -v
pytest tests/test_reconstruction.py -v  # requires open3d
```

---

## Tips for Best Results

1. **Video quality**: Use HD video (720p+). Avoid strong backlight.
2. **Head rotation**: Rotate head slowly from -90° to +90° yaw over 10–15 seconds.
3. **Lighting**: Even, diffuse lighting gives better texture.
4. **Distance**: Keep face 40–80 cm from camera.
5. **Frame rate**: 10 FPS extraction works well. Use 5 FPS for slower head turns.
6. **Dual camera**: Place cameras at ~30–60° apart for maximum baseline benefit.

---

## Extending the Pipeline

### Replace the analytic template with MICA

`face_template/mica_adapter.py` keeps MICA behind the same canonical-template
boundary used by the rest of the pipeline. The current integration calls MICA's
official `demo.py` on selected aligned crops, loads the generated `mesh.obj` or
`mesh.ply`, aggregates multiple outputs by vertex-wise median, and then lets
`FaceGeometryFuser` apply DUSt3R residual geometry and texture fusion.

This makes MICA a stronger identity-shape initializer, not a replacement for the
multi-observation fusion logic. For uncontrolled videos with many 60px faces,
the practical target is a stable identity-shaped FLAME/MICA mesh plus observed
texture and confidence reporting, not hallucinated pores or eyelid detail.

### Replace DUSt3R with MASt3R

1. Install MASt3R (uses the same API as DUSt3R).
2. Implement the `StereoModel` Protocol in `dust3r_module/infer_pair.py`.
3. Update `model_name` in `config/config.yaml`.

```python
# dust3r_module/infer_pair.py — swap the model class:
from mast3r.model import AsymmetricMASt3R  # instead of AsymmetricCroCo3DStereo
```

---

## References

- **DUSt3R**: Wang et al. "DUSt3R: Geometric 3D Vision Made Easy." CVPR 2024.
  https://arxiv.org/abs/2312.14132
- **MICA**: Zielonka et al. "Towards Metrical Reconstruction of Human Faces."
  https://github.com/Zielon/MICA
- **InsightFace**: https://github.com/deepinsight/insightface
- **Open3D**: http://www.open3d.org/
