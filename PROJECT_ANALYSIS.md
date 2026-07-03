# Face3D Project Analysis

Generated: 2026-07-03  
Workspace: `D:\congviec\reconstruction`  
Verification performed: `python -m pytest -q` -> 77 passed, `python -m compileall -q ...` -> passed

## 0. Scope And Evidence

This report is based on the local source tree, not assumptions. I read the first-party pipeline modules, tests, configs, README, CLAUDE notes, debug scripts, and the DUSt3R upstream APIs that the wrapper calls (`inference`, `image_pairs`, `model`, `cloud_opt`). The local `dust3r/` folder is treated as a vendored third-party dependency; project-owned integration code lives in `dust3r_module/`.

Generated binary artifacts under `data/`, `output/`, and `data/output*` were inventoried by pattern and purpose rather than line-by-line because they are outputs, crops, point clouds, meshes, and videos.

```mermaid
flowchart LR
    Code[First-party source] --> Report[This analysis]
    Tests[77 unit tests] --> Report
    Config[config/config.yaml] --> Report
    Upstream[DUSt3R upstream APIs] --> Report
    Assets[Generated data/output assets] --> Inventory[Inventory only]
    Inventory --> Report
```

## 1. Overall Architecture

Face3D is a CLI-driven Python pipeline for face-specific 3D reconstruction from one video or two synchronized videos. It uses OpenCV for video IO, InsightFace for face detection, landmarks, embeddings and tracking, DUSt3R for dense multi-view pointmap reconstruction without COLMAP/SfM, and Open3D for point cloud filtering, Poisson meshing, export, and visualization.

The architecture is a layered pipeline:

- `main.py` orchestrates CLI, config, device selection, single-video and dual-video flows.
- `video/` extracts and synchronizes frames.
- `face_analysis/` converts raw frames into aligned, tracked, quality-filtered face crops.
- `dust3r_module/` adapts selected face crops to official DUSt3R inference and global alignment.
- `reconstruction/` converts aligned DUSt3R points into Open3D point cloud, mesh, vertex colors, and exports.
- `visualization/` opens Open3D viewers or saves screenshots.
- `utils/` contains geometry, image, and logging helpers.
- `tests/` contains synthetic unit tests for most project-owned modules.

### Architecture Diagram

```mermaid
flowchart TD
    CLI[main.py CLI] --> Config[config/config.yaml]
    CLI --> Video[video/]
    Video --> Face[face_analysis/]
    Face --> Selector[FrameSelector]
    Selector --> PairGen[PairGenerator]
    Selector --> D3R[DUSt3RInference.run_all_images]
    PairGen -.currently generated but not consumed by run_all_images.-> D3R
    D3R --> Align[GlobalAligner]
    Align --> Camera[camera.py]
    Align --> Post[PostProcessor]
    Camera --> Post
    Post --> PCD[PointCloudProcessor]
    PCD --> Mesh[MeshGenerator]
    Mesh --> Texture[TextureMapper]
    Texture --> Export[OBJ/PLY/GLB/cameras.json]
    Export --> Viewer[Open3DViewer]
```

### Module Diagram

```mermaid
flowchart LR
    video --> face_analysis
    face_analysis --> utils
    video --> utils
    face_analysis --> dust3r_module
    dust3r_module --> dust3r_upstream[vendored dust3r/]
    dust3r_module --> utils
    dust3r_module --> reconstruction
    reconstruction --> open3d[Open3D]
    reconstruction --> dust3r_module
    visualization --> reconstruction
    visualization --> dust3r_module
```

### Dependency Diagram

```mermaid
flowchart TD
    Python[Python 3.x] --> NumPy
    Python --> OpenCV
    Python --> PyTorch
    Python --> PyYAML
    Python --> Open3D
    Python --> InsightFace
    PyTorch --> DUSt3R
    DUSt3R --> HuggingFace
    DUSt3R --> CroCo
    Open3D --> Export3D[PLY/OBJ/GLB]
    InsightFace --> ONNXRuntime
```

## 2. Directory Tree And Roles

The repository currently contains 477 non-cache files excluding `.git` internals. Top-level counts observed:

| Area | Files | Python | Purpose |
|---|---:|---:|---|
| root | 13 | 3 | CLI, docs, requirements, debug scripts, DUSt3R paper PDF, installer artifact |
| `config/` | 2 | 0 | Runtime YAML config, one empty default file |
| `video/` | 5 | 5 | Video IO, frame extraction, selection, dual sync |
| `face_analysis/` | 6 | 6 | InsightFace adapters, alignment, embedding, tracking, quality |
| `dust3r_module/` | 6 | 6 | Project-owned DUSt3R wrappers |
| `reconstruction/` | 5 | 5 | Open3D point cloud, mesh, texture, export |
| `utils/` | 4 | 4 | Logger, geometry, image helpers |
| `visualization/` | 2 | 2 | Open3D viewer |
| `tests/` | 6 | 6 | Unit tests |
| `dust3r/` | 142 | 108 | Vendored upstream DUSt3R and CroCo code |
| `data/` | 278 | 0 | Input video, generated frames/crops/debug/output artifacts |
| `output/` | 6 | 0 | Default reconstruction outputs |
| `checkpoints/` | 2 | 0 | Zero-byte placeholder paths, not actual model weights |

```text
reconstruction/
  main.py
  config/
    config.yaml
    default.yaml                 # empty
  video/
    video_loader.py
    extract_frames.py
    frame_selector.py
    sync_video.py
  face_analysis/
    detector.py
    align.py
    embedding.py
    tracker.py
    quality.py
  dust3r_module/
    pair_generator.py
    infer_pair.py
    pointmap.py
    global_alignment.py
    camera.py
  reconstruction/
    pointcloud.py
    mesh.py
    texture.py
    postprocess.py
  utils/
    logger.py
    geometry.py
    image.py
  visualization/
    viewer.py
  tests/
    test_utils.py
    test_video.py
    test_face_analysis.py
    test_dust3r.py
    test_reconstruction.py
  dust3r/                       # upstream DUSt3R repository
  data/
    videos/                     # one mp4 input observed
    frames/                     # extracted frame png artifacts
    crops/                      # aligned crop png artifacts
    debug_crops/                # debug jpg artifacts
    output*/                    # generated PLY/OBJ/GLB/log/json artifacts
  output/                       # default generated output artifacts
```

```mermaid
flowchart TD
    Root[Project root] --> Runtime[main.py + config]
    Root --> Source[Project source packages]
    Root --> External[dust3r upstream]
    Root --> Tests[tests]
    Root --> Artifacts[data and output]
    Source --> Video
    Source --> Face
    Source --> D3R[dust3r_module]
    Source --> Recon[reconstruction]
    Source --> Viz[visualization]
    Source --> Utils
```

## 3. File-By-File Analysis

### Root, Config, Docs, Debug

| File | Role | Called by | Calls / uses | Inputs | Outputs | Improvements |
|---|---|---|---|---|---|---|
| `main.py` | CLI and end-to-end orchestration | User CLI | All first-party pipeline modules | video paths, YAML config, CLI args | output files dict, logs | Split orchestration into service classes, fix color/pose bugs, remove hard-coded debug writes |
| `config/config.yaml` | Runtime config | `main.py` | N/A | YAML values | Pipeline parameters | Add schema validation; align comments with code |
| `config/default.yaml` | Empty placeholder | None observed | N/A | None | None | Remove or populate |
| `requirements.txt` | Dependency list | Installer/user | PyTorch, OpenCV, InsightFace, Open3D | pip | packages | Align Python 3.11 requirement; split CPU/GPU extras |
| `README.md` | User docs | Humans | N/A | N/A | install/run guidance | Update Python version, pair graph caveats, texture limitation |
| `CLAUDE.md` | Architecture/history notes | Humans/agents | N/A | N/A | technical context | Very useful but long; mark current vs historical facts |
| `rule.md`, `hehe.md` | Development rules | Humans/agents | N/A | N/A | process guidance | Duplicates CLAUDE-style instructions; consolidate |
| `debug_pipeline.py` | Manual dual-video debug script | Developer | video, face modules | hard-coded videos | console stats | Parameterize paths; avoid absolute sys.path |
| `debug_crops.py` | Manual crop debug script | Developer | video, face modules | hard-coded videos | `data/debug_crops` | Fix color conversion on save; parameterize |
| `install.ps1` | Caveman installer shim | Not Face3D | Node/npx | installer args | installer side effects | This is unrelated to Face3D and should be moved or removed |
| `2312.14132v3.pdf` | DUSt3R paper PDF | Humans | N/A | PDF | reference | Keep under `docs/` |
| `.gitignore` | Ignore rules | Git | N/A | N/A | N/A | Currently empty/treated as asset; populate |
| `pyproject.toml` | Packaging config | Tooling | N/A | N/A | N/A | Empty; add project metadata, pytest config, ruff/mypy |

### Video Package

| File | Role | Main classes | Called by | Calls / uses | Key IO | Improvements |
|---|---|---|---|---|---|---|
| `video/video_loader.py` | Open video and expose frames/metadata | `VideoInfo`, `VideoLoader` | `main.py`, sync, tests | OpenCV `VideoCapture` | BGR frames | Use FFmpeg/ffprobe metadata for timestamps; faster seeking |
| `video/extract_frames.py` | Extract fixed FPS frames | `FrameData`, `FrameExtractor` | `main.py`, sync | `VideoLoader`, OpenCV write | `FrameData` list | Do not hard-code `data/frames`; make saving optional/config-driven |
| `video/frame_selector.py` | Select diverse yaw bins | `SelectedFrame`, `FrameSelector` | `main.py`, pair generator | NumPy | selected face crops | Consider pitch/roll/expression/quality coverage, not yaw only |
| `video/sync_video.py` | Dual-camera timestamp/content sync | `SyncedFramePair`, `VideoSynchronizer` | `main.py`, debug scripts | `FrameExtractor` | paired frames | `synchronize_by_content()` is not used by CLI; offset log uses original timestamp |
| `video/__init__.py` | Package exports | N/A | Imports | video modules | symbols | Fine |

### Face Analysis Package

| File | Role | Main classes | Called by | Calls / uses | Key IO | Improvements |
|---|---|---|---|---|---|---|
| `face_analysis/detector.py` | InsightFace detection, landmarks, embeddings, pose | `FaceDetection`, `FaceDetector` | `main.py`, debug, tests | InsightFace `FaceAnalysis`, `utils.geometry` | BGR image -> face detections | Use 106 landmarks for pose; expose provider/device diagnostics |
| `face_analysis/align.py` | Affine or bbox face crop | `AlignedFace`, `FaceAligner` | `main.py` | OpenCV, `crop_with_margin` | BGR crop | Return aligned transformed landmarks consistently |
| `face_analysis/embedding.py` | Embedding comparison utilities | `FaceEmbedder` | `FaceTracker`, tests | NumPy | embeddings | Vectorize gallery matching for large galleries |
| `face_analysis/tracker.py` | Single-identity tracker | `TrackedIdentity`, `FaceTracker` | `main.py` | `FaceEmbedder` | detections -> matched detection | First largest face can choose wrong target; add target selection/re-ID persistence |
| `face_analysis/quality.py` | Blur/EAR/pose/motion filter | `QualityResult`, `FaceQualityFilter` | `main.py` | image helpers, align helper | crop+detection -> pass/fail | Motion state breaks when interleaving cameras unless disabled; config does disable it |
| `face_analysis/__init__.py` | Package exports | N/A | Imports | modules | symbols | Fine |

### DUSt3R Project Wrappers

| File | Role | Main classes/functions | Called by | Calls / uses | Key IO | Improvements |
|---|---|---|---|---|---|---|
| `dust3r_module/pair_generator.py` | Project-level pair selection | `FramePair`, `PairGenerator` | `main.py`, tests | `SelectedFrame` | frame pairs | Currently generated pairs are not consumed by `run_all_images`; supports fewer scene graphs than upstream |
| `dust3r_module/infer_pair.py` | DUSt3R model loading and inference wrapper | `StereoModel`, `PairResult`, `DUSt3RInference` | `main.py` | official DUSt3R `load_images`, `make_pairs`, `inference` | selected frames -> raw output | Fix BGR/RGB in `_save_frames_to_disk`; pass `square_ok=True` for face crops |
| `dust3r_module/global_alignment.py` | Official DUSt3R global alignment wrapper | `GlobalAlignmentResult`, `GlobalAligner` | `main.py` | `dust3r.cloud_opt.global_aligner` | raw output -> optimized scene/points | Good use of official API; add empty-point hard failure earlier |
| `dust3r_module/camera.py` | Camera extraction and JSON IO | `CameraParameters`, save/load functions | `main.py`, postprocess, viewer | `build_intrinsic_matrix` | alignment -> cameras.json | Major pose convention bug: DUSt3R `get_im_poses()` is cam-to-world, code labels it world-to-camera |
| `dust3r_module/pointmap.py` | Pair/global point extraction utility | `ProcessedPointMap`, `PointMapProcessor` | tests, alternative postprocess | DUSt3R scene API | point arrays | Mostly redundant with `GlobalAligner._extract_points`; unify |
| `dust3r_module/__init__.py` | Package exports | N/A | Imports | modules | symbols | Fine |

### Reconstruction And Visualization

| File | Role | Main classes | Called by | Calls / uses | Key IO | Improvements |
|---|---|---|---|---|---|---|
| `reconstruction/pointcloud.py` | Open3D point cloud creation/filtering/normals | `PointCloudProcessor` | `PostProcessor` | Open3D | arrays -> PCD | Normal orientation fixed to `[0,0,1]`; use camera poses |
| `reconstruction/mesh.py` | Poisson mesh generation/cleanup/save | `MeshGenerator` | `PostProcessor` | Open3D | PCD -> mesh | Add face crop bounding/crop cleanup; configurable density quantile |
| `reconstruction/texture.py` | Vertex color projection | `TextureMapper` | `PostProcessor` | Open3D, OpenCV, `project_points` | mesh+cameras+images -> vertex colors | Not true UV texture mapping; projection depends on camera pose convention bug |
| `reconstruction/postprocess.py` | Post-DUSt3R orchestration and export | `PostProcessor` | `main.py` | pointcloud, mesh, texture, camera | alignment -> files | Use texture config from YAML; save outputs atomically |
| `reconstruction/__init__.py` | Package exports | N/A | Imports | modules | symbols | Fine |
| `visualization/viewer.py` | Interactive/offscreen Open3D visualization | `Open3DViewer` | `main.py` | Open3D | PCD/mesh/cameras -> viewer/screenshot | Frustums use current wrong pose convention; `Any` imported at bottom only safe due future annotations |
| `visualization/__init__.py` | Package exports | N/A | Imports | viewer | symbols | Fine |

### Utilities And Tests

| File | Role | Main contents | Improvements |
|---|---|---|---|
| `utils/geometry.py` | Euler conversion, head pose, intrinsics, projection, relative pose | Add tests for pose convention and projection with real DUSt3R cameras |
| `utils/image.py` | resize/pad, crop, blur, EAR, motion, conversions, image grid | Move bottom `import math` to top; add channel-order tests |
| `utils/logger.py` | root and named logger setup | Use rotating file handler; avoid import-time logger traps |
| `utils/__init__.py` | package exports | Fine |
| `tests/test_utils.py` | Synthetic unit tests for geometry/image | Good basic coverage |
| `tests/test_video.py` | Synthetic video tests | Does not test real timestamp metadata or content sync from CLI |
| `tests/test_face_analysis.py` | Detector dataclass/embedder/tracker/quality tests | Does not run InsightFace model |
| `tests/test_dust3r.py` | Pair/camera/pointmap tests with mocks | Does not run DUSt3R inference/global align |
| `tests/test_reconstruction.py` | Open3D pointcloud/mesh/texture tests | Skips if Open3D missing; no real face mesh validation |
| `tests/__init__.py` | test package marker | Fine |

```mermaid
flowchart TD
    Files[Project-owned files] --> Runtime[main/video/face/dust3r_module/reconstruction/visualization/utils]
    Files --> Tests[tests]
    Files --> Docs[README/CLAUDE/rule/hehe]
    Files --> Debug[debug scripts]
    Runtime --> Outputs[data/output artifacts]
```

## 4. Class Analysis

Key project-owned classes and lifecycle:

| Class | Responsibility | Constructor state | Important methods | Lifecycle |
|---|---|---|---|---|
| `VideoLoader` | OpenCV video handle and metadata | path, `VideoCapture`, `VideoInfo` | `iter_frames`, `read_frame`, `close` | open -> iterate/read -> close |
| `FrameExtractor` | Sample frames at target FPS | target FPS, max frames | `extract`, `extract_at_timestamps` | stateless after construction |
| `VideoSynchronizer` | Pair two camera streams | FPS, tolerance, extractor | `synchronize`, `synchronize_by_content` | extract both -> estimate offset -> match |
| `FrameSelector` | Pose-diverse selection | target yaw bins, caps | `select`, `get_yaw_coverage` | candidates -> selected |
| `FaceDetector` | Lazy InsightFace app wrapper | model name, det size, thresholds, providers | `detect`, `warmup` | construct -> lazy load -> infer |
| `FaceAligner` | Face crop/affine align | output size, margin, mode | `align` | stateless |
| `FaceTracker` | Track one identity | threshold, EMA params, identity state | `initialize`, `match`, `reset` | uninitialized -> initialized -> update/reset |
| `FaceQualityFilter` | Reject bad crops | blur/EAR/pose/motion thresholds | `assess`, `filter_batch` | keeps previous frame for motion |
| `DUSt3RInference` | Lazy DUSt3R model and inference | checkpoint/model/device/batch | `run_all_images`, `run_pairs`, `warmup` | construct -> lazy load -> infer |
| `GlobalAligner` | DUSt3R optimizer wrapper | niter/schedule/lr/init/conf/device | `align` | raw output -> scene/result |
| `CameraParameters` | Serializable camera model | poses, intrinsics, image size | `to_dict`, `from_dict` | value object |
| `PointCloudProcessor` | Open3D point cloud filtering | filter/downsample/normal params | `process`, `save`, `load` | arrays -> PCD -> processed |
| `MeshGenerator` | Poisson reconstruction | depth, scale, cleanup params | `reconstruct`, `smooth`, `save` | PCD -> mesh |
| `TextureMapper` | Vertex color projection | texture size, blend mode | `colorize_vertices`, `save_textured_obj` | mesh + images -> colored mesh |
| `PostProcessor` | Export orchestration | processors, output dir, save flags | `run`, `run_from_pointmap` | alignment -> exported files |
| `Open3DViewer` | Display/offscreen render | window/render settings | `show_reconstruction`, `save_screenshot` | geometry -> viewer/screenshot |

```mermaid
classDiagram
    class VideoLoader {
      +info
      +iter_frames()
      +read_frame()
      +close()
    }
    class FrameExtractor {
      +extract()
      +extract_at_timestamps()
    }
    class FaceDetector {
      +detect()
      +detect_largest()
      +warmup()
    }
    class FaceAligner {
      +align()
    }
    class FaceTracker {
      +initialize()
      +match()
      +reset()
    }
    class DUSt3RInference {
      +run_all_images()
      +run_pairs()
      +warmup()
    }
    class GlobalAligner {
      +align()
    }
    class PostProcessor {
      +run()
      +run_from_pointmap()
    }
    VideoLoader --> FrameExtractor
    FrameExtractor --> FaceDetector
    FaceDetector --> FaceAligner
    FaceDetector --> FaceTracker
    FaceAligner --> DUSt3RInference
    DUSt3RInference --> GlobalAligner
    GlobalAligner --> PostProcessor
```

## 5. Function And Method Analysis

Standalone function highlights:

| Function | Input | Output | Logic | Complexity | Optimization |
|---|---|---|---|---|---|
| `main.load_config` | YAML path | dict | `yaml.safe_load` | O(file) | Validate schema |
| `main.resolve_device` | config | device string | checks CUDA availability | O(1) | Respect `dust3r.device` too |
| `main.build_output_dir` | config/override | `Path` | creates output dir | O(1) | Validate writable |
| `main.run_single_video` | video, config, device | output paths | complete single-video pipeline | O(F + D + P + M) | Split steps, collect metrics |
| `main.run_dual_video` | two videos, config, device | output paths | sync + shared pipeline | O(Fa*Fb sync + inference) | Use content sync and source-stable ordering |
| `main._show_results` | output files | viewer side effect | read PLY and display | O(points+tris) | Load cameras too |
| `main.build_argument_parser` | none | parser | defines CLI | O(1) | Add `--sync-content`, `--no-debug-dumps` |
| `main.main` | CLI args | int status | dispatch and exception handling | O(pipeline) | Better exit code categories |
| `utils.geometry.compute_head_pose_from_landmarks` | 2D keypoints, image size | pitch/yaw/roll | `solvePnP` with 5-point model | O(1) | Use 106 landmarks for stability |
| `utils.geometry.project_points` | XYZ, R, t, K | UV | rigid transform + perspective | O(N) | Cull negative z |
| `utils.image.crop_with_margin` | image, bbox | crop, expanded bbox | bbox expansion and resize | O(crop pixels) | Preserve aspect or letterbox |
| `utils.image.compute_laplacian_variance` | image | float | grayscale + Laplacian variance | O(HW) | None needed |
| `utils.image.estimate_motion_blur_between_frames` | two images | score | mean abs frame diff | O(HW) | Optical flow or landmark motion for robustness |
| `dust3r_module.camera.extract_camera_parameters` | alignment result | camera list | converts poses/focals to JSON-ready objects | O(N) | Fix cam-to-world vs world-to-camera |

Important method notes:

- `VideoLoader.iter_frames()` reads every frame sequentially even when `step > 1`, then yields sampled frames. This is reliable but not optimal for long videos.
- `FrameExtractor.extract()` writes every extracted frame to `data/frames` as a side effect. This is useful for debugging but not production-friendly.
- `PairGenerator.generate()` sorts/truncates by yaw difference, but in `main.py` the produced `pairs` are not passed to DUSt3R global inference.
- `DUSt3RInference.run_all_images()` correctly uses official `load_images`, `make_pairs`, and `inference`, but currently saves BGR crops with an RGB-to-BGR conversion, causing channel swap.
- `GlobalAligner.align()` correctly uses official `global_aligner(..., PointCloudOptimizer)` and `compute_global_alignment`.
- `TextureMapper.colorize_vertices()` projects vertices using camera intrinsics/extrinsics, but projection is currently undermined by camera pose convention inversion.

```mermaid
flowchart TD
    Functions[Functions/methods] --> IO[IO-bound: video, save/load]
    Functions --> CPU[CPU-bound: quality, sync, Open3D]
    Functions --> GPU[GPU-bound: InsightFace/DUSt3R]
    GPU --> Bottleneck[DUSt3R inference + global alignment]
    CPU --> Bottleneck2[Poisson reconstruction]
```

## 6. Call Graph

### Main Single-Video Call Graph

```mermaid
flowchart TD
    main --> load_config
    main --> resolve_device
    main --> run_single_video
    run_single_video --> VideoLoader
    run_single_video --> FrameExtractor.extract
    run_single_video --> FaceDetector.detect
    run_single_video --> FaceTracker.initialize_from_largest
    run_single_video --> FaceTracker.match
    run_single_video --> FaceAligner.align
    run_single_video --> FaceQualityFilter.assess
    run_single_video --> FrameSelector.select
    run_single_video --> PairGenerator.generate
    run_single_video --> DUSt3RInference.run_all_images
    DUSt3RInference.run_all_images --> dust3r_load_images[DUSt3R load_images]
    DUSt3RInference.run_all_images --> dust3r_make_pairs[DUSt3R make_pairs]
    DUSt3RInference.run_all_images --> dust3r_inference[DUSt3R inference]
    run_single_video --> GlobalAligner.align
    GlobalAligner.align --> dust3r_global_aligner[DUSt3R global_aligner]
    run_single_video --> extract_camera_parameters
    run_single_video --> PostProcessor.run
    PostProcessor.run --> PointCloudProcessor.process
    PostProcessor.run --> MeshGenerator.reconstruct
    PostProcessor.run --> TextureMapper.colorize_vertices
    PostProcessor.run --> Export[save PLY/OBJ/GLB/cameras]
```

### Dual-Video Call Graph

```mermaid
flowchart TD
    main --> run_dual_video
    run_dual_video --> VideoLoaderA[VideoLoader cam A]
    run_dual_video --> VideoLoaderB[VideoLoader cam B]
    run_dual_video --> VideoSynchronizer.synchronize
    VideoSynchronizer.synchronize --> FrameExtractor.extract
    VideoSynchronizer.synchronize --> _estimate_offset
    VideoSynchronizer.synchronize --> _match_frames
    run_dual_video --> FacePipeline[Detection/Tracking/Alignment/Quality]
    FacePipeline --> FrameSelectorA[select cam A]
    FacePipeline --> FrameSelectorB[select cam B]
    FrameSelectorA --> DUSt3RInference
    FrameSelectorB --> DUSt3RInference
    DUSt3RInference --> GlobalAligner
    GlobalAligner --> PostProcessor
```

## 7. Sequence Diagram

```mermaid
sequenceDiagram
    participant User
    participant CLI as main.py
    participant Video as video/*
    participant Face as face_analysis/*
    participant D3R as dust3r_module/*
    participant Recon as reconstruction/*
    participant Viz as visualization/*

    User->>CLI: python main.py --video ...
    CLI->>CLI: load config, resolve device, setup logging
    CLI->>Video: VideoLoader + FrameExtractor
    Video-->>CLI: FrameData list
    CLI->>Face: FaceDetector.detect
    Face-->>CLI: FaceDetection list
    CLI->>Face: FaceTracker.match + FaceAligner.align + Quality.assess
    Face-->>CLI: SelectedFrame candidates
    CLI->>Video: FrameSelector.select
    Video-->>CLI: selected face crops
    CLI->>D3R: DUSt3RInference.run_all_images
    D3R-->>CLI: raw DUSt3R pair output
    CLI->>D3R: GlobalAligner.align
    D3R-->>CLI: aligned scene, points, colors, confidence
    CLI->>D3R: extract_camera_parameters
    CLI->>Recon: PostProcessor.run
    Recon-->>CLI: OBJ, PLY, GLB, cameras.json
    CLI->>Viz: Open3D viewer if enabled
```

## 8. End-To-End Pipeline

| Step | Input | File/module | Model/API | Device | Output | Tensor/shape notes |
|---|---|---|---|---|---|---|
| Load video | `.mp4/.avi/.mov/.mkv` | `VideoLoader` | OpenCV/FFmpeg backend | CPU | metadata + BGR frames | `(H,W,3) uint8` |
| Extract frames | video capture | `FrameExtractor` | OpenCV | CPU | `List[FrameData]` | BGR frames |
| Sync dual video | two frame lists | `VideoSynchronizer` | timestamp/content logic | CPU | `List[SyncedFramePair]` | paired BGR frames |
| Detect face | BGR frame | `FaceDetector` | InsightFace `FaceAnalysis` | GPU/CPU via ONNXRuntime | bbox, kps, 106 landmarks, embedding | embedding usually `(512,)` |
| Track identity | detections | `FaceTracker` | cosine similarity | CPU | matched detection | vector dot |
| Align crop | image + detection | `FaceAligner` | OpenCV affine | CPU | BGR crop | usually `(512,512,3)` |
| Quality filter | crop + detection | `FaceQualityFilter` | Laplacian/EAR/pose | CPU | pass/fail | scalar metrics |
| Select frames | candidates | `FrameSelector` | yaw binning | CPU | selected crops | up to config cap |
| Pair graph | selected frames | `PairGenerator` | custom | CPU | `FramePair` list | currently not consumed by global inference |
| DUSt3R inference | selected images | `DUSt3RInference` | official DUSt3R | GPU/CPU PyTorch | pred pointmaps/conf | model tensors via DUSt3R |
| Global alignment | DUSt3R output | `GlobalAligner` | official `global_aligner` | GPU/CPU PyTorch | scene, poses, points | pointmaps `(H,W,3)` |
| Point cloud | arrays | `PointCloudProcessor` | Open3D | CPU | filtered PCD | `(N,3)` points/colors |
| Mesh | PCD normals | `MeshGenerator` | Open3D Poisson | CPU | triangle mesh | vertices/triangles |
| Texture/color | mesh + cameras + images | `TextureMapper` | projection + bilinear sampling | CPU | vertex colors | not UV atlas |
| Export/view | mesh/pcd/cameras | `PostProcessor`, `Open3DViewer` | Open3D/trimesh | CPU/GPU display | OBJ/PLY/GLB/JSON | files |

```mermaid
flowchart LR
    Video --> Frames --> Detection --> Tracking --> Alignment --> Quality --> Selection --> DUSt3R --> GlobalAlign --> PointCloud --> Mesh --> Color --> Export
```

## 9. Data Flow

```mermaid
flowchart TD
    RawVideo[Video file] --> Frame[BGR frame uint8]
    Frame --> FaceDetection[bbox, kps, landmarks, embedding]
    FaceDetection --> Crop[BGR aligned crop 512x512]
    Crop --> Selected[SelectedFrame with pose/quality]
    Selected --> D3RInput[temporary PNG -> DUSt3R tensor]
    D3RInput --> PointMaps[pts3d/conf maps]
    PointMaps --> Scene[GlobalAligner scene]
    Scene --> Points[(N,3) points + RGB colors + confidence]
    Points --> PCD[Open3D PointCloud]
    PCD --> Mesh[Open3D TriangleMesh]
    Mesh --> Colored[Vertex-colored mesh]
    Colored --> Files[OBJ/PLY/GLB]
    Scene --> Cameras[cameras.json]
```

Important data contracts:

- Video frames and aligned crops are documented as BGR.
- `FramePair.image_a/image_b` converts BGR to RGB correctly for pairwise inference.
- `DUSt3RInference._save_frames_to_disk()` used by `run_all_images()` currently assumes selected frames are RGB and swaps channels incorrectly.
- DUSt3R upstream `load_images(size=512)` returns normalized tensors and may crop square inputs to 512x384 unless `square_ok=True`.
- DUSt3R upstream `scene.get_im_poses()` returns camera-to-world, but `camera.py` currently stores it as world-to-camera.

## 10. AI Pipeline

| Component | Implementation | Role | Input | Output | Checkpoint/model | GPU |
|---|---|---|---|---|---|---|
| Face detector/recognizer | InsightFace `FaceAnalysis` | bbox, landmarks, embedding, age/gender if available | BGR frame | `FaceDetection` | `buffalo_l` by default | ONNXRuntime CUDA if enabled |
| Head pose | OpenCV `solvePnP` | estimate pitch/yaw/roll | 5 keypoints | 3 angles | no checkpoint | CPU |
| Identity tracker | custom cosine/EMA | keep one person | embeddings | matched detection | no checkpoint | CPU |
| Reconstruction backbone | DUSt3R `AsymmetricCroCo3DStereo` | dense pointmap prediction | image pairs | `pts3d`, `pts3d_in_other_view`, `conf` | HF `naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt` or local path | PyTorch CUDA/CPU |
| Global alignment | DUSt3R `PointCloudOptimizer` | camera/point global consistency | DUSt3R pair output | scene, poses, focals, pointmaps | no separate checkpoint | PyTorch CUDA/CPU |
| Mesh/texture | Open3D/custom projection | surface and color | point cloud, cameras, images | mesh with vertex colors | no checkpoint | CPU/display GPU |

```mermaid
flowchart TD
    InsightFace[InsightFace buffalo_l] --> Detection[Detection + 106 landmarks + embeddings]
    Detection --> Tracker[Embedding tracker]
    Detection --> Pose[solvePnP pose]
    Tracker --> FaceCrops[Aligned face crops]
    FaceCrops --> Dust3R[DUSt3R ViT-Large/CroCo]
    Dust3R --> Pointmaps[Dense pointmaps + confidence]
    Pointmaps --> Optimizer[DUSt3R global optimizer]
    Optimizer --> Open3D[Open3D mesh pipeline]
```

## 11. Computer Vision Pipeline

The CV pipeline is conventional up to the reconstruction backend:

1. OpenCV decodes BGR frames.
2. InsightFace detects faces, 5-point keypoints, 106 landmarks, normalized embeddings.
3. Custom tracker chooses one identity by embedding similarity.
4. FaceAligner warps the face to a canonical crop.
5. FaceQualityFilter removes blurry, closed-eye, extreme pose, and optionally high-motion crops.
6. FrameSelector bins by yaw for pose diversity.
7. DUSt3R estimates dense 3D pointmaps from selected views.
8. DUSt3R global alignment optimizes camera/point consistency.
9. Open3D reconstructs a Poisson mesh.
10. TextureMapper projects image colors onto vertices.

```mermaid
flowchart LR
    Decode --> Detect --> Landmarks --> Embedding --> Track --> AlignCrop --> Quality --> PoseSelect --> Dense3D --> Mesh
```

## 12. Dependency Analysis

| Dependency | Why needed | Current use |
|---|---|---|
| Python | Runtime | README says 3.10, prompt required 3.11 |
| PyTorch | DUSt3R model and optimizer | DUSt3R inference/global align |
| InsightFace | Face detection, landmarks, embeddings | `FaceDetector` |
| ONNXRuntime GPU | InsightFace inference backend | listed as hard dependency |
| OpenCV | Video IO, image transforms, solvePnP | video, align, quality, geometry |
| Open3D | point cloud, normals, Poisson, viewer, IO | reconstruction/visualization |
| NumPy | arrays and math | all modules |
| SciPy | required by prompt/DUSt3R ecosystem | not directly used in first-party code |
| PyYAML | config loading | `main.load_config` |
| trimesh | GLB fallback/export | `PostProcessor._export_glb` |
| Pillow/torchvision | DUSt3R image loading | upstream DUSt3R |
| HuggingFace Hub | load DUSt3R if checkpoint missing | upstream DUSt3R model |
| FFmpeg | OpenCV backend expectation | not called directly |

```mermaid
flowchart TD
    Face3D --> OpenCV
    Face3D --> InsightFace
    Face3D --> DUSt3R
    DUSt3R --> PyTorch
    DUSt3R --> HuggingFace
    DUSt3R --> CroCo
    Face3D --> Open3D
    Face3D --> NumPy
    Face3D --> PyYAML
```

## 13. Configuration

`config/config.yaml` controls video FPS/max frames, sync tolerance, face model/crop/thresholds, quality thresholds, yaw selection, DUSt3R checkpoint/model/image size/batch/global alignment, pair generation, point cloud filters, normals, mesh parameters, texture settings, output flags, CUDA, and logging.

Critical config drift:

- `pairs.scene_graph` comment allows `logwin`, and DUSt3R upstream supports `logwin*`, but `PairGenerator` rejects it.
- `texture.texture_size` and `texture.blending` exist but `main.py` does not pass `texture_cfg` into `PostProcessor`.
- `dust3r.device` is present but `main.resolve_device()` only uses `cuda.enabled` and CLI `--device`.
- `output.save_intrinsics` exists but camera saving is governed by `save_camera_poses`.
- README says `video.max_frames` default is 200, YAML has 600.

```mermaid
flowchart TD
    YAML[config/config.yaml] --> Main[main.py]
    Main --> VideoCfg[video]
    Main --> FaceCfg[face + quality + selection]
    Main --> D3RCfg[dust3r + pairs]
    Main --> ReconCfg[pointcloud + normal + mesh]
    Main -.not fully used.-> TextureCfg[texture]
    Main --> OutputCfg[output + logging + cuda]
```

## 14. Model Management

InsightFace is lazy-loaded inside `FaceDetector._ensure_loaded()`. DUSt3R is lazy-loaded inside `DUSt3RInference._ensure_loaded()`. If `dust3r.checkpoint_path` is absent or invalid, DUSt3R loads from HuggingFace using `AsymmetricCroCo3DStereo.from_pretrained("naver/...")`.

Observed risks:

- `checkpoints/dust3r` and `checkpoints/insightface` are zero-byte files, not populated model directories.
- No explicit local cache management is implemented; HuggingFace/InsightFace default caches are used.
- No model integrity/hash verification.
- No low-VRAM mode, AMP toggle, or batch auto-tuning.

```mermaid
flowchart LR
    FaceDetector --> IFCache[InsightFace default cache]
    DUSt3RInference --> LocalCkpt{checkpoint_path exists?}
    LocalCkpt -->|yes| LocalModel[local .pth/from_pretrained]
    LocalCkpt -->|no| HF[HuggingFace naver model]
```

## 15. Threading And Parallelism

There is no explicit threading, async, multiprocessing, queue, or producer-consumer architecture. Everything runs sequentially in the CLI process. DUSt3R and Open3D may internally use multithreading/GPU kernels, but the project code does not orchestrate concurrency.

```mermaid
flowchart LR
    Step1 --> Step2 --> Step3 --> Step4 --> Step5
```

## 16. GPU Management

GPU selection is simple:

- `main.resolve_device()` returns `cuda:{device_id}` if config enables CUDA and `torch.cuda.is_available()`.
- InsightFace gets `providers=["CUDAExecutionProvider","CPUExecutionProvider"]` and `ctx_id=0` if GPU is enabled.
- DUSt3R moves model to the resolved device string and calls `model.eval()`.

Missing production GPU controls:

- No VRAM check.
- No mixed precision flag in first-party inference call.
- No automatic fallback if CUDA OOM occurs during DUSt3R.
- No per-model device separation.
- No batch-size auto-reduction.

```mermaid
flowchart TD
    ConfigCUDA[cuda.enabled + device_id] --> Resolve[resolve_device]
    Resolve --> InsightFaceProvider
    Resolve --> DUSt3RModel.to
    DUSt3RModel.to --> Risk[OOM not recovered]
```

## 17. Logging

Logging is centralized in `utils/logger.py` with a root logger setup and named loggers. The requested pipeline log messages exist in `main.py` and modules: loading video, extracting frames, InsightFace, generating pairs, DUSt3R, global alignment, point cloud, mesh, OBJ export, finished.

Risks:

- Many modules create `log = get_logger(__name__)` at import time. If imported before `setup_root_logging()`, they get their own handler and `propagate=False`, so later root logging may not affect them.
- File handler is append-only, not rotating.
- DUSt3R/HuggingFace logs are verbose and can dominate `face3d.log`.
- No structured JSON logs or per-run metrics summary.

```mermaid
flowchart LR
    main[setup_root_logging] --> RootLogger
    Modules[module loggers] --> RootLogger
    Modules -.if imported early.-> OwnHandler[own handler, propagate false]
    RootLogger --> Console
    RootLogger --> File[face3d.log]
```

## 18. Exception Handling

The CLI catches `KeyboardInterrupt` and broad exceptions in `main.main()`, logs stack traces, and returns non-zero exit codes. Modules raise clear `FileNotFoundError`, `ValueError`, `RuntimeError`, and `ImportError` in many places.

Gaps:

- Pair inference errors are swallowed per pair in `run_pairs`, but `main` does not use `run_pairs`.
- No retry or fallback for HuggingFace download failure.
- No fallback for DUSt3R CUDA OOM.
- Debug artifact write failures are silently debug-logged.
- No transactional output directory handling; partial outputs may remain after failure.

```mermaid
flowchart TD
    Pipeline --> Error{Exception?}
    Error -->|yes| MainCatch[main logs exception and returns 1]
    Error -->|KeyboardInterrupt| Return130
    Error -->|no| Return0
```

## 19. Performance Analysis

Potential bottlenecks:

- `VideoLoader.iter_frames()` reads all intermediate frames even when sampling.
- `VideoSynchronizer._match_frames()` is O(N*M), acceptable for 600 frames but avoidable with two pointers.
- InsightFace inference runs frame-by-frame with no batching.
- DUSt3R ViT-Large is the major GPU/CPU cost.
- `scene_graph="complete"` produces O(N^2) pairs inside DUSt3R. With 40 selected frames and symmetrization, this can be heavy.
- Open3D Poisson reconstruction is CPU-heavy and memory-sensitive.
- Hard-coded frame/crop writes add disk IO overhead.

```mermaid
flowchart LR
    Frames[More frames] --> IF[InsightFace cost]
    Selected[More selected views] --> Pairs[O(N^2) DUSt3R pairs]
    Pairs --> GPU[VRAM/time]
    Points[Dense points] --> Open3D[Poisson CPU/memory]
```

## 20. Code Quality Review

Strengths:

- Clear modular decomposition.
- Strong use of dataclasses for data contracts.
- Type hints and docstrings are widespread.
- Tests cover many pure/synthetic behaviors.
- Official InsightFace, DUSt3R, and Open3D APIs are used rather than reimplemented.
- CPU fallback exists conceptually.

Weaknesses:

- `main.py` is 837 lines and owns too much orchestration.
- Several config values are unused or inconsistent.
- Critical pose/color conventions are not tested.
- Generated debug artifacts are hard-coded into `data/`.
- `PairGenerator` abstraction is not actually wired into the global DUSt3R path.
- Texture naming over-promises UV texture, while implementation is vertex color.
- `pyproject.toml` is empty, so packaging/tooling is incomplete.

```mermaid
flowchart TD
    Quality[Code Quality] --> Strengths[Modular, typed, tested]
    Quality --> Risks[Convention bugs, orchestration bloat, config drift]
    Risks --> Needed[Refactor + integration tests + schema]
```

## 21. Design Patterns

Current patterns:

- Adapter/wrapper: `FaceDetector`, `DUSt3RInference`, `GlobalAligner`, Open3D processors.
- Strategy-like config: scene graph, blend mode, alignment mode, quality thresholds.
- Data Transfer Objects: `FrameData`, `SelectedFrame`, `FaceDetection`, `CameraParameters`, `GlobalAlignmentResult`.
- Facade/orchestrator: `PostProcessor`, `main.run_single_video`, `main.run_dual_video`.

Recommended patterns:

- Pipeline step interface for each stage.
- Backend strategy for DUSt3R/MASt3R/VGGT with a shared reconstruction protocol.
- Config object with validation instead of raw nested dicts.
- Dependency injection for model loaders, output writers, and artifact dumpers.

```mermaid
flowchart LR
    Adapter[Adapters] --> InsightFace
    Adapter --> DUSt3R
    Facade[PostProcessor facade] --> Open3D
    DTO[Dataclasses] --> Pipeline
    Future[Recommended backend strategy] --> DUSt3R
    Future --> MASt3R
    Future --> VGGT
```

## 22. Production Readiness

Current state: research/prototype-plus, not production-ready yet.

| Area | Status | Notes |
|---|---|---|
| CLI | Partial | Works, but orchestration large and few operational flags |
| Config | Partial | YAML exists, no schema/validation |
| Logging | Partial | Good human logs, no rotation/metrics |
| Tests | Good unit baseline | 77 passed, but no real AI/E2E tests |
| GPU fallback | Partial | basic selection, no OOM recovery |
| Model management | Partial | lazy loading, no pin/hash/cache control |
| Outputs | Partial | PLY/OBJ/GLB/JSON, but texture is vertex colors |
| CI/CD | Missing | no workflows |
| Docker | Missing | only upstream DUSt3R docker files |
| Packaging | Missing | empty `pyproject.toml` |
| Monitoring | Missing | no metrics or profiling |
| Security/legal | Risk | DUSt3R upstream is CC BY-NC-SA non-commercial |

```mermaid
flowchart TD
    Prototype[Current project] --> Works[Unit tests pass]
    Prototype --> Gaps[Production gaps]
    Gaps --> CI[CI/CD]
    Gaps --> ConfigSchema[Config schema]
    Gaps --> E2E[E2E tests]
    Gaps --> Legal[License review]
    Gaps --> Ops[Monitoring/log rotation]
```

## 23. Highest Priority Improvements

1. Fix camera pose convention in `dust3r_module/camera.py`: set `pose_c2w = scene.get_im_poses()[i]`, `pose_w2c = inv(pose_c2w)`.
2. Fix BGR/RGB handling in `DUSt3RInference._save_frames_to_disk()` and `main.py` texture source image preparation.
3. Pass `square_ok=True` to DUSt3R `load_images()` for square face crops, or intentionally use 512x384 and update intrinsics/crop assumptions.
4. Wire `PairGenerator` into the actual DUSt3R global path or remove the unused generation from `main.py`; if keeping `run_all_images`, let config use upstream scene graph directly and support `logwin`.
5. Implement real UV texture export or rename current feature as vertex coloring.
6. Add config schema validation with fail-fast errors for unsupported combinations.
7. Move debug frame/crop dumps behind config and write under the selected output folder.
8. Add integration tests for color channel, DUSt3R image preprocessing shape, camera pose projection, and a mocked end-to-end pipeline.
9. Split `main.py` into `PipelineRunner`, `SingleVideoPipeline`, `DualVideoPipeline`, and `PipelineMetrics`.
10. Add packaging, Docker, CI, and model cache/checkpoint documentation.

```mermaid
flowchart TD
    Fixes[Priority fixes] --> Convention[Pose + color conventions]
    Fixes --> D3RShape[DUSt3R square crop behavior]
    Fixes --> Pairing[Pair graph wiring]
    Fixes --> Texture[True texture/UV]
    Fixes --> Production[Schema, CI, packaging, E2E]
```

## 24. Final Summary

### Overall Architecture

Face3D has a sensible layered architecture for a research-grade 3D face reconstruction pipeline. It correctly avoids COLMAP and relies on DUSt3R official inference plus global alignment. The main risk is not missing modules, but convention drift between OpenCV BGR, DUSt3R RGB/PIL preprocessing, and DUSt3R cam-to-world pose output.

### Overall Pipeline

```mermaid
flowchart LR
    InputVideo --> OpenCVFrames --> InsightFace --> AlignedCrops --> DUSt3R --> GlobalAlignment --> Open3DPointCloud --> PoissonMesh --> VertexColors --> OBJPLYGLB
```

### Most Important Files

1. `main.py`
2. `dust3r_module/infer_pair.py`
3. `dust3r_module/global_alignment.py`
4. `dust3r_module/camera.py`
5. `face_analysis/detector.py`
6. `face_analysis/align.py`
7. `reconstruction/postprocess.py`
8. `reconstruction/texture.py`
9. `config/config.yaml`
10. `tests/test_dust3r.py`

### Strongest Points

- Clear module boundaries.
- Correct use of official DUSt3R global alignment entry point.
- Solid unit-test baseline for non-model logic.
- Good documentation intent in README and CLAUDE.
- Extensibility direction toward MASt3R/VGGT already exists conceptually.

### Weakest Points

- Camera pose convention is likely inverted.
- BGR/RGB bugs affect DUSt3R global path and texture inputs.
- Pair generation is disconnected from the actual DUSt3R global inference path.
- Texture output is vertex coloring, not true texture atlas.
- Production infrastructure is incomplete.

### Recommended Reading Order

1. `README.md`
2. `config/config.yaml`
3. `main.py`
4. `video/video_loader.py`
5. `video/extract_frames.py`
6. `face_analysis/detector.py`
7. `face_analysis/align.py`
8. `face_analysis/tracker.py`
9. `face_analysis/quality.py`
10. `video/frame_selector.py`
11. `dust3r_module/infer_pair.py`
12. `dust3r_module/global_alignment.py`
13. `dust3r_module/camera.py`
14. `reconstruction/postprocess.py`
15. `reconstruction/pointcloud.py`
16. `reconstruction/mesh.py`
17. `reconstruction/texture.py`
18. `visualization/viewer.py`
19. `tests/`
20. DUSt3R upstream files only as needed: `dust3r/dust3r/image_pairs.py`, `inference.py`, `model.py`, `cloud_opt/__init__.py`, `cloud_opt/optimizer.py`

```mermaid
flowchart TD
    Learn[Fast learning path] --> Docs[README + config]
    Docs --> Entrypoint[main.py]
    Entrypoint --> Input[video + face_analysis]
    Input --> D3R[dust3r_module]
    D3R --> Recon[reconstruction]
    Recon --> Tests[tests]
    Tests --> Upstream[DUSt3R internals as needed]
```
