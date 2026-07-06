# CLAUDE.md — Face3D Project History & Architecture Notes

## Overview
Face3D là pipeline tái tạo khuôn mặt 3D từ video, sử dụng:
- **InsightFace** — phát hiện, align, tracking, quality filtering khuôn mặt
- **DUSt3R** — tái tạo 3D từ cặp ảnh không cần calibration
- **Open3D** — xử lý point cloud, mesh Poisson, visualization

---

## DUSt3R — Kiến trúc & Nguyên lý (từ paper arXiv 2312.14132v3)

### Tổng quan
DUSt3R (Dense Unconstrained Stereo 3D Reconstruction) là mô hình tái tạo 3D từ ảnh **không cần biết camera intrinsics hay extrinsics**. Thay vì pipeline SfM truyền thống (feature matching → essential matrix → triangulation → bundle adjustment), DUSt3R dùng một transformer end-to-end hồi quy trực tiếp ra **pointmap** — dense 2D field of 3D points.

### Biểu diễn Pointmap
- **Định nghĩa**: `X ∈ R^{W×H×3}` — mỗi pixel `(i,j)` ánh xạ 1-1 tới một điểm 3D `X_{i,j}`
- **Pointmap X^{n,m}**: pointmap của camera n, biểu diễn trong hệ tọa độ của camera m
  - `X^{n,m} = P_m @ P_n^{-1} @ h(X^n)` với P là world-to-camera pose
- **Quan trọng**: cả 2 output `X^{1,1}` và `X^{2,1}` đều **nằm trong hệ tọa độ của camera 1** — đây là thiết kế cốt lõi của DUSt3R
- Depth tại pixel `(i,j)` = `X^{1,1}_{i,j,2}` (tọa độ z)

### Kiến trúc mạng
```
I1 ──→ ViT-Large Encoder ──→ F1 ──→ ViT-Base Decoder 1 ──→ DPT Head 1 ──→ X^{1,1}, C^{1,1}
                              ↕ cross-attention (bidirectional)
I2 ──→ ViT-Large Encoder ──→ F2 ──→ ViT-Base Decoder 2 ──→ DPT Head 2 ──→ X^{2,1}, C^{2,1}
(shared weights)
```
- **Encoder**: ViT-Large (shared weights, Siamese)
- **Decoder**: ViT-Base với cross-attention bidirectional giữa 2 nhánh tại mỗi block
  - Mỗi block: self-attention → cross-attention (attend sang view kia) → MLP
- **Head**: DPT (Dense Prediction Transformer) — hồi quy pointmap + confidence map
- **Pretraining**: CroCo v2 (Cross-View Completion) — quan trọng, không có CroCo thì kém hơn nhiều (ablation table)

### Hàm mục tiêu training
**Confidence-weighted regression loss**:
```
L_conf = Σ_{v∈{1,2}} Σ_{i∈D^v} [ C^{v,1}_i * ℓ_regr(v,i) - α * log(C^{v,1}_i) ]
```
- `ℓ_regr(v,i) = ||X^{v,1}_i / z - X̄^{v,1}_i / z̄||` (Euclidean distance sau khi normalize scale)
- `z = norm(X^{1,1}, X^{2,1})` = trung bình khoảng cách các điểm hợp lệ tới origin (scale normalization)
- `C^{v,1}_i = 1 + exp(g)` — confidence luôn > 1 (không bao giờ = 0)
- α là hyperparameter regularization; `-α log C` phạt confidence cao ở vùng khó

### Global Alignment (quan trọng cho multi-view)
Khi có N ảnh, DUSt3R chạy từng cặp (n,m) rồi dùng gradient descent để tối ưu bài toán:
```
χ* = arg min_{χ, P, σ} Σ_{e∈E} Σ_{v∈e} Σ_i C^{v,e}_i * ||χ^v_i - σ_e * P_e * X^{v,e}_i||
```
**Biến tối ưu**:
- `χ^n`: globally aligned pointmaps cho tất cả N cameras
- `P_e ∈ R^{3×4}`: rigid transformation per pair e=(n,m)
- `σ_e > 0`: scale per pair; constraint: `Π_e σ_e = 1` (tránh nghiệm tầm thường σ=0)

**Đặc điểm**:
- Tối ưu lỗi 3D trực tiếp (KHÔNG phải 2D reprojection như Bundle Adjustment)
- Hội tụ sau vài trăm bước, chỉ vài giây trên GPU → nhanh hơn BA rất nhiều
- Có thể recover camera params bằng cách enforce pinhole model trong χ^n

### Recover Camera Intrinsics
Giả sử principal point ở giữa và pixel vuông → chỉ cần estimate focal length f*:
```
f* = arg min_f Σ_{i,j} C^{1,1}_{i,j} * || (i'-W/2, j'-H/2) - f * (X^{1,1}_{i,j,0}/X^{1,1}_{i,j,2}, X^{1,1}_{i,j,1}/X^{1,1}_{i,j,2}) ||
```
Giải bằng Weiszfeld algorithm. **Chú ý**: DUSt3R không enforce intrinsics đồng nhất cho các frame từ cùng camera — mỗi frame được estimate độc lập.

### Scene Graph
Với N images, cần xây connectivity graph G(V,E):
- **complete**: tất cả N*(N-1)/2 cặp → tốt nhất cho ít ảnh (≤20)
- **swin**: sliding window — tốt cho video sequence, giảm số cặp
- **logwin**: logarithmic window — cân bằng coverage và efficiency
- **oneref**: một ảnh reference ghép với tất cả ảnh còn lại
- Có thể filter bằng average confidence overlap để loại cặp kém

### Confidence Map
- Luôn > 1 (vì `C = 1 + exp(g)`)
- Vùng confidence thấp: trời, vật trong suốt, vùng chỉ thấy từ 1 góc
- `min_conf_thr = 3.0` trong config: chỉ giữ điểm có C > 3.0 sau global alignment
- **Ý nghĩa thực tế**: da mặt (textureless), vùng ngoài khuôn mặt → confidence thấp → bị filter nhiều

### Hiệu năng benchmark
- Multi-view pose (CO3Dv2, 10 frames): **RRA@15 = 96.2%** (vs PoseDiffusion 80.5%)
- **Chỉ 3 frames vẫn đạt 95.3% RRA@15** — DUSt3R rất mạnh với ít views
- DTU 3D reconstruction (zero-shot, no GT cameras): 2.7mm accuracy, 0.8mm completeness
- Monocular depth: ngang tầm supervised methods trên nhiều benchmark

### Giới hạn (Limitations)
1. **Scale ambiguity**: reconstruction chỉ đúng đến unknown scale factor
2. **Không enforce geometric constraints**: pointmaps không nhất thiết phải correspond với camera model vật lý — mạng học từ data
3. **Translucent surfaces**: giả sử mỗi ray chỉ hit 1 điểm 3D
4. **Regression < triangulation**: sub-pixel triangulation (với GT cameras) chính xác hơn regression
5. **Vùng khó**: sky, skin, reflective surfaces → confidence thấp → có thể bị loại

### Dữ liệu training (8.5M pairs)
Habitat (1M), ARKitScenes (2M), MegaDepth (1.76M), Static Scenes 3D (337k), BlendedMVS (1M), ScanNet++ (224k), CO3Dv2 (941k), Waymo (1.1M) — đa dạng indoor/outdoor/synthetic/real. **Không có face-specific data** → DUSt3R chưa được tối ưu cho face reconstruction.

---

## Thiết kế kiến trúc (Architecture Decisions)

### 1. Module Naming Convention
**Vấn đề**: Python không cho phép thư mục có tên trùng với package đã cài đặt.
- Nếu đặt thư mục là `insightface/`, khi chạy `import insightface` Python sẽ import thư mục local thay vì package InsightFace thực sự → lỗi import.
- Tương tự với `dust3r/`.

**Quyết định**: Đổi tên:
- `insightface/` → `face_analysis/` (wrapper cho InsightFace)
- `dust3r/` → `dust3r_module/` (wrapper cho DUSt3R)

### 2. DUSt3R Integration Strategy
- **Không tự viết lại DUSt3R**. Chỉ viết adapter/wrapper.
- Sử dụng đúng API chính thức:
  ```python
  from dust3r.inference import inference
  from dust3r.model import AsymmetricCroCo3DStereo
  from dust3r.image_pairs import make_pairs
  from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
  ```
- `dust3r_module/infer_pair.py` → wrapper inference
- `dust3r_module/global_alignment.py` → wrapper global aligner
- Thiết kế extensible để dễ thay bằng MASt3R (`dust3r_module/infer_pair.py` có `ModelBackend` protocol)

### 3. InsightFace Integration Strategy
- Dùng `FaceAnalysis` app với model `buffalo_l` (detection + recognition + landmark 106)
- `face_analysis/detector.py` → detection + 5/106 landmarks
- `face_analysis/align.py` → alignment sử dụng 106 landmarks
- `face_analysis/embedding.py` → embedding extraction
- `face_analysis/tracker.py` → identity tracking by cosine similarity
- `face_analysis/quality.py` → blur + eye + pose filtering

### 4. Single Video vs Dual Camera Pipeline
- `main.py` nhận `--video` (single) hoặc `--video1 --video2` (dual)
- Dual camera: `video/sync_video.py` đồng bộ timestamp ≤30ms
- Cả hai đều đi qua cùng pipeline sau bước sync

### 5. Frame Selection Strategy
- Chọn frame đa dạng góc (yaw diversity)
- Chia thành bins: -90°, -60°, -45°, -30°, -15°, 0°, +15°, +30°, +45°, +60°, +90°
- Mỗi bin giữ tối đa N frame chất lượng cao nhất

### 6. Extensibility for Future Models
- `dust3r_module/infer_pair.py` định nghĩa `StereoModel` Protocol
- Để thay bằng MASt3R: implement Protocol và update `global_alignment.py`
- Config-driven: model name/checkpoint trong `config.yaml`

---

## Pipeline Flow

```
main.py (CLI)
    │
    ├─ Single video ──────────────────────────────────────┐
    │                                                      │
    └─ Dual videos → VideoSynchronizer → paired frames ───┤
                                                          │
                                              VideoLoader + FrameExtractor
                                                          │
                                              FaceDetector (InsightFace)
                                              FaceAligner (106 landmarks)
                                              FaceEmbedder
                                              FaceQualityFilter
                                              FaceTracker (identity)
                                              FrameSelector (pose diversity)
                                                          │
                                              PairGenerator
                                              DUSt3RInference (per pair)
                                              GlobalAligner (all pairs)
                                                          │
                                              PointCloudProcessor
                                              (filter + normals)
                                                          │
                                              MeshGenerator (Poisson)
                                              TextureMapper
                                                          │
                                              Output: OBJ + PLY + GLB
                                              Open3D Viewer
```

---

## Lịch sử thay đổi

### [2026-06-29] — Khởi tạo project
- Thiết kế kiến trúc toàn bộ pipeline
- Quyết định đổi tên `insightface/` → `face_analysis/`, `dust3r/` → `dust3r_module/`
- Viết toàn bộ 28 files Python production-level
- Cấu trúc: config/, video/, face_analysis/, dust3r_module/, reconstruction/, utils/, visualization/, tests/
- Tích hợp DUSt3R global alignment đúng theo paper
- Hỗ trợ: single video + dual camera (synchronized)
- Output: OBJ, PLY, GLB, texture, camera poses
- CLI: `python main.py --video X` hoặc `python main.py --video1 A --video2 B`

### [2026-06-29] — Debug & fix pipeline với video thực tế

**Context**: Chạy pipeline lần đầu với 2 video thực tế:
- `20250716155756184_FY3407255_cam giua_1_video.mov` — 2560×1440 HEVC, 300s
- `20250716160301177_F90136119_cam phai tren_1_video.mov` — 1920×1080 H264, 300s

**Các lỗi đã fix**:

#### 1. solvePnP DLT cần ≥6 điểm (OpenCV 4.13)
- **File**: `utils/geometry.py` (hàm `estimate_head_pose`)
- **Lỗi**: `SOLVEPNP_ITERATIVE` (dùng DLT) yêu cầu ≥6 điểm nhưng chỉ có 5 landmarks
- **Fix**: Đổi sang `SOLVEPNP_SQPNP` + thêm xử lý flip ambiguity 180°:
  ```python
  success, rvec, _ = cv2.solvePnP(
      landmarks_3d, landmarks_2d.astype(np.float64),
      camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_SQPNP,
  )
  R, _ = cv2.Rodrigues(rvec)
  pitch, yaw, roll = rotation_matrix_to_euler(R)
  # SQPNP có flip ambiguity 180° khi z-axis không xác định được với 5 landmarks nhỏ
  if abs(pitch) > 90:
      pitch = math.copysign(180 - abs(pitch), -pitch)
  ```

#### 2. blur_threshold quá cao cho face crop nhỏ
- **File**: `config/config.yaml`
- **Vấn đề**: Face crop 60-90px upscale lên 512px → Laplacian variance chỉ 4-20, nhưng threshold mặc định là 80.0
- **Fix**: `blur_threshold: 3.0`

#### 3. motion_blur_check gây false positive
- **File**: `config/config.yaml`
- **Vấn đề**: Dual camera interleaving (frame A, frame B, frame A...) → apparent motion giữa consecutive frames rất lớn
- **Fix**: `motion_blur_check: false`

#### 4. max_pitch_deg / max_roll_deg quá hẹp sau khi dùng SQPNP
- **File**: `config/config.yaml`
- **Fix**: `max_pitch_deg: 80.0` (từ 35°), `max_roll_deg: 60.0` (từ 25°)

#### 5. min_embedding_similarity quá cao cho face nhỏ
- **File**: `config/config.yaml`
- **Vấn đề**: ArcFace embedding không đáng tin cậy với crop nhỏ (cosine sim chỉ đạt 0.07-0.27)
- **Fix**: `min_embedding_similarity: 0.05` (từ 0.35)

#### 6. DUSt3R không có pyproject.toml — không pip install được
- **Fix**: Tạo file `.pth` để Python tìm được DUSt3R:
  ```
  C:\Users\Admin\AppData\Local\Programs\Python\Python310\lib\site-packages\dust3r_path.pth
  ```
  Nội dung:
  ```
  D:\congviec\dust3r
  D:\congviec\dust3r\croco
  ```

**Config state sau khi fix** (`config/config.yaml`):
```yaml
face:
  min_face_size: 60        # KHÔNG giảm xuống — detector nhận diện nhầm vật thể nếu < 60
quality:
  blur_threshold: 3.0
  eye_close_threshold: 0.10
  motion_blur_check: false
  max_pitch_deg: 80.0
  max_roll_deg: 60.0
selection:
  min_embedding_similarity: 0.05
```

**Cảnh báo quan trọng — min_face_size**:
- Đã thử giảm `min_face_size` xuống 20 và 40 để bắt nhiều frame hơn → thất bại
- Nguyên nhân: Khi threshold thấp, detector bắt noise/background face nhỏ → FaceTracker init nhầm identity → không track được face thật
- Kết luận: **Giữ min_face_size: 60**, chấp nhận ít frame hơn, chất lượng tốt hơn

**Debug scripts** (không thuộc pipeline chính):
- `debug_pipeline.py` — trace lý do reject từng frame qua quality filter
- `debug_crops.py` — lưu face crop vào `data/debug_crops/` kèm sharpness value

**Kết quả chạy thực tế** (2026-06-29 14:16–14:19):
- Sync: 67 cặp frame từ 2 camera
- Quality frames: **11** (từ 134 frames)
- Selected: 4 frames/camera = 8 frames tổng
- Pairs: 36 (24 within + 12 cross-camera)
- DUSt3R: 11,876 điểm 3D, focal range 639–1400 px, 8 cameras
- Post-process: 273 điểm sau filtering
- Mesh Poisson: **2177 triangles, 1150 vertices**
- Texture: 100% vertices colored
- Output: `data/output/` — `face_pointcloud.ply`, `face_mesh.obj`, `face_mesh.ply`, `face_mesh.glb`, `cameras.json`
- Tổng thời gian: **152.8 giây**

---

### [2026-06-29] — Cải tiến #1: Tăng mật độ point cloud + dọn mesh components

**Context**: Bottleneck #1 (point cloud thưa: 273 điểm, mesh gần phẳng). Thực hiện trên dual-camera video thực (`data/videos/*.mov`).

**Thay đổi**:
1. `config.yaml → dust3r.global_align.min_conf_thr`: **3.0 → 1.5** (da mặt textureless → confidence thấp → trước đây bị over-prune)
2. `config.yaml → pointcloud.stat_outlier_std`: **2.0 → 3.0** (bớt aggressive cho sparse cloud)
3. `config.yaml → pointcloud.enable_radius_outlier`: **false** (radius pass quá strict cho face) — thêm flag mới ở `PointCloudProcessor` + map trong `main.py`
4. `reconstruction/mesh.py`: thêm `_remove_small_components(min_component_ratio=0.05)` — loại connected components < 5% component lớn nhất (dọn noise blob từ Poisson). Wire qua `config.yaml → mesh.min_component_ratio` + `main.py`.
5. `mesh.py reconstruct()`: **đảo thứ tự** → `_clean` trước, `_remove_small_components` cuối (geometry step cuối cùng), rồi recompute normals → không còn sliver 2-tri sót lại.

**Kết quả (BEFORE → AFTER, đo trên cùng 2 video)**:
| Metric | BEFORE | AFTER |
|---|---|---|
| Raw 3D points (global align) | 11,876 | **1,059,004** (min_conf 3.0→1.5) |
| Processed point cloud | 273 | **10,844** (~40×) |
| Mesh triangles | 2,177 | **33,266** (~15×) |
| Mesh vertices | 1,150 | 16,847 |
| Mesh bbox Z-extent (độ sâu 3D) | **0.003** (gần phẳng) | **0.069** (cong 3D thật) |
| Connected components | 1 (phẳng) | 2 sạch (mặt + vùng mũi), specks đã loại |
| Texture coverage | 100% | 95.7% |
| Thời gian | 152.8s | ~145s |

**Đánh giá (Rule 2)**:
- 👍 **Tốt**: BEFORE mesh có Z-extent chỉ 0.003 = gần như tấm phẳng (273 điểm không đủ tạo depth). AFTER Z/X ≈ 0.37 → độ cong khuôn mặt thực. Density tăng 40×, mesh chi tiết 15×. Đây là cải thiện chất lượng *thực*, không chỉ con số.
- 👍 Component cleanup giữ đúng cấu trúc thật (mặt + vùng mũi lồi) và chỉ loại đốm nhiễu — kiểm chứng bằng phân tích centroid/extent (comp#1 nằm ở +z chính giữa = mũi, KHÔNG phải floater → không dùng "keep-largest-only").
- ⚠️ **Chưa tốt — Known Issue mới**: Mesh mặt bị **tách 2 components rời** (sheet sau + bulge trước, cách ~0.04). Nghi do **double-surface từ lệch cross-camera** hoặc gap trong sparse cloud khiến Poisson không nối liền. Texture giảm nhẹ 100%→95.7% (nhiều điểm hơn ở rìa không project được).
- 📌 **Hướng tiếp**: (a) tăng `poisson_depth` hoặc nâng density vùng mũi để nối liền 2 components; (b) điều tra double-surface — có thể cần lọc pair cross-camera bằng confidence overlap; (c) `max_frames 200` vẫn chỉ phủ ~20s đầu video → tăng để có yaw coverage rộng hơn.

---

### [2026-06-29] — Build verification & document sync (clean baseline)

**Context**: Trước khi cải tiến point cloud density, thiết lập một nền sạch: verify toàn bộ build + đồng bộ README ↔ CLAUDE.md ↔ config.yaml ↔ requirements.txt.

**Môi trường thực tế (verified)**:
- Python **3.10.11** (`C:\Users\Admin\AppData\Local\Programs\Python\Python310`) — KHÔNG phải 3.11 như docs cũ ghi
- torch **2.5.1+cu121**, CUDA available = True, GPU = **NVIDIA RTX 4050 Laptop (6 GB)**
- onnxruntime **1.23.2** với providers `[TensorRT, CUDA, CPU]` → InsightFace chạy GPU OK
- Deps OK: numpy 2.2.6, cv2 4.13.0, open3d 0.19.0, insightface 1.0.1, trimesh 4.12.2, scipy 1.15.3

**Build verification results**:
- ✅ Import 22/22 module project — không có circular import
- ✅ DUSt3R official API import OK (`inference`, `AsymmetricCroCo3DStereo`, `make_pairs`, `global_aligner`)
- ✅ config.yaml parse OK (13 nhóm key)
- ✅ CLI `main.py --help` OK
- ✅ **pytest: 77/77 pass** (~2.4s, không cần GPU/checkpoint)

**Đã sửa (doc/dep drift)**:
1. README.md + requirements.txt: Python 3.11 → **3.10** (khớp thực tế)
2. README config table: `blur_threshold` 80.0 → **3.0** (khớp config); thêm dòng `min_face_size: 60` (kèm cảnh báo không hạ thấp), `video.max_frames`, `min_conf_thr`
3. pytest chưa cài & không có trong requirements → cài + thêm vào requirements.txt mục "Dev / testing"; README test section thêm bước `pip install pytest`

**Lessons learned**:
- Docs ban đầu (README) phản ánh *thiết kế gốc*, không phải config sau debug. CLAUDE.md là nguồn đáng tin hơn về config thực tế. Đã đồng bộ README khớp config.yaml.
- `video.max_frames` (200, cap extraction) và `selection.max_total_frames` (40, cap selection) là **2 tham số khác nhau** — không mâu thuẫn như tưởng ban đầu.

---

## Known Issues & Notes
- **RoPE2D CUDA chưa compile** (warning khi import DUSt3R: *"cannot find cuda-compiled version of RoPE2D, using a slow pytorch version instead"*). DUSt3R dùng fallback PyTorch chậm cho positional encoding → inference chậm hơn. Fix: compile curope extension trong `D:\congviec\dust3r\croco\models\curope\` (`python setup.py build_ext --inplace`, cần CUDA toolkit + MSVC). Không ảnh hưởng độ chính xác, chỉ tốc độ.
- `torch.cuda.amp.autocast(...)` deprecated FutureWarning từ `dust3r/cloud_opt/base_opt.py:275` — thuộc code DUSt3R upstream, không sửa ở wrapper.
- DUSt3R phải được cài thủ công từ GitHub (không có trên PyPI chính thức)
- `onnxruntime-gpu` cần CUDA toolkit matching với PyTorch CUDA version
- Open3D viewer (`visualization/viewer.py`) cần GUI environment; dùng headless flag cho server
- Texture mapping dùng phương pháp projection đơn giản; có thể nâng cấp lên UV unwrapping
- UnicodeEncodeError với ký tự `→` trong log trên Windows CP1252 — cosmetic only, không ảnh hưởng output
- ~~**Point cloud thưa** (11,876 → 273 điểm, 97.7% loại)~~ — ✅ **ĐÃ FIX** [2026-06-29, Cải tiến #1]: `min_conf_thr 3.0→1.5` + `stat_outlier_std 2.0→3.0` + tắt `radius_outlier` → **273 → 10,844 điểm**, mesh 2,177 → 33,266 tris. Xem change log.
- **Mesh tách 2 components rời** (mới, sau Cải tiến #1): mặt bị tách thành sheet sau (84%) + bulge trước/vùng mũi (16%), cách ~0.04 đơn vị. Nghi do double-surface từ lệch cross-camera hoặc gap sparse cloud → Poisson không nối liền. Component cleanup (`min_component_ratio=0.05`) giữ cả 2 (đều là geometry thật) nhưng KHÔNG nối liền. Hướng fix: tăng `poisson_depth`, nâng density vùng mũi, hoặc lọc pair cross-camera bằng confidence overlap.
- **Focal range 639–1400px** từ 8 cameras: biến động lớn → một số cameras có intrinsics estimate không chính xác (paper: DUSt3R không enforce intrinsics đồng nhất)
- **DUSt3R không train trên face data** → confidence thấp hơn so với scene/object training — đây là limitation cơ bản, không phải bug
- **Scale ambiguity** (paper): mọi reconstruction chỉ đúng đến unknown scale — `cameras.json` là relative scale, không phải mm tuyệt đối

## Planned Extensions
- [ ] Thay DUSt3R bằng MASt3R (implement StereoModel Protocol)
- [ ] Multi-person support (hiện chỉ track 1 người)
- [ ] Video stabilization trước extraction
- [ ] Neural texture synthesis

### 2026-07-03 - Template-Guided Face Geometry Fusion

Recommended direction for improving recognizable face reconstruction: move the final face model away from a raw frame-independent DUSt3R point cloud + Poisson mesh, and toward a canonical face template that is tracked and refined across the whole video.

Production-oriented pipeline:

1. Keep the current video extraction, InsightFace detection, identity tracking, quality filtering, and keyframe selection front-end.
2. Add a template/model layer with replaceable adapters for FLAME, MICA, DECA/EMOCA, MediaPipe Face Mesh, and 3DDFA-V2.
3. Initialize a canonical neutral face template from multiple stable keyframes when possible, not only from the first frame.
4. Track per-frame camera pose, expression, jaw/neck pose, and visible face regions.
5. Use DUSt3R or MASt3R as a geometry/depth/camera prior on selected keyframes, not as the sole final face topology generator.
6. Fuse observations into template space with confidence-weighted residual displacement or TSDF-style fusion.
7. Export the final result as a stable topology mesh with UV texture, plus diagnostic DUSt3R point clouds and camera outputs.

Suggested modules:

- `template/face_model.py`: common interface for canonical face templates.
- `template/flame_adapter.py`: FLAME mesh, expression, pose, and blendshape adapter.
- `template/mica_adapter.py`: metric identity initialization adapter.
- `template/deca_adapter.py`: detail displacement and expression adapter.
- `tracking/pose_tracker.py`: PnP and temporal pose/expression filtering.
- `fusion/geometry_fusion.py`: canonical-space geometry accumulation.
- `fusion/visibility.py`: visibility, view-angle, occlusion, and confidence weighting.
- `fusion/texture_fusion.py`: UV texture accumulation from source frames.
- `backends/dust3r_backend.py`: DUSt3R/MASt3R wrapper behind a replaceable reconstruction backend interface.

Important risks to address before implementing fusion:

- Fix RGB/BGR handling for DUSt3R image export.
- Verify DUSt3R pose convention before using camera poses for texture projection or template fusion.
- Avoid complete-pair DUSt3R graphs for long videos; use keyframes and coverage-aware pairing.
- Separate identity shape from expression and jaw motion, otherwise temporal fusion will smear expressions into identity geometry.
- Preserve the project rule that reconstruction backends remain replaceable; do not hard-code FLAME or DUSt3R directly into `main.py`.

## Ý tưởng cải tiến (từ thực nghiệm + paper insights)

### Ưu tiên cao — bottleneck hiện tại

**1. Hạ min_conf_thr để giữ nhiều điểm hơn** — ✅ **ĐÃ LÀM** [2026-06-29]
- `min_conf_thr: 3.0 → 1.5` → raw points 11,876 → **1,059,004**. Vượt xa kỳ vọng.

**2. Nới lỏng statistical outlier removal** — ✅ **ĐÃ LÀM** [2026-06-29]
- `stat_outlier_std: 2.0 → 3.0` + tắt `radius_outlier` (`enable_radius_outlier: false`) → processed cloud 273 → **10,844** (vượt mục tiêu ≥2000).

**3. Tăng max_frames và xử lý toàn bộ video**
- Hiện: `max_frames: 200` + video 300s @ 10fps → chỉ lấy 20s đầu
- **Fix**: tăng `max_frames: 600-800` để bắt toàn bộ video
- Kỳ vọng: từ 11 quality frames lên 30-50+ → nhiều pairs → reconstruction tốt hơn

**4. Tăng yaw diversity**
- Video thực tế chỉ có yaw range [-23°, +23°] — thiếu góc nghiêng
- DUSt3R xử lý tốt ngay cả nearly 180° viewpoint (paper Fig. 8, CO3D motorcycle)
- **Hướng dẫn quay**: người dùng cần xoay mặt ít nhất từ -45° đến +45°

### Ưu tiên trung bình — cải thiện chất lượng

**5. Dùng depth từ z-coordinate thay pointcloud thưa**
- Paper Eq. 8: `D^1_{i,j} = X^{1,1}_{i,j,2}` — depth chính là z của pointmap
- Có thể dùng depth map từ tất cả 8 frames, reproject và merge → dense point cloud hơn
- Không cần đợi global alignment filter: dùng raw depth từ inference output

**6. Pair filtering bằng confidence overlap**
- Paper: có thể filter pairs trong scene graph bằng average confidence
- Hiện dùng `scene_graph: "complete"` (tốt cho 8 frames)
- Khi có >20 frames: nên dùng "swin" (sliding window) hoặc lọc bằng confidence

**7. UV unwrapping thay projection**
- Texture hiện dùng simple projection → seam artifacts
- Chuyển sang proper UV unwrapping

**8. Multi-scale face detection**
- Khi face nhỏ (60-90px), zoom-in vùng mặt từ frame trước → detect tốt hơn
- Adaptive blur threshold theo face size

### Định hướng dài hạn

**9. MASt3R thay DUSt3R**
- MASt3R (Matching And Stereo 3D Reconstruction) = DUSt3R + explicit point matching
- Cho depth chính xác hơn với face vì biết match points giữa các view
- API tương thích — implement `StereoModel` Protocol trong `dust3r_module/infer_pair.py`

**10. NeRF/3DGS fine-tuning**
- Sau mesh từ DUSt3R → dùng làm initialization cho NeRF hoặc 3D Gaussian Splatting
- Render photo-realistic ở bất kỳ góc nào
- Paper gợi ý: DUSt3R output → NeRF init đã được dùng trong nhiều paper follow-up

**11. Finetune DUSt3R trên face data**
- Paper train trên 8.5M pairs nhưng KHÔNG có face-specific data
- Face có đặc điểm riêng: symmetric, textureless skin, nhiều fine detail (mắt, môi, tóc)
- Finetune với face dataset (FaceScape, FFHQ-3D, Basel Face Model) → confidence map tốt hơn cho face
- Yêu cầu: GT depth maps từ face dataset (RGBD scanner)

**12. Khai thác scale normalization**
- Paper: z = norm(X^{1,1}, X^{2,1}) = average norm của tất cả valid points
- Reconstruction chỉ đúng đến unknown scale — cần reference object (điện thoại, khoảng cách biết trước) để calibrate scale tuyệt đối
- Cho face: dùng inter-pupillary distance (~63mm) làm scale reference

---

### [2026-07-03] — Rebuild single-video pipeline to Template Fusion

**Context**: User target changed from raw DUSt3R/Poisson output to a complete, detailed 3D face model from one video, especially for tiny face detections around 60px x 60px. The output should preserve overall face scale/ratio and be useful for identity-oriented inspection, while keeping DUSt3R replaceable.

**Architecture change**:

1. Added `pipeline.mode` config:
   - `template_fusion` = new default for single-video reconstruction.
   - `dust3r_poisson` = legacy DUSt3R point cloud + Open3D Poisson path.
2. Added `enhancement/face_enhancer.py`:
   - deterministic local enhancement for tiny crops: Lanczos resize, CLAHE, bilateral denoise, unsharp mask.
   - no cloud API and no hallucination-only dependency.
3. Added `face_template/face_model.py`:
   - deterministic canonical face template fallback with stable topology and mm-like relative scale.
   - future adapters can replace it with FLAME/MICA/DECA/EMOCA without changing the rest of the pipeline.
4. Added `fusion/geometry_fusion.py`:
   - normalizes DUSt3R point cloud into template space with PCA/bounding-box alignment.
   - updates template vertices via confidence-weighted nearest-neighbor residuals with displacement clamp.
   - creates a complete mesh even when the DUSt3R cloud is sparse.
5. Added `reconstruction/template_postprocess.py`:
   - saves `face_pointcloud_template_space.ply`, `face_mesh.obj`, `face_mesh.ply`, `face_mesh.glb`, `cameras.json`, and `quality_report.json`.
6. Added `evaluation/reconstruction_metrics.py`:
   - evaluates point count, mesh vertices/triangles, bbox ratio, depth/width ratio, template coverage, and warnings.

**Bug fixes included**:

- Fixed DUSt3R temporary image export for `SelectedFrame.image`: project images are BGR, so `_save_frames_to_disk()` now writes them directly instead of applying an RGB-to-BGR conversion.
- Fixed source image list passed to texture/postprocessing in `main.py`: selected face crops are already BGR.

**Design decision**:

- DUSt3R is now used as a geometry/depth prior for template fusion, not as the final face topology generator in the default single-video path.
- Camera projection texture after template fusion remains disabled by default because DUSt3R pose convention must be verified before projecting from DUSt3R camera space into normalized template space.
- The built-in template is not a replacement for FLAME/MICA. It is a robust production fallback that makes the project runnable and testable before integrating heavier face-model checkpoints.

**Expected quality behavior**:

- For tiny 60px face crops, the final mesh should be complete and face-shaped even when the DUSt3R point cloud is sparse.
- Regions with DUSt3R support are updated from observed geometry; unsupported regions remain template-prior geometry.
- `quality_report.json` must be inspected to distinguish observed geometry coverage from template-filled regions.

### [2026-07-03] — Real run evaluation and texture-detail fix

**Input video**: `data/videos/WIN_20260626_14_52_42_Pro.mp4`

**Run #1 output**: `data/output_template_run/`

- Result was technically complete but visually not detailed enough.
- `quality_report.json`: 695,161 template-space points, 4,032 vertices, 7,810 triangles, depth/width 0.426, template coverage 95.8%, status `ok`.
- Visual preview showed a smooth face template with nose/depth but weak recognizable eyes/mouth from the front.

**Fix after visual evaluation**:

1. `TemplateFusionPostProcessor` now applies canonical UV vertex colors from aligned/enhanced face crops by default.
2. `texture.use_aligned_crop_colors: true` and `texture.max_aligned_texture_frames: 12` added to config.
3. Template resolution increased from 72x56 to 96x72.
4. Template analytic relief improved for nose bridge, nostrils, brow ridge, eye sockets, eyelids, lip relief, and mouth crease.
5. `fusion.smoothing_iterations` changed from 1 to 0 to preserve template relief.

**Run #2 output**: `data/output_template_run_v2/` and copied into default `output/`

- `quality_report.json`: 695,161 template-space points, 6,912 vertices, 13,490 triangles, depth/width 0.482, template coverage 94.95%, status `ok`.
- `mesh_color_scatter.png` confirms the fused mesh now carries visible face details from the real aligned crop: hair, eyebrows, eyes, nose, lips, and skin-tone variation.
- Final files copied to `output/`: `face_mesh.obj`, `face_mesh.ply`, `face_mesh.glb`, `cameras.json`, `quality_report.json`, `face_pointcloud_template_space.ply`, `mesh_preview.png`, `mesh_color_scatter.png`.

**Assessment**:

- The output is now a complete, recognizable textured face mesh rather than a smooth generic shape.
- Geometry is still template-prior plus DUSt3R residuals, not a true FLAME/MICA identity fit. Next quality leap should use a real 3DMM/FLAME/MICA fitting backend and expression-aware optimization.

### [2026-07-03] - Blender texture visibility fix for template-fusion OBJ

**Context**: Visual inspection in Blender showed `data/output_template_run_v2/face_mesh.obj` as a smooth grey mask with noisy speckles. Eyes, mouth, face outline, and fine identity texture were not visible enough even though `mesh_color_scatter.png` confirmed aligned-crop colors existed on vertices.

**Root cause**:

- The template-fusion path exported OBJ through Open3D vertex colors only.
- Blender and many DCC tools do not display Open3D OBJ vertex colors reliably, and the result looked like noisy markings rather than a real face texture.
- The project needed a real UV-textured OBJ: `.obj` with `vt` coordinates, `.mtl`, and a PNG texture atlas.

**Implemented fix**:

1. `reconstruction/template_postprocess.py` now builds a canonical UV texture atlas from aligned/enhanced face crops using robust median blending and conservative detail enhancement.
2. The same module now exports Blender-friendly `face_mesh.obj`, `face_mesh.mtl`, and `face_mesh_texture.png`.
3. `config/config.yaml` adds `texture.save_uv_texture: true` as the default.
4. `tests/test_template_fusion.py` adds coverage that verifies UV OBJ export writes `vt`, `usemtl`, `map_Kd`, and the PNG texture.
5. `README.md` documents the new output files and config flag.

**Expected behavior**:

- Import `face_mesh.obj` into Blender with the adjacent `face_mesh.mtl` and `face_mesh_texture.png` in the same folder.
- The face should show aligned-crop appearance as a true texture instead of relying on vertex colors.

**Known limitation remains**:

- This fix improves visible facial details through texture export. It does not turn the current analytic template into a true person-specific FLAME/MICA/DECA geometry fit. A future identity-shape backend is still needed for deeper eye sockets, eyelid/lip geometry, and metric identity-level shape detail.

### [2026-07-03] - Blender import workflow fix

**Context**: User imported `.glb`, `.mtl`, `.obj`, and `.ply` files together in Blender and saw overlapping geometry: a grey face mask plus a dark horizontal point-cloud/mesh band across the eyes/forehead.

**Root cause**:

- `face_mesh.obj`, `face_mesh.ply`, and `face_mesh.glb` are alternative exports of the same reconstructed face, not files to import together.
- `face_pointcloud_template_space.ply` is a diagnostic DUSt3R/template-space point cloud and can include dense dark points from hair/background/crop artifacts. Importing it with the final mesh overlays those points on the face.
- `.mtl` is not imported manually; Blender reads it automatically when importing the OBJ if it is next to the OBJ.

**Implemented fix**:

1. `TemplateFusionPostProcessor` now creates `blender_import/` containing only `face_mesh.obj`, `face_mesh.mtl`, `face_mesh_texture.png`, and `IMPORT_IN_BLENDER.txt`.
2. README documents that Blender users should import only `blender_import/face_mesh.obj`.
3. `tests/test_template_fusion.py` verifies the Blender package is produced.

**Correct Blender workflow**:

- Import only `blender_import/face_mesh.obj`.
- Keep the adjacent `.mtl` and `.png` files in the same folder.
- Do not import `face_mesh.ply`, `face_mesh.glb`, or `face_pointcloud_template_space.ply` into the same scene unless debugging overlays intentionally.

### [2026-07-06] - Draft research: eKYC-style multi-observation face reconstruction

**Status**: research/design draft, pending user approval. No code changes.

**Problem restatement**:

- Input videos are not controlled eKYC captures. They can contain many people, tiny faces around 60x60 px, blur, occlusion, changing viewpoints, and discontinuous appearances of the same person.
- The project should not reconstruct a final mesh independently from each frame. It should group observations by identity and gradually improve one canonical 3D face model from all usable observations.

**Current architecture assessment**:

- Keep: `VideoLoader`, `FrameExtractor`, `FaceDetector`, `FaceAligner`, `FaceEnhancer`, DUSt3R wrappers, template-fusion fallback, texture export, and quality-report infrastructure.
- Change: `FaceTracker` must become multi-identity tracklet/re-ID graph logic; `FrameSelector` must become coverage-aware per identity; `FaceGeometryFuser` must become a persistent per-vertex/region observation accumulator; `main.py` should orchestrate per-identity reconstruction rather than a single largest face.
- Demote/remove from production path: raw DUSt3R point cloud + Open3D Poisson as the final face mesh. Keep it as diagnostic or research baseline only.
- Important technical risk: DUSt3R geometry should not depend only on affine-aligned face crops, because affine canonicalization can remove true projective viewpoint evidence. Use aligned crops for texture/identity/landmarks, but preserve projective ROI crops and transforms for geometry.

**Recommended target pipeline**:

```text
Video(s)
  -> frame sampling / region metadata
  -> multi-face detection + short tracklets
  -> identity graph / Re-ID / motion-region constraints
  -> per-identity observation store
  -> quality, pose, occlusion, visibility, face-size scoring
  -> optional tracklet-level multi-frame SR
  -> coverage-aware keyframe selection
  -> FLAME/MICA/DECA/3DDFA/MediaPipe pose-expression fitting
  -> DUSt3R/MASt3R/VGGT depth-camera prior on selected projective crops
  -> canonical neutral mesh fusion with per-vertex confidence
  -> mesh refinement + UV texture fusion
  -> per-identity quality report with observed-vs-prior coverage
```

**Geometry fusion design**:

- Maintain a canonical neutral face state per identity: base vertices, normals, semantic regions, per-vertex residual, confidence, variance, visibility count, source-frame list, and texture samples.
- For each usable frame, estimate pose/expression/jaw, visibility, occlusion, and model/depth confidence. Convert observed geometry into canonical neutral space before updating identity geometry.
- Update vertices with robust confidence-weighted residuals, primarily along the vertex normal and only weakly in tangent directions. Reject outliers by distance, view angle, temporal inconsistency, occlusion masks, and local-neighborhood disagreement.
- Confidence should increase only when multiple consistent observations support the same region. Inconsistent observations increase variance and reduce update weight instead of being averaged blindly.
- Final mesh refinement should solve a regularized optimization over template vertices or FLAME/displacement parameters: data term + Laplacian/ARAP smoothness + face-model prior + optional symmetry + expression-neutral constraints.

**Small-face policy**:

- 60x60 px is enough for coarse pose/identity hints and some texture when many frames agree, but it is not enough for true person-specific fine geometry. The system must explicitly report which mesh regions are observed and which are template-prior filled.
- Prefer tracklet-level multi-frame/video super-resolution after identity grouping and temporal stabilization. Avoid using generative face restoration as geometry evidence because it can hallucinate identity details.
- Use face restoration only as an optional texture/landmark aid with a low-trust provenance flag, not as ground-truth geometry.

**Model direction**:

- First production target: FLAME canonical topology + MICA neutral identity initialization + 3DDFA-V2 or MediaPipe for fast pose/landmarks + optional DECA/EMOCA for expression/detail priors.
- Use DUSt3R as geometry/camera prior, not final topology. Prefer MASt3R for better correspondences when integrated; evaluate VGGT as a later backend for multi-view camera/depth/point-track prediction.
- Keep backend adapters replaceable so the pipeline is independent of DUSt3R, MASt3R, VGGT, FLAME, or any single face model.

**Implementation pass #1**:

- Added `docs/ekyc_style_reconstruction_plan.md` to store the staged implementation plan outside chat history.
- Added `observations/face_observation.py` for rich per-frame face evidence: bbox, crops, landmarks, embedding, pose, quality, occlusion/visibility proxies, region ID, provenance, and assigned identity.
- Added `identity/observation_store.py` for multi-identity grouping. It uses embedding similarity when available and only falls back to IoU/temporal matching when embeddings are unavailable, avoiding bbox-only overrides when embeddings disagree.
- Added `video/coverage_selector.py` for per-identity coverage-aware observation selection across frontal, yaw-left, yaw-right, upper-face, and lower-face evidence.
- Added `fusion/identity_geometry_state.py` as a persistent per-vertex identity geometry state with confidence, variance, visibility count, last updated frame, source observation ID, and coarse semantic regions.
- Added `tests/test_identity_observations.py` covering observation metadata, identity association, IoU fallback, coverage-aware selection, and geometry-state updates.
- The current CLI path is not switched yet. These modules are the integration foundation for replacing the single-largest-face tracker flow safely in a later pass.

### [2026-07-06] - MICA backend adapter for identity-shape template

**Context**: User feedback after inspecting rendered output: the analytic
template-fusion mesh is still not close enough to an identity-grade 3D face.
The requested direction is to use MICA as the face model backend.

**Implemented architecture change**:

1. Added `face_template/mica_adapter.py`:
   - wraps the official external `Zielon/MICA` repo through `demo.py`;
   - validates `MICA_ROOT`/`face_model.mica.root`, `mica.tar`, and FLAME2020;
   - writes selected aligned crops into a MICA input folder;
   - loads generated `mesh.obj` or `mesh.ply` files with `trimesh`;
   - aggregates multiple MICA outputs by vertex-wise median;
   - returns a `CanonicalFaceTemplate`, preserving the existing fusion boundary.
2. Added `face_model` config:
   - `backend: analytic | mica`;
   - `face_model.mica.root`;
   - `face_model.mica.checkpoint_path`;
   - `face_model.mica.python_executable`;
   - `face_model.mica.max_input_frames`;
   - `face_model.mica.timeout_sec`;
   - `face_model.mica.keep_workdir`;
   - `face_model.mica.fallback_to_analytic`.
3. Updated `TemplateFusionPostProcessor` to choose the face-model backend before
   DUSt3R residual fusion.
4. Kept `main.py` config-driven: MICA is not hard-coded into orchestration.
5. Added tests for MICA mesh loading and analytic fallback behavior.

**Important production note**:

- MICA is an external runtime dependency and cannot run until the local MICA
  repo, `mica.tar`, and FLAME2020 assets are installed.
- For production validation, set `fallback_to_analytic: false` so missing MICA
  assets fail loudly instead of silently returning the analytic template.
- MICA improves the neutral identity-shape prior, but it does not recover true
  fine-grained banking-grade geometry from uncontrolled 60x60 pixel faces by
  itself. The project still needs per-identity multi-observation selection,
  pose/expression normalization, region-level geometry fusion, and explicit
  observed-vs-prior quality reporting.

**Expected role of MICA in the target eKYC-style pipeline**:

```text
identity observations
  -> coverage-aware crop selection
  -> MICA neutral identity shape
  -> DUSt3R/MASt3R depth residuals in canonical space
  -> confidence-weighted identity geometry fusion
  -> UV texture fusion and quality report
```
