cd D:\congviec\reconstruction_v2_stage10_clean

# Tạo env
conda create -n face3d python=3.10
conda activate face3d

# Cài PyTorch CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Cài dependency còn lại
pip install -r requirements.txt

Chạy pipeline deterministic Stage 01-17: 
python scripts\run_deterministic_core_pipeline.py --clean

demo video nhỏ:
python scripts\run_deterministic_core_pipeline.py `
  --output-root output\core_stage01_17_demo `
  --run-id core_stage01_17_demo `
  --demo-video `
  --clean

Chạy real video Stage 01-17, dùng InsightFace + DECA:
$Python = "C:\Users\Admin\AppData\Local\Programs\Python\Python310\python.exe"
$env:OPENCV_FFMPEG_CAPTURE_OPTIONS = "threads;1"

& $Python scripts\run_real_video_stage01_17.py `
  --video data\videos\classroom_input_h264.mp4 `
  --output-root output\real_video_stage01_17 `
  --run-id real_video_stage01_17 `
  --clean

Chạy real video chỉ tới Stage 13 render dataset:
& $Python scripts\run_real_video_stage01_13_dataset.py `
  --video data\videos\classroom_input_h264.mp4 `
  --output-root output\real_video_stage01_13_dataset `
  --run-id real_video_stage01_13_dataset `
  --clean

Chạy pipeline reconstruction cũ:
python main.py --video data\videos\classroom_input_h264.mp4
python main.py --video data\videos\classroom_input_h264.mp4 --device cpu --no-viewer
python main.py --video1 cam1.mp4 --video2 cam2.mp4

Video
-> 01_video_index
-> 02_detection
-> 03_tracking
-> 04_context_crops
-> 05_quality_selection
-> 06_original_branch
-> 07_enhancement
-> 08_canonical_shape
-> 09_temporal_fitting
-> 10_expression_refinement
-> 11_neutral_rig
-> 12_emotion_presets
-> 13_rendering
-> 14_compositing
-> 15_domain_degradation
-> 16_quality_gate
-> 17_dataset