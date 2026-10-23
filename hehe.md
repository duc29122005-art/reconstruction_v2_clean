Dưới đây là list lệnh chạy từ repo/worktree hiện tại để tạo lại output geometry Stage 13 mới nhất, tức 15 clay renders neutral/happy/sad × 5 views, với up/down đã sửa đúng.
cd D:\congviec\reconstruction_v2_stage10_clean

$Python = "C:\Users\Admin\AppData\Local\Programs\Python\Python310\python.exe"

& $Python -m py_compile `
  scripts\run_stage12_17_visual_packages.py `
  scripts\run_stage_local_pipeline.py

& $Python scripts\run_stage_local_pipeline.py `
  --from-stage 12_emotion_presets `
  --through-stage 13_rendering `
  --reuse-package-root output\real_visual_run\packages\real_visual_run `
  --output-root output\real_geometry_run `
  --run-id real_geometry_run `
  --package-version v008 `
  --replace-existing
Mở thành quả chính:
Start-Process "output\real_geometry_run\packages\real_geometry_run\13_rendering\v008\previews\stage12_13_15_render_grid.png"

Start-Process "output\real_geometry_run\packages\real_geometry_run\13_rendering\v008\report.html"
Thư mục 15 ảnh render cuối:
explorer "output\real_geometry_run\packages\real_geometry_run\13_rendering\v008\outputs\canonical_views"
Kiểm tra nhanh số ảnh:
(Get-ChildItem `
  "output\real_geometry_run\packages\real_geometry_run\13_rendering\v008\outputs\canonical_views" `
  -Recurse `
  -Filter *.png | Measure-Object).Count
Kết quả đúng phải là:
15
Kiểm test sau khi chạy:
rtk pytest tests\real_workers\test_stage13_controlled_render.py -q
rtk pytest -q
Nếu test làm bẩn PNG fixture:
git restore -- data/frames/test_video_frame*.png