from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_BREAK
from docx.shared import Inches, Pt


OUTPUT = Path("docs/bao_cao_luong_du_lieu_pipeline_stage01_17_ban_de_doc.docx")


def set_document_layout(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Inches(0.6)
    section.bottom_margin = Inches(0.6)
    section.left_margin = Inches(0.65)
    section.right_margin = Inches(0.65)
    styles = document.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(11)
    styles["Heading 1"].font.name = "Arial"
    styles["Heading 2"].font.name = "Arial"


def add_lines(document: Document, lines: list[str], *, font_size: float = 10.0) -> None:
    paragraph = document.add_paragraph()
    for index, line in enumerate(lines):
        run = paragraph.add_run(line)
        run.font.name = "Consolas"
        run.font.size = Pt(font_size)
        if index != len(lines) - 1:
            run.add_break(WD_BREAK.LINE)


def add_bullets(document: Document, items: list[str]) -> None:
    for item in items:
        document.add_paragraph(item, style="List Bullet")


def add_stage(
    document: Document,
    stage: str,
    title: str,
    *,
    input_: str,
    processing: str,
    output: str,
    model: str,
    purpose: str,
) -> None:
    document.add_heading(f"{stage} - {title}", level=2)
    add_bullets(
        document,
        [
            f"Input: {input_}",
            f"Xử lý: {processing}",
            f"Output: {output}",
            f"Model/thuật toán: {model}",
            f"Tác dụng: {purpose}",
        ],
    )


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document = Document()
    set_document_layout(document)

    document.add_heading("Báo Cáo Luồng Dữ Liệu Pipeline Stage 01-17", level=0)
    document.add_paragraph(
        "Tài liệu này mô tả cách dữ liệu đi qua project, tác dụng của từng stage, "
        "các model chính được sử dụng, và công thức tạo ảnh happy/sad từ neutral."
    )

    document.add_heading("1. Lệnh Chạy Project", level=1)
    document.add_paragraph("Cài môi trường:")
    add_lines(
        document,
        [
            r"cd D:\congviec\reconstruction_v2_stage10_clean",
            "conda create -n face3d python=3.10",
            "conda activate face3d",
            "pip install torch torchvision --index-url",
            "  https://download.pytorch.org/whl/cu121",
            "pip install -r requirements.txt",
        ],
    )
    document.add_paragraph("Chạy pipeline deterministic Stage 01-17:")
    add_lines(document, ["python scripts\\run_deterministic_core_pipeline.py --clean"])
    document.add_paragraph("Chạy real video Stage 01-17:")
    add_lines(
        document,
        [
            '$Python = "C:\\Users\\Admin\\AppData\\Local\\Programs\\Python\\Python310\\python.exe"',
            '$env:OPENCV_FFMPEG_CAPTURE_OPTIONS = "threads;1"',
            "& $Python scripts\\run_real_video_stage01_17.py `",
            "  --video data\\videos\\classroom_input_h264.mp4 `",
            "  --output-root output\\real_video_stage01_17 `",
            "  --run-id real_video_stage01_17 `",
            "  --clean",
        ],
    )
    document.add_paragraph("Chạy real video chỉ tới Stage 13 render dataset:")
    add_lines(
        document,
        [
            "& $Python scripts\\run_real_video_stage01_13_dataset.py `",
            "  --video data\\videos\\classroom_input_h264.mp4 `",
            "  --output-root output\\real_video_stage01_13_dataset `",
            "  --run-id real_video_stage01_13_dataset `",
            "  --clean",
        ],
    )

    document.add_heading("2. Sơ Đồ Tổng Quan", level=1)
    add_lines(
        document,
        [
            "Video classroom",
            "  -> 01_video_index",
            "  -> 02_detection",
            "  -> 03_tracking / identity grouping",
            "  -> 04_context_crops",
            "  -> 05_quality_selection",
            "  -> 06_original_branch",
            "  -> 07_enhancement",
            "  -> 08_canonical_shape",
            "  -> 09_temporal_fitting",
            "  -> 10_expression_refinement",
            "  -> 11_neutral_rig",
            "  -> 12_emotion_presets",
            "  -> 13_rendering",
            "  -> 14_compositing",
            "  -> 15_domain_degradation",
            "  -> 16_quality_gate",
            "  -> 17_dataset",
        ],
    )

    document.add_heading("3. Sơ Đồ Dữ Liệu", level=1)
    add_lines(
        document,
        [
            "Video",
            "  -> frames",
            "  -> detections + landmarks + embeddings",
            "  -> tracklets / identities",
            "  -> face crops + context crops + masks",
            "  -> selected high-quality frames",
            "  -> original evidence: landmark, pose, confidence, motion",
            "  -> enhanced evidence",
            "  -> canonical 3D shape",
            "  -> temporal expression / jaw / head pose / camera",
            "  -> refined expression",
            "  -> neutral rig",
            "  -> emotion deltas",
            "  -> rendered images",
            "  -> composite classroom images",
            "  -> degraded classroom-camera images",
            "  -> accepted / rejected / uncertain samples",
            "  -> train / val / test / quarantine dataset",
        ],
    )

    document.add_heading("4. Tác Dụng Từng Stage", level=1)
    stages = [
        ("01", "Video Index", "Video", "Đọc metadata, FPS, resolution, duration; extract frame.", "video_metadata.json, frame_index, frames/", "OpenCV, FFmpeg", "Biến video thành chuỗi frame có index rõ ràng."),
        ("02", "Face Detection", "Frames", "Detect mặt, lấy bounding box, landmark 5 điểm, embedding.", "detections, face_crops_raw, embeddings, overlays", "InsightFace buffalo_l, SCRFD, ONNXRuntime", "Tìm mặt và tạo đặc trưng nhận diện ban đầu."),
        ("03", "Tracking / Identity Grouping", "Detections, embeddings", "Nối detection qua thời gian và gom theo identity.", "tracklets, tracks.parquet, track_summary", "BoT-SORT style tracker, InsightFace embedding", "Biết frame nào thuộc cùng một người."),
        ("04", "Context Crops", "Tracklets, frame gốc", "Cắt face crop, context crop và mask.", "face_crops, context_crops, masks", "Crop geometry, mask generator optional", "Chuẩn bị ảnh mặt và bối cảnh lớp học."),
        ("05", "Quality Selection", "Crop metadata", "Chấm blur, size, score, pose; chọn frame tốt.", "quality_scores, selected_frames, pose report", "Quality heuristics, OFIQ/Efficient-FIQA optional", "Loại frame xấu và giữ pose coverage."),
        ("06", "Original Evidence", "Selected frames", "Lấy landmark, pose, flow, confidence từ dữ liệu gốc.", "landmarks, flow, pose, original_evidence", "Landmark tracker, optical flow, head pose", "Giữ bằng chứng trung thực chưa generative."),
        ("07", "Enhancement", "Selected frames, original evidence", "Tăng chất lượng crop và kiểm tra drift.", "enhanced_tracklets, comparison grids, report", "Deterministic enhancement; RealBasicVSR/CodeFormer optional", "Làm crop rõ hơn nhưng không đổi identity/biểu cảm."),
        ("08", "Canonical Shape", "Original/enhanced evidence", "Ước lượng shape 3D canonical của identity.", "shape_coefficients, vertices, topology, uncertainty", "DECA/FLAME hoặc deterministic FLAME contract", "Tạo hình dạng mặt 3D nền của người đó."),
        ("09", "Temporal Fitting", "Canonical shape, evidence", "Fit expression, jaw, head pose, camera theo từng frame.", "expression, jaw_pose, head_pose, camera, confidence", "DECA temporal fit hoặc deterministic fitting", "Biết mỗi frame đang biểu cảm và pose như thế nào."),
        ("10", "Expression Refinement", "Temporal expression", "Làm mượt expression và rollback frame không tin cậy.", "effective_refined_expression, rollback_mask", "Temporal smoothing hoặc deterministic refiner", "Giảm nhảy biểu cảm bất thường."),
        ("11", "Neutral Rig", "Shape, refined expression", "Lấy median từ frame usable để tạo neutral expression.", "neutral_expression, neutral_jaw_pose, rig descriptor", "Neutral rig builder / FLAME rig logic", "Tạo trạng thái trung tính làm gốc cho emotion."),
        ("12", "Emotion Presets", "Neutral rig", "Tạo delta cho neutral, happy và sad.", "happy/sad expression delta, jaw delta, preset JSON", "AU rules, deterministic preset adapter", "Sinh tham số biểu cảm từ neutral."),
        ("13", "Controlled Rendering", "Neutral rig, emotion presets", "Render neutral/happy/sad theo 5 góc nhìn.", "renders/exact/.../rgb.png, alpha, depth, normal", "Deterministic renderer; PyTorch3D/nvdiffrast optional", "Tạo dataset ảnh render Stage 13."),
        ("14", "Compositing", "Render, context crop", "Ghép mặt render vào bối cảnh classroom.", "composites, alpha masks, blend masks", "Landmark alignment, color matching, mask feathering", "Tạo ảnh có context thật hơn."),
        ("15", "Domain Degradation", "Composite images", "Giả lập blur, noise, compression, scale artifact.", "degraded images, degradation manifests", "Camera domain degradation", "Đưa ảnh synthetic về domain camera lớp học."),
        ("16", "Quality Gate", "Degraded images", "Chấm quality và phân loại accept/uncertain/reject.", "quality decisions, accepted/rejected/uncertain", "Quality teacher/gate", "Chặn sample lỗi trước khi vào dataset."),
        ("17", "Dataset Assembly", "Quality decisions", "Đóng gói train/val/test/quarantine và manifest.", "dataset_manifest, rows, split, gallery", "Identity-disjoint splitter", "Tạo dataset cuối có lineage và split rõ ràng."),
    ]
    for row in stages:
        add_stage(
            document,
            row[0],
            row[1],
            input_=row[2],
            processing=row[3],
            output=row[4],
            model=row[5],
            purpose=row[6],
        )

    document.add_heading("5. Các Model Chính", level=1)
    add_bullets(
        document,
        [
            "InsightFace buffalo_l: dùng ở Stage 02 để detect mặt, landmark và embedding nhận diện.",
            "SCRFD: detector mặt trong InsightFace, tạo bounding box và keypoints.",
            "BoT-SORT style tracker: nối các detection qua thời gian thành tracklet.",
            "DECA/FLAME: dùng ở Stage 08-09 để lấy shape identity, expression, jaw, pose và camera.",
            "Temporal smoothing: dùng ở Stage 10 để làm mượt biểu cảm theo chuỗi frame hợp lệ.",
            "AU rules / emotion preset adapter: dùng ở Stage 12 để tạo delta happy/sad từ neutral.",
            "Renderer: dùng ở Stage 13 để render ảnh RGB, alpha, depth và normal.",
            "Camera degradation: dùng ở Stage 15 để mô phỏng domain camera lớp học.",
            "Quality gate: dùng ở Stage 16 để accept/reject sample trước khi đóng gói dataset.",
        ],
    )

    document.add_heading("6. Công Thức Tạo Happy/Sad Từ Neutral", level=1)
    document.add_paragraph(
        "Happy và sad được tạo ở Stage 12 bằng cách cộng delta expression và delta jaw vào neutral rig từ Stage 11."
    )
    add_lines(
        document,
        [
            "Gọi:",
            "E_neutral = neutral_expression",
            "J_neutral = neutral_jaw_pose",
            "",
            "Công thức tổng quát:",
            "E_emotion = E_neutral + Delta_E_emotion * intensity",
            "J_emotion = J_neutral + Delta_J_emotion * intensity",
            "",
            "Trong code hiện tại:",
            "intensity mặc định = 1.0",
            "khoảng intensity = [0.0, 1.0]",
        ],
    )

    document.add_heading("6.1 Neutral", level=2)
    add_lines(
        document,
        [
            "Delta_E_neutral = [0, 0, 0, ..., 0]",
            "Delta_J_neutral = [0, 0, 0]",
            "",
            "E_neutral_final = E_neutral",
            "J_neutral_final = J_neutral",
        ],
    )

    document.add_heading("6.2 Happy", level=2)
    add_lines(
        document,
        [
            "Delta_E_happy[0] = +0.12",
            "Delta_E_happy[1] = +0.08",
            "  nếu expression_dimension > 1",
            "Delta_J_happy = [+0.02, 0.0, 0.0]",
            "",
            "E_happy[0] = E_neutral[0] + 0.12",
            "E_happy[1] = E_neutral[1] + 0.08",
            "E_happy[i] = E_neutral[i] với các i còn lại",
            "",
            "J_happy[0] = J_neutral[0] + 0.02",
            "J_happy[1] = J_neutral[1]",
            "J_happy[2] = J_neutral[2]",
            "",
            "AU composition: AU6 + AU12 + AU25",
            "AU6  = má/mắt cười",
            "AU12 = kéo khóe miệng lên",
            "AU25 = mở môi nhẹ",
        ],
    )

    document.add_heading("6.3 Sad", level=2)
    add_lines(
        document,
        [
            "Delta_E_sad[1] = -0.08",
            "  nếu expression_dimension > 1",
            "Delta_E_sad[2] = +0.06",
            "  nếu expression_dimension > 2",
            "Delta_J_sad = [0.0, 0.0, 0.0]",
            "",
            "E_sad[1] = E_neutral[1] - 0.08",
            "E_sad[2] = E_neutral[2] + 0.06",
            "E_sad[i] = E_neutral[i] với các i còn lại",
            "",
            "J_sad = J_neutral",
            "",
            "AU composition: AU1 + AU4 + AU15 + AU17",
            "AU1  = nâng lông mày trong",
            "AU4  = cau/kéo lông mày",
            "AU15 = kéo khóe miệng xuống",
            "AU17 = nâng cằm",
        ],
    )

    document.add_heading("7. Stage 13 Tạo Dataset Ảnh", level=1)
    add_lines(
        document,
        [
            "Emotion:",
            "- neutral",
            "- happy",
            "- sad",
            "",
            "View:",
            "- front",
            "- right_15",
            "- left_15",
            "- up_15",
            "- down_15",
            "",
            "Tổng số ảnh:",
            "3 emotions x 5 views = 15 ảnh",
            "",
            "Ví dụ output:",
            "renders/exact/neutral/front/rgb.png",
            "renders/exact/happy/front/rgb.png",
            "renders/exact/sad/front/rgb.png",
        ],
    )

    document.add_heading("8. Kết Luận", level=1)
    document.add_paragraph(
        "Luồng chính là: video -> detect/track identity -> crop và chọn frame tốt -> dựng canonical 3D face -> "
        "fit expression theo thời gian -> tạo neutral rig -> cộng emotion delta để có happy/sad -> render ảnh "
        "Stage 13. Nếu cần dataset cuối đầy đủ thì tiếp tục ghép context, degrade camera, quality gate và đóng gói Stage 17."
    )

    document.save(OUTPUT)
    print(OUTPUT.resolve())


if __name__ == "__main__":
    main()
