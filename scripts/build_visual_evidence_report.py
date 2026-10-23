from __future__ import annotations

import html
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = REPO_ROOT / "output" / "stage02_03_appearance_probe" / "packages" / "stage02_03_appearance_probe"
REPORT_ROOT = REPO_ROOT / "output" / "visual_evidence_report"
ASSET_ROOT = REPORT_ROOT / "assets"
VIDEO_PATH = REPO_ROOT / "data" / "videos" / "classroom_input_h264.mp4"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rel(path: Path) -> str:
    return path.relative_to(REPORT_ROOT).as_posix()


def copy_asset(path: Path, target_name: str | None = None) -> Path | None:
    if not path.exists():
        return None
    ASSET_ROOT.mkdir(parents=True, exist_ok=True)
    target = ASSET_ROOT / (target_name or path.name)
    shutil.copy2(path, target)
    return target


def draw_stage02_evidence() -> tuple[Path, Path, list[int], dict[int, int]]:
    detections = read_jsonl(RUN_ROOT / "02_detection" / "v001" / "detections" / "detections.jsonl")
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for row in detections:
        timestamp = float(row.get("timestamp_seconds", 0.0))
        if timestamp <= 60.0:
            by_frame[int(row["frame_index"])].append(row)
    frame_indices = sorted(by_frame)
    counts = {idx: len(rows) for idx, rows in by_frame.items()}

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    ASSET_ROOT.mkdir(parents=True, exist_ok=True)
    video_out = ASSET_ROOT / "stage02_detection_boxes_first_minute.mp4"
    sheet_out = ASSET_ROOT / "stage02_detection_contact_sheet.jpg"
    writer = None
    sheet_images: list[np.ndarray] = []

    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        frame = _draw_detections(frame, idx, by_frame[idx])
        display = _fit_width(frame, 1280)
        if writer is None:
            height, width = display.shape[:2]
            writer = cv2.VideoWriter(
                str(video_out),
                cv2.VideoWriter_fourcc(*"mp4v"),
                5.0,
                (width, height),
            )
        writer.write(display)
        thumb = _fit_width(frame, 360)
        sheet_images.append(thumb)
    cap.release()
    if writer is not None:
        writer.release()

    if sheet_images:
        sheet = _contact_sheet(sheet_images, cols=5, pad=10)
        cv2.imwrite(str(sheet_out), sheet)
    else:
        sheet_out.write_text("No Stage 02 detections found.", encoding="utf-8")
    return video_out, sheet_out, frame_indices, counts


def _draw_detections(frame: np.ndarray, frame_index: int, detections: list[dict]) -> np.ndarray:
    output = frame.copy()
    for det_idx, row in enumerate(detections):
        x1, y1, x2, y2 = [int(round(float(v))) for v in row["bbox_xyxy"]]
        color = _color(det_idx)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 3)
        label = f"{det_idx + 1}: {float(row.get('detection_score', 0.0)):.2f}"
        cv2.putText(output, label, (x1, max(30, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
        for point in row.get("landmarks_5_xy", []):
            px, py = int(round(float(point[0]))), int(round(float(point[1])))
            cv2.circle(output, (px, py), 4, (0, 255, 255), -1, cv2.LINE_AA)
    timestamp = detections[0].get("timestamp_seconds", 0.0) if detections else 0.0
    banner = f"Stage 02 Detection | frame {frame_index} | t={float(timestamp):.2f}s | faces={len(detections)}"
    cv2.rectangle(output, (20, 20), (min(output.shape[1] - 20, 980), 78), (0, 0, 0), -1)
    cv2.putText(output, banner, (36, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return output


def _fit_width(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w == width:
        return image
    scale = width / float(w)
    return cv2.resize(image, (width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def _contact_sheet(images: list[np.ndarray], cols: int, pad: int) -> np.ndarray:
    rows = int(np.ceil(len(images) / cols))
    max_h = max(img.shape[0] for img in images)
    max_w = max(img.shape[1] for img in images)
    canvas = np.full((rows * max_h + (rows + 1) * pad, cols * max_w + (cols + 1) * pad, 3), 245, dtype=np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        y = pad + r * (max_h + pad)
        x = pad + c * (max_w + pad)
        canvas[y : y + img.shape[0], x : x + img.shape[1]] = img
    return canvas


def _color(index: int) -> tuple[int, int, int]:
    colors = ((0, 255, 0), (0, 180, 255), (255, 80, 80), (255, 0, 255), (80, 255, 255), (255, 180, 0))
    return colors[index % len(colors)]


def stage13_examples() -> list[tuple[str, Path]]:
    base = RUN_ROOT / "13_rendering_dataset" / "v011" / "images"
    identities = sorted([p for p in base.iterdir() if p.is_dir()])[:3]
    examples: list[tuple[str, Path]] = []
    for identity in identities:
        wanted = [
            identity / "neutral" / "neutral_front.png",
            identity / "happy" / "happy_i1.0_front.png",
            identity / "sad" / "sad_i1.0_front.png",
            identity / "happy" / "happy_i1.0_left_15.png",
            identity / "sad" / "sad_i1.0_right_15.png",
        ]
        for src in wanted:
            copied = copy_asset(src, f"stage13_{identity.name}_{src.parent.name}_{src.name}")
            if copied:
                examples.append((f"{identity.name} / {src.parent.name} / {src.stem}", copied))
    return examples


def build_image_sequence_video(
    images: list[tuple[str, Path]],
    output: Path,
    *,
    fps: float = 1.0,
    size: tuple[int, int] = (960, 720),
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open video writer: {output}")
    for title, path in images:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        frame = _letterbox(img, size)
        cv2.rectangle(frame, (0, 0), (size[0], 56), (0, 0, 0), -1)
        cv2.putText(frame, title[:95], (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        for _ in range(max(1, int(round(fps)))):
            writer.write(frame)
    writer.release()
    return output


def _letterbox(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    target_w, target_h = size
    h, w = img.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target_h, target_w, 3), 238, dtype=np.uint8)
    x = (target_w - new_w) // 2
    y = (target_h - new_h) // 2
    canvas[y : y + new_h, x : x + new_w] = resized
    return canvas


def stage13_video_sources() -> list[tuple[str, Path]]:
    base = RUN_ROOT / "13_rendering_dataset" / "v011" / "images"
    sources: list[tuple[str, Path]] = []
    for identity in sorted([p for p in base.iterdir() if p.is_dir()])[:6]:
        for src in [
            identity / "neutral" / "neutral_front.png",
            identity / "happy" / "happy_i0.5_front.png",
            identity / "happy" / "happy_i1.0_front.png",
            identity / "happy" / "happy_i1.5_front.png",
            identity / "sad" / "sad_i0.5_front.png",
            identity / "sad" / "sad_i1.0_front.png",
            identity / "sad" / "sad_i1.5_front.png",
        ]:
            if src.exists():
                sources.append((f"Stage 13 | {identity.name} | {src.parent.name} | {src.stem}", src))
    return sources


def neutral_audit_examples() -> list[tuple[str, Path]]:
    base = REPO_ROOT / "output" / "stage02_03_appearance_probe" / "neutral_mouth_audit_v002" / "reports" / "neutral_mouth_ablation"
    examples: list[tuple[str, Path]] = []
    for identity in sorted([p for p in base.iterdir() if p.is_dir()])[:4]:
        for name in ("clay_grid.png", "wireframe_grid.png", "depth_grid.png"):
            copied = copy_asset(identity / name, f"audit_{identity.name}_{name}")
            if copied:
                examples.append((f"{identity.name} / {name}", copied))
    overview = copy_asset(
        REPO_ROOT / "output" / "stage02_03_appearance_probe" / "neutral_mouth_audit_v002" / "neutral_mouth_ablation_all_identities.png",
        "neutral_mouth_ablation_all_identities.png",
    )
    if overview:
        examples.insert(0, ("Tổng hợp neutral mouth audit", overview))
    return examples


def neutral_audit_video_sources() -> list[tuple[str, Path]]:
    base = REPO_ROOT / "output" / "stage02_03_appearance_probe" / "neutral_mouth_audit_v002" / "reports" / "neutral_mouth_ablation"
    sources: list[tuple[str, Path]] = []
    for identity in sorted([p for p in base.iterdir() if p.is_dir()])[:8]:
        for name in ("clay_grid.png", "wireframe_grid.png", "depth_grid.png"):
            src = identity / name
            if src.exists():
                sources.append((f"Neutral audit | {identity.name} | {name}", src))
    return sources


def metric_summary() -> dict[str, object]:
    m01 = read_json(RUN_ROOT / "01_video_index" / "v001" / "metrics.json")
    m02 = read_json(RUN_ROOT / "02_detection" / "v001" / "metrics.json")
    m03 = read_json(RUN_ROOT / "03_tracking" / "v004" / "metrics" / "tracking_summary.json")
    m05 = read_json(RUN_ROOT / "05_quality_selection" / "v001" / "metrics" / "stage_selection_summary.json")
    stage13_rows = read_jsonl(RUN_ROOT / "13_rendering_dataset" / "v011" / "manifests" / "stage13_dataset_rows.jsonl")
    return {
        "video_frames": m01["frame_count"],
        "video_fps_est": round(1.0 / 0.040005, 3),
        "stage02_frames_processed": m02["frames_processed"],
        "stage02_detections": m02["detection_count"],
        "stage02_avg_faces_per_frame": round(m02["detection_count"] / m02["frames_processed"], 2),
        "stage03_identity_candidates": m03["identity_candidate_count"],
        "stage03_tracklets": m03["tracklet_count"],
        "stage05_selected": m05["reconstruction_selected_count"],
        "stage05_candidates": m05["candidate_count"],
        "stage13_rows": len(stage13_rows),
        "stage13_emotions": dict(Counter(row.get("emotion") for row in stage13_rows)),
        "stage13_views": dict(Counter(row.get("view") for row in stage13_rows)),
    }


def build_html(
    stage02_video: Path,
    stage13_video: Path,
    audit_video: Path,
    frame_indices: list[int],
    frame_counts: dict[int, int],
) -> Path:
    metrics = metric_summary()
    stage13 = stage13_examples()
    audits = neutral_audit_examples()
    report = REPORT_ROOT / "index.html"
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    timeline_rows = "\n".join(
        f"<tr><td>{idx}</td><td>{idx / 24.997:.2f}s</td><td>{frame_counts[idx]}</td></tr>"
        for idx in frame_indices[:80]
    )
    stage13_cards = "\n".join(image_card(title, path) for title, path in stage13)
    audit_cards = "\n".join(image_card(title, path) for title, path in audits)

    html_text = f"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Minh chứng trực quan pipeline</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 0; background: #f6f7f9; color: #17202a; }}
    header {{ background: #111827; color: white; padding: 24px 32px; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 24px; }}
    section {{ background: white; margin: 0 0 22px; padding: 20px; border: 1px solid #d9dee7; }}
    h1, h2 {{ margin-top: 0; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; }}
    .metric {{ border: 1px solid #e2e8f0; padding: 12px; background: #fbfdff; }}
    .metric b {{ display: block; font-size: 22px; margin-top: 6px; }}
    img, video {{ max-width: 100%; border: 1px solid #cbd5e1; background: #111; }}
    figure {{ margin: 0; }}
    figcaption {{ font-size: 13px; margin-top: 6px; color: #475569; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
    th, td {{ border: 1px solid #d6dce6; padding: 8px; text-align: left; }}
    th {{ background: #edf2f7; }}
    code {{ background: #eef2f7; padding: 2px 5px; }}
  </style>
</head>
<body>
<header>
  <h1>Minh chứng trực quan pipeline Stage 01-13</h1>
  <p>Run: <code>stage02_03_appearance_probe</code>. File này gom các bằng chứng có thể quan sát trực tiếp.</p>
</header>
<main>
  <section>
    <h2>Tóm tắt số liệu</h2>
    <div class="grid">
      <div class="metric">Video frames<b>{metrics["video_frames"]}</b></div>
      <div class="metric">FPS video ước tính<b>{metrics["video_fps_est"]}</b></div>
      <div class="metric">Stage 02 frames processed<b>{metrics["stage02_frames_processed"]}</b></div>
      <div class="metric">Stage 02 detections<b>{metrics["stage02_detections"]}</b></div>
      <div class="metric">Faces/frame trung bình<b>{metrics["stage02_avg_faces_per_frame"]}</b></div>
      <div class="metric">Identity candidates Stage 03<b>{metrics["stage03_identity_candidates"]}</b></div>
      <div class="metric">Selected reconstruction frames Stage 05<b>{metrics["stage05_selected"]}/{metrics["stage05_candidates"]}</b></div>
      <div class="metric">Stage 13 dataset images<b>{metrics["stage13_rows"]}</b></div>
    </div>
  </section>

  <section>
    <h2>Stage 02 - Box khuôn mặt theo 1 phút đầu</h2>
    <p>Video dưới đây được dựng lại từ các frame Stage 02 đã sample trong phút đầu. Mỗi box là một detection, số cạnh box là confidence.</p>
    <video controls src="{rel(stage02_video)}"></video>
    <p><a href="{rel(stage02_video)}">Mở file MP4 Stage 02 overlay</a></p>
    <h3>Timeline frame được quan sát</h3>
    <table>
      <thead><tr><th>Frame index</th><th>Timestamp ước tính</th><th>Số mặt detect</th></tr></thead>
      <tbody>{timeline_rows}</tbody>
    </table>
  </section>

  <section>
    <h2>Stage 03 / Stage 05 - Minh chứng dạng dữ liệu quan sát</h2>
    <p>Stage 03 có thể quan sát qua track/identity manifest, Stage 05 qua selection manifest. Đây là các file bằng chứng trực tiếp:</p>
    <ul>
      <li><a href="../stage02_03_appearance_probe/packages/stage02_03_appearance_probe/03_tracking/v004/metrics/tracking_summary.json">tracking_summary.json</a></li>
      <li><a href="../stage02_03_appearance_probe/packages/stage02_03_appearance_probe/03_tracking/v004/tracking/tracklets.jsonl">tracklets.jsonl</a></li>
      <li><a href="../stage02_03_appearance_probe/packages/stage02_03_appearance_probe/05_quality_selection/v001/selections/reconstruction_selection.jsonl">reconstruction_selection.jsonl</a></li>
      <li><a href="../stage02_03_appearance_probe/packages/stage02_03_appearance_probe/05_quality_selection/v001/quality/candidate_quality.jsonl">candidate_quality.jsonl</a></li>
    </ul>
  </section>

  <section>
    <h2>Stage 13 - Video dataset render neutral / happy / sad</h2>
    <p>Stage 13 v011 có {metrics["stage13_rows"]} ảnh: emotion distribution {html.escape(str(metrics["stage13_emotions"]))}; view distribution {html.escape(str(metrics["stage13_views"]))}.</p>
    <video controls src="{rel(stage13_video)}"></video>
    <p><a href="{rel(stage13_video)}">Mở file MP4 Stage 13 emotion render sequence</a></p>
    <h3>Một số frame minh họa trong video</h3>
    <div class="grid">{stage13_cards}</div>
    <p><a href="../stage02_03_appearance_probe/packages/stage02_03_appearance_probe/13_rendering_dataset/v011/reports/stage13_dataset_gallery.html">Mở gallery Stage 13 nếu có</a></p>
  </section>

  <section>
    <h2>Video audit neutral / shape / depth / wireframe</h2>
    <p>Video này cho thấy clay, wireframe và depth của các identity để quan sát hình học neutral.</p>
    <video controls src="{rel(audit_video)}"></video>
    <p><a href="{rel(audit_video)}">Mở file MP4 neutral/shape audit</a></p>
    <h3>Một số frame minh họa trong video</h3>
    <div class="grid">{audit_cards}</div>
  </section>
</main>
</body>
</html>
"""
    report.write_text(html_text, encoding="utf-8")
    return report


def image_card(title: str, path: Path) -> str:
    return f"<figure><img src='{rel(path)}' alt='{html.escape(title)}'><figcaption>{html.escape(title)}</figcaption></figure>"


def main() -> None:
    if REPORT_ROOT.exists():
        shutil.rmtree(REPORT_ROOT)
    ASSET_ROOT.mkdir(parents=True, exist_ok=True)
    stage02_video, stage02_sheet, frame_indices, frame_counts = draw_stage02_evidence()
    stage13_video = build_image_sequence_video(
        stage13_video_sources(),
        ASSET_ROOT / "stage13_emotion_render_sequence.mp4",
        fps=1.0,
        size=(960, 720),
    )
    audit_video = build_image_sequence_video(
        neutral_audit_video_sources(),
        ASSET_ROOT / "neutral_shape_audit_sequence.mp4",
        fps=1.0,
        size=(1280, 720),
    )
    report = build_html(stage02_video, stage13_video, audit_video, frame_indices, frame_counts)
    print(report.resolve())
    print(stage02_video.resolve())
    print(stage13_video.resolve())
    print(audit_video.resolve())


if __name__ == "__main__":
    main()
