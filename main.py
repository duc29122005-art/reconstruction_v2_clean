"""
Face3D — 3D Face Reconstruction from Video

CLI entry points:

  Single video:
      python main.py --video face_video.mp4

  Dual camera:
      python main.py --video1 cam1.mp4 --video2 cam2.mp4

  Override config:
      python main.py --video face.mp4 --config config/config.yaml --output my_output/

  Skip viewer:
      python main.py --video face.mp4 --no-viewer

  Show help:
      python main.py --help
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from utils.logger import get_logger, setup_root_logging


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(cfg: dict) -> str:
    """Determine compute device from config."""
    import torch
    cuda_enabled = cfg.get("cuda", {}).get("enabled", True)
    if cuda_enabled and torch.cuda.is_available():
        device_id = cfg.get("cuda", {}).get("device_id", 0)
        return f"cuda:{device_id}"
    return "cpu"


def build_output_dir(cfg: dict, base_override: Optional[str] = None) -> Path:
    """Create and return the output directory."""
    folder = base_override or cfg.get("output", {}).get("folder", "output")
    out_dir = Path(folder)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


# ---------------------------------------------------------------------------
# Single-video pipeline
# ---------------------------------------------------------------------------

def run_single_video(
    video_path: str,
    cfg: dict,
    device: str,
    output_dir: Path,
    show_viewer: bool = True,
) -> Dict[str, str]:
    """
    Full pipeline for a single video file.

    Args:
        video_path:  Path to the input video.
        cfg:         Parsed configuration dict.
        device:      Compute device string.
        output_dir:  Output directory Path.
        show_viewer: Whether to open the interactive viewer at the end.

    Returns:
        Dict of output file paths.
    """
    log = get_logger(__name__)

    # ---- Imports ----
    from video.video_loader import VideoLoader
    from video.extract_frames import FrameExtractor
    from video.frame_selector import FrameSelector, SelectedFrame
    from face_analysis.detector import FaceDetector
    from face_analysis.align import FaceAligner
    from face_analysis.tracker import FaceTracker
    from face_analysis.quality import FaceQualityFilter
    from dust3r_module.pair_generator import PairGenerator
    from dust3r_module.infer_pair import DUSt3RInference
    from dust3r_module.global_alignment import GlobalAligner
    from dust3r_module.camera import extract_camera_parameters
    from reconstruction.postprocess import PostProcessor
    from reconstruction.template_postprocess import TemplateFusionPostProcessor
    from enhancement.face_enhancer import FaceEnhancer

    pipeline_cfg = cfg.get("pipeline", {})
    face_cfg = cfg.get("face", {})
    enhance_cfg = cfg.get("enhancement", {})
    quality_cfg = cfg.get("quality", {})
    sel_cfg = cfg.get("selection", {})
    d3r_cfg = cfg.get("dust3r", {})
    pairs_cfg = cfg.get("pairs", {})
    pc_cfg = cfg.get("pointcloud", {})
    mesh_cfg = cfg.get("mesh", {})
    norm_cfg = cfg.get("normal", {})
    out_cfg = cfg.get("output", {})

    # ============================================================
    # STEP 1 — Load video
    # ============================================================
    log.info("=" * 60)
    log.info("STEP 1 — Loading video: %s", video_path)
    loader = VideoLoader(video_path)
    log.info("  %s", loader.info)

    # ============================================================
    # STEP 2 — Extract frames
    # ============================================================
    log.info("STEP 2 — Extracting frames...")
    extractor = FrameExtractor(
        target_fps=cfg.get("video", {}).get("fps_extract", 10),
        max_frames=cfg.get("video", {}).get("max_frames", 200),
    )
    frames = extractor.extract(loader)
    loader.close()
    log.info("  Extracted %d frames.", len(frames))

    # ============================================================
    # STEP 3 — Face detection + quality filtering + tracking
    # ============================================================
    log.info("STEP 3 — Running InsightFace (detection + tracking + quality)...")

    detector = FaceDetector(
        model_name=face_cfg.get("model_name", "buffalo_l"),
        det_size=tuple(face_cfg.get("det_size", [640, 640])),
        min_det_score=face_cfg.get("confidence_threshold", 0.65),
        min_face_size=face_cfg.get("min_face_size", 60),
        use_gpu=(device != "cpu"),
        compute_embeddings=True,
    )
    detector.warmup()

    aligner = FaceAligner(
        output_size=face_cfg.get("crop_size", 512),
        margin=face_cfg.get("face_margin", 0.20),
        mode="affine",
    )
    enhancer = FaceEnhancer(
        enabled=enhance_cfg.get("enabled", True),
        target_size=enhance_cfg.get("target_size", face_cfg.get("crop_size", 512)),
        method=enhance_cfg.get("method", "opencv_detail"),
        clahe_clip_limit=enhance_cfg.get("clahe_clip_limit", 2.0),
        clahe_grid_size=enhance_cfg.get("clahe_grid_size", 8),
        unsharp_amount=enhance_cfg.get("unsharp_amount", 0.45),
        unsharp_sigma=enhance_cfg.get("unsharp_sigma", 1.0),
        denoise=enhance_cfg.get("denoise", True),
    )

    quality_filter = FaceQualityFilter(
        blur_threshold=quality_cfg.get("blur_threshold", 80.0),
        min_ear=quality_cfg.get("eye_close_threshold", 0.18),
        max_pitch_deg=quality_cfg.get("max_pitch_deg", 35.0),
        max_roll_deg=quality_cfg.get("max_roll_deg", 25.0),
        check_motion=quality_cfg.get("motion_blur_check", True),
    )

    tracker = FaceTracker(
        similarity_threshold=sel_cfg.get("min_embedding_similarity", 0.35),
    )

    candidates: List[SelectedFrame] = []
    tracker_initialized = False

    for frame_data in frames:
        detections = detector.detect(frame_data.image, max_faces=5)
        if not detections:
            continue

        # Initialize tracker on first frame.
        if not tracker_initialized:
            init_det = tracker.initialize_from_largest(detections)
            if init_det is None:
                continue
            tracker_initialized = True

        # Match to tracked identity.
        matched_det = tracker.match(detections)
        if matched_det is None:
            continue

        # Align and crop.
        aligned = aligner.align(frame_data.image, matched_det)
        if aligned is None:
            continue

        enhanced = enhancer.enhance(aligned.image)

        # Save aligned crop to disk for inspection.
        try:
            from pathlib import Path as _Path
            import cv2 as _cv2

            crops_dir = _Path("data/crops")
            crops_dir.mkdir(parents=True, exist_ok=True)
            crop_name = f"{_Path(frame_data.source).stem}_frame{frame_data.frame_idx:06d}.png"
            _cv2.imwrite(str(crops_dir / crop_name), enhanced.image)
        except Exception:
            log.debug("Failed to write aligned crop for frame %d.", frame_data.frame_idx)

        # Quality check.
        quality = quality_filter.assess(enhanced.image, matched_det)
        if not quality.passed:
            continue

        candidates.append(
            SelectedFrame(
                frame_idx=frame_data.frame_idx,
                timestamp_ms=frame_data.timestamp_ms,
                image=enhanced.image,
                yaw=matched_det.yaw,
                pitch=matched_det.pitch,
                roll=matched_det.roll,
                quality=quality.sharpness,
                source=frame_data.source,
                bbox=aligned.bbox_expanded,
            )
        )

    log.info("  %d quality frames after filtering.", len(candidates))

    if not candidates:
        raise RuntimeError(
            "No usable face frames found.  "
            "Check that the video contains a clear frontal face."
        )

    # ============================================================
    # STEP 4 — Frame selection (pose diversity)
    # ============================================================
    log.info("STEP 4 — Selecting diverse frames...")
    selector = FrameSelector(
        target_yaws_deg=sel_cfg.get("target_yaws_deg"),
        min_yaw_diff_deg=sel_cfg.get("min_yaw_diff_deg", 10.0),
        max_frames_per_bin=sel_cfg.get("max_frames_per_bin", 3),
        max_total_frames=sel_cfg.get("max_total_frames", 40),
    )
    selected = selector.select(candidates)
    coverage = selector.get_yaw_coverage(selected)
    log.info(
        "  Selected %d frames | yaw [%.0f°, %.0f°].",
        coverage["n_frames"],
        coverage["min_yaw"],
        coverage["max_yaw"],
    )

    if len(selected) < 2:
        raise RuntimeError(
            f"Only {len(selected)} frame(s) selected.  "
            "Need at least 2 for 3D reconstruction.  "
            "Try a longer video with more head rotation."
        )

    # ============================================================
    # STEP 5 — Generate pairs
    # ============================================================
    log.info("STEP 5 — Generating image pairs...")
    pair_gen = PairGenerator(
        min_angle_diff=pairs_cfg.get("min_angle_diff", 10.0),
        max_pairs=pairs_cfg.get("max_pairs", 60),
        scene_graph=pairs_cfg.get("scene_graph", "complete"),
    )
    pairs = pair_gen.generate(selected)
    log.info("  %d pairs generated.", len(pairs))

    # ============================================================
    # STEP 6 — DUSt3R global inference
    # ============================================================
    log.info("STEP 6 — Running DUSt3R...")
    infer = DUSt3RInference(
        checkpoint=d3r_cfg.get("checkpoint_path"),
        model_name=d3r_cfg.get("model_name", "DUSt3R_ViTLarge_BaseDecoder_512_dpt"),
        image_size=d3r_cfg.get("image_size", 512),
        device=device,
        batch_size=d3r_cfg.get("batch_size", 1),
    )
    infer.warmup()

    # Use the global inference path (all images at once) for best results.
    raw_output = infer.run_all_images(
        selected,
        scene_graph=pairs_cfg.get("scene_graph", "complete"),
    )

    # ============================================================
    # STEP 7 — Global alignment
    # ============================================================
    log.info("STEP 7 — Global Alignment...")
    align_cfg = d3r_cfg.get("global_align", {})
    aligner_3d = GlobalAligner(
        niter=align_cfg.get("niter", 300),
        schedule=align_cfg.get("schedule", "cosine"),
        lr=align_cfg.get("lr", 0.01),
        init=align_cfg.get("init", "mst"),
        min_conf=align_cfg.get("min_conf_thr", 3.0),
        device=device,
    )
    alignment_result = aligner_3d.align(raw_output)
    log.info(
        "  Alignment done: %d cameras, %d points.",
        alignment_result.n_images,
        len(alignment_result.points3d) if alignment_result.points3d is not None else 0,
    )

    # ============================================================
    # STEP 8 — Extract camera parameters
    # ============================================================
    original_sizes = [(f.image.shape[0], f.image.shape[1]) for f in selected]
    cameras = extract_camera_parameters(
        alignment_result,
        image_size=d3r_cfg.get("image_size", 512),
        original_image_sizes=original_sizes,
    )

    # ============================================================
    # STEP 9 — Post-processing (filter, mesh, texture, export)
    # ============================================================
    log.info("STEP 9 — Post-processing (mesh + texture + export)...")

    source_images_bgr = [f.image.copy() for f in selected]

    pipeline_mode = pipeline_cfg.get("mode", "template_fusion")
    if pipeline_mode == "template_fusion":
        log.info("Using template-guided fusion postprocessor.")
        postprocessor = TemplateFusionPostProcessor(
            output_folder=str(output_dir),
            template_cfg=cfg.get("template", {}),
            face_model_cfg=cfg.get("face_model", {}),
            fusion_cfg=cfg.get("fusion", {}),
            texture_cfg=cfg.get("texture", {}),
            evaluation_cfg=cfg.get("evaluation", {}),
            save_ply=out_cfg.get("save_ply", True),
            save_obj=out_cfg.get("save_obj", True),
            save_glb=out_cfg.get("save_glb", True),
            save_cameras=out_cfg.get("save_camera_poses", True),
        )
        output_files = postprocessor.run(
            alignment_result=alignment_result,
            cameras=cameras,
            source_images=source_images_bgr,
            project_texture=cfg.get("texture", {}).get(
                "project_after_template_fusion",
                False,
            ),
        )
    elif pipeline_mode == "dust3r_poisson":
        log.info("Using legacy DUSt3R point cloud + Poisson postprocessor.")
        postprocessor = PostProcessor(
            output_folder=str(output_dir),
            pointcloud_cfg={
                "voxel_size": pc_cfg.get("voxel_size", 0.002),
                "stat_nb_neighbors": pc_cfg.get("stat_outlier_nb", 20),
                "stat_std_ratio": pc_cfg.get("stat_outlier_std", 2.0),
                "enable_radius_outlier": pc_cfg.get("enable_radius_outlier", True),
                "radius_nb_points": pc_cfg.get("radius_outlier_nb", 16),
                "radius_outlier_radius": pc_cfg.get("radius_outlier_radius", 0.005),
                "normal_radius": norm_cfg.get("search_radius", 0.1),
                "normal_max_nn": norm_cfg.get("max_nn", 30),
            },
            mesh_cfg={
                "poisson_depth": mesh_cfg.get("poisson_depth", 9),
                "poisson_scale": mesh_cfg.get("poisson_scale", 1.1),
                "min_triangles": mesh_cfg.get("min_triangle_count", 1000),
                "min_component_ratio": mesh_cfg.get("min_component_ratio", 0.05),
            },
            save_ply=out_cfg.get("save_ply", True),
            save_obj=out_cfg.get("save_obj", True),
            save_glb=out_cfg.get("save_glb", True),
            save_cameras=out_cfg.get("save_camera_poses", True),
        )
        output_files = postprocessor.run(
            alignment_result=alignment_result,
            cameras=cameras,
            source_images=source_images_bgr,
        )
    else:
        raise ValueError(
            "pipeline.mode must be 'template_fusion' or 'dust3r_poisson', "
            f"got {pipeline_mode!r}."
        )

    # ============================================================
    # STEP 10 — Visualization
    # ============================================================
    if show_viewer and output_files:
        log.info("STEP 10 — Visualization...")
        _show_results(output_files, output_dir)

    log.info("Finished. Output directory: %s", output_dir)
    return output_files


# ---------------------------------------------------------------------------
# Dual-camera pipeline
# ---------------------------------------------------------------------------

def run_dual_video(
    video1_path: str,
    video2_path: str,
    cfg: dict,
    device: str,
    output_dir: Path,
    show_viewer: bool = True,
) -> Dict[str, str]:
    """
    Pipeline for dual-camera synchronized video input.

    Args:
        video1_path: Path to camera A video.
        video2_path: Path to camera B video.
        cfg:         Configuration dict.
        device:      Compute device.
        output_dir:  Output directory.
        show_viewer: Show viewer at the end.

    Returns:
        Dict of output file paths.
    """
    log = get_logger(__name__)

    from video.video_loader import VideoLoader
    from video.extract_frames import FrameExtractor
    from video.frame_selector import FrameSelector, SelectedFrame
    from video.sync_video import VideoSynchronizer
    from face_analysis.detector import FaceDetector
    from face_analysis.align import FaceAligner
    from face_analysis.tracker import FaceTracker
    from face_analysis.quality import FaceQualityFilter
    from dust3r_module.pair_generator import PairGenerator
    from dust3r_module.infer_pair import DUSt3RInference
    from dust3r_module.global_alignment import GlobalAligner
    from dust3r_module.camera import extract_camera_parameters
    from reconstruction.postprocess import PostProcessor

    video_cfg = cfg.get("video", {})
    face_cfg = cfg.get("face", {})
    quality_cfg = cfg.get("quality", {})
    sel_cfg = cfg.get("selection", {})
    d3r_cfg = cfg.get("dust3r", {})
    pairs_cfg = cfg.get("pairs", {})
    pc_cfg = cfg.get("pointcloud", {})
    mesh_cfg = cfg.get("mesh", {})
    norm_cfg = cfg.get("normal", {})
    out_cfg = cfg.get("output", {})

    # ============================================================
    # STEP 1 — Load and synchronize videos
    # ============================================================
    log.info("=" * 60)
    log.info("STEP 1 — Loading and synchronizing dual-camera videos.")
    loader1 = VideoLoader(video1_path)
    loader2 = VideoLoader(video2_path)

    synchronizer = VideoSynchronizer(
        target_fps=video_cfg.get("fps_extract", 10),
        max_offset_ms=video_cfg.get("sync_tolerance_ms", 30.0),
        max_frames=video_cfg.get("max_frames", 200),
    )
    synced_pairs = synchronizer.synchronize(loader1, loader2)
    loader1.close()
    loader2.close()

    log.info("  %d synchronized frame pairs.", len(synced_pairs))

    # Build flat frame list (all frames from both cameras, interleaved).
    # Each frame is identified by source camera.
    all_frame_data = []
    for sp in synced_pairs:
        all_frame_data.append(sp.frame_a)
        all_frame_data.append(sp.frame_b)

    # ============================================================
    # STEP 2 — Face detection + tracking on ALL frames
    # ============================================================
    log.info("STEP 2 — Running InsightFace on %d frames...", len(all_frame_data))

    detector = FaceDetector(
        model_name=face_cfg.get("model_name", "buffalo_l"),
        det_size=tuple(face_cfg.get("det_size", [640, 640])),
        min_det_score=face_cfg.get("confidence_threshold", 0.65),
        min_face_size=face_cfg.get("min_face_size", 60),
        use_gpu=(device != "cpu"),
        compute_embeddings=True,
    )
    detector.warmup()

    aligner = FaceAligner(
        output_size=face_cfg.get("crop_size", 512),
        margin=face_cfg.get("face_margin", 0.20),
    )
    quality_filter = FaceQualityFilter(
        blur_threshold=quality_cfg.get("blur_threshold", 80.0),
        min_ear=quality_cfg.get("eye_close_threshold", 0.18),
        max_pitch_deg=quality_cfg.get("max_pitch_deg", 35.0),
        max_roll_deg=quality_cfg.get("max_roll_deg", 25.0),
    )
    tracker = FaceTracker(
        similarity_threshold=sel_cfg.get("min_embedding_similarity", 0.35),
    )

    candidates: List[SelectedFrame] = []
    tracker_initialized = False

    for fd in all_frame_data:
        detections = detector.detect(fd.image, max_faces=5)
        if not detections:
            continue

        if not tracker_initialized:
            init_det = tracker.initialize_from_largest(detections)
            if init_det is None:
                continue
            tracker_initialized = True

        matched = tracker.match(detections)
        if matched is None:
            continue

        aligned = aligner.align(fd.image, matched)
        if aligned is None:
            continue

        # Save aligned crop to disk for inspection (dual-camera flow).
        try:
            from pathlib import Path as _Path
            import cv2 as _cv2

            crops_dir = _Path("data/crops")
            crops_dir.mkdir(parents=True, exist_ok=True)
            crop_name = f"{_Path(fd.source).stem}_frame{fd.frame_idx:06d}.png"
            _cv2.imwrite(str(crops_dir / crop_name), aligned.image)
        except Exception:
            log.debug("Failed to write aligned crop for frame %d.", fd.frame_idx)

        quality = quality_filter.assess(aligned.image, matched)
        if not quality.passed:
            continue

        candidates.append(
            SelectedFrame(
                frame_idx=fd.frame_idx,
                timestamp_ms=fd.timestamp_ms,
                image=aligned.image,
                yaw=matched.yaw,
                pitch=matched.pitch,
                roll=matched.roll,
                quality=quality.sharpness,
                source=fd.source,
                bbox=aligned.bbox_expanded,
            )
        )

    log.info("  %d quality frames collected.", len(candidates))

    if not candidates:
        raise RuntimeError("No usable face frames from dual-camera input.")

    # Separate by source camera.
    sources = list({c.source for c in candidates})
    cam_a_frames = [c for c in candidates if c.source == sources[0]]
    cam_b_frames = [c for c in candidates if c.source == (sources[1] if len(sources) > 1 else sources[0])]

    # ============================================================
    # STEP 3 — Frame selection
    # ============================================================
    log.info("STEP 3 — Selecting diverse frames per camera...")
    selector = FrameSelector(
        target_yaws_deg=sel_cfg.get("target_yaws_deg"),
        min_yaw_diff_deg=sel_cfg.get("min_yaw_diff_deg", 10.0),
        max_frames_per_bin=sel_cfg.get("max_frames_per_bin", 3),
        max_total_frames=sel_cfg.get("max_total_frames", 40) // 2,
    )
    selected_a = selector.select(cam_a_frames)
    selected_b = selector.select(cam_b_frames)
    log.info("  Camera A: %d, Camera B: %d frames selected.", len(selected_a), len(selected_b))

    all_selected = selected_a + selected_b
    if len(all_selected) < 2:
        raise RuntimeError("Too few frames selected from dual cameras.")

    # ============================================================
    # STEP 4 — Pairs, DUSt3R, alignment, export (same as single)
    # ============================================================
    log.info("STEP 4 — Generating pairs (cross-camera + within-camera)...")
    pair_gen = PairGenerator(
        min_angle_diff=pairs_cfg.get("min_angle_diff", 10.0),
        max_pairs=pairs_cfg.get("max_pairs", 60),
        scene_graph=pairs_cfg.get("scene_graph", "complete"),
    )
    pairs = pair_gen.generate_from_dual(selected_a, selected_b)
    log.info("  %d pairs generated.", len(pairs))

    log.info("STEP 5 — Running DUSt3R...")
    infer = DUSt3RInference(
        checkpoint=d3r_cfg.get("checkpoint_path"),
        model_name=d3r_cfg.get("model_name", "DUSt3R_ViTLarge_BaseDecoder_512_dpt"),
        image_size=d3r_cfg.get("image_size", 512),
        device=device,
        batch_size=d3r_cfg.get("batch_size", 1),
    )
    infer.warmup()
    raw_output = infer.run_all_images(all_selected, scene_graph=pairs_cfg.get("scene_graph", "complete"))

    log.info("STEP 6 — Global Alignment...")
    align_cfg = d3r_cfg.get("global_align", {})
    aligner_3d = GlobalAligner(
        niter=align_cfg.get("niter", 300),
        schedule=align_cfg.get("schedule", "cosine"),
        lr=align_cfg.get("lr", 0.01),
        init=align_cfg.get("init", "mst"),
        min_conf=align_cfg.get("min_conf_thr", 3.0),
        device=device,
    )
    alignment_result = aligner_3d.align(raw_output)

    original_sizes = [(f.image.shape[0], f.image.shape[1]) for f in all_selected]
    cameras = extract_camera_parameters(
        alignment_result,
        image_size=d3r_cfg.get("image_size", 512),
        original_image_sizes=original_sizes,
    )

    log.info("STEP 7 — Post-processing...")
    source_images_bgr = [f.image.copy() for f in all_selected]

    postprocessor = PostProcessor(
        output_folder=str(output_dir),
        pointcloud_cfg={
            "voxel_size": pc_cfg.get("voxel_size", 0.002),
            "stat_nb_neighbors": pc_cfg.get("stat_outlier_nb", 20),
            "stat_std_ratio": pc_cfg.get("stat_outlier_std", 2.0),
            "enable_radius_outlier": pc_cfg.get("enable_radius_outlier", True),
            "radius_nb_points": pc_cfg.get("radius_outlier_nb", 16),
            "radius_outlier_radius": pc_cfg.get("radius_outlier_radius", 0.005),
            "normal_radius": norm_cfg.get("search_radius", 0.1),
            "normal_max_nn": norm_cfg.get("max_nn", 30),
        },
        mesh_cfg={
            "poisson_depth": mesh_cfg.get("poisson_depth", 9),
            "poisson_scale": mesh_cfg.get("poisson_scale", 1.1),
            "min_triangles": mesh_cfg.get("min_triangle_count", 1000),
            "min_component_ratio": mesh_cfg.get("min_component_ratio", 0.05),
        },
        save_ply=out_cfg.get("save_ply", True),
        save_obj=out_cfg.get("save_obj", True),
        save_glb=out_cfg.get("save_glb", True),
        save_cameras=out_cfg.get("save_camera_poses", True),
    )

    output_files = postprocessor.run(
        alignment_result=alignment_result,
        cameras=cameras,
        source_images=source_images_bgr,
    )

    if show_viewer and output_files:
        log.info("STEP 8 — Visualization...")
        _show_results(output_files, output_dir)

    log.info("Finished. Output directory: %s", output_dir)
    return output_files


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _show_results(output_files: Dict[str, str], output_dir: Path) -> None:
    """Open the Open3D viewer for the reconstruction results."""
    from visualization.viewer import Open3DViewer
    import open3d as o3d

    viewer = Open3DViewer()

    pcd = None
    mesh = None

    if "pointcloud_ply" in output_files:
        try:
            pcd = o3d.io.read_point_cloud(output_files["pointcloud_ply"])
        except Exception:
            pass

    if "mesh_ply" in output_files:
        try:
            mesh = o3d.io.read_triangle_mesh(output_files["mesh_ply"])
        except Exception:
            pass

    screenshot_path = str(output_dir / "screenshot.png")
    viewer.show_reconstruction(
        pcd=pcd,
        mesh=mesh,
        window_title="Face3D — Reconstruction Result",
        screenshot_path=None,  # interactive mode
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_argument_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="face3d",
        description="3D Face Reconstruction from Video using InsightFace + DUSt3R + Open3D",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single video
  python main.py --video face.mp4

  # Dual camera
  python main.py --video1 cam1.mp4 --video2 cam2.mp4

  # Custom output directory
  python main.py --video face.mp4 --output results/

  # CPU-only mode
  python main.py --video face.mp4 --device cpu

  # Skip viewer
  python main.py --video face.mp4 --no-viewer
""",
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--video",
        metavar="VIDEO",
        help="Path to a single video file (mp4/avi/mov/mkv).",
    )
    input_group.add_argument(
        "--video1",
        metavar="VIDEO1",
        help="Path to camera A video (for dual-camera mode).",
    )

    parser.add_argument(
        "--video2",
        metavar="VIDEO2",
        help="Path to camera B video (required when --video1 is used).",
    )
    parser.add_argument(
        "--config",
        metavar="CONFIG",
        default="config/config.yaml",
        help="Path to config YAML file (default: config/config.yaml).",
    )
    parser.add_argument(
        "--output",
        metavar="OUTPUT_DIR",
        default=None,
        help="Output directory (overrides config value).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Compute device (default: auto).",
    )
    parser.add_argument(
        "--no-viewer",
        action="store_true",
        default=False,
        help="Disable interactive 3D viewer at the end.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Override frame extraction FPS.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Enable DEBUG-level logging.",
    )
    return parser


def main() -> int:
    """
    Main entry point.

    Returns:
        0 on success, non-zero on failure.
    """
    parser = build_argument_parser()
    args = parser.parse_args()

    # Validate dual-camera args.
    if args.video1 is not None and args.video2 is None:
        parser.error("--video2 is required when --video1 is used.")

    # Load config.
    config_path = args.config
    if not Path(config_path).exists():
        print(f"[ERROR] Config file not found: {config_path}", file=sys.stderr)
        return 1

    cfg = load_config(config_path)

    # Setup logging.
    log_level = "DEBUG" if args.verbose else cfg.get("logging", {}).get("level", "INFO")
    log_file_rel = cfg.get("logging", {}).get("log_file", "output/face3d.log")
    output_dir = build_output_dir(cfg, args.output)
    log_file = str(output_dir / Path(log_file_rel).name)
    setup_root_logging(level=log_level, log_file=log_file)

    log = get_logger("face3d.main")
    log.info("Face3D — 3D Face Reconstruction Pipeline")
    log.info("Config: %s", config_path)

    # Override fps if provided.
    if args.fps is not None:
        cfg.setdefault("video", {})["fps_extract"] = args.fps

    # Resolve device.
    if args.device == "auto":
        device = resolve_device(cfg)
    else:
        device = args.device
    log.info("Device: %s", device)

    t_start = time.perf_counter()

    try:
        if args.video:
            output_files = run_single_video(
                video_path=args.video,
                cfg=cfg,
                device=device,
                output_dir=output_dir,
                show_viewer=not args.no_viewer,
            )
        else:
            output_files = run_dual_video(
                video1_path=args.video1,
                video2_path=args.video2,
                cfg=cfg,
                device=device,
                output_dir=output_dir,
                show_viewer=not args.no_viewer,
            )

    except KeyboardInterrupt:
        log.info("Interrupted by user.")
        return 130
    except Exception as exc:
        log.exception("Pipeline failed: %s", exc)
        return 1

    elapsed = time.perf_counter() - t_start
    log.info("Total elapsed: %.1f seconds.", elapsed)
    log.info("Output: %s", output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
