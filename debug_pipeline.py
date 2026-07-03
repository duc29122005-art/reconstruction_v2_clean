"""Quick debug script to trace why quality filter rejects all frames."""
import sys
sys.path.insert(0, r"D:\congviec\reconstruction")

import cv2
import numpy as np
from video.video_loader import VideoLoader
from video.extract_frames import FrameExtractor
from video.sync_video import VideoSynchronizer
from face_analysis.detector import FaceDetector
from face_analysis.align import FaceAligner
from face_analysis.tracker import FaceTracker
from face_analysis.quality import FaceQualityFilter

V1 = r"data/videos/20250716155756184_FY3407255_cam giua_1_video.mov"
V2 = r"data/videos/20250716160301177_F90136119_cam phai tren_1_video.mov"

loader1 = VideoLoader(V1)
loader2 = VideoLoader(V2)
sync = VideoSynchronizer(target_fps=10, max_offset_ms=30.0, max_frames=200)
synced_pairs = sync.synchronize(loader1, loader2)
loader1.close(); loader2.close()
print(f"Synced pairs: {len(synced_pairs)}")

all_frames = []
for sp in synced_pairs:
    all_frames.append(sp.frame_a)
    all_frames.append(sp.frame_b)

detector = FaceDetector(model_name="buffalo_l", det_size=(640,640),
                        min_det_score=0.65, min_face_size=60,
                        use_gpu=True, compute_embeddings=True)
detector.warmup()

aligner = FaceAligner(output_size=512, margin=0.20, mode="affine")
quality_filter = FaceQualityFilter(blur_threshold=3.0, min_ear=0.10,
                                   max_pitch_deg=80.0, max_roll_deg=60.0,
                                   check_motion=False)
tracker = FaceTracker(similarity_threshold=0.05)

stats = {"no_det": 0, "no_match": 0, "no_align": 0,
         "blur": 0, "eye": 0, "pitch": 0, "roll": 0, "motion": 0, "pass": 0}

tracker_initialized = False
for i, fd in enumerate(all_frames[:40]):  # first 20 pairs = 40 frames
    dets = detector.detect(fd.image, max_faces=5)
    if not dets:
        stats["no_det"] += 1
        print(f"  frame {i} ({fd.source}): NO DETECTION")
        continue

    if not tracker_initialized:
        init = tracker.initialize_from_largest(dets)
        if init is None:
            stats["no_det"] += 1
            continue
        tracker_initialized = True

    matched = tracker.match(dets)
    if matched is None:
        stats["no_match"] += 1
        best_sim = max(
            __import__("numpy").dot(d.embedding / (np.linalg.norm(d.embedding)+1e-8),
                                    tracker.reference_embedding)
            for d in dets if d.embedding is not None
        ) if any(d.embedding is not None for d in dets) else -99
        print(f"  frame {i} ({fd.source}): NO MATCH (best_sim={best_sim:.3f})")
        continue

    aligned = aligner.align(fd.image, matched)
    if aligned is None:
        stats["no_align"] += 1
        print(f"  frame {i} ({fd.source}): ALIGN FAILED")
        continue

    q = quality_filter.assess(aligned.image, matched)
    if q.passed:
        stats["pass"] += 1
        print(f"  frame {i} ({fd.source}): PASS sharp={q.sharpness:.0f} pitch={q.pitch:.1f} roll={q.roll:.1f}")
    else:
        reason = q.reject_reason
        if "blurry" in reason: stats["blur"] += 1
        elif "eye" in reason: stats["eye"] += 1
        elif "pitch" in reason: stats["pitch"] += 1
        elif "roll" in reason: stats["roll"] += 1
        elif "motion" in reason: stats["motion"] += 1
        print(f"  frame {i} ({fd.source}): REJECT — {reason}")

print("\n=== STATS ===")
for k, v in stats.items():
    print(f"  {k}: {v}")
