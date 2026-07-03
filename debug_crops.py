"""Save face crops and print sharpness + similarity to understand the data."""
import sys, os
sys.path.insert(0, r"D:\congviec\reconstruction")

import cv2
import numpy as np
from video.video_loader import VideoLoader
from video.extract_frames import FrameExtractor
from video.sync_video import VideoSynchronizer
from face_analysis.detector import FaceDetector
from face_analysis.align import FaceAligner
from utils.image import compute_laplacian_variance

V1 = r"data/videos/20250716155756184_FY3407255_cam giua_1_video.mov"
V2 = r"data/videos/20250716160301177_F90136119_cam phai tren_1_video.mov"

os.makedirs("data/debug_crops", exist_ok=True)

loader1 = VideoLoader(V1)
loader2 = VideoLoader(V2)
sync = VideoSynchronizer(target_fps=10, max_offset_ms=30.0, max_frames=50)
synced_pairs = sync.synchronize(loader1, loader2)
loader1.close(); loader2.close()

all_frames = []
for sp in synced_pairs:
    all_frames.append(sp.frame_a)
    all_frames.append(sp.frame_b)

detector = FaceDetector(model_name="buffalo_l", det_size=(640,640),
                        min_det_score=0.5, min_face_size=30,
                        use_gpu=True, compute_embeddings=True)
detector.warmup()
aligner = FaceAligner(output_size=512, margin=0.20, mode="affine")

saved = 0
for i, fd in enumerate(all_frames[:30]):
    cam = "giua" if "giua" in fd.source else "phai"
    dets = detector.detect(fd.image, max_faces=3)
    if not dets:
        print(f"frame {i} ({cam}): no detection. Image shape={fd.image.shape}")
        # Save raw frame thumbnail
        thumb = cv2.resize(fd.image, (320, 180))
        cv2.imwrite(f"data/debug_crops/raw_{i:03d}_{cam}.jpg", cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR))
        continue

    det = dets[0]
    print(f"frame {i} ({cam}): det={det.det_score:.2f} bbox={det.bbox.astype(int)} "
          f"face_size={det.width:.0f}x{det.height:.0f}")

    aligned = aligner.align(fd.image, det)
    if aligned is None:
        print(f"  -> align failed")
        continue

    sharp = compute_laplacian_variance(aligned.image)
    print(f"  -> sharpness={sharp:.1f}")
    cv2.imwrite(f"data/debug_crops/crop_{i:03d}_{cam}_s{sharp:.0f}.jpg",
                cv2.cvtColor(aligned.image, cv2.COLOR_RGB2BGR))
    saved += 1
    if saved >= 16:
        break

print(f"\nSaved {saved} crops to data/debug_crops/")
