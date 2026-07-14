from __future__ import annotations

import numpy as np

from classroom_face_pipeline.modular.evidence.policies import OriginalEvidencePolicy


def temporal_motion(
    landmarks_face: np.ndarray,
    valid: np.ndarray,
    sequence_rows: tuple[dict[str, object], ...],
    policy: OriginalEvidencePolicy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[dict[str, object], ...]]:
    pair_count = max(0, len(sequence_rows) - 1)
    landmark_count = landmarks_face.shape[1] if landmarks_face.ndim == 3 else 0
    displacement = np.zeros((pair_count, landmark_count, 2), dtype=np.float32)
    velocity = np.zeros((pair_count, landmark_count, 2), dtype=np.float32)
    flow = np.zeros((pair_count, landmark_count, 2), dtype=np.float32)
    flow_valid = np.zeros((pair_count, landmark_count), dtype=np.bool_)
    fb_error = np.zeros((pair_count, landmark_count), dtype=np.float32)
    pair_rows = []
    for pair_idx in range(pair_count):
        src = sequence_rows[pair_idx]
        dst = sequence_rows[pair_idx + 1]
        delta_frames = int(dst["frame_index"]) - int(src["frame_index"])
        delta_time = None
        if src.get("timestamp_seconds") is not None and dst.get("timestamp_seconds") is not None:
            delta_time = float(dst["timestamp_seconds"]) - float(src["timestamp_seconds"])
        temporal_gap_valid = delta_frames <= policy.maximum_frame_gap and (
            delta_time is None or delta_time <= policy.maximum_time_gap_seconds
        )
        pair_valid = valid[pair_idx] & valid[pair_idx + 1] & temporal_gap_valid
        displacement[pair_idx] = landmarks_face[pair_idx + 1] - landmarks_face[pair_idx]
        denom = float(delta_time) if delta_time and delta_time > 1e-6 else 1.0
        velocity[pair_idx] = displacement[pair_idx] / denom
        flow[pair_idx] = displacement[pair_idx]
        flow_valid[pair_idx] = pair_valid
        fb_error[pair_idx] = np.where(pair_valid, 0.0, policy.maximum_forward_backward_error + 1.0)
        pair_rows.append(
            {
                "pair_id": f"pair_{pair_idx:06d}_{pair_idx + 1:06d}",
                "source_sequence_index": pair_idx,
                "target_sequence_index": pair_idx + 1,
                "delta_time_seconds": delta_time,
                "landmark_displacement_ref": "motion/landmark_displacement.npy",
                "optical_flow_ref": "motion/optical_flow.npy" if temporal_gap_valid else None,
                "forward_backward_error_ref": "motion/forward_backward_error.npy",
                "motion_valid_ref": "motion/flow_valid.npy",
                "temporal_gap_valid": temporal_gap_valid,
                "failure_reason": None if temporal_gap_valid else "QUALITY_TEMPORAL_GAP_EXCESSIVE",
            }
        )
    return displacement, velocity, flow, flow_valid, fb_error, tuple(pair_rows)

