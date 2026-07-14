from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SelectionPoseEstimate:
    yaw_degrees: float
    pitch_degrees: float
    roll_degrees: float
    confidence: float
    method: str = "landmark_selection_pose_v1"
    convention_ref: str = "face_pose_camera_v1@1.0.0"
    purpose: str = "ranking_only_not_final_geometry"


def estimate_selection_pose(landmarks_5_xy) -> SelectionPoseEstimate:
    if not landmarks_5_xy or len(landmarks_5_xy) < 5:
        return SelectionPoseEstimate(0.0, 0.0, 0.0, 0.1)
    left_eye, right_eye, nose, left_mouth, right_mouth = [
        (float(point[0]), float(point[1])) for point in landmarks_5_xy[:5]
    ]
    eye_dx = max(1.0, right_eye[0] - left_eye[0])
    nose_left = abs(nose[0] - left_eye[0])
    nose_right = abs(right_eye[0] - nose[0])
    yaw = max(-45.0, min(45.0, (nose_left - nose_right) / eye_dx * 35.0))
    mouth_y = (left_mouth[1] + right_mouth[1]) / 2.0
    eye_y = (left_eye[1] + right_eye[1]) / 2.0
    vertical = max(1.0, mouth_y - eye_y)
    pitch = max(-35.0, min(35.0, ((nose[1] - eye_y) / vertical - 0.55) * -35.0))
    roll = max(-30.0, min(30.0, (right_eye[1] - left_eye[1]) / eye_dx * 45.0))
    confidence = 0.75 if eye_dx > 4.0 and vertical > 4.0 else 0.25
    return SelectionPoseEstimate(round(yaw, 6), round(pitch, 6), round(roll, 6), confidence)


def coverage_bucket(pose: SelectionPoseEstimate) -> str:
    if pose.confidence < 0.25:
        return "other"
    if pose.yaw_degrees < -8.0:
        return "left"
    if pose.yaw_degrees > 8.0:
        return "right"
    if pose.pitch_degrees > 8.0:
        return "up"
    if pose.pitch_degrees < -8.0:
        return "down"
    return "front"

