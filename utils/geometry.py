"""
Geometric utility functions for Face3D pipeline.

Covers:
- Rotation matrix ↔ Euler angle conversions (ZYX / Tait-Bryan)
- Head-pose estimation via solvePnP from 2D landmarks
- 3D vector helpers
- Camera projection utilities
"""

from __future__ import annotations

import math
from typing import Tuple, Optional

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 3D face model reference points for solvePnP head-pose estimation.
# Unit: arbitrary scale (centimeters-like).  The origin is at the nose tip.
# Based on the standard 68-point / 5-point face model used in InsightFace.
# ---------------------------------------------------------------------------
_FACE_3D_MODEL_5PT = np.array(
    [
        [0.0, 0.0, 0.0],          # Nose tip
        [0.0, -330.0, -65.0],     # Chin
        [-225.0, 170.0, -135.0],  # Left eye left corner
        [225.0, 170.0, -135.0],   # Right eye right corner
        [-150.0, -150.0, -125.0], # Left mouth corner
        # [150.0, -150.0, -125.0],  # Right mouth corner (6-pt variant)
    ],
    dtype=np.float64,
)

# 5 InsightFace keypoint order: [left_eye, right_eye, nose, left_mouth, right_mouth]
_FACE_3D_MODEL_INSIGHTFACE_5PT = np.array(
    [
        [-225.0, 170.0, -135.0],  # Left eye
        [225.0, 170.0, -135.0],   # Right eye
        [0.0, 0.0, 0.0],          # Nose tip
        [-150.0, -150.0, -125.0], # Left mouth corner
        [150.0, -150.0, -125.0],  # Right mouth corner
    ],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# Rotation ↔ Euler
# ---------------------------------------------------------------------------

def rotation_matrix_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
    """
    Convert a 3×3 rotation matrix to Euler angles (pitch, yaw, roll) in degrees.

    Uses ZYX (yaw-pitch-roll / Tait-Bryan) convention:
        R = Rz(yaw) @ Ry(pitch) @ Rx(roll)

    Args:
        R: (3, 3) rotation matrix.

    Returns:
        Tuple of (pitch, yaw, roll) in **degrees**.

    Raises:
        ValueError: if *R* is not shape (3, 3).
    """
    if R.shape != (3, 3):
        raise ValueError(f"Expected 3×3 rotation matrix, got {R.shape}.")

    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6

    if not singular:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    else:
        # Gimbal-lock fallback
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw = math.atan2(-R[2, 0], sy)
        roll = 0.0

    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


def euler_to_rotation_matrix(
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
) -> np.ndarray:
    """
    Convert Euler angles (degrees) to a 3×3 rotation matrix.

    ZYX convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)

    Args:
        pitch_deg: Pitch angle in degrees (rotation about X).
        yaw_deg:   Yaw angle in degrees   (rotation about Y).
        roll_deg:  Roll angle in degrees   (rotation about Z).

    Returns:
        (3, 3) numpy rotation matrix.
    """
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    r = math.radians(roll_deg)

    Rx = np.array(
        [[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]],
        dtype=np.float64,
    )
    Ry = np.array(
        [[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]],
        dtype=np.float64,
    )
    Rz = np.array(
        [[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]],
        dtype=np.float64,
    )

    return Rz @ Ry @ Rx


# ---------------------------------------------------------------------------
# Head-pose estimation
# ---------------------------------------------------------------------------

def compute_head_pose_from_landmarks(
    landmarks_2d: np.ndarray,
    image_width: int,
    image_height: int,
    landmarks_3d: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """
    Estimate head pose (pitch, yaw, roll) from 2D facial landmarks using solvePnP.

    Args:
        landmarks_2d: (5, 2) array of 2D landmark coordinates in pixel space.
                      Expected order: [left_eye, right_eye, nose, left_mouth, right_mouth]
                      (InsightFace 5-point keypoints).
        image_width:  Image width in pixels (used to approximate focal length).
        image_height: Image height in pixels.
        landmarks_3d: Optional (5, 3) 3D reference model.  Defaults to the
                      InsightFace 5-point model.

    Returns:
        Tuple of (pitch, yaw, roll) in **degrees**.

    Raises:
        ValueError: if *landmarks_2d* does not have shape (N, 2) with N ≥ 4.
    """
    if landmarks_2d.ndim != 2 or landmarks_2d.shape[1] != 2:
        raise ValueError(
            f"landmarks_2d must be (N, 2), got {landmarks_2d.shape}."
        )
    if landmarks_2d.shape[0] < 4:
        raise ValueError("Need at least 4 landmark points for solvePnP.")

    if landmarks_3d is None:
        landmarks_3d = _FACE_3D_MODEL_INSIGHTFACE_5PT[: landmarks_2d.shape[0]]

    focal_length = float(image_width)
    center = (image_width / 2.0, image_height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, _ = cv2.solvePnP(
        landmarks_3d,
        landmarks_2d.astype(np.float64),
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_SQPNP,
    )
    if not success:
        return 0.0, 0.0, 0.0

    R, _ = cv2.Rodrigues(rvec)
    pitch, yaw, roll = rotation_matrix_to_euler(R)

    # EPNP/SQPNP can produce a 180° flip ambiguity when the z-axis sign is
    # indeterminate with few, small landmarks.  Detect by checking if the
    # computed "front" direction points behind the camera (positive z in
    # camera space means facing away).  If so, flip pitch by 180°.
    if abs(pitch) > 90:
        pitch = math.copysign(180 - abs(pitch), -pitch)

    return pitch, yaw, roll


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------

def normalize_vector(v: np.ndarray) -> np.ndarray:
    """
    Return the unit-length version of vector *v*.

    Args:
        v: Arbitrary-length numpy array.

    Returns:
        Normalized array with the same shape as *v*, or *v* unchanged if its
        norm is effectively zero.
    """
    norm = np.linalg.norm(v)
    if norm < 1e-10:
        return v.copy()
    return v / norm


def angle_between_vectors(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute the angle (in degrees) between two vectors *a* and *b*.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Angle in degrees in the range [0, 180].
    """
    a_norm = normalize_vector(a.ravel())
    b_norm = normalize_vector(b.ravel())
    cos_angle = np.clip(np.dot(a_norm, b_norm), -1.0, 1.0)
    return math.degrees(math.acos(cos_angle))


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------

def build_intrinsic_matrix(
    focal_x: float,
    focal_y: float,
    cx: float,
    cy: float,
) -> np.ndarray:
    """
    Build a 3×3 camera intrinsic matrix K.

    Args:
        focal_x: Focal length along X axis (pixels).
        focal_y: Focal length along Y axis (pixels).
        cx: Principal point X (pixels).
        cy: Principal point Y (pixels).

    Returns:
        (3, 3) intrinsic matrix.
    """
    return np.array(
        [[focal_x, 0.0, cx], [0.0, focal_y, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def project_points(
    points_3d: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """
    Project 3D points into 2D image coordinates.

    Args:
        points_3d: (N, 3) array of 3D points in world space.
        R: (3, 3) rotation matrix (world → camera).
        t: (3,) or (3, 1) translation vector (world → camera).
        K: (3, 3) camera intrinsic matrix.

    Returns:
        (N, 2) array of projected 2D points (pixel coordinates).
    """
    t = t.ravel()
    # Transform to camera space
    pts_cam = (R @ points_3d.T).T + t  # (N, 3)
    # Project
    z = pts_cam[:, 2:3]
    z = np.where(np.abs(z) < 1e-8, 1e-8, z)  # avoid divide-by-zero
    pts_norm = pts_cam[:, :2] / z
    # Apply intrinsics
    pts_2d = (K[:2, :2] @ pts_norm.T).T + K[:2, 2]
    return pts_2d


def compute_relative_pose(
    R1: np.ndarray,
    t1: np.ndarray,
    R2: np.ndarray,
    t2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the relative rotation and translation from camera 1 to camera 2.

    Args:
        R1: (3, 3) rotation matrix of camera 1.
        t1: (3,) translation of camera 1.
        R2: (3, 3) rotation matrix of camera 2.
        t2: (3,) translation of camera 2.

    Returns:
        Tuple (R_rel, t_rel) where R_rel @ p1 + t_rel = p2.
    """
    R_rel = R2 @ R1.T
    t_rel = t2 - R_rel @ t1
    return R_rel, t_rel
