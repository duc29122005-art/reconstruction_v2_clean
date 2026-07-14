from __future__ import annotations

import math
from dataclasses import dataclass


Matrix3x3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class CropTransform:
    source_coordinate_system: str
    target_coordinate_system: str
    matrix_3x3: Matrix3x3
    inverse_matrix_3x3: Matrix3x3
    round_trip_error: float


def affine_rect_to_crop(
    *,
    rect_xyxy: tuple[float, float, float, float],
    output_size: tuple[int, int],
    source_coordinate_system: str,
    target_coordinate_system: str,
) -> CropTransform:
    left, top, right, bottom = rect_xyxy
    width = right - left
    height = bottom - top
    if width <= 0.0 or height <= 0.0:
        raise ValueError("SYSTEM_CROP_TRANSFORM_SINGULAR")
    out_w, out_h = output_size
    sx = out_w / width
    sy = out_h / height
    matrix: Matrix3x3 = ((sx, 0.0, -left * sx), (0.0, sy, -top * sy), (0.0, 0.0, 1.0))
    inverse: Matrix3x3 = ((1.0 / sx, 0.0, left), (0.0, 1.0 / sy, top), (0.0, 0.0, 1.0))
    return CropTransform(
        source_coordinate_system=source_coordinate_system,
        target_coordinate_system=target_coordinate_system,
        matrix_3x3=matrix,
        inverse_matrix_3x3=inverse,
        round_trip_error=round_trip_error(matrix, inverse),
    )


def compose(
    left: Matrix3x3,
    right: Matrix3x3,
) -> Matrix3x3:
    return tuple(
        tuple(sum(left[row][idx] * right[idx][col] for idx in range(3)) for col in range(3))
        for row in range(3)
    )  # type: ignore[return-value]


def invert_affine(matrix: Matrix3x3) -> Matrix3x3:
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    det = a * e - b * d
    if math.fabs(det) < 1e-12:
        raise ValueError("SYSTEM_CROP_TRANSFORM_SINGULAR")
    inv_a = e / det
    inv_b = -b / det
    inv_d = -d / det
    inv_e = a / det
    inv_c = -(inv_a * c + inv_b * f)
    inv_f = -(inv_d * c + inv_e * f)
    return ((inv_a, inv_b, inv_c), (inv_d, inv_e, inv_f), (0.0, 0.0, 1.0))


def round_trip_error(matrix: Matrix3x3, inverse: Matrix3x3) -> float:
    product = compose(matrix, inverse)
    identity: Matrix3x3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    return max(abs(product[row][col] - identity[row][col]) for row in range(3) for col in range(3))


def transform_point(matrix: Matrix3x3, point: tuple[float, float]) -> tuple[float, float]:
    x, y = point
    return (
        matrix[0][0] * x + matrix[0][1] * y + matrix[0][2],
        matrix[1][0] * x + matrix[1][1] * y + matrix[1][2],
    )

