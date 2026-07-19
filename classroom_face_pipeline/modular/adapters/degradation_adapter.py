from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.runtime import DeviceContext


@dataclass(frozen=True)
class DegradationVariant:
    source_composite_ref: str
    semantic_base_key: str
    variant_key: str
    variant_index: int
    seed: int
    degraded_rgb: object
    operations: tuple[dict[str, object], ...]
    metrics: dict[str, float]


@dataclass(frozen=True)
class DegradationBatchResult:
    variants: tuple[DegradationVariant, ...]
    adapter_manifest_hash: str


class DegradationAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    adapter_manifest_hash: str

    def degrade(
        self,
        *,
        composite_records: object,
        camera_profile: object,
        policy: object,
        device_context: DeviceContext,
    ) -> DegradationBatchResult: ...


class DeterministicDegradationAdapter:
    adapter_name = "deterministic_camera_degradation_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(self, *, quality_score: float = 0.9, fail: bool = False) -> None:
        self.quality_score = quality_score
        self.fail = fail
        self.adapter_manifest_hash = canonical_hash(
            {"adapter": self.adapter_name, "version": self.adapter_version, "quality_score": quality_score}
        )

    def degrade(
        self,
        *,
        composite_records: object,
        camera_profile: object,
        policy: object,
        device_context: DeviceContext,
    ) -> DegradationBatchResult:
        if self.fail:
            raise RuntimeError("MODEL_CAMERA_DEGRADATION_FAILED")
        variants: list[DegradationVariant] = []
        for record in composite_records:  # type: ignore[assignment]
            rgb = np.asarray(record["composite_rgb"], dtype=np.uint8)
            for variant_index in range(int(policy.variants_per_composite)):
                seed = int(policy.global_seed) + int(record["source_hash_int"]) + variant_index * 7919
                rng = np.random.default_rng(seed)
                scale = _sample_float(rng, camera_profile.downscale_range)
                blur_sigma = _sample_float(rng, camera_profile.blur_sigma_range)
                noise_std = _sample_float(rng, camera_profile.noise_std_range)
                jpeg_quality = int(rng.integers(camera_profile.jpeg_quality_range[0], camera_profile.jpeg_quality_range[1] + 1))
                degraded = _resize_down_up(rgb, scale)
                degraded = _gaussian_blur(degraded, blur_sigma)
                degraded = _add_noise(degraded, noise_std, rng)
                degraded = _jpeg_roundtrip(degraded, jpeg_quality)
                variant_key = canonical_hash(
                    {
                        "semantic_base_key": record["semantic_base_key"],
                        "profile": camera_profile.profile_hash,
                        "policy": policy.policy_hash,
                        "seed": seed,
                        "variant_index": variant_index,
                    }
                )[:24]
                operations = (
                    {
                        "name": "resize_down_up",
                        "params": {"scale": scale, "interpolation_down": "area", "interpolation_up": "linear"},
                    },
                    {"name": "gaussian_blur", "params": {"sigma": blur_sigma}},
                    {"name": "additive_sensor_noise", "params": {"std": noise_std}},
                    {"name": "jpeg_compression", "params": {"quality": jpeg_quality}},
                )
                variants.append(
                    DegradationVariant(
                        source_composite_ref=str(record["composite_ref"]),
                        semantic_base_key=str(record["semantic_base_key"]),
                        variant_key=variant_key,
                        variant_index=variant_index,
                        seed=seed,
                        degraded_rgb=degraded,
                        operations=operations,
                        metrics={"quality_score": float(self.quality_score), "noise_std": float(noise_std), "blur_sigma": float(blur_sigma)},
                    )
                )
        return DegradationBatchResult(variants=tuple(variants), adapter_manifest_hash=self.adapter_manifest_hash)


def _sample_float(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    return float(rng.uniform(float(bounds[0]), float(bounds[1])))


def _resize_down_up(rgb: np.ndarray, scale: float) -> np.ndarray:
    height, width = rgb.shape[:2]
    small = cv2.resize(rgb, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def _gaussian_blur(rgb: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return rgb
    kernel = max(3, int(round(sigma * 4)) | 1)
    return cv2.GaussianBlur(rgb, (kernel, kernel), sigmaX=sigma)


def _add_noise(rgb: np.ndarray, noise_std: float, rng: np.random.Generator) -> np.ndarray:
    if noise_std <= 0:
        return rgb
    noise = rng.normal(0.0, noise_std, size=rgb.shape)
    return np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("MODEL_CAMERA_DEGRADATION_OUTPUT_INVALID")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("MODEL_CAMERA_DEGRADATION_OUTPUT_INVALID")
    return decoded
