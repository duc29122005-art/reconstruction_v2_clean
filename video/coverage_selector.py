"""
Coverage-aware observation selector for identity-level reconstruction.

The existing selector keeps diverse yaw frames. This selector works on rich
FaceObservation records and tries to cover semantic face regions while still
rejecting near-duplicates and low-quality observations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List

import numpy as np

from observations.face_observation import FaceObservation
from utils.logger import get_logger

log = get_logger(__name__)


DEFAULT_REGIONS = (
    "frontal_nose",
    "yaw_left",
    "yaw_right",
    "upper_face",
    "lower_face",
)


@dataclass(frozen=True)
class CoverageSelectionConfig:
    """Configuration for coverage-aware frame selection."""

    max_total: int = 40
    max_per_region: int = 4
    min_quality_score: float = 0.15
    min_pose_gap_deg: float = 8.0
    min_time_gap_ms: float = 80.0
    target_regions: tuple[str, ...] = DEFAULT_REGIONS


@dataclass(frozen=True)
class CoverageSelectionReport:
    """Selection summary for diagnostics and quality reporting."""

    selected_count: int
    candidate_count: int
    region_counts: Dict[str, int]
    yaw_min: float
    yaw_max: float
    mean_quality: float
    missing_regions: List[str] = field(default_factory=list)


class CoverageAwareSelector:
    """
    Select per-identity observations by quality and face-region coverage.

    Regions are estimated from pose. The names describe observation coverage,
    not strict anatomical truth, because tiny unconstrained faces often make
    exact visible-region segmentation unreliable.
    """

    def __init__(self, config: CoverageSelectionConfig | None = None) -> None:
        self._config = config or CoverageSelectionConfig()

    def select(self, observations: Iterable[FaceObservation]) -> List[FaceObservation]:
        """Return selected observations sorted by timestamp."""
        candidates = [
            obs for obs in observations
            if obs.passed_quality and obs.quality_score >= self._config.min_quality_score
        ]
        if not candidates:
            log.warning("CoverageAwareSelector received no usable observations.")
            return []

        ranked_by_region: Dict[str, List[FaceObservation]] = {
            region: [] for region in self._config.target_regions
        }
        for obs in candidates:
            region = self.region_for_observation(obs)
            ranked_by_region.setdefault(region, []).append(obs)

        selected: List[FaceObservation] = []
        for region in self._config.target_regions:
            region_candidates = sorted(
                ranked_by_region.get(region, []),
                key=self.score_observation,
                reverse=True,
            )
            for obs in region_candidates:
                if len([s for s in selected if self.region_for_observation(s) == region]) >= self._config.max_per_region:
                    break
                if self._is_near_duplicate(obs, selected):
                    continue
                selected.append(obs)

        if len(selected) < min(self._config.max_total, len(candidates)):
            remaining = sorted(candidates, key=self.score_observation, reverse=True)
            for obs in remaining:
                if len(selected) >= self._config.max_total:
                    break
                selected_ids = {item.observation_id for item in selected}
                if obs.observation_id in selected_ids or self._is_near_duplicate(obs, selected):
                    continue
                selected.append(obs)

        selected = sorted(selected[: self._config.max_total], key=lambda obs: obs.timestamp_ms)
        log.info(
            "Coverage selection: %d / %d observations selected.",
            len(selected),
            len(candidates),
        )
        return selected

    def report(self, observations: Iterable[FaceObservation], selected: List[FaceObservation]) -> CoverageSelectionReport:
        """Build a diagnostic report for a selection result."""
        obs_list = list(observations)
        region_counts = {region: 0 for region in self._config.target_regions}
        for obs in selected:
            region = self.region_for_observation(obs)
            region_counts[region] = region_counts.get(region, 0) + 1

        yaws = [obs.yaw for obs in selected]
        quality = [obs.quality_score for obs in selected]
        missing = [region for region in self._config.target_regions if region_counts.get(region, 0) == 0]
        return CoverageSelectionReport(
            selected_count=len(selected),
            candidate_count=len(obs_list),
            region_counts=region_counts,
            yaw_min=float(min(yaws)) if yaws else 0.0,
            yaw_max=float(max(yaws)) if yaws else 0.0,
            mean_quality=float(np.mean(quality)) if quality else 0.0,
            missing_regions=missing,
        )

    @staticmethod
    def region_for_observation(observation: FaceObservation) -> str:
        """Estimate which face-coverage region an observation contributes."""
        yaw = float(observation.yaw)
        pitch = float(observation.pitch)
        if pitch <= -22.0:
            return "upper_face"
        if pitch >= 22.0:
            return "lower_face"
        if yaw <= -18.0:
            return "yaw_left"
        if yaw >= 18.0:
            return "yaw_right"
        return "frontal_nose"

    @staticmethod
    def score_observation(observation: FaceObservation) -> float:
        """Score an observation for reconstruction usefulness."""
        size_score = float(np.clip(observation.face_size / 120.0, 0.0, 1.0))
        sharp_score = float(np.clip(np.log1p(observation.sharpness) / np.log1p(120.0), 0.0, 1.0))
        pose_bonus = min(abs(observation.yaw), 45.0) / 45.0 * 0.10
        visibility = 1.0 - float(np.clip(observation.occlusion_score, 0.0, 1.0))
        return float(
            0.30 * observation.quality_score
            + 0.20 * sharp_score
            + 0.15 * size_score
            + 0.15 * observation.det_score
            + 0.10 * observation.landmark_stability
            + 0.05 * observation.illumination_score
            + 0.05 * visibility
            + pose_bonus
        )

    def _is_near_duplicate(self, observation: FaceObservation, selected: List[FaceObservation]) -> bool:
        """Return true when an observation is too similar to an already-selected one."""
        for existing in selected:
            same_source = observation.source == existing.source
            time_gap = abs(observation.timestamp_ms - existing.timestamp_ms)
            pose_gap = self._pose_gap(observation, existing)
            if same_source and time_gap < self._config.min_time_gap_ms:
                return True
            if pose_gap < self._config.min_pose_gap_deg and time_gap < self._config.min_time_gap_ms * 3.0:
                return True
        return False

    @staticmethod
    def _pose_gap(a: FaceObservation, b: FaceObservation) -> float:
        """Euclidean pose distance in pitch/yaw/roll space."""
        da = np.array([a.pitch, a.yaw, a.roll], dtype=np.float64)
        db = np.array([b.pitch, b.yaw, b.roll], dtype=np.float64)
        return float(np.linalg.norm(da - db))
