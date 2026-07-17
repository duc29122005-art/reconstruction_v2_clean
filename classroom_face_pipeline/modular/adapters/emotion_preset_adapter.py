from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.runtime import DeviceContext


@dataclass(frozen=True)
class EmotionPresetResult:
    neutral_expression_delta: object
    neutral_jaw_delta: object
    happy_expression_delta: object
    happy_jaw_delta: object
    sad_expression_delta: object
    sad_jaw_delta: object
    preset_manifest: object
    validation_rows: object
    region_restrictions: object
    intensity_ranges: object
    model_manifest_hash: str
    neutral_rig_hash: str


class EmotionPresetAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    model_manifest_hash: str

    def create_presets(
        self,
        *,
        neutral_rig: object,
        policy: object,
        device_context: DeviceContext,
    ) -> EmotionPresetResult: ...


class DeterministicEmotionPresetAdapter:
    adapter_name = "deterministic_emotion_preset_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(self, *, expression_dimension: int = 6, disable_emotions: tuple[str, ...] = (), fail: bool = False) -> None:
        self.expression_dimension = expression_dimension
        self.disable_emotions = set(disable_emotions)
        self.fail = fail
        self.model_manifest_hash = canonical_hash({"adapter": self.adapter_name, "version": self.adapter_version, "expression_dimension": expression_dimension})

    def create_presets(self, *, neutral_rig: object, policy: object, device_context: DeviceContext) -> EmotionPresetResult:
        if self.fail:
            raise RuntimeError("MODEL_EMOTION_PRESET_LOAD_FAILED")
        rig = dict(neutral_rig)  # type: ignore[arg-type]
        dim = int(rig["expression_dimension"])
        neutral_expr = np.zeros((dim,), dtype=np.float32)
        neutral_jaw = np.zeros((3,), dtype=np.float32)
        happy_expr = np.zeros((dim,), dtype=np.float32)
        sad_expr = np.zeros((dim,), dtype=np.float32)
        happy_expr[0] = 0.12
        if dim > 1:
            happy_expr[1] = 0.08
            sad_expr[1] = -0.08
        if dim > 2:
            sad_expr[2] = 0.06
        happy_jaw = np.asarray([0.02, 0.0, 0.0], dtype=np.float32)
        sad_jaw = np.asarray([0.0, 0.0, 0.0], dtype=np.float32)
        emotions = ("neutral", "happy", "sad")
        validation_rows = []
        for emotion in emotions:
            validation_rows.append({"emotion": emotion, "validation_status": "disabled" if emotion in self.disable_emotions else "valid", "reason_code": None if emotion not in self.disable_emotions else "QUALITY_EMOTION_PRESET_REGION_RESTRICTED"})
        return EmotionPresetResult(
            neutral_expression_delta=neutral_expr,
            neutral_jaw_delta=neutral_jaw,
            happy_expression_delta=happy_expr,
            happy_jaw_delta=happy_jaw,
            sad_expression_delta=sad_expr,
            sad_jaw_delta=sad_jaw,
            preset_manifest={
                "neutral": {"type": "zero_delta_reference", "au_composition": []},
                "happy": {"au_composition": ["AU6", "AU12", "AU25"]},
                "sad": {"au_composition": ["AU1", "AU4", "AU15", "AU17"]},
            },
            validation_rows=validation_rows,
            region_restrictions={"happy": ["mouth"] if "happy" in self.disable_emotions else [], "sad": ["brow"] if "sad" in self.disable_emotions else []},
            intensity_ranges={emotion: {"min": 0.0, "default": 1.0, "max": 1.0} for emotion in emotions},
            model_manifest_hash=self.model_manifest_hash,
            neutral_rig_hash=str(rig["neutral_rig_hash"]),
        )
