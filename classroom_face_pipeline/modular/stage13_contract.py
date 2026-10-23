from __future__ import annotations

from dataclasses import dataclass


VIEWS = ("front", "right_15", "left_15", "up_15", "down_15")
EMOTION_INTENSITIES = {
    "neutral": (0.0,),
    "happy": (0.5, 0.8, 1.0, 1.3, 1.5),
    "sad": (0.5, 0.8, 1.0, 1.3, 1.5),
}


@dataclass(frozen=True, order=True)
class Stage13SampleKey:
    emotion: str
    intensity: float
    view: str

    @property
    def value(self) -> str:
        return f"{self.emotion}/{self.intensity:.1f}/{self.view}"


def required_sample_keys() -> tuple[Stage13SampleKey, ...]:
    return tuple(
        Stage13SampleKey(emotion, intensity, view)
        for emotion, intensities in EMOTION_INTENSITIES.items()
        for intensity in intensities
        for view in VIEWS
    )


EXPECTED_IMAGES_PER_IDENTITY = len(required_sample_keys())
assert EXPECTED_IMAGES_PER_IDENTITY == 55


def emotion_provenance(emotion: str) -> dict[str, object]:
    if emotion == "neutral":
        return {
            "emotion_source": "approved_neutral_rig",
            "emotion_observed": False,
        }
    if emotion in {"happy", "sad"}:
        return {
            "emotion_source": "synthetic_flame_preset",
            "emotion_observed": False,
        }
    raise ValueError(f"Unsupported Stage 13 emotion: {emotion}")
