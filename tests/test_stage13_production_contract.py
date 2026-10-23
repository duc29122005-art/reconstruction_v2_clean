from __future__ import annotations

from classroom_face_pipeline.modular.stage13_contract import (
    EMOTION_INTENSITIES,
    EXPECTED_IMAGES_PER_IDENTITY,
    emotion_provenance,
    required_sample_keys,
)
from run_pipeline import (
    PRODUCTION_SAMPLE_ONE_PER_N_FRAMES,
    PRODUCTION_SAMPLING_TIMELINE_FPS,
    PRODUCTION_VIDEO_LIMIT_SECONDS,
)
from scripts.run_real_video_stage01_13_dataset import _stage13_intensity_directory


def test_stage13_contract_has_exactly_55_unique_samples() -> None:
    keys = required_sample_keys()
    assert EXPECTED_IMAGES_PER_IDENTITY == 55
    assert len(keys) == len({key.value for key in keys}) == 55
    assert EMOTION_INTENSITIES["happy"] == (0.5, 0.8, 1.0, 1.3, 1.5)
    assert EMOTION_INTENSITIES["sad"] == (0.5, 0.8, 1.0, 1.3, 1.5)


def test_synthetic_emotion_metadata_contract() -> None:
    for emotion in ("happy", "sad"):
        row = emotion_provenance(emotion)
        assert row["emotion_source"] == "synthetic_flame_preset"
        assert row["emotion_observed"] is False


def test_neutral_metadata_is_not_claimed_as_observed_or_synthetic_emotion() -> None:
    row = emotion_provenance("neutral")
    assert row == {"emotion_source": "approved_neutral_rig", "emotion_observed": False}


def test_production_input_is_limited_to_first_minute() -> None:
    assert PRODUCTION_VIDEO_LIMIT_SECONDS == 60.0
    assert PRODUCTION_SAMPLING_TIMELINE_FPS == 30.0
    assert PRODUCTION_SAMPLE_ONE_PER_N_FRAMES == 30


def test_dataset_packager_uses_renderer_intensity_directory_format() -> None:
    assert _stage13_intensity_directory(0.0) == "intensity_0"
    assert _stage13_intensity_directory(0.5) == "intensity_0.5"
    assert _stage13_intensity_directory(1.0) == "intensity_1"
    assert _stage13_intensity_directory(1.3) == "intensity_1.3"
