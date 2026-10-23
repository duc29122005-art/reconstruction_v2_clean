from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np

from classroom_face_pipeline.modular.adapters.emotion_preset_adapter import (
    DeterministicEmotionPresetAdapter,
    EmotionPresetAdapter,
    EmotionPresetResult,
)
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


@dataclass(frozen=True)
class EmotionPresetPolicy:
    policy_name: str = "deterministic_emotion_preset_policy"
    policy_version: str = "1.0.0"
    required_emotions: tuple[str, ...] = ("neutral", "happy", "sad")
    supported_intensity_range: tuple[float, float] = (0.0, 1.0)
    default_intensity: float = 1.0
    maximum_expression_delta_norm: float = 1.0
    maximum_jaw_delta_norm: float = 0.25
    minimum_neutral_confidence: float = 0.5
    require_mouth_region_for_happy: bool = True
    require_brow_region_for_sad: bool = True
    allow_region_restricted_preset: bool = True


class RealStage12EmotionPresetWorker:
    worker_name = "real_stage12_emotion_presets"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(self, *, emotion_adapter: EmotionPresetAdapter | None = None, policy: EmotionPresetPolicy | None = None) -> None:
        self.emotion_adapter = emotion_adapter or DeterministicEmotionPresetAdapter()
        if self.emotion_adapter.fixture_only:
            self.fixture_only = True
        self.policy = policy or EmotionPresetPolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        (stage11,) = _refs(context)
        stage11_root = context.package_store.joinpath(*stage11.package_path.split("/"))
        identity_metrics = {
            str(row["identity_key"]): row
            for row in _read_jsonl(stage11_root / "metrics" / "identity_neutral_rig_summary.jsonl")
        }
        identity_root = stage11_root / "rig" / "identities"
        identity_results: dict[str, EmotionPresetResult] = {}
        identity_rows: list[dict[str, object]] = []
        identity_hashes: dict[str, str] = {}
        for identity_dir in sorted(identity_root.iterdir(), key=lambda path: path.name):
            if not identity_dir.is_dir():
                continue
            identity_key = identity_dir.name
            metrics = identity_metrics.get(identity_key, {})
            if metrics.get("gate_recommendation") == "rejected":
                identity_rows.append(
                    {
                        "identity_key": identity_key,
                        "gate_recommendation": "rejected",
                        "reason_code": "QUALITY_NEUTRAL_RIG_SUPPORT_INSUFFICIENT",
                    }
                )
                continue
            neutral_expr_path = identity_dir / "neutral_expression.npy"
            neutral_jaw_path = identity_dir / "neutral_jaw_pose.npy"
            if not neutral_expr_path.is_file() or not neutral_jaw_path.is_file():
                identity_rows.append(
                    {
                        "identity_key": identity_key,
                        "gate_recommendation": "rejected",
                        "reason_code": "DEPENDENCY_IDENTITY_ARTIFACT_MISSING",
                    }
                )
                continue
            neutral_hash = file_sha256(neutral_expr_path)
            neutral_expression = np.load(neutral_expr_path)
            neutral_jaw = np.load(neutral_jaw_path)
            result = self.emotion_adapter.create_presets(
                neutral_rig={
                    "neutral_expression": neutral_expression,
                    "neutral_jaw": neutral_jaw,
                    "expression_dimension": int(neutral_expression.shape[0]),
                    "neutral_rig_hash": neutral_hash,
                },
                policy=self.policy,
                device_context=context.device_context,
            )
            _validate_result(result, neutral_hash, int(neutral_expression.shape[0]), self.policy)
            gate, reason = _gate(result, self.policy)
            identity_results[identity_key] = result
            identity_hashes[identity_key] = neutral_hash
            identity_rows.append(
                {
                    "identity_key": identity_key,
                    "gate_recommendation": gate,
                    "reason_code": reason,
                }
            )
        if not identity_results:
            raise ValueError("MODEL_EMOTION_PRESET_OUTPUT_INVALID")
        first_identity = sorted(identity_results)[0]
        result = identity_results[first_identity]
        identity_gates = [str(row["gate_recommendation"]) for row in identity_rows]
        if all(identity_gate == "approved" for identity_gate in identity_gates):
            gate = "approved"
            reason = "emotion_preset_policy_approved"
        elif all(identity_gate == "rejected" for identity_gate in identity_gates):
            gate = "rejected"
            reason = "QUALITY_EMOTION_PRESET_INCOMPLETE"
        else:
            gate = "review_required"
            reason = "QUALITY_EMOTION_PRESET_IDENTITY_PARTIAL"
        paths = _write_artifacts(
            context=context,
            stage11=stage11,
            result=result,
            policy=self.policy,
            adapter=self.emotion_adapter,
            gate=gate,
            reason=reason,
            identity_results=identity_results,
            identity_hashes=identity_hashes,
            identity_rows=identity_rows,
        )
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=(_package_lineage(stage11),),
            input_identity_hashes=(stage11.content_hash,) + tuple(identity_hashes[key] for key in sorted(identity_hashes)),
        )
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={
                "fixture_only": False,
                "publication_eligible": True,
                "gate_recommendation": gate,
                "identity_count": len(identity_results),
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="emotion_preset_package",
        )


def _refs(context: WorkerExecutionContext):
    refs = {package.stage_id: package for package in context.resolved_input.upstream_packages}
    if "11_neutral_rig" not in refs:
        raise ValueError("DEPENDENCY_NOT_AVAILABLE: ['11_neutral_rig']")
    return (refs["11_neutral_rig"],)


def _validate_result(result: EmotionPresetResult, neutral_hash: str, expression_dimension: int, policy: EmotionPresetPolicy) -> None:
    arrays = (
        np.asarray(result.neutral_expression_delta),
        np.asarray(result.neutral_jaw_delta),
        np.asarray(result.happy_expression_delta),
        np.asarray(result.happy_jaw_delta),
        np.asarray(result.sad_expression_delta),
        np.asarray(result.sad_jaw_delta),
    )
    if result.neutral_rig_hash != neutral_hash:
        raise ValueError("LINEAGE_NEUTRAL_RIG_HASH_MISMATCH")
    if arrays[0].shape != (expression_dimension,) or arrays[2].shape != (expression_dimension,) or arrays[4].shape != (expression_dimension,):
        raise ValueError("CONTRACT_EMOTION_PRESET_EXPRESSION_DIMENSION_INVALID")
    if arrays[1].shape != (3,) or arrays[3].shape != (3,) or arrays[5].shape != (3,):
        raise ValueError("CONTRACT_EMOTION_PRESET_JAW_DIMENSION_INVALID")
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("MODEL_EMOTION_PRESET_OUTPUT_INVALID")
    if not np.allclose(arrays[0], 0.0) or not np.allclose(arrays[1], 0.0):
        raise ValueError("CONTRACT_NEUTRAL_ZERO_DELTA_INVALID")
    if np.linalg.norm(arrays[2]) > policy.maximum_expression_delta_norm or np.linalg.norm(arrays[4]) > policy.maximum_expression_delta_norm:
        raise ValueError("CONTRACT_EMOTION_PRESET_DELTA_INVALID")
    if np.linalg.norm(arrays[3]) > policy.maximum_jaw_delta_norm or np.linalg.norm(arrays[5]) > policy.maximum_jaw_delta_norm:
        raise ValueError("CONTRACT_EMOTION_PRESET_DELTA_INVALID")
    low, high = policy.supported_intensity_range
    if low < 0 or high <= low or not (low <= policy.default_intensity <= high):
        raise ValueError("CONTRACT_EMOTION_INTENSITY_RANGE_INVALID")


def _gate(result: EmotionPresetResult, policy: EmotionPresetPolicy) -> tuple[str, str]:
    statuses = {row["emotion"]: row["validation_status"] for row in result.validation_rows}  # type: ignore[index]
    if any(statuses.get(emotion) != "valid" for emotion in policy.required_emotions):
        if policy.allow_region_restricted_preset and all(emotion in statuses for emotion in policy.required_emotions):
            return "review_required", "QUALITY_EMOTION_PRESET_REGION_RESTRICTED"
        return "rejected", "QUALITY_EMOTION_PRESET_INCOMPLETE"
    return "approved", "emotion_preset_policy_approved"


def _write_artifacts(**kwargs) -> tuple[tuple[str, Path], ...]:
    cap = kwargs["context"].workspace_capability
    result = kwargs["result"]
    policy = kwargs["policy"]
    adapter = kwargs["adapter"]
    gate = kwargs["gate"]
    reason = kwargs["reason"]
    lineage = cap.write_text("manifests/source_lineage.json", json.dumps({"stage11": _package_lineage(kwargs["stage11"]), "neutral_rig_hash": result.neutral_rig_hash}, sort_keys=True))
    policy_path = cap.write_text("manifests/emotion_policy.json", json.dumps(_plain(policy), sort_keys=True))
    au_path = cap.write_text("manifests/au_mapping_manifest.json", json.dumps(_plain(result.preset_manifest), sort_keys=True))
    rig_ref = cap.write_text("manifests/neutral_rig_ref.json", json.dumps({"neutral_rig_hash": result.neutral_rig_hash}, sort_keys=True))
    neutral = cap.write_text("presets/neutral_zero_delta.json", json.dumps(result.preset_manifest["neutral"], sort_keys=True))
    happy = cap.write_text("presets/happy_preset.json", json.dumps(result.preset_manifest["happy"], sort_keys=True))
    sad = cap.write_text("presets/sad_preset.json", json.dumps(result.preset_manifest["sad"], sort_keys=True))
    happy_expr = cap.write_bytes("deltas/happy_expression_delta.npy", _npy(np.asarray(result.happy_expression_delta, dtype=np.float32)))
    happy_jaw = cap.write_bytes("deltas/happy_jaw_delta.npy", _npy(np.asarray(result.happy_jaw_delta, dtype=np.float32)))
    sad_expr = cap.write_bytes("deltas/sad_expression_delta.npy", _npy(np.asarray(result.sad_expression_delta, dtype=np.float32)))
    sad_jaw = cap.write_bytes("deltas/sad_jaw_delta.npy", _npy(np.asarray(result.sad_jaw_delta, dtype=np.float32)))
    validation = _write_jsonl(cap, "validation/preset_validation.jsonl", list(result.validation_rows))
    restrictions = cap.write_text("validation/region_restriction_manifest.json", json.dumps(_plain(result.region_restrictions), sort_keys=True))
    intensity = cap.write_text("validation/intensity_range_manifest.json", json.dumps(_plain(result.intensity_ranges), sort_keys=True))
    identity_artifacts: list[tuple[str, Path]] = []
    for identity_key, identity_result in sorted(kwargs["identity_results"].items()):
        root = f"presets/identities/{identity_key}"
        identity_artifacts.extend(
            (
                ("happy_expression_delta", cap.write_bytes(f"{root}/happy_expression_delta.npy", _npy(np.asarray(identity_result.happy_expression_delta, dtype=np.float32)))),
                ("happy_jaw_delta", cap.write_bytes(f"{root}/happy_jaw_delta.npy", _npy(np.asarray(identity_result.happy_jaw_delta, dtype=np.float32)))),
                ("sad_expression_delta", cap.write_bytes(f"{root}/sad_expression_delta.npy", _npy(np.asarray(identity_result.sad_expression_delta, dtype=np.float32)))),
                ("sad_jaw_delta", cap.write_bytes(f"{root}/sad_jaw_delta.npy", _npy(np.asarray(identity_result.sad_jaw_delta, dtype=np.float32)))),
                (
                    "emotion_preset_descriptor",
                    cap.write_text(
                        f"{root}/preset_descriptor.json",
                        json.dumps(
                            {
                                "identity_key": identity_key,
                                "neutral_rig_hash": kwargs["identity_hashes"][identity_key],
                                "preset_manifest": _plain(identity_result.preset_manifest),
                            },
                            sort_keys=True,
                        ),
                    ),
                ),
            )
        )
    identity = _write_jsonl(cap, "metrics/identity_emotion_preset_summary.jsonl", kwargs["identity_rows"])
    stage = cap.write_text("metrics/stage_emotion_preset_summary.json", json.dumps({"schema_name": "emotion_preset_package", "gate_recommendation": gate, "reason_code": reason, "identity_count": len(kwargs["identity_results"])}, sort_keys=True))
    package = cap.write_text("outputs/emotion_preset_package.json", json.dumps({"schema_name": "emotion_preset_package", "schema_version": "1.0.0", "fixture_only": False, "publication_eligible": True}, sort_keys=True))
    return (
        ("emotion_preset_descriptor", lineage),
        ("emotion_preset_policy", policy_path),
        ("au_composition", au_path),
        ("emotion_preset_descriptor", rig_ref),
        ("neutral_zero_delta_preset", neutral),
        ("emotion_preset_descriptor", happy),
        ("emotion_preset_descriptor", sad),
        ("happy_expression_delta", happy_expr),
        ("happy_jaw_delta", happy_jaw),
        ("sad_expression_delta", sad_expr),
        ("sad_jaw_delta", sad_jaw),
        ("per_preset_validation", validation),
        ("region_restrictions", restrictions),
        ("intensity_ranges", intensity),
        ("per_preset_validation", identity),
        ("per_preset_validation", stage),
        ("emotion_preset_package", package),
    ) + tuple(identity_artifacts)


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    shape = dtype = None
    if path.suffix == ".npy":
        arr = np.load(path)
        shape = tuple(arr.shape)
        dtype = str(arr.dtype)
    media_type = "application/x-npy" if path.suffix == ".npy" else ("application/x-jsonlines" if path.suffix == ".jsonl" else "application/json")
    return ArtifactDescriptor(path.relative_to(root).as_posix(), role, media_type, file_sha256(path), path.stat().st_size, shape, dtype)


def _npy(array) -> bytes:
    buffer = BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def _write_jsonl(cap, relative_path: str, rows: list[dict[str, object]]) -> Path:
    text = "\n".join(json.dumps(_plain(row), sort_keys=True) for row in rows)
    if text:
        text += "\n"
    return cap.write_text(relative_path, text)


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    text = path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines()] if text else []


def _package_lineage(package) -> dict[str, str]:
    return {"stage_id": package.stage_id, "version": package.version, "content_hash": package.content_hash, "archive_hash": package.archive_hash, "schema_name": package.schema_name}


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _plain(item) for key, item in asdict(value).items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
