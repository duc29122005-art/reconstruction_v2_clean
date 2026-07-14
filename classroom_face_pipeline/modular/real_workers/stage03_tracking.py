from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from classroom_face_pipeline.modular.adapters.tracking_adapter import (
    BaselineTrackingAdapter,
    TrackingAdapter,
)
from classroom_face_pipeline.modular.foundation import file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext
from classroom_face_pipeline.modular.tracking import TrackingPolicy, parse_detection_rows
from classroom_face_pipeline.modular.tracking.metrics import ambiguity_summary, tracking_summary


class RealStage03TrackingWorker:
    worker_name = "real_stage03_tracking"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        tracking_adapter: TrackingAdapter | None = None,
        policy: TrackingPolicy | None = None,
    ) -> None:
        self.tracking_adapter = tracking_adapter or BaselineTrackingAdapter()
        if self.tracking_adapter.fixture_only:
            self.fixture_only = True
        self.policy = policy or TrackingPolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        stage02 = _single_stage02_ref(context)
        stage02_root = context.package_store.joinpath(*stage02.package_path.split("/"))
        detection_rows_path = stage02_root / "detections" / "detections.jsonl"
        if not detection_rows_path.exists():
            raise ValueError("CONTRACT_DETECTION_ROWS_MISSING")
        rows = _read_jsonl(detection_rows_path)
        detections = parse_detection_rows(rows)
        result = self.tracking_adapter.track(
            detections,
            stage02_package_hash=stage02.content_hash,
            policy=self.policy,
        )
        _validate_unique_membership(result.tracklets)
        paths = _write_tracking_artifacts(
            context=context,
            stage02_ref=stage02,
            detection_count=len(detections),
            result=result,
            policy=self.policy,
            adapter=self.tracking_adapter,
        )
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=(
                {
                    "stage_id": stage02.stage_id,
                    "version": stage02.version,
                    "content_hash": stage02.content_hash,
                    "archive_hash": stage02.archive_hash,
                    "schema_name": stage02.schema_name,
                },
            ),
            input_identity_hashes=(stage02.content_hash,),
        )
        metrics = tracking_summary(
            detection_count=len(detections),
            tracklets=result.tracklets,
            identities=result.identity_candidates,
        )
        metrics.update(
            {
                "fixture_only": False,
                "execution_profile": context.execution_profile.value,
                "publication_eligible": True,
            }
        )
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics=metrics,
            semantic_manifest=semantic_manifest,
            output_schema_name="tracking_package",
        )


def _single_stage02_ref(context: WorkerExecutionContext):
    refs = [package for package in context.resolved_input.upstream_packages if package.stage_id == "02_detection"]
    if len(refs) != 1:
        raise ValueError("DEPENDENCY_NOT_AVAILABLE: 02_detection")
    return refs[0]


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    return [json.loads(line) for line in text.splitlines()]


def _write_tracking_artifacts(
    *,
    context: WorkerExecutionContext,
    stage02_ref,
    detection_count: int,
    result,
    policy: TrackingPolicy,
    adapter: TrackingAdapter,
) -> tuple[tuple[str, Path], ...]:
    cap = context.workspace_capability
    tracklet_rows = [_tracklet_row(tracklet) for tracklet in result.tracklets]
    observation_rows = [
        {"tracklet_id": tracklet.tracklet_id, **_plain(observation)}
        for tracklet in result.tracklets
        for observation in tracklet.observations
    ]
    identity_rows = [_plain(identity) for identity in result.identity_candidates]
    association_rows = [_plain(row) for row in result.association_evidence]
    split_merge_rows = list(result.split_merge_evidence)
    aggregate_embeddings = [
        list(tracklet.aggregate_embedding)
        for tracklet in result.tracklets
        if tracklet.aggregate_embedding is not None
    ]
    embedding_dim = len(aggregate_embeddings[0]) if aggregate_embeddings else 0
    aggregate_array = np.zeros((len(result.tracklets), embedding_dim), dtype=np.float32)
    for index, tracklet in enumerate(result.tracklets):
        if tracklet.aggregate_embedding is not None:
            aggregate_array[index] = np.asarray(tracklet.aggregate_embedding, dtype=np.float32)
    aggregate_valid = np.asarray(
        [tracklet.aggregate_embedding_valid for tracklet in result.tracklets],
        dtype=np.bool_,
    )
    tracklets_path = _write_jsonl(cap, "tracking/tracklets.jsonl", tracklet_rows)
    observations_path = _write_jsonl(cap, "tracking/track_observations.jsonl", observation_rows)
    identities_path = _write_jsonl(cap, "tracking/identity_candidates.jsonl", identity_rows)
    association_path = _write_jsonl(cap, "tracking/association_evidence.jsonl", association_rows)
    split_merge_path = _write_jsonl(cap, "tracking/split_merge_evidence.jsonl", split_merge_rows)
    embeddings_path = cap.write_bytes("arrays/aggregate_embeddings.npy", _numpy_bytes(aggregate_array))
    embedding_valid_path = cap.write_bytes("arrays/aggregate_embedding_valid.npy", _numpy_bytes(aggregate_valid))
    detection_manifest_path = cap.write_text(
        "manifests/detection_input_manifest.json",
        json.dumps(
            {
                "stage_id": stage02_ref.stage_id,
                "version": stage02_ref.version,
                "content_hash": stage02_ref.content_hash,
                "schema_name": stage02_ref.schema_name,
                "detection_count": detection_count,
            },
            sort_keys=True,
        ),
    )
    policy_path = cap.write_text("manifests/tracking_policy.json", json.dumps(_plain(policy), sort_keys=True))
    grouping_policy_path = cap.write_text(
        "manifests/grouping_policy.json",
        json.dumps(
            {
                "policy_name": policy.policy_name,
                "policy_version": policy.policy_version,
                "identity_grouping_threshold": policy.identity_grouping_threshold,
                "merge_threshold": policy.merge_threshold,
                "adapter_name": adapter.adapter_name,
                "adapter_version": adapter.adapter_version,
            },
            sort_keys=True,
        ),
    )
    membership_path = cap.write_text(
        "manifests/tracklet_membership_manifest.json",
        json.dumps(
            {
                "tracklets": {
                    tracklet.tracklet_id: [observation.detection_id for observation in tracklet.observations]
                    for tracklet in result.tracklets
                }
            },
            sort_keys=True,
        ),
    )
    tracking_metrics = tracking_summary(
        detection_count=detection_count,
        tracklets=result.tracklets,
        identities=result.identity_candidates,
    )
    summary_metrics_path = cap.write_text("metrics/tracking_summary.json", json.dumps(tracking_metrics, sort_keys=True))
    ambiguity_metrics_path = cap.write_text(
        "metrics/ambiguity_summary.json",
        json.dumps(ambiguity_summary(result.tracklets, result.identity_candidates), sort_keys=True),
    )
    summary_path = cap.write_text(
        "outputs/tracking_package.json",
        json.dumps(
            {
                "schema_name": "tracking_package",
                "schema_version": "1.0.0",
                "fixture_only": False,
                "publication_eligible": True,
                "tracking_policy_hash": policy.policy_hash,
                "detection_count": detection_count,
                "tracklet_count": len(result.tracklets),
                "identity_candidate_count": len(result.identity_candidates),
            },
            sort_keys=True,
        ),
    )
    return (
        ("tracklet_membership", tracklets_path),
        ("track_observation", observations_path),
        ("identity_grouping_candidate", identities_path),
        ("association_evidence", association_path),
        ("track_split_evidence", split_merge_path),
        ("track_aggregate_embedding", embeddings_path),
        ("track_aggregate_embedding", embedding_valid_path),
        ("detection_input_manifest", detection_manifest_path),
        ("tracking_policy", policy_path),
        ("grouping_policy", grouping_policy_path),
        ("tracklet_membership", membership_path),
        ("tracking_metrics", summary_metrics_path),
        ("id_switch_risk", ambiguity_metrics_path),
        ("tracking_package", summary_path),
    )


def _write_jsonl(cap, relative_path: str, rows: list[dict[str, object]]) -> Path:
    text = "\n".join(json.dumps(row, sort_keys=True) for row in rows)
    if text:
        text += "\n"
    return cap.write_text(relative_path, text)


def _numpy_bytes(array: np.ndarray) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def _tracklet_row(tracklet) -> dict[str, object]:
    row = _plain(tracklet)
    row["observation_detection_ids"] = [observation.detection_id for observation in tracklet.observations]
    row.pop("observations", None)
    return row


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _plain(item) for key, item in asdict(value).items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    return value


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    return ArtifactDescriptor(
        relative_path=path.relative_to(root).as_posix(),
        semantic_role=role,
        media_type=_media_type(path),
        checksum=file_sha256(path),
        size_bytes=path.stat().st_size,
        shape=_shape_for(path),
        dtype=_dtype_for(path),
    )


def _media_type(path: Path) -> str:
    if path.suffix == ".jsonl":
        return "application/x-jsonlines"
    if path.suffix == ".npy":
        return "application/x-npy"
    return "application/json"


def _shape_for(path: Path) -> tuple[int, ...] | None:
    if path.suffix != ".npy":
        return None
    with path.open("rb") as handle:
        return tuple(np.load(handle).shape)


def _dtype_for(path: Path) -> str | None:
    if path.suffix != ".npy":
        return None
    with path.open("rb") as handle:
        return str(np.load(handle).dtype)


def _validate_unique_membership(tracklets) -> None:
    seen: set[str] = set()
    for tracklet in tracklets:
        previous_frame = -1
        for observation in tracklet.observations:
            if observation.detection_id in seen:
                raise ValueError("CONTRACT_DUPLICATE_TRACK_MEMBERSHIP")
            seen.add(observation.detection_id)
            if observation.frame_index < previous_frame:
                raise ValueError("CONTRACT_TEMPORAL_ORDER_INVALID")
            previous_frame = observation.frame_index
