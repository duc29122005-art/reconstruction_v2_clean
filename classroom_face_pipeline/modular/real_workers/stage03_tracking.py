from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any
from io import BytesIO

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
            detection_rows=rows,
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
    detection_rows: list[dict[str, object]],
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
    registry_rows = _identity_registry_rows(
        result.identity_candidates,
        result.tracklets,
        stage02_package_hash=stage02_ref.content_hash,
        detection_rows=detection_rows,
        policy=policy,
    )
    person_mapping_rows = _person_mapping_rows(registry_rows)
    person_by_identity = {str(row["identity_key"]): str(row["person_id"]) for row in person_mapping_rows}
    identity_registry_path = cap.write_bytes(
        "tracking/identity_registry.parquet",
        _parquet_bytes(registry_rows),
    )
    identity_registry_jsonl_path = _write_jsonl(cap, "tracking/identity_registry.jsonl", registry_rows)
    person_mapping_path = cap.write_bytes(
        "tracking/person_identity_mapping.parquet",
        _parquet_bytes(person_mapping_rows),
    )
    lineage_rows = _detection_identity_lineage_rows(
        result.identity_candidates,
        result.tracklets,
        detection_rows=detection_rows,
        person_by_identity=person_by_identity,
    )
    lineage_path = cap.write_bytes(
        "tracking/detection_identity_lineage.parquet",
        _parquet_bytes(lineage_rows),
    )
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
    identity_gallery_path = cap.write_text(
        "reports/stage03_unique_identities_gallery.html",
        _identity_gallery_html(registry_rows),
    )
    lineage_gallery_path = cap.write_text(
        "reports/stage02_to_stage03_identity_gallery.html",
        _lineage_gallery_html(lineage_rows),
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
        ("identity_grouping_candidate", identity_registry_path),
        ("identity_grouping_candidate", identity_registry_jsonl_path),
        ("identity_grouping_candidate", person_mapping_path),
        ("track_observation", lineage_path),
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
        ("tracking_metrics", identity_gallery_path),
        ("tracking_metrics", lineage_gallery_path),
        ("tracking_package", summary_path),
    )


def _write_jsonl(cap, relative_path: str, rows: list[dict[str, object]]) -> Path:
    text = "\n".join(json.dumps(row, sort_keys=True) for row in rows)
    if text:
        text += "\n"
    return cap.write_text(relative_path, text)


def _identity_registry_rows(
    identities,
    tracklets,
    *,
    stage02_package_hash: str,
    detection_rows: list[dict[str, object]],
    policy: TrackingPolicy,
) -> list[dict[str, object]]:
    tracklets_by_id = {tracklet.tracklet_id: tracklet for tracklet in tracklets}
    detection_by_id = {str(row["detection_id"]): row for row in detection_rows}
    rows: list[dict[str, object]] = []
    for identity in sorted(identities, key=lambda item: item.identity_key):
        member_tracklets = [tracklets_by_id[tracklet_id] for tracklet_id in identity.member_tracklet_ids if tracklet_id in tracklets_by_id]
        observations = [observation for tracklet in member_tracklets for observation in tracklet.observations]
        face_sizes = [
            float(
                detection_by_id[obs.detection_id].get(
                    "face_size",
                    min(
                        float(detection_by_id[obs.detection_id].get("face_width_pixels", detection_by_id[obs.detection_id].get("face_width", 0.0))),
                        float(detection_by_id[obs.detection_id].get("face_height_pixels", detection_by_id[obs.detection_id].get("face_height", 0.0))),
                    ),
                )
            )
            for obs in observations
            if obs.detection_id in detection_by_id
        ]
        valid_face_sizes = [value for value in face_sizes if value >= 60.0]
        detection_count = len(observations)
        has_enough_detections = detection_count >= policy.minimum_identity_detections
        eligibility_reason = None
        if not valid_face_sizes:
            eligibility_reason = "FACE_BELOW_PRODUCTION_SIZE"
        elif not has_enough_detections:
            eligibility_reason = "INSUFFICIENT_VALID_DETECTIONS"
        rows.append(
            {
                "identity_key": identity.identity_key,
                "source_track_ids": list(identity.member_tracklet_ids),
                "representative_track_id": identity.member_tracklet_ids[0] if identity.member_tracklet_ids else None,
                "identity_status": "approved" if identity.ambiguity_status == "unambiguous" and valid_face_sizes and has_enough_detections else "review_required",
                "tracking_confidence": identity.grouping_confidence,
                "id_switch_risk": max((float(tracklet.id_switch_risk) for tracklet in member_tracklets), default=1.0),
                "frame_count": len({obs.frame_index for obs in observations}),
                "valid_frame_count": len(
                    {
                        obs.frame_index
                        for obs in observations
                        if obs.detection_id in detection_by_id
                        and float(detection_by_id[obs.detection_id].get("face_size", 0.0)) >= 60.0
                    }
                ),
                "detection_count": detection_count,
                "max_face_size": max(face_sizes) if face_sizes else 0.0,
                "median_face_size": float(np.median(face_sizes)) if face_sizes else 0.0,
                "pose_coverage": "unknown",
                "eligible_for_reconstruction": bool(valid_face_sizes) and has_enough_detections,
                "eligibility_reason": eligibility_reason,
                "stage_03_package_hash": stage02_package_hash,
            }
        )
    return rows


def _person_mapping_rows(registry_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    import hashlib

    rows: list[dict[str, object]] = []
    for index, identity in enumerate(sorted(registry_rows, key=lambda row: str(row["identity_key"])), start=1):
        identity_key = str(identity["identity_key"])
        person_id = f"person_{index:04d}"
        source_track_ids = identity.get("source_track_ids", [])
        payload = json.dumps(
            {
                "person_id": person_id,
                "identity_key": identity_key,
                "source_track_ids": source_track_ids,
                "mapping_version": "person_identity_mapping_v1",
            },
            sort_keys=True,
        ).encode("utf-8")
        rows.append(
            {
                "person_id": person_id,
                "identity_key": identity_key,
                "source_track_ids": source_track_ids,
                "mapping_version": "person_identity_mapping_v1",
                "mapping_hash": "sha256:" + hashlib.sha256(payload).hexdigest(),
            }
        )
    return rows


def _detection_identity_lineage_rows(
    identities,
    tracklets,
    *,
    detection_rows: list[dict[str, object]],
    person_by_identity: dict[str, str],
) -> list[dict[str, object]]:
    identity_by_tracklet = {
        tracklet_id: identity.identity_key
        for identity in identities
        for tracklet_id in identity.member_tracklet_ids
    }
    detection_by_id = {str(row["detection_id"]): row for row in detection_rows}
    rows: list[dict[str, object]] = []
    for tracklet in sorted(tracklets, key=lambda item: item.tracklet_id):
        identity_key = identity_by_tracklet.get(tracklet.tracklet_id)
        for observation in tracklet.observations:
            rows.append(
                {
                    "video_id": None,
                    "frame_id": observation.frame_index,
                    "detection_id": observation.detection_id,
                    "track_id": tracklet.tracklet_id,
                    "identity_key": identity_key,
                    "person_id": person_by_identity.get(str(identity_key)),
                    "face_size": detection_by_id.get(observation.detection_id, {}).get("face_size"),
                    "stage02_status": "tracked",
                    "stage03_status": "assigned",
                    "stage04_status": "not_evaluated",
                    "stage05_selected_for_reconstruction": False,
                    "stage05_selected_for_context": False,
                    "stage08_used_for_shape": False,
                    "stage09_used_for_fitting": False,
                    "stage13_identity_status": "not_evaluated",
                    "stage13_dataset_path": None,
                    "exclusion_reason": None if identity_key else "NO_IDENTITY_ASSIGNMENT",
                }
            )
    return sorted(rows, key=lambda row: (str(row["identity_key"]), int(row["frame_id"]), str(row["detection_id"])))


def _parquet_bytes(rows: list[dict[str, object]]) -> bytes:
    import pandas as pd

    normalized = [{key: _cell(value) for key, value in row.items()} for row in rows]
    buffer = BytesIO()
    pd.DataFrame(normalized).to_parquet(buffer, index=False, engine="fastparquet")
    return buffer.getvalue()


def _cell(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return json.dumps(value, sort_keys=True)


def _identity_gallery_html(rows: list[dict[str, object]]) -> str:
    body = "".join(
        f"<tr><td>{row['identity_key']}</td><td>{row['source_track_ids']}</td><td>{row['detection_count']}</td>"
        f"<td>{row['frame_count']}</td><td>{row['median_face_size']:.1f}</td><td>{row['identity_status']}</td></tr>"
        for row in rows
    )
    return (
        "<!doctype html><meta charset='utf-8'><style>body{font-family:Arial,sans-serif}td,th{padding:6px;border:1px solid #ccc}</style>"
        "<h1>Stage 03 Unique Identities</h1><table><tr><th>identity</th><th>tracks</th><th>detections</th><th>frames</th><th>median face</th><th>status</th></tr>"
        f"{body}</table>"
    )


def _lineage_gallery_html(rows: list[dict[str, object]]) -> str:
    summary: dict[str, int] = {}
    for row in rows:
        key = str(row["identity_key"])
        summary[key] = summary.get(key, 0) + 1
    body = "".join(f"<li>{key}: {count} detections</li>" for key, count in sorted(summary.items()))
    return "<!doctype html><meta charset='utf-8'><h1>Stage 02 to Stage 03 Identity Lineage</h1><ul>" + body + "</ul>"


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
