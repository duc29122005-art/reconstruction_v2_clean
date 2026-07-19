from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

from classroom_face_pipeline.modular.adapters.dataset_assembly_adapter import (
    DatasetAssemblyAdapter,
    DatasetAssemblyResult,
    DeterministicDatasetAssemblyAdapter,
)
from classroom_face_pipeline.modular.foundation import canonical_hash, file_sha256
from classroom_face_pipeline.modular.packages import ArtifactDescriptor, SemanticManifest
from classroom_face_pipeline.modular.runtime import FixtureWorkerResult, WorkerExecutionContext


@dataclass(frozen=True)
class DatasetAssemblyPolicy:
    policy_name: str = "deterministic_dataset_assembly_policy"
    policy_version: str = "1.0.0"
    split_by: str = "identity_key"
    required_emotions: tuple[str, ...] = ("neutral", "happy", "sad")
    required_views: tuple[str, ...] = ("front", "right_15", "left_15", "up_15", "down_15")
    allow_empty_validation_splits_for_single_identity: bool = True
    stage16_package_path: str = ""

    @property
    def policy_hash(self) -> str:
        return canonical_hash(_plain(self) | {"stage16_package_path": ""})


class RealStage17DatasetAssemblyWorker:
    worker_name = "real_stage17_dataset_assembly"
    worker_version = "1.0.0"
    fixture_only = False

    def __init__(
        self,
        *,
        assembly_adapter: DatasetAssemblyAdapter | None = None,
        policy: DatasetAssemblyPolicy | None = None,
    ) -> None:
        self.assembly_adapter = assembly_adapter or DeterministicDatasetAssemblyAdapter()
        if self.assembly_adapter.fixture_only:
            self.fixture_only = True
        self.policy = policy or DatasetAssemblyPolicy()

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        (stage16,) = _refs(context)
        stage16_root = context.package_store.joinpath(*stage16.package_path.split("/"))
        decision_rows = _decision_rows(stage16_root)
        policy = DatasetAssemblyPolicy(
            policy_name=self.policy.policy_name,
            policy_version=self.policy.policy_version,
            split_by=self.policy.split_by,
            required_emotions=self.policy.required_emotions,
            required_views=self.policy.required_views,
            allow_empty_validation_splits_for_single_identity=self.policy.allow_empty_validation_splits_for_single_identity,
            stage16_package_path=stage16.package_path,
        )
        result = self.assembly_adapter.assemble(
            decision_rows=decision_rows,
            policy=policy,
            device_context=context.device_context,
        )
        _validate_result(result, decision_rows, policy)
        paths = _write_artifacts(context=context, stage16=stage16, result=result, policy=policy)
        descriptors = tuple(_descriptor(context.workspace_capability.root_path, role, path) for role, path in paths)
        semantic_manifest = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=(_package_lineage(stage16),),
            input_identity_hashes=(stage16.content_hash, policy.policy_hash, result.adapter_manifest_hash),
        )
        return FixtureWorkerResult(
            descriptors=descriptors,
            metrics={
                "fixture_only": False,
                "publication_eligible": True,
                "gate_recommendation": "approved",
                "dataset_rows": len(result.dataset_rows),
                "quarantine_rows": len(result.quarantine_rows),
            },
            semantic_manifest=semantic_manifest,
            output_schema_name="synthetic_dataset_package",
        )


def _refs(context: WorkerExecutionContext):
    refs = {p.stage_id: p for p in context.resolved_input.upstream_packages}
    missing = {"16_quality_gate"} - set(refs)
    if missing:
        raise ValueError(f"DEPENDENCY_NOT_AVAILABLE: {sorted(missing)}")
    return (refs["16_quality_gate"],)


def _decision_rows(stage16_root: Path) -> list[dict[str, object]]:
    rows = _read_jsonl(stage16_root / "decisions" / "sample_quality_decisions.jsonl")
    if len({row["variant_key"] for row in rows}) != len(rows):
        raise ValueError("LINEAGE_STAGE16_VARIANT_KEY_DUPLICATE")
    if any(row["decision"] not in {"accepted", "uncertain", "rejected"} for row in rows):
        raise ValueError("CONTRACT_STAGE16_DECISION_INVALID")
    return rows


def _validate_result(result: DatasetAssemblyResult, decisions: list[dict[str, object]], policy: DatasetAssemblyPolicy) -> None:
    accepted_keys = {row["variant_key"] for row in decisions if row["decision"] == "accepted"}
    uncertain_keys = {row["variant_key"] for row in decisions if row["decision"] == "uncertain"}
    rejected_keys = {row["variant_key"] for row in decisions if row["decision"] == "rejected"}
    dataset_keys = [row["variant_key"] for row in result.dataset_rows]
    quarantine_keys = [row["variant_key"] for row in result.quarantine_rows]
    if set(dataset_keys) != accepted_keys or len(dataset_keys) != len(set(dataset_keys)):
        raise ValueError("CONTRACT_DATASET_ACCEPTED_ROWS_INVALID")
    if set(quarantine_keys) != uncertain_keys:
        raise ValueError("CONTRACT_DATASET_QUARANTINE_ROWS_INVALID")
    if set(dataset_keys) & rejected_keys:
        raise ValueError("CONTRACT_REJECTED_SAMPLE_IN_DATASET")
    if _identity_leakage(result.dataset_rows):
        raise ValueError("CONTRACT_IDENTITY_LEAKAGE_ACROSS_SPLITS")


def _write_artifacts(**kwargs) -> tuple[tuple[str, Path], ...]:
    cap = kwargs["context"].workspace_capability
    result: DatasetAssemblyResult = kwargs["result"]
    policy: DatasetAssemblyPolicy = kwargs["policy"]
    paths: list[tuple[str, Path]] = []
    for split in ("train", "val", "test"):
        paths.append(("dataset_split_manifest", cap.write_text(f"dataset/{split}/manifest.json", json.dumps({"split": split}, sort_keys=True))))
    paths.append(("quarantine_manifest", cap.write_text("quarantine/uncertain/manifest.json", json.dumps({"decision": "uncertain"}, sort_keys=True))))
    paths.append(("dataset_lineage_manifest", cap.write_text("manifests/lineage_manifest.json", json.dumps({"inputs": [_package_lineage(kwargs["stage16"])]}, sort_keys=True))))
    paths.append(("map_snapshot_manifest", cap.write_text("manifests/map_snapshot_manifest.json", json.dumps({"stage16_package": kwargs["stage16"].package_path, "dataset_policy_hash": policy.policy_hash}, sort_keys=True))))
    paths.append(("dataset_split_manifest", cap.write_text("manifests/split_manifest.json", json.dumps(result.split_manifest, sort_keys=True))))
    paths.append(("dataset_row_manifest", _write_jsonl(cap, "manifests/dataset_rows.jsonl", list(result.dataset_rows))))
    paths.append(("quarantine_manifest", _write_jsonl(cap, "manifests/quarantine_rows.jsonl", list(result.quarantine_rows))))
    paths.append(("dataset_row_manifest", _write_jsonl(cap, "manifests/rejected_rows.jsonl", list(result.rejected_rows))))
    dataset_manifest = {
        "schema_name": "synthetic_dataset_package",
        "schema_version": "1.0.0",
        "dataset_row_count": len(result.dataset_rows),
        "quarantine_row_count": len(result.quarantine_rows),
        "split_manifest_ref": "manifests/split_manifest.json",
        "dataset_rows_ref": "manifests/dataset_rows.jsonl",
    }
    paths.append(("dataset_row_manifest", cap.write_text("manifests/dataset_manifest.json", json.dumps(dataset_manifest, sort_keys=True))))
    leakage = _leakage_report(result.dataset_rows)
    coverage = _coverage_report(result.dataset_rows, policy)
    paths.append(("dataset_summary_metrics", cap.write_text("metrics/dataset_summary.json", json.dumps(result.metrics, sort_keys=True))))
    paths.append(("dataset_summary_metrics", cap.write_text("metrics/class_distribution.json", json.dumps(result.metrics["class_distribution"], sort_keys=True))))
    paths.append(("dataset_summary_metrics", cap.write_text("metrics/pose_distribution.json", json.dumps(result.metrics["pose_distribution"], sort_keys=True))))
    paths.append(("dataset_summary_metrics", cap.write_text("metrics/identity_distribution.json", json.dumps(result.metrics["identity_distribution"], sort_keys=True))))
    paths.append(("dataset_summary_metrics", cap.write_text("metrics/leakage_check_report.json", json.dumps(leakage, sort_keys=True))))
    paths.append(("dataset_summary_metrics", cap.write_text("metrics/coverage_report.json", json.dumps(coverage, sort_keys=True))))
    paths.append(("synthetic_dataset_package", cap.write_text("outputs/synthetic_dataset_package.json", json.dumps({"schema_name": "synthetic_dataset_package", "schema_version": "1.0.0", "fixture_only": False, "publication_eligible": True}, sort_keys=True))))
    return tuple(paths)


def _identity_leakage(rows: tuple[dict[str, object], ...]) -> bool:
    splits_by_identity: dict[str, set[str]] = {}
    for row in rows:
        splits_by_identity.setdefault(str(row["identity_key"]), set()).add(str(row["split"]))
    return any(len(splits) > 1 for splits in splits_by_identity.values())


def _leakage_report(rows: tuple[dict[str, object], ...]) -> dict[str, object]:
    return {"identity_leakage": _identity_leakage(rows), "checked_identity_count": len({row["identity_key"] for row in rows})}


def _coverage_report(rows: tuple[dict[str, object], ...], policy: DatasetAssemblyPolicy) -> dict[str, object]:
    emotions = {str(row["emotion"]) for row in rows}
    views = {str(row["view"]) for row in rows}
    return {
        "required_emotions": list(policy.required_emotions),
        "observed_emotions": sorted(emotions),
        "missing_emotions": sorted(set(policy.required_emotions) - emotions),
        "required_views": list(policy.required_views),
        "observed_views": sorted(views),
        "missing_views": sorted(set(policy.required_views) - views),
    }


def _descriptor(root: Path, role: str, path: Path) -> ArtifactDescriptor:
    media_type = "application/x-jsonlines" if path.suffix == ".jsonl" else "application/json"
    return ArtifactDescriptor(path.relative_to(root).as_posix(), role, media_type, file_sha256(path), path.stat().st_size)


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
