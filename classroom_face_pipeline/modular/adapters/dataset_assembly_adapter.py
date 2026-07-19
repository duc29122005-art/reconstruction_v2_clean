from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from classroom_face_pipeline.modular.foundation import canonical_hash
from classroom_face_pipeline.modular.runtime import DeviceContext


@dataclass(frozen=True)
class DatasetAssemblyResult:
    dataset_rows: tuple[dict[str, object], ...]
    quarantine_rows: tuple[dict[str, object], ...]
    rejected_rows: tuple[dict[str, object], ...]
    split_manifest: dict[str, object]
    metrics: dict[str, object]
    adapter_manifest_hash: str


class DatasetAssemblyAdapter(Protocol):
    adapter_name: str
    adapter_version: str
    fixture_only: bool
    adapter_manifest_hash: str

    def assemble(
        self,
        *,
        decision_rows: object,
        policy: object,
        device_context: DeviceContext,
    ) -> DatasetAssemblyResult: ...


class DeterministicDatasetAssemblyAdapter:
    adapter_name = "deterministic_dataset_assembly_adapter"
    adapter_version = "1.0.0"
    fixture_only = False

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.adapter_manifest_hash = canonical_hash({"adapter": self.adapter_name, "version": self.adapter_version})

    def assemble(
        self,
        *,
        decision_rows: object,
        policy: object,
        device_context: DeviceContext,
    ) -> DatasetAssemblyResult:
        if self.fail:
            raise RuntimeError("SYSTEM_DATASET_ASSEMBLY_FAILED")
        accepted = [row for row in decision_rows if row["decision"] == "accepted"]  # type: ignore[index]
        uncertain = [row for row in decision_rows if row["decision"] == "uncertain"]  # type: ignore[index]
        rejected = [row for row in decision_rows if row["decision"] == "rejected"]  # type: ignore[index]
        identity_split = {identity: _split_for_identity(identity) for identity in sorted({row["identity_key"] for row in accepted})}
        dataset_rows = []
        for row in accepted:
            split = identity_split[row["identity_key"]]
            key = str(row["dataset_sample_candidate_key"]).replace("candidate_", "sample_", 1)
            dataset_rows.append(_dataset_row(row, split, key, policy))
        split_manifest = {
            "split_by": "identity_key",
            "identity_split": identity_split,
            "splits": {
                "train": [row["dataset_sample_key"] for row in dataset_rows if row["split"] == "train"],
                "val": [row["dataset_sample_key"] for row in dataset_rows if row["split"] == "val"],
                "test": [row["dataset_sample_key"] for row in dataset_rows if row["split"] == "test"],
            },
        }
        metrics = _metrics(dataset_rows, uncertain, rejected)
        return DatasetAssemblyResult(
            dataset_rows=tuple(dataset_rows),
            quarantine_rows=tuple(_quarantine_row(row, policy) for row in uncertain),
            rejected_rows=tuple(rejected),
            split_manifest=split_manifest,
            metrics=metrics,
            adapter_manifest_hash=self.adapter_manifest_hash,
        )


def _split_for_identity(identity_key: str) -> str:
    value = int(canonical_hash(identity_key)[7:15], 16) % 10
    if value < 8:
        return "train"
    if value == 8:
        return "val"
    return "test"


def _dataset_row(row: dict[str, object], split: str, key: str, policy: object) -> dict[str, object]:
    return {
        "dataset_sample_key": key,
        "identity_key": row["identity_key"],
        "emotion": row["emotion"],
        "view": row["view"],
        "intensity": 1.0,
        "split": split,
        "decision": "accepted",
        "image_path": row["source_degraded_image_ref"],
        "semantic_base_key": row["semantic_base_key"],
        "variant_key": row["variant_key"],
        "lineage": row.get("lineage", {}) | {"stage16_quality": policy.stage16_package_path},
    }


def _quarantine_row(row: dict[str, object], policy: object) -> dict[str, object]:
    return {
        "dataset_sample_candidate_key": row["dataset_sample_candidate_key"],
        "identity_key": row["identity_key"],
        "emotion": row["emotion"],
        "view": row["view"],
        "decision": "uncertain",
        "image_path": row["source_degraded_image_ref"],
        "semantic_base_key": row["semantic_base_key"],
        "variant_key": row["variant_key"],
        "lineage": row.get("lineage", {}) | {"stage16_quality": policy.stage16_package_path},
    }


def _metrics(dataset_rows: list[dict[str, object]], uncertain: list[dict[str, object]], rejected: list[dict[str, object]]) -> dict[str, object]:
    return {
        "accepted": len(dataset_rows),
        "uncertain": len(uncertain),
        "rejected": len(rejected),
        "class_distribution": _count(dataset_rows, "emotion"),
        "pose_distribution": _count(dataset_rows, "view"),
        "identity_distribution": _count(dataset_rows, "identity_key"),
    }


def _count(rows: list[dict[str, object]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row[key])
        counts[value] = counts.get(value, 0) + 1
    return counts
