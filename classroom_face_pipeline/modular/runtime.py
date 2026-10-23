from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict

import yaml

from ..config import deep_merge, load_config
from ..io_utils import ensure_dir, to_jsonable, write_json
from ..reports.html import write_html_report
from .model_adapters import ContractOnlyAdapter
from .registry import dependency_graph, get_stage_spec
from .schemas import StageContext, StageExecutionResult, StagePaths, StageSpec
from .state import (
    approved_dependency_versions,
    latest_stage_version,
    load_state,
    mark_stage_finished,
    mark_stage_started,
    utc_now,
)
from .foundation import (
    DependencySpec,
    DeterministicContext,
    ExecutionMode,
    ExecutionStatus,
    GpuPolicy,
    PackageRef,
    PipelineMode,
    RunDefinition,
    StageDefinition,
    VideoInputRef,
    canonical_hash,
    file_sha256,
)
from .leases import SqliteLeaseStore
from .packages import (
    ArtifactDescriptor,
    ArtifactPolicy,
    AtomicPackageFinalizer,
    SemanticManifest,
)
from .registry import SqliteControlPlaneRegistry, StageAttemptRef
from .workspace import CheckpointCompatibility, LocalWorkspaceAllocator

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ExecutionProfile(str, Enum):
    FIXTURE_INTEGRATION = "fixture_integration"
    DEVELOPMENT = "development"
    PRODUCTION = "production"


@dataclass(frozen=True)
class DeviceContext:
    device: str = "cpu"
    precision: str = "fixture"
    allocation_id: str = "fixture_cpu"
    vram_budget_mb: int = 0


@dataclass(frozen=True)
class ResolvedStageInput:
    run: RunDefinition
    stage_definition: StageDefinition
    upstream_packages: tuple[PackageRef, ...]
    execution_profile: ExecutionProfile


@dataclass(frozen=True)
class WorkerExecutionContext:
    resolved_input: ResolvedStageInput
    workspace_capability: Any
    package_store: Path
    device_context: DeviceContext
    deterministic_context: DeterministicContext
    execution_profile: ExecutionProfile


@dataclass(frozen=True)
class FixtureWorkerResult:
    descriptors: tuple[ArtifactDescriptor, ...]
    metrics: dict[str, Any]
    semantic_manifest: SemanticManifest
    output_schema_name: str
    output_schema_version: str = "1.0.0"


class StageWorker(Protocol):
    worker_name: str
    worker_version: str
    fixture_only: bool

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult: ...


class FixtureWorkerForbiddenError(RuntimeError):
    pass


class WorkerRegistry:
    def __init__(self) -> None:
        self._workers: dict[str, StageWorker] = {}

    def register(self, stage_id: str, worker: StageWorker) -> None:
        self._workers[stage_id] = worker

    def get(self, stage_id: str, profile: ExecutionProfile) -> StageWorker:
        worker = self._workers[stage_id]
        if worker.fixture_only and profile == ExecutionProfile.PRODUCTION:
            raise FixtureWorkerForbiddenError(
                "MODEL_FIXTURE_ADAPTER_FORBIDDEN_IN_PRODUCTION"
            )
        return worker


class DependencyResolver:
    def __init__(self, registry: SqliteControlPlaneRegistry) -> None:
        self.registry = registry

    def resolve(
        self,
        *,
        run: RunDefinition,
        definition: StageDefinition,
    ) -> tuple[PackageRef, ...]:
        packages: list[PackageRef] = []
        for dependency in definition.dependencies:
            attempts = [
                row
                for row in self.registry.list_stage_attempts(run_id=run.run_id)
                if row["stage_id"] == dependency.stage_id
                and row["execution_status"] == ExecutionStatus.SUCCEEDED.value
            ]
            if not attempts:
                if dependency.required:
                    raise RuntimeError(f"DEPENDENCY_NOT_AVAILABLE: {dependency.stage_id}")
                continue
            version = max(int(row["version"]) for row in attempts)
            packages.append(
                self.registry.get_package(
                    run_id=run.run_id,
                    stage_id=dependency.stage_id,
                    version=version,
                )
            )
        return tuple(packages)


STAGE_PACKAGE_BY_ID = {
    "01_video_index": "video_index_package",
    "02_detection": "detection_package",
    "03_tracking": "tracking_package",
    "04_context_crops": "crop_context_package",
    "05_quality_selection": "quality_selection_package",
    "06_original_branch": "original_evidence_package",
    "07_enhancement": "enhanced_evidence_package",
    "08_canonical_shape": "canonical_shape_package",
    "09_temporal_fitting": "temporal_fitting_package",
    "10_expression_refinement": "expression_refinement_package",
    "11_neutral_rig": "neutral_rig_package",
    "12_emotion_presets": "emotion_preset_package",
    "13_rendering": "controlled_render_package",
    "14_compositing": "context_composite_package",
    "15_domain_degradation": "domain_degradation_package",
    "16_quality_gate": "sample_quality_package",
    "17_dataset": "synthetic_dataset_package",
    "18_training": "emotion_classifier_package",
    "19_evaluation": "evaluation_package",
    "20_continual_learning": "continual_candidate_package",
}


CORE_STAGE_IDS = tuple(STAGE_PACKAGE_BY_ID.keys())[:17]
EXTENSION_STAGE_IDS = tuple(STAGE_PACKAGE_BY_ID.keys())[17:]


def fixture_stage_definition(stage_id: str) -> StageDefinition:
    dependency_ids = {
        "01_video_index": (),
        "02_detection": ("01_video_index",),
        "03_tracking": ("02_detection",),
        "04_context_crops": ("01_video_index", "02_detection", "03_tracking"),
        "05_quality_selection": ("04_context_crops",),
        "06_original_branch": ("04_context_crops", "05_quality_selection"),
        "07_enhancement": ("04_context_crops", "06_original_branch"),
        "08_canonical_shape": ("05_quality_selection", "06_original_branch", "07_enhancement"),
        "09_temporal_fitting": ("08_canonical_shape", "06_original_branch", "07_enhancement"),
        "10_expression_refinement": ("09_temporal_fitting", "06_original_branch", "07_enhancement"),
        "11_neutral_rig": ("08_canonical_shape", "09_temporal_fitting", "10_expression_refinement", "05_quality_selection", "06_original_branch"),
        "12_emotion_presets": ("11_neutral_rig",),
        "13_rendering": ("11_neutral_rig", "12_emotion_presets", "09_temporal_fitting"),
        "14_compositing": ("13_rendering", "04_context_crops", "05_quality_selection", "09_temporal_fitting"),
        "15_domain_degradation": ("14_compositing",),
        "16_quality_gate": ("15_domain_degradation",),
        "17_dataset": ("16_quality_gate",),
        "18_training": ("17_dataset",),
        "19_evaluation": ("18_training",),
        "20_continual_learning": ("19_evaluation",),
    }[stage_id]
    dependencies = []
    for dep in dependency_ids:
        dependencies.append(
            DependencySpec(
                stage_id=dep,
                required=not (
                    (stage_id == "09_temporal_fitting" and dep == "07_enhancement")
                    or (stage_id == "10_expression_refinement" and dep == "07_enhancement")
                ),
                supported_schema=STAGE_PACKAGE_BY_ID[dep],
                missing_policy="continue_without_dependency"
                if dep == "07_enhancement" and stage_id in {"09_temporal_fitting", "10_expression_refinement"}
                else "skip_identity",
            )
        )
    return StageDefinition(
        stage_id=stage_id,
        name=stage_id.replace("_", " ").title(),
        definition_version="fixture-1.0.0",
        dependencies=tuple(dependencies),
        input_schema={},
        output_schema={"schema_name": STAGE_PACKAGE_BY_ID[stage_id], "schema_version": "1.0.0"},
        execution_mode=ExecutionMode.GLOBAL,
        gpu_policy=GpuPolicy.CPU_METADATA_ONLY,
        gate_policy="fixture_gate@1.0.0",
        identity_isolated=False,
        accepts_primary_video=stage_id == "01_video_index",
    )


class FixtureStageWorker:
    worker_name = "fixture_stage_worker"
    worker_version = "1.0.0"
    fixture_only = True

    def __init__(self, stage_id: str) -> None:
        self.stage_id = stage_id
        self.schema_name = STAGE_PACKAGE_BY_ID[stage_id]

    def execute(self, context: WorkerExecutionContext) -> FixtureWorkerResult:
        cap = context.workspace_capability
        stage_id = self.stage_id
        artifacts: list[ArtifactDescriptor] = []
        if stage_id == "13_rendering":
            artifacts.extend(_write_fixture_pngs(cap, context))
            summary = cap.write_text(
                f"outputs/{self.schema_name}.json",
                json.dumps(_fixture_payload(stage_id, context), sort_keys=True),
            )
            artifacts.append(
                ArtifactDescriptor(
                    relative_path=summary.relative_to(cap.root_path).as_posix(),
                    semantic_role=self.schema_name,
                    media_type="application/json",
                    checksum=file_sha256(summary),
                    size_bytes=summary.stat().st_size,
                )
            )
        else:
            payload = _fixture_payload(stage_id, context)
            path = cap.write_text(f"outputs/{self.schema_name}.json", json.dumps(payload, sort_keys=True))
            artifacts.append(
                ArtifactDescriptor(
                    relative_path=path.relative_to(cap.root_path).as_posix(),
                    semantic_role=self.schema_name,
                    media_type="application/json",
                    checksum=file_sha256(path),
                    size_bytes=path.stat().st_size,
                )
            )
        if stage_id == "17_dataset":
            artifacts.extend(_write_dataset_manifests(cap, context))
        semantic = SemanticManifest(
            stage_definition_hash=context.resolved_input.stage_definition.definition_hash,
            resolved_inputs=tuple(
                {
                    "stage_id": package.stage_id,
                    "version": package.version,
                    "content_hash": package.content_hash,
                    "archive_hash": package.archive_hash,
                    "schema_name": package.schema_name,
                }
                for package in context.resolved_input.upstream_packages
            ),
            input_identity_hashes=tuple(
                package.content_hash for package in context.resolved_input.upstream_packages
            ),
        )
        return FixtureWorkerResult(
            descriptors=tuple(artifacts),
            metrics={
                "fixture_only": True,
                "execution_profile": context.execution_profile.value,
                "publication_eligible": False,
                "stage_id": stage_id,
            },
            semantic_manifest=semantic,
            output_schema_name=self.schema_name,
        )


def _fixture_payload(stage_id: str, context: WorkerExecutionContext) -> dict[str, Any]:
    base = {
        "schema_name": STAGE_PACKAGE_BY_ID[stage_id],
        "schema_version": "1.0.0",
        "fixture_only": True,
        "execution_profile": context.execution_profile.value,
        "publication_eligible": False,
        "upstream": [
            {
                "stage_id": package.stage_id,
                "version": package.version,
                "content_hash": package.content_hash,
            }
            for package in context.resolved_input.upstream_packages
        ],
    }
    if stage_id == "01_video_index":
        base["source_video"] = {
            "uri": context.resolved_input.run.primary_video.source_uri,
            "checksum": context.resolved_input.run.primary_video.checksum,
            "media_type": context.resolved_input.run.primary_video.media_type,
        }
        base["frames"] = [
            {"frame_id": f"frame_{idx:06d}", "timestamp": idx / 10.0, "decode_status": "ok"}
            for idx in range(3)
        ]
    elif stage_id == "02_detection":
        base["detections"] = [
            {
                "frame_id": f"frame_{idx:06d}",
                "detection_id": f"det_{idx:06d}",
                "bbox": [10 + idx, 12, 50, 52],
                "fixture_embedding": True,
                "not_suitable_for_biometric_use": True,
            }
            for idx in range(3)
        ]
    elif stage_id == "11_neutral_rig":
        base["neutral_rig"] = {
            "neutral_expression": [0.0, 0.0, 0.0],
            "neutral_jaw": [0.0],
            "uncertainty": {"mouth": 0.1, "brow": 0.1},
        }
    elif stage_id == "12_emotion_presets":
        base["presets"] = {
            "neutral": {"delta": [0.0, 0.0, 0.0]},
            "happy": {"delta": [0.2, 0.1, 0.0]},
            "sad": {"delta": [-0.2, -0.1, 0.0]},
        }
    elif stage_id == "16_quality_gate":
        base["sample_decisions"] = {
            "accepted": ["sample_neutral_front"],
            "uncertain": ["sample_happy_right_15"],
            "rejected": ["sample_sad_down_15"],
        }
    elif stage_id == "14_compositing":
        base["composite_modes"] = [
            "nearest_pose",
            "small_warp",
            "face_only_fallback",
            "transparent_fallback",
        ]
    elif stage_id == "15_domain_degradation":
        base["variants"] = [
            {
                "semantic_base_key": "fixture_semantic_base",
                "variant_key": "fixture_semantic_base_variant_seed_1",
                "seed": 1,
            },
            {
                "semantic_base_key": "fixture_semantic_base",
                "variant_key": "fixture_semantic_base_variant_seed_2",
                "seed": 2,
            },
        ]
    elif stage_id == "18_training":
        base["model"] = {"fixture_weights": True, "publication_eligible": False}
    elif stage_id == "19_evaluation":
        base["scientific_conclusion"] = "inconclusive"
    return base


def _write_fixture_pngs(
    cap: Any, context: WorkerExecutionContext
) -> tuple[ArtifactDescriptor, ...]:
    import cv2
    import numpy as np

    descriptors: list[ArtifactDescriptor] = []
    emotions = ("neutral", "happy", "sad")
    views = {
        "front": (0, 0, 0),
        "right_15": (15, 0, 0),
        "left_15": (-15, 0, 0),
        "up_15": (0, 15, 0),
        "down_15": (0, -15, 0),
    }
    for emotion_index, emotion in enumerate(emotions):
        for view_index, (view, pose) in enumerate(views.items()):
            image = np.zeros((64, 64, 3), dtype=np.uint8)
            image[:, :] = (40 + emotion_index * 60, 60 + view_index * 25, 120)
            cv2.putText(image, emotion[0].upper(), (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.circle(image, (32 + pose[0] // 3, 32 - pose[1] // 3), 10, (220, 220, 220), 1)
            relative = f"renders/rig_0001/{emotion}/{view}.png"
            path = cap.resolve_write(relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            ok = cv2.imwrite(str(path), image)
            if not ok:
                raise RuntimeError(f"Could not write fixture PNG: {relative}")
            meta_path = cap.write_text(
                f"renders/rig_0001/{emotion}/{view}.json",
                json.dumps(
                    {
                        "fixture_only": True,
                        "emotion": emotion,
                        "view": view,
                        "requested_pose": pose,
                        "analytic_renderer_pose": pose,
                        "measured_pose": [pose[0] + 0.1, pose[1] + 0.1, pose[2]],
                        "lineage": [
                            package.content_hash for package in context.resolved_input.upstream_packages
                        ],
                    },
                    sort_keys=True,
                ),
            )
            for artifact_path, media_type, role in (
                (path, "image/png", "controlled_render_png"),
                (meta_path, "application/json", "controlled_render_metadata"),
            ):
                descriptors.append(
                    ArtifactDescriptor(
                        relative_path=artifact_path.relative_to(cap.root_path).as_posix(),
                        semantic_role=role,
                        media_type=media_type,
                        checksum=file_sha256(artifact_path),
                        size_bytes=artifact_path.stat().st_size,
                    )
                )
    return tuple(descriptors)


def _write_dataset_manifests(cap: Any, context: WorkerExecutionContext) -> tuple[ArtifactDescriptor, ...]:
    snapshot = cap.write_text(
        "dataset/map_snapshot_manifest.json",
        json.dumps(
            {
                "fixture_only": True,
                "accepted_execution_statuses": ["succeeded"],
                "accepted_gate_statuses": ["approved"],
                "items": [
                    {
                        "identity_key": "fixture_identity",
                        "sample_count": 15,
                        "eligibility_decision": "accepted",
                    }
                ],
            },
            sort_keys=True,
        ),
    )
    path = cap.write_text(
        "dataset/synthetic_dataset_manifest.json",
        json.dumps(
            {
                "fixture_only": True,
                "execution_profile": context.execution_profile.value,
                "publication_eligible": False,
                "sample_count": 15,
                "splits": {"train": ["semantic_base_fixture"]},
                "variant_grouping": "all_variants_same_split",
            },
            sort_keys=True,
        ),
    )
    return (
        ArtifactDescriptor(
            relative_path=snapshot.relative_to(cap.root_path).as_posix(),
            semantic_role="map_snapshot_manifest",
            media_type="application/json",
            checksum=file_sha256(snapshot),
            size_bytes=snapshot.stat().st_size,
        ),
        ArtifactDescriptor(
            relative_path=path.relative_to(cap.root_path).as_posix(),
            semantic_role="dataset_manifest",
            media_type="application/json",
            checksum=file_sha256(path),
            size_bytes=path.stat().st_size,
        ),
    )


class ControlPlaneApplicationService:
    def __init__(
        self,
        *,
        registry_path: str | Path,
        package_store: str | Path,
        execution_profile: ExecutionProfile = ExecutionProfile.FIXTURE_INTEGRATION,
        worker_registry: WorkerRegistry | None = None,
        device_context: DeviceContext | None = None,
    ) -> None:
        self.registry = SqliteControlPlaneRegistry(registry_path)
        self.lease_store = SqliteLeaseStore(registry_path)
        self.package_store = Path(package_store)
        self.execution_profile = execution_profile
        self.workers = worker_registry or default_fixture_worker_registry()
        self.device_context = device_context or DeviceContext()
        self.resolver = DependencyResolver(self.registry)
        self.allocator = LocalWorkspaceAllocator(
            package_store=self.package_store,
            registry=self.registry,
            lease_store=self.lease_store,
        )
        self.finalizer = AtomicPackageFinalizer(
            package_store=self.package_store,
            registry=self.registry,
            lease_store=self.lease_store,
        )

    def create_run(
        self,
        *,
        run_id: str,
        video_path: str | Path,
        mode: PipelineMode = PipelineMode.SYNTHETIC_PNG_GENERATION,
    ) -> RunDefinition:
        video = VideoInputRef(
            source_uri=str(video_path),
            checksum=file_sha256(Path(video_path)),
            media_type="video/mp4",
            size_bytes=Path(video_path).stat().st_size,
        )
        run = RunDefinition(run_id=run_id, pipeline_mode=mode, primary_video=video)
        self.registry.create_run(run)
        for stage_id in (*CORE_STAGE_IDS, *EXTENSION_STAGE_IDS):
            definition = fixture_stage_definition(stage_id)
            self.registry.register_stage_definition(definition, definition.definition_hash)
        return run

    def run_stage(self, *, run_id: str, stage_id: str) -> PackageRef:
        run = self.registry.get_run(run_id)
        definition = fixture_stage_definition(stage_id)
        upstream = self.resolver.resolve(run=run, definition=definition)
        worker = self.workers.get(stage_id, self.execution_profile)
        attempt = self.registry.allocate_stage_attempt(
            run_id=run.run_id,
            stage_id=stage_id,
            definition_version=definition.definition_version,
            definition_hash=definition.definition_hash,
        )
        self.registry.update_stage_execution_status(
            attempt=attempt,
            expected_status=ExecutionStatus.PENDING,
            new_status=ExecutionStatus.RUNNING,
        )
        allocated = self.allocator.allocate(
            attempt=attempt,
            stage_definition_hash=definition.definition_hash,
            checkpoint_compatibility=CheckpointCompatibility(
                config_hash=canonical_hash({"stage_id": stage_id, "profile": self.execution_profile.value}),
                model_manifest_hash=canonical_hash({"worker": worker.worker_name, "fixture_only": worker.fixture_only}),
                code_hash=canonical_hash({"worker_version": worker.worker_version}),
            ),
            owner_id="fixture_runtime",
            ttl_seconds=7200,
        )
        cap = self.allocator.capability(allocated=allocated)
        context = WorkerExecutionContext(
            resolved_input=ResolvedStageInput(
                run=run,
                stage_definition=definition,
                upstream_packages=upstream,
                execution_profile=self.execution_profile,
            ),
            workspace_capability=cap,
            package_store=self.package_store,
            device_context=self.device_context,
            deterministic_context=DeterministicContext.derive(
                global_seed=1,
                stage_id=stage_id,
                subject_key="global",
                code_hash=canonical_hash({"runtime": "fixture"}),
                dependency_lock_hash=canonical_hash({"deps": "fixture"}),
            ),
            execution_profile=self.execution_profile,
        )
        result = worker.execute(context)
        metrics_path = cap.write_text("metrics.json", json.dumps(result.metrics, sort_keys=True))
        descriptors = list(result.descriptors)
        descriptors.append(
            ArtifactDescriptor(
                relative_path=metrics_path.relative_to(cap.root_path).as_posix(),
                semantic_role="fixture_metrics",
                media_type="application/json",
                checksum=file_sha256(metrics_path),
                size_bytes=metrics_path.stat().st_size,
            )
        )
        final = self.finalizer.finalize(
            attempt=attempt,
            workspace=allocated.workspace,
            lease=allocated.lease,
            descriptors=tuple(descriptors),
            policy=ArtifactPolicy(required_roles=(result.output_schema_name,)),
            semantic_manifest=result.semantic_manifest,
            output_schema_name=result.output_schema_name,
            output_schema_version=result.output_schema_version,
        )
        return final.package_ref

    def run_pipeline(
        self,
        *,
        run_id: str,
        through_stage: str = "17_dataset",
        include_stage_07: bool = True,
    ) -> tuple[PackageRef, ...]:
        outputs: list[PackageRef] = []
        for stage_id in CORE_STAGE_IDS:
            if stage_id == "07_enhancement" and not include_stage_07:
                continue
            outputs.append(self.run_stage(run_id=run_id, stage_id=stage_id))
            if stage_id == through_stage:
                break
        return tuple(outputs)

    def run_research_extension(self, *, run_id: str) -> tuple[PackageRef, ...]:
        return tuple(self.run_stage(run_id=run_id, stage_id=stage_id) for stage_id in EXTENSION_STAGE_IDS)


def default_fixture_worker_registry() -> WorkerRegistry:
    registry = WorkerRegistry()
    for stage_id in (*CORE_STAGE_IDS, *EXTENSION_STAGE_IDS):
        registry.register(stage_id, FixtureStageWorker(stage_id))
    return registry


class ModularStageRunner:
    def __init__(
        self,
        *,
        run_id: str,
        stage: str,
        config_path: str | Path,
        global_config_path: str | Path = "configs/global.yaml",
        runs_root: str | Path = "runs",
        overrides: Dict[str, Any] | None = None,
        dry_run: bool = False,
        resume: bool = False,
        force_unapproved_input: bool = False,
    ) -> None:
        self.run_id = run_id
        self.spec = get_stage_spec(stage)
        self.config_path = Path(config_path)
        self.global_config_path = Path(global_config_path)
        self.runs_root = Path(runs_root)
        self.run_dir = self.runs_root / run_id
        self.overrides = overrides or {}
        self.dry_run = dry_run
        self.resume = resume
        self.force_unapproved_input = force_unapproved_input

    def run(self) -> Dict[str, Any]:
        ensure_dir(self.run_dir)
        state = load_state(self.run_dir, self.run_id)
        config = self._load_effective_config()
        if self.dry_run:
            dependency_versions = self._dependency_plan(state)
        else:
            dependency_versions = self._resolve_dependencies(state)
            self._write_run_config(config)

        existing_version = latest_stage_version(state, self.spec.stage)
        if self.resume and existing_version:
            latest_path = self._stage_root() / existing_version
            if (latest_path / "SUCCESS").exists():
                return {
                    "status": "resumed",
                    "run_id": self.run_id,
                    "stage": self.spec.stage,
                    "version": existing_version,
                    "stage_path": str(latest_path),
                }

        version = self._next_version(config)
        stage_path = self._stage_root() / version
        outputs_path = self._artifact_stage_root(config)
        paths = StagePaths(
            run_dir=self.run_dir,
            stage_dir=stage_path,
            outputs_dir=outputs_path,
            previews_dir=stage_path / "previews",
            logs_dir=stage_path / "logs",
        )

        plan = {
            "run_id": self.run_id,
            "stage": self.spec.stage,
            "title": self.spec.title,
            "version": version,
            "stage_path": str(stage_path),
            "outputs_path": str(outputs_path),
            "dependencies": dependency_versions,
            "config_path": str(self.config_path),
            "global_config_path": str(self.global_config_path),
            "manual_gate": self.spec.manual_gate,
        }
        if self.dry_run:
            return {"status": "dry_run", **plan}

        if paths.outputs_dir.exists():
            shutil.rmtree(paths.outputs_dir)
        for directory in (paths.stage_dir, paths.outputs_dir, paths.previews_dir, paths.logs_dir):
            ensure_dir(directory)
        mark_stage_started(self.run_dir, self.run_id, self.spec.stage, version, stage_path)

        context = StageContext(
            run_id=self.run_id,
            version=version,
            spec=self.spec,
            config=config,
            global_config=load_config(self.global_config_path) if self.global_config_path.exists() else {},
            paths=paths,
            dependency_versions=dependency_versions,
            force_unapproved_input=self.force_unapproved_input,
        )

        try:
            self._write_stage_inputs(context)
            self._write_config_snapshot(context)
            self._write_stage_contract(context)
            self._write_stage_log(
                context,
                [
                    f"stage={self.spec.stage}",
                    f"version={version}",
                    f"force_unapproved_input={self.force_unapproved_input}",
                    f"dependency_versions={json.dumps(dependency_versions, sort_keys=True)}",
                ],
            )
            result = execute_stage_contract(context)
            write_json(paths.stage_dir / "model_manifest.json", result.model_manifest)
            write_json(paths.stage_dir / "metrics.json", result.metrics)
            write_json(paths.stage_dir / "outputs_manifest.json", result.outputs)
            write_html_report(
                paths.stage_dir / "report.html",
                f"{self.spec.stage} - {self.spec.title}",
                {
                    "status": "pending_approval",
                    "stage": self.spec.stage,
                    "version": version,
                    "manual_gate": self.spec.manual_gate,
                    "dependencies": dependency_versions,
                    "metrics": result.metrics,
                    "outputs": result.outputs,
                    "previews": result.previews,
                },
            )
            (paths.stage_dir / "SUCCESS").write_text(utc_now() + "\n", encoding="utf-8")
            mark_stage_finished(
                self.run_dir,
                self.run_id,
                self.spec.stage,
                version,
                status="pending_approval",
                metrics_path=str(paths.stage_dir / "metrics.json"),
                report_path=str(paths.stage_dir / "report.html"),
            )
        except Exception as exc:
            (paths.stage_dir / "FAILED").write_text(str(exc), encoding="utf-8")
            mark_stage_finished(
                self.run_dir,
                self.run_id,
                self.spec.stage,
                version,
                status="failed",
                message=str(exc),
            )
            raise

        return {"status": "pending_approval", **plan}

    def _load_effective_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Stage config not found: {self.config_path}")
        global_config = load_config(self.global_config_path) if self.global_config_path.exists() else {}
        stage_config = load_config(self.config_path)
        return deep_merge(deep_merge(global_config, stage_config), self.overrides)

    def _resolve_dependencies(self, state: Dict[str, Any]) -> Dict[str, str]:
        if not self.spec.dependencies:
            return {}
        if self.force_unapproved_input:
            versions: Dict[str, str] = {}
            for dep in self.spec.dependencies:
                versions[dep] = latest_stage_version(state, dep) or "UNAPPROVED"
            return versions
        return approved_dependency_versions(state, self.spec.dependencies)

    def _dependency_plan(self, state: Dict[str, Any]) -> Dict[str, str]:
        versions: Dict[str, str] = {}
        for dep in self.spec.dependencies:
            stage_state = state.get("stages", {}).get(dep, {})
            approved = stage_state.get("approved_version")
            latest = stage_state.get("latest_version")
            if approved:
                versions[dep] = f"{approved} approved"
            elif latest:
                versions[dep] = f"{latest} not_approved"
            else:
                versions[dep] = "missing"
        return versions

    def _stage_root(self) -> Path:
        return self.run_dir / "stages" / self.spec.directory_name

    def _artifact_stage_root(self, config: Dict[str, Any]) -> Path:
        input_cfg = config.get("input", {})
        video_path = Path(str(input_cfg.get("video_path", "video")))
        video_name = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem).strip("._") or "video"
        paths_cfg = config.get("paths", {})
        outputs_root = Path(str(paths_cfg.get("outputs_root", "outputs")))
        return outputs_root / video_name / f"stage_{self.spec.stage_id}"

    def _next_version(self, config: Dict[str, Any]) -> str:
        roots = (self._stage_root(),)
        max_seen = 0
        for root in roots:
            if not root.exists():
                continue
            for child in root.iterdir():
                if child.is_dir() and child.name.startswith("v") and child.name[1:].isdigit():
                    max_seen = max(max_seen, int(child.name[1:]))
        return f"v{max_seen + 1:03d}"

    def _write_stage_inputs(self, context: StageContext) -> None:
        config_hash = _stable_hash(context.config)
        input_manifest = {
            "run_id": context.run_id,
            "stage": context.spec.stage,
            "version": context.version,
            "declared_inputs": list(context.spec.inputs),
            "dependency_versions": context.dependency_versions,
            "force_unapproved_input": context.force_unapproved_input,
            "config_path": str(self.config_path),
            "global_config_path": str(self.global_config_path),
            "config_hash": config_hash,
            "created_at": utc_now(),
        }
        write_json(context.paths.stage_dir / "inputs_manifest.json", input_manifest)

    def _write_run_config(self, config: Dict[str, Any]) -> None:
        path = self.run_dir / "run_config.yaml"
        if path.exists():
            return
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(
                {
                    "run_id": self.run_id,
                    "created_at": utc_now(),
                    "default_workflow": "manual_stage_by_stage",
                    "dependency_graph": dependency_graph(),
                    "initial_effective_config": to_jsonable(config),
                },
                f,
                sort_keys=False,
                allow_unicode=False,
            )

    def _write_config_snapshot(self, context: StageContext) -> None:
        path = context.paths.stage_dir / "config_snapshot.yaml"
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(to_jsonable(context.config), f, sort_keys=False, allow_unicode=False)

    def _write_stage_contract(self, context: StageContext) -> None:
        contract = stage_contract(context.spec)
        contract.update(
            {
                "run_id": context.run_id,
                "version": context.version,
                "dependency_versions": context.dependency_versions,
                "force_unapproved_input": context.force_unapproved_input,
            }
        )
        write_json(context.paths.stage_dir / "stage_contract.json", contract)

    def _write_stage_log(self, context: StageContext, lines: list[str]) -> None:
        log_lines = [f"{utc_now()} {line}" for line in lines]
        if context.force_unapproved_input:
            log_lines.append(
                f"{utc_now()} WARNING force-unapproved-input enabled; dependency outputs were not required to be approved."
            )
        (context.paths.logs_dir / "stage.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


def execute_stage_contract(context: StageContext) -> StageExecutionResult:
    if context.spec.stage == "00_environment":
        return _run_environment_contract(context)
    if context.spec.stage == "01_video_index":
        return _run_video_index_contract(context)
    if context.spec.stage == "02_detection":
        return _run_detection_contract(context)
    if context.spec.stage == "03_tracking":
        return _run_tracking_contract(context)
    if context.spec.stage == "04_context_crops":
        return _run_context_crops_contract(context)
    if context.spec.stage == "05_quality_selection":
        return _run_quality_selection_contract(context)
    if context.spec.stage == "06_original_branch":
        return _run_original_fidelity_contract(context)
    if context.spec.stage == "07_enhancement":
        return _run_temporal_enhancement_contract(context)
    if context.spec.stage == "08_canonical_shape":
        return _run_canonical_shape_contract(context)
    if context.spec.stage == "09_temporal_fitting":
        return _run_temporal_fitting_contract(context)
    if context.spec.stage == "10_expression_refinement":
        return _run_expression_refinement_contract(context)
    return _run_generic_contract(context)


def stage_contract(spec: StageSpec) -> Dict[str, Any]:
    return {
        "stage": spec.stage,
        "stage_id": spec.stage_id,
        "name": spec.slug,
        "title": spec.title,
        "optional": spec.optional,
        "gpu_required": spec.gpu_required,
        "dependencies": list(spec.dependencies),
        "manual_gate": spec.manual_gate,
        "models": list(spec.models),
        "input_schema": [
            {"name": item, "kind": _artifact_kind(item), "required": True}
            for item in spec.inputs
        ],
        "output_schema": [
            {"name": item, "kind": _artifact_kind(item), "required": True}
            for item in spec.outputs
        ],
        "approval_states": ["pending_approval", "approved", "rejected", "failed"],
        "resume_policy": "If --resume is used and the latest version has SUCCESS, reuse it instead of creating a new version.",
        "rerun_policy": "Every non-resume run creates the next immutable vNNN directory.",
    }


def _run_environment_contract(context: StageContext) -> StageExecutionResult:
    runtime_cfg = context.config.get("runtime", {})
    torch_report = _torch_report()
    ort_report = _onnxruntime_report()
    ffmpeg_path = _resolve_local_executable("ffmpeg")
    ffprobe_path = _resolve_local_executable("ffprobe")
    require_cuda = bool(runtime_cfg.get("require_cuda", context.spec.gpu_required))
    allow_cpu_debug = bool(runtime_cfg.get("allow_cpu_debug", False))

    if require_cuda and not allow_cpu_debug:
        if not torch_report.get("cuda_available"):
            raise RuntimeError("CUDA is required for this run, but torch.cuda.is_available() is false.")
        if "CUDAExecutionProvider" not in ort_report.get("available_providers", []):
            raise RuntimeError("CUDAExecutionProvider is required for ONNXRuntime.")

    model_weights = _configured_model_weights(context.config)
    external_repos = _configured_external_repos(context.config)
    gpu_report = {
        "require_cuda": require_cuda,
        "allow_cpu_debug": allow_cpu_debug,
        "torch": torch_report,
        "onnxruntime": ort_report,
        "ffmpeg_path": ffmpeg_path,
        "ffprobe_path": ffprobe_path,
    }
    dependency_report = {
        "python_packages_checked": ["torch", "onnxruntime", "cv2", "yaml"],
        "ffmpeg_available": bool(ffmpeg_path),
        "ffprobe_available": bool(ffprobe_path),
        "checked_at": utc_now(),
    }
    model_report = {"weights": model_weights, "checked_at": utc_now()}
    external_repo_report = {"repos": external_repos, "checked_at": utc_now()}

    write_json(context.paths.outputs_dir / "gpu_report.json", gpu_report)
    write_json(context.paths.outputs_dir / "dependency_report.json", dependency_report)
    write_json(context.paths.outputs_dir / "model_weights_report.json", model_report)
    write_json(context.paths.outputs_dir / "external_model_repos_report.json", external_repo_report)
    preview = context.paths.previews_dir / "environment_summary.txt"
    preview.write_text(
        (
            f"cuda={torch_report.get('cuda_available')} "
            f"ort_cuda={'CUDAExecutionProvider' in ort_report.get('available_providers', [])} "
            f"ffmpeg={bool(ffmpeg_path)}\n"
        ),
        encoding="utf-8",
    )
    model_manifest = _model_manifest(context.spec, context.config)
    metrics = {
        "cuda_available": bool(torch_report.get("cuda_available")),
        "onnxruntime_cuda_available": "CUDAExecutionProvider" in ort_report.get("available_providers", []),
        "ffmpeg_available": bool(ffmpeg_path),
        "ffprobe_available": bool(ffprobe_path),
        "required_weight_count": len(model_weights),
        "missing_required_weight_count": sum(1 for item in model_weights if item.get("required") and not item.get("exists")),
        "required_external_repo_count": len(external_repos),
        "missing_required_external_repo_count": sum(
            1 for item in external_repos if item.get("required") and not item.get("exists")
        ),
    }
    return StageExecutionResult(
        metrics=metrics,
        outputs={
            "gpu_report": str(context.paths.outputs_dir / "gpu_report.json"),
            "dependency_report": str(context.paths.outputs_dir / "dependency_report.json"),
            "model_weights_report": str(context.paths.outputs_dir / "model_weights_report.json"),
            "external_model_repos_report": str(context.paths.outputs_dir / "external_model_repos_report.json"),
        },
        previews={"summary": str(preview)},
        model_manifest=model_manifest,
    )


def _resolve_local_executable(name: str) -> str | None:
    system_path = shutil.which(name)
    if system_path:
        return system_path

    suffixes = [".exe", ""]
    search_roots = [
        PROJECT_ROOT / "external" / "tools" / "ffmpeg" / "bin",
        PROJECT_ROOT / "tools" / "ffmpeg" / "bin",
    ]
    for root in search_roots:
        for suffix in suffixes:
            candidate = root / f"{name}{suffix}"
            if candidate.exists():
                return str(candidate)
    return None


def _run_video_index_contract(context: StageContext) -> StageExecutionResult:
    input_cfg = context.config.get("input", {})
    stage_cfg = context.config.get("video_index", {})
    video_path = Path(str(input_cfg.get("video_path", "")))
    checksum_algorithm = str(stage_cfg.get("checksum_algorithm", "sha256"))
    if checksum_algorithm not in hashlib.algorithms_available:
        raise ValueError(f"Unsupported checksum algorithm: {checksum_algorithm}")
    metadata: Dict[str, Any] = {
        "video_path": str(video_path),
        "exists": video_path.exists(),
        "checksum_algorithm": checksum_algorithm,
    }
    frames_dir = ensure_dir(context.paths.outputs_dir / "frames")
    frame_index_path = context.paths.outputs_dir / "frame_index.parquet"

    rows = []
    broken_frame_count = 0
    if video_path.exists():
        try:
            import cv2

            metadata["video_checksum"] = _file_checksum(video_path, checksum_algorithm)
            metadata["file_size_bytes"] = video_path.stat().st_size
            cap = cv2.VideoCapture(str(video_path))
            metadata.update(
                {
                    "opened": bool(cap.isOpened()),
                    "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
                    "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
                    "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                    "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
                }
            )
            if not cap.isOpened():
                raise RuntimeError(f"OpenCV could not open video: {video_path}")
            frame_stride = max(1, int(input_cfg.get("frame_stride", 1) or 1))
            write_frames = bool(stage_cfg.get("write_frames", True))
            lazy_reader = bool(stage_cfg.get("lazy_reader", False))
            if not write_frames and not lazy_reader:
                raise ValueError("video_index requires write_frames=true or lazy_reader=true")
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    expected = int(metadata.get("frame_count", 0))
                    if idx < expected:
                        broken_frame_count += expected - idx
                    break
                timestamp_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if timestamp_ms <= 0.0 and idx:
                    timestamp_ms = idx * 1000.0 / max(metadata.get("fps", 0.0), 1.0)
                if idx % frame_stride == 0:
                    frame_path = frames_dir / f"frame_{idx:06d}.png"
                    checksum = ""
                    if write_frames:
                        if not cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                            broken_frame_count += 1
                            idx += 1
                            continue
                        checksum = _file_checksum(frame_path, checksum_algorithm)
                    rows.append(
                        {
                            "frame_index": idx,
                            "timestamp_ms": timestamp_ms,
                            "path": str(frame_path) if write_frames else "",
                            "checksum": checksum,
                            "width": int(frame.shape[1]),
                            "height": int(frame.shape[0]),
                        }
                    )
                idx += 1
            cap.release()
            metadata.update(
                {
                    "indexed_frame_count": len(rows),
                    "broken_frame_count": broken_frame_count,
                    "frame_stride": frame_stride,
                    "write_frames": write_frames,
                    "lazy_reader": lazy_reader,
                }
            )
        except Exception as exc:
            metadata["video_probe_error"] = str(exc)
    write_json(context.paths.outputs_dir / "video_metadata.json", metadata)
    _write_rows_contract(frame_index_path, rows, ["frame_index", "timestamp_ms", "path", "checksum", "width", "height"])
    preview = context.paths.previews_dir / "video_index_summary.txt"
    preview.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    outputs = {
        "video_metadata": str(context.paths.outputs_dir / "video_metadata.json"),
        "frame_index": str(frame_index_path),
        "frames": str(frames_dir),
    }
    metrics = {
        "video_exists": bool(metadata["exists"]),
        "frame_count": int(metadata.get("frame_count", 0)),
        "frames_indexed": len(rows),
        "broken_frame_count": broken_frame_count,
        "fps": float(metadata.get("fps", 0.0)),
    }
    return StageExecutionResult(metrics=metrics, outputs=outputs, previews={"summary": str(preview)}, model_manifest=_model_manifest(context.spec, context.config))


def _run_detection_contract(context: StageContext) -> StageExecutionResult:
    import cv2
    import numpy as np
    import pandas as pd

    from ..adapters.face import InsightFaceAnalyzer

    cfg = context.config.get("face_detection", {})
    if str(cfg.get("backend", "insightface")).lower() != "insightface":
        raise ValueError("Stage 02 production contract only permits the InsightFace backend")
    provider = str(cfg.get("provider", "CUDAExecutionProvider"))
    if provider != "CUDAExecutionProvider":
        raise ValueError("Stage 02 requires CUDAExecutionProvider")

    input_cfg = context.config.get("input", {})
    video_path = Path(str(input_cfg.get("video_path", "video")))
    video_name = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem).strip("._") or "video"
    outputs_root = Path(str(context.config.get("paths", {}).get("outputs_root", "outputs")))
    stage01_dir = outputs_root / video_name / "stage_01"
    stage03_dir = outputs_root / video_name / "stage_03"
    frame_index_path = stage01_dir / "frame_index.parquet"
    if not frame_index_path.exists():
        raise FileNotFoundError(f"Stage 01 frame index not found: {frame_index_path}")

    face_crops_dir = ensure_dir(context.paths.outputs_dir / "face_crops_raw")
    embeddings_dir = ensure_dir(context.paths.outputs_dir / "embeddings")
    overlays_dir = ensure_dir(context.paths.outputs_dir / "overlays")
    misses_dir = ensure_dir(overlays_dir / "miss_cases")

    analyzer = InsightFaceAnalyzer(
        model_name=str(cfg.get("model", "buffalo_l")),
        det_size=cfg.get("det_size", [1536, 1536]),
        providers=[provider],
        min_det_score=float(cfg.get("min_det_score", 0.30)),
        min_face_size=int(cfg.get("min_face_size", 32)),
        force_gpu=bool(cfg.get("force_gpu", True)),
        cuda_dll_dirs=cfg.get("cuda_dll_dirs", []),
        use_torch_cuda_dlls=bool(cfg.get("use_torch_cuda_dlls", True)),
    )
    frame_index = pd.read_parquet(frame_index_path, engine="fastparquet")
    crop_scale = float(cfg.get("crop_scale", 1.8))
    embedding_min_score = float(cfg.get("embedding_min_det_score", 0.50))
    embedding_min_size = int(cfg.get("embedding_min_face_size", 40))
    save_embeddings = bool(cfg.get("save_embeddings", True))
    save_overlays = bool(cfg.get("save_overlays", True))
    max_miss_gallery = int(cfg.get("max_miss_gallery", 50))

    rows: list[dict[str, Any]] = []
    faces_per_frame: list[int] = []
    missed_frames: list[int] = []
    embedding_count = 0
    for frame_row in frame_index.itertuples(index=False):
        frame_id = int(frame_row.frame_index)
        frame_path = Path(str(frame_row.path))
        image = cv2.imread(str(frame_path))
        if image is None:
            raise RuntimeError(f"Could not decode Stage 01 frame: {frame_path}")
        detections = analyzer.analyze(image)
        faces_per_frame.append(len(detections))
        overlay = image.copy()
        if not detections:
            missed_frames.append(frame_id)
            cv2.putText(overlay, "MISS: no face", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        height, width = image.shape[:2]
        for detection_id, detection in enumerate(detections):
            x1, y1, x2, y2 = detection.bbox
            face_w, face_h = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            crop_w, crop_h = face_w * crop_scale, face_h * crop_scale
            crop_box = [
                max(0, int(round(cx - crop_w / 2))),
                max(0, int(round(cy - crop_h / 2))),
                min(width, int(round(cx + crop_w / 2))),
                min(height, int(round(cy + crop_h / 2))),
            ]
            detection_key = f"f{frame_id:06d}_d{detection_id:02d}"
            crop_path = face_crops_dir / f"{detection_key}.png"
            crop = image[crop_box[1] : crop_box[3], crop_box[0] : crop_box[2]]
            if crop.size == 0 or not cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                raise RuntimeError(f"Could not write face crop: {crop_path}")

            embedding_path = ""
            embedding_quality_ok = (
                save_embeddings
                and bool(detection.embedding)
                and detection.det_score >= embedding_min_score
                and min(face_w, face_h) >= embedding_min_size
            )
            if embedding_quality_ok:
                target = embeddings_dir / f"{detection_key}.npy"
                np.save(target, np.asarray(detection.embedding, dtype=np.float32))
                embedding_path = str(target)
                embedding_count += 1

            landmarks = detection.landmarks
            rows.append(
                {
                    "frame_index": frame_id,
                    "timestamp_ms": float(frame_row.timestamp_ms),
                    "detection_id": detection_id,
                    "bbox_x1": float(x1),
                    "bbox_y1": float(y1),
                    "bbox_x2": float(x2),
                    "bbox_y2": float(y2),
                    "face_width": float(face_w),
                    "face_height": float(face_h),
                    "det_score": float(detection.det_score),
                    "landmarks_json": json.dumps(landmarks, separators=(",", ":")),
                    "landmark_count": len(landmarks),
                    "yaw": float(detection.yaw),
                    "pitch": float(detection.pitch),
                    "roll": float(detection.roll),
                    "crop_path": str(crop_path),
                    "embedding_path": embedding_path,
                    "embedding_quality_ok": embedding_quality_ok,
                }
            )
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(overlay, p1, p2, (0, 255, 0), 2)
            cv2.putText(overlay, f"{detection.det_score:.3f} {int(face_w)}x{int(face_h)}", (p1[0], max(20, p1[1] - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            for point in landmarks:
                cv2.circle(overlay, (int(point[0]), int(point[1])), 1, (0, 180, 255), -1)

        if save_overlays:
            cv2.imwrite(str(overlays_dir / f"frame_{frame_id:06d}.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not detections and len(missed_frames) <= max_miss_gallery:
            cv2.imwrite(str(misses_dir / f"frame_{frame_id:06d}.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90])

    columns = [
        "frame_index", "timestamp_ms", "detection_id", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
        "face_width", "face_height", "det_score", "landmarks_json", "landmark_count", "yaw", "pitch",
        "roll", "crop_path", "embedding_path", "embedding_quality_ok",
    ]
    detections_path = context.paths.outputs_dir / "detections.parquet"
    _write_rows_contract(detections_path, rows, columns)

    face_sizes = [min(float(row["face_width"]), float(row["face_height"])) for row in rows]
    scores = [float(row["det_score"]) for row in rows]
    report = {
        "backend": "InsightFace SCRFD / buffalo_l",
        "provider": provider,
        "det_size": list(cfg.get("det_size", [1536, 1536])),
        "frames_processed": len(faces_per_frame),
        "total_faces": len(rows),
        "faces_per_frame": {
            "min": min(faces_per_frame, default=0),
            "max": max(faces_per_frame, default=0),
            "mean": float(np.mean(faces_per_frame)) if faces_per_frame else 0.0,
            "distribution": {str(n): faces_per_frame.count(n) for n in sorted(set(faces_per_frame))},
        },
        "face_size": {
            "min": min(face_sizes, default=0.0),
            "max": max(face_sizes, default=0.0),
            "mean": float(np.mean(face_sizes)) if face_sizes else 0.0,
            "p50": float(np.percentile(face_sizes, 50)) if face_sizes else 0.0,
            "p95": float(np.percentile(face_sizes, 95)) if face_sizes else 0.0,
            "count_40_60_px": sum(40 <= size <= 60 for size in face_sizes),
            "histogram_edges": [0, 32, 40, 60, 100, 200, 400, 10000],
            "histogram_counts": np.histogram(face_sizes, bins=[0, 32, 40, 60, 100, 200, 400, 10000])[0].tolist(),
        },
        "detection_score": {
            "min": min(scores, default=0.0),
            "max": max(scores, default=0.0),
            "mean": float(np.mean(scores)) if scores else 0.0,
            "histogram_edges": [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.01],
            "histogram_counts": np.histogram(scores, bins=[0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.01])[0].tolist(),
        },
        "embedding_count": embedding_count,
        "missed_frame_count": len(missed_frames),
        "missed_frame_indices": missed_frames,
        "active_session_providers": analyzer._active_session_providers(),
    }
    report_path = context.paths.outputs_dir / "detection_report.json"
    write_json(report_path, report)
    metrics = {
        "frames_processed": len(faces_per_frame),
        "total_faces": len(rows),
        "missed_frames": len(missed_frames),
        "faces_40_60_px": report["face_size"]["count_40_60_px"],
        "embeddings_saved": embedding_count,
    }
    return StageExecutionResult(
        metrics=metrics,
        outputs={
            "detections": str(detections_path),
            "face_crops_raw": str(face_crops_dir),
            "embeddings": str(embeddings_dir),
            "overlays": str(overlays_dir),
            "detection_report": str(report_path),
        },
        previews={"bbox_overlays": str(overlays_dir), "miss_case_gallery": str(misses_dir)},
        model_manifest=_model_manifest(context.spec, context.config),
    )


def _run_tracking_contract(context: StageContext) -> StageExecutionResult:
    import os

    import cv2
    import numpy as np
    import pandas as pd

    cfg = context.config.get("tracking", {})
    if str(cfg.get("tracker", "botsort_embedding")) != "botsort_embedding":
        raise ValueError("Stage 03 requires the BoT-SORT-style embedding tracker")
    input_cfg = context.config.get("input", {})
    video_path = Path(str(input_cfg.get("video_path", "video")))
    video_name = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem).strip("._") or "video"
    outputs_root = Path(str(context.config.get("paths", {}).get("outputs_root", "outputs")))
    stage01_dir = outputs_root / video_name / "stage_01"
    stage02_dir = outputs_root / video_name / "stage_02"
    detections_path = stage02_dir / "detections.parquet"
    if not detections_path.exists():
        raise FileNotFoundError(f"Stage 02 detections not found: {detections_path}")

    detections = pd.read_parquet(detections_path, engine="fastparquet").sort_values(
        ["frame_index", "detection_id"]
    )
    iou_weight = float(cfg.get("iou_weight", 0.35))
    embedding_weight = float(cfg.get("embedding_weight", 0.45))
    motion_weight = float(cfg.get("motion_weight", 0.20))
    match_threshold = float(cfg.get("match_threshold", 0.42))
    max_missing = int(cfg.get("max_missing_frames", 20))
    min_tracklet_length = int(cfg.get("min_tracklet_length", 4))
    merge_threshold = float(cfg.get("merge_cosine_threshold", 0.65))

    def load_embedding(path_value: Any) -> np.ndarray | None:
        path = Path(str(path_value)) if str(path_value) else None
        if path and path.exists():
            value = np.asarray(np.load(path), dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(value))
            if norm > 0:
                return value / norm
        return None

    def bbox(row: Any) -> np.ndarray:
        return np.asarray([row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2], dtype=np.float32)

    def iou(a: np.ndarray, b: np.ndarray) -> float:
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))
        area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
        area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
        return inter / max(area_a + area_b - inter, 1e-8)

    def cosine(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
        if a is None or b is None:
            return None
        return float(np.clip(np.dot(a, b), -1.0, 1.0))

    tracks: dict[int, dict[str, Any]] = {}
    assignment_rows: list[dict[str, Any]] = []
    suspected: list[dict[str, Any]] = []
    next_track_id = 1
    for frame_id, frame_group in detections.groupby("frame_index", sort=True):
        frame_id = int(frame_id)
        candidates = []
        for row in frame_group.itertuples(index=False):
            candidates.append((row, bbox(row), load_embedding(row.embedding_path)))
        active_ids = [
            track_id for track_id, track in tracks.items()
            if frame_id - int(track["last_frame"]) <= max_missing
        ]
        proposals: list[tuple[float, int, int, float, float | None, float]] = []
        for candidate_idx, (_, candidate_bbox, candidate_embedding) in enumerate(candidates):
            for track_id in active_ids:
                track = tracks[track_id]
                overlap = iou(candidate_bbox, track["last_bbox"])
                emb_cos = cosine(candidate_embedding, track["reference_embedding"])
                previous_center = (track["last_bbox"][:2] + track["last_bbox"][2:]) / 2.0
                candidate_center = (candidate_bbox[:2] + candidate_bbox[2:]) / 2.0
                diagonal = max(float(np.linalg.norm(candidate_bbox[2:] - candidate_bbox[:2])), 1.0)
                motion = float(np.exp(-np.linalg.norm(candidate_center - previous_center) / diagonal))
                available_weight = iou_weight + motion_weight + (embedding_weight if emb_cos is not None else 0.0)
                score = (iou_weight * overlap + motion_weight * motion + embedding_weight * max(emb_cos or 0.0, 0.0)) / max(available_weight, 1e-8)
                proposals.append((score, candidate_idx, track_id, overlap, emb_cos, motion))
        proposals.sort(reverse=True, key=lambda item: item[0])
        matched_candidates: set[int] = set()
        matched_tracks: set[int] = set()
        assignments: dict[int, tuple[int, float, float, float | None, float]] = {}
        for score, candidate_idx, track_id, overlap, emb_cos, motion in proposals:
            if score < match_threshold or candidate_idx in matched_candidates or track_id in matched_tracks:
                continue
            matched_candidates.add(candidate_idx)
            matched_tracks.add(track_id)
            assignments[candidate_idx] = (track_id, score, overlap, emb_cos, motion)

        for candidate_idx, (row, candidate_bbox, candidate_embedding) in enumerate(candidates):
            if candidate_idx in assignments:
                track_id, score, overlap, emb_cos, motion = assignments[candidate_idx]
            else:
                track_id, score, overlap, emb_cos, motion = next_track_id, 1.0, 0.0, None, 1.0
                tracks[track_id] = {
                    "track_id": track_id,
                    "observations": [],
                    "last_bbox": candidate_bbox,
                    "last_frame": frame_id,
                    "reference_embedding": candidate_embedding,
                    "embeddings": [],
                }
                next_track_id += 1
            track = tracks[track_id]
            if candidate_embedding is not None:
                track["embeddings"].append(candidate_embedding)
                mean = np.mean(np.stack(track["embeddings"]), axis=0)
                track["reference_embedding"] = mean / max(float(np.linalg.norm(mean)), 1e-8)
                if emb_cos is not None and emb_cos < 0.35:
                    suspected.append({
                        "type": "low_embedding_similarity",
                        "frame_index": frame_id,
                        "track_id": track_id,
                        "cosine_similarity": emb_cos,
                    })
            track["last_bbox"] = candidate_bbox
            track["last_frame"] = frame_id
            record = row._asdict()
            record.update({
                "track_id": track_id,
                "identity_group": f"person_{track_id:04d}",
                "match_score": float(score),
                "match_iou": float(overlap),
                "match_embedding_cosine": float(emb_cos) if emb_cos is not None else None,
                "match_motion": float(motion),
            })
            track["observations"].append(record)
            assignment_rows.append(record)

    # Merge non-overlapping fragments when their mean InsightFace embeddings agree.
    merge_events: list[dict[str, Any]] = []
    track_ids = sorted(tracks)
    for right_id in track_ids:
        if right_id not in tracks:
            continue
        right = tracks[right_id]
        right_frames = [int(row["frame_index"]) for row in right["observations"]]
        best: tuple[float, int] | None = None
        for left_id in sorted(tracks):
            if left_id == right_id:
                continue
            left = tracks[left_id]
            left_frames = [int(row["frame_index"]) for row in left["observations"]]
            if not left_frames or not right_frames or max(left_frames) >= min(right_frames):
                continue
            similarity = cosine(left["reference_embedding"], right["reference_embedding"])
            if similarity is not None and similarity >= merge_threshold and (best is None or similarity > best[0]):
                best = (similarity, left_id)
        if best:
            similarity, left_id = best
            for record in right["observations"]:
                record["track_id"] = left_id
                record["identity_group"] = f"person_{left_id:04d}"
            tracks[left_id]["observations"].extend(right["observations"])
            tracks[left_id]["embeddings"].extend(right["embeddings"])
            merge_events.append({"from_track_id": right_id, "into_track_id": left_id, "cosine_similarity": similarity})
            del tracks[right_id]

    assignment_rows = sorted(
        [record for track in tracks.values() for record in track["observations"]],
        key=lambda record: (int(record["frame_index"]), int(record["detection_id"])),
    )
    accepted_tracks = {
        track_id: track for track_id, track in tracks.items()
        if len(track["observations"]) >= min_tracklet_length
    }
    rejected_ids = sorted(set(tracks) - set(accepted_tracks))
    for record in assignment_rows:
        record["accepted_track"] = int(record["track_id"]) in accepted_tracks

    tracklets_dir = ensure_dir(context.paths.outputs_dir / "tracklets")
    summary_rows = []
    for track_id, track in sorted(accepted_tracks.items()):
        person_dir = ensure_dir(tracklets_dir / f"person_{track_id:04d}")
        crops_dir = ensure_dir(person_dir / "face_crops")
        observations = sorted(track["observations"], key=lambda row: int(row["frame_index"]))
        for record in observations:
            source = Path(str(record["crop_path"]))
            target = crops_dir / source.name
            if source.exists() and not target.exists():
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copy2(source, target)
        embeddings = track["embeddings"]
        reference = track["reference_embedding"]
        if embeddings:
            np.save(person_dir / "embeddings.npy", np.stack(embeddings).astype(np.float32))
        else:
            np.save(person_dir / "embeddings.npy", np.zeros((0, 512), dtype=np.float32))
        similarities = [cosine(embedding, reference) for embedding in embeddings]
        metadata = {
            "identity_group": f"person_{track_id:04d}",
            "usage_notice": "Tracking identity group only; not legal identity verification.",
            "frame_count": len(observations),
            "start_frame": int(observations[0]["frame_index"]),
            "end_frame": int(observations[-1]["frame_index"]),
            "frame_indices": [int(record["frame_index"]) for record in observations],
            "mean_detection_score": float(np.mean([record["det_score"] for record in observations])),
            "mean_embedding_similarity": float(np.mean(similarities)) if similarities else None,
            "min_embedding_similarity": float(np.min(similarities)) if similarities else None,
        }
        write_json(person_dir / "metadata.json", metadata)
        summary_rows.append(metadata)

    track_columns = list(assignment_rows[0].keys()) if assignment_rows else ["frame_index", "track_id"]
    tracks_path = context.paths.outputs_dir / "tracks.parquet"
    _write_rows_contract(tracks_path, assignment_rows, track_columns)
    summary_path = context.paths.outputs_dir / "track_summary.csv"
    summary_columns = [
        "identity_group", "frame_count", "start_frame", "end_frame",
        "mean_detection_score", "mean_embedding_similarity", "min_embedding_similarity", "usage_notice",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary_rows)

    switches_report = {
        "usage_notice": "Heuristic tracking diagnostics only; not legal identity verification.",
        "suspected_id_switch_count": len(suspected),
        "suspected_id_switches": suspected,
        "merge_event_count": len(merge_events),
        "merge_events": merge_events,
        "rejected_short_track_ids": rejected_ids,
    }
    switches_path = context.paths.outputs_dir / "suspected_id_switches.json"
    write_json(switches_path, switches_report)

    metadata = json.loads((stage01_dir / "video_metadata.json").read_text(encoding="utf-8"))
    overlay_path = context.paths.outputs_dir / "tracking_overlay.mp4"
    writer = cv2.VideoWriter(
        str(overlay_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(metadata.get("fps", 25.0)),
        (int(metadata["width"]), int(metadata["height"])),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create tracking overlay: {overlay_path}")
    rows_by_frame: dict[int, list[dict[str, Any]]] = {}
    for record in assignment_rows:
        rows_by_frame.setdefault(int(record["frame_index"]), []).append(record)
    frame_files = sorted((stage01_dir / "frames").glob("frame_*.png"))
    for frame_file in frame_files:
        frame_id = int(frame_file.stem.split("_")[-1])
        frame = cv2.imread(str(frame_file))
        for record in rows_by_frame.get(frame_id, []):
            x1, y1, x2, y2 = [int(record[key]) for key in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
            color = (0, 255, 0) if record["accepted_track"] else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, record["identity_group"], (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        writer.write(frame)
    writer.release()

    metrics = {
        "detection_count": len(assignment_rows),
        "raw_track_count": len(tracks),
        "accepted_track_count": len(accepted_tracks),
        "longest_track_frames": max((len(track["observations"]) for track in accepted_tracks.values()), default=0),
        "suspected_id_switch_count": len(suspected),
        "merge_event_count": len(merge_events),
    }
    return StageExecutionResult(
        metrics=metrics,
        outputs={
            "tracklets": str(tracklets_dir),
            "tracks": str(tracks_path),
            "track_summary": str(summary_path),
            "tracking_overlay": str(overlay_path),
            "suspected_id_switches": str(switches_path),
        },
        previews={"tracking_overlay": str(overlay_path)},
        model_manifest=_model_manifest(context.spec, context.config),
    )


def _run_context_crops_contract(context: StageContext) -> StageExecutionResult:
    import cv2
    import numpy as np
    import pandas as pd

    cfg = context.config.get("crops", {})
    input_cfg = context.config.get("input", {})
    video_path = Path(str(input_cfg.get("video_path", "video")))
    video_name = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem).strip("._") or "video"
    outputs_root = Path(str(context.config.get("paths", {}).get("outputs_root", "outputs")))
    stage01_dir = outputs_root / video_name / "stage_01"
    stage03_dir = outputs_root / video_name / "stage_03"
    tracks_path = stage03_dir / "tracks.parquet"
    if not tracks_path.exists():
        raise FileNotFoundError(f"Stage 03 tracks not found: {tracks_path}")
    tracks = pd.read_parquet(tracks_path, engine="fastparquet")
    tracks = tracks[tracks["accepted_track"] == True].sort_values(["track_id", "frame_index"])  # noqa: E712

    face_scale = float(cfg.get("face_crop_scale", 1.8))
    context_scale_x = float(cfg.get("context_crop_scale_x", 3.0))
    context_scale_y = float(cfg.get("context_crop_scale_y", 3.5))
    face_size = tuple(int(value) for value in cfg.get("face_output_size", [256, 256]))
    context_size = tuple(int(value) for value in cfg.get("context_output_size", [224, 224]))
    create_masks = bool(cfg.get("create_masks", True))
    if min(*face_size, *context_size) <= 0:
        raise ValueError("Crop output sizes must be positive")

    metadata_rows: list[dict[str, Any]] = []
    mask_pixel_stats = {name: [] for name in ("face", "hair", "head", "neck_shoulders", "background")}
    for identity_group, group in tracks.groupby("identity_group", sort=True):
        person_dir = ensure_dir(context.paths.outputs_dir / str(identity_group))
        face_dir = ensure_dir(person_dir / "face_crops")
        context_dir = ensure_dir(person_dir / "context_crops")
        mask_dirs = {
            name: ensure_dir(person_dir / "masks" / name)
            for name in ("face", "hair", "head", "neck_shoulders", "background")
        }
        person_rows: list[dict[str, Any]] = []
        for row in group.itertuples(index=False):
            frame_id = int(row.frame_index)
            frame_path = stage01_dir / "frames" / f"frame_{frame_id:06d}.png"
            frame = cv2.imread(str(frame_path))
            if frame is None:
                raise RuntimeError(f"Could not decode frame: {frame_path}")
            height, width = frame.shape[:2]
            box = np.asarray([row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2], dtype=np.float32)
            box_w, box_h = float(box[2] - box[0]), float(box[3] - box[1])
            center_x = float((box[0] + box[2]) / 2.0)
            center_y = float((box[1] + box[3]) / 2.0)

            def scaled_box(scale_x: float, scale_y: float, y_shift: float = 0.0) -> list[int]:
                desired_w, desired_h = box_w * scale_x, box_h * scale_y
                cx, cy = center_x, center_y + box_h * y_shift
                x1, y1 = int(np.floor(cx - desired_w / 2.0)), int(np.floor(cy - desired_h / 2.0))
                x2, y2 = int(np.ceil(cx + desired_w / 2.0)), int(np.ceil(cy + desired_h / 2.0))
                # Shift into the source frame before clipping so hair/shoulders are retained when possible.
                if x1 < 0:
                    x2 -= x1
                    x1 = 0
                if x2 > width:
                    x1 -= x2 - width
                    x2 = width
                if y1 < 0:
                    y2 -= y1
                    y1 = 0
                if y2 > height:
                    y1 -= y2 - height
                    y2 = height
                return [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]

            face_box = scaled_box(face_scale, face_scale, y_shift=0.0)
            context_box = scaled_box(context_scale_x, context_scale_y, y_shift=0.12)
            face_source = frame[face_box[1] : face_box[3], face_box[0] : face_box[2]]
            context_source = frame[context_box[1] : context_box[3], context_box[0] : context_box[2]]
            if face_source.size == 0 or context_source.size == 0:
                raise RuntimeError(f"Empty crop for frame {frame_id}")
            face_crop = cv2.resize(face_source, face_size, interpolation=cv2.INTER_AREA)
            context_crop = cv2.resize(context_source, context_size, interpolation=cv2.INTER_AREA)
            key = f"frame_{frame_id:06d}"
            face_path = face_dir / f"{key}.png"
            context_path = context_dir / f"{key}.png"
            cv2.imwrite(str(face_path), face_crop, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            cv2.imwrite(str(context_path), context_crop, [cv2.IMWRITE_PNG_COMPRESSION, 3])

            sx = context_size[0] / max(context_box[2] - context_box[0], 1)
            sy = context_size[1] / max(context_box[3] - context_box[1], 1)
            landmarks = np.asarray(json.loads(row.landmarks_json), dtype=np.float32)
            landmarks_context = np.column_stack(
                ((landmarks[:, 0] - context_box[0]) * sx, (landmarks[:, 1] - context_box[1]) * sy)
            )
            landmarks_context[:, 0] = np.clip(landmarks_context[:, 0], 0, context_size[0] - 1)
            landmarks_context[:, 1] = np.clip(landmarks_context[:, 1], 0, context_size[1] - 1)

            mask_paths: dict[str, str] = {}
            if create_masks:
                mask_shape = (context_size[1], context_size[0])
                face_mask = np.zeros(mask_shape, dtype=np.uint8)
                hull = cv2.convexHull(np.round(landmarks_context).astype(np.int32))
                cv2.fillConvexPoly(face_mask, hull, 255)
                face_mask = cv2.morphologyEx(face_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

                bx1 = int(round((box[0] - context_box[0]) * sx))
                by1 = int(round((box[1] - context_box[1]) * sy))
                bx2 = int(round((box[2] - context_box[0]) * sx))
                by2 = int(round((box[3] - context_box[1]) * sy))
                bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
                head_mask = np.zeros(mask_shape, dtype=np.uint8)
                head_center = (int((bx1 + bx2) / 2), int(by1 + 0.43 * bh))
                head_axes = (max(1, int(0.62 * bw)), max(1, int(0.68 * bh)))
                cv2.ellipse(head_mask, head_center, head_axes, 0, 0, 360, 255, -1)
                head_mask = cv2.bitwise_or(head_mask, face_mask)

                dilated_face = cv2.dilate(face_mask, np.ones((7, 7), np.uint8), iterations=1)
                hair_mask = cv2.bitwise_and(head_mask, cv2.bitwise_not(dilated_face))
                hair_limit = np.zeros(mask_shape, dtype=np.uint8)
                hair_limit[: min(mask_shape[0], int(by1 + 0.58 * bh)), :] = 255
                hair_mask = cv2.bitwise_and(hair_mask, hair_limit)

                neck_shoulders = np.zeros(mask_shape, dtype=np.uint8)
                shoulder_y = min(mask_shape[0] - 1, int(by1 + 0.78 * bh))
                neck_left, neck_right = int(bx1 + 0.28 * bw), int(bx2 - 0.28 * bw)
                polygon = np.asarray(
                    [
                        [neck_left, shoulder_y], [neck_right, shoulder_y],
                        [min(mask_shape[1] - 1, bx2 + int(0.75 * bw)), mask_shape[0] - 1],
                        [max(0, bx1 - int(0.75 * bw)), mask_shape[0] - 1],
                    ],
                    dtype=np.int32,
                )
                cv2.fillConvexPoly(neck_shoulders, polygon, 255)
                neck_shoulders = cv2.bitwise_and(neck_shoulders, cv2.bitwise_not(head_mask))
                foreground = cv2.bitwise_or(head_mask, neck_shoulders)
                background = cv2.bitwise_not(foreground)
                masks = {
                    "face": face_mask,
                    "hair": hair_mask,
                    "head": head_mask,
                    "neck_shoulders": neck_shoulders,
                    "background": background,
                }
                for name, mask in masks.items():
                    target = mask_dirs[name] / f"{key}.png"
                    if not cv2.imwrite(str(target), mask):
                        raise RuntimeError(f"Could not write mask: {target}")
                    mask_paths[name] = str(target)
                    mask_pixel_stats[name].append(int(np.count_nonzero(mask)))

            record = {
                "identity_group": str(identity_group),
                "frame_index": frame_id,
                "timestamp_ms": float(row.timestamp_ms),
                "source_frame_path": str(frame_path),
                "source_bbox_json": json.dumps(box.astype(float).tolist(), separators=(",", ":")),
                "face_crop_box_json": json.dumps(face_box, separators=(",", ":")),
                "context_crop_box_json": json.dumps(context_box, separators=(",", ":")),
                "face_crop_path": str(face_path),
                "context_crop_path": str(context_path),
                "face_output_width": face_size[0],
                "face_output_height": face_size[1],
                "context_output_width": context_size[0],
                "context_output_height": context_size[1],
                "context_scale_x": sx,
                "context_scale_y": sy,
                "landmarks_context_json": json.dumps(landmarks_context.astype(float).tolist(), separators=(",", ":")),
                "face_mask_path": mask_paths.get("face", ""),
                "hair_mask_path": mask_paths.get("hair", ""),
                "head_mask_path": mask_paths.get("head", ""),
                "neck_shoulders_mask_path": mask_paths.get("neck_shoulders", ""),
                "background_mask_path": mask_paths.get("background", ""),
            }
            person_rows.append(record)
            metadata_rows.append(record)
        person_metadata = person_dir / "crop_metadata.parquet"
        _write_rows_contract(person_metadata, person_rows, list(person_rows[0].keys()) if person_rows else ["frame_index"])

    metadata_path = context.paths.outputs_dir / "crop_metadata.parquet"
    _write_rows_contract(metadata_path, metadata_rows, list(metadata_rows[0].keys()) if metadata_rows else ["frame_index"])
    metrics = {
        "identity_count": int(tracks["identity_group"].nunique()) if len(tracks) else 0,
        "crop_count": len(metadata_rows),
        "face_output_size": list(face_size),
        "context_output_size": list(context_size),
        "masks_created": create_masks,
        "mean_mask_pixels": {
            name: float(np.mean(values)) if values else 0.0 for name, values in mask_pixel_stats.items()
        },
    }
    outputs = {"crop_metadata": str(metadata_path)}
    for identity_group in sorted(tracks["identity_group"].unique().tolist()):
        outputs[str(identity_group)] = str(context.paths.outputs_dir / str(identity_group))
    return StageExecutionResult(
        metrics=metrics,
        outputs=outputs,
        previews={"person_0001_context_crops": str(context.paths.outputs_dir / "person_0001" / "context_crops")},
        model_manifest=_model_manifest(context.spec, context.config),
    )


def _run_quality_selection_contract(context: StageContext) -> StageExecutionResult:
    import os

    import cv2
    import numpy as np
    import pandas as pd

    cfg = context.config.get("quality_selection", {})
    input_cfg = context.config.get("input", {})
    video_path = Path(str(input_cfg.get("video_path", "video")))
    video_name = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem).strip("._") or "video"
    outputs_root = Path(str(context.config.get("paths", {}).get("outputs_root", "outputs")))
    stage03_dir = outputs_root / video_name / "stage_03"
    stage04_dir = outputs_root / video_name / "stage_04"
    tracks_path = stage03_dir / "tracks.parquet"
    crops_path = stage04_dir / "crop_metadata.parquet"
    if not tracks_path.exists() or not crops_path.exists():
        raise FileNotFoundError("Stage 03 tracks and Stage 04 crop metadata are required")
    tracks = pd.read_parquet(tracks_path, engine="fastparquet")
    crops = pd.read_parquet(crops_path, engine="fastparquet")
    source = tracks.merge(
        crops,
        on=["identity_group", "frame_index", "timestamp_ms"],
        how="inner",
        suffixes=("_track", "_crop"),
    ).sort_values(["identity_group", "frame_index"])
    if source.empty:
        raise RuntimeError("No matched Stage 03/04 observations for quality scoring")

    weights = cfg.get("weights", {})
    component_names = ["face_size", "blur", "pose", "illumination", "occlusion", "detection_confidence"]
    component_weights = {name: float(weights.get(name, 1.0 / len(component_names))) for name in component_names}
    weight_total = sum(component_weights.values())
    if weight_total <= 0:
        raise ValueError("Quality weights must sum to a positive value")
    component_weights = {name: value / weight_total for name, value in component_weights.items()}

    raw_rows: list[dict[str, Any]] = []
    for row in source.itertuples(index=False):
        face = cv2.imread(str(row.face_crop_path))
        context_crop = cv2.imread(str(row.context_crop_path))
        if face is None or context_crop is None:
            raise RuntimeError(f"Could not read crop for frame {row.frame_index}")
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        illumination_mean = float(gray.mean())
        illumination_std = float(gray.std())
        brightness_balance = max(0.0, 1.0 - abs(illumination_mean - 127.5) / 127.5)
        contrast_score = min(1.0, illumination_std / 64.0)
        illumination_score = 0.7 * brightness_balance + 0.3 * contrast_score
        face_min_size = min(float(row.face_width), float(row.face_height))
        face_size_score = min(1.0, face_min_size / 256.0)
        pose_score = float(np.exp(-((abs(float(row.yaw)) / 45.0) ** 2 + (abs(float(row.pitch)) / 35.0) ** 2)))
        landmarks = np.asarray(json.loads(row.landmarks_context_json), dtype=np.float32)
        landmark_visible = np.mean(
            (landmarks[:, 0] >= 1)
            & (landmarks[:, 0] < int(row.context_output_width) - 1)
            & (landmarks[:, 1] >= 1)
            & (landmarks[:, 1] < int(row.context_output_height) - 1)
        )
        source_box = np.asarray(json.loads(row.source_bbox_json), dtype=np.float32)
        source_frame = cv2.imread(str(row.source_frame_path))
        h, w = source_frame.shape[:2]
        bbox_visible = float(
            source_box[0] >= 0 and source_box[1] >= 0 and source_box[2] < w and source_box[3] < h
        )
        occlusion_score = float(0.8 * landmark_visible + 0.2 * bbox_visible)
        det_confidence_score = float(np.clip((float(row.det_score) - 0.30) / 0.70, 0.0, 1.0))
        yaw, pitch = float(row.yaw), float(row.pitch)
        if pitch <= -15.0:
            pose_bucket = "down"
        elif pitch >= 10.0:
            pose_bucket = "up"
        elif yaw <= -15.0:
            pose_bucket = "left"
        elif yaw >= 15.0:
            pose_bucket = "right"
        else:
            pose_bucket = "frontal"
        raw_rows.append(
            {
                "identity_group": str(row.identity_group),
                "frame_index": int(row.frame_index),
                "timestamp_ms": float(row.timestamp_ms),
                "yaw": yaw,
                "pitch": pitch,
                "roll": float(row.roll),
                "pose_bucket": pose_bucket,
                "blur_variance": blur_variance,
                "illumination_mean": illumination_mean,
                "illumination_std": illumination_std,
                "face_min_size": face_min_size,
                "face_size_score": face_size_score,
                "pose_score": pose_score,
                "illumination_score": illumination_score,
                "occlusion_score": occlusion_score,
                "detection_confidence_score": det_confidence_score,
                "face_crop_path": str(row.face_crop_path),
                "context_crop_path": str(row.context_crop_path),
            }
        )

    blur_values = np.asarray([row["blur_variance"] for row in raw_rows], dtype=np.float32)
    blur_low, blur_high = np.percentile(blur_values, [5, 95])
    for row in raw_rows:
        row["blur_score"] = float(np.clip((row["blur_variance"] - blur_low) / max(blur_high - blur_low, 1e-8), 0.0, 1.0))
        row["quality_score"] = float(
            component_weights["face_size"] * row["face_size_score"]
            + component_weights["blur"] * row["blur_score"]
            + component_weights["pose"] * row["pose_score"]
            + component_weights["illumination"] * row["illumination_score"]
            + component_weights["occlusion"] * row["occlusion_score"]
            + component_weights["detection_confidence"] * row["detection_confidence_score"]
        )
        row["selected"] = False
        row["selected_path"] = ""

    targets = {name: int(value) for name, value in cfg.get("targets", {}).items()}
    min_frame_gap = max(0, int(cfg.get("min_frame_gap", 3)))
    selected_root = ensure_dir(context.paths.outputs_dir / "selected_frames")
    selection_report: dict[str, Any] = {}
    for identity_group in sorted({row["identity_group"] for row in raw_rows}):
        identity_report: dict[str, Any] = {}
        for bucket in ("frontal", "left", "right", "up", "down"):
            target_count = targets.get(bucket, 0)
            candidates = sorted(
                [row for row in raw_rows if row["identity_group"] == identity_group and row["pose_bucket"] == bucket],
                key=lambda item: item["quality_score"],
                reverse=True,
            )
            selected: list[dict[str, Any]] = []
            for candidate in candidates:
                if all(abs(candidate["frame_index"] - item["frame_index"]) >= min_frame_gap for item in selected):
                    selected.append(candidate)
                if len(selected) >= target_count:
                    break
            if len(selected) < target_count:
                for candidate in candidates:
                    if candidate not in selected:
                        selected.append(candidate)
                    if len(selected) >= target_count:
                        break
            target_dir = ensure_dir(selected_root / identity_group / bucket)
            for candidate in selected:
                source_path = Path(candidate["face_crop_path"])
                target_path = target_dir / source_path.name
                if not target_path.exists():
                    try:
                        os.link(source_path, target_path)
                    except OSError:
                        shutil.copy2(source_path, target_path)
                candidate["selected"] = True
                candidate["selected_path"] = str(target_path)
            identity_report[bucket] = {
                "target": target_count,
                "candidate_count": len(candidates),
                "selected_count": len(selected),
                "shortfall": max(0, target_count - len(selected)),
                "selected_frame_indices": sorted(item["frame_index"] for item in selected),
            }
        selection_report[identity_group] = identity_report

    columns = list(raw_rows[0].keys())
    quality_path = context.paths.outputs_dir / "quality_scores.parquet"
    _write_rows_contract(quality_path, raw_rows, columns)
    quality_values = np.asarray([row["quality_score"] for row in raw_rows], dtype=np.float32)
    coverage_report = {
        "quality_backend": "baseline_heuristic",
        "optional_fiqa": {
            "ofiq_requested": bool(cfg.get("use_ofiq", False)),
            "ofiq_used": False,
            "efficient_fiqa_requested": bool(cfg.get("use_efficient_fiqa", False)),
            "efficient_fiqa_used": False,
        },
        "pose_bucket_rules_degrees": {
            "down": "pitch <= -15",
            "up": "pitch >= 10",
            "left": "-15 < pitch < 10 and yaw <= -15",
            "right": "-15 < pitch < 10 and yaw >= 15",
            "frontal": "remaining frames",
        },
        "component_weights": component_weights,
        "blur_normalization_percentiles": {"p05": float(blur_low), "p95": float(blur_high)},
        "quality_distribution": {
            "min": float(quality_values.min()),
            "mean": float(quality_values.mean()),
            "p50": float(np.percentile(quality_values, 50)),
            "p95": float(np.percentile(quality_values, 95)),
            "max": float(quality_values.max()),
        },
        "selection": selection_report,
        "selected_total": sum(row["selected"] for row in raw_rows),
        "duplicate_selection_count": 0,
    }
    report_path = context.paths.outputs_dir / "pose_coverage_report.json"
    write_json(report_path, coverage_report)
    shortfall_total = sum(
        bucket["shortfall"] for identity in selection_report.values() for bucket in identity.values()
    )
    metrics = {
        "frames_scored": len(raw_rows),
        "frames_selected": int(sum(row["selected"] for row in raw_rows)),
        "selection_target": int(sum(targets.values()) * len(selection_report)),
        "selection_shortfall": int(shortfall_total),
        "mean_quality_score": float(quality_values.mean()),
    }
    return StageExecutionResult(
        metrics=metrics,
        outputs={
            "quality_scores": str(quality_path),
            "selected_frames": str(selected_root),
            "pose_coverage_report": str(report_path),
        },
        previews={"selected_frames": str(selected_root)},
        model_manifest=_model_manifest(context.spec, context.config),
    )


def _run_original_fidelity_contract(context: StageContext) -> StageExecutionResult:
    import cv2
    import numpy as np
    import pandas as pd

    cfg = context.config.get("original_branch", {})
    if bool(cfg.get("use_generative_restoration", False)):
        raise ValueError("Stage 06 forbids generative restoration")
    input_cfg = context.config.get("input", {})
    video_path = Path(str(input_cfg.get("video_path", "video")))
    video_name = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem).strip("._") or "video"
    outputs_root = Path(str(context.config.get("paths", {}).get("outputs_root", "outputs")))
    stage01_dir = outputs_root / video_name / "stage_01"
    stage03_dir = outputs_root / video_name / "stage_03"
    stage05_dir = outputs_root / video_name / "stage_05"
    quality_path = stage05_dir / "quality_scores.parquet"
    tracks_path = stage03_dir / "tracks.parquet"
    if not quality_path.exists() or not tracks_path.exists():
        raise FileNotFoundError("Stage 03 tracks and Stage 05 quality scores are required")
    quality = pd.read_parquet(quality_path, engine="fastparquet")
    selected = quality[quality["selected"] == True].copy()  # noqa: E712
    tracks = pd.read_parquet(tracks_path, engine="fastparquet")
    selected = selected.merge(
        tracks[
            [
                "identity_group", "frame_index", "landmarks_json", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
                "yaw", "pitch", "roll", "det_score",
            ]
        ],
        on=["identity_group", "frame_index"],
        how="inner",
        suffixes=("", "_track"),
    ).sort_values(["identity_group", "frame_index"])
    if selected.empty:
        raise RuntimeError("Stage 05 contains no selected frames")

    landmarks_dir = ensure_dir(context.paths.outputs_dir / "landmarks")
    flow_dir = ensure_dir(context.paths.outputs_dir / "flow")
    pose_dir = ensure_dir(context.paths.outputs_dir / "pose")
    motion_dir = ensure_dir(context.paths.outputs_dir / "region_motion")
    evidence_rows: list[dict[str, Any]] = []
    for row in selected.itertuples(index=False):
        frame_id = int(row.frame_index)
        frame_path = stage01_dir / "frames" / f"frame_{frame_id:06d}.png"
        previous_frame_id = max(0, frame_id - 1)
        previous_path = stage01_dir / "frames" / f"frame_{previous_frame_id:06d}.png"
        frame = cv2.imread(str(frame_path))
        previous = cv2.imread(str(previous_path))
        if frame is None or previous is None:
            raise RuntimeError(f"Could not decode original frames for evidence at frame {frame_id}")
        height, width = frame.shape[:2]
        landmarks = np.asarray(json.loads(row.landmarks_json), dtype=np.float32)
        visible = (
            (landmarks[:, 0] >= 0)
            & (landmarks[:, 0] < width)
            & (landmarks[:, 1] >= 0)
            & (landmarks[:, 1] < height)
        )
        visibility = float(visible.mean())
        key = f"{row.identity_group}_frame_{frame_id:06d}"

        landmarks_path = landmarks_dir / f"{key}.json"
        write_json(
            landmarks_path,
            {
                "identity_group": row.identity_group,
                "frame_index": frame_id,
                "source": "InsightFace 106 landmarks measured on original frame",
                "source_frame_path": str(frame_path),
                "landmarks": landmarks.astype(float).tolist(),
                "visible": visible.astype(bool).tolist(),
                "visibility_ratio": visibility,
            },
        )
        pose_path = pose_dir / f"{key}.json"
        write_json(
            pose_path,
            {
                "identity_group": row.identity_group,
                "frame_index": frame_id,
                "source": "InsightFace head pose measured on original frame",
                "yaw": float(row.yaw),
                "pitch": float(row.pitch),
                "roll": float(row.roll),
            },
        )

        previous_gray = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
        current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            previous_gray,
            current_gray,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=21,
            iterations=5,
            poly_n=7,
            poly_sigma=1.5,
            flags=0,
        )
        x1 = max(0, int(np.floor(row.bbox_x1)))
        y1 = max(0, int(np.floor(row.bbox_y1)))
        x2 = min(width, int(np.ceil(row.bbox_x2)))
        y2 = min(height, int(np.ceil(row.bbox_y2)))
        flow_crop = flow[y1:y2, x1:x2].astype(np.float32)
        flow_path = flow_dir / f"{key}.npy"
        np.save(flow_path, flow_crop)
        magnitude, angle = cv2.cartToPolar(flow_crop[..., 0], flow_crop[..., 1])
        hsv = np.zeros((flow_crop.shape[0], flow_crop.shape[1], 3), dtype=np.uint8)
        hsv[..., 0] = (angle * 90 / np.pi).astype(np.uint8)
        hsv[..., 1] = 255
        scale = max(float(np.percentile(magnitude, 95)), 1e-6)
        hsv[..., 2] = np.clip(magnitude * 255 / scale, 0, 255).astype(np.uint8)
        flow_preview_path = flow_dir / f"{key}_preview.png"
        cv2.imwrite(str(flow_preview_path), cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

        bbox_w = max(float(row.bbox_x2 - row.bbox_x1), 1.0)
        bbox_h = max(float(row.bbox_y2 - row.bbox_y1), 1.0)
        normalized_x = (landmarks[:, 0] - float(row.bbox_x1)) / bbox_w
        normalized_y = (landmarks[:, 1] - float(row.bbox_y1)) / bbox_h
        region_masks = {
            "left_eye": (normalized_x < 0.5) & (normalized_y >= 0.25) & (normalized_y < 0.55),
            "right_eye": (normalized_x >= 0.5) & (normalized_y >= 0.25) & (normalized_y < 0.55),
            "brows": (normalized_y >= 0.12) & (normalized_y < 0.36),
            "mouth": (normalized_y >= 0.60) & (normalized_y < 0.92),
        }
        region_metrics: dict[str, Any] = {}
        for region_name, region_mask in region_masks.items():
            points = np.round(landmarks[region_mask]).astype(np.int32)
            points[:, 0] = np.clip(points[:, 0], 0, width - 1)
            points[:, 1] = np.clip(points[:, 1], 0, height - 1)
            vectors = flow[points[:, 1], points[:, 0]] if len(points) else np.zeros((0, 2), dtype=np.float32)
            vector_magnitude = np.linalg.norm(vectors, axis=1) if len(vectors) else np.zeros((0,), dtype=np.float32)
            region_metrics[region_name] = {
                "landmark_count": int(len(points)),
                "mean_dx": float(vectors[:, 0].mean()) if len(vectors) else 0.0,
                "mean_dy": float(vectors[:, 1].mean()) if len(vectors) else 0.0,
                "mean_magnitude": float(vector_magnitude.mean()) if len(vectors) else 0.0,
                "p95_magnitude": float(np.percentile(vector_magnitude, 95)) if len(vectors) else 0.0,
            }
        region_motion_path = motion_dir / f"{key}.json"
        write_json(
            region_motion_path,
            {
                "identity_group": row.identity_group,
                "frame_index": frame_id,
                "previous_frame_index": previous_frame_id,
                "source": "Farneback optical flow on consecutive original frames sampled at original landmarks",
                "regions": region_metrics,
            },
        )
        frame_confidence = float(
            0.55 * float(row.quality_score)
            + 0.25 * np.clip((float(row.det_score) - 0.30) / 0.70, 0.0, 1.0)
            + 0.20 * visibility
        )
        evidence_rows.append(
            {
                "identity_group": str(row.identity_group),
                "frame_index": frame_id,
                "previous_frame_index": previous_frame_id,
                "timestamp_ms": float(row.timestamp_ms),
                "pose_bucket": str(row.pose_bucket),
                "quality_score": float(row.quality_score),
                "detection_score": float(row.det_score),
                "visibility": visibility,
                "frame_confidence": frame_confidence,
                "yaw": float(row.yaw),
                "pitch": float(row.pitch),
                "roll": float(row.roll),
                "mean_flow_magnitude": float(magnitude.mean()),
                "p95_flow_magnitude": float(np.percentile(magnitude, 95)),
                "left_eye_motion": region_metrics["left_eye"]["mean_magnitude"],
                "right_eye_motion": region_metrics["right_eye"]["mean_magnitude"],
                "brow_motion": region_metrics["brows"]["mean_magnitude"],
                "mouth_motion": region_metrics["mouth"]["mean_magnitude"],
                "landmarks_path": str(landmarks_path),
                "flow_path": str(flow_path),
                "flow_preview_path": str(flow_preview_path),
                "pose_path": str(pose_path),
                "region_motion_path": str(region_motion_path),
                "source_frame_path": str(frame_path),
                "generative_restoration_used": False,
            }
        )

    evidence_path = context.paths.outputs_dir / "original_evidence.parquet"
    _write_rows_contract(evidence_path, evidence_rows, list(evidence_rows[0].keys()))
    confidence_values = np.asarray([row["frame_confidence"] for row in evidence_rows], dtype=np.float32)
    metrics = {
        "evidence_frame_count": len(evidence_rows),
        "landmark_files": len(list(landmarks_dir.glob("*.json"))),
        "flow_files": len(list(flow_dir.glob("*.npy"))),
        "pose_files": len(list(pose_dir.glob("*.json"))),
        "region_motion_files": len(list(motion_dir.glob("*.json"))),
        "mean_frame_confidence": float(confidence_values.mean()),
        "min_frame_confidence": float(confidence_values.min()),
        "generative_restoration_used": False,
    }
    return StageExecutionResult(
        metrics=metrics,
        outputs={
            "landmarks": str(landmarks_dir),
            "flow": str(flow_dir),
            "pose": str(pose_dir),
            "region_motion": str(motion_dir),
            "original_evidence": str(evidence_path),
        },
        previews={"flow_previews": str(flow_dir)},
        model_manifest=_model_manifest(context.spec, context.config),
    )


def _run_temporal_enhancement_contract(context: StageContext) -> StageExecutionResult:
    import cv2
    import numpy as np
    import pandas as pd
    import torch

    from ..adapters.face import InsightFaceAnalyzer
    from ..adapters.realbasicvsr_runtime import load_realbasicvsr

    cfg = context.config.get("enhancement", {})
    if str(cfg.get("temporal_model", "RealBasicVSR")).lower() != "realbasicvsr":
        raise ValueError("Stage 07 currently requires the RealBasicVSR temporal model")
    if not bool(cfg.get("keep_original_parallel", True)):
        raise ValueError("Stage 07 must keep original data in parallel")
    input_cfg = context.config.get("input", {})
    video_path = Path(str(input_cfg.get("video_path", "video")))
    video_name = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem).strip("._") or "video"
    outputs_root = Path(str(context.config.get("paths", {}).get("outputs_root", "outputs")))
    stage05_dir = outputs_root / video_name / "stage_05"
    stage06_dir = outputs_root / video_name / "stage_06"
    quality_path = stage05_dir / "quality_scores.parquet"
    evidence_path = stage06_dir / "original_evidence.parquet"
    checkpoint_path = Path("external/repos/RealBasicVSR/checkpoints/RealBasicVSR_x4.pth")
    if not quality_path.exists() or not evidence_path.exists() or not checkpoint_path.exists():
        raise FileNotFoundError("Stage 05/06 evidence and RealBasicVSR checkpoint are required")
    quality = pd.read_parquet(quality_path, engine="fastparquet")
    selected = quality[quality["selected"] == True].sort_values(  # noqa: E712
        ["identity_group", "pose_bucket", "frame_index"]
    )
    evidence = pd.read_parquet(evidence_path, engine="fastparquet")
    evidence_by_frame = {
        (str(row.identity_group), int(row.frame_index)): row for row in evidence.itertuples(index=False)
    }
    enhanced_root = ensure_dir(context.paths.outputs_dir / "enhanced_tracklets")
    comparisons_dir = ensure_dir(context.paths.outputs_dir / "comparison_grids")
    model = load_realbasicvsr(checkpoint_path, device="cuda")
    inference_rows: list[dict[str, Any]] = []
    sequence_metrics: dict[str, Any] = {}
    max_sequence_length = max(2, int(cfg.get("max_sequence_length", 10)))
    restoration_strength = float(np.clip(cfg.get("restoration_strength", 0.45), 0.0, 1.0))
    for (identity_group, pose_bucket), group in selected.groupby(["identity_group", "pose_bucket"], sort=True):
        group = group.sort_values("frame_index")
        output_dir = ensure_dir(enhanced_root / str(identity_group) / str(pose_bucket))
        paths = [Path(str(value)) for value in group["face_crop_path"].tolist()]
        frame_ids = [int(value) for value in group["frame_index"].tolist()]
        sequence_key = f"{identity_group}/{pose_bucket}"
        sequence_metrics[sequence_key] = {"input_frames": len(paths), "chunks": 0}
        for start in range(0, len(paths), max_sequence_length):
            chunk_paths = paths[start : start + max_sequence_length]
            chunk_ids = frame_ids[start : start + max_sequence_length]
            images = []
            for path in chunk_paths:
                image = cv2.imread(str(path))
                if image is None:
                    raise RuntimeError(f"Could not read selected crop: {path}")
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                images.append(torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.0)
            tensor = torch.stack(images, dim=0).unsqueeze(0).cuda()
            with torch.inference_mode():
                restored = model(tensor).squeeze(0).clamp_(0.0, 1.0)
                bicubic = torch.nn.functional.interpolate(
                    tensor.squeeze(0), scale_factor=4, mode="bicubic", align_corners=False
                ).clamp_(0.0, 1.0)
                output = (restoration_strength * restored + (1.0 - restoration_strength) * bicubic).cpu()
            sequence_metrics[sequence_key]["chunks"] += 1
            for item_index, (source_path, frame_id) in enumerate(zip(chunk_paths, chunk_ids)):
                enhanced_rgb = (output[item_index].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                enhanced_bgr = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR)
                target_path = output_dir / f"frame_{frame_id:06d}.png"
                if not cv2.imwrite(str(target_path), enhanced_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                    raise RuntimeError(f"Could not write enhanced frame: {target_path}")
                inference_rows.append(
                    {
                        "identity_group": str(identity_group),
                        "pose_bucket": str(pose_bucket),
                        "frame_index": frame_id,
                        "original_path": str(source_path),
                        "enhanced_path": str(target_path),
                        "model": "RealBasicVSR_x4",
                        "codeformer_used": False,
                    }
                )
            del tensor, restored, bicubic, output
    del model
    torch.cuda.empty_cache()

    analyzer = InsightFaceAnalyzer(
        model_name="buffalo_l",
        det_size=(512, 512),
        providers=["CUDAExecutionProvider"],
        min_det_score=0.20,
        min_face_size=32,
        force_gpu=True,
    )
    validation_rows: list[dict[str, Any]] = []
    for record in inference_rows:
        original = cv2.imread(record["original_path"])
        enhanced_x4 = cv2.imread(record["enhanced_path"])
        enhanced = cv2.resize(enhanced_x4, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_AREA)
        original_faces = analyzer.analyze(original)
        enhanced_faces = analyzer.analyze(enhanced)
        if not original_faces or not enhanced_faces:
            validation_rows.append({**record, "validation_ok": False, "validation_error": "face_redetection_failed"})
            continue
        original_face, enhanced_face = original_faces[0], enhanced_faces[0]
        original_landmarks = np.asarray(original_face.landmarks, dtype=np.float32)
        enhanced_landmarks = np.asarray(enhanced_face.landmarks, dtype=np.float32)
        count = min(len(original_landmarks), len(enhanced_landmarks))
        shifts = np.linalg.norm(original_landmarks[:count] - enhanced_landmarks[:count], axis=1)
        box = np.asarray(original_face.bbox, dtype=np.float32)
        box_w, box_h = max(float(box[2] - box[0]), 1.0), max(float(box[3] - box[1]), 1.0)
        normalized_x = (original_landmarks[:count, 0] - box[0]) / box_w
        normalized_y = (original_landmarks[:count, 1] - box[1]) / box_h
        regions = {
            "eye": (normalized_y >= 0.25) & (normalized_y < 0.55),
            "brow": (normalized_y >= 0.12) & (normalized_y < 0.36),
            "mouth": (normalized_y >= 0.60) & (normalized_y < 0.92),
        }
        original_embedding = np.asarray(original_face.embedding, dtype=np.float32)
        enhanced_embedding = np.asarray(enhanced_face.embedding, dtype=np.float32)
        embedding_cosine = float(
            np.dot(original_embedding, enhanced_embedding)
            / max(float(np.linalg.norm(original_embedding) * np.linalg.norm(enhanced_embedding)), 1e-8)
        )
        comparison = np.concatenate((original, enhanced), axis=1)
        comparison_path = comparisons_dir / f"{record['identity_group']}_frame_{record['frame_index']:06d}.jpg"
        cv2.putText(comparison, "ORIGINAL", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(comparison, "REALBASICVSR x4 (downsampled preview)", (original.shape[1] + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 0), 2)
        cv2.imwrite(str(comparison_path), comparison, [cv2.IMWRITE_JPEG_QUALITY, 92])
        validation_rows.append(
            {
                **record,
                "validation_ok": True,
                "validation_error": "",
                "mean_landmark_shift_px": float(shifts.mean()),
                "max_landmark_shift_px": float(shifts.max()),
                "eye_shift_px": float(shifts[regions["eye"]].mean()) if regions["eye"].any() else 0.0,
                "brow_shift_px": float(shifts[regions["brow"]].mean()) if regions["brow"].any() else 0.0,
                "mouth_shift_px": float(shifts[regions["mouth"]].mean()) if regions["mouth"].any() else 0.0,
                "embedding_cosine": embedding_cosine,
                "embedding_drift": 1.0 - embedding_cosine,
                "comparison_path": str(comparison_path),
            }
        )

    valid_rows = [row for row in validation_rows if row.get("validation_ok")]
    flicker_sequences: dict[str, Any] = {}
    flicker_ratios = []
    for sequence_key in sequence_metrics:
        identity_group, pose_bucket = sequence_key.split("/", 1)
        rows = sorted(
            [row for row in inference_rows if row["identity_group"] == identity_group and row["pose_bucket"] == pose_bucket],
            key=lambda row: row["frame_index"],
        )
        original_diffs, enhanced_diffs = [], []
        for previous, current in zip(rows, rows[1:]):
            original_a = cv2.imread(previous["original_path"], cv2.IMREAD_GRAYSCALE)
            original_b = cv2.imread(current["original_path"], cv2.IMREAD_GRAYSCALE)
            enhanced_a = cv2.resize(cv2.imread(previous["enhanced_path"], cv2.IMREAD_GRAYSCALE), (256, 256), interpolation=cv2.INTER_AREA)
            enhanced_b = cv2.resize(cv2.imread(current["enhanced_path"], cv2.IMREAD_GRAYSCALE), (256, 256), interpolation=cv2.INTER_AREA)
            original_diffs.append(float(np.mean(np.abs(original_a.astype(np.float32) - original_b.astype(np.float32)))))
            enhanced_diffs.append(float(np.mean(np.abs(enhanced_a.astype(np.float32) - enhanced_b.astype(np.float32)))))
        original_mean = float(np.mean(original_diffs)) if original_diffs else 0.0
        enhanced_mean = float(np.mean(enhanced_diffs)) if enhanced_diffs else 0.0
        ratio = enhanced_mean / max(original_mean, 1e-8) if original_diffs else 0.0
        flicker_ratios.append(ratio)
        flicker_sequences[sequence_key] = {
            "pair_count": len(original_diffs),
            "original_temporal_difference": original_mean,
            "enhanced_temporal_difference": enhanced_mean,
            "enhanced_to_original_ratio": ratio,
        }

    max_landmark_shift = float(cfg.get("max_landmark_shift_px", 4.0))
    max_embedding_drift = float(cfg.get("max_embedding_drift", 0.20))
    temporal_report = {
        "model": "RealBasicVSR_x4",
        "checkpoint": str(checkpoint_path),
        "sequences": flicker_sequences,
        "mean_flicker_ratio": float(np.mean(flicker_ratios)) if flicker_ratios else 0.0,
        "validation_frame_count": len(valid_rows),
        "redetection_failure_count": len(validation_rows) - len(valid_rows),
        "landmark_shift": {
            "mean": float(np.mean([row["mean_landmark_shift_px"] for row in valid_rows])) if valid_rows else None,
            "max": float(np.max([row["max_landmark_shift_px"] for row in valid_rows])) if valid_rows else None,
            "threshold": max_landmark_shift,
        },
        "mouth_shift_mean_px": float(np.mean([row["mouth_shift_px"] for row in valid_rows])) if valid_rows else None,
        "eye_shift_mean_px": float(np.mean([row["eye_shift_px"] for row in valid_rows])) if valid_rows else None,
        "brow_shift_mean_px": float(np.mean([row["brow_shift_px"] for row in valid_rows])) if valid_rows else None,
        "embedding_drift": {
            "mean": float(np.mean([row["embedding_drift"] for row in valid_rows])) if valid_rows else None,
            "max": float(np.max([row["embedding_drift"] for row in valid_rows])) if valid_rows else None,
            "threshold": max_embedding_drift,
        },
    }
    temporal_path = context.paths.outputs_dir / "temporal_consistency.json"
    write_json(temporal_path, temporal_report)
    landmark_violations = sum(row.get("max_landmark_shift_px", 0.0) > max_landmark_shift for row in valid_rows)
    embedding_violations = sum(row.get("embedding_drift", 0.0) > max_embedding_drift for row in valid_rows)
    enhancement_report = {
        "status": "manual_review_required",
        "temporal_model": "RealBasicVSR",
        "checkpoint": str(checkpoint_path),
        "enhanced_frame_count": len(inference_rows),
        "input_resolution": [256, 256],
        "output_resolution": [1024, 1024],
        "restoration_strength": restoration_strength,
        "originals_overwritten": False,
        "codeformer_configured_as_fallback": str(cfg.get("fallback_face_restorer", "CodeFormer")),
        "codeformer_used": False,
        "codeformer_reason": "Not applied before diagnostic/manual gate.",
        "landmark_threshold_violation_count": landmark_violations,
        "embedding_threshold_violation_count": embedding_violations,
        "sequence_execution": sequence_metrics,
        "validation_rows": validation_rows,
    }
    report_path = context.paths.outputs_dir / "enhancement_report.json"
    write_json(report_path, enhancement_report)
    metrics = {
        "enhanced_frame_count": len(inference_rows),
        "validation_frame_count": len(valid_rows),
        "redetection_failure_count": len(validation_rows) - len(valid_rows),
        "landmark_threshold_violation_count": landmark_violations,
        "embedding_threshold_violation_count": embedding_violations,
        "mean_flicker_ratio": temporal_report["mean_flicker_ratio"],
        "codeformer_used": False,
    }
    return StageExecutionResult(
        metrics=metrics,
        outputs={
            "enhanced_tracklets": str(enhanced_root),
            "comparison_grids": str(comparisons_dir),
            "temporal_consistency": str(temporal_path),
            "enhancement_report": str(report_path),
        },
        previews={"comparison_grids": str(comparisons_dir)},
        model_manifest=_model_manifest(context.spec, context.config),
    )


def _run_canonical_shape_contract(context: StageContext) -> StageExecutionResult:
    import sys

    import cv2
    import numpy as np
    import pandas as pd
    import torch

    cfg = context.config.get("canonical_shape", {})
    if str(cfg.get("baseline", "deca")).lower() != "deca":
        raise ValueError("Stage 08 requires DECA as the baseline estimator")
    input_cfg = context.config.get("input", {})
    video_path = Path(str(input_cfg.get("video_path", "video")))
    video_name = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem).strip("._") or "video"
    outputs_root = Path(str(context.config.get("paths", {}).get("outputs_root", "outputs")))
    stage05_dir = outputs_root / video_name / "stage_05"
    stage06_dir = outputs_root / video_name / "stage_06"
    stage07_dir = outputs_root / video_name / "stage_07"
    quality_path = stage05_dir / "quality_scores.parquet"
    evidence_path = stage06_dir / "original_evidence.parquet"
    enhancement_report_path = stage07_dir / "enhancement_report.json"
    deca_root = Path("external/repos/deca").resolve()
    checkpoint_path = deca_root / "data" / "deca_model.tar"
    if not all(path.exists() for path in (quality_path, evidence_path, enhancement_report_path, checkpoint_path)):
        raise FileNotFoundError("Stage 05-07 artifacts and the DECA checkpoint are required")

    quality = pd.read_parquet(quality_path, engine="fastparquet")
    selected = quality[quality["selected"] == True].sort_values(["identity_group", "frame_index"])  # noqa: E712
    evidence = pd.read_parquet(evidence_path, engine="fastparquet")
    min_confidence = float(cfg.get("min_frame_confidence", 0.35))
    selected = selected.merge(
        evidence[["identity_group", "frame_index", "frame_confidence"]],
        on=["identity_group", "frame_index"],
        how="inner",
    )
    selected = selected[selected["frame_confidence"] >= min_confidence]
    if selected.empty:
        raise RuntimeError("No selected frame meets canonical-shape confidence threshold")
    enhancement_report = json.loads(enhancement_report_path.read_text(encoding="utf-8"))
    enhanced_by_frame = {
        (str(item["identity_group"]), int(item["frame_index"])): item
        for item in enhancement_report.get("validation_rows", [])
        if item.get("validation_ok")
    }

    if str(deca_root) not in sys.path:
        sys.path.insert(0, str(deca_root))
    from decalib.models.encoders import ResnetEncoder
    from decalib.models.FLAME import FLAME
    from decalib.utils.config import cfg as deca_cfg

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    encoder = ResnetEncoder(outsize=236)
    encoder.load_state_dict(checkpoint["E_flame"], strict=True)
    encoder = encoder.cuda().eval()
    flame = FLAME(deca_cfg.model).cuda().eval()
    shape_dim = int(cfg.get("shape_dim", 100))
    person_outputs: dict[str, str] = {}
    all_metrics = []
    for identity_group, group in selected.groupby("identity_group", sort=True):
        person_dir = ensure_dir(context.paths.outputs_dir / str(identity_group))
        previews_dir = ensure_dir(person_dir / "previews")
        inputs = []
        sample_records = []
        base_weights = []
        for row in group.itertuples(index=False):
            branch_paths = [("original", Path(str(row.face_crop_path)), 1.0)]
            enhanced_item = enhanced_by_frame.get((str(identity_group), int(row.frame_index)))
            if enhanced_item:
                drift = float(enhanced_item.get("embedding_drift", 0.0))
                branch_paths.append(("enhanced", Path(enhanced_item["enhanced_path"]), max(0.25, 1.0 - drift * 5.0)))
            for branch, path, branch_reliability in branch_paths:
                image = cv2.imread(str(path))
                if image is None:
                    raise RuntimeError(f"Could not read DECA input: {path}")
                image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                inputs.append(torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.0)
                sample_records.append(
                    {"frame_index": int(row.frame_index), "branch": branch, "path": str(path)}
                )
                base_weights.append(float(row.quality_score) * float(row.frame_confidence) * branch_reliability)
        tensor = torch.stack(inputs).cuda()
        estimates = []
        batch_size = 16
        with torch.inference_mode():
            for start in range(0, len(tensor), batch_size):
                estimates.append(encoder(tensor[start : start + batch_size])[:, :shape_dim].cpu().numpy())
        estimates_array = np.concatenate(estimates, axis=0).astype(np.float32)
        weights = np.asarray(base_weights, dtype=np.float64)
        weights /= max(float(weights.sum()), 1e-12)
        initial = np.average(estimates_array, axis=0, weights=weights)
        distances = np.linalg.norm(estimates_array - initial[None, :], axis=1)
        distance_median = float(np.median(distances))
        mad = float(np.median(np.abs(distances - distance_median)))
        robust_scale = max(1.4826 * mad, 1e-6)
        normalized = np.abs(distances - distance_median) / robust_scale
        huber = np.where(normalized <= 1.5, 1.0, 1.5 / np.maximum(normalized, 1e-8))
        robust_weights = weights * huber
        robust_weights /= max(float(robust_weights.sum()), 1e-12)
        canonical_shape = np.average(estimates_array, axis=0, weights=robust_weights).astype(np.float32)

        shape_path = person_dir / "flame_shape.npy"
        estimates_path = person_dir / "frame_shape_estimates.npy"
        weights_path = person_dir / "aggregation_weights.npy"
        np.save(shape_path, canonical_shape)
        np.save(estimates_path, estimates_array)
        np.save(weights_path, robust_weights.astype(np.float32))
        with torch.inference_mode():
            shape_tensor = torch.from_numpy(canonical_shape[None]).cuda()
            vertices_tensor, _, _ = flame(
                shape_tensor,
                torch.zeros((1, 50), device="cuda"),
                torch.zeros((1, 6), device="cuda"),
            )
        vertices = vertices_tensor[0].cpu().numpy().astype(np.float32)
        faces = flame.faces_tensor.cpu().numpy().astype(np.int32)
        if not np.isfinite(vertices).all() or not np.isfinite(canonical_shape).all():
            raise RuntimeError("DECA/FLAME produced non-finite canonical geometry")

        template_path = deca_root / "data" / "head_template.obj"
        uv_coords: list[tuple[float, float]] = []
        uv_faces: list[list[int]] = []
        for line in template_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("vt "):
                parts = line.split()
                uv_coords.append((float(parts[1]), float(parts[2])))
            elif line.startswith("f "):
                values = line.split()[1:]
                uv_faces.append([int(value.split("/")[1]) - 1 for value in values])
        mesh_path = person_dir / "neutral_mesh.obj"
        with mesh_path.open("w", encoding="utf-8") as handle:
            handle.write("# Canonical neutral FLAME mesh aggregated from DECA multi-frame estimates\n")
            for vertex in vertices:
                handle.write(f"v {vertex[0]:.8f} {vertex[1]:.8f} {vertex[2]:.8f}\n")
            for u, v in uv_coords:
                handle.write(f"vt {u:.8f} {v:.8f}\n")
            for index, face in enumerate(faces):
                if index < len(uv_faces):
                    uv_face = uv_faces[index]
                    handle.write("f " + " ".join(f"{int(vertex)+1}/{int(uv)+1}" for vertex, uv in zip(face, uv_face)) + "\n")
                else:
                    handle.write("f " + " ".join(str(int(vertex) + 1) for vertex in face) + "\n")

        vertex_normals = np.zeros_like(vertices)
        triangle_normals = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
        triangle_norms = np.linalg.norm(triangle_normals, axis=1, keepdims=True)
        triangle_normals /= np.maximum(triangle_norms, 1e-12)
        for corner in range(3):
            np.add.at(vertex_normals, faces[:, corner], triangle_normals)
        vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1, keepdims=True), 1e-12)
        uv_size = 512
        normal_map = np.zeros((uv_size, uv_size, 3), dtype=np.uint8)
        uv_mask = np.zeros((uv_size, uv_size), dtype=np.uint8)
        uv_array = np.asarray(uv_coords, dtype=np.float32)
        for face_index, face in enumerate(faces[: len(uv_faces)]):
            uv_face = np.asarray(uv_faces[face_index], dtype=np.int32)
            if np.any(uv_face >= len(uv_array)):
                continue
            points = uv_array[uv_face].copy()
            points[:, 0] *= uv_size - 1
            points[:, 1] = (1.0 - points[:, 1]) * (uv_size - 1)
            polygon = np.round(points).astype(np.int32)
            color = tuple(int(value) for value in np.clip((triangle_normals[face_index] * 0.5 + 0.5) * 255, 0, 255))
            cv2.fillConvexPoly(normal_map, polygon, color)
            cv2.fillConvexPoly(uv_mask, polygon, 255)
        normal_map_path = person_dir / "normal_map.png"
        cv2.imwrite(str(normal_map_path), cv2.cvtColor(normal_map, cv2.COLOR_RGB2BGR))
        grid_u = np.tile(np.linspace(0, 255, uv_size, dtype=np.uint8), (uv_size, 1))
        grid_v = np.tile(np.linspace(0, 255, uv_size, dtype=np.uint8)[:, None], (1, uv_size))
        uv_map = np.dstack((grid_u, grid_v, np.zeros_like(grid_u)))
        uv_map[uv_mask == 0] = 0
        uv_map_path = person_dir / "uv_map.png"
        cv2.imwrite(str(uv_map_path), cv2.cvtColor(uv_map, cv2.COLOR_RGB2BGR))

        def render_preview(axis_a: int, axis_b: int, target: Path) -> None:
            canvas = np.full((640, 640, 3), 245, dtype=np.uint8)
            points = vertices[:, [axis_a, axis_b]]
            minimum, maximum = points.min(axis=0), points.max(axis=0)
            projected = (points - minimum) / np.maximum(maximum - minimum, 1e-8)
            projected = projected * 520 + 60
            projected[:, 1] = 640 - projected[:, 1]
            depth_axis = ({0, 1, 2} - {axis_a, axis_b}).pop()
            order = np.argsort(vertices[faces].mean(axis=1)[:, depth_axis])
            for face_index in order:
                polygon = np.round(projected[faces[face_index]]).astype(np.int32)
                shade = int(np.clip(175 + 70 * abs(triangle_normals[face_index, depth_axis]), 0, 255))
                cv2.fillConvexPoly(canvas, polygon, (shade, shade, shade))
            cv2.imwrite(str(target), canvas)

        front_preview = previews_dir / "neutral_mesh_front.png"
        side_preview = previews_dir / "neutral_mesh_side.png"
        render_preview(0, 1, front_preview)
        render_preview(2, 1, side_preview)
        extents = vertices.max(axis=0) - vertices.min(axis=0)
        face_areas = 0.5 * np.linalg.norm(
            np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]),
            axis=1,
        )
        outlier_count = int(np.count_nonzero(huber < 1.0))
        collapsed = bool(np.any(extents < 1e-3) or np.median(face_areas) < 1e-10)
        report = {
            "identity_group": str(identity_group),
            "baseline": "DECA multi-frame aggregation",
            "encoder_checkpoint": str(checkpoint_path),
            "parametric_model": "FLAME",
            "pixel3dmm_requested_as_upgrade": str(cfg.get("upgrade", "pixel3dmm")),
            "pixel3dmm_used": False,
            "pixel3dmm_reason": "No Pixel3DMM repository/checkpoint configured.",
            "input_frame_count": int(len(group)),
            "estimate_count": int(len(estimates_array)),
            "original_estimate_count": sum(record["branch"] == "original" for record in sample_records),
            "enhanced_estimate_count": sum(record["branch"] == "enhanced" for record in sample_records),
            "shape_dimension": shape_dim,
            "aggregation": "quality/confidence weighted Huber robust mean",
            "robust_outlier_count": outlier_count,
            "shape_estimate_distance": {
                "median": distance_median,
                "mad": mad,
                "max": float(distances.max()),
            },
            "mesh": {
                "vertex_count": int(len(vertices)),
                "face_count": int(len(faces)),
                "axis_extents": extents.astype(float).tolist(),
                "median_triangle_area": float(np.median(face_areas)),
                "collapsed": collapsed,
                "finite": True,
            },
            "sample_records": sample_records,
        }
        report_path = person_dir / "canonical_shape_report.json"
        write_json(report_path, report)
        person_outputs[str(identity_group)] = str(person_dir)
        all_metrics.append(
            {
                "identity_group": str(identity_group),
                "input_frames": int(len(group)),
                "estimates": int(len(estimates_array)),
                "vertices": int(len(vertices)),
                "faces": int(len(faces)),
                "collapsed": collapsed,
                "outliers": outlier_count,
            }
        )
        del tensor
    del encoder, flame
    torch.cuda.empty_cache()
    metrics = {
        "identity_count": len(all_metrics),
        "input_frame_count": sum(item["input_frames"] for item in all_metrics),
        "shape_estimate_count": sum(item["estimates"] for item in all_metrics),
        "collapsed_mesh_count": sum(item["collapsed"] for item in all_metrics),
        "robust_outlier_count": sum(item["outliers"] for item in all_metrics),
        "backend": "DECA + FLAME",
        "pixel3dmm_used": False,
    }
    return StageExecutionResult(
        metrics=metrics,
        outputs=person_outputs,
        previews={"person_0001": str(context.paths.outputs_dir / "person_0001" / "previews")},
        model_manifest=_model_manifest(context.spec, context.config),
    )


def _run_temporal_fitting_contract(context: StageContext) -> StageExecutionResult:
    import sys

    import cv2
    import numpy as np
    import pandas as pd
    import torch

    cfg = context.config.get("temporal_fitting", {})
    model_requested = str(cfg.get("model", "flowface"))
    fallback = str(cfg.get("fallback", "multi_frame_flame_optimizer"))
    if fallback != "multi_frame_flame_optimizer":
        raise ValueError("Stage 09 requires the multi-frame FLAME optimizer fallback")
    input_cfg = context.config.get("input", {})
    video_path = Path(str(input_cfg.get("video_path", "video")))
    video_name = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem).strip("._") or "video"
    outputs_root = Path(str(context.config.get("paths", {}).get("outputs_root", "outputs")))
    stage01_dir = outputs_root / video_name / "stage_01"
    stage03_dir = outputs_root / video_name / "stage_03"
    stage04_dir = outputs_root / video_name / "stage_04"
    stage05_dir = outputs_root / video_name / "stage_05"
    stage08_dir = outputs_root / video_name / "stage_08"
    quality_path = stage05_dir / "quality_scores.parquet"
    metadata_path = stage04_dir / "crop_metadata.parquet"
    tracks_path = stage03_dir / "tracks.parquet"
    shape_path = stage08_dir / "person_0001" / "flame_shape.npy"
    deca_root = Path("external/repos/deca").resolve()
    checkpoint_path = deca_root / "data" / "deca_model.tar"
    if not all(path.exists() for path in (quality_path, metadata_path, tracks_path, shape_path, checkpoint_path)):
        raise FileNotFoundError("Stage 03/04/05/08 artifacts and DECA checkpoint are required")
    flowface_available = any(Path("external").rglob("*FlowFace*"))
    if model_requested.lower() == "flowface" and flowface_available:
        raise RuntimeError("FlowFace assets were found but no validated adapter is configured; refusing silent fallback")

    quality = pd.read_parquet(quality_path, engine="fastparquet")
    crop_metadata = pd.read_parquet(metadata_path, engine="fastparquet")
    tracks = pd.read_parquet(tracks_path, engine="fastparquet")
    frames = quality.sort_values(["identity_group", "frame_index"]).copy()
    if "face_crop_path" not in frames.columns:
        frames = frames.merge(
            crop_metadata[["identity_group", "frame_index", "face_crop_path"]],
            on=["identity_group", "frame_index"],
            how="inner",
        )
    frames = frames.merge(
        crop_metadata[["identity_group", "frame_index", "face_crop_box_json"]],
        on=["identity_group", "frame_index"],
        how="inner",
    ).merge(
        tracks[["identity_group", "frame_index", "landmarks_json"]],
        on=["identity_group", "frame_index"],
        how="inner",
    )
    if frames.empty:
        raise RuntimeError("No frames available for temporal fitting")
    if str(deca_root) not in sys.path:
        sys.path.insert(0, str(deca_root))
    from decalib.models.encoders import ResnetEncoder
    from decalib.models.FLAME import FLAME
    from decalib.utils.config import cfg as deca_cfg

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    encoder = ResnetEncoder(outsize=236)
    encoder.load_state_dict(checkpoint["E_flame"], strict=True)
    encoder = encoder.cuda().eval()
    flame = FLAME(deca_cfg.model).cuda().eval()
    canonical_shape = np.load(shape_path).astype(np.float32)
    identity_metrics = []
    outputs: dict[str, str] = {}

    def temporal_optimize(observations: np.ndarray, confidence: np.ndarray, smoothness: float) -> np.ndarray:
        count = len(observations)
        weights = np.clip(confidence.astype(np.float64), 0.05, 1.0)
        system = np.diag(weights)
        for index in range(count - 1):
            system[index, index] += smoothness
            system[index + 1, index + 1] += smoothness
            system[index, index + 1] -= smoothness
            system[index + 1, index] -= smoothness
        system += np.eye(count) * 1e-6
        target = weights[:, None] * observations.astype(np.float64)
        return np.linalg.solve(system, target).astype(np.float32)

    for identity_group, group in frames.groupby("identity_group", sort=True):
        group = group.sort_values("frame_index").reset_index(drop=True)
        person_dir = ensure_dir(context.paths.outputs_dir / str(identity_group))
        mesh_sequence_dir = ensure_dir(person_dir / "tracked_mesh_sequence")
        input_tensors = []
        for path_value in group["face_crop_path"]:
            image = cv2.imread(str(path_value))
            if image is None:
                raise RuntimeError(f"Could not decode fitting input: {path_value}")
            image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            input_tensors.append(torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255.0)
        tensor = torch.stack(input_tensors).cuda()
        codes = []
        with torch.inference_mode():
            for start in range(0, len(tensor), 32):
                codes.append(encoder(tensor[start : start + 32]).cpu().numpy())
        codes = np.concatenate(codes, axis=0).astype(np.float32)
        raw_expression = codes[:, 150:200]
        raw_pose = codes[:, 200:206]
        raw_camera_deca = codes[:, 206:209]
        confidence = np.clip(
            0.65 * group["quality_score"].to_numpy(np.float32)
            + 0.20 * group["occlusion_score"].to_numpy(np.float32)
            + 0.15 * group["detection_confidence_score"].to_numpy(np.float32),
            0.0,
            1.0,
        )
        expression = temporal_optimize(raw_expression, confidence, float(cfg.get("expression_smoothness", 1.25)))
        head_pose = temporal_optimize(raw_pose[:, :3], confidence, float(cfg.get("pose_smoothness", 0.75)))
        jaw_pose = temporal_optimize(raw_pose[:, 3:6], confidence, float(cfg.get("jaw_smoothness", 0.35)))
        # Refit weak-perspective camera in the pipeline's 256x256 crop coordinates.
        # DECA's raw camera uses its own detector/crop convention and cannot be reused directly.
        geometry_cameras = []
        observed_landmarks_crop = []
        with torch.inference_mode():
            for start in range(0, len(group), 32):
                end = min(len(group), start + 32)
                batch_count = end - start
                shape_tensor = torch.from_numpy(np.repeat(canonical_shape[None], batch_count, axis=0)).cuda()
                raw_expression_tensor = torch.from_numpy(raw_expression[start:end]).cuda()
                raw_pose_tensor = torch.from_numpy(raw_pose[start:end]).cuda()
                _, landmarks_tensor, _ = flame(shape_tensor, raw_expression_tensor, raw_pose_tensor)
                landmarks_batch = landmarks_tensor.cpu().numpy()
                for local_index, model_landmarks in enumerate(landmarks_batch):
                    index = start + local_index
                    source_landmarks = np.asarray(json.loads(group.iloc[index]["landmarks_json"]), dtype=np.float32)
                    crop_box = np.asarray(json.loads(group.iloc[index]["face_crop_box_json"]), dtype=np.float32)
                    crop_width = max(float(crop_box[2] - crop_box[0]), 1.0)
                    crop_height = max(float(crop_box[3] - crop_box[1]), 1.0)
                    observed = np.column_stack(
                        (
                            (source_landmarks[:, 0] - crop_box[0]) * 256.0 / crop_width,
                            (source_landmarks[:, 1] - crop_box[1]) * 256.0 / crop_height,
                        )
                    ).astype(np.float32)
                    observed_landmarks_crop.append(observed)
                    target = observed / 127.5 - 1.0
                    source_xy = np.column_stack((model_landmarks[:, 0], -model_landmarks[:, 1]))
                    source_center = source_xy.mean(axis=0)
                    target_center = target.mean(axis=0)
                    source_radius = float(np.sqrt(np.mean(np.sum((source_xy - source_center) ** 2, axis=1))))
                    target_radius = float(np.sqrt(np.mean(np.sum((target - target_center) ** 2, axis=1))))
                    scale = target_radius / max(source_radius, 1e-8)
                    translation = target_center - scale * source_center
                    geometry_cameras.append([scale, translation[0], translation[1]])
        raw_camera = np.asarray(geometry_cameras, dtype=np.float32)
        camera = temporal_optimize(raw_camera, confidence, float(cfg.get("camera_smoothness", 1.0)))
        expression_path = person_dir / "expression.npy"
        jaw_path = person_dir / "jaw_pose.npy"
        head_path = person_dir / "head_pose.npy"
        camera_path = person_dir / "camera.npy"
        confidence_path = person_dir / "frame_confidence.npy"
        np.save(expression_path, expression)
        np.save(jaw_path, jaw_pose)
        np.save(head_path, head_pose)
        np.save(camera_path, camera)
        np.save(confidence_path, confidence.astype(np.float32))
        np.save(mesh_sequence_dir / "topology_faces.npy", flame.faces_tensor.cpu().numpy().astype(np.int32))

        video_metadata = json.loads((stage01_dir / "video_metadata.json").read_text(encoding="utf-8"))
        overlay_path = person_dir / "overlay_video.mp4"
        writer = cv2.VideoWriter(
            str(overlay_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            float(video_metadata.get("fps", 25.0)),
            (256, 256),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not create temporal fitting overlay: {overlay_path}")
        projected_landmarks = []
        vertex_extents = []
        with torch.inference_mode():
            for start in range(0, len(group), 32):
                end = min(len(group), start + 32)
                batch_count = end - start
                shape_tensor = torch.from_numpy(np.repeat(canonical_shape[None], batch_count, axis=0)).cuda()
                expression_tensor = torch.from_numpy(expression[start:end]).cuda()
                pose_tensor = torch.from_numpy(np.concatenate((head_pose[start:end], jaw_pose[start:end]), axis=1)).cuda()
                vertices_tensor, landmarks2d_tensor, _ = flame(shape_tensor, expression_tensor, pose_tensor)
                vertices_batch = vertices_tensor.cpu().numpy().astype(np.float32)
                landmarks_batch = landmarks2d_tensor.cpu().numpy().astype(np.float32)
                for local_index in range(batch_count):
                    index = start + local_index
                    frame_id = int(group.iloc[index]["frame_index"])
                    vertices = vertices_batch[local_index]
                    np.save(mesh_sequence_dir / f"frame_{frame_id:06d}_vertices.npy", vertices)
                    vertex_extents.append((vertices.max(axis=0) - vertices.min(axis=0)).astype(float).tolist())
                    landmark = landmarks_batch[local_index]
                    projected = np.empty((len(landmark), 2), dtype=np.float32)
                    projected[:, 0] = (camera[index, 0] * landmark[:, 0] + camera[index, 1] + 1.0) * 127.5
                    projected[:, 1] = (-camera[index, 0] * landmark[:, 1] + camera[index, 2] + 1.0) * 127.5
                    projected_landmarks.append(projected)
                    frame = cv2.imread(str(group.iloc[index]["face_crop_path"]))
                    frame = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
                    color = (0, 255, 0) if confidence[index] >= 0.6 else (0, 165, 255)
                    for x, y in projected:
                        if 0 <= x < 256 and 0 <= y < 256:
                            cv2.circle(frame, (int(round(x)), int(round(y))), 1, color, -1)
                    cv2.putText(
                        frame,
                        f"f{frame_id:06d} conf={confidence[index]:.3f}",
                        (5, 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                    )
                    writer.write(frame)
        writer.release()
        projected_array = np.stack(projected_landmarks).astype(np.float32)
        np.save(person_dir / "projected_landmarks.npy", projected_array)
        raw_expression_velocity = np.linalg.norm(np.diff(raw_expression, axis=0), axis=1)
        expression_velocity = np.linalg.norm(np.diff(expression, axis=0), axis=1)
        raw_pose_velocity = np.linalg.norm(np.diff(raw_pose[:, :3], axis=0), axis=1)
        pose_velocity = np.linalg.norm(np.diff(head_pose, axis=0), axis=1)
        landmark_velocity = np.linalg.norm(np.diff(projected_array, axis=0), axis=2).mean(axis=1)
        chamfer_errors = []
        for predicted, observed in zip(projected_array, observed_landmarks_crop):
            pairwise = np.linalg.norm(predicted[:, None, :] - observed[None, :, :], axis=2)
            chamfer_errors.append(float(0.5 * (pairwise.min(axis=1).mean() + pairwise.min(axis=0).mean())))
        low_confidence_indices = group.loc[confidence < 0.6, "frame_index"].astype(int).tolist()
        report = {
            "identity_group": str(identity_group),
            "requested_model": model_requested,
            "flowface_used": False,
            "flowface_reason": "No FlowFace repository/checkpoint configured.",
            "backend": "DECA initialization + weighted multi-frame FLAME parameter optimizer",
            "canonical_shape_locked": True,
            "frame_count": int(len(group)),
            "frame_indices": group["frame_index"].astype(int).tolist(),
            "low_confidence_policy": str(cfg.get("low_confidence_policy", "downweight")),
            "confidence": {
                "min": float(confidence.min()),
                "mean": float(confidence.mean()),
                "max": float(confidence.max()),
                "low_confidence_threshold": 0.6,
                "low_confidence_frame_indices": low_confidence_indices,
            },
            "temporal_smoothing": {
                "expression_velocity_before": float(raw_expression_velocity.mean()),
                "expression_velocity_after": float(expression_velocity.mean()),
                "head_pose_velocity_before": float(raw_pose_velocity.mean()),
                "head_pose_velocity_after": float(pose_velocity.mean()),
                "projected_landmark_velocity_mean_px": float(landmark_velocity.mean()),
                "projected_landmark_velocity_p95_px": float(np.percentile(landmark_velocity, 95)),
                "landmark_chamfer_error_mean_px": float(np.mean(chamfer_errors)),
                "landmark_chamfer_error_p95_px": float(np.percentile(chamfer_errors, 95)),
            },
            "parameter_shapes": {
                "expression": list(expression.shape),
                "jaw_pose": list(jaw_pose.shape),
                "head_pose": list(head_pose.shape),
                "camera": list(camera.shape),
                "frame_confidence": list(confidence.shape),
            },
            "mesh_sequence": {
                "frame_mesh_count": int(len(group)),
                "vertex_count": 5023,
                "format": "per-frame float32 vertex arrays plus shared topology_faces.npy",
                "all_finite": bool(np.isfinite(np.asarray(vertex_extents)).all()),
            },
        }
        report_path = person_dir / "fitting_report.json"
        write_json(report_path, report)
        outputs[str(identity_group)] = str(person_dir)
        identity_metrics.append(
            {
                "frames": int(len(group)),
                "low_confidence_frames": len(low_confidence_indices),
                "expression_velocity_reduction": float(
                    1.0 - expression_velocity.mean() / max(raw_expression_velocity.mean(), 1e-8)
                ),
                "pose_velocity_reduction": float(1.0 - pose_velocity.mean() / max(raw_pose_velocity.mean(), 1e-8)),
            }
        )
        del tensor
    del encoder, flame
    torch.cuda.empty_cache()
    metrics = {
        "identity_count": len(identity_metrics),
        "fitted_frame_count": sum(item["frames"] for item in identity_metrics),
        "low_confidence_frame_count": sum(item["low_confidence_frames"] for item in identity_metrics),
        "mean_expression_velocity_reduction": float(
            np.mean([item["expression_velocity_reduction"] for item in identity_metrics])
        ),
        "mean_pose_velocity_reduction": float(np.mean([item["pose_velocity_reduction"] for item in identity_metrics])),
        "backend": "multi_frame_flame_optimizer",
        "flowface_used": False,
    }
    return StageExecutionResult(
        metrics=metrics,
        outputs=outputs,
        previews={"person_0001_overlay": str(context.paths.outputs_dir / "person_0001" / "overlay_video.mp4")},
        model_manifest=_model_manifest(context.spec, context.config),
    )


def _run_expression_refinement_contract(context: StageContext) -> StageExecutionResult:
    import cv2
    import numpy as np
    import pandas as pd

    from ..adapters.emoca_runtime import EmocaEncodeOnlyRuntime

    cfg = context.config.get("expression_refinement", {})
    input_cfg = context.config.get("input", {})
    video_path = Path(str(input_cfg.get("video_path", "video")))
    video_name = re.sub(r"[^A-Za-z0-9._-]+", "_", video_path.stem).strip("._") or "video"
    outputs_root = Path(str(context.config.get("paths", {}).get("outputs_root", "outputs")))
    stage04_dir = outputs_root / video_name / "stage_04"
    stage06_dir = outputs_root / video_name / "stage_06"
    stage09_dir = outputs_root / video_name / "stage_09" / "person_0001"
    expression_path = stage09_dir / "expression.npy"
    jaw_path = stage09_dir / "jaw_pose.npy"
    frame_confidence_path = stage09_dir / "frame_confidence.npy"
    fitting_report_path = stage09_dir / "fitting_report.json"
    evidence_path = stage06_dir / "original_evidence.parquet"
    crop_metadata_path = stage04_dir / "crop_metadata.parquet"
    required = (expression_path, jaw_path, frame_confidence_path, fitting_report_path, evidence_path, crop_metadata_path)
    if not all(path.exists() for path in required):
        raise FileNotFoundError("Stage 04/06/09 artifacts are required for Stage 10 expression refinement")

    expression = np.load(expression_path).astype(np.float32)
    jaw_pose = np.load(jaw_path).astype(np.float32)
    frame_confidence = np.load(frame_confidence_path).astype(np.float32)
    fitting_report = json.loads(fitting_report_path.read_text(encoding="utf-8"))
    frame_indices = np.asarray(fitting_report.get("frame_indices", list(range(len(expression)))), dtype=np.int32)
    if len(expression) != len(frame_indices) or len(frame_confidence) != len(expression):
        raise RuntimeError("Stage 09 expression, confidence, and frame index lengths do not match")

    evidence = pd.read_parquet(evidence_path, engine="fastparquet").sort_values("frame_index")
    crop_metadata = pd.read_parquet(crop_metadata_path, engine="fastparquet")
    crop_metadata = crop_metadata[crop_metadata["identity_group"].astype(str) == "person_0001"].sort_values("frame_index")
    crop_lookup = {int(row.frame_index): str(row.face_crop_path) for row in crop_metadata.itertuples(index=False)}
    crop_paths = [crop_lookup[int(frame_id)] for frame_id in frame_indices if int(frame_id) in crop_lookup]
    if len(crop_paths) != len(frame_indices):
        raise RuntimeError("Stage 04 face crops do not cover every Stage 09 fitted frame")
    evidence_frames = evidence["frame_index"].to_numpy(np.float32)

    def interp_feature(column: str) -> np.ndarray:
        if column not in evidence.columns or evidence.empty:
            return np.zeros(len(frame_indices), dtype=np.float32)
        values = evidence[column].fillna(0.0).to_numpy(np.float32)
        return np.interp(frame_indices.astype(np.float32), evidence_frames, values).astype(np.float32)

    runtime = EmocaEncodeOnlyRuntime(
        repo_root=cfg.get("emoca_repo_root", "external/repos/emoca"),
        model_name=str(cfg.get("emoca_model_name", "EMOCA_v2_mp")),
        checkpoint_path=cfg.get("emoca_checkpoint_path"),
        device=str(context.config.get("runtime", {}).get("device", "cuda")),
    )
    emoca = runtime.encode_paths(crop_paths, batch_size=int(cfg.get("batch_size", 32)))
    emoca_expression = emoca["expression"].astype(np.float32)
    emoca_pose = emoca["pose"].astype(np.float32)
    if emoca_expression.shape != expression.shape:
        raise RuntimeError(f"EMOCA expression shape {emoca_expression.shape} does not match Stage 09 {expression.shape}")

    region_motion = {
        "left_eye": interp_feature("left_eye_motion"),
        "right_eye": interp_feature("right_eye_motion"),
        "brows": interp_feature("brow_motion"),
        "mouth": interp_feature("mouth_motion"),
        "jaw": np.linalg.norm(emoca_pose[:, 3:6], axis=1).astype(np.float32),
    }

    def normalize(values: np.ndarray) -> np.ndarray:
        lo = float(np.percentile(values, 10))
        hi = float(np.percentile(values, 90))
        if hi <= lo + 1e-8:
            return np.zeros_like(values, dtype=np.float32)
        return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)

    motion_norm = {name: normalize(values) for name, values in region_motion.items()}
    asymmetry_signal = motion_norm["left_eye"] - motion_norm["right_eye"]
    smooth_radius = int(cfg.get("temporal_smooth_radius", 2))
    smoothed = _moving_average(emoca_expression, radius=smooth_radius)
    low_confidence_blend = float(cfg.get("low_confidence_stage09_blend", 0.25))
    low_confidence = (frame_confidence < 0.6).astype(np.float32)[:, None]
    refined = smoothed * (1.0 - low_confidence * low_confidence_blend) + expression * (low_confidence * low_confidence_blend)
    refined = refined.astype(np.float32)

    region_names = ["eyes", "brows", "mouth_corners", "lips", "jaw", "asymmetry"]
    agreement = np.exp(-np.linalg.norm(emoca_expression - expression, axis=1) / 1.5).astype(np.float32)
    base_confidence = np.clip(0.7 * frame_confidence + 0.3 * agreement, 0.0, 1.0).astype(np.float32)
    region_confidence = np.column_stack(
        [
            base_confidence * (0.85 + 0.15 * 0.5 * (motion_norm["left_eye"] + motion_norm["right_eye"])),
            base_confidence * (0.85 + 0.15 * motion_norm["brows"]),
            base_confidence * (0.85 + 0.15 * motion_norm["mouth"]),
            base_confidence * (0.85 + 0.15 * motion_norm["mouth"]),
            base_confidence * (0.85 + 0.15 * motion_norm["jaw"]),
            base_confidence * (0.85 + 0.15 * np.abs(asymmetry_signal)),
        ]
    ).astype(np.float32)
    expression_confidence = np.clip(region_confidence.mean(axis=1), 0.0, 1.0).astype(np.float32)

    refined_path = context.paths.outputs_dir / "refined_expression.npy"
    expression_confidence_path = context.paths.outputs_dir / "expression_confidence.npy"
    region_confidence_path = context.paths.outputs_dir / "region_confidence.npy"
    np.save(refined_path, refined)
    np.save(expression_confidence_path, expression_confidence)
    np.save(region_confidence_path, region_confidence)
    np.save(context.paths.outputs_dir / "emoca_expression_raw.npy", emoca_expression)
    np.save(context.paths.outputs_dir / "emoca_pose_raw.npy", emoca_pose)

    preview_dir = ensure_dir(context.paths.outputs_dir / "before_after_previews")
    preview_files = _write_expression_refinement_previews(
        preview_dir=preview_dir,
        frame_indices=frame_indices,
        crop_lookup=crop_lookup,
        expression=expression,
        refined=refined,
        confidence=expression_confidence,
    )
    per_dim_delta = np.abs(refined - expression)
    report = {
        "identity_group": "person_0001",
        "requested_baseline": str(cfg.get("baseline", "emoca")),
        "backend": "emoca_encode_only",
        "emoca_runtime_used": True,
        "emoca_model_name": runtime.model_name,
        "emoca_checkpoint": str(runtime.checkpoint_path),
        "emoca_mode": "detail_checkpoint_encoder_only",
        "emoca_note": "Uses the real EMOCA E_flame encoder weights. PyTorch3D rendering is not invoked because Stage 10 only requires FLAME expression refinement.",
        "smirk_used": False,
        "fields_used": False,
        "frame_count": int(len(frame_indices)),
        "frame_indices": frame_indices.astype(int).tolist(),
        "region_names": region_names,
        "refine_regions": list(cfg.get("refine_regions", region_names)),
        "preserve_asymmetry": bool(cfg.get("preserve_asymmetry", True)),
        "confidence": {
            "min": float(expression_confidence.min()),
            "mean": float(expression_confidence.mean()),
            "max": float(expression_confidence.max()),
            "low_confidence_frame_indices": frame_indices[expression_confidence < 0.6].astype(int).tolist(),
        },
        "delta": {
            "mean_abs": float(per_dim_delta.mean()),
            "p95_abs": float(np.percentile(per_dim_delta, 95)),
            "max_abs": float(per_dim_delta.max()),
        },
        "emoca_stage09_agreement": {
            "mean": float(agreement.mean()),
            "min": float(agreement.min()),
            "max": float(agreement.max()),
        },
        "region_confidence_mean": {
            name: float(region_confidence[:, index].mean()) for index, name in enumerate(region_names)
        },
        "manual_gate": "Review happy/sad/neutral preservation in before_after_previews, especially eyes, brows, mouth corners, lips, jaw, and asymmetry.",
    }
    report_path = context.paths.outputs_dir / "expression_report.json"
    write_json(report_path, report)

    metrics = {
        "frame_count": int(len(frame_indices)),
        "mean_expression_confidence": float(expression_confidence.mean()),
        "low_confidence_frame_count": int(np.sum(expression_confidence < 0.6)),
        "mean_abs_refinement_delta": float(per_dim_delta.mean()),
        "max_abs_refinement_delta": float(per_dim_delta.max()),
        "backend": "emoca_encode_only",
        "emoca_runtime_used": True,
        "mean_emoca_stage09_agreement": float(agreement.mean()),
        "smirk_used": False,
        "fields_used": False,
    }
    outputs = {
        "refined_expression": str(refined_path),
        "expression_confidence": str(expression_confidence_path),
        "region_confidence": str(region_confidence_path),
        "before_after_previews": str(preview_dir),
        "expression_report": str(report_path),
        "emoca_expression_raw": str(context.paths.outputs_dir / "emoca_expression_raw.npy"),
        "emoca_pose_raw": str(context.paths.outputs_dir / "emoca_pose_raw.npy"),
    }
    model_manifest = {
        "stage": context.spec.stage,
        "models": [
            {
                "name": "emoca",
                "backend": "emoca_encode_only",
                "device": str(runtime.device),
                "provider": "torch",
                "checkpoint": str(runtime.checkpoint_path),
                "status": "loaded",
                "notes": "Real EMOCA E_flame encoder weights used for FLAME expression and pose codes; renderer not invoked.",
            },
            {
                "name": "smirk_optional",
                "backend": "smirk",
                "device": "",
                "provider": "",
                "checkpoint": "",
                "status": "not_used",
                "notes": "Upgrade path; not used for this run.",
            },
            {
                "name": "fields_optional",
                "backend": "fields",
                "device": "",
                "provider": "",
                "checkpoint": "",
                "status": "not_used",
                "notes": "Upgrade path; not used for this run.",
            },
        ],
        "gpu_required": context.spec.gpu_required,
        "created_at": utc_now(),
    }
    return StageExecutionResult(
        metrics=metrics,
        outputs=outputs,
        previews={f"preview_{index:02d}": str(path) for index, path in enumerate(preview_files)},
        model_manifest=model_manifest,
    )


def _moving_average(values: "np.ndarray", radius: int) -> "np.ndarray":
    import numpy as np

    if radius <= 0 or len(values) <= 1:
        return values.astype(np.float32)
    result = np.empty_like(values, dtype=np.float32)
    for index in range(len(values)):
        start = max(0, index - radius)
        end = min(len(values), index + radius + 1)
        result[index] = values[start:end].mean(axis=0)
    return result


def _write_expression_refinement_previews(
    *,
    preview_dir: Path,
    frame_indices: "np.ndarray",
    crop_lookup: dict[int, str],
    expression: "np.ndarray",
    refined: "np.ndarray",
    confidence: "np.ndarray",
) -> list[Path]:
    import cv2
    import numpy as np

    if len(frame_indices) == 0:
        return []
    sample_positions = np.linspace(0, len(frame_indices) - 1, min(6, len(frame_indices))).round().astype(int)
    preview_files: list[Path] = []
    for position in sample_positions:
        frame_id = int(frame_indices[position])
        image = cv2.imread(crop_lookup.get(frame_id, ""))
        if image is None:
            image = np.full((256, 256, 3), 245, dtype=np.uint8)
        image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        panel = np.full((256, 256, 3), 255, dtype=np.uint8)
        delta = (refined[position] - expression[position]).astype(np.float32)
        before = expression[position].astype(np.float32)
        after = refined[position].astype(np.float32)
        _draw_series(panel, before[:24], origin=(10, 70), color=(180, 180, 180), label="before")
        _draw_series(panel, after[:24], origin=(10, 150), color=(50, 130, 255), label="after")
        _draw_series(panel, delta[:24], origin=(10, 230), color=(40, 180, 80), label="delta")
        cv2.putText(panel, f"frame={frame_id} conf={confidence[position]:.3f}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)
        combined = np.concatenate([image, panel], axis=1)
        out_path = preview_dir / f"frame_{frame_id:06d}_before_after.jpg"
        cv2.imwrite(str(out_path), combined, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        preview_files.append(out_path)
    return preview_files


def _draw_series(image: "np.ndarray", values: "np.ndarray", *, origin: tuple[int, int], color: tuple[int, int, int], label: str) -> None:
    import cv2
    import numpy as np

    x0, y0 = origin
    cv2.putText(image, label, (x0, y0 - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
    scale = 26.0 / max(float(np.max(np.abs(values))), 1e-6)
    previous = None
    for index, value in enumerate(values):
        x = x0 + index * 9
        y = int(round(y0 - float(value) * scale))
        cv2.circle(image, (x, y), 2, color, -1)
        if previous is not None:
            cv2.line(image, previous, (x, y), color, 1)
        previous = (x, y)
    cv2.line(image, (x0, y0), (x0 + max(len(values) - 1, 1) * 9, y0), (220, 220, 220), 1)


def _run_generic_contract(context: StageContext) -> StageExecutionResult:
    outputs: Dict[str, str] = {}
    for rel_path in context.spec.outputs:
        materialized = _materialize_contract_output(context.paths.outputs_dir, rel_path, context.spec)
        outputs[rel_path] = str(materialized)
    contract_manifest = context.paths.outputs_dir / "stage_output_contract.json"
    write_json(
        contract_manifest,
        {
            "stage": context.spec.stage,
            "title": context.spec.title,
            "declared_outputs": list(context.spec.outputs),
            "adapter_mode": context.config.get("stage", {}).get("execution_mode", "contract_only"),
            "created_at": utc_now(),
        },
    )
    preview = context.paths.previews_dir / "review_notes.txt"
    preview.write_text(context.spec.manual_gate + "\n", encoding="utf-8")
    outputs["stage_output_contract"] = str(contract_manifest)
    metrics = {
        "declared_input_count": len(context.spec.inputs),
        "declared_output_count": len(context.spec.outputs),
        "dependency_count": len(context.spec.dependencies),
        "manual_gate_required": True,
        "gpu_required": context.spec.gpu_required,
        "contract_only": context.config.get("stage", {}).get("execution_mode", "contract_only") == "contract_only",
    }
    return StageExecutionResult(
        metrics=metrics,
        outputs=outputs,
        previews={"review_notes": str(preview)},
        model_manifest=_model_manifest(context.spec, context.config),
    )


def _materialize_contract_output(root: Path, rel_path: str, spec: StageSpec) -> Path:
    target = root / rel_path
    if rel_path.endswith("/") or not target.suffix:
        ensure_dir(target)
        (target / "README.txt").write_text(f"Contract output directory for {spec.stage}: {rel_path}\n", encoding="utf-8")
        return target

    ensure_dir(target.parent)
    suffix = target.suffix.lower()
    if suffix == ".json":
        write_json(target, {"stage": spec.stage, "artifact": rel_path, "contract_only": True})
    elif suffix == ".csv":
        with target.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["stage", "artifact", "contract_only"])
            writer.writerow([spec.stage, rel_path, "true"])
    elif suffix == ".npy":
        try:
            import numpy as np

            np.save(target, np.zeros((1,), dtype=np.float32))
        except Exception:
            target.write_text("npy placeholder: numpy unavailable\n", encoding="utf-8")
    elif suffix == ".obj":
        target.write_text("o neutral_contract\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    elif suffix in {".html", ".parquet", ".mp4", ".png", ".jpg", ".jpeg"}:
        target.write_text(f"Contract placeholder for {spec.stage}: {rel_path}\n", encoding="utf-8")
    else:
        target.write_text(f"Contract placeholder for {spec.stage}: {rel_path}\n", encoding="utf-8")
    return target


def _write_rows_contract(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    try:
        import pandas as pd

        pd.DataFrame(rows, columns=columns).to_parquet(path, engine="fastparquet", index=False)
    except ImportError as exc:
        raise RuntimeError("Writing a real Parquet contract requires pandas and fastparquet") from exc


def _file_checksum(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_kind(item: str) -> str:
    if item.endswith("/"):
        return "directory"
    if ".outputs/" in item:
        return "dependency_artifact"
    if item.startswith("configs/") or item.endswith(".yaml"):
        return "config"
    if item.startswith("input."):
        return "config_reference"
    suffix = Path(item).suffix.lower()
    if suffix:
        return suffix.lstrip(".")
    return "directory_or_reference"


def _model_manifest(spec: StageSpec, config: Dict[str, Any]) -> Dict[str, Any]:
    adapters = []
    model_cfg = config.get("models", {})
    for model_name in spec.models:
        cfg = model_cfg.get(model_name, {}) if isinstance(model_cfg, dict) else {}
        if not cfg:
            cfg = {"model": model_name, "runtime": config.get("runtime", {})}
        adapters.append(ContractOnlyAdapter(model_name, cfg).manifest())
    return {
        "stage": spec.stage,
        "models": adapters,
        "gpu_required": spec.gpu_required,
        "created_at": utc_now(),
    }


def _configured_model_weights(config: Dict[str, Any]) -> list[dict[str, Any]]:
    weights_cfg = config.get("model_weights", [])
    if not isinstance(weights_cfg, list):
        return []
    report = []
    for item in weights_cfg:
        if not isinstance(item, dict):
            continue
        path = Path(str(item.get("path", "")))
        report.append(
            {
                "name": item.get("name", path.name),
                "path": str(path),
                "required": bool(item.get("required", True)),
                "exists": path.exists(),
            }
        )
    return report


def _configured_external_repos(config: Dict[str, Any]) -> list[dict[str, Any]]:
    repos_cfg = config.get("external_repos", {})
    if not isinstance(repos_cfg, dict):
        return []
    manifest_path = Path(str(repos_cfg.get("manifest_path", "external/model_repos_manifest.json")))
    required = repos_cfg.get("required", [])
    if not isinstance(required, list):
        required = []
    manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            manifest = {"error": str(exc)}
    by_key = {
        item.get("key"): item
        for item in manifest.get("repos", [])
        if isinstance(item, dict) and item.get("key")
    }
    report = []
    for key in required:
        item = by_key.get(str(key), {})
        repo_path = Path(str(item.get("path", Path("external/repos") / str(key))))
        report.append(
            {
                "key": str(key),
                "required": True,
                "manifested": bool(item),
                "path": str(repo_path),
                "exists": repo_path.exists(),
                "ok": bool(item.get("ok", False)) if item else False,
                "commit": item.get("commit", "") if item else "",
                "weights_note": item.get("weights_note", "") if item else "",
            }
        )
    return report


def _torch_report() -> Dict[str, Any]:
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        report: Dict[str, Any] = {
            "imported": True,
            "version": getattr(torch, "__version__", ""),
            "cuda_version": getattr(torch.version, "cuda", None),
            "cuda_available": cuda_available,
            "gpu_count": int(torch.cuda.device_count()) if cuda_available else 0,
        }
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            report.update({"gpu_name": props.name, "total_vram_gb": round(props.total_memory / (1024**3), 3)})
        return report
    except Exception as exc:
        return {"imported": False, "cuda_available": False, "error": str(exc)}


def _onnxruntime_report() -> Dict[str, Any]:
    try:
        import onnxruntime as ort

        return {"imported": True, "available_providers": list(ort.get_available_providers())}
    except Exception as exc:
        return {"imported": False, "available_providers": [], "error": str(exc)}


def _stable_hash(value: Any) -> str:
    payload = json.dumps(to_jsonable(value), sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
