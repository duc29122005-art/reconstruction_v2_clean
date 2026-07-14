"""Modular stage runtime for the classroom 3D face emotion pipeline."""

from .registry import STAGE_SPECS, STAGE_NAMES, get_stage_spec
from .runtime import (
    ControlPlaneApplicationService,
    ExecutionProfile,
    FixtureWorkerForbiddenError,
    ModularStageRunner,
)
from .foundation import (
    DependencySpec,
    ExecutionMode,
    ExecutionStatus,
    GateStatus,
    GpuPolicy,
    PackageRef,
    PipelineMode,
    RunDefinition,
    StageDefinition,
    VideoInputRef,
)

__all__ = [
    "DependencySpec",
    "ControlPlaneApplicationService",
    "ExecutionMode",
    "ExecutionProfile",
    "ExecutionStatus",
    "FixtureWorkerForbiddenError",
    "GateStatus",
    "GpuPolicy",
    "ModularStageRunner",
    "PackageRef",
    "PipelineMode",
    "RunDefinition",
    "STAGE_NAMES",
    "STAGE_SPECS",
    "StageDefinition",
    "VideoInputRef",
    "get_stage_spec",
]
