from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Tuple


@dataclass(frozen=True)
class StageSpec:
    stage: str
    title: str
    dependencies: Tuple[str, ...]
    inputs: Tuple[str, ...]
    outputs: Tuple[str, ...]
    models: Tuple[str, ...] = ()
    manual_gate: str = ""
    gpu_required: bool = False
    optional: bool = False

    @property
    def stage_id(self) -> str:
        return self.stage.split("_", 1)[0]

    @property
    def slug(self) -> str:
        return self.stage.split("_", 1)[1]

    @property
    def directory_name(self) -> str:
        return self.stage


@dataclass
class StagePaths:
    run_dir: Path
    stage_dir: Path
    outputs_dir: Path
    previews_dir: Path
    logs_dir: Path


@dataclass
class StageContext:
    run_id: str
    version: str
    spec: StageSpec
    config: Dict[str, Any]
    global_config: Dict[str, Any]
    paths: StagePaths
    dependency_versions: Dict[str, str] = field(default_factory=dict)
    force_unapproved_input: bool = False


@dataclass
class StageExecutionResult:
    metrics: Dict[str, Any]
    outputs: Dict[str, str]
    previews: Dict[str, str] = field(default_factory=dict)
    model_manifest: Dict[str, Any] = field(default_factory=dict)
