from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from classroom_face_pipeline.modular.foundation import canonical_relative_path
from classroom_face_pipeline.modular.workspace.paths import secure_resolve


_VERSION_RE = re.compile(r"^v(?P<version>[0-9]{3})(?P<inprogress>[.]inprogress)?$")


@dataclass(frozen=True)
class PackageStorePath:
    run_id: str
    stage_id: str
    version: int
    relative_path: str
    path: Path
    is_inprogress: bool


class PackageStoreScanner:
    def __init__(self, package_store: str | Path) -> None:
        self.package_store = Path(package_store).resolve(strict=False)

    def scan(self, *, run_id: str | None = None) -> tuple[PackageStorePath, ...]:
        if not self.package_store.exists():
            return ()
        roots = [self.package_store / run_id] if run_id else sorted(self.package_store.iterdir())
        results: list[PackageStorePath] = []
        for run_root in roots:
            if not run_root.is_dir():
                continue
            for stage_root in sorted(run_root.iterdir()):
                if not stage_root.is_dir():
                    continue
                for version_root in sorted(stage_root.iterdir()):
                    if not version_root.is_dir():
                        continue
                    match = _VERSION_RE.match(version_root.name)
                    if match is None:
                        continue
                    relative = canonical_relative_path(
                        version_root.relative_to(self.package_store).as_posix()
                    )
                    secure_resolve(self.package_store, relative, allow_missing=False)
                    results.append(
                        PackageStorePath(
                            run_id=run_root.name,
                            stage_id=stage_root.name,
                            version=int(match.group("version")),
                            relative_path=relative,
                            path=version_root,
                            is_inprogress=match.group("inprogress") is not None,
                        )
                    )
        return tuple(results)

