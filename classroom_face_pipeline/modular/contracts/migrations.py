from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .compatibility import check_version_range
from .errors import ContractMigrationError


@dataclass(frozen=True)
class ContractMigration:
    schema_name: str
    source_range: str
    target_version: str
    implementation_hash: str
    lossless: bool


class ContractMigrationRegistry:
    def __init__(self) -> None:
        self._migrations: dict[ContractMigration, Callable[[Any], Any]] = {}

    def register(self, migration: ContractMigration, implementation: Callable[[Any], Any]) -> None:
        self._migrations[migration] = implementation

    def migrate(
        self,
        *,
        schema_name: str,
        source_version: str,
        target_version: str,
        payload: Any,
        allow_lossy: bool = False,
    ) -> Any:
        for migration, implementation in self._migrations.items():
            if migration.schema_name != schema_name or migration.target_version != target_version:
                continue
            try:
                check_version_range(source_version, migration.source_range)
            except Exception:
                continue
            if not migration.lossless and not allow_lossy:
                raise ContractMigrationError("CONTRACT_LOSSY_MIGRATION_NOT_AUTHORIZED")
            return implementation(payload)
        raise ContractMigrationError("CONTRACT_MIGRATION_NOT_AVAILABLE")

