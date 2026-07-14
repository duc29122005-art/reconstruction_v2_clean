import pytest

from classroom_face_pipeline.modular.contracts import (
    ContractMigration,
    ContractMigrationRegistry,
    ContractSchemaError,
    SchemaRegistry,
)
from classroom_face_pipeline.modular.contracts.errors import ContractCompatibilityError


def test_stage_01_to_17_schema_skeletons_are_registered() -> None:
    registry = SchemaRegistry.with_stage_skeletons()

    registry.validate(
        "neutral_rig_package",
        "1.0.0",
        {"schema_name": "neutral_rig_package", "schema_version": "1.0.0"},
    )


def test_schema_version_range_is_checked() -> None:
    registry = SchemaRegistry.with_stage_skeletons()

    registry.check_compatibility("neutral_rig_package", "1.0.0", ">=1.0.0,<2.0.0")
    with pytest.raises(ContractCompatibilityError):
        registry.check_compatibility("neutral_rig_package", "1.0.0", ">=2.0.0,<3.0.0")


def test_unregistered_schema_is_rejected() -> None:
    registry = SchemaRegistry()

    with pytest.raises(ContractSchemaError, match="NOT_REGISTERED"):
        registry.validate("missing", "1.0.0", {})


def test_lossy_migration_is_not_implicit() -> None:
    migrations = ContractMigrationRegistry()
    migration = ContractMigration(
        schema_name="neutral_rig_package",
        source_range=">=1.0.0,<1.2.0",
        target_version="1.2.0",
        implementation_hash="sha256:" + "1" * 64,
        lossless=False,
    )
    migrations.register(migration, lambda payload: dict(payload, migrated=True))

    with pytest.raises(Exception, match="LOSSY"):
        migrations.migrate(
            schema_name="neutral_rig_package",
            source_version="1.1.0",
            target_version="1.2.0",
            payload={},
        )

