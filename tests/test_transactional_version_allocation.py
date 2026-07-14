from concurrent.futures import ThreadPoolExecutor

from classroom_face_pipeline.modular.registry import SqliteControlPlaneRegistry

from registry_test_helpers import make_run, make_stage_01, prepared_registry


def test_first_stage_version_is_one(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    attempt = registry.allocate_stage_attempt(
        run_id=run.run_id,
        stage_id=definition.stage_id,
        definition_version=definition.definition_version,
        definition_hash=definition.definition_hash,
    )
    assert attempt.version == 1


def test_versions_increase_monotonically(tmp_path) -> None:
    registry, run, definition = prepared_registry(tmp_path)
    versions = [
        registry.allocate_stage_attempt(
            run_id=run.run_id,
            stage_id=definition.stage_id,
            definition_version=definition.definition_version,
            definition_hash=definition.definition_hash,
        ).version
        for _ in range(4)
    ]
    assert versions == [1, 2, 3, 4]


def test_versions_are_scoped_by_run_and_stage(tmp_path) -> None:
    registry = SqliteControlPlaneRegistry(tmp_path / "registry.sqlite3")
    definition = make_stage_01()
    registry.register_stage_definition(definition, definition.definition_hash)
    for run_id in ("run_a", "run_b"):
        registry.create_run(make_run(run_id))
    first = registry.allocate_stage_attempt(
        run_id="run_a", stage_id=definition.stage_id,
        definition_version=definition.definition_version,
        definition_hash=definition.definition_hash,
    )
    second = registry.allocate_stage_attempt(
        run_id="run_b", stage_id=definition.stage_id,
        definition_version=definition.definition_version,
        definition_hash=definition.definition_hash,
    )
    assert first.version == second.version == 1


def test_concurrent_version_allocation_produces_unique_versions(tmp_path) -> None:
    database = tmp_path / "registry.sqlite3"
    registry = SqliteControlPlaneRegistry(database)
    run = make_run()
    definition = make_stage_01()
    registry.create_run(run)
    registry.register_stage_definition(definition, definition.definition_hash)

    def allocate(_: int) -> int:
        independent = SqliteControlPlaneRegistry(database)
        return independent.allocate_stage_attempt(
            run_id=run.run_id,
            stage_id=definition.stage_id,
            definition_version=definition.definition_version,
            definition_hash=definition.definition_hash,
        ).version

    with ThreadPoolExecutor(max_workers=8) as pool:
        versions = list(pool.map(allocate, range(20)))
    assert sorted(versions) == list(range(1, 21))

