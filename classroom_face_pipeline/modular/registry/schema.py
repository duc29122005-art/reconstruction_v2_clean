from __future__ import annotations

SCHEMA_VERSION = 2


def migration_resource(version: int) -> str:
    names = {
        1: "0001_initial.sql",
        2: "0002_leases_and_workspaces.sql",
    }
    try:
        return f"migrations/{names[version]}"
    except KeyError as exc:
        raise ValueError(f"Unknown registry schema migration: {version}") from exc
