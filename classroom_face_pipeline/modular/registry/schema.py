from __future__ import annotations

SCHEMA_VERSION = 1


def migration_resource(version: int) -> str:
    return f"migrations/{version:04d}_initial.sql"

