from __future__ import annotations

from dataclasses import dataclass

from .errors import ContractCompatibilityError


@dataclass(frozen=True, order=True)
class Version:
    major: int
    minor: int
    patch: int

    @classmethod
    def parse(cls, value: str) -> "Version":
        parts = value.split(".")
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            raise ContractCompatibilityError(f"Invalid semantic version: {value}")
        return cls(*(int(part) for part in parts))


def check_version_range(produced_version: str, accepted_range: str) -> None:
    produced = Version.parse(produced_version)
    for clause in accepted_range.split(","):
        clause = clause.strip()
        if not clause:
            continue
        if clause.startswith(">="):
            if produced < Version.parse(clause[2:]):
                raise ContractCompatibilityError("CONTRACT_SCHEMA_VERSION_UNSUPPORTED")
        elif clause.startswith("<"):
            if produced >= Version.parse(clause[1:]):
                raise ContractCompatibilityError("CONTRACT_SCHEMA_VERSION_UNSUPPORTED")
        elif clause.startswith("=="):
            if produced != Version.parse(clause[2:]):
                raise ContractCompatibilityError("CONTRACT_SCHEMA_VERSION_UNSUPPORTED")
        else:
            raise ContractCompatibilityError(f"Unsupported version range clause: {clause}")


def major_compatible(produced_version: str, accepted_range: str) -> bool:
    try:
        check_version_range(produced_version, accepted_range)
        return True
    except ContractCompatibilityError:
        return False

