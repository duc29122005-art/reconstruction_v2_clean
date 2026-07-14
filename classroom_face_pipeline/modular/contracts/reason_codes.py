from __future__ import annotations

from dataclasses import dataclass

from .errors import ReasonCodeError


@dataclass(frozen=True)
class ReasonCodeRecord:
    catalog_version: str
    code: str
    namespace: str
    scope: str
    severity: str
    retryable: bool
    summary: str

    def __post_init__(self) -> None:
        if not self.code.startswith(f"{self.namespace}_"):
            raise ValueError("Reason code must begin with namespace")
        if self.namespace not in REASON_NAMESPACES:
            raise ValueError(f"Unknown reason namespace: {self.namespace}")
        if self.severity not in {"info", "warning", "error", "critical"}:
            raise ValueError(f"Unknown severity: {self.severity}")


REASON_NAMESPACES = frozenset(
    {
        "DEPENDENCY",
        "CONTRACT",
        "CUDA",
        "MODEL",
        "QUALITY",
        "LINEAGE",
        "GOVERNANCE",
        "SYSTEM",
    }
)


class ReasonCodeCatalog:
    def __init__(self, records: tuple[ReasonCodeRecord, ...]) -> None:
        self._records = {record.code: record for record in records}

    def lookup(self, code: str) -> ReasonCodeRecord:
        try:
            return self._records[code]
        except KeyError as exc:
            raise ReasonCodeError(f"Unknown reason code: {code}") from exc

    def validate(self, code: str) -> None:
        self.lookup(code)

    @classmethod
    def default(cls) -> "ReasonCodeCatalog":
        records = [
            ReasonCodeRecord(
                "1.0.0",
                "CONTRACT_FORBIDDEN_ARTIFACT_ROLE",
                "CONTRACT",
                "identity",
                "error",
                False,
                "Stage produced a semantic role outside its ownership.",
            ),
            ReasonCodeRecord(
                "1.0.0",
                "CONTRACT_SCHEMA_NOT_REGISTERED",
                "CONTRACT",
                "stage",
                "error",
                False,
                "Schema is not registered.",
            ),
            ReasonCodeRecord(
                "1.0.0",
                "LINEAGE_CONTENT_HASH_MISMATCH",
                "LINEAGE",
                "package",
                "critical",
                False,
                "Package content hash does not match recorded lineage.",
            ),
            ReasonCodeRecord(
                "1.0.0",
                "SYSTEM_FINALIZED_UNREGISTERED",
                "SYSTEM",
                "package",
                "warning",
                True,
                "Package finalized successfully but registry write did not complete.",
            ),
        ]
        return cls(tuple(records))

