from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LeaseRef:
    workspace_id: str
    lease_id: str
    owner_id: str
    fencing_token: int
    issued_at_utc: str
    expires_at_utc: str


class LeaseError(RuntimeError):
    pass


class LeaseConflictError(LeaseError):
    pass


class LeaseExpiredError(LeaseError):
    pass


class StaleFencingTokenError(LeaseError):
    pass


class WorkspaceNotFoundError(LeaseError):
    pass


class LeaseStore(Protocol):
    def acquire(self, *, workspace_id: str, owner_id: str, ttl_seconds: int) -> LeaseRef: ...

    def heartbeat(self, *, lease: LeaseRef, ttl_seconds: int) -> LeaseRef: ...

    def release(self, *, lease: LeaseRef) -> None: ...

    def validate_fencing_token(self, *, workspace_id: str, fencing_token: int) -> None: ...

