from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReconciliationPolicy:
    register_finalized_unregistered: bool = True
    mark_expired_leases_stale: bool = True
    release_terminal_attempt_leases: bool = True
    quarantine_orphans: bool = False
    delete_orphans: bool = False
    verify_all_archive_hashes: bool = True

