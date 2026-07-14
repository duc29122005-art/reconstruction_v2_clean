from __future__ import annotations

import uuid

from .base import ReconciliationFinding


def finding(
    *,
    run_id: str | None,
    stage_id: str | None,
    version: int | None,
    path: str,
    finding_type: str,
    severity: str,
    reason_code: str,
    recommended_action: str,
) -> ReconciliationFinding:
    stable = "|".join(
        [
            run_id or "",
            stage_id or "",
            "" if version is None else str(version),
            path,
            finding_type,
            reason_code,
        ]
    )
    return ReconciliationFinding(
        finding_id=f"recon_{uuid.uuid5(uuid.NAMESPACE_URL, stable).hex}",
        run_id=run_id,
        stage_id=stage_id,
        version=version,
        path=path,
        finding_type=finding_type,
        severity=severity,
        reason_code=reason_code,
        recommended_action=recommended_action,
    )

