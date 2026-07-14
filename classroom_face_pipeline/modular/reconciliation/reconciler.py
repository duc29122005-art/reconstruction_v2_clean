from __future__ import annotations

import json
from pathlib import Path

from classroom_face_pipeline.modular.foundation import ExecutionStatus, PackageRef, canonical_relative_path
from classroom_face_pipeline.modular.leases import SqliteLeaseStore
from classroom_face_pipeline.modular.packages import calculate_archive_hash
from classroom_face_pipeline.modular.registry import (
    ConcurrentStateTransitionError,
    PackageAlreadyRegisteredError,
    PackageNotFoundError,
    SqliteControlPlaneRegistry,
    StageAttemptRef,
    StageAttemptNotFoundError,
)

from .base import ReconciliationFinding, ReconciliationResult
from .policies import ReconciliationPolicy
from .reports import finding
from .scanner import PackageStorePath, PackageStoreScanner


class LocalReconciliationService:
    def __init__(
        self,
        *,
        package_store: str | Path,
        registry: SqliteControlPlaneRegistry,
        lease_store: SqliteLeaseStore,
    ) -> None:
        self.package_store = Path(package_store).resolve(strict=False)
        self.registry = registry
        self.lease_store = lease_store
        self.scanner = PackageStoreScanner(self.package_store)

    def scan(self, *, run_id: str | None = None) -> ReconciliationResult:
        findings: list[ReconciliationFinding] = []
        store_paths = self.scanner.scan(run_id=run_id)
        by_key: dict[tuple[str, str, int, bool], list[PackageStorePath]] = {}
        for store_path in store_paths:
            by_key.setdefault(
                (store_path.run_id, store_path.stage_id, store_path.version, store_path.is_inprogress),
                [],
            ).append(store_path)
        for (path_run, stage_id, version, is_inprogress), candidates in by_key.items():
            if len(candidates) > 1:
                findings.append(
                    finding(
                        run_id=path_run,
                        stage_id=stage_id,
                        version=version,
                        path=candidates[0].relative_path,
                        finding_type="storage_conflict",
                        severity="error",
                        reason_code="SYSTEM_DUPLICATE_PACKAGE_PATH",
                        recommended_action="manual_review",
                    )
                )
            for store_path in candidates:
                findings.extend(self._scan_store_path(store_path))
        findings.extend(self._scan_registered_packages(run_id=run_id, store_paths=store_paths))
        findings.extend(self._scan_workspaces(run_id=run_id, store_paths=store_paths))
        return ReconciliationResult(findings=tuple(_dedupe_findings(findings)))

    def reconcile(
        self, *, run_id: str | None = None, policy: ReconciliationPolicy
    ) -> ReconciliationResult:
        actions: list[str] = []
        skipped: list[str] = []
        recovered: list[PackageRef] = []
        if policy.mark_expired_leases_stale:
            for workspace_id in self.lease_store.mark_expired_active_leases_stale():
                actions.append(f"mark_stale:{workspace_id}")
        if policy.release_terminal_attempt_leases:
            for workspace_id in self.lease_store.release_terminal_attempt_leases():
                actions.append(f"release_terminal_lease:{workspace_id}")

        initial = self.scan(run_id=run_id)
        for item in initial.findings:
            if (
                item.finding_type == "finalized_unregistered"
                and policy.register_finalized_unregistered
            ):
                package_ref = self._recover_finalized_unregistered(item)
                if package_ref is None:
                    skipped.append(f"package_already_registered:{item.path}")
                else:
                    recovered.append(package_ref)
                    actions.append(f"register_package:{package_ref.package_path}")
            elif item.finding_type == "orphan_workspace":
                skipped.append(f"orphan_workspace:{item.path}")

        final = self.scan(run_id=run_id)
        return ReconciliationResult(
            findings=final.findings,
            recovered_package_refs=tuple(recovered),
            actions_applied=tuple(actions),
            actions_skipped=tuple(skipped),
        )

    def _scan_store_path(self, store_path: PackageStorePath) -> tuple[ReconciliationFinding, ...]:
        if store_path.is_inprogress:
            return self._scan_inprogress(store_path)
        marker = store_path.path / "SUCCESS"
        if not marker.is_file():
            return (
                finding(
                    run_id=store_path.run_id,
                    stage_id=store_path.stage_id,
                    version=store_path.version,
                    path=store_path.relative_path,
                    finding_type="incomplete_final_package",
                    severity="error",
                    reason_code="SYSTEM_INCOMPLETE_FINAL_PACKAGE",
                    recommended_action="block_consumption",
                ),
            )
        errors = self._validate_final_package(store_path)
        if errors:
            return tuple(errors)
        try:
            self.registry.get_package(
                run_id=store_path.run_id,
                stage_id=store_path.stage_id,
                version=store_path.version,
            )
            return ()
        except PackageNotFoundError:
            return (
                finding(
                    run_id=store_path.run_id,
                    stage_id=store_path.stage_id,
                    version=store_path.version,
                    path=store_path.relative_path,
                    finding_type="finalized_unregistered",
                    severity="warning",
                    reason_code="SYSTEM_FINALIZED_UNREGISTERED",
                    recommended_action="register_package_ref",
                ),
            )

    def _scan_inprogress(self, store_path: PackageStorePath) -> tuple[ReconciliationFinding, ...]:
        try:
            attempt = self.registry.get_stage_attempt_record(
                run_id=store_path.run_id,
                stage_id=store_path.stage_id,
                version=store_path.version,
            )
        except StageAttemptNotFoundError:
            return (
                finding(
                    run_id=store_path.run_id,
                    stage_id=store_path.stage_id,
                    version=store_path.version,
                    path=store_path.relative_path,
                    finding_type="orphan_workspace",
                    severity="warning",
                    reason_code="SYSTEM_ORPHAN_WORKSPACE",
                    recommended_action="report_only",
                ),
            )
        workspace = _workspace_for_attempt(
            self.lease_store.list_workspaces(run_id=store_path.run_id),
            str(attempt["attempt_id"]),
        )
        if workspace is None:
            return (
                finding(
                    run_id=store_path.run_id,
                    stage_id=store_path.stage_id,
                    version=store_path.version,
                    path=store_path.relative_path,
                    finding_type="orphan_workspace",
                    severity="warning",
                    reason_code="SYSTEM_ORPHAN_WORKSPACE",
                    recommended_action="report_only",
                ),
            )
        lease = self.lease_store.get_lease_record(str(workspace["workspace_id"]))
        if self.lease_store.is_active(str(workspace["workspace_id"])):
            return ()
        if lease is not None and lease.get("lease_status") == "active":
            return (
                finding(
                    run_id=store_path.run_id,
                    stage_id=store_path.stage_id,
                    version=store_path.version,
                    path=store_path.relative_path,
                    finding_type="stale_workspace",
                    severity="warning",
                    reason_code="SYSTEM_STALE_WORKSPACE",
                    recommended_action="mark_stale_or_resume",
                ),
            )
        status = str(attempt["execution_status"])
        if status in {"succeeded", "failed", "skipped"}:
            return (
                finding(
                    run_id=store_path.run_id,
                    stage_id=store_path.stage_id,
                    version=store_path.version,
                    path=store_path.relative_path,
                    finding_type="terminal_attempt_workspace_leftover",
                    severity="warning",
                    reason_code="SYSTEM_WORKSPACE_ABANDONED",
                    recommended_action="manual_cleanup",
                ),
            )
        return ()

    def _scan_registered_packages(
        self, *, run_id: str | None, store_paths: tuple[PackageStorePath, ...]
    ) -> tuple[ReconciliationFinding, ...]:
        findings: list[ReconciliationFinding] = []
        visible = {path.relative_path for path in store_paths if not path.is_inprogress}
        for package_ref in self.registry.list_package_refs(run_id=run_id):
            if package_ref.package_path not in visible:
                findings.append(
                    finding(
                        run_id=package_ref.run_id,
                        stage_id=package_ref.stage_id,
                        version=_version_int(package_ref.version),
                        path=package_ref.package_path,
                        finding_type="dangling_package_ref",
                        severity="error",
                        reason_code="SYSTEM_DANGLING_PACKAGE_REF",
                        recommended_action="block_consumption",
                    )
                )
                continue
            final_path = self.package_store.joinpath(*package_ref.package_path.split("/"))
            marker = final_path / "SUCCESS"
            if not marker.is_file():
                findings.append(
                    finding(
                        run_id=package_ref.run_id,
                        stage_id=package_ref.stage_id,
                        version=_version_int(package_ref.version),
                        path=package_ref.package_path,
                        finding_type="terminal_marker_missing",
                        severity="error",
                        reason_code="LINEAGE_TERMINAL_MARKER_MISSING",
                        recommended_action="block_consumption",
                    )
                )
                continue
            terminal_hash = _read_json(marker).get("content_hash")
            if terminal_hash != package_ref.content_hash:
                findings.append(
                    finding(
                        run_id=package_ref.run_id,
                        stage_id=package_ref.stage_id,
                        version=_version_int(package_ref.version),
                        path=package_ref.package_path,
                        finding_type="content_hash_mismatch",
                        severity="error",
                        reason_code="LINEAGE_CONTENT_HASH_MISMATCH",
                        recommended_action="block_consumption",
                    )
                )
            archive_hash = calculate_archive_hash(final_path)
            if archive_hash != package_ref.archive_hash:
                findings.append(
                    finding(
                        run_id=package_ref.run_id,
                        stage_id=package_ref.stage_id,
                        version=_version_int(package_ref.version),
                        path=package_ref.package_path,
                        finding_type="archive_hash_mismatch",
                        severity="error",
                        reason_code="LINEAGE_ARCHIVE_HASH_MISMATCH",
                        recommended_action="block_consumption",
                    )
                )
        return tuple(findings)

    def _scan_workspaces(
        self, *, run_id: str | None, store_paths: tuple[PackageStorePath, ...]
    ) -> tuple[ReconciliationFinding, ...]:
        findings: list[ReconciliationFinding] = []
        inprogress = {path.relative_path for path in store_paths if path.is_inprogress}
        for workspace in self.lease_store.list_workspaces(run_id=run_id):
            relative = str(workspace["relative_path"])
            if relative not in inprogress:
                continue
            lease = self.lease_store.get_lease_record(str(workspace["workspace_id"]))
            if lease is None:
                continue
            try:
                attempt = self.registry.get_stage_attempt_record(
                    run_id=str(workspace["run_id"]),
                    stage_id=str(workspace["stage_id"]),
                    version=int(workspace["version"]),
                )
            except StageAttemptNotFoundError:
                continue
            if (
                lease.get("lease_status") == "active"
                and str(attempt["execution_status"]) in {"succeeded", "failed", "skipped"}
            ):
                findings.append(
                    finding(
                        run_id=str(workspace["run_id"]),
                        stage_id=str(workspace["stage_id"]),
                        version=int(workspace["version"]),
                        path=relative,
                        finding_type="terminal_attempt_active_lease",
                        severity="warning",
                        reason_code="SYSTEM_LEASE_LOST",
                        recommended_action="release_lease",
                    )
                )
        return tuple(findings)

    def _validate_final_package(self, store_path: PackageStorePath) -> tuple[ReconciliationFinding, ...]:
        findings: list[ReconciliationFinding] = []
        terminal = _read_json(store_path.path / "SUCCESS")
        content = _read_json(store_path.path / "content_hash.json")
        package_manifest = _read_json(store_path.path / "package_manifest.json")
        if terminal.get("terminal_status") != "SUCCESS":
            findings.append(_lineage_finding(store_path, "LINEAGE_TERMINAL_MARKER_MISSING"))
        if terminal.get("content_hash") != content.get("content_hash"):
            findings.append(_lineage_finding(store_path, "LINEAGE_CONTENT_HASH_MISMATCH"))
        try:
            attempt = self.registry.get_stage_attempt_record(
                run_id=store_path.run_id,
                stage_id=store_path.stage_id,
                version=store_path.version,
            )
            if package_manifest.get("stage_definition_hash") != attempt["definition_hash"]:
                findings.append(_lineage_finding(store_path, "LINEAGE_STAGE_DEFINITION_HASH_MISMATCH"))
        except StageAttemptNotFoundError:
            findings.append(
                finding(
                    run_id=store_path.run_id,
                    stage_id=store_path.stage_id,
                    version=store_path.version,
                    path=store_path.relative_path,
                    finding_type="orphan_final_package",
                    severity="error",
                    reason_code="SYSTEM_ORPHAN_WORKSPACE",
                    recommended_action="manual_review",
                )
            )
        return tuple(findings)

    def _recover_finalized_unregistered(self, item: ReconciliationFinding) -> PackageRef | None:
        if item.run_id is None or item.stage_id is None or item.version is None:
            raise ValueError("Finalized package finding must include run/stage/version")
        final_path = self.package_store.joinpath(*item.path.split("/"))
        errors = self._validate_final_package(
            PackageStorePath(
                run_id=item.run_id,
                stage_id=item.stage_id,
                version=item.version,
                relative_path=item.path,
                path=final_path,
                is_inprogress=False,
            )
        )
        if errors:
            raise ValueError(errors[0].reason_code)
        attempt_record = self.registry.get_stage_attempt_record(
            run_id=item.run_id,
            stage_id=item.stage_id,
            version=item.version,
        )
        attempt = StageAttemptRef(
            run_id=item.run_id,
            stage_id=item.stage_id,
            version=item.version,
            attempt_id=str(attempt_record["attempt_id"]),
        )
        if attempt_record["execution_status"] == ExecutionStatus.RUNNING.value:
            try:
                self.registry.update_stage_execution_status(
                    attempt=attempt,
                    expected_status=ExecutionStatus.RUNNING,
                    new_status=ExecutionStatus.SUCCEEDED,
                )
            except ConcurrentStateTransitionError:
                pass
        package_manifest = _read_json(final_path / "package_manifest.json")
        terminal = _read_json(final_path / "SUCCESS")
        output_schema = package_manifest.get("output_schema", {})
        package_ref = PackageRef(
            run_id=item.run_id,
            stage_id=item.stage_id,
            version=f"v{item.version:03d}",
            package_path=canonical_relative_path(item.path),
            content_hash=str(terminal["content_hash"]),
            archive_hash=calculate_archive_hash(final_path),
            terminal_status="SUCCESS",
            stage_definition_hash=str(package_manifest["stage_definition_hash"]),
            schema_name=str(output_schema["name"]),
            schema_version=str(output_schema["version"]),
        )
        try:
            self.registry.register_package(package_ref)
        except PackageAlreadyRegisteredError:
            existing = self.registry.get_package(
                run_id=item.run_id,
                stage_id=item.stage_id,
                version=item.version,
            )
            if existing != package_ref:
                raise
            return None
        self.registry.add_audit_record(
            run_id=item.run_id,
            stage_id=item.stage_id,
            version=item.version,
            action="register_finalized_unregistered_package",
            actor="reconciliation_service",
            reason="Recovered after registry failure",
            payload={
                "finding_id": item.finding_id,
                "package_path": package_ref.package_path,
                "content_hash": package_ref.content_hash,
                "archive_hash": package_ref.archive_hash,
            },
        )
        return package_ref


def _lineage_finding(store_path: PackageStorePath, reason_code: str) -> ReconciliationFinding:
    mapping = {
        "LINEAGE_CONTENT_HASH_MISMATCH": "content_hash_mismatch",
        "LINEAGE_ARCHIVE_HASH_MISMATCH": "archive_hash_mismatch",
        "LINEAGE_TERMINAL_MARKER_MISSING": "terminal_marker_missing",
        "LINEAGE_STAGE_DEFINITION_HASH_MISMATCH": "stage_definition_hash_mismatch",
    }
    return finding(
        run_id=store_path.run_id,
        stage_id=store_path.stage_id,
        version=store_path.version,
        path=store_path.relative_path,
        finding_type=mapping.get(reason_code, "lineage_error"),
        severity="error",
        reason_code=reason_code,
        recommended_action="block_consumption",
    )


def _read_json(path: Path) -> dict[str, object]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid package metadata: {path}") from exc


def _workspace_for_attempt(
    workspaces: tuple[dict[str, object], ...], attempt_id: str
) -> dict[str, object] | None:
    for workspace in workspaces:
        if workspace.get("attempt_id") == attempt_id:
            return workspace
    return None


def _version_int(value: str) -> int:
    return int(value[1:])


def _dedupe_findings(
    findings: list[ReconciliationFinding],
) -> tuple[ReconciliationFinding, ...]:
    by_id = {item.finding_id: item for item in findings}
    return tuple(sorted(by_id.values(), key=lambda item: item.finding_id))
