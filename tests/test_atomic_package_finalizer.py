import json
import sqlite3

import pytest

from classroom_face_pipeline.modular.leases import StaleFencingTokenError
from classroom_face_pipeline.modular.packages import (
    AtomicPackageFinalizer,
    FinalizationAlreadyStartedError,
    FinalizationHooks,
)

from package_test_helpers import finalize_case, prepared_finalization


def test_finalizer_renames_inprogress_atomically(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    source = case["allocated"].workspace.root_path
    result = finalize_case(case)
    assert not source.exists()
    assert result.final_path.name == "v001"


def test_terminal_marker_is_written_after_rename(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    events = []
    result = finalize_case(
        case,
        hooks=FinalizationHooks(lambda boundary, path: events.append((boundary, path.name))),
    )
    assert events.index(("after_rename", "v001")) < events.index(
        ("after_terminal_marker", "v001")
    )
    marker = json.loads((result.final_path / "SUCCESS").read_text(encoding="utf-8"))
    assert marker["content_hash"] == result.package_ref.content_hash


def test_package_is_not_visible_without_terminal_marker(tmp_path) -> None:
    path = tmp_path / "v001"
    path.mkdir()
    assert not AtomicPackageFinalizer.is_visible_package(path)


def test_finalized_package_cannot_be_finalized_twice(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    finalize_case(case)
    with pytest.raises(FinalizationAlreadyStartedError):
        finalize_case(case)


def test_stale_fencing_token_cannot_finalize(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    with sqlite3.connect(case["leases"].database_path) as connection:
        connection.execute(
            "UPDATE leases SET fencing_token=fencing_token+1 WHERE workspace_id=?",
            (case["allocated"].workspace.workspace_id,),
        )
    with pytest.raises(StaleFencingTokenError):
        finalize_case(case)


def test_worker_write_is_blocked_after_finalizing_begins(tmp_path) -> None:
    case = prepared_finalization(tmp_path)
    observed = []

    def hook(boundary, _path):
        if boundary == "after_finalizing":
            with pytest.raises(Exception):
                case["capability"].write_text("outputs/late.txt", "late")
            observed.append(True)

    finalize_case(case, hooks=FinalizationHooks(hook))
    assert observed == [True]

