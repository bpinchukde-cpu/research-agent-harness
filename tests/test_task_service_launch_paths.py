"""Task service: a launch reserved while this caller waited for the lock, a
review routed through the service, and a claimed launch that completes.

All runs use the saved-record audit fixture: no market data, no model API,
no network, and no detached worker (the service's ``Popen`` is forbidden).
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

import research_agent_harness.task_service as ts
from research_agent_harness._atomic import write_json_atomic
from research_agent_harness.agent_task import _read, run_task
from test_agent_task import audit_fixture as _saved_audit_fixture
from test_agent_task import review
from test_task_service_guards import _LAUNCH, _created, _queued

audit_fixture = _saved_audit_fixture


@pytest.fixture
def no_worker(monkeypatch):
    """The service may not spawn its detached worker (git in the fixture may run)."""
    def refuse(*args, **kwargs):
        raise AssertionError("no detached worker may be started by this test")
    monkeypatch.setattr(ts, "subprocess", SimpleNamespace(Popen=refuse))


def test_a_launch_reserved_while_waiting_for_the_lock_is_returned_not_repeated(
        audit_fixture, monkeypatch, no_worker) -> None:
    service, task_id = _created(audit_fixture)
    path = service._task(task_id)
    other = {"request_id": _LAUNCH, "task_id": task_id, "status": "running",
             "created_at": "2026-09-26T00:00:00Z", "launch_protocol": 2,
             "session_id": "someone-else", "model": None, "admission_eligible": False}
    real = ts._locked

    @contextlib.contextmanager
    def racing(directory, name=".lock"):
        # the competing caller finishes its reservation just before we get the lock
        if name == ".launch.lock" and not (path / (_LAUNCH + ".json")).exists():
            write_json_atomic(path / (_LAUNCH + ".json"), other)
        with real(directory, name):
            yield

    monkeypatch.setattr(ts, "_locked", racing)
    assert service.start(task_id, _LAUNCH) == other
    assert sorted(p.name for p in path.glob("launch_*.json")) == [_LAUNCH + ".json"]


def test_a_review_is_recorded_through_the_service(audit_fixture, no_worker) -> None:
    service, task_id = _created(audit_fixture)
    attempt, _ = run_task(service._task(task_id))
    saved = service.review(task_id, attempt.name, review())
    assert saved["verdict"] == "rejected" and saved["reviewer"] == "test operator"
    shown = service.show(task_id)["attempts"][0]["reviews"]
    assert [r["verdict"] for r in shown] == ["rejected"]


def test_a_claimed_launch_records_its_attempt_and_final_status(audit_fixture, no_worker) -> None:
    service, task_id = _created(audit_fixture)
    path = service._task(task_id)
    _queued(service, task_id)
    record = ts._execute_launch(path, _LAUNCH)
    assert record["status"] == "complete"
    assert record["attempt_id"].startswith("attempt_")
    assert (path / record["attempt_id"] / "attempt.json").is_file()
    saved = _read(path / (_LAUNCH + ".json"))
    assert saved["status"] == "complete" and saved["attempt_id"] == record["attempt_id"]
    assert "ended_at" in saved and "error" not in saved
