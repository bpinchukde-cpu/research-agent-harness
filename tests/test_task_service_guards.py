"""The task service's guards: which paths, which launch, and who may recover it.

An agent picks the arguments here and an operator picks the roots, so every
path an agent names has to be proved inside a configured root before it is
used. The launch side has one rule that matters more than the rest: recovery
marks an abandoned launch FAILED and never infers that it completed — an
orphaned run whose worker may still be alive is uncertain, and uncertainty
that resolves to success is how a dead run becomes a result.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from research_agent_harness._atomic import write_json_atomic
from research_agent_harness.agent_task import _read, run_task
from research_agent_harness.provenance import full_sha256
from research_agent_harness.task_service import (
    TaskService,
    _execute_launch,
    _identifier,
    recover_launch,
)
# The saved-record fixture: no market data, no model API, no network.
from test_agent_task import audit_fixture as _saved_audit_fixture
from test_agent_task import review

audit_fixture = _saved_audit_fixture

_LAUNCH = "launch_" + "0" * 32
_OTHER = "launch_" + "1" * 32


def _service(fixture, **kwargs) -> tuple[TaskService, dict]:
    repo, run, _artifact, spec, output = fixture
    service = TaskService(repo, output, run_roots=[run], **kwargs)
    return service, dict(spec)


# ── identifiers ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", [
    "", "task_", "task_" + "0" * 31, "task_" + "0" * 33, "task_" + "G" * 32,
    "task_" + "0" * 31 + "Z", "launch_" + "0" * 32, "../task_" + "0" * 32,
    None, 7,
])
def test_an_identifier_that_is_not_one_is_refused(value):
    """These become path segments, so the shape is the containment.

    Thirty-two lowercase hex and nothing else: an uppercase letter, a wrong
    length or a traversal all read as "not an id" before anything is opened.
    """
    with pytest.raises(ValueError, match="invalid task id"):
        _identifier(value, "task_")


def test_a_well_formed_identifier_is_returned_unchanged():
    value = "task_" + "ab" * 16
    assert _identifier(value, "task_") == value
    launch = "launch_" + "cd" * 16
    assert _identifier(launch, "launch_") == launch


def test_the_prefix_is_part_of_what_is_checked():
    with pytest.raises(ValueError, match="invalid launch id"):
        _identifier("task_" + "0" * 32, "launch_")


# ── the roots an operator configured ─────────────────────────────────────────

def test_a_run_directory_outside_the_configured_roots_is_refused(audit_fixture,
                                                                 tmp_path):
    repo, _run, _artifact, spec, output = audit_fixture
    service = TaskService(repo, output)          # no run roots but the state dir
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    spec = dict(spec, run_directory=str(elsewhere))
    with pytest.raises(ValueError, match="outside operator-configured roots"):
        service.create(spec)


def test_the_state_directory_is_always_a_run_root(audit_fixture):
    repo, _run, _artifact, spec, output = audit_fixture
    service = TaskService(repo, output)
    inside = Path(output) / "saved"
    (inside / "checkout").mkdir(parents=True)
    write_json_atomic(inside / "manifest.json", {"status": "complete"})
    assert service._allowed(str(inside), service.run_roots) == str(inside.resolve())


def test_a_path_that_walks_out_of_a_root_is_resolved_before_it_is_checked(
        audit_fixture, tmp_path):
    """`root/../elsewhere` is not inside root, however it is spelled."""
    repo, run, _artifact, _spec, output = audit_fixture
    service = TaskService(repo, output, run_roots=[run])
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(ValueError, match="outside operator-configured roots"):
        service._allowed(str(run / ".." / "outside"), service.run_roots)


def test_a_path_that_does_not_exist_cannot_be_allowed(audit_fixture):
    repo, run, _artifact, _spec, output = audit_fixture
    service = TaskService(repo, output, run_roots=[run])
    with pytest.raises(FileNotFoundError):
        service._allowed(str(run / "absent"), service.run_roots)


def test_a_rerun_input_is_checked_against_the_data_roots_and_not_the_run_roots(
        audit_fixture, tmp_path):
    """Two different lists, and a rerun reads DATA — mixing them would let an
    agent name a run directory as an input snapshot, or the reverse."""
    repo, run, _artifact, _spec, output = audit_fixture
    data = tmp_path / "data"
    (data / "market").mkdir(parents=True)
    service = TaskService(repo, output, run_roots=[run], data_roots=[data])
    spec = {
        "goal": "Rerun a saved script", "kind": "rerun",
        "budget": {"max_attempts": 2, "worker_timeout_seconds": 30},
        "context_files": ["policy.md"], "completion_criteria": ["verify"],
        "run_spec": {"entrypoint": "engine.py", "args": [], "seed": 1,
                     "inputs": [{"source": str(run), "target": "inputs/x"}]},
    }
    with pytest.raises(ValueError, match="outside operator-configured roots"):
        service.create(spec)


def test_the_execution_backend_is_the_operators_and_an_agent_cannot_name_it(
        audit_fixture, tmp_path):
    """A rerun that chose its own backend would choose its own sandbox."""
    repo, run, _artifact, _spec, output = audit_fixture
    data = tmp_path / "data"
    data.mkdir()
    service = TaskService(repo, output, run_roots=[run], data_roots=[data],
                          execution={"backend": "macos"})
    spec = {
        "goal": "Rerun", "kind": "rerun",
        "budget": {"max_attempts": 2, "worker_timeout_seconds": 30},
        "context_files": ["policy.md"], "completion_criteria": ["verify"],
        "execution": {"backend": "docker", "image": "anything"},
        "run_spec": {"entrypoint": "engine.py", "args": [], "seed": 1,
                     "inputs": [{"source": str(data), "target": "inputs/x"}]},
    }
    with pytest.raises(ValueError, match="selected by the operator"):
        service.create(spec)


def test_a_spec_carrying_a_non_finite_number_is_refused_before_anything_is_made(
        audit_fixture):
    """`allow_nan=False`: a NaN budget would serialise and never compare."""
    service, spec = _service(audit_fixture)
    spec["budget"] = {"max_attempts": float("inf"), "worker_timeout_seconds": 30}
    with pytest.raises(ValueError):
        service.create(spec)


# ── budgets and verdicts an agent may not set ────────────────────────────────

def test_a_budget_above_the_operator_cap_is_refused_before_anything_is_frozen(audit_fixture):
    service, spec = _service(audit_fixture, max_attempts=1)
    spec["budget"] = {"max_attempts": 2, "worker_timeout_seconds": 30}
    with pytest.raises(ValueError, match="operator cap of 1"):
        service.create(spec)
    assert not list(service.state_dir.glob("task_*"))
    spec["budget"]["max_attempts"] = 1
    assert service.create(spec)["task"]["spec"]["budget"]["max_attempts"] == 1


@pytest.mark.parametrize("cap", [0, -1, True, 2.0, None])
@pytest.mark.parametrize("name", ["max_attempts", "max_reruns_per_day"])
def test_an_operator_cap_must_be_a_positive_integer(audit_fixture, name, cap):
    with pytest.raises(ValueError, match="positive integer"):
        _service(audit_fixture, **{name: cap})


def test_rerun_tasks_per_day_stop_at_the_operator_cap(audit_fixture, tmp_path):
    """Audits run no code and do not count; tasks of an earlier UTC day do not either."""
    repo, run, _artifact, audit, output = audit_fixture
    data = tmp_path / "data"
    data.mkdir()
    service = TaskService(repo, output, run_roots=[run], data_roots=[data], max_reruns_per_day=2)

    def rerun(seed):
        return {"goal": "Rerun", "kind": "rerun",
                "budget": {"max_attempts": 1, "worker_timeout_seconds": 30},
                "context_files": ["policy.md"], "completion_criteria": ["verify"],
                "run_spec": {"entrypoint": "engine.py", "args": [], "seed": seed,
                             "inputs": [{"source": str(data), "target": "inputs/x"}]}}

    service.create(dict(audit))
    first = service.create(rerun(1))["task_id"]
    service.create(rerun(2))
    with pytest.raises(ValueError, match="cap of 2 rerun tasks per UTC day"):
        service.create(rerun(3))
    assert len(list(output.glob("task_*"))) == 3
    old = output / first / "task.json"
    old.write_text(json.dumps({**_read(old), "created_at": "2000-01-01T00:00:00+00:00"}))
    service.create(rerun(3))


def test_an_agent_cannot_record_supported_through_the_service(audit_fixture):
    service, spec = _service(audit_fixture)
    task_id = service.create(spec)["task_id"]
    attempt, _ = run_task(service._task(task_id))
    with pytest.raises(ValueError, match="recorded by an operator"):
        service.review(task_id, attempt.name, review("supported", ["@evaluation"]))
    assert not (attempt / "reviews").exists()
    assert service.review(task_id, attempt.name, review())["verdict"] == "rejected"


# ── compute and the launcher's own limits ────────────────────────────────────

def _rerun_task(audit_fixture, tmp_path, **kwargs):
    repo, run, _artifact, _audit, output = audit_fixture
    data = tmp_path / "compute-data"
    data.mkdir(exist_ok=True)
    service = TaskService(repo, output, run_roots=[run], data_roots=[data], **kwargs)
    task_id = service.create({
        "goal": "Rerun", "kind": "rerun", "budget": {"max_attempts": 1, "worker_timeout_seconds": 30},
        "context_files": ["policy.md"], "completion_criteria": ["verify"],
        "run_spec": {"entrypoint": "engine.py", "args": [], "seed": 1,
                     "inputs": [{"source": str(data), "target": "inputs/x"}]}})["task_id"]
    return service, task_id


def _fake_run(calls):
    def run(path, *, session_id=None, model=None):
        calls.append(path)
        attempt = path / "attempt_fake"
        return attempt, {"status": "complete"}
    return run


def test_a_rerun_launch_waits_queued_for_the_state_directorys_compute_lock(
        audit_fixture, tmp_path, monkeypatch):
    """Another rerun computing in the same state directory holds the lock; this one waits, unclaimed."""
    import threading
    import time

    import research_agent_harness.task_service as ts
    from research_agent_harness.agent_task import _locked

    service, task_id = _rerun_task(audit_fixture, tmp_path)
    path = _queued(service, task_id)
    calls = []
    monkeypatch.setattr(ts, "run_task", _fake_run(calls))
    with _locked(service.state_dir, ".compute.lock"):
        waiter = threading.Thread(target=ts.execute_launch, args=(path, _LAUNCH))
        waiter.start()
        time.sleep(0.5)
        assert waiter.is_alive() and calls == []
        assert _read(path / (_LAUNCH + ".json"))["status"] == "queued"
        with pytest.raises(ValueError, match="another operation owns this task"):
            recover_launch(path, _LAUNCH, reason="looks stuck")
    waiter.join(10)
    assert not waiter.is_alive() and calls == [path]
    assert _read(path / (_LAUNCH + ".json"))["status"] == "complete"


def test_an_audit_launch_runs_no_code_and_does_not_wait_for_the_compute_lock(
        audit_fixture, monkeypatch):
    import research_agent_harness.task_service as ts
    from research_agent_harness.agent_task import _locked

    service, task_id = _created(audit_fixture)
    path = _queued(service, task_id)
    calls = []
    monkeypatch.setattr(ts, "run_task", _fake_run(calls))
    with _locked(service.state_dir, ".compute.lock"):
        assert ts.execute_launch(path, _LAUNCH)["status"] == "complete"
    assert calls == [path]


def test_the_operator_launch_prefix_runs_in_front_of_the_detached_launcher(
        audit_fixture, monkeypatch):
    import subprocess
    from types import SimpleNamespace

    import research_agent_harness.task_service as ts

    started = []

    class Process:
        def wait(self):
            return 0

    def popen(command, **kwargs):
        started.append(command)
        return Process()

    # On Windows the service reads its detach flags from this module too.
    flags = {name: getattr(subprocess, name) for name in ("CREATE_NEW_PROCESS_GROUP", "DETACHED_PROCESS")
             if hasattr(subprocess, name)}
    monkeypatch.setattr(ts, "subprocess", SimpleNamespace(Popen=popen, DEVNULL=subprocess.DEVNULL, **flags))
    prefix = ["zsh", "/opt/lock/run_locked.sh", "research-mcp"]
    service, spec = _service(audit_fixture, launch_prefix=prefix)
    task_id = service.create(spec)["task_id"]
    assert service.start(task_id, _LAUNCH)["status"] == "queued"
    [command] = started
    assert command[:3] == prefix and command[4:] == [
        "-P", "-m", "research_agent_harness.task_service", str(service._task(task_id)), _LAUNCH]


@pytest.mark.parametrize("prefix", ["nice", [""], ["-n", "19"], [19], None, ["nice", None]])
def test_a_launch_prefix_that_is_not_a_command_argv_is_refused_before_anything_exists(
        audit_fixture, tmp_path, prefix):
    repo, run, _artifact, _spec, _output = audit_fixture
    with pytest.raises(ValueError, match="launch_prefix"):
        TaskService(repo, tmp_path / "state", run_roots=[run], launch_prefix=prefix)
    assert not (tmp_path / "state").exists()


# ── finding a task ───────────────────────────────────────────────────────────

def test_a_task_id_that_names_nothing_is_not_found(audit_fixture):
    service, _spec = _service(audit_fixture)
    with pytest.raises(ValueError, match="task not found"):
        service._task("task_" + "0" * 32)


def test_a_symlink_where_a_task_should_be_is_not_a_task(audit_fixture, tmp_path):
    """Otherwise a link inside the state directory reaches any directory."""
    service, _spec = _service(audit_fixture)
    target = tmp_path / "target"
    target.mkdir()
    link = service.state_dir / ("task_" + "0" * 32)
    link.symlink_to(target)
    with pytest.raises(ValueError, match="task not found"):
        service._task(link.name)


# ── the frozen context ───────────────────────────────────────────────────────

def _created(audit_fixture):
    service, spec = _service(audit_fixture)
    created = service.create(spec)
    return service, created["task_id"]


def test_the_context_is_read_out_of_the_frozen_copy_and_not_from_disk(
        audit_fixture):
    """The task pins what it read; editing the repo afterwards changes nothing.

    That is the whole point of freezing it — a reviewer three days later must
    see the policy the attempt was judged against, not today's.
    """
    repo, _run, _artifact, _spec, _output = audit_fixture
    service, task_id = _created(audit_fixture)
    page = service.read_context(task_id, "policy.md")
    assert page["text"] == "Original policy"
    (Path(repo) / "policy.md").write_text("Rewritten policy")
    assert service.read_context(task_id, "policy.md")["text"] == "Original policy"
    assert page["context_sha256"]


def test_a_path_that_was_not_frozen_cannot_be_read_through_the_task(
        audit_fixture):
    service, task_id = _created(audit_fixture)
    for name in ("absent.md", "../policy.md", "/etc/passwd"):
        with pytest.raises(ValueError, match="not in frozen task context"):
            service.read_context(task_id, name)


def test_the_context_pages_forward_and_says_when_it_has_ended(audit_fixture):
    service, task_id = _created(audit_fixture)
    whole = service.read_context(task_id, "policy.md")
    assert whole["next_offset"] is None
    first = service.read_context(task_id, "policy.md", limit=4)
    assert first["text"] == "Orig"
    assert first["next_offset"] == 4
    rest = service.read_context(task_id, "policy.md", offset=4, limit=12000)
    assert rest["text"] == "inal policy"
    assert rest["next_offset"] is None
    assert first["total_characters"] == whole["total_characters"]


@pytest.mark.parametrize("kwargs", [
    {"offset": -1}, {"limit": 0}, {"limit": 12001}, {"offset": 1.5},
    {"limit": "12000"},
])
def test_a_page_request_outside_its_declared_bounds_is_refused(audit_fixture,
                                                               kwargs):
    service, task_id = _created(audit_fixture)
    with pytest.raises(ValueError, match="nonnegative offset and limit"):
        service.read_context(task_id, "policy.md", **kwargs)


def test_an_offset_past_the_end_is_an_error_and_not_an_empty_page(audit_fixture):
    """An empty page reads as "nothing more to see", which is a different fact."""
    service, task_id = _created(audit_fixture)
    with pytest.raises(ValueError, match="offset beyond the frozen context"):
        service.read_context(task_id, "policy.md", offset=10_000)


@pytest.fixture
def paged(audit_fixture):
    """A service and a task that froze numbered clauses, the first over two lines, in Russian."""
    repo = audit_fixture[0]
    (Path(repo) / "policy.md").write_bytes("# Правила\n1. Первое\n   правило\n2. Второе\u2028 правило\n".encode())
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "clauses"], cwd=repo, check=True)
    service, spec = _service(audit_fixture)
    return service, service.create(spec)["task_id"]


def test_a_clause_is_read_from_its_line_without_the_pages_before_it(paged):
    service, task_id = paged
    page = service.read_context(task_id, "policy.md", line=2, limit=9)
    assert (page["text"], page["offset"]) == ("1. Первое", 10)  # characters, not bytes
    rest = service.read_context(task_id, "policy.md", offset=page["next_offset"])
    assert rest["text"].startswith("\n   правило\n2. ")
    assert service.read_context(task_id, "policy.md", line=1)["offset"] == 0
    # U+2028 ends no line: line 4 is the last one.
    assert service.read_context(task_id, "policy.md", line=4)["text"] == "2. Второе\u2028 правило\n"


@pytest.mark.parametrize("line", [5, 10_000])
def test_a_line_past_the_end_is_an_error_and_not_an_empty_page(paged, line):
    service, task_id = paged
    with pytest.raises(ValueError, match="line beyond the frozen context"):
        service.read_context(task_id, "policy.md", line=line)


@pytest.mark.parametrize("kwargs", [{"line": 0}, {"line": -1}, {"line": 1.0}, {"line": True}, {"line": "2"},
                                    {"line": 2, "offset": 4}])
def test_a_line_is_a_positive_integer_and_replaces_the_offset(paged, kwargs):
    service, task_id = paged
    with pytest.raises(ValueError, match="line is a positive integer"):
        service.read_context(task_id, "policy.md", **kwargs)


# ── an attempt's evidence ────────────────────────────────────────────────────

@pytest.fixture
def audited(audit_fixture):
    """A service, its task's only attempt and the output that attempt's evaluation names."""
    service, task_id = _created(audit_fixture)
    attempt, _ = run_task(service.state_dir / task_id)
    return service, task_id, attempt, audit_fixture[2]


def test_an_agent_reads_the_evidence_an_evaluation_names(audited):
    service, task_id, attempt, artifact = audited
    page = service.read_evidence(task_id, attempt.name, "output/result.json")
    assert page["text"] == artifact.read_text() == '{"hypothesis_supported": false}'
    assert page["sha256"] == _read(attempt / "evaluation.json")["artifacts"]["output/result.json"]["sha256"]
    assert service.read_evidence(task_id, attempt.name, "output/result.json", offset=2, limit=10)["text"] == "hypothesis"
    assert json.loads(service.read_evidence(task_id, attempt.name, "@manifest")["text"])["status"] == "complete"


@pytest.mark.parametrize("name", ["output/other.json", "engine.py", "../manifest.json", "@evaluation"])
def test_a_file_the_evaluation_does_not_name_is_not_evidence(audited, name):
    service, task_id, attempt, _ = audited
    with pytest.raises(ValueError, match="names no such evidence"):
        service.read_evidence(task_id, attempt.name, name)


@pytest.mark.parametrize("attempt_id", ["../attempt_001", "attempt_001/..", "attempt_1", "", None])
def test_evidence_is_read_from_a_named_attempt_only(audited, attempt_id):
    service, task_id, _, _ = audited
    with pytest.raises(ValueError, match="invalid attempt id"):
        service.read_evidence(task_id, attempt_id, "output/result.json")
    with pytest.raises(ValueError, match="attempt has no evaluation"):
        service.read_evidence(task_id, "attempt_002", "output/result.json")


def test_evidence_that_changed_since_its_evaluation_is_not_shown(audited):
    service, task_id, attempt, artifact = audited
    artifact.write_text('{"hypothesis_supported": true}')
    with pytest.raises(ValueError, match="evidence changed since the evaluation"):
        service.read_evidence(task_id, attempt.name, "output/result.json")
    # An evaluation rewritten to match the new bytes is refused as well.
    evaluation = _read(attempt / "evaluation.json")
    evaluation["artifacts"]["output/result.json"]["sha256"] = full_sha256(artifact)
    write_json_atomic(attempt / "evaluation.json", evaluation)
    with pytest.raises(ValueError, match="evaluation changed after attempt"):
        service.read_evidence(task_id, attempt.name, "output/result.json")


@pytest.mark.parametrize("content,reason", [(b"\xff\xfe", "not UTF-8 text"), (b"x" * 33, "larger than 32 bytes")])
def test_binary_or_oversized_evidence_is_refused(audit_fixture, monkeypatch, content, reason):
    repo, run, artifact, _, _ = audit_fixture
    artifact.write_bytes(content)
    manifest = _read(run / "manifest.json")
    manifest["artifacts"]["output/result.json"] = full_sha256(artifact)
    write_json_atomic(run / "manifest.json", manifest)
    monkeypatch.setattr("research_agent_harness.task_service.MAX_EVIDENCE_BYTES", 32)
    service, task_id = _created(audit_fixture)
    attempt, _ = run_task(service.state_dir / task_id)
    with pytest.raises(ValueError, match=reason):
        service.read_evidence(task_id, attempt.name, "output/result.json")


@pytest.mark.parametrize("kwargs", [{"limit": 12001}, {"offset": -1}, {"line": 0}])
def test_an_evidence_page_has_the_bounds_of_a_context_page(audited, kwargs):
    service, task_id, attempt, _ = audited
    with pytest.raises(ValueError, match="nonnegative offset and limit|line is a positive integer"):
        service.read_evidence(task_id, attempt.name, "output/result.json", **kwargs)


# ── one unfinished launch at a time ──────────────────────────────────────────

def _queued(service, task_id, request_id=_LAUNCH, status="queued"):
    path = service._task(task_id)
    write_json_atomic(path / (request_id + ".json"), {
        "request_id": request_id, "task_id": task_id, "status": status,
        "created_at": "2026-09-22T00:00:00Z", "launch_protocol": 2,
        "session_id": None, "model": None, "admission_eligible": False})
    return path


def test_repeating_a_request_id_returns_its_receipt_rather_than_launching_again(
        audit_fixture):
    """The id is the caller's idempotency key; a retry must not start a second run."""
    service, task_id = _created(audit_fixture)
    _queued(service, task_id)
    receipt = service.start(task_id, _LAUNCH)
    assert receipt["status"] == "queued"
    assert receipt["request_id"] == _LAUNCH


def test_a_second_launch_while_one_is_unfinished_is_refused(audit_fixture):
    """Two launchers on one task is two attempts against one budget."""
    service, task_id = _created(audit_fixture)
    _queued(service, task_id, status="running")
    with pytest.raises(ValueError, match="already has an unfinished launch"):
        service.start(task_id, _OTHER)


def test_a_finished_launch_does_not_block_the_next_one(audit_fixture):
    service, task_id = _created(audit_fixture)
    _queued(service, task_id, status="failed")
    path = service._task(task_id)
    receipt = service.start(task_id, _OTHER)
    assert receipt["request_id"] == _OTHER
    assert receipt["status"] in {"queued", "running", "failed", "complete"}
    assert (path / (_OTHER + ".json")).is_file()


def test_a_launch_beyond_the_attempt_budget_is_refused(audit_fixture):
    """The budget is preregistered; spending past it is not a retry."""
    service, task_id = _created(audit_fixture)
    path = service._task(task_id)
    for i in range(2):
        attempt = path / f"attempt_{i:03d}"
        attempt.mkdir()
        write_json_atomic(attempt / "attempt.json",
                          {"status": "complete", "attempt_id": attempt.name})
    with pytest.raises(ValueError, match="attempt budget exhausted"):
        service.start(task_id, _LAUNCH)


def test_a_malformed_launch_id_never_reaches_the_task_directory(audit_fixture):
    service, task_id = _created(audit_fixture)
    with pytest.raises(ValueError, match="invalid launch id"):
        service.start(task_id, "launch_nope")


# ── recovery: failed, never completed ────────────────────────────────────────

def test_recovery_marks_an_abandoned_launch_failed_and_says_who_asked(
        audit_fixture):
    """It never infers success. An orphan whose worker may still be alive is
    uncertain, and uncertainty resolved to success is a dead run becoming a
    result."""
    service, task_id = _created(audit_fixture)
    path = _queued(service, task_id, status="running")
    record = recover_launch(path, _LAUNCH, reason="host rebooted")
    assert record["status"] == "failed"
    assert record["error"] == "abandoned launch; operator recovery"
    assert record["recovery"]["reason"] == "host rebooted"
    assert record["recovery"]["previous_receipt"]["status"] == "running"
    assert _read(path / (_LAUNCH + ".json"))["status"] == "failed"


def test_recovery_without_an_operator_reason_is_refused(audit_fixture):
    service, task_id = _created(audit_fixture)
    path = _queued(service, task_id, status="running")
    for reason in ("", "   ", None, 7):
        with pytest.raises(ValueError, match="requires an operator reason"):
            recover_launch(path, _LAUNCH, reason=reason)


def test_recovering_a_launch_that_already_ended_changes_nothing(audit_fixture):
    service, task_id = _created(audit_fixture)
    path = _queued(service, task_id, status="complete")
    before = _read(path / (_LAUNCH + ".json"))
    assert recover_launch(path, _LAUNCH, reason="checking") == before
    assert _read(path / (_LAUNCH + ".json")) == before


def test_a_running_launch_from_before_the_lease_protocol_is_not_recovered(
        audit_fixture):
    """Without the lease there is nothing that proves the worker is gone."""
    service, task_id = _created(audit_fixture)
    path = _queued(service, task_id, status="running")
    receipt_path = path / (_LAUNCH + ".json")
    record = _read(receipt_path)
    del record["launch_protocol"]
    write_json_atomic(receipt_path, record)
    with pytest.raises(ValueError, match="no ownership lease"):
        recover_launch(path, _LAUNCH, reason="host rebooted")


def test_recovery_fails_the_interrupted_attempts_and_names_them(audit_fixture):
    service, task_id = _created(audit_fixture)
    path = _queued(service, task_id, status="running")
    running = path / "attempt_000"
    running.mkdir()
    write_json_atomic(running / "attempt.json",
                      {"status": "running", "attempt_id": "attempt_000"})
    done = path / "attempt_001"
    done.mkdir()
    write_json_atomic(done / "attempt.json",
                      {"status": "complete", "attempt_id": "attempt_001"})
    record = recover_launch(path, _LAUNCH, reason="host rebooted")
    assert record["recovery"]["attempts"] == ["attempt_000"]
    assert _read(running / "attempt.json")["status"] == "failed"
    assert _read(done / "attempt.json")["status"] == "complete", "untouched"


def test_an_audit_task_needs_no_worker_cleanup_and_a_rerun_might(audit_fixture):
    """Only a rerun starts a compute child that could have outlived its parent."""
    service, task_id = _created(audit_fixture)
    path = _queued(service, task_id, status="running")
    record = recover_launch(path, _LAUNCH, reason="host rebooted")
    assert record["requires_worker_cleanup"] is False


# ── claiming a launch ────────────────────────────────────────────────────────

def test_only_a_queued_launch_may_be_claimed(audit_fixture):
    """The detached child claims the request it was started for, once.

    A second claim would run the task again against the same receipt, and the
    attempt budget counts receipts.
    """
    service, task_id = _created(audit_fixture)
    path = _queued(service, task_id, status="running")
    with pytest.raises(ValueError, match="already been claimed"):
        _execute_launch(path, _LAUNCH)


def test_a_claim_records_the_process_that_took_it(audit_fixture, monkeypatch):
    import research_agent_harness.task_service as module

    service, task_id = _created(audit_fixture)
    path = _queued(service, task_id, status="queued")

    def _fails(*args, **kwargs):
        raise RuntimeError("no model configured")

    monkeypatch.setattr(module, "run_task", _fails)
    record = _execute_launch(path, _LAUNCH)
    assert record["status"] == "failed"
    assert "no model configured" in record["error"]
    assert record["ended_at"]
    assert record["pid"] > 0
    assert _read(path / (_LAUNCH + ".json"))["status"] == "failed"


def test_an_interrupted_claim_is_cancelled_rather_than_failed(audit_fixture,
                                                              monkeypatch):
    """Cancelled and failed are different facts about why nothing came back."""
    import research_agent_harness.task_service as module

    service, task_id = _created(audit_fixture)
    path = _queued(service, task_id, status="queued")

    def _interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(module, "run_task", _interrupted)
    record = _execute_launch(path, _LAUNCH)
    assert record["status"] == "cancelled"


# ── what a task shows ────────────────────────────────────────────────────────

def test_a_fresh_task_shows_itself_with_no_attempts_and_no_launches(
        audit_fixture):
    service, task_id = _created(audit_fixture)
    shown = service.show(task_id)
    assert shown["attempts"] == [] and shown["launches"] == []
    assert shown["task"]["spec"]["kind"] == "audit"
    assert shown["task"]["context_sha256"]


def test_an_attempt_is_shown_with_its_evaluation_and_its_reviews(audit_fixture):
    service, task_id = _created(audit_fixture)
    path = service._task(task_id)
    attempt = path / "attempt_000"
    (attempt / "reviews").mkdir(parents=True)
    write_json_atomic(attempt / "attempt.json",
                      {"status": "complete", "attempt_id": "attempt_000"})
    write_json_atomic(attempt / "evaluation.json", {"verdict": "supported"})
    write_json_atomic(attempt / "reviews" / "review_000.json",
                      {"verdict": "rejected"})
    shown = service.show(task_id)
    assert len(shown["attempts"]) == 1
    row = shown["attempts"][0]
    assert row["evaluation"] == {"verdict": "supported"}
    assert row["reviews"] == [{"verdict": "rejected"}]


def test_an_attempt_with_no_evaluation_shows_none_rather_than_an_empty_dict(
        audit_fixture):
    """`{}` would read as "evaluated, nothing found"."""
    service, task_id = _created(audit_fixture)
    path = service._task(task_id)
    attempt = path / "attempt_000"
    attempt.mkdir()
    write_json_atomic(attempt / "attempt.json",
                      {"status": "complete", "attempt_id": "attempt_000"})
    assert service.show(task_id)["attempts"][0]["evaluation"] is None
    assert service.show(task_id)["attempts"][0]["reviews"] == []


def test_the_created_task_is_named_by_the_directory_it_was_written_to(
        audit_fixture):
    service, task_id = _created(audit_fixture)
    assert (service.state_dir / task_id).is_dir()
    assert _identifier(task_id, "task_") == task_id
    assert json.loads(
        (service.state_dir / task_id / "task.json").read_text())["spec"]["kind"] \
        == "audit"
