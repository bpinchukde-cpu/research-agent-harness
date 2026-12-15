"""Task receipts refuse every malformed specification, review and launch state.

tests/test_research_agent_task.py drives the happy paths and the corruption
cases of a saved run. This file drives each refusal on its own — every
validation in create_task and add_review, the rerun launch guards (moved
HEAD, docker backend, a launch receipt that does not match the frozen task)
and both lock implementations — and asserts the exact reason, so a guard
that stops firing or fires for the wrong reason turns a test red.
"""
from __future__ import annotations

import copy
import errno
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from research_agent_harness import agent_task as tasks
from test_agent_task import audit_fixture as saved_audit_fixture
from test_agent_task import review

audit_fixture = saved_audit_fixture


def _commit(repo, message="more"):
    (repo / f"{message}.md").write_text(message)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", message], cwd=repo, check=True)


def _rerun_spec(spec, **run):
    spec = copy.deepcopy(spec)
    spec.pop("run_directory")
    spec.update(kind="rerun", run_spec={"entrypoint": "entry.py", "args": [], "seed": 1,
                                        "inputs": [], **run})
    return spec


# ── create_task refusals ───────────────────────────────────────────────────────

@pytest.mark.parametrize("mutate, reason", [
    (lambda s: s.update(kind="deploy"), "kind must be audit or rerun"),
    (lambda s: s.update(extra_field=1), "task requires exactly"),
    (lambda s: s.pop("goal"), "task requires exactly"),
    (lambda s: s.update(goal="   "), "goal must be nonempty"),
    (lambda s: s.update(goal=7), "goal must be nonempty"),
    (lambda s: s.update(completion_criteria=[]), "completion_criteria must contain nonempty strings"),
    (lambda s: s.update(completion_criteria=["ok", " "]), "completion_criteria must contain"),
    (lambda s: s.update(completion_criteria="verify"), "completion_criteria must contain"),
    (lambda s: s.update(budget={"max_attempts": 1}), "budget requires max_attempts and worker_timeout"),
    (lambda s: s.update(budget=[1, 2]), "budget requires max_attempts"),
    (lambda s: s["budget"].update(max_attempts=0), "budgets must be finite and positive"),
    (lambda s: s["budget"].update(max_attempts=True), "budgets must be finite and positive"),
    (lambda s: s["budget"].update(worker_timeout_seconds=float("inf")), "budgets must be finite"),
    (lambda s: s["budget"].update(worker_timeout_seconds=0), "budgets must be finite and positive"),
    (lambda s: s["budget"].update(worker_timeout_seconds="30"), "budgets must be finite and positive"),
    (lambda s: s.update(context_files="policy.md"), "context_files must be a list"),
    (lambda s: s.update(execution={"backend": "kubernetes"}), "execution backend must be macos or docker"),
    (lambda s: s.update(execution="macos"), "execution backend must be macos or docker"),
    (lambda s: s.update(execution={"backend": "macos", "image": "x"}), "macos execution only accepts backend"),
    (lambda s: s.update(execution={"backend": "docker"}), "docker execution requires image"),
    (lambda s: s.update(execution={"backend": "docker", "image": "i", "gpu": True}),
     "docker execution requires image"),
    (lambda s: s.update(execution={"backend": "docker", "image": "i", "context": "-H evil"}),
     "invalid Docker context"),
    (lambda s: s.update(execution={"backend": "docker", "image": "i", "context": ""}),
     "invalid Docker context"),
    (lambda s: s.update(execution={"backend": "docker", "image": "i", "context": 3}),
     "invalid Docker context"),
])
def test_create_task_refuses_a_malformed_audit_spec(audit_fixture, mutate, reason):
    repo, _, _, spec, output = audit_fixture
    spec = copy.deepcopy(spec)
    mutate(spec)
    with pytest.raises(ValueError, match=reason):
        tasks.create_task(spec, repo, output)
    assert not output.exists()


def test_create_task_refuses_a_non_mapping_spec(audit_fixture):
    repo, _, _, _, output = audit_fixture
    with pytest.raises(ValueError, match="kind must be audit or rerun"):
        tasks.create_task(["audit"], repo, output)


@pytest.mark.parametrize("run_spec, reason", [
    ({"entrypoint": "entry.py", "args": [], "seed": 1}, "four-field schema"),
    ("entry.py", "four-field schema"),
    ({"entrypoint": "entry.sh", "args": [], "seed": 1, "inputs": []}, "invalid recorded research"),
    ({"entrypoint": "entry.py", "args": [], "seed": -1, "inputs": []}, "invalid recorded research"),
    ({"entrypoint": "entry.py", "args": [], "seed": 2**32, "inputs": []}, "invalid recorded research"),
    ({"entrypoint": "entry.py", "args": [], "seed": 1.0, "inputs": []}, "invalid recorded research"),
    ({"entrypoint": "entry.py", "args": "--x", "seed": 1, "inputs": []}, "invalid recorded research"),
    ({"entrypoint": "entry.py", "args": [1], "seed": 1, "inputs": []}, "invalid recorded research"),
    ({"entrypoint": "entry.py", "args": [], "seed": 1, "inputs": {}}, "invalid recorded research"),
    ({"entrypoint": "entry.py", "args": [], "seed": 1, "inputs": [{"source": "a"}]},
     "input requires source and target"),
    ({"entrypoint": "entry.py", "args": [], "seed": 1, "inputs": ["a"]},
     "input requires source and target"),
])
def test_create_task_refuses_a_malformed_rerun_spec(audit_fixture, run_spec, reason):
    repo, _, _, spec, output = audit_fixture
    spec = _rerun_spec(spec)
    spec["run_spec"] = run_spec
    with pytest.raises(ValueError, match=reason):
        tasks.create_task(spec, repo, output)
    assert not output.exists()


def test_task_outputs_cannot_live_inside_a_declared_input(audit_fixture, tmp_path):
    repo, _, _, spec, _ = audit_fixture
    data = tmp_path / "data"
    data.mkdir()
    (data / "bars.csv").write_text("open_time_ms\n1700000000000\n")
    spec = _rerun_spec(spec, inputs=[{"source": str(data), "target": "bars"}])
    for output in (data, data / "tasks"):
        with pytest.raises(ValueError, match="task outputs cannot live inside declared inputs"):
            tasks.create_task(spec, repo, output)
    # Beside the input is fine.
    assert tasks.create_task(spec, repo, tmp_path / "tasks").exists()


def test_audit_outputs_cannot_live_inside_the_audited_run(audit_fixture):
    repo, run, _, spec, _ = audit_fixture
    for output in (run, run / "reviews"):
        with pytest.raises(ValueError, match="audit outputs cannot live inside the audited run"):
            tasks.create_task(spec, repo, output)


def test_an_audit_subject_reached_through_a_symlink_is_refused(audit_fixture):
    repo, run, _, spec, output = audit_fixture
    manifest = run / "manifest.json"
    manifest.rename(run / "real_manifest.json")
    manifest.symlink_to(run / "real_manifest.json")
    with pytest.raises(ValueError, match="evidence cannot follow symlinks"):
        tasks.create_task(spec, repo, output)


def test_an_audit_of_a_run_without_a_manifest_is_refused(audit_fixture):
    repo, run, _, spec, output = audit_fixture
    (run / "manifest.json").unlink()
    with pytest.raises(ValueError, match="missing evidence: manifest.json"):
        tasks.create_task(spec, repo, output)


# ── rerun launch guards ────────────────────────────────────────────────────────

def test_a_rerun_refuses_to_launch_after_head_moved(audit_fixture, monkeypatch):
    repo, _, _, spec, output = audit_fixture
    directory = tasks.create_task(_rerun_spec(spec), repo, output)
    _commit(repo, "later")
    monkeypatch.setattr(tasks, "run_recorded_script", lambda *a, **k: pytest.fail("must not launch"))
    attempt, receipt = tasks.run_task(directory)
    assert receipt["status"] == "failed"
    assert receipt["error"] == "ValueError: repository HEAD differs from frozen task"
    assert json.loads((attempt / "evaluation.json").read_text())["integrity"] == "incomplete"


def _pin_run_to_task(run, task):
    record = json.loads((run / "manifest.json").read_text())
    record.update(git_commit=task["git_commit"], inputs=[])
    record["worker"]["experiment"]["git_commit"] = task["git_commit"]
    (run / "manifest.json").write_text(json.dumps(record))


def test_docker_backend_launches_the_pinned_image_on_its_context(audit_fixture, monkeypatch):
    repo, run, _, spec, output = audit_fixture
    spec = _rerun_spec(spec)
    spec["execution"] = {"backend": "docker", "image": "research:latest", "context": "linux-box"}
    pinned = "sha256:" + "b" * 64
    monkeypatch.setattr("research_agent_harness.docker_runner.resolve_image", lambda image, context: pinned)
    directory = tasks.create_task(spec, repo, output)
    task = tasks.load_task(directory)
    _pin_run_to_task(run, task)
    launches = []

    def docker_launch(repository, run_spec, output_root, *, image, context, timeout_seconds, policy):
        launches.append(dict(repository=repository, image=image, context=context,
                             timeout=timeout_seconds, output_root=output_root))
        return run, "complete"

    monkeypatch.setattr("research_agent_harness.docker_runner.run_docker_recorded_script", docker_launch)
    monkeypatch.setattr(tasks, "run_recorded_script", lambda *a, **k: pytest.fail("macOS runner used"))
    attempt, receipt = tasks.run_task(directory)
    assert launches == [dict(repository=task["repo"], image=pinned, context="linux-box",
                             timeout=30, output_root=attempt / "runs")]
    assert receipt["status"] == "complete"
    assert json.loads((attempt / "evaluation.json").read_text())["integrity"] == "verified"


def test_a_launch_receipt_that_disagrees_with_the_task_fails_the_attempt(audit_fixture, monkeypatch):
    repo, run, _, spec, output = audit_fixture
    directory = tasks.create_task(_rerun_spec(spec), repo, output)
    task = tasks.load_task(directory)
    _pin_run_to_task(run, task)
    record = json.loads((run / "manifest.json").read_text())
    record["inputs"] = [{"source": "/elsewhere", "files": {".": "0" * 64}}]
    (run / "manifest.json").write_text(json.dumps(record))
    monkeypatch.setattr(tasks, "run_recorded_script", lambda *a, **k: (run, "complete"))
    attempt, receipt = tasks.run_task(directory)
    evaluation = json.loads((attempt / "evaluation.json").read_text())
    assert receipt["status"] == "failed"
    assert evaluation["integrity"] == "invalid"
    pin = [c for c in evaluation["checks"] if c["check"] == "frozen_task_inputs_and_commit"]
    assert pin == [{"check": "frozen_task_inputs_and_commit", "passed": False,
                    "detail": "task versus launch receipt"}]
    # Every other check passed: only the pin failed the attempt.
    assert all(c["passed"] for c in evaluation["checks"] if c is not pin[0])


# ── the trial registry ─────────────────────────────────────────────────────────

def test_every_rerun_attempt_is_a_trial_and_a_review_shows_its_siblings(audit_fixture, monkeypatch):
    """Many seeds and one cited result must not read as one trial.

    The family is the entry point and the input bytes, whatever the task, seed
    or args; every attempt of every task in it is listed beside the verdict.
    """
    repo, run, _, spec, output = audit_fixture
    first = tasks.create_task(_rerun_spec(spec, seed=1), repo, output)
    second = tasks.create_task(_rerun_spec(spec, seed=2), repo, output)
    other = tasks.create_task(_rerun_spec(spec, entrypoint="other.py"), repo, output)
    _pin_run_to_task(run, tasks.load_task(first))
    monkeypatch.setattr(tasks, "run_recorded_script", lambda *a, **k: (run, "complete"))
    attempts = [tasks.run_task(directory)[0] for directory in (first, second, second, other)]
    families = [json.loads((a / "attempt.json").read_text())["trial_family"] for a in attempts]
    assert families[0] == families[1] == families[2] != families[3]
    record = json.loads(tasks.add_review(first, attempts[0].name, review()).read_text())
    family = record["trial_family"]
    assert family["family"] == families[0] and family["trials"] == 3
    assert sorted((row["seed"], row["attempt_id"]) for row in family["attempts"]) == [
        (1, "attempt_001"), (2, "attempt_001"), (2, "attempt_002")]
    assert len(list((output / "trials" / families[3]).glob("*.json"))) == 1


def test_an_attempt_refused_before_launch_is_still_a_trial(audit_fixture, monkeypatch):
    repo, _, _, spec, output = audit_fixture
    directory = tasks.create_task(_rerun_spec(spec), repo, output)
    _commit(repo, "later")
    monkeypatch.setattr(tasks, "run_recorded_script", lambda *a, **k: pytest.fail("must not launch"))
    _, receipt = tasks.run_task(directory)
    assert receipt["status"] == "failed"
    assert len(list((output / "trials" / receipt["trial_family"]).glob("*.json"))) == 1


def test_an_attempt_that_cannot_be_recorded_does_not_run(audit_fixture, monkeypatch):
    repo, _, _, spec, output = audit_fixture
    directory = tasks.create_task(_rerun_spec(spec), repo, output)

    def unwritable(*args):
        raise OSError("registry is read-only")

    monkeypatch.setattr(tasks, "_record_trial", unwritable)
    monkeypatch.setattr(tasks, "run_recorded_script", lambda *a, **k: pytest.fail("must not launch"))
    _, receipt = tasks.run_task(directory)
    assert receipt["status"] == "failed" and "registry is read-only" in receipt["error"]


# ── add_review refusals ────────────────────────────────────────────────────────

@pytest.fixture
def attempted(audit_fixture):
    repo, _, _, spec, output = audit_fixture
    directory = tasks.create_task(spec, repo, output)
    attempt, _ = tasks.run_task(directory)
    return directory, attempt


@pytest.mark.parametrize("attempt_id", ["review_001", "attempt_001/x", "notes"])
def test_add_review_refuses_an_invalid_attempt_id(attempted, attempt_id):
    directory, _ = attempted
    with pytest.raises(ValueError, match="invalid attempt id"):
        tasks.add_review(directory, attempt_id, review())


@pytest.mark.parametrize("mutate, reason", [
    (lambda r: r.pop("summary"), "review requires reviewer, verdict, summary"),
    (lambda r: r.update(approved=True), "review requires reviewer, verdict, summary"),
    (lambda r: r.update(verdict="approved"), "invalid research verdict"),
    (lambda r: r.update(reviewer=" "), "reviewer must be nonempty"),
    (lambda r: r.update(summary=None), "summary must be nonempty"),
    (lambda r: r.update(human_corrections=-1), "human_corrections must be null or a nonnegative"),
    (lambda r: r.update(human_corrections=True), "human_corrections must be null or a nonnegative"),
    (lambda r: r.update(human_corrections=1.0), "human_corrections must be null or a nonnegative"),
    (lambda r: r.update(evidence=[]), "review must cite named evidence"),
    (lambda r: r.update(evidence="output/result.json"), "review must cite named evidence"),
    (lambda r: r.update(evidence=["output/result.json", 3]), "review must cite named evidence"),
])
def test_add_review_refuses_a_malformed_review(attempted, mutate, reason):
    directory, attempt = attempted
    body = review()
    mutate(body)
    with pytest.raises(ValueError, match=reason):
        tasks.add_review(directory, attempt.name, body)
    assert not (attempt / "reviews").exists()


def test_add_review_accepts_null_corrections(attempted):
    directory, attempt = attempted
    body = review()
    body["human_corrections"] = None
    assert json.loads(tasks.add_review(directory, attempt.name, body).read_text())[
        "human_corrections"] is None


def test_add_review_refuses_an_attempt_without_its_receipt(attempted):
    directory, attempt = attempted
    (attempt / "attempt.json").unlink()
    with pytest.raises(ValueError, match="missing evidence: attempt.json"):
        tasks.add_review(directory, attempt.name, review())


def test_add_review_refuses_an_attempt_from_another_task(attempted):
    directory, attempt = attempted
    receipt = json.loads((attempt / "attempt.json").read_text())
    receipt["task_id"] = "task_" + "0" * 32
    (attempt / "attempt.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="attempt does not belong to the frozen task"):
        tasks.add_review(directory, attempt.name, review())


# ── the lock ───────────────────────────────────────────────────────────────────

@pytest.mark.skipif(sys.platform == "win32", reason="POSIX flock; Windows locks through msvcrt")
def test_an_unexpected_lock_error_is_not_mistaken_for_contention(tmp_path, monkeypatch):
    import fcntl

    def broken(fd, op):
        raise OSError(errno.EBADF, "bad file descriptor")

    monkeypatch.setattr(fcntl, "flock", broken)
    with pytest.raises(OSError) as info:
        with tasks._locked(tmp_path):
            pass
    assert info.value.errno == errno.EBADF and not isinstance(info.value, ValueError)


class _WindowsOS:
    name = "nt"

    def __getattr__(self, attribute):
        return getattr(os, attribute)


def test_windows_lock_takes_and_releases_the_same_byte(tmp_path, monkeypatch):
    calls = []

    def locking(fd, mode, nbytes):
        calls.append((mode, nbytes, os.lseek(fd, 0, os.SEEK_CUR)))

    monkeypatch.setitem(__import__("sys").modules, "msvcrt",
                        SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=locking))
    monkeypatch.setattr(tasks, "os", _WindowsOS())
    with tasks._locked(tmp_path):
        assert calls == [(2, 1, 0)]
    assert calls == [(2, 1, 0), (0, 1, 0)]


def test_windows_lock_contention_is_reported_as_an_owned_task(tmp_path, monkeypatch):
    def locking(fd, mode, nbytes):
        raise OSError(errno.EACCES, "locked")

    monkeypatch.setitem(__import__("sys").modules, "msvcrt",
                        SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=locking))
    monkeypatch.setattr(tasks, "os", _WindowsOS())
    with pytest.raises(ValueError, match="another operation owns this task"):
        with tasks._locked(tmp_path):
            pytest.fail("the body must not run without the lock")
