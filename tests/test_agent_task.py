import json
from pathlib import Path
import subprocess

import pytest

from research_agent_harness import agent_task as tasks
from research_agent_harness.policy import Policy
from research_agent_harness.provenance import full_sha256, source_tree_fingerprint


@pytest.fixture
def audit_fixture(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "policy.md").write_text("Original policy")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "fixture"], cwd=repo, check=True)
    run = tmp_path / "saved_run"
    checkout = run / "checkout"
    (checkout / "output").mkdir(parents=True)
    (checkout / "engine.py").write_text("VERSION = 1\n")
    artifact = checkout / "output/result.json"
    artifact.write_text('{"hypothesis_supported": false}')
    record = {"status": "complete", "exit_code": 0, "input_files_unchanged": True, "git_commit": "abc",
              "launcher_source": source_tree_fingerprint(checkout), "source_unchanged": True,
              "worker": {"status": "complete", "experiment": {"git_commit": "abc", **source_tree_fingerprint(checkout)}},
              "artifacts": {"output/result.json": full_sha256(artifact)}}
    (run / "manifest.json").write_text(json.dumps(record))
    spec = {"goal": "Audit a saved negative result", "kind": "audit", "run_directory": str(run),
            "budget": {"max_attempts": 2, "worker_timeout_seconds": 30},
            "context_files": ["policy.md"], "completion_criteria": ["Verify evidence and record a research verdict"]}
    return repo, run, artifact, spec, tmp_path / "tasks"


def make_task(fixture):
    repo, _, _, spec, output = fixture
    return tasks.create_task(spec, repo, output)


def review(verdict="rejected", evidence=None):
    return {"reviewer": "test operator", "verdict": verdict, "summary": "Evidence inspected",
            "evidence": evidence or ["output/result.json"], "human_corrections": 0}


def test_frozen_context_uses_commit_and_negative_result_is_valid(audit_fixture):
    repo, _, _, _, _ = audit_fixture
    (repo / "policy.md").write_text("Uncommitted new policy")
    directory = make_task(audit_fixture)
    task = tasks.load_task(directory)
    assert task["context"]["policy.md"] == "Original policy"
    attempt, receipt = tasks.run_task(directory, model="declared-model", session_id="session")
    assert receipt["status"] == "complete"
    assert receipt["cost"] is None and receipt["usage"] is None
    evaluation = json.loads((attempt / "evaluation.json").read_text())
    assert evaluation["integrity"] == "verified"
    assert evaluation["research_verdict"] == "pending"
    path = tasks.add_review(directory, attempt.name, review())
    verdict = json.loads(path.read_text())
    assert verdict["verdict"] == "rejected" and verdict["admission_eligible"] is False
    assert verdict["evidence"]["output/result.json"]["sha256"]


@pytest.mark.parametrize("mutation", ["artifact", "source", "manifest", "missing_checkout", "symlink"])
def test_corruption_invalidates_audit(audit_fixture, mutation):
    _, run, artifact, _, _ = audit_fixture
    directory = make_task(audit_fixture)
    if mutation == "artifact":
        artifact.write_text("changed")
    elif mutation == "source":
        (run / "checkout/engine.py").write_text("VERSION = 2\n")
    elif mutation == "manifest":
        (run / "manifest.json").write_text((run / "manifest.json").read_text() + "\n")
    elif mutation == "missing_checkout":
        (run / "checkout").rename(run / "old_checkout")
    else:
        artifact.rename(artifact.with_suffix(".old"))
        artifact.symlink_to(artifact.with_suffix(".old"))
    attempt, receipt = tasks.run_task(directory)
    assert receipt["status"] == "complete"  # Audit process completed; evidence did not pass.
    assert json.loads((attempt / "evaluation.json").read_text())["integrity"] == "invalid"
    with pytest.raises(ValueError, match="unverified"):
        tasks.add_review(directory, attempt.name, review("supported", ["@evaluation"]))


def test_review_rechecks_uncited_artifacts_and_source(audit_fixture):
    directory = make_task(audit_fixture)
    attempt, _ = tasks.run_task(directory)
    audit_fixture[2].write_text("changed after audit")
    with pytest.raises(ValueError, match="changed"):
        tasks.add_review(directory, attempt.name, review("supported", ["@evaluation"]))
    with pytest.raises(ValueError, match="changed evidence"):
        tasks.add_review(directory, attempt.name, review())


def test_review_requires_known_evidence_and_preserves_history(audit_fixture):
    directory = make_task(audit_fixture)
    attempt, _ = tasks.run_task(directory)
    with pytest.raises(ValueError, match="unknown"):
        tasks.add_review(directory, attempt.name, review(evidence=["invented.csv"]))
    first = tasks.add_review(directory, attempt.name, review())
    second = tasks.add_review(directory, attempt.name, review("inconclusive"))
    assert first.exists()
    assert first.name in json.loads(second.read_text())["supersedes"]


@pytest.mark.parametrize("change, detail", [
    (lambda record: record.pop("launcher_source"), "run predates the launcher-side source check"),
    (lambda record: record.update(source_unchanged=False), "launcher fingerprint before and after the run"),
    (lambda record: record["launcher_source"].update(source_sha256="0" * 64),
     "launcher fingerprint before and after the run"),
])
def test_only_the_launchers_own_fingerprint_binds_the_source(audit_fixture, change, detail):
    """The worker receipt is written by the code under test, so its agreement
    with the saved checkout proves nothing on its own. A run without the
    launcher's fingerprint is invalid, never verified on the worker's word."""
    _, run, _, _, _ = audit_fixture
    record = json.loads((run / "manifest.json").read_text())
    change(record)
    (run / "manifest.json").write_text(json.dumps(record))
    attempt, _ = tasks.run_task(make_task(audit_fixture))
    evaluation = json.loads((attempt / "evaluation.json").read_text())
    assert evaluation["integrity"] == "invalid"
    launcher = [c for c in evaluation["checks"] if c["check"] == "launcher_source_identity"]
    assert launcher == [{"check": "launcher_source_identity", "passed": False, "detail": detail}]
    assert all(c["passed"] for c in evaluation["checks"] if c is not launcher[0])


def test_the_session_that_ran_an_attempt_cannot_mark_it_supported(audit_fixture):
    directory = make_task(audit_fixture)
    attempt, _ = tasks.run_task(directory, session_id="session-7")
    own = {**review("supported", ["@evaluation"]), "reviewer": " Session-7 "}
    with pytest.raises(ValueError, match="cannot mark it supported"):
        tasks.add_review(directory, attempt.name, own)
    assert not (attempt / "reviews").exists()
    # The same session may still record a verdict that claims nothing.
    tasks.add_review(directory, attempt.name, {**review("rejected"), "reviewer": "session-7"})
    other = json.loads(tasks.add_review(directory, attempt.name, review("supported", ["@evaluation"])).read_text())
    assert other["verdict"] == "supported" and other["admission_eligible"] is False
    assert "trial_family" not in other  # an audit runs no code, so it is not a trial


def test_attempt_budget_and_exclusive_ownership(audit_fixture):
    directory = make_task(audit_fixture)
    with tasks._locked(directory), pytest.raises(ValueError, match="owns"):
        tasks.run_task(directory)
    first, _ = tasks.run_task(directory)
    second, receipt = tasks.run_task(directory)
    assert first != second and receipt["previous_attempt"] == first.name
    with pytest.raises(ValueError, match="budget exhausted"):
        tasks.run_task(directory)


def test_task_and_evaluation_mutation_are_rejected(audit_fixture):
    directory = make_task(audit_fixture)
    attempt, _ = tasks.run_task(directory)
    (attempt / "evaluation.json").write_text("{}")
    with pytest.raises(ValueError, match="evaluation changed"):
        tasks.add_review(directory, attempt.name, review())
    task = json.loads((directory / "task.json").read_text())
    task["spec"]["budget"]["max_attempts"] = 100
    (directory / "task.json").write_text(json.dumps(task))
    with pytest.raises(ValueError, match="task changed"):
        tasks.run_task(directory)


def test_input_change_fails_before_launch_and_consumes_attempt(audit_fixture, monkeypatch):
    repo, _, artifact, spec, output = audit_fixture
    del spec["run_directory"]
    artifact.write_text("open_time_ms\n1700000000000\n")  # a rerun input shows its time
    spec.update(kind="rerun", run_spec={"entrypoint": "entry.py", "args": [], "seed": 1,
                                      "inputs": [{"source": str(artifact), "target": "input.json"}]})
    directory = tasks.create_task(spec, repo, output)
    artifact.write_text("replaced data")
    monkeypatch.setattr(tasks, "run_recorded_script", lambda *a, **kw: pytest.fail("must not launch"))
    _, receipt = tasks.run_task(directory)
    assert receipt["status"] == "failed" and "input changed" in receipt["error"]


def test_task_metadata_stays_outside_runner_spec(audit_fixture, monkeypatch):
    repo, run, _, spec, output = audit_fixture
    del spec["run_directory"]
    spec.update(kind="rerun", run_spec={"entrypoint": "entry.py", "args": [], "seed": 1, "inputs": []})
    directory = tasks.create_task(spec, repo, output)
    task = tasks.load_task(directory)
    record = json.loads((run / "manifest.json").read_text())
    record.update(git_commit=task["git_commit"], inputs=[])
    record["worker"]["experiment"]["git_commit"] = task["git_commit"]
    (run / "manifest.json").write_text(json.dumps(record))

    def launch(repository, run_spec, output_root, *, timeout_seconds, policy):
        assert set(run_spec) == {"entrypoint", "args", "seed", "inputs"}
        assert timeout_seconds == 30 and Path(output_root).name == "runs"
        return run, "complete"

    monkeypatch.setattr(tasks, "run_recorded_script", launch)
    attempt, receipt = tasks.run_task(directory)
    assert receipt["status"] == "complete"
    assert json.loads((attempt / "evaluation.json").read_text())["integrity"] == "verified"


def test_interrupted_attempt_is_not_success(audit_fixture, monkeypatch):
    directory = make_task(audit_fixture)

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(tasks, "audit_run", interrupted)
    _, receipt = tasks.run_task(directory)
    assert receipt["status"] == "cancelled" and receipt["admission_eligible"] is False


def test_empty_context_cannot_freeze_a_policyless_task(audit_fixture):
    audit_fixture[3]["context_files"] = []
    with pytest.raises(ValueError, match="committed policies"):
        make_task(audit_fixture)


def _with_index(requested, tracked, read):
    """A test policy: every task also freezes the index and each file the index names."""
    names = set(requested) | {"index.md"}
    names.update(line.strip() for line in read("index.md").splitlines() if line.strip())
    return names


#: Named as "test_agent_task:INDEXED" by the tests below.
INDEXED = Policy(name="indexed", context=_with_index)


def _commit(repo, files, message):
    for name, content in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", message], cwd=repo, check=True)


def test_a_policy_widens_the_frozen_context_from_the_commit(audit_fixture):
    repo, _, _, spec, output = audit_fixture
    _commit(repo, {"index.md": "rules/a.md\n", "rules/a.md": "Committed rule"}, "index")
    (repo / "rules/a.md").write_text("Uncommitted weaker rule")
    task = tasks.load_task(tasks.create_task(spec, repo, output, policy="test_agent_task:INDEXED"))
    assert task["policy"] == "test_agent_task:INDEXED"
    assert task["context"] == {"policy.md": "Original policy", "index.md": "rules/a.md\n", "rules/a.md": "Committed rule"}
    assert sorted(task["spec"]["context_files"]) == ["index.md", "policy.md", "rules/a.md"]


def test_the_default_policy_sends_the_agent_to_every_frozen_file(audit_fixture):
    repo, _, _, spec, output = audit_fixture
    _commit(repo, {"b.md": "B", "a.md": "A"}, "more files")
    spec["context_files"] = ["policy.md", "b.md", "./a.md"]
    assert tasks.load_task(make_task(audit_fixture))["reading"] == ["a.md", "b.md", "policy.md"]


#: The index first, then what the task names; "index.md" twice, as a task that names it itself gives it.
READS_INDEX_FIRST = Policy(name="index-first", context=_with_index,
                           reading=lambda requested, frozen: ["index.md", *sorted(requested)])


@pytest.mark.parametrize("requested,expected", [(["policy.md"], ["index.md", "policy.md"]),
                                                (["policy.md", "index.md"], ["index.md", "policy.md"])])
def test_a_policy_shortens_what_the_agent_reads_and_not_what_the_task_freezes(audit_fixture, requested, expected):
    repo, _, _, spec, output = audit_fixture
    _commit(repo, {"index.md": "rules/a.md\n", "rules/a.md": "Committed rule"}, "index")
    spec["context_files"] = requested
    directory = tasks.create_task(spec, repo, output, policy="test_agent_task:READS_INDEX_FIRST")
    task = tasks.load_task(directory)
    assert task["reading"] == expected
    assert sorted(task["context"]) == ["index.md", "policy.md", "rules/a.md"]
    # The task's digest binds the list: an agent sent past a rule afterwards is visible.
    envelope = json.loads((directory / "task.json").read_text(encoding="utf-8"))
    envelope["reading"] = ["index.md"]
    (directory / "task.json").write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(ValueError, match="task changed after creation"):
        tasks.load_task(directory)


def _reads(answer):
    return Policy(name="reads", context=_with_index, reading=lambda requested, frozen: answer)


READS_NOTHING = _reads([])
READS_PAST_THE_TASK = _reads(["index.md"])
READS_UNFROZEN = _reads(["policy.md", "rules/b.md"])


@pytest.mark.parametrize("policy,requested", [("READS_NOTHING", []), ("READS_PAST_THE_TASK", ["policy.md"]),
                                              ("READS_UNFROZEN", ["policy.md"])])
def test_a_reading_list_that_hides_or_invents_a_file_refuses_the_task(audit_fixture, policy, requested):
    repo, _, _, spec, output = audit_fixture
    spec["context_files"] = requested
    _commit(repo, {"index.md": "rules/a.md\n", "rules/a.md": "A", "rules/b.md": "Committed, not frozen"}, "index")
    with pytest.raises(ValueError, match="reading list must hold the task's own context_files"):
        tasks.create_task(spec, repo, output, policy="test_agent_task:" + policy)
    assert not output.exists()


def test_a_policy_route_to_a_missing_file_fails_before_creating_task(audit_fixture):
    repo, _, _, spec, output = audit_fixture
    _commit(repo, {"index.md": "rules/missing.md\n"}, "broken route")
    with pytest.raises(ValueError, match="missing committed context"):
        tasks.create_task(spec, repo, output, policy="test_agent_task:INDEXED")
    assert not output.exists()


@pytest.mark.parametrize("reference", ["test_agent_task", "test_agent_task:missing", "json:dumps", "no_such:POLICY"])
def test_a_policy_that_cannot_load_refuses_the_task(audit_fixture, reference):
    repo, _, _, spec, output = audit_fixture
    with pytest.raises(ValueError, match="(?i)policy"):
        tasks.create_task(spec, repo, output, policy=reference)
    assert not output.exists()


def test_a_task_runs_under_the_policy_it_was_created_under(audit_fixture):
    repo, _, _, spec, output = audit_fixture
    _commit(repo, {"index.md": ""}, "empty index")
    directory = tasks.create_task(spec, repo, output, policy="test_agent_task:INDEXED")
    _attempt, receipt = tasks.run_task(directory)
    assert receipt["policy"] == "test_agent_task:INDEXED"


def test_a_task_without_a_recorded_policy_does_not_run(audit_fixture):
    directory = make_task(audit_fixture)
    task = json.loads((directory / "task.json").read_text())
    del task["policy"], task["task_sha256"]
    task["task_sha256"] = tasks._digest(task)
    (directory / "task.json").write_text(json.dumps(task))
    with pytest.raises(ValueError, match="predates harness policies"):
        tasks.run_task(directory)
    assert not list(directory.glob("attempt_*"))


@pytest.mark.parametrize("name", [".", "./", "../x", "/absolute", "C:/escape", "a\\b"])
def test_task_paths_share_the_runner_traversal_guard(audit_fixture, name):
    audit_fixture[3]["context_files"] = [name]
    with pytest.raises(ValueError):
        make_task(audit_fixture)


@pytest.mark.parametrize("changed", ["agent_task.py", "provenance.py", "recorded_runner.py", "policy-source"])
def test_the_receipt_binds_every_module_of_the_package_and_the_policy_sources(tmp_path, monkeypatch, changed):
    package = tmp_path / "research_agent_harness"
    package.mkdir()
    for path in Path(tasks.__file__).resolve().parent.glob("*.py"):
        (package / path.name).write_bytes(path.read_bytes())
    source = tmp_path / "rules.py"
    source.write_text("RULE = 1\n")
    monkeypatch.setattr(tasks, "__file__", str(package / "agent_task.py"))
    policy = Policy(name="bound", sources=(source,))
    before = tasks._harness_sha256(policy)
    target = source if changed == "policy-source" else package / changed
    target.write_bytes(target.read_bytes() + b"\n# changed\n")
    assert tasks._harness_sha256(policy) != before


def test_an_attempt_receipt_carries_the_binding(audit_fixture):
    attempt, receipt = tasks.run_task(make_task(audit_fixture))
    assert receipt["harness_sha256"] == tasks._harness_sha256(tasks.load_policy(receipt["policy"]))
    assert json.loads((attempt / "attempt.json").read_text())["harness_sha256"] == receipt["harness_sha256"]
