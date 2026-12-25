"""A run's checkout holds the committed files the policy selects, and no other.

The default policy checks out the whole commit. A policy's ``checkout`` hook may
narrow it, so that a script cannot read a committed file its task never named.
``files`` of the run spec names the committed files a run needs beside what the
policy finds by itself.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from research_agent_harness import agent_task as tasks
from research_agent_harness import recorded_runner
from research_agent_harness.policy import DEFAULT, Policy
from research_agent_harness.recorded_runner import committed_files, run_recorded_script, select_checkout

COMMIT = {"entry.py": "pass\n", "config/run.yaml": "size: 1\n", "reports/table.csv": "a\n1\n",
          "policy.md": "Synthetic fixture only.\n"}


def _named_only(archive, entrypoint, files):
    return {entrypoint, *files}


#: Named as "test_checkout_selection:NARROW" by the tests below.
NARROW = Policy(name="narrow", checkout=_named_only)
NARROW_REFERENCE = "test_checkout_selection:NARROW"


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    for name, text in COMMIT.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "fixture"], cwd=root, check=True)
    return root


@pytest.fixture
def archive(repo):
    return subprocess.check_output(["git", "archive", "--format=tar", "HEAD"], cwd=repo)


def _run_spec(**changes):
    return {"entrypoint": "entry.py", "args": [], "seed": 1, "inputs": [], **changes}


def _task_spec(**run):
    return {"goal": "Rerun a fixture", "kind": "rerun",
            "budget": {"max_attempts": 1, "worker_timeout_seconds": 30},
            "context_files": ["policy.md"], "completion_criteria": ["the rerun completes"],
            "run_spec": _run_spec(**run)}


# ── the selection ───────────────────────────────────────────────────────────

def test_the_default_policy_checks_out_the_whole_commit(archive):
    assert select_checkout(DEFAULT, archive, "entry.py", ("config/run.yaml",)) == set(COMMIT)


def test_a_policy_narrows_the_checkout_to_what_it_returns(archive):
    assert select_checkout(NARROW, archive, "entry.py", ()) == {"entry.py"}
    assert select_checkout(NARROW, archive, "entry.py", ("config/run.yaml",)) == {"entry.py", "config/run.yaml"}


def test_a_named_file_the_commit_lacks_is_refused(repo, archive):
    (repo / "config/uncommitted.yaml").write_text("size: 2\n")
    with pytest.raises(ValueError, match=r"files must exist in the pinned commit: config/uncommitted\.yaml"):
        select_checkout(DEFAULT, archive, "entry.py", ("config/run.yaml", "config/uncommitted.yaml"))


@pytest.mark.parametrize("answer", [
    {"config/run.yaml"},                              # without the entry point
    {"entry.py"},                                     # without the named file
    {"entry.py", "config/run.yaml", "invented.py"},   # with a file the commit lacks
], ids=["no-entry-point", "no-named-file", "not-committed"])
def test_a_policy_that_answers_with_another_checkout_is_refused(archive, answer):
    policy = Policy(name="wrong", checkout=lambda archive, entrypoint, files: answer)
    with pytest.raises(ValueError, match="must hold the entry point and the named files, all committed"):
        select_checkout(policy, archive, "entry.py", ("config/run.yaml",))


def test_named_files_are_sorted_once_each_and_optional():
    assert committed_files(_run_spec()) == ()
    assert committed_files(_run_spec(files=["b.yaml", "a.yaml", "b.yaml"])) == ("a.yaml", "b.yaml")


@pytest.mark.parametrize("files", ["config/run.yaml", None, [1], {"config/run.yaml": 1}])
def test_files_that_are_not_a_list_of_paths_are_refused(files):
    with pytest.raises(ValueError, match="files must be a list of committed relative paths"):
        committed_files(_run_spec(files=files))


@pytest.mark.parametrize("name", ["../secret.yaml", "/etc/hosts", "a\\b.yaml", "."])
def test_a_named_file_shares_the_traversal_guard(name):
    with pytest.raises(ValueError, match="checkout paths must"):
        committed_files(_run_spec(files=[name]))


# ── a task ──────────────────────────────────────────────────────────────────

def test_a_task_freezes_the_files_it_names(repo, tmp_path):
    directory = tasks.create_task(_task_spec(files=["config/run.yaml"]), repo, tmp_path / "tasks",
                                  policy=NARROW_REFERENCE)
    assert tasks.load_task(directory)["spec"]["run_spec"]["files"] == ["config/run.yaml"]


@pytest.mark.parametrize("files, reason", [
    (["config/missing.yaml"], "files must exist in the pinned commit"),
    ("config/run.yaml", "files must be a list"),
])
def test_a_task_that_names_a_wrong_file_is_refused_before_it_is_frozen(repo, tmp_path, files, reason):
    with pytest.raises(ValueError, match=reason):
        tasks.create_task(_task_spec(files=files), repo, tmp_path / "tasks")
    assert not (tmp_path / "tasks").exists()


# ── a run ───────────────────────────────────────────────────────────────────

@pytest.fixture
def completed_worker(monkeypatch):
    def worker(command, **_kwargs):
        run_dir = Path(command[command.index("--worker") + 1])
        (run_dir / "worker.json").write_text(json.dumps({"status": "complete"}))
        return 0, None

    monkeypatch.setattr(recorded_runner, "_run_worker", worker)


def _files_under(root):
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS offline process fence")
@pytest.mark.parametrize("policy, files, expected", [
    ("research_agent_harness.policy:DEFAULT", None, set(COMMIT)),
    (NARROW_REFERENCE, None, {"entry.py"}),
    (NARROW_REFERENCE, ["config/run.yaml"], {"entry.py", "config/run.yaml"}),
], ids=["whole-commit", "narrow", "narrow-with-a-named-file"])
def test_the_checkout_on_disk_is_the_selection(repo, tmp_path, completed_worker, policy, files, expected):
    spec = _run_spec() if files is None else _run_spec(files=files)
    before = copy.deepcopy(spec)
    run_dir, status = run_recorded_script(repo, spec, tmp_path / "runs", policy=policy)
    assert status == "complete" and spec == before
    assert _files_under(run_dir / "checkout") == expected
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["checkout_files"] == len(expected)
    assert manifest["spec"]["files"] == (files or [])


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS offline process fence")
def test_an_input_may_take_the_path_of_a_committed_file_the_checkout_lacks(repo, tmp_path, completed_worker):
    """The way in for a table the repository tracks: declared, hashed and seen by ``check_inputs``."""
    source = tmp_path / "table.csv"
    source.write_text("a\n2\n")
    spec = _run_spec(inputs=[{"source": str(source), "target": "reports/table.csv"}])
    with pytest.raises(ValueError, match="would replace a tracked file"):
        run_recorded_script(repo, spec, tmp_path / "whole")
    run_dir, status = run_recorded_script(repo, spec, tmp_path / "runs", policy=NARROW_REFERENCE)
    assert status == "complete"
    assert (run_dir / "checkout/reports/table.csv").read_text() == "a\n2\n"


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS offline process fence")
def test_a_run_whose_files_are_refused_never_gets_a_directory(repo, tmp_path):
    with pytest.raises(ValueError, match="files must exist in the pinned commit"):
        run_recorded_script(repo, _run_spec(files=["missing.yaml"]), tmp_path / "runs")
    assert not (tmp_path / "runs").exists()
