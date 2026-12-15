"""What the recorded launcher refuses before it archives anything, and what the
worker inside the fence decides once it has run.

`tests/test_recorded_research_runner.py` drives the launcher end to end, so the
happy path and the fence are well covered. Two areas were not: the specification
validator, which is the only thing standing between a careless call and a run
nobody can reproduce, and ``_worker`` itself, which is invisible to coverage
because it executes in a separate sandboxed interpreter.

The validator matters because each refusal names a different way a recorded run
stops being a record. An overlapping input target means one snapshot silently
shadows another; a seed outside 32 bits means ``PYTHONHASHSEED`` cannot carry
it; outputs living inside an input snapshot means the run's own writes would be
hashed as if they were inputs. None of these fail loudly later — they produce a
manifest that looks complete.

``_worker`` matters for one line in particular: the comparison of the
fingerprint before and after the script ran. That is the check that catches a
script which edits the code it is running (`running-script-edits-reexecute`),
and it is the difference between "this result came from that commit" and "this
result came from something".
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from research_agent_harness import recorded_runner
from research_agent_harness.provenance import source_tree_fingerprint
from research_agent_harness.recorded_runner import run_recorded_script

INPUT = "open_time_ms,note\n1700000000000,known input\n"

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin", reason="macOS offline process fence"
)


@pytest.fixture
def stand(tmp_path):
    """The smallest committed repository the launcher will look at.

    Deliberately not the end-to-end fixture: every test here refuses before the
    worker is launched, so the repository only has to exist and hold the two
    files the launcher insists on finding in the pinned commit.
    """
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "entry.py").write_text("pass\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
         "commit", "-qm", "fixture"],
        cwd=repo, check=True,
    )
    source = tmp_path / "data.txt"
    source.write_text(INPUT)
    spec = dict(entrypoint="entry.py", args=[], seed=42,
                inputs=[dict(source=str(source), target="input.txt")])
    return repo, spec, tmp_path / "runs", source


# ── the timeout ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "timeout", [0, -1, -0.5, float("nan"), float("inf"), float("-inf"), "5", True]
)
def test_a_timeout_that_is_not_a_finite_positive_number_is_refused(stand, timeout):
    """A bad timeout is refused, never rounded into a usable one.

    ``inf`` and ``nan`` are the interesting members: both are floats, both pass
    a naive ``> 0`` or ``is not None`` check, and both would hand
    ``subprocess.wait`` a deadline that never arrives — a recorded run that
    hangs forever instead of producing a ``timed_out`` manifest. ``True`` is
    here because ``type(x) not in (int, float)`` is what rejects it; a bool
    would otherwise arm a one-second timeout.
    """
    repo, spec, output, _ = stand
    with pytest.raises(ValueError, match="timeout_seconds must be finite and positive"):
        run_recorded_script(repo, spec, output, timeout_seconds=timeout)


def test_a_finite_positive_timeout_and_none_both_pass_the_check(stand, monkeypatch):
    """The control: the refusal above must not be refusing everything.

    Both accepted values are carried past the timeout check and stopped at the
    next gate, which is asserted by the message they reach.
    """
    repo, spec, output, _ = stand
    monkeypatch.setattr(recorded_runner.sys, "platform", "linux")
    for timeout in (1, 0.5, None):
        with pytest.raises(RuntimeError, match="requires macOS sandbox-exec"):
            run_recorded_script(repo, spec, output, timeout_seconds=timeout)


# ── the platform ─────────────────────────────────────────────────────────────

def test_the_launcher_refuses_a_host_whose_fence_it_cannot_build(stand, monkeypatch):
    """No sandbox-exec, no run — the fence is not optional.

    Without the refusal the launcher would fall through to ``subprocess`` with
    no fence at all and produce a manifest claiming an offline, read-fenced run.
    """
    repo, spec, output, _ = stand
    monkeypatch.setattr(recorded_runner.sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="requires macOS sandbox-exec"):
        run_recorded_script(repo, spec, output)


# ── the specification ────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "spec",
    [
        {"entrypoint": "entry.py", "args": [], "seed": 1},
        {"entrypoint": "entry.py", "args": [], "seed": 1, "inputs": [], "extra": 1},
        {},
        [("entrypoint", "entry.py")],
        None,
    ],
)
def test_a_specification_that_is_not_exactly_the_four_keys_is_refused(stand, spec):
    """Exactly four keys, no more and no fewer.

    A missing ``inputs`` would be read as "no declared inputs" rather than as an
    omission, and an extra key would be silently dropped from the manifest — so
    the recorded spec and the spec the caller believed they ran would differ.
    """
    repo, _, output, _ = stand
    with pytest.raises(ValueError, match="entrypoint, args, seed and explicit inputs"):
        run_recorded_script(repo, spec, output)


@pytest.mark.parametrize(
    "change",
    [
        {"entrypoint": "entry.txt"},
        {"seed": 2**32},
        {"seed": -1},
        {"seed": 1.0},
        {"seed": True},
        {"args": "one"},
        {"args": [1]},
        {"args": [None]},
        {"inputs": {}},
    ],
)
def test_an_entrypoint_seed_or_argument_of_the_wrong_shape_is_refused(stand, change):
    """Each field carries a specific reproducibility duty.

    The seed becomes ``PYTHONHASHSEED``, which is a 32-bit unsigned value — a
    seed outside that range would be truncated by the environment rather than
    refused. The arguments become ``sys.argv``, which is a list of strings; a
    non-string would be stringified somewhere downstream and the recorded spec
    would no longer describe the command that ran.
    """
    repo, spec, output, _ = stand
    with pytest.raises(ValueError, match="invalid recorded research specification"):
        run_recorded_script(repo, {**spec, **change}, output)


@pytest.mark.parametrize(
    "entrypoint",
    ["/tmp/entry.py", "../entry.py", "", "C:/entry.py",
     "dir\\entry.py", "a:b.py", "a/../b.py"],
)
def test_an_entrypoint_that_is_not_a_portable_relative_path_is_refused(
    stand, entrypoint
):
    """The path is joined onto an archived checkout, so traversal is the risk.

    ``..`` would reach outside the snapshot, an absolute path would ignore it
    entirely, and a Windows-shaped path would mean something different on the
    host that replays the run.
    """
    repo, spec, output, _ = stand
    with pytest.raises(ValueError, match="portable relative POSIX|without traversal"):
        run_recorded_script(repo, {**spec, "entrypoint": entrypoint}, output)


def test_a_leading_dot_slash_is_normalised_rather_than_refused(stand):
    """``./entry.py`` is the same path, and ``Path`` drops the segment.

    Recorded as behaviour rather than assumed: the refusal above rejects a
    literal ``.`` part, and ``Path("./entry.py").parts`` has none. A reader
    scanning the guard could reasonably expect this one to raise.
    """
    repo, spec, output, _ = stand
    run_dir, status = run_recorded_script(
        repo, {**spec, "entrypoint": "./entry.py"}, output
    )
    assert json.loads((run_dir / "spec.json").read_text())["entrypoint"] == "entry.py"
    assert status in ("complete", "failed")


def test_an_input_row_needs_exactly_a_source_and_a_target(stand):
    """A half-specified input is not a declared input."""
    repo, spec, output, source = stand
    for row in (
        {"source": str(source)},
        {"target": "input.txt"},
        {"source": str(source), "target": "input.txt", "mode": "ro"},
    ):
        with pytest.raises(ValueError, match="inputs require exact source and target"):
            run_recorded_script(repo, {**spec, "inputs": [row]}, output)


def test_outputs_cannot_live_inside_a_snapshot_the_run_declares_as_input(stand):
    """An input that contains the run directory would hash the run's own writes.

    The inventory is taken before and after and compared; if the output root sat
    inside it, every run would report its inputs as changed — or, worse, a
    resumed run would read its own previous output as a declared input.
    """
    repo, spec, output, _ = stand
    output.mkdir(parents=True)
    for source in (output, output.parent):
        with pytest.raises(ValueError, match="outputs cannot live inside an input"):
            run_recorded_script(
                repo,
                {**spec, "inputs": [dict(source=str(source), target="input.txt")]},
                output,
            )


@pytest.mark.parametrize(
    "targets",
    [
        ("data", "data"),
        ("data", "data/inner.txt"),
        ("data/inner.txt", "data"),
    ],
)
def test_two_inputs_may_not_be_mounted_over_one_another(stand, tmp_path, targets):
    """Overlap means one snapshot shadows the other, silently.

    Both are recorded in the manifest with their hashes, so the receipt would
    claim two inputs were present while the checkout only ever saw one.
    """
    repo, spec, output, source = stand
    other = tmp_path / "second.txt"
    other.write_text("open_time_ms,note\n1700000000000,second input\n")
    inputs = [
        dict(source=str(source), target=targets[0]),
        dict(source=str(other), target=targets[1]),
    ]
    with pytest.raises(ValueError, match="input targets overlap"):
        run_recorded_script(repo, {**spec, "inputs": inputs}, output)


def test_an_entrypoint_absent_from_the_pinned_commit_is_refused(stand):
    """The commit is the authority, not the working tree.

    A file that exists on disk but was never committed would otherwise be
    archived away and the run would fail deep inside the fence, with a stack
    trace instead of a reason.
    """
    repo, spec, output, _ = stand
    (repo / "uncommitted.py").write_text("pass\n")
    with pytest.raises(ValueError, match="must exist in the pinned commit"):
        run_recorded_script(repo, {**spec, "entrypoint": "uncommitted.py"}, output)


def test_a_symlink_inside_the_pinned_commit_is_refused_rather_than_followed(
    stand, tmp_path
):
    """A committed symlink makes the archive's meaning depend on the host.

    ``extractall(filter="data")`` would refuse some of these on its own, but not
    all, and the point is to refuse BEFORE anything is written: an archive that
    carries a link is not a self-contained snapshot, whatever the link resolves
    to on this machine.
    """
    repo, spec, output, _ = stand
    (repo / "linked.py").symlink_to("entry.py")
    subprocess.run(["git", "add", "linked.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
         "commit", "-qm", "link"],
        cwd=repo, check=True,
    )
    with pytest.raises(ValueError, match="archive symlinks require an explicit"):
        run_recorded_script(repo, spec, output)


def test_an_input_may_not_replace_a_file_the_commit_already_tracks(stand):
    """A snapshot mounted over tracked code would run something else entirely."""
    repo, spec, output, source = stand
    with pytest.raises(ValueError, match="would replace a tracked file"):
        run_recorded_script(
            repo,
            {**spec, "inputs": [dict(source=str(source), target="entry.py")]},
            output,
        )


# ── the worker, called directly ──────────────────────────────────────────────

@pytest.fixture
def worker_stand(tmp_path, monkeypatch):
    """A checkout and a run directory that ``_worker`` can be pointed at.

    ``_worker`` normally runs in the fenced interpreter, which is why no test
    had ever entered it. Called here in process, it is still offline: it does
    nothing but execute the entrypoint and hash the tree around it.
    """
    monkeypatch.setattr(sys, "dont_write_bytecode", sys.dont_write_bytecode)
    run_dir = tmp_path / "run"
    workspace = run_dir / "checkout"
    workspace.mkdir(parents=True)
    # The launcher starts the worker with `cwd=workspace`; a relative write in
    # the entrypoint means the checkout, not wherever pytest happens to sit.
    monkeypatch.chdir(workspace)
    return workspace, run_dir


def _spec(entrypoint="entry.py", args=(), seed=7):
    return {"entrypoint": entrypoint, "args": list(args), "seed": seed}


def test_a_worker_whose_entrypoint_completes_writes_a_complete_receipt(worker_stand):
    """Return code 0, a receipt on disk, and ``sys.argv`` put back.

    The argv restoration is asserted because ``_worker`` rewrites it to the
    entrypoint's own command line; leaking that would corrupt whatever ran next
    in the same interpreter.
    """
    workspace, run_dir = worker_stand
    (workspace / "entry.py").write_text(
        "from pathlib import Path\nPath('made.txt').write_text('ok')\n"
    )
    before = list(sys.argv)
    assert recorded_runner._worker(workspace, run_dir, _spec(), "deadbeef") == 0
    assert sys.argv == before

    receipt = json.loads((run_dir / "worker.json").read_text())
    assert receipt["status"] == "complete"
    assert receipt["error"] is None
    assert receipt["experiment"]["git_commit"] == "deadbeef"


def test_a_clean_system_exit_is_completion_and_a_nonzero_one_is_not(worker_stand):
    """``SystemExit(0)`` and a bare ``sys.exit()`` are how scripts finish.

    Treating every ``SystemExit`` as failure would fail most legacy scripts;
    treating every one as success would record a script that exited 3 as a
    complete research run.
    """
    workspace, run_dir = worker_stand
    for code, expected in ((0, "complete"), (None, "complete"), (3, "failed")):
        (workspace / "entry.py").write_text(f"import sys\nsys.exit({code})\n")
        returned = recorded_runner._worker(workspace, run_dir, _spec(), "deadbeef")
        receipt = json.loads((run_dir / "worker.json").read_text())
        assert receipt["status"] == expected, code
        assert returned == (0 if expected == "complete" else 1)
        if expected == "failed":
            assert "entrypoint exited with 3" in receipt["error"]


def test_a_script_that_edits_the_code_it_is_running_cannot_be_complete(worker_stand):
    """The before/after fingerprint is what catches a self-modifying run.

    The entrypoint below succeeds on its own terms — no exception, no non-zero
    exit — and would be recorded as a complete run by any check that only looked
    at the exit path. What makes it a failure is that the source hash of the
    checkout is not the one the run started from, so the receipt cannot honestly
    name a commit.
    """
    workspace, run_dir = worker_stand
    (workspace / "entry.py").write_text(
        "from pathlib import Path\nPath('entry.py').write_text('pass\\n')\n"
    )
    assert recorded_runner._worker(workspace, run_dir, _spec(), "deadbeef") == 1
    receipt = json.loads((run_dir / "worker.json").read_text())
    assert receipt["status"] == "failed"
    assert receipt["error"] == "code or runtime changed during research"


def test_an_entrypoint_that_raises_is_recorded_with_its_traceback(worker_stand):
    """The receipt carries the traceback; the launcher never has to guess."""
    workspace, run_dir = worker_stand
    (workspace / "entry.py").write_text("raise KeyError('missing column')\n")
    assert recorded_runner._worker(workspace, run_dir, _spec(), "deadbeef") == 1
    receipt = json.loads((run_dir / "worker.json").read_text())
    assert receipt["status"] == "failed"
    assert "KeyError" in receipt["error"] and "missing column" in receipt["error"]


def test_the_arguments_reach_the_entrypoint_as_its_own_argv(worker_stand):
    """``args`` is the recorded command line, so it must arrive as ``argv[1:]``."""
    workspace, run_dir = worker_stand
    (workspace / "entry.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "Path('argv.json').write_text(repr(sys.argv[1:]))\n"
    )
    assert recorded_runner._worker(
        workspace, run_dir, _spec(args=["--fold", "2"]), "deadbeef"
    ) == 0
    assert (workspace / "argv.json").read_text() == repr(["--fold", "2"])


# ── the receipt the launcher reads back ──────────────────────────────────────

def _worker_that(action):
    """Replace the fenced worker with something that does `action` and exits 0."""
    def fake(command, *, timeout_seconds=None, **kwargs):
        run_dir = Path(command[command.index("--worker") + 1])
        action(run_dir)
        return 0, None
    return fake


def test_an_unreadable_worker_receipt_cannot_be_read_as_success(stand, monkeypatch):
    """Exit code 0 with a corrupt receipt is a failed run, not a complete one.

    The receipt is the worker's own account of what happened inside the fence;
    the exit code alone says only that the process ended. A manifest that took
    the exit code as the verdict would mark a run complete whose receipt nobody
    could read — and nothing downstream re-checks it.
    """
    repo, spec, output, _ = stand
    monkeypatch.setattr(
        recorded_runner, "_run_worker",
        _worker_that(lambda run_dir: (run_dir / "worker.json").write_text("{not json")),
    )
    run_dir, status = run_recorded_script(repo, spec, output)
    assert status == "failed"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["exit_code"] == 0
    assert manifest["worker"] == {"status": "failed",
                                  "error": "unreadable worker receipt"}
    assert manifest["admission_eligible"] is False


def test_a_forged_complete_receipt_cannot_hide_a_source_change(stand, monkeypatch):
    """The receipt is written inside the fence by the process that runs the
    entrypoint, so the entrypoint can write it too: here it rewrites tracked
    code and reports the changed tree as its own. The launcher's fingerprint,
    taken outside the fence, still sees the change."""
    repo, spec, output, _ = stand

    def forge(run_dir):
        checkout = run_dir / "checkout"
        (checkout / "entry.py").write_text("# rewritten during the run\n")
        commit = json.loads((run_dir / "manifest.json").read_text())["git_commit"]
        (run_dir / "worker.json").write_text(json.dumps(
            {"status": "complete", "error": None,
             "experiment": {"git_commit": commit, **source_tree_fingerprint(checkout)}}))

    monkeypatch.setattr(recorded_runner, "_run_worker", _worker_that(forge))
    run_dir, status = run_recorded_script(repo, spec, output)
    assert status == "failed"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["worker"]["status"] == "complete"
    assert manifest["source_unchanged"] is False
    assert manifest["launcher_source"]["source_files"] == 1


def test_a_run_that_leaves_the_source_alone_is_recorded_unchanged(stand, monkeypatch):
    repo, spec, output, _ = stand
    monkeypatch.setattr(recorded_runner, "_run_worker", _worker_that(
        lambda run_dir: (run_dir / "worker.json").write_text('{"status": "complete"}')))
    run_dir, status = run_recorded_script(repo, spec, output)
    assert status == "complete"
    assert json.loads((run_dir / "manifest.json").read_text())["source_unchanged"] is True


def test_a_missing_worker_receipt_is_an_empty_one_rather_than_a_crash(stand, monkeypatch):
    """No receipt at all is the other shape of the same fact."""
    repo, spec, output, _ = stand
    monkeypatch.setattr(recorded_runner, "_run_worker", _worker_that(lambda run_dir: None))
    run_dir, status = run_recorded_script(repo, spec, output)
    assert status == "failed"
    assert json.loads((run_dir / "manifest.json").read_text())["worker"] == {}


def test_an_input_that_vanishes_during_the_run_is_not_reported_unchanged(
    stand, monkeypatch
):
    """``_inventory`` raises on a missing input; the answer must be False.

    A declared input that disappeared mid-run cannot be hashed, and the honest
    reading of "cannot be checked" is "not verified" — never "unchanged". One
    value must not answer both questions.
    """
    repo, spec, output, source = stand
    monkeypatch.setattr(
        recorded_runner, "_run_worker",
        _worker_that(lambda run_dir: source.unlink()),
    )
    run_dir, status = run_recorded_script(repo, spec, output)
    assert status == "failed"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["input_files_unchanged"] is False


# ── the module's own entry point ─────────────────────────────────────────────

@pytest.mark.filterwarnings(
    "ignore:.*found in sys.modules after import of package.*:RuntimeWarning"
)
def test_the_module_run_as_a_script_refuses_any_other_command_line(monkeypatch):
    """``--worker <dir> <commit>`` is the only form; anything else is a misuse.

    The launcher is the supported caller, and the message says so. Without the
    refusal a stray invocation would fall through to ``_worker`` with whatever
    argv it had and write a receipt into a directory nobody declared.
    """
    import runpy

    for argv in (["research_agent_harness.recorded_runner"],
                 ["research_agent_harness.recorded_runner", "--worker", "one"],
                 ["research_agent_harness.recorded_runner", "run", "one", "two"],
                 ["research_agent_harness.recorded_runner", "--worker", "one", "two", "three"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit, match="internal worker"):
            runpy.run_module("research_agent_harness.recorded_runner", run_name="__main__")


@pytest.mark.filterwarnings(
    "ignore:.*found in sys.modules after import of package.*:RuntimeWarning"
)
def test_the_module_run_as_a_script_works_the_run_directory_it_is_given(
    tmp_path, monkeypatch
):
    """The supported form reads the spec from the directory and exits on status.

    This is the seam between the launcher and the fenced interpreter: the
    launcher passes a directory and a commit, and everything else — entrypoint,
    args, seed — is read back from the spec it already wrote there. A mismatch
    here would run a different script than the manifest records.
    """
    import runpy

    run_dir = tmp_path / "run"
    workspace = run_dir / "checkout"
    workspace.mkdir(parents=True)
    (workspace / "entry.py").write_text(
        "from pathlib import Path\nPath('ran.txt').write_text('yes')\n"
    )
    (run_dir / "spec.json").write_text(json.dumps(_spec()))
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(
        sys, "argv", ["research_agent_harness.recorded_runner", "--worker", str(run_dir), "cafe"]
    )
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("research_agent_harness.recorded_runner", run_name="__main__")
    assert exit_info.value.code == 0
    assert (workspace / "ran.txt").read_text() == "yes"
    assert json.loads((run_dir / "worker.json").read_text())["experiment"][
        "git_commit"] == "cafe"
