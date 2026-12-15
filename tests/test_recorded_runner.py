import contextlib
import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from research_agent_harness.recorded_runner import run_recorded_script
from research_agent_harness import recorded_runner

INPUT = "open_time_ms,note\n1700000000000,known input\n"


pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS offline process fence")


@pytest.fixture
def repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "policy.md").write_text("Synthetic offline fixture only; no strategy admission.\n")
    (repo / "entry.py").write_text(
        "from pathlib import Path\nimport random, numpy as np, sys\n"
        "Path('output').mkdir(exist_ok=True)\n"
        "if len(sys.argv)>1: exec(sys.argv[1])\n"
        "Path('output/result.txt').write_text(str((random.random(), float(np.random.rand()), Path('input.txt').read_text())))\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "fixture"], cwd=repo, check=True)
    source = tmp_path / "data.txt"
    source.write_text(INPUT)
    spec = dict(entrypoint="entry.py", args=[], seed=42,
                inputs=[dict(source=str(source), target="input.txt")])
    return repo, spec, tmp_path / "runs", source


def test_legacy_entrypoint_has_unique_identity_full_inputs_and_repeatable_seed(repository):
    repo, spec, output, source = repository
    first, status = run_recorded_script(repo, spec, output)
    assert status == "complete", (first / "stderr.log").read_text()
    second, status = run_recorded_script(repo, spec, output)
    assert status == "complete" and first != second
    assert (first / "checkout/output/result.txt").read_bytes() == (second / "checkout/output/result.txt").read_bytes()
    record = json.loads((first / "manifest.json").read_text())
    assert record["inputs"][0]["files"]["."]
    assert record["artifacts"]["output/result.txt"]
    assert record["worker"]["experiment"]["git_commit"] == record["git_commit"]
    assert record["worker"]["experiment"]["native_extensions"]
    assert record["admission_eligible"] is False
    assert source.read_text() == INPUT
    assert not (repo / "output").exists()


@pytest.mark.parametrize("operation", ["write_original", "write_input", "undeclared_read", "network"])
def test_old_results_inputs_undeclared_reads_and_network_are_fenced(repository, operation):
    repo, spec, output, source = repository
    old = repo / "old-result.txt"
    old.write_text("preserve")
    code = {
        "write_original": f"Path({str(old)!r}).write_text('clobber')",
        "write_input": "Path('input.txt').write_text('clobber')",
        "undeclared_read": f"Path({str(old)!r}).read_text()",
        "network": "import socket; socket.create_connection(('127.0.0.1',9),timeout=.1)",
    }[operation]
    spec["args"] = [code]
    directory, status = run_recorded_script(repo, spec, output)
    assert status == "failed"
    assert old.read_text() == "preserve"
    assert source.read_text() == INPUT
    error = json.loads((directory / "worker.json").read_text())["error"]
    assert "PermissionError" in error


@pytest.mark.parametrize("code", ["raise RuntimeError('failed calculation')", "import os; os._exit(0)",
                                 "Path('entry.py').write_text('# changed')"])
def test_failure_early_exit_or_code_change_cannot_be_complete(repository, code):
    repo, spec, output, _ = repository
    spec["args"] = [code]
    directory, status = run_recorded_script(repo, spec, output)
    assert status == "failed"
    assert json.loads((directory / "manifest.json").read_text())["status"] == "failed"


def test_uncommitted_code_is_not_substituted_for_the_pinned_commit(repository):
    repo, spec, output, _ = repository
    (repo / "entry.py").write_text("raise RuntimeError('uncommitted')")
    directory, status = run_recorded_script(repo, spec, output)
    assert status == "complete"
    assert "uncommitted" not in (directory / "checkout/entry.py").read_text()


def test_replacing_the_local_input_link_invalidates_the_run(repository):
    repo, spec, output, source = repository
    spec["args"] = ["Path('input.txt').unlink(); Path('input.txt').write_text('different input')"]
    directory, status = run_recorded_script(repo, spec, output)
    assert status == "failed"
    assert source.read_text() == INPUT
    assert json.loads((directory / "manifest.json").read_text())["input_files_unchanged"] is False


def test_external_input_change_after_child_exit_invalidates_receipt(repository, monkeypatch):
    repo, spec, output, source = repository
    real_run = recorded_runner._run_worker

    def mutate(command, *args, **kwargs):
        result = real_run(command, *args, **kwargs)
        if command[0] == "/usr/bin/sandbox-exec":
            source.write_text("external mutation")
        return result

    monkeypatch.setattr(recorded_runner, "_run_worker", mutate)
    directory, status = run_recorded_script(repo, spec, output)
    assert status == "failed"
    assert json.loads((directory / "manifest.json").read_text())["worker"]["status"] == "complete"


@pytest.mark.parametrize("target", ["../escape", "/absolute", "entry.py"])
def test_inputs_cannot_escape_or_replace_tracked_code(repository, target):
    repo, spec, output, _ = repository
    spec["inputs"][0]["target"] = target
    with pytest.raises(ValueError):
        run_recorded_script(repo, spec, output)


def test_timeout_has_terminal_manifest_and_no_success(repository):
    repo, spec, output, _ = repository
    spec["args"] = ["import time; time.sleep(60)"]
    directory, status = run_recorded_script(repo, spec, output, timeout_seconds=1)
    record = json.loads((directory / "manifest.json").read_text())
    assert status == record["status"] == "timed_out"
    assert record["worker_timeout_seconds"] == 1
    assert record["exit_code"] != 0 and record["admission_eligible"] is False


@pytest.mark.parametrize("normal_exit", [False, True])
def test_worker_descendants_cannot_write_after_return(tmp_path, normal_exit):
    marker = tmp_path / "late-write"
    child = f"import time; from pathlib import Path; time.sleep(1.5); Path({str(marker)!r}).write_text('leaked')"
    parent = (f"import subprocess, sys, time; subprocess.Popen([sys.executable, '-c', {child!r}]); "
              + ("time.sleep(.1)" if normal_exit else "time.sleep(60)"))
    returncode, outcome = recorded_runner._run_worker([sys.executable, "-c", parent], timeout_seconds=.5)
    assert outcome == (None if normal_exit else "timed_out")
    assert returncode == 0 if normal_exit else returncode != 0
    time.sleep(1.7)
    assert not marker.exists()


def test_keyboard_interrupt_reaps_worker(monkeypatch):
    original = subprocess.Popen.wait
    processes = []

    def interrupt_once(process, *args, **kwargs):
        if not processes:
            processes.append(process)
            raise KeyboardInterrupt
        return original(process, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupt_once)
    code, outcome = recorded_runner._run_worker([sys.executable, "-c", "import time; time.sleep(60)"])
    assert code != 0 and outcome == "cancelled"
    with pytest.raises(ProcessLookupError):
        os.kill(processes[0].pid, 0)


class _Clock:
    """Stands in for ``time`` inside the runner: sleeping advances it, nothing waits."""

    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _killpg_answering(monkeypatch, *answers):
    """os.killpg answers in turn ("EPERM", "ESRCH", "EINVAL", "sent", "real"); the last repeats."""
    real, calls = os.killpg, []

    def killpg(pgid, sig):
        calls.append((pgid, sig))
        assert len(calls) < 10_000, "still retrying long past the deadline"
        answer = answers[min(len(calls), len(answers)) - 1]
        if answer == "EPERM":
            raise PermissionError(errno.EPERM, "Operation not permitted")
        if answer == "ESRCH":
            raise ProcessLookupError(errno.ESRCH, "No such process")
        if answer == "EINVAL":
            raise OSError(errno.EINVAL, "Invalid argument")
        if answer == "real":
            real(pgid, sig)

    monkeypatch.setattr(os, "killpg", killpg)
    return calls


def _late_writer(tmp_path):
    """A worker that exits once its grandchild runs; the grandchild writes a second later."""
    started, marker = tmp_path / "started", tmp_path / "late-write"
    child = (f"import time; from pathlib import Path; Path({str(started)!r}).write_text('up'); "
             f"time.sleep(1); Path({str(marker)!r}).write_text('leaked')")
    parent = (f"import subprocess, sys, time\nfrom pathlib import Path\n"
              f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
              f"for _ in range(1000):\n    if Path({str(started)!r}).exists(): break\n    time.sleep(.01)\n")
    return [sys.executable, "-c", parent], marker


@pytest.mark.parametrize("last", ["ESRCH", "sent"])
def test_an_empty_group_macos_still_tears_down_is_retried_until_it_is_gone(monkeypatch, last):
    """Measured 2026-10-10 (not reproducible on demand, so injected here): the group of
    a reaped sandbox-exec worker answered EPERM for up to about 0.1 s under load, then
    ESRCH. That EPERM failed the full-suite gate of #1391's trial."""
    clock = _Clock()
    monkeypatch.setattr(recorded_runner, "time", clock)
    calls = _killpg_answering(monkeypatch, "EPERM", "EPERM", last)
    assert recorded_runner._kill_worker_group(4242) is None
    assert calls == [(4242, signal.SIGKILL)] * 3
    assert clock.sleeps == [0.01, 0.01]


def test_eperm_that_outlasts_the_deadline_is_raised_not_taken_as_gone(monkeypatch):
    """A live member this user may not signal answers EPERM for as long as it lives."""
    clock = _Clock()
    monkeypatch.setattr(recorded_runner, "time", clock)
    calls = _killpg_answering(monkeypatch, "EPERM")
    with pytest.raises(PermissionError):
        recorded_runner._kill_worker_group(4242)
    assert len(calls) > 2 and clock.now >= 5.0
    with pytest.raises(PermissionError):
        recorded_runner._run_worker([sys.executable, "-c", "pass"])


def test_another_killpg_error_is_neither_retried_nor_hidden(monkeypatch):
    calls = _killpg_answering(monkeypatch, "EINVAL")
    with pytest.raises(OSError) as raised:
        recorded_runner._kill_worker_group(4242)
    assert raised.value.errno == errno.EINVAL and len(calls) == 1


def test_eperm_after_an_early_exit_still_records_the_run_as_failed(repository, monkeypatch):
    """The gate failure itself: killpg answered EPERM once the os._exit(0) worker was
    reaped, and the run raised PermissionError instead of recording its failure."""
    repo, spec, output, _ = repository
    spec["args"] = ["import os; os._exit(0)"]
    calls = _killpg_answering(monkeypatch, "EPERM", "real")
    directory, status = run_recorded_script(repo, spec, output)
    assert status == "failed" and len(calls) >= 2
    assert json.loads((directory / "manifest.json").read_text())["status"] == "failed"


def test_a_live_grandchild_is_still_killed_when_killpg_first_answers_eperm(tmp_path, monkeypatch):
    command, marker = _late_writer(tmp_path)
    calls = _killpg_answering(monkeypatch, "EPERM", "real")
    assert recorded_runner._run_worker(command) == (0, None)
    time.sleep(1.5)
    assert len(calls) >= 2 and not marker.exists()


def test_the_descendant_check_fails_if_the_group_kill_is_skipped(tmp_path, monkeypatch):
    """Mutant: with killpg a no-op the grandchild writes after the launcher returns, so
    a launcher that skipped the group kill would fail the descendant checks above."""
    command, marker = _late_writer(tmp_path)
    real = os.killpg
    calls = _killpg_answering(monkeypatch, "sent")
    try:
        assert recorded_runner._run_worker(command) == (0, None)
        deadline = time.monotonic() + 15
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.05)
        assert marker.exists() and calls
    finally:
        for pgid, _ in calls[:1]:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                real(pgid, signal.SIGKILL)


def test_task_can_run_existing_recorded_script_end_to_end(repository, tmp_path):
    from research_agent_harness.agent_task import create_task, run_task
    repo, spec, _, _ = repository
    task = create_task({"goal": "Execute deterministic fixture", "kind": "rerun", "run_spec": spec,
                       "context_files": ["policy.md"], "completion_criteria": ["Inspect recorded output"],
                       "budget": {"max_attempts": 1, "worker_timeout_seconds": 30}}, repo, tmp_path / "tasks")
    attempt, receipt = run_task(task)
    assert receipt["status"] == "complete", receipt
    evaluation = json.loads((attempt / "evaluation.json").read_text())
    assert evaluation["integrity"] == "verified", evaluation
    assert evaluation["research_verdict"] == "pending" and evaluation["admission_eligible"] is False


def test_a_forged_worker_receipt_cannot_verify_changed_code(repository, tmp_path):
    """End to end in the real fence: the entrypoint rewrites tracked code, writes
    the receipt the worker would write for the changed tree, and exits before
    the worker can. Before the launcher fingerprinted the source itself, this
    attempt was complete with integrity verified."""
    from research_agent_harness.agent_task import create_task, run_task
    repo, spec, _, _ = repository
    spec["args"] = [
        "import json, os\n"
        "from research_agent_harness.provenance import source_tree_fingerprint\n"
        "Path('entry.py').write_text('# changed')\n"
        "Path('output/forged.txt').write_text('forged')\n"
        "run = Path(os.environ['RESEARCH_AGENT_RUN_DIR'])\n"
        "commit = json.loads((run / 'manifest.json').read_text())['git_commit']\n"
        "(run / 'worker.json').write_text(json.dumps({'status': 'complete', 'error': None,\n"
        "    'experiment': {'git_commit': commit, **source_tree_fingerprint(Path.cwd())}}))\n"
        "os._exit(0)\n"]
    task = create_task({"goal": "Forge a receipt", "kind": "rerun", "run_spec": spec,
                       "context_files": ["policy.md"], "completion_criteria": ["Inspect recorded output"],
                       "budget": {"max_attempts": 1, "worker_timeout_seconds": 30}}, repo, tmp_path / "tasks")
    attempt, receipt = run_task(task)
    manifest = json.loads((Path(receipt["run_directory"]) / "manifest.json").read_text())
    assert manifest["exit_code"] == 0 and manifest["worker"]["status"] == "complete"
    assert manifest["source_unchanged"] is False
    assert receipt["status"] == "failed"
    assert json.loads((attempt / "evaluation.json").read_text())["integrity"] == "invalid"


def test_fence_blocks_undeclared_file_metadata(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    outside = tmp_path / "undeclared"
    outside.write_text("synthetic marker")
    profile = run / "sandbox.sb"
    profile.write_text(recorded_runner._profile(run, []))
    command = ["/usr/bin/sandbox-exec", "-f", str(profile), "/usr/bin/stat", str(outside)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0 and "Operation not permitted" in result.stderr


def test_fence_lists_an_ancestor_but_reads_no_other_file_in_it(tmp_path):
    """An ancestor of a root is open as a directory, so its names are visible;
    the README says so. A file beside the root stays unreadable."""
    run = tmp_path / "run"
    run.mkdir()
    (tmp_path / "sibling.txt").write_text("synthetic marker")
    profile = run / "sandbox.sb"
    profile.write_text(recorded_runner._profile(run, []))
    listing = subprocess.run(["/usr/bin/sandbox-exec", "-f", str(profile), "/bin/ls", str(tmp_path)],
                             capture_output=True, text=True, timeout=10)
    assert listing.returncode == 0 and "sibling.txt" in listing.stdout.split(), listing.stderr
    reading = subprocess.run(["/usr/bin/sandbox-exec", "-f", str(profile), "/bin/cat", str(tmp_path / "sibling.txt")],
                             capture_output=True, text=True, timeout=10)
    assert reading.returncode != 0 and "Operation not permitted" in reading.stderr


def test_fence_denies_security_service_lookup_without_reading_credentials(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    profile = run / "sandbox.sb"
    profile.write_text(recorded_runner._profile(run, []))
    # Query a Mach service port only. No keychain item, password or account data.
    probe = ("import ctypes; lib=ctypes.CDLL('/usr/lib/libSystem.B.dylib'); "
             "port=ctypes.c_uint.in_dll(lib, 'bootstrap_port'); out=ctypes.c_uint(); "
             "rc=lib.bootstrap_look_up(port, b'com.apple.securityd.xpc', ctypes.byref(out)); "
             "print(rc); raise SystemExit(0 if rc else 1)")
    result = subprocess.run(["/usr/bin/sandbox-exec", "-f", str(profile), sys.executable, "-c", probe],
                            cwd=run, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0 and int(result.stdout.strip()) != 0, result.stderr
    # Negative control: prove this endpoint exists and this exact denial depends
    # on our Mach restriction, rather than a missing service or broken probe.
    profile.write_text(profile.read_text().replace("(deny mach-lookup)\n", ""))
    control = subprocess.run(["/usr/bin/sandbox-exec", "-f", str(profile), sys.executable, "-c", probe],
                             cwd=run, capture_output=True, text=True, timeout=10)
    assert control.returncode == 1 and control.stdout.strip() == "0", control.stderr


def test_uncollectable_output_still_has_terminal_manifest(repository):
    repo, spec, output, _ = repository
    spec["args"] = ["Path('output/link').symlink_to('../entry.py')"]
    directory, status = run_recorded_script(repo, spec, output, timeout_seconds=10)
    record = json.loads((directory / "manifest.json").read_text())
    assert status == record["status"] == "failed"
    assert "symlink" in record["artifact_error"]
