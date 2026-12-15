import io
import json
import os
import subprocess
import tarfile

import pytest

from research_agent_harness.agent_task import audit_run
from research_agent_harness.agent_task import create_task, load_task, run_task
from research_agent_harness.docker_runner import _restore, resolve_image, run_docker_recorded_script
from test_recorded_runner import INPUT
from test_recorded_runner import repository as recorded_repository
from test_agent_task import audit_fixture as saved_audit_fixture

repository = recorded_repository
audit_fixture = saved_audit_fixture
IMAGE = os.environ.get("HARNESS_DOCKER_TEST_IMAGE")
docker_test = pytest.mark.skipif(not IMAGE, reason="set HARNESS_DOCKER_TEST_IMAGE for real Linux-container tests")


def _why(directory):
    """What a failed real-container run left: the launcher's error, the worker's record, stderr."""
    def read(name):
        path = directory / name
        return path.read_text(encoding="utf-8", errors="replace")[-4000:] if path.is_file() else None
    manifest = json.loads(read("manifest.json") or "{}")
    # Text, not a dict: pytest shortens a dict in an assertion message and cuts the engine's reason.
    return json.dumps({"status": manifest.get("status"), "error": manifest.get("error"),
                       "cleanup_errors": manifest.get("cleanup_errors"), "exit_code": manifest.get("exit_code"),
                       "source_unchanged": manifest.get("source_unchanged"),
                       "input_files_unchanged": manifest.get("input_files_unchanged"),
                       "worker": read("worker.json"), "stderr": read("stderr.log")}, indent=1)


def test_docker_task_pins_runtime_without_losing_frozen_context(audit_fixture, monkeypatch):
    repo, _, _, spec, output = audit_fixture
    spec.pop("run_directory")
    spec.update(kind="rerun", run_spec={"entrypoint": "job.py", "args": [], "seed": 0, "inputs": []},
                execution={"backend": "docker", "image": "research:latest", "context": "linux-server"})
    monkeypatch.setattr("research_agent_harness.docker_runner.resolve_image", lambda image, context: "sha256:" + "a" * 64)
    task = load_task(create_task(spec, repo, output))
    assert task["context"] == {"policy.md": "Original policy"}
    assert task["spec"]["execution"]["image"] == "sha256:" + "a" * 64


def _docker_spec(audit_fixture, **limits):
    repo, _, _, spec, output = audit_fixture
    spec.pop("run_directory")
    spec.update(kind="rerun", run_spec={"entrypoint": "job.py", "args": [], "seed": 0, "inputs": []},
                execution={"backend": "docker", "image": "research:latest", **limits})
    return repo, spec, output


def test_operator_limits_are_frozen_and_reach_the_container_runner(audit_fixture, monkeypatch):
    repo, spec, output = _docker_spec(audit_fixture, cpus=1.5, memory_mib=2048)
    monkeypatch.setattr("research_agent_harness.docker_runner.resolve_image", lambda image, context: "sha256:" + "a" * 64)
    task_dir = create_task(spec, repo, output)
    assert load_task(task_dir)["spec"]["execution"] == {"backend": "docker", "image": "sha256:" + "a" * 64,
                                                       "cpus": 1.5, "memory_mib": 2048}
    seen = {}

    def runner(repo, run_spec, runs, **options):
        seen.update(options)
        raise RuntimeError("stop after the call")

    monkeypatch.setattr("research_agent_harness.docker_runner.run_docker_recorded_script", runner)
    _attempt, receipt = run_task(task_dir)
    assert receipt["status"] == "failed" and "stop after the call" in receipt["error"]
    assert (seen["cpus"], seen["memory_mib"], seen["image"]) == (1.5, 2048, "sha256:" + "a" * 64)


@pytest.mark.parametrize("limits", [{"cpus": 0}, {"cpus": "2"}, {"memory_mib": 0}, {"memory_mib": 1.5},
                                    {"swap_mib": 1}])
def test_a_docker_limit_that_is_not_a_positive_number_freezes_nothing(audit_fixture, monkeypatch, limits):
    repo, spec, output = _docker_spec(audit_fixture, **limits)
    monkeypatch.setattr("research_agent_harness.docker_runner.resolve_image",
                        lambda image, context: pytest.fail("the engine was asked"))
    with pytest.raises(ValueError, match="docker"):
        create_task(spec, repo, output)
    assert not list(output.glob("task_*"))


def test_image_is_pinned_and_windows_container_is_rejected(monkeypatch):
    observed = []

    def inspect(command, **kwargs):
        observed.append(command)
        return subprocess.CompletedProcess(command, 0, json.dumps([{"Id": "sha256:" + "a" * 64, "Os": "linux"}]))

    monkeypatch.setattr(subprocess, "run", inspect)
    assert resolve_image("harness:local", "research-linux") == "sha256:" + "a" * 64
    assert observed[0][:3] == ["docker", "--context", "research-linux"]
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, '[{"Id":"sha256:abc","Os":"windows"}]'))
    with pytest.raises(ValueError, match="Linux image"):
        resolve_image("wrong-runtime")


def archive(path, rows):
    with tarfile.open(path, "w") as tar:
        for name, kind, data in rows:
            member = tarfile.TarInfo(name)
            if kind == "link":
                member.type = tarfile.SYMTYPE
                member.linkname = data
                tar.addfile(member)
            else:
                blob = data.encode()
                member.size = len(blob)
                tar.addfile(member, io.BytesIO(blob))


def test_restoring_container_outputs_skips_input_links_and_protects_host_receipt(tmp_path):
    saved = tmp_path / "result.tar"
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text("host receipt")
    archive(saved, [("./checkout/input.txt", "link", "/inputs/0"),
                    ("./checkout/output/result.txt", "file", "answer"),
                    ("./manifest.json", "file", "forged receipt")])
    assert _restore(saved, run, [{"target": "input.txt"}])
    assert not (run / "checkout/input.txt").exists()
    assert (run / "checkout/output/result.txt").read_text() == "answer"
    assert (run / "manifest.json").read_text() == "host receipt"


@pytest.mark.parametrize("name,kind,data", [
    ("../escape", "file", "bad"), ("checkout/output/link", "link", "/etc/passwd"),
    ("checkout/input.txt", "file", "replaced"), ("C:/escape", "file", "bad"),
])
def test_unsafe_archive_fails_closed(tmp_path, name, kind, data):
    saved = tmp_path / "result.tar"
    archive(saved, [(name, kind, data)])
    with pytest.raises(ValueError):
        _restore(saved, tmp_path / "run", [{"target": "input.txt"}])


@docker_test
def test_real_docker_run_keeps_provenance_and_repeatable_result(repository):
    repo, spec, output, source = repository
    first, status = run_docker_recorded_script(repo, spec, output, image=IMAGE, timeout_seconds=30)
    record = json.loads((first / "manifest.json").read_text())
    assert status == "complete", _why(first)
    assert audit_run(first)["integrity"] == "verified"
    second, status = run_docker_recorded_script(repo, spec, output, image=IMAGE, timeout_seconds=30)
    assert status == "complete"
    assert (first / "checkout/output/result.txt").read_bytes() == (second / "checkout/output/result.txt").read_bytes()
    assert record["execution"]["image"].startswith("sha256:")
    assert record["input_files_unchanged"] is True
    assert not record["cleanup_errors"] and source.read_text() == INPUT


@docker_test
@pytest.mark.parametrize("code", ["Path('input.txt').write_text('clobber')", "raise RuntimeError('calculation failed')",
                                 "import os; os._exit(0)", "Path('research/provenance.py').write_text('# changed')",
                                 "Path('input.txt').unlink(); Path('input.txt').write_text('different')",
                                 "import socket; socket.create_connection(('1.1.1.1',443),timeout=.2)"])
def test_real_docker_failure_and_readonly_inputs(repository, code):
    repo, spec, output, source = repository
    spec["args"] = [code]
    directory, status = run_docker_recorded_script(repo, spec, output, image=IMAGE, timeout_seconds=30)
    assert status == "failed", _why(directory)
    # The worker ran: an engine that refuses to start it leaves no exit code and fails too.
    assert json.loads((directory / "manifest.json").read_text())["exit_code"] is not None, _why(directory)
    assert source.read_text() == INPUT


@docker_test
def test_real_docker_timeout_stops_container(repository):
    repo, spec, output, _ = repository
    spec["args"] = ["import time; time.sleep(60)"]
    directory, status = run_docker_recorded_script(repo, spec, output, image=IMAGE, timeout_seconds=1)
    record = json.loads((directory / "manifest.json").read_text())
    assert status == "timed_out" and not record["cleanup_errors"], _why(directory)
    assert record["admission_eligible"] is False
