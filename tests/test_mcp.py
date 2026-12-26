import asyncio
import contextlib
from datetime import timedelta
import json
import subprocess
import sys
import time
import tomllib
from uuid import uuid4

import pytest

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from research_agent_harness.task_service import TaskService, execute_launch, recover_launch
from research_agent_harness.agent_task import _locked, run_task
from research_agent_harness._atomic import write_json_atomic
from research_agent_harness.configure_mcp import configurations, execution_configuration
# Share the small saved-record fixture; no market data or model APIs involved.
from test_agent_task import audit_fixture as saved_audit_fixture
from harness_support import subprocess_env

#: How a client starts the server.
SERVER = ["-m", "research_agent_harness.mcp_server"]

audit_fixture = saved_audit_fixture

# A real stdio server answers in seconds. These deadlines turn a stuck protocol
# into a failed test instead of a suite that hangs until CI cancels the job.
REQUEST_DEADLINE = timedelta(seconds=60)
SESSION_DEADLINE_SECONDS = 180


@contextlib.asynccontextmanager
async def _server_deadline(tmp_path):
    """Yield a file for the server's stderr; a failure, a timeout included, carries what it says."""
    path = tmp_path / "server-stderr.log"
    with path.open("w", encoding="utf-8") as errlog:
        try:
            async with asyncio.timeout(SESSION_DEADLINE_SECONDS):
                yield errlog
        except BaseException as exc:
            errlog.flush()
            exc.add_note("server stderr:\n" + path.read_text(encoding="utf-8", errors="replace")[-4000:])
            raise


@pytest.mark.parametrize("platform,expected", [("darwin", "macos"), ("linux", "docker"), ("win32", "docker")])
def test_backend_defaults_are_shared_and_docker_requires_image(monkeypatch, platform, expected):
    monkeypatch.setattr("research_agent_harness.configure_mcp.sys.platform", platform)
    if expected == "docker":
        with pytest.raises(ValueError, match="requires --image"):
            execution_configuration()
        assert execution_configuration(image="harness:local")["backend"] == expected
    else:
        assert execution_configuration() == {"backend": expected}


def test_docker_limits_default_to_the_operator_defaults_and_are_emitted_only_when_named():
    assert execution_configuration("docker", "harness:local") == {
        "backend": "docker", "image": "harness:local", "context": None, "cpus": 2, "memory_mib": 4096}
    default = configurations("python", "server", "repo", "state", backend="docker", image="harness:local")
    named = configurations("python", "server", "repo", "state", backend="docker", image="harness:local",
                           cpus=1.5, memory_mib=2048)
    default_args = json.loads(default["claude.mcp.json"])["mcpServers"]["research_agent"]["args"]
    named_args = json.loads(named["claude.mcp.json"])["mcpServers"]["research_agent"]["args"]
    assert "--docker-cpus" not in default_args and "--docker-memory-mib" not in default_args
    assert named_args[-4:] == ["--docker-cpus", "1.5", "--docker-memory-mib", "2048"]


@pytest.mark.parametrize("options", [{"backend": "docker"}, {"backend": "docker", "image": " "},
                                    {"backend": "macos", "image": "ignored-image"},
                                    {"backend": "docker", "image": "image", "context": "--help"},
                                    {"backend": "macos", "cpus": 2}, {"backend": "macos", "memory_mib": 4096},
                                    {"backend": "docker", "image": "image", "cpus": 0},
                                    {"backend": "docker", "image": "image", "cpus": float("nan")},
                                    {"backend": "docker", "image": "image", "memory_mib": 0},
                                    {"backend": "docker", "image": "image", "memory_mib": 2.5}])
def test_invalid_backend_configuration_is_not_emitted(options):
    with pytest.raises(ValueError):
        configurations("python", "server", "repo", "state", **options)


@pytest.mark.parametrize("module", ["configure_mcp", "mcp_server"])
def test_docker_cli_rejects_missing_image_before_writing_state(tmp_path, module):
    args = ["--repo", str(tmp_path), "--state-dir", str(tmp_path / "state"), "--backend", "docker"]
    if module == "configure_mcp":
        args += ["--output-dir", str(tmp_path / "configs")]
    result = subprocess.run([sys.executable, "-m", "research_agent_harness." + module, *args],
                            capture_output=True, text=True, timeout=10, env=subprocess_env())
    assert result.returncode == 2 and "requires --image" in result.stderr
    assert not (tmp_path / "state").exists() and not (tmp_path / "configs").exists()


@pytest.mark.parametrize("prefix", ["/home/researcher", "/Users/Research Work", "C:\\Research Work"])
def test_all_three_configs_preserve_paths_and_arguments(prefix):
    configs = configurations(prefix + "/python", prefix + "/research_mcp.py", prefix, prefix + "/state",
                             backend="docker", image="harness:local")
    codex = tomllib.loads(configs["codex.config.toml"])["mcp_servers"]["research_agent"]
    for client in ("claude", "cursor"):
        entry = json.loads(configs[client + ".mcp.json"])["mcpServers"]["research_agent"]
        assert entry["command"] == codex["command"] == prefix + "/python"
        assert entry["args"] == codex["args"]
        assert entry["type"] == "stdio"


def test_service_refuses_unconfigured_paths_and_task_traversal(audit_fixture):
    repo, _, _, spec, output = audit_fixture
    service = TaskService(repo, output)
    with pytest.raises(ValueError, match="outside"):
        service.create(spec)
    for task in ("../repo", "task_../../escape", "C:\\outside", "task_" + "0" * 32):
        with pytest.raises(ValueError):
            service.show(task)


def test_detached_audit_survives_service_recreation_and_is_idempotent(audit_fixture):
    repo, run, _, spec, output = audit_fixture
    service = TaskService(repo, output, run_roots=[run])
    task_id = service.create(spec)["task_id"]
    request_id = "launch_" + uuid4().hex
    service.start(task_id, request_id)
    replacement = TaskService(repo, output, run_roots=[run])
    for _ in range(100):
        snapshot = replacement.show(task_id)
        if snapshot["launches"][0]["status"] in {"complete", "failed"}:
            break
        time.sleep(.05)
    assert snapshot["launches"][0]["status"] == "complete", snapshot
    assert replacement.start(task_id, request_id)["status"] == "complete"
    assert len(replacement.show(task_id)["attempts"]) == 1


def test_spawn_failure_is_visible_without_consuming_an_attempt(audit_fixture, monkeypatch):
    repo, run, _, spec, output = audit_fixture
    service = TaskService(repo, output, run_roots=[run])
    task_id = service.create(spec)["task_id"]

    def unavailable(*args, **kwargs):
        raise OSError("cannot start worker")

    monkeypatch.setattr(subprocess, "Popen", unavailable)
    result = service.start(task_id, "launch_" + uuid4().hex)
    assert result["status"] == "failed" and "cannot start" in result["error"]
    assert not service.show(task_id)["attempts"]


def test_same_launch_is_readable_while_worker_owns_task(audit_fixture):
    repo, run, _, spec, output = audit_fixture
    service = TaskService(repo, output, run_roots=[run])
    task_id = service.create(spec)["task_id"]
    request_id = "launch_" + uuid4().hex
    receipt = {"request_id": request_id, "status": "running"}
    write_json_atomic(output / task_id / (request_id + ".json"), receipt)
    with _locked(output / task_id):
        assert service.start(task_id, request_id) == receipt


def test_recovery_invalidates_queued_child_and_preserves_receipt(audit_fixture):
    repo, run, _, spec, output = audit_fixture
    service = TaskService(repo, output, run_roots=[run])
    task_id = service.create(spec)["task_id"]
    directory = output / task_id
    request_id = "launch_" + uuid4().hex
    old = {"request_id": request_id, "status": "queued", "session_id": None, "model": None, "launch_protocol": 2}
    write_json_atomic(directory / (request_id + ".json"), old)
    result = recover_launch(directory, request_id, reason="launcher stopped before spawn")
    assert result["status"] == "failed" and not result["requires_worker_cleanup"]
    assert result["recovery"]["previous_receipt"] == old
    assert service.start(task_id, request_id) == result
    assert recover_launch(directory, request_id, reason="repeated command") == result
    with pytest.raises(ValueError, match="claimed"):
        execute_launch(directory, request_id)
    assert not list(directory.glob("attempt_*"))


@pytest.mark.parametrize("lock_name", [".launch.lock", ".lock"])
def test_recovery_cannot_steal_live_launcher_or_direct_attempt(audit_fixture, lock_name):
    repo, run, _, spec, output = audit_fixture
    task_id = TaskService(repo, output, run_roots=[run]).create(spec)["task_id"]
    directory = output / task_id
    request_id = "launch_" + uuid4().hex
    old = {"status": "running", "launch_protocol": 2}
    write_json_atomic(directory / (request_id + ".json"), old)
    with _locked(directory, lock_name), pytest.raises(ValueError, match="owns"):
        recover_launch(directory, request_id, reason="must not steal")
    assert json.loads((directory / (request_id + ".json")).read_text()) == old


def test_abandoned_compute_is_quarantined_without_resetting_attempt_budget(audit_fixture):
    repo, _, _, spec, output = audit_fixture
    spec.pop("run_directory")
    spec.update(kind="rerun", run_spec={"entrypoint": "entry.py", "args": [], "seed": 1, "inputs": []})
    service = TaskService(repo, output)
    task_id = service.create(spec)["task_id"]
    directory = output / task_id
    attempt = directory / "attempt_001"
    attempt.mkdir()
    write_json_atomic(attempt / "attempt.json", {"status": "running", "admission_eligible": False})
    request_id = "launch_" + uuid4().hex
    write_json_atomic(directory / (request_id + ".json"), {"status": "running", "launch_protocol": 2})
    result = recover_launch(directory, request_id, reason="launcher killed; children may remain")
    assert result["requires_worker_cleanup"] and result["status"] == "failed"
    assert json.loads((attempt / "attempt.json").read_text())["status"] == "failed"
    assert len(list(directory.glob("attempt_*"))) == 1
    with pytest.raises(ValueError, match="quarantined"):
        service.start(task_id, "launch_" + uuid4().hex)
    with pytest.raises(ValueError, match="quarantined"):
        run_task(directory)


def test_legacy_running_receipt_cannot_be_recovered_without_lease(audit_fixture):
    repo, run, _, spec, output = audit_fixture
    task_id = TaskService(repo, output, run_roots=[run]).create(spec)["task_id"]
    directory = output / task_id
    request_id = "launch_" + uuid4().hex
    write_json_atomic(directory / (request_id + ".json"), {"status": "running"})
    with pytest.raises(ValueError, match="legacy"):
        recover_launch(directory, request_id, reason="legacy PID alone is insufficient")


def test_process_death_releases_launch_lease_for_explicit_recovery(audit_fixture, tmp_path):
    repo, run, _, spec, output = audit_fixture
    service = TaskService(repo, output, run_roots=[run])
    task_id = service.create(spec)["task_id"]
    directory = output / task_id
    request_id = "launch_" + uuid4().hex
    write_json_atomic(directory / (request_id + ".json"), {"status": "running", "launch_protocol": 2})
    ready = tmp_path / "ready"
    code = ("from pathlib import Path; import sys, time; from research_agent_harness.agent_task import _locked\n"
            "with _locked(Path(sys.argv[1]), '.launch.lock'):\n"
            "    Path(sys.argv[2]).write_text('ready')\n    time.sleep(60)\n")
    process = subprocess.Popen([sys.executable, "-c", code, str(directory), str(ready)], env=subprocess_env())
    try:
        for _ in range(100):
            if ready.exists():
                break
            time.sleep(.02)
        assert ready.exists()
        with pytest.raises(ValueError, match="owns"):
            recover_launch(directory, request_id, reason="live launcher must be protected")
    finally:
        process.kill()
        process.wait(timeout=10)
    recovered = recover_launch(directory, request_id, reason="synthetic launcher process killed")
    assert recovered["status"] == "failed" and not recovered["requires_worker_cleanup"]
    service.start(task_id, "launch_" + uuid4().hex)
    for _ in range(100):
        attempts = service.show(task_id)["attempts"]
        if attempts and attempts[0]["status"] == "complete":
            break
        time.sleep(.05)
    assert len(attempts) == 1 and attempts[0]["status"] == "complete"


@pytest.mark.asyncio
async def test_real_stdio_handshake_tools_background_audit_and_review(audit_fixture, tmp_path):
    repo, run, _, spec, output = audit_fixture
    params = StdioServerParameters(command=sys.executable, args=["-B", *SERVER, "--repo", str(repo),
                                   "--state-dir", str(output), "--run-root", str(run), "--backend", "macos"],
                                   env=subprocess_env({}))
    async with _server_deadline(tmp_path) as errlog, stdio_client(params, errlog=errlog) as streams:
        async with ClientSession(*streams, read_timeout_seconds=REQUEST_DEADLINE) as session:
            initialized = await session.initialize()
            assert initialized.serverInfo.name == "research-agent-harness"
            tools = await session.list_tools()
            assert {t.name for t in tools.tools} == {"create_task", "start_task", "get_task", "review_task",
                                                     "read_task_context", "read_evidence"}
            created = await session.call_tool("create_task", {"spec": spec})
            assert not created.isError, created
            task_id = created.structuredContent["task_id"]
            context = await session.call_tool("read_task_context", {"task_id": task_id, "path": "policy.md"})
            assert context.structuredContent["text"] == "Original policy"
            result = await session.call_tool("start_task", {"task_id": task_id, "request_id": "launch_" + uuid4().hex})
            assert not result.isError, result
            for _ in range(100):
                result = await session.call_tool("get_task", {"task_id": task_id})
                assert not result.isError, result
                snapshot = result.structuredContent
                if snapshot["launches"][0]["status"] in {"complete", "failed"}:
                    break
                await asyncio.sleep(.05)
            assert snapshot["launches"][0]["status"] == "complete", snapshot
            attempt = snapshot["attempts"][0]
            assert attempt["evaluation"]["integrity"] == "verified"
            result = await session.call_tool("read_evidence", {"task_id": task_id, "attempt_id": attempt["attempt_id"],
                                                               "name": "output/result.json"})
            assert json.loads(result.structuredContent["text"]) == {"hypothesis_supported": False}
            result = await session.call_tool("review_task", {"task_id": task_id, "attempt_id": attempt["attempt_id"],
                "review": {"reviewer": "protocol-test", "verdict": "rejected", "summary": "Valid negative fixture",
                           "evidence": ["output/result.json"], "human_corrections": 0}})
            assert not result.isError, result
            assert result.structuredContent["verdict"] == "rejected"
            assert result.structuredContent["admission_eligible"] is False


@pytest.mark.asyncio
async def test_large_frozen_policy_is_paged_without_hiding_task_identity(audit_fixture, tmp_path):
    repo, run, _, spec, output = audit_fixture
    policy = "Frozen rule — kept as written.\n" * 20000
    (repo / "policy.md").write_text(policy, encoding="utf-8")
    subprocess.run(["git", "add", "policy.md"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                    "commit", "-qm", "large policy"], cwd=repo, check=True)
    params = StdioServerParameters(command=sys.executable, args=["-B", *SERVER, "--repo", str(repo),
                                   "--state-dir", str(output), "--run-root", str(run), "--backend", "macos"],
                                   env=subprocess_env({}))
    async with _server_deadline(tmp_path) as errlog, stdio_client(params, errlog=errlog) as streams:
        async with ClientSession(*streams, read_timeout_seconds=REQUEST_DEADLINE) as session:
            await session.initialize()
            result = await session.call_tool("create_task", {"spec": spec})
            assert not result.isError
            assert len(json.dumps(result.structuredContent)) < 8000
            task_id = result.structuredContent["task_id"]
            assert result.structuredContent["task"]["context"]["policy.md"]["characters"] == len(policy)
            assert result.structuredContent["task"]["reading"] == ["policy.md"]
            (repo / "policy.md").write_text("changed working copy")
            parts, offset = [], 0
            while offset is not None:
                page = await session.call_tool("read_task_context", {"task_id": task_id, "path": "policy.md", "offset": offset})
                assert not page.isError
                data = page.structuredContent
                assert len(data["text"]) <= 12000
                parts.append(data["text"])
                offset = data["next_offset"]
            assert "".join(parts) == policy
            page = await session.call_tool("read_task_context", {"task_id": task_id, "path": "policy.md", "line": 20000})
            assert page.structuredContent["text"] == "Frozen rule — kept as written.\n"
            shown = await session.call_tool("get_task", {"task_id": task_id})
            assert len(json.dumps(shown.structuredContent)) < 8000
            for args in ({"path": "../policy.md"}, {"path": "policy.md", "offset": -1},
                         {"path": "policy.md", "limit": 12001},
                         {"path": "policy.md", "line": 20001}):
                invalid = await session.call_tool("read_task_context", {"task_id": task_id, **args})
                assert invalid.isError
