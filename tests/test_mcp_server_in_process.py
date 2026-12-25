"""The research MCP server's tools, called in-process through FastMCP.

tests/test_research_mcp.py drives the server over stdio in a subprocess, which
coverage does not follow. Here the server that ``build_server`` returns is
called directly: each MCP tool must reach its TaskService method with the
caller's arguments, carry the annotations a client uses to decide what needs
confirmation, and hand out frozen policy text only through the paginated
reader, never inline in a snapshot. No model, no process, no network.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import pytest

from research_agent_harness import mcp_server as research_mcp

LAUNCH = "launch_" + "0" * 32


class Service:
    """Records every TaskService call; answers with canned snapshots."""

    def __init__(self):
        self.calls = []

    def _record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))

    def create(self, spec):
        self._record("create", spec)
        return {"task": {"id": "t1", "context": {"AGENTS.md": "policy text"}}}

    def start(self, task_id, request_id, **kwargs):
        self._record("start", task_id, request_id, **kwargs)
        return {"status": "started", "request_id": request_id}

    def show(self, task_id):
        self._record("show", task_id)
        return {"task": {"id": task_id, "context": {"b.md": ""}}, "attempts": []}

    def read_context(self, task_id, path, **kwargs):
        self._record("read_context", task_id, path, **kwargs)
        return {"text": "policy", "next_offset": None}

    def read_evidence(self, task_id, attempt_id, name, **kwargs):
        self._record("read_evidence", task_id, attempt_id, name, **kwargs)
        return {"text": "{}", "next_offset": None}

    def review(self, task_id, attempt_id, review):
        self._record("review", task_id, attempt_id, review)
        return {"reviews": 1}


def digest(text):
    return {"characters": len(text), "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


async def call(server, name, arguments):
    _, structured = await server.call_tool(name, arguments)
    return structured


def test_a_snapshot_carries_policy_sizes_and_digests_not_their_text():
    snapshot = {"task": {"id": "t", "context": {"a.md": "ünïcode", "b.md": ""}}, "status": "x"}

    compact = research_mcp.compact_snapshot(snapshot)

    assert compact["task"] == {"id": "t", "context": {"a.md": digest("ünïcode"),
                                                      "b.md": digest("")}}
    assert compact["task"]["context"]["a.md"]["characters"] == 7  # characters, not bytes
    assert compact["status"] == "x"
    assert compact["context_reader"].startswith("read_task_context(task_id, path, offset, limit)")


async def test_every_tool_reaches_its_service_method_with_the_callers_arguments():
    service = Service()
    server = research_mcp.build_server(service)
    review = {"reviewer": "s", "verdict": "inconclusive", "summary": "x", "evidence": ["e"],
              "human_corrections": None}

    created = await call(server, "create_task", {"spec": {"goal": "g"}})
    started = await call(server, "start_task", {"task_id": "t1", "request_id": LAUNCH,
                                                "session_id": "s1", "model": "m1"})
    await call(server, "start_task", {"task_id": "t1", "request_id": LAUNCH})
    shown = await call(server, "get_task", {"task_id": "t1"})
    page = await call(server, "read_task_context", {"task_id": "t1", "path": "AGENTS.md",
                                                    "offset": 12000, "limit": 500})
    await call(server, "read_task_context", {"task_id": "t1", "path": "AGENTS.md"})
    await call(server, "read_task_context", {"task_id": "t1", "path": "AGENTS.md", "line": 57, "limit": 900})
    evidence = await call(server, "read_evidence", {"task_id": "t1", "attempt_id": "attempt_1", "name": "output/r.json",
                                                    "limit": 40})
    reviewed = await call(server, "review_task", {"task_id": "t1", "attempt_id": "attempt_1",
                                                  "review": review})

    assert service.calls == [
        ("create", ({"goal": "g"},), {}),
        ("start", ("t1", LAUNCH), {"session_id": "s1", "model": "m1"}),
        ("start", ("t1", LAUNCH), {"session_id": None, "model": None}),
        ("show", ("t1",), {}),
        ("read_context", ("t1", "AGENTS.md"), {"offset": 12000, "limit": 500, "line": None}),
        ("read_context", ("t1", "AGENTS.md"), {"offset": 0, "limit": 12000, "line": None}),
        ("read_context", ("t1", "AGENTS.md"), {"offset": 0, "limit": 900, "line": 57}),
        ("read_evidence", ("t1", "attempt_1", "output/r.json"), {"offset": 0, "limit": 40, "line": None}),
        ("review", ("t1", "attempt_1", review), {}),
    ]
    # Snapshots are compacted; the launch, the page and the review pass through.
    assert created["task"]["context"] == {"AGENTS.md": digest("policy text")}
    assert shown["task"]["context"] == {"b.md": digest("")}
    assert "context_reader" in created and "context_reader" in shown
    assert started == {"status": "started", "request_id": LAUNCH}
    assert page == {"text": "policy", "next_offset": None}
    assert evidence == {"text": "{}", "next_offset": None}
    assert reviewed == {"reviews": 1}


async def test_annotations_mark_which_tools_write_and_which_only_read():
    server = research_mcp.build_server(Service())
    hints = {tool.name: tool.annotations for tool in await server.list_tools()}

    assert set(hints) == {"create_task", "start_task", "get_task", "read_task_context",
                          "read_evidence", "review_task"}
    for name in ("get_task", "read_task_context", "read_evidence"):
        assert hints[name].readOnlyHint is True
    for name in ("create_task", "start_task", "review_task"):
        assert (hints[name].readOnlyHint, hints[name].destructiveHint) == (False, False)
    assert hints["start_task"].idempotentHint is True  # retried with the same request ID
    assert "No tool admits a result anywhere." in server.instructions
    # An agent that reads only the handshake still learns where to start.
    assert "read the files its reading list names" in server.instructions


def test_main_serves_a_configured_task_service_over_stdio(monkeypatch, tmp_path):
    built, served = [], []

    class Server:
        def run(self, transport):
            served.append(transport)

    monkeypatch.setattr(research_mcp, "TaskService",
                        lambda *args, **kwargs: built.append((args, kwargs)) or "service")
    monkeypatch.setattr(research_mcp, "build_server",
                        lambda service, **_: built.append(service) or Server())
    monkeypatch.setattr(sys, "argv", [
        "research_mcp.py", "--repo", str(tmp_path), "--state-dir", str(tmp_path / "state"),
        "--data-root", "/d1", "--data-root", "/d2", "--run-root", "/r1", "--backend", "macos"])

    research_mcp.main()

    assert built == [((tmp_path, tmp_path / "state"),
                      {"data_roots": [Path("/d1"), Path("/d2")], "run_roots": [Path("/r1")],
                       "execution": {"backend": "macos"}, "max_attempts": 3,
                       "max_reruns_per_day": 10, "launch_prefix": [],
                       "policy": "research_agent_harness.policy:DEFAULT"}),
                     "service"]
    assert served == ["stdio"]


def test_main_passes_the_operator_caps_to_the_service(monkeypatch, tmp_path):
    built = []
    monkeypatch.setattr(research_mcp, "TaskService", lambda *args, **kwargs: built.append(kwargs) or "service")
    monkeypatch.setattr(research_mcp, "build_server", lambda service, **_: type("S", (), {"run": lambda self, transport: None})())
    monkeypatch.setattr(sys, "argv", [
        "research_mcp.py", "--repo", str(tmp_path), "--state-dir", str(tmp_path / "state"),
        "--backend", "macos", "--max-attempts", "5", "--max-reruns-per-day", "2"])

    research_mcp.main()

    assert built[0]["max_attempts"] == 5 and built[0]["max_reruns_per_day"] == 2


def test_main_passes_the_launch_prefix_and_the_docker_limits(monkeypatch, tmp_path):
    built = []
    monkeypatch.setattr(research_mcp, "TaskService", lambda *args, **kwargs: built.append(kwargs) or "service")
    monkeypatch.setattr(research_mcp, "build_server", lambda service, **_: type("S", (), {"run": lambda self, transport: None})())
    monkeypatch.setattr(sys, "argv", [
        "research_mcp.py", "--repo", str(tmp_path), "--state-dir", str(tmp_path / "state"),
        "--backend", "docker", "--image", "harness:local", "--docker-cpus", "1.5", "--docker-memory-mib", "2048",
        "--launch-prefix", '["nice", "-n", "19"]'])

    research_mcp.main()

    assert built[0]["launch_prefix"] == ["nice", "-n", "19"]
    assert built[0]["execution"] == {"backend": "docker", "image": "harness:local", "context": None,
                                     "cpus": 1.5, "memory_mib": 2048}


@pytest.mark.parametrize("extra,message", [
    (["--launch-prefix", "nice -n 19"], "Expecting value"),
    (["--docker-cpus", "0"], "--docker-cpus must be a finite positive number"),
    (["--docker-memory-mib", "0"], "--docker-memory-mib must be a positive integer"),
])
def test_an_invalid_launch_setting_is_a_usage_error(monkeypatch, tmp_path, capsys, extra, message):
    backend = ["--backend", "docker", "--image", "harness:local"] if extra[0].startswith("--docker") else ["--backend", "macos"]
    monkeypatch.setattr(sys, "argv", [
        "research_mcp.py", "--repo", str(tmp_path), "--state-dir", str(tmp_path / "state"), *backend, *extra])
    with pytest.raises(SystemExit) as done:
        research_mcp.main()
    assert done.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "state").exists()


def test_an_invalid_operator_cap_is_a_usage_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sys, "argv", [
        "research_mcp.py", "--repo", str(tmp_path), "--state-dir", str(tmp_path / "state"),
        "--backend", "macos", "--max-reruns-per-day", "0"])
    with pytest.raises(SystemExit) as done:
        research_mcp.main()
    assert done.value.code == 2
    assert "max_reruns_per_day must be a positive integer" in capsys.readouterr().err
    assert not (tmp_path / "state").exists()


def test_a_docker_backend_without_an_image_is_refused_before_any_service(monkeypatch, tmp_path,
                                                                         capsys):
    built = []
    monkeypatch.setattr(research_mcp, "TaskService", lambda *a, **k: built.append(a))
    monkeypatch.setattr(sys, "argv", ["research_mcp.py", "--repo", str(tmp_path), "--state-dir",
                                      str(tmp_path / "state"), "--backend", "docker"])
    with pytest.raises(SystemExit) as done:
        research_mcp.main()
    assert done.value.code == 2 and built == []
    assert "requires --image" in capsys.readouterr().err
