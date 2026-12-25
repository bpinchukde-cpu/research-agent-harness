"""Research task tools for Claude, Codex and Cursor via the official MCP SDK (stdio)."""
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from research_agent_harness.configure_mcp import execution_configuration
from research_agent_harness.policy import DEFAULT_REFERENCE, load_policy
from research_agent_harness.task_service import TaskService

#: The server's name in the MCP handshake.
DEFAULT_NAME = "research-agent-harness"

CREATE_TASK = """Freeze a task using exactly these spec fields:
goal: nonempty string; kind: audit or rerun;
budget: {max_attempts: positive int, worker_timeout_seconds: positive number};
context_files: committed relative paths; completion_criteria: nonempty string list.
For audit add run_directory (absolute saved recorded-run path).
For rerun add run_spec: {entrypoint: relative .py path, args: string list,
seed: integer 0..2**32-1, inputs: [{source: absolute path, target: relative path}]},
and optionally files: [committed relative path], the committed files the run reads
beside its entrypoint. The policy may leave every other committed file out.
Inputs and old runs must stay inside operator-configured roots. Execution, the
policy, the max_attempts cap and the number of rerun tasks per UTC day are set by
the operator. Every rerun attempt is recorded in a trial registry keyed by
entrypoint and input bytes; reviews show all sibling trials.
Relative paths use forward slashes on every OS."""


def compact_snapshot(snapshot):
    """Keep task IDs/status readable even when frozen policies are very large."""
    task = snapshot["task"]
    task["context"] = {name: {"characters": len(content),
                             "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
                       for name, content in task["context"].items()}
    snapshot["context_reader"] = ("read_task_context(task_id, path, offset, limit); offsets count Unicode characters; "
                                  "line in place of offset starts at that line")
    return snapshot


def build_server(service, *, name=DEFAULT_NAME):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    # What the operator's policy refuses and asks for is part of the create_task contract.
    contract = load_policy(getattr(service, "policy", DEFAULT_REFERENCE)).description
    server = FastMCP(name, instructions=(
        "Create a frozen task, start it once using a unique launch_<32 hex> request ID, then poll get_task. "
        "Process completion, integrity, research verdict and admission are separate. "
        "Before you work on a task, read the files its reading list names, in order, with read_task_context, "
        "and then every frozen file they send you to for this task; the rest of the context is kept for the audit. "
        "Read a finished attempt's evidence by name with read_evidence, and cite it by name in reviews. "
        "Agents may record rejected, inconclusive or blocked_data; supported is the operator's. "
        "No tool admits a result anywhere."))

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False),
                 description=CREATE_TASK + ("\n" + contract if contract else ""))
    def create_task(spec: dict) -> dict[str, Any]:
        return compact_snapshot(service.create(spec))

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
    def start_task(task_id: str, request_id: str, session_id: str | None = None, model: str | None = None) -> dict[str, Any]:
        """Launch in the background. Reuse the same request_id after a client timeout; never invent success."""
        return service.start(task_id, request_id, session_id=session_id, model=model)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def get_task(task_id: str) -> dict[str, Any]:
        """Read the reading list, context hashes, launch status, attempts, evaluations and reviews;
        use read_task_context for policy text."""
        return compact_snapshot(service.show(task_id))

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def read_task_context(task_id: str, path: str, offset: int = 0, limit: int = 12000,
                          line: int | None = None) -> dict[str, Any]:
        """Read a frozen policy by its exact context path, at most 12000 Unicode characters. Follow next_offset until null.
        To read one clause of a long file, pass the clause's first line (counted from 1) as line, without offset,
        and a small limit."""
        return service.read_context(task_id, path, offset=offset, limit=limit, line=line)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def read_evidence(task_id: str, attempt_id: str, name: str, offset: int = 0, limit: int = 12000,
                      line: int | None = None) -> dict[str, Any]:
        """Read a text file that the attempt's evaluation names under artifacts, such as output/result.json or @manifest.
        Refused if its bytes changed since the evaluation. Paged like read_task_context."""
        return service.read_evidence(task_id, attempt_id, name, offset=offset, limit=limit, line=line)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False))
    def review_task(task_id: str, attempt_id: str, review: dict) -> dict[str, Any]:
        """Append a verdict; never grants admission. Review has exactly these fields:
        reviewer: nonempty author/session string; verdict: rejected, inconclusive
        or blocked_data (supported is recorded only by an operator outside MCP);
        summary: nonempty string; evidence: nonempty list of names from evaluation;
        human_corrections: nonnegative int or null.
        """
        return service.review(task_id, attempt_id, review)

    return server


def main(argv=None, *, policy=DEFAULT_REFERENCE, name=DEFAULT_NAME):
    """Serve over stdio; ``policy`` and ``name`` are the defaults a wrapper may set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, action="append", default=[])
    parser.add_argument("--run-root", type=Path, action="append", default=[])
    parser.add_argument("--backend", choices=["macos", "docker"])
    parser.add_argument("--image")
    parser.add_argument("--docker-context")
    parser.add_argument("--max-attempts", type=int, default=3, help="operator cap on a task's max_attempts")
    parser.add_argument("--max-reruns-per-day", type=int, default=10, help="operator cap on rerun tasks per UTC day")
    parser.add_argument("--docker-cpus", type=float, help="Docker worker CPUs (default 2)")
    parser.add_argument("--docker-memory-mib", type=int, help="Docker worker memory in MiB, no swap (default 4096)")
    parser.add_argument("--launch-prefix", default="[]",
                        help='JSON argv run in front of every detached launcher, e.g. ["nice", "-n", "19"]')
    parser.add_argument("--policy", default=policy, help="the operator's policy, package.module:ATTRIBUTE")
    parser.add_argument("--server-name", default=name, help="the server's name in the MCP handshake")
    args = parser.parse_args(argv)
    try:
        execution = execution_configuration(args.backend, args.image, args.docker_context,
                                            args.docker_cpus, args.docker_memory_mib)
        service = TaskService(args.repo, args.state_dir, data_roots=args.data_root, run_roots=args.run_root,
                              execution=execution, max_attempts=args.max_attempts,
                              max_reruns_per_day=args.max_reruns_per_day,
                              launch_prefix=json.loads(args.launch_prefix), policy=args.policy)
    except ValueError as exc:
        parser.error(str(exc))
    build_server(service, name=args.server_name).run(transport="stdio")


__all__ = [
    "CREATE_TASK",
    "DEFAULT_NAME",
    "build_server",
    "compact_snapshot",
    "main",
]


if __name__ == "__main__":
    main()
