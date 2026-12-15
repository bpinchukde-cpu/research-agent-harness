"""Generate MCP config snippets from this host's paths; never overwrite user settings."""
import argparse
import json
from pathlib import Path
import sys


#: The worker container's limits when the operator names none.
DOCKER_CPUS, DOCKER_MEMORY_MIB = 2, 4096
#: The server's key in the generated client configurations.
DEFAULT_KEY = "research_agent"
#: How a client starts the server when no wrapper script is named.
MODULE_SERVER = ("-m", "research_agent_harness.mcp_server")


def execution_configuration(backend=None, image=None, context=None, cpus=None, memory_mib=None):
    if backend is None:
        backend = "macos" if sys.platform == "darwin" else "docker"
    if backend not in {"macos", "docker"}:
        raise ValueError("backend must be macos or docker")
    if backend == "macos":
        if image is not None or context is not None or cpus is not None or memory_mib is not None:
            raise ValueError("macos backend does not accept Docker image/context/limits")
        return {"backend": backend}
    cpus = DOCKER_CPUS if cpus is None else cpus
    memory_mib = DOCKER_MEMORY_MIB if memory_mib is None else memory_mib
    if type(cpus) not in (int, float) or not 0 < cpus < float("inf"):
        raise ValueError("--docker-cpus must be a finite positive number")
    if type(memory_mib) is not int or memory_mib < 1:
        raise ValueError("--docker-memory-mib must be a positive integer")
    if not isinstance(image, str) or not image.strip() or image.startswith("-"):
        raise ValueError("docker backend requires --image with a pre-provisioned Linux image")
    if context is not None and (not isinstance(context, str) or not context.strip() or context.startswith("-")):
        raise ValueError("invalid Docker context")
    return {"backend": backend, "image": image, "context": context, "cpus": cpus, "memory_mib": memory_mib}


def configurations(python, server, repo, state_dir, data_roots=(), run_roots=(), *, backend=None, image=None, context=None,
                   cpus=None, memory_mib=None, policy=None, key=DEFAULT_KEY):
    """Client configurations; ``server`` is a script path or the argv that follows ``python``."""
    execution = execution_configuration(backend, image, context, cpus, memory_mib)
    args = [str(server)] if isinstance(server, (str, Path)) else [str(part) for part in server]
    args += ["--repo", str(repo), "--state-dir", str(state_dir)]
    for root in data_roots:
        args += ["--data-root", str(root)]
    for root in run_roots:
        args += ["--run-root", str(root)]
    args += ["--backend", execution["backend"]]
    if image:
        args += ["--image", image]
    if context:
        args += ["--docker-context", context]
    if cpus is not None:
        args += ["--docker-cpus", str(cpus)]
    if memory_mib is not None:
        args += ["--docker-memory-mib", str(memory_mib)]
    if policy is not None:
        args += ["--policy", policy]
    entry = {"type": "stdio", "command": str(python), "args": args}
    json_config = json.dumps({"mcpServers": {key: entry}}, indent=2) + "\n"
    # JSON basic strings/arrays used here are also valid TOML strings/arrays.
    codex = (f"[mcp_servers.{key}]\n" + f"command = {json.dumps(str(python))}\n"
             + f"args = {json.dumps(args)}\nstartup_timeout_sec = 30\ntool_timeout_sec = 120\n")
    return {"claude.mcp.json": json_config, "cursor.mcp.json": json_config, "codex.config.toml": codex}


def main(argv=None, *, repo=None, server=MODULE_SERVER, key=DEFAULT_KEY):
    """Write the snippets; a wrapper may set the default ``repo``, the ``server`` argv and the ``key``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=repo, required=repo is None)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, action="append", default=[])
    parser.add_argument("--run-root", type=Path, action="append", default=[])
    parser.add_argument("--backend", choices=["macos", "docker"])
    parser.add_argument("--image")
    parser.add_argument("--docker-context")
    parser.add_argument("--docker-cpus", type=float, help=f"worker CPUs (default {DOCKER_CPUS})")
    parser.add_argument("--docker-memory-mib", type=int, help=f"worker memory, no swap (default {DOCKER_MEMORY_MIB})")
    parser.add_argument("--policy", help="the operator's policy, package.module:ATTRIBUTE (the server's default if omitted)")
    args = parser.parse_args(argv)
    try:
        configs = configurations(sys.executable, server, args.repo.resolve(),
                                 args.state_dir.resolve(), [p.resolve() for p in args.data_root],
                                 [p.resolve() for p in args.run_root], backend=args.backend, image=args.image, context=args.docker_context,
                                 cpus=args.docker_cpus, memory_mib=args.docker_memory_mib, policy=args.policy, key=key)
    except ValueError as exc:
        parser.error(str(exc))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, contents in configs.items():
        (args.output_dir / name).write_text(contents, encoding="utf-8")
    print(args.output_dir.resolve())


__all__ = [
    "DEFAULT_KEY",
    "MODULE_SERVER",
    "configurations",
    "execution_configuration",
    "main",
]


if __name__ == "__main__":
    main()
