"""Version and isolate an unchanged entrypoint using macOS or a Linux Docker engine."""
import argparse
import json
from pathlib import Path
import sys

from research_agent_harness.policy import DEFAULT_REFERENCE
from research_agent_harness.recorded_runner import run_recorded_script


def main(argv=None, *, repo=None, policy=DEFAULT_REFERENCE):
    """Run one recorded script; a wrapper may set the default ``repo`` and ``policy``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--repo", type=Path, default=repo, required=repo is None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float)
    parser.add_argument("--backend", choices=["macos", "docker"], default="macos" if sys.platform == "darwin" else "docker")
    parser.add_argument("--image")
    parser.add_argument("--docker-context")
    parser.add_argument("--policy", default=policy, help="the operator's policy, package.module:ATTRIBUTE")
    args = parser.parse_args(argv)
    runner = run_recorded_script
    options = {"timeout_seconds": args.timeout_seconds, "policy": args.policy}
    if args.backend == "docker":
        from research_agent_harness.docker_runner import run_docker_recorded_script
        runner = run_docker_recorded_script
        options.update(image=args.image, context=args.docker_context)
    directory, status = runner(args.repo, json.loads(args.spec.read_text(encoding="utf-8")), args.output_root, **options)
    print(f"{status}: {directory}")
    return 0 if status == "complete" else 1


__all__ = [
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
