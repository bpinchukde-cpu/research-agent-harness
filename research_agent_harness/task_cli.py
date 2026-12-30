"""Create, run, inspect and review an offline research task; the operator's own tool."""
import argparse
import json
from pathlib import Path
import sys

from research_agent_harness._atomic import read_json
from research_agent_harness.agent_task import add_review, create_task, load_task, run_task
from research_agent_harness.policy import DEFAULT_REFERENCE
from research_agent_harness.task_service import recover_launch


def _person_confirms(attempt):
    """Ask at the terminal before ``supported`` is recorded.

    An agent's shell normally has no terminal, so it is refused. This stops a slip,
    not an agent that opens a pseudo-terminal or writes the state directory itself.
    """
    if not sys.stdin.isatty():
        return False
    print(f'Type {attempt} to record "supported" for it: ', end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip() == attempt


def main(argv=None, *, repo=None, policy=DEFAULT_REFERENCE):
    """Run one command; a wrapper may set the default ``repo`` and ``policy``."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("spec", type=Path)
    create.add_argument("--repo", type=Path, default=repo, required=repo is None)
    create.add_argument("--output-root", type=Path, default=Path("output/agent_tasks"))
    create.add_argument("--policy", default=policy, help="the operator's policy, package.module:ATTRIBUTE")
    run = sub.add_parser("run")
    run.add_argument("task", type=Path)
    run.add_argument("--session-id")
    run.add_argument("--model")
    review = sub.add_parser("review")
    review.add_argument("task", type=Path)
    review.add_argument("attempt")
    review.add_argument("file", type=Path)
    show = sub.add_parser("show")
    show.add_argument("task", type=Path)
    recover = sub.add_parser("recover-launch", help="mark an abandoned launch failed; never restart it")
    recover.add_argument("task", type=Path)
    recover.add_argument("request_id")
    recover.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            print(create_task(json.loads(args.spec.read_text(encoding="utf-8")), args.repo, args.output_root,
                              policy=args.policy))
        elif args.command == "run":
            attempt, receipt = run_task(args.task, session_id=args.session_id, model=args.model)
            print(json.dumps({"attempt": str(attempt), **receipt}, indent=2))
            return 0 if receipt["status"] == "complete" else 1
        elif args.command == "review":
            verdict = json.loads(args.file.read_text(encoding="utf-8"))
            if isinstance(verdict, dict) and verdict.get("verdict") == "supported" \
                    and not _person_confirms(args.attempt):
                raise ValueError("supported needs a person: run this command in a terminal and type the attempt's name")
            print(add_review(args.task, args.attempt, verdict))
        elif args.command == "recover-launch":
            print(json.dumps(recover_launch(args.task, args.request_id, reason=args.reason), indent=2))
        else:
            print(json.dumps({"task": load_task(args.task), "attempts": [
                read_json(p) for p in sorted(args.task.glob("attempt_*/attempt.json"))]}, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"research task: {exc}\n")
    return 0


__all__ = [
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
