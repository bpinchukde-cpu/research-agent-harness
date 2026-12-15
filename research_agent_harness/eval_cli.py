"""Prepare public dev packets, grade actual responses, or compare paired scores."""
import argparse
import json
from pathlib import Path

from research_agent_harness._atomic import write_json_atomic
from research_agent_harness.agent_eval import compare, load_dataset, prepare, score


def main(argv=None, *, dataset=None):
    """Run one command; a wrapper may set the default ``dataset``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=dataset, required=dataset is None)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("prepare")
    export.add_argument("directory", type=Path)
    export.add_argument("--model", required=True)
    export.add_argument("--context-variant", required=True)
    export.add_argument("--token-budget-per-case", type=int, required=True)
    grade = sub.add_parser("score")
    grade.add_argument("submission", type=Path)
    grade.add_argument("--output", type=Path, required=True)
    pair = sub.add_parser("compare")
    pair.add_argument("baseline", type=Path)
    pair.add_argument("candidate", type=Path)
    pair.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            print(prepare(load_dataset(args.dataset), args.directory, model=args.model,
                          context_variant=args.context_variant, token_budget_per_case=args.token_budget_per_case))
            return 0
        if args.output.exists():
            raise ValueError("output exists; choose a new path to retain comparison history")
        if args.command == "score":
            result = score(load_dataset(args.dataset), json.loads(args.submission.read_text(encoding="utf-8")))
        else:
            result = compare(json.loads(args.baseline.read_text(encoding="utf-8")), json.loads(args.candidate.read_text(encoding="utf-8")))
        write_json_atomic(args.output, result)
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"agent eval: {exc}\n")
    return 0


__all__ = [
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
