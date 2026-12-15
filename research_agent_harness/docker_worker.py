"""Inside the Linux container: attach immutable input snapshots, then use the existing worker."""
import json
import os
from pathlib import Path
import sys

from research_agent_harness._atomic import write_json_atomic
from research_agent_harness.recorded_runner import _inventory, _relative, _worker

#: The run volume's mount point in the worker container.
RUN_ROOT = "/run/research"


def main(commit):
    root = Path(RUN_ROOT)
    checkout = root / "checkout"
    spec = json.loads((root / "spec.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    checks = []
    for index, row in enumerate(manifest["inputs"]):
        source = Path("/inputs") / str(index)
        if _inventory(source) != row["files"]:
            raise ValueError("uploaded input does not match its frozen inventory")
        target = checkout / _relative(row["target"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source, target_is_directory=source.is_dir())
        checks.append({"target": row["target"], "files": row["files"]})
    write_json_atomic(root / "input_check.json", {"verified": True, "inputs": checks})
    os.chdir(checkout)
    return _worker(checkout, root, spec, commit)


__all__ = [
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
