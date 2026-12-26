#!/bin/sh
# Freeze a toy task, rerun it offline, then change the input and watch the next run fail.
# Needs the research-task command on PATH. On macOS it uses sandbox-exec; with the name of
# a worker image, run.sh IMAGE, it uses Docker, which is the way to run it on Linux.
set -eu
execution=
if [ $# -gt 0 ]; then execution="\"execution\": {\"backend\": \"docker\", \"image\": \"$1\"},"; fi
here=$(cd "$(dirname "$0")" && pwd -P)
work=$(mktemp -d)
work=$(cd "$work" && pwd -P)
mkdir -p "$work/repo" "$work/frozen"
cp -R "$here/scripts" "$here/docs" "$work/repo/"
git -C "$work/repo" init -q
git -C "$work/repo" add -A
git -C "$work/repo" -c user.name=demo -c user.email=demo@example.com commit -qm "Toy example"
{ echo close; i=0; while [ $i -lt 200 ]; do echo $((100 + i % 7)); i=$((i + 1)); done; } > "$work/frozen/sample.csv"
cat > "$work/spec.json" <<JSON
{
  "goal": "Rerun the toy baseline on the frozen sample",
  "kind": "rerun", $execution
  "budget": {"max_attempts": 2, "worker_timeout_seconds": 60},
  "context_files": ["docs/method.md"],
  "completion_criteria": ["The rerun completes and its outputs match their hashes"],
  "run_spec": {
    "entrypoint": "scripts/baseline.py",
    "args": ["data/sample.csv"],
    "seed": 42,
    "inputs": [{"source": "$work/frozen/sample.csv", "target": "data/sample.csv"}]
  }
}
JSON
research-task create "$work/spec.json" --repo "$work/repo" --output-root "$work/tasks" > /dev/null
task=$(ls -d "$work"/tasks/task_*)
show() { printf '%s\n' "$1" | grep -E '"status"|"error"' || printf '%s\n' "$1"; }
stop() { echo "Unexpected: $1 Receipts: $task" >&2; exit 1; }
echo "1. First run:"
if first=$(research-task run "$task" 2>&1); then show "$first"; else show "$first"; stop "the first run should be complete."; fi
echo "999" >> "$work/frozen/sample.csv"
echo "2. Same task after the input file changed:"
if second=$(research-task run "$task" 2>&1); then show "$second"; stop "a changed input should stop the run."; fi
show "$second"
case $second in *"declared input changed"*) ;; *) stop "the run failed for another reason." ;; esac
echo "Receipts: $task"
