"""Agent-neutral task operations and detached launches on Windows, macOS and Linux.

Launch history is retained per caller-supplied request ID. Operator recovery
marks an abandoned launch failed; it never infers successful completion.

A rerun computes one at a time per state directory: a launch waits, still
queued, for the directory's compute lock before it claims its receipt. The
operator's ``launch_prefix`` (an argv such as a host-wide lock or a priority
wrapper) runs in front of every detached launcher; an agent cannot set it. So is
the ``policy``: tasks are created under the operator's policy and run under it.

The detached launcher is ``python -m research_agent_harness.task_service``; it
imports what this process imports, through ``PYTHONPATH``.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from research_agent_harness._atomic import write_json_atomic
from research_agent_harness.agent_task import (
    _assert_not_quarantined, _locked, _now, _read, add_review, create_task, load_task, run_task)
from research_agent_harness.policy import DEFAULT_REFERENCE, load_policy
from research_agent_harness.provenance import full_sha256

#: The largest evidence file an agent can page through; a larger table is the operator's to open.
MAX_EVIDENCE_BYTES = 16 << 20


def _identifier(value, prefix):
    if not isinstance(value, str) or not re.fullmatch(prefix + r"[a-f0-9]{32}", value):
        raise ValueError("invalid " + prefix.rstrip("_") + " id")
    return value


def _check_page(offset, limit, line):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 12000:
        raise ValueError("context page requires nonnegative offset and limit 1..12000")
    if line is not None and (type(line) is not int or line < 1 or offset):
        raise ValueError("line is a positive integer and takes the place of offset")


def _page(content, offset, limit, line):
    if line is not None:
        # Lines end at "\n" only, as editors and an index of line numbers count them.
        offset = sum(len(row) + 1 for row in content.split("\n")[:line - 1])
        if offset >= len(content):
            raise ValueError("line beyond the frozen context or evidence")
    if offset > len(content):
        raise ValueError("offset beyond the frozen context or evidence")
    end = min(offset + limit, len(content))
    return {"offset": offset, "next_offset": end if end < len(content) else None,
            "total_characters": len(content), "text": content[offset:end]}


class TaskService:
    """Restrict agent-selected paths to operator-configured roots and budgets."""

    def __init__(self, repo, state_dir, *, data_roots=(), run_roots=(), execution=None,
                 max_attempts=3, max_reruns_per_day=10, launch_prefix=(), policy=DEFAULT_REFERENCE):
        for name, value in (("max_attempts", max_attempts), ("max_reruns_per_day", max_reruns_per_day)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (not isinstance(launch_prefix, (list, tuple))
                or any(not isinstance(part, str) or not part for part in launch_prefix)
                or (launch_prefix and launch_prefix[0].startswith("-"))):
            raise ValueError("launch_prefix must be a list of nonempty strings that starts with a command")
        self.launch_prefix = list(launch_prefix)
        load_policy(policy)  # a policy that cannot load is refused before the service starts
        self.policy = policy
        self.repo = Path(repo).resolve(strict=True)
        self.state_dir = Path(state_dir).resolve()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.data_roots = [Path(p).resolve(strict=True) for p in data_roots]
        self.run_roots = [self.state_dir, *[Path(p).resolve(strict=True) for p in run_roots]]
        self.execution = execution or {"backend": "macos"}
        self.max_attempts = max_attempts
        self.max_reruns_per_day = max_reruns_per_day

    def _task(self, task_id):
        path = self.state_dir / _identifier(task_id, "task_")
        if path.is_symlink() or not path.is_dir():
            raise ValueError("task not found in configured state directory")
        load_task(path)
        return path

    @staticmethod
    def _allowed(value, roots):
        path = Path(value).expanduser().resolve(strict=True)
        if not any(path == root or root in path.parents for root in roots):
            raise ValueError("path is outside operator-configured roots")
        return str(path)

    def _reruns_today(self):
        today = datetime.now(timezone.utc).date().isoformat()
        count = 0
        for path in self.state_dir.glob("task_*/task.json"):
            task = _read(path)
            count += task["spec"]["kind"] == "rerun" and task["created_at"].startswith(today)
        return count

    @contextmanager
    def _rerun_slot(self):
        # Count and write under one lock, so concurrent calls cannot pass the cap
        # together; entered after every refusal of the spec, so a refused spec
        # leaves no lock file behind.
        with _locked(self.state_dir, ".create.lock", wait=True):
            if self._reruns_today() >= self.max_reruns_per_day:
                raise ValueError(f"operator cap of {self.max_reruns_per_day} rerun tasks per UTC day reached")
            yield

    def create(self, spec):
        spec = json.loads(json.dumps(spec, allow_nan=False))
        budget = spec.get("budget")
        if (isinstance(budget, dict) and type(budget.get("max_attempts")) is int
                and budget["max_attempts"] > self.max_attempts):
            raise ValueError(f"max_attempts exceeds the operator cap of {self.max_attempts}")
        if spec.get("kind") == "audit":
            spec["run_directory"] = self._allowed(spec["run_directory"], self.run_roots)
        elif spec.get("kind") == "rerun":
            if "execution" in spec and spec["execution"] != self.execution:
                raise ValueError("execution is selected by the operator, not by an agent")
            spec["execution"] = self.execution.copy()
            for row in spec["run_spec"]["inputs"]:
                row["source"] = self._allowed(row["source"], self.data_roots)
            path = create_task(spec, self.repo, self.state_dir, admit=self._rerun_slot, policy=self.policy)
            return {"task_id": path.name, "task": load_task(path)}
        path = create_task(spec, self.repo, self.state_dir, policy=self.policy)
        return {"task_id": path.name, "task": load_task(path)}

    def show(self, task_id):
        path = self._task(task_id)
        attempts = []
        for item in sorted(path.glob("attempt_*/attempt.json")):
            row = _read(item)
            evaluation = item.with_name("evaluation.json")
            row["evaluation"] = _read(evaluation) if evaluation.is_file() else None
            row["reviews"] = [_read(p) for p in sorted((item.parent / "reviews").glob("review_*.json"))]
            attempts.append(row)
        return {"task": load_task(path), "attempts": attempts,
                "launches": [_read(p) for p in sorted(path.glob("launch_*.json"))]}

    def read_context(self, task_id, name, *, offset=0, limit=12000, line=None):
        """One page of a frozen file, from a character ``offset`` or from the start of a 1-based ``line``."""
        _check_page(offset, limit, line)
        task = load_task(self._task(task_id))
        if name not in task["context"]:
            raise ValueError("path is not in frozen task context")
        return {"task_id": task_id, "path": name, "context_sha256": task["context_sha256"],
                **_page(task["context"][name], offset, limit, line)}

    def read_evidence(self, task_id, attempt_id, name, *, offset=0, limit=12000, line=None):
        """One page of a file an evaluation names, while its bytes are the ones the evaluation bound."""
        _check_page(offset, limit, line)
        if not isinstance(attempt_id, str) or not re.fullmatch(r"attempt_[0-9]{3,}", attempt_id):
            raise ValueError("invalid attempt id")
        attempt = self._task(task_id) / attempt_id
        if not (attempt / "evaluation.json").is_file():
            raise ValueError("attempt has no evaluation")
        if _read(attempt / "attempt.json").get("evaluation_sha256") != full_sha256(attempt / "evaluation.json"):
            raise ValueError("evaluation changed after attempt")
        row = _read(attempt / "evaluation.json").get("artifacts", {}).get(name)
        if row is None:
            raise ValueError("the evaluation names no such evidence")
        if Path(row["path"]).stat().st_size > MAX_EVIDENCE_BYTES:
            raise ValueError(f"evidence is larger than {MAX_EVIDENCE_BYTES} bytes")
        raw = Path(row["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("evidence changed since the evaluation")
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("evidence is not UTF-8 text") from exc
        return {"task_id": task_id, "attempt_id": attempt_id, "name": name, "sha256": row["sha256"],
                **_page(content, offset, limit, line)}

    def start(self, task_id, request_id, *, session_id=None, model=None):
        """Return promptly; repeat the same request ID to retrieve its receipt."""
        path = self._task(task_id)
        request_id = _identifier(request_id, "launch_")
        receipt_path = path / (request_id + ".json")
        if receipt_path.exists():
            return _read(receipt_path)
        with _locked(path, ".launch.lock"), _locked(path):
            if receipt_path.exists():
                return _read(receipt_path)
            _assert_not_quarantined(path)
            # Do not queue a second run while a previous launcher has not finished.
            if any(_read(p).get("status") in {"queued", "running"} for p in path.glob("launch_*.json")):
                raise ValueError("task already has an unfinished launch; inspect it before starting another")
            task = load_task(path)
            if len(list(path.glob("attempt_*"))) >= task["spec"]["budget"]["max_attempts"]:
                raise ValueError("attempt budget exhausted")
            record = {"request_id": request_id, "task_id": task_id, "status": "queued", "created_at": _now(),
                      "launch_protocol": 2,
                      "session_id": session_id, "model": model, "admission_eligible": False}
            write_json_atomic(receipt_path, record)
        # Do not keep the task lock while the child starts and acquires it.
        command = [*self.launch_prefix, sys.executable, "-P", "-m", "research_agent_harness.task_service",
                   str(path), request_id]
        options = {"start_new_session": True} if os.name != "nt" else {
            "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
        # The launcher imports this package and the task's policy from where this process
        # does; it works in the research repository, as a policy written for it expects.
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry)}
        try:
            with (path / (request_id + ".log")).open("wb") as log:
                process = subprocess.Popen(command, cwd=self.repo, stdin=subprocess.DEVNULL, env=env,
                                           stdout=log, stderr=log, **options)
            # Reap without blocking the protocol server or retaining subprocess pipes.
            from threading import Thread
            Thread(target=process.wait, daemon=True).start()
        except OSError as exc:
            with _locked(path):
                record = _read(receipt_path)
                if record["status"] == "queued":
                    record.update(status="failed", error=str(exc), ended_at=_now())
                    write_json_atomic(receipt_path, record)
        return _read(receipt_path)

    def review(self, task_id, attempt_id, review):
        if isinstance(review, dict) and review.get("verdict") == "supported":
            raise ValueError("supported is recorded by an operator with the task CLI's review, not by an agent")
        path = add_review(self._task(task_id), attempt_id, review)
        return _read(path)


def recover_launch(task_path, request_id, *, reason):
    """Operator-only recovery; never restart work or certify an orphaned run."""
    task_path = Path(task_path).resolve()
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("recovery requires an operator reason")
    receipt_path = task_path / (_identifier(request_id, "launch_") + ".json")
    # Lock order is shared with execute_launch. A live launcher keeps its lease
    # even between claiming the receipt and acquiring the calculation lock.
    with _locked(task_path, ".launch.lock"), _locked(task_path):
        task = load_task(task_path)
        record = _read(receipt_path)
        if record["status"] not in {"queued", "running"}:
            return record
        if record["status"] == "running" and record.get("launch_protocol") != 2:
            raise ValueError("legacy running launch has no ownership lease; manual worker inspection required")
        previous = dict(record)
        interrupted = []
        for path in sorted(task_path.glob("attempt_*/attempt.json")):
            attempt = _read(path)
            if attempt["status"] == "running":
                interrupted.append((path, attempt))
        record.update(status="failed", ended_at=_now(), error="abandoned launch; operator recovery",
                      recovery={"reason": reason, "previous_receipt": previous,
                                "attempts": [path.parent.name for path, _ in interrupted]},
                      requires_worker_cleanup=task["spec"]["kind"] == "rerun" and
                      (previous["status"] == "running" or bool(interrupted)))
        # Persist quarantine before touching attempts; interrupted recovery must
        # never turn an uncertain compute worker into a retryable launch.
        write_json_atomic(receipt_path, record)
        for path, attempt in interrupted:
            attempt.update(status="failed", ended_at=_now(), error="launcher abandoned; operator recovery",
                           recovery={"reason": reason, "previous_status": "running"})
            write_json_atomic(path, attempt)
        return record


def execute_launch(task_path, request_id):
    task_path = Path(task_path).resolve()
    # The OS releases this lease after process death; PIDs cannot safely prove
    # ownership because they may be reused. Recovery still quarantines compute
    # attempts whose children or remote containers could have survived.
    with _locked(task_path, ".launch.lock"):
        try:
            rerun = load_task(task_path)["spec"]["kind"] == "rerun"
        except (OSError, ValueError):
            rerun = True  # the launch below records why the task cannot be loaded
        if not rerun:
            return _execute_launch(task_path, request_id)
        # One rerun computes at a time per state directory; this launch waits
        # here still queued, and its own lease keeps recovery off it meanwhile.
        with _locked(task_path.parent, ".compute.lock", wait=True):
            return _execute_launch(task_path, request_id)


def _execute_launch(task_path, request_id):
    task_path = Path(task_path).resolve()
    receipt_path = task_path / (_identifier(request_id, "launch_") + ".json")
    # Only the detached child launched for a freshly reserved request may claim it.
    with _locked(task_path):
        record = _read(receipt_path)
        if record["status"] != "queued":
            raise ValueError("launch has already been claimed")
        record.update(status="running", pid=os.getpid(), started_at=_now())
        write_json_atomic(receipt_path, record)
    try:
        attempt, receipt = run_task(task_path, session_id=record["session_id"], model=record["model"])
        record.update(status=receipt["status"], attempt_id=attempt.name)
    except BaseException as exc:
        record.update(status="cancelled" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=f"{type(exc).__name__}: {exc}")
    record["ended_at"] = _now()
    write_json_atomic(receipt_path, record)
    return record


__all__ = [
    "TaskService",
    "execute_launch",
    "recover_launch",
]


def _main(argv):
    """The detached launcher: ``python -m research_agent_harness.task_service <task> <launch>``."""
    if len(argv) != 2:
        raise SystemExit("internal detached launcher: requires task directory and reserved launch ID")
    return 0 if execute_launch(argv[0], argv[1])["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
