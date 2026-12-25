"""Frozen tasks, attempts and reviews around the recorded runners; never an admission decision.

A task freezes its goal, budget, committed context and inputs at creation, under
an operator-chosen policy (``research_agent_harness.policy``). An attempt runs it
once and audits the run's receipt and bytes; a review attaches an attributed
verdict that cites named evidence. Process completion, evidence integrity and
the research verdict stay separate, and nothing here admits a result anywhere.
"""
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

from research_agent_harness._atomic import write_json_atomic
from research_agent_harness.policy import DEFAULT_REFERENCE, load_policy
from research_agent_harness.provenance import full_sha256, source_tree_fingerprint
from research_agent_harness.recorded_runner import (_inventory, _relative, committed_files, run_recorded_script,
                                                    select_checkout)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _harness_sha256(policy):
    """Bind this package's modules and the files the policy names."""
    files = {path.name: full_sha256(path) for path in sorted(Path(__file__).resolve().parent.glob("*.py"))}
    files.update({"policy:" + Path(path).as_posix(): full_sha256(path) for path in policy.sources})
    return _digest(files)


def _assert_not_quarantined(directory):
    if any(_read(p).get("requires_worker_cleanup") for p in directory.glob("launch_*.json")):
        raise ValueError("task quarantined: inspect orphan workers/containers before creating a revised task")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _git(repo, *args, **options):
    # stdin is closed: in the stdio MCP server it is the protocol pipe, and on
    # Windows a git child stalls on a pipe the server is reading (harness CI run 4).
    return subprocess.check_output(["git", *args], cwd=repo, stdin=subprocess.DEVNULL, **options)


def _commit(repo):
    return _git(repo, "rev-parse", "HEAD", text=True).strip()


def _freeze_context(repo, commit, requested, policy):
    """Snapshot the committed files the policy names, and the ones among them an agent reads first."""
    requested = {_relative(name).as_posix() for name in requested}
    tracked = set(_git(repo, "ls-tree", "-rz", "--name-only", commit).decode().split("\0"))
    tracked.discard("")
    names = set(policy.context(frozenset(requested), frozenset(tracked),
                               lambda name: _git(repo, "show", f"{commit}:{name}").decode()))
    if not names:
        raise ValueError("context_files must include committed policies")
    missing = names - tracked
    if missing:
        raise ValueError("missing committed context: " + ", ".join(sorted(missing)))
    reading = list(dict.fromkeys(policy.reading(frozenset(requested), frozenset(names))))
    if not reading or set(reading) - names or (requested & names) - set(reading):
        raise ValueError("the policy's reading list must hold the task's own context_files, only frozen paths "
                         "and at least one")
    return {name: _git(repo, "show", f"{commit}:{name}").decode() for name in sorted(names)}, reading


def _bound_file(root, value):
    path = root / _relative(value)
    if any(p.is_symlink() for p in [path, *path.parents] if p != root and root in p.parents):
        raise ValueError("evidence cannot follow symlinks")
    if not path.is_file():
        raise ValueError(f"missing evidence: {value}")
    return path


@contextmanager
def _locked(directory, name=".lock", *, wait=False):
    # Keep the same inode/byte across platforms and process lifetimes.
    with (directory / name).open("a+b") as lock:
        try:
            if os.name == "nt":
                import errno
                import msvcrt
                lock.seek(0)
                while True:
                    # LK_LOCK gives up after ten tries; a waiter waits until the owner is done.
                    try:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if not wait or exc.errno != errno.EACCES:
                            raise
                        time.sleep(1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            import errno
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                raise ValueError("another operation owns this task") from exc
            raise
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def create_task(spec, repo, output_root, *, admit=None, policy=DEFAULT_REFERENCE):
    """Freeze operator-supplied scope and committed context before the first attempt.

    ``policy`` names the operator's policy; the task records it, and every run of
    the task uses it. ``admit``, when given, returns a context manager entered
    around the write only, after every refusal of the spec: an operator cap is
    counted and the task is written under it, and a refused spec leaves nothing
    in ``output_root``.
    """
    rules = load_policy(policy)
    common = {"goal", "kind", "budget", "context_files", "completion_criteria"}
    if not isinstance(spec, dict) or spec.get("kind") not in {"audit", "rerun"}:
        raise ValueError("kind must be audit or rerun")
    extra = {"run_spec"} if spec["kind"] == "rerun" else {"run_directory"}
    if "execution" in spec:
        extra.add("execution")
    if set(spec) != common | extra:
        raise ValueError(f"task requires exactly {sorted(common | extra)}")
    if not isinstance(spec["goal"], str) or not spec["goal"].strip():
        raise ValueError("goal must be nonempty")
    criteria = spec["completion_criteria"]
    if not isinstance(criteria, list) or not criteria or any(not isinstance(x, str) or not x.strip() for x in criteria):
        raise ValueError("completion_criteria must contain nonempty strings")
    budget = spec["budget"]
    if not isinstance(budget, dict) or set(budget) != {"max_attempts", "worker_timeout_seconds"}:
        raise ValueError("budget requires max_attempts and worker_timeout_seconds")
    timeout = budget["worker_timeout_seconds"]
    if (type(budget["max_attempts"]) is not int or budget["max_attempts"] < 1
            or type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("budgets must be finite and positive")
    if not isinstance(spec["context_files"], list):
        raise ValueError("context_files must be a list of committed relative paths")
    repo, output_root = Path(repo).resolve(), Path(output_root).resolve()
    commit = _commit(repo)
    context, reading = _freeze_context(repo, commit, spec["context_files"], rules)
    frozen = json.loads(json.dumps(spec, allow_nan=False))
    frozen["context_files"] = list(context)
    execution = frozen.get("execution", {"backend": "macos"})
    if not isinstance(execution, dict) or execution.get("backend") not in {"macos", "docker"}:
        raise ValueError("execution backend must be macos or docker")
    if execution["backend"] == "macos" and set(execution) != {"backend"}:
        raise ValueError("macos execution only accepts backend")
    if execution["backend"] == "docker":
        if set(execution) - {"backend", "image", "context", "cpus", "memory_mib"} or "image" not in execution:
            raise ValueError("docker execution requires image and optional context, cpus and memory_mib")
        from research_agent_harness.docker_runner import check_limits
        check_limits(execution.get("cpus"), execution.get("memory_mib"))
        docker_context = execution.get("context")
        if docker_context is not None and (not isinstance(docker_context, str) or not docker_context or docker_context.startswith("-")):
            raise ValueError("invalid Docker context")
    inputs, subject = [], None
    if spec["kind"] == "rerun":
        run = frozen["run_spec"]
        if not isinstance(run, dict) or set(run) - {"files"} != {"entrypoint", "args", "seed", "inputs"}:
            raise ValueError("run_spec must use the recorded runner's four-field schema, plus optional files")
        entry = _relative(run["entrypoint"])
        if (entry.suffix != ".py" or type(run["seed"]) is not int or not 0 <= run["seed"] < 2**32
                or not isinstance(run["args"], list) or any(not isinstance(x, str) for x in run["args"])
                or not isinstance(run["inputs"], list)):
            raise ValueError("invalid recorded research specification")
        files = committed_files(run)
        # The run executes this commit: the policy judges its entry point before anything is frozen.
        archive = _git(repo, "archive", "--format=tar", commit)
        rules.check_entrypoint(archive, entry.as_posix())
        if files:  # Without named files the launcher's own selection is the only one needed.
            select_checkout(rules, archive, entry.as_posix(), files)
        for row in run["inputs"]:
            if not isinstance(row, dict) or set(row) != {"source", "target"}:
                raise ValueError("input requires source and target")
            _relative(row["target"])
            source = Path(row["source"]).expanduser().absolute()
            inventory = _inventory(source)  # Reuse the launcher's full-input contract.
            source = source.resolve()
            if source == output_root or source in output_root.parents:
                raise ValueError("task outputs cannot live inside declared inputs")
            row["source"] = str(source)
            # The launchers' input check, before the image pin and before anything is frozen.
            rules.check_inputs([{"source": str(source), "target": row["target"], "files": inventory}])
            inputs.append({"source": str(source), "inventory_sha256": _digest(inventory)})
        if execution["backend"] == "docker":
            from research_agent_harness.docker_runner import resolve_image
            execution["image"] = resolve_image(execution["image"], execution.get("context"))
    else:
        directory = Path(spec["run_directory"]).expanduser().resolve()
        if directory == output_root or directory in output_root.parents:
            raise ValueError("audit outputs cannot live inside the audited run")
        manifest = _bound_file(directory, "manifest.json")
        frozen["run_directory"] = str(directory)
        subject = full_sha256(manifest)
    envelope = {"schema_version": 1, "task_id": "task_" + uuid4().hex,
                "created_at": _now(), "repo": str(repo), "git_commit": commit, "policy": policy,
                "spec": frozen, "context": context, "context_sha256": _digest(context), "reading": reading,
                "inputs": inputs, "audit_manifest_sha256": subject}
    envelope["task_sha256"] = _digest(envelope)
    directory = output_root / envelope["task_id"]
    with admit() if admit is not None else nullcontext():
        directory.mkdir(parents=True, exist_ok=False)
        write_json_atomic(directory / "task.json", envelope)
    return directory


def load_task(directory):
    task = _read(Path(directory) / "task.json")
    digest = task.pop("task_sha256")
    if _digest(task) != digest:
        raise ValueError("task changed after creation; create a new task")
    task["task_sha256"] = digest
    return task


def audit_run(directory, expected_manifest_sha256=None):
    """Check the existing receipt and bytes, not scientific merit or profitability."""
    directory = Path(directory).resolve()
    checks = []

    def check(name, passed, detail):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    artifacts = {}
    try:
        path = _bound_file(directory, "manifest.json")
        raw = path.read_bytes()
        manifest_hash = hashlib.sha256(raw).hexdigest()
        record = json.loads(raw)
        check("manifest_identity", expected_manifest_sha256 in (None, manifest_hash), manifest_hash)
        check("process_complete", record.get("status") == "complete" and record.get("exit_code") == 0,
              str(record.get("status")))
        check("inputs_stable_at_run", record.get("input_files_unchanged") is True, "runner receipt")
        worker = record.get("worker", {})
        check("worker_receipt", worker.get("status") == "complete", "worker status")
        experiment = worker.get("experiment", {})
        check("source_identity", bool(record.get("git_commit")) and experiment.get("git_commit") == record.get("git_commit"),
              str(record.get("git_commit")))
        checkout = directory / "checkout"
        if not checkout.is_dir() or checkout.is_symlink():
            raise ValueError("missing or symlink checkout")
        actual = source_tree_fingerprint(checkout)
        check("source_bytes", actual["source_sha256"] == experiment.get("source_sha256"), "saved checkout")
        # The worker's receipt is written by the code under test; only the
        # launcher's own fingerprint, taken outside the fence, binds the source.
        launcher = record.get("launcher_source")
        check("launcher_source_identity",
              isinstance(launcher, dict) and record.get("source_unchanged") is True
              and actual["source_sha256"] == launcher.get("source_sha256"),
              "launcher fingerprint before and after the run" if isinstance(launcher, dict)
              else "run predates the launcher-side source check")
        expected = record.get("artifacts")
        check("artifacts_present", isinstance(expected, dict) and bool(expected), "at least one output required")
        for name, digest in (expected or {}).items():
            path = _bound_file(directory / "checkout", name)
            actual_hash = full_sha256(path)
            check("artifact:" + name, actual_hash == digest, actual_hash)
            artifacts[name] = {"path": str(path), "sha256": actual_hash}
        # The manifest itself is also available as cited evidence in a review.
        artifacts["@manifest"] = {"path": str(directory / "manifest.json"), "sha256": manifest_hash}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        check("readable_evidence", False, str(exc))
    return {"schema_version": 1, "evaluator": "recorded-artifact-integrity-v1",
            "evaluator_sha256": full_sha256(Path(__file__)), "created_at": _now(),
            "integrity": "verified" if checks and all(c["passed"] for c in checks) else "invalid",
            "scope": "receipt/source/output integrity only; no coverage, methodology or admission certification",
            "checks": checks, "artifacts": artifacts, "research_verdict": "pending",
            "admission_eligible": False}


def _trial_family(task):
    """Reruns of one entry point on the same input bytes, whatever the commit, seed or args."""
    return _digest({"entrypoint": _relative(task["spec"]["run_spec"]["entrypoint"]).as_posix(),
                    "inputs": sorted(row["inventory_sha256"] for row in task["inputs"])})


def _record_trial(directory, task, receipt):
    """One file per attempt, beside the tasks: no attempt runs unrecorded."""
    family = _trial_family(task)
    folder = directory.parent / "trials" / family
    folder.mkdir(parents=True, exist_ok=True)
    run = task["spec"]["run_spec"]
    write_json_atomic(folder / f"{task['task_id']}.{receipt['attempt_id']}.json", {
        "schema_version": 1, "family": family, "task_id": task["task_id"],
        "attempt_id": receipt["attempt_id"], "git_commit": task["git_commit"],
        "entrypoint": run["entrypoint"], "args": run["args"], "seed": run["seed"],
        "inputs": sorted(row["inventory_sha256"] for row in task["inputs"]),
        "session_id": receipt["session_id"], "model": receipt["model"], "started_at": receipt["started_at"]})
    return family


def _trial_family_summary(directory, task):
    family = _trial_family(task)
    rows = sorted((_read(path) for path in (directory.parent / "trials" / family).glob("*.json")),
                  key=lambda row: (row["started_at"], row["task_id"], row["attempt_id"]))
    return {"family": family, "trials": len(rows),
            "attempts": [{key: row[key] for key in ("task_id", "attempt_id", "git_commit", "seed", "args", "started_at")}
                         for row in rows]}


def run_task(directory, *, session_id=None, model=None):
    directory = Path(directory).resolve()
    with _locked(directory):
        _assert_not_quarantined(directory)
        task = load_task(directory)
        if "policy" not in task:
            raise ValueError("task predates harness policies; create a new task")
        rules = load_policy(task["policy"])
        attempts = sorted(directory.glob("attempt_*"))
        if len(attempts) >= task["spec"]["budget"]["max_attempts"]:
            raise ValueError("attempt budget exhausted; create an explicitly revised task")
        attempt = directory / f"attempt_{len(attempts) + 1:03d}"
        attempt.mkdir()
        receipt = {"schema_version": 1, "task_id": task["task_id"], "task_sha256": task["task_sha256"],
                   "attempt_id": attempt.name, "previous_attempt": attempts[-1].name if attempts else None,
                   "started_at": _now(), "status": "running", "session_id": session_id, "model": model,
                   "usage": None, "cost": None, "human_corrections": None,
                   "harness_sha256": _harness_sha256(rules), "policy": task["policy"],
                   "run_directory": None, "admission_eligible": False}
        write_json_atomic(attempt / "attempt.json", receipt)
        started = time.monotonic()
        try:
            if task["spec"]["kind"] == "rerun":
                receipt["trial_family"] = _record_trial(directory, task, receipt)
                if _commit(task["repo"]) != task["git_commit"]:
                    raise ValueError("repository HEAD differs from frozen task")
                for row in task["inputs"]:
                    if _digest(_inventory(row["source"])) != row["inventory_sha256"]:
                        raise ValueError("declared input changed since task creation: " + row["source"])
                execution = task["spec"].get("execution", {"backend": "macos"})
                options = {"timeout_seconds": task["spec"]["budget"]["worker_timeout_seconds"],
                           "policy": task["policy"]}
                runner = run_recorded_script
                if execution["backend"] == "docker":
                    from research_agent_harness.docker_runner import run_docker_recorded_script
                    runner = run_docker_recorded_script
                    options.update(image=execution["image"], context=execution.get("context"))
                    # A task frozen before the limits runs as it was frozen: without them.
                    options.update({key: execution[key] for key in ("cpus", "memory_mib") if key in execution})
                run_dir, status = runner(task["repo"], task["spec"]["run_spec"], attempt / "runs", **options)
                receipt.update(status=status, run_directory=str(run_dir))
                evaluation = audit_run(run_dir)
                manifest = _read(run_dir / "manifest.json")
                pinned = (manifest.get("git_commit") == task["git_commit"] and
                          [{"source": row["source"], "inventory_sha256": _digest(row["files"])}
                           for row in manifest["inputs"]] == task["inputs"])
                evaluation["checks"].append({"check": "frozen_task_inputs_and_commit", "passed": pinned,
                                             "detail": "task versus launch receipt"})
                if not pinned:
                    receipt["status"] = "failed"
                    evaluation["integrity"] = "invalid"
            else:
                receipt.update(status="complete", run_directory=task["spec"]["run_directory"])
                evaluation = audit_run(receipt["run_directory"], task["audit_manifest_sha256"])
        except KeyboardInterrupt:
            receipt.update(status="cancelled", error="operator interruption")
            evaluation = {"integrity": "incomplete", "research_verdict": "pending", "admission_eligible": False}
        except Exception as exc:
            receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            evaluation = {"integrity": "incomplete", "research_verdict": "pending", "admission_eligible": False}
        receipt.update(ended_at=_now(), duration_seconds=time.monotonic() - started)
        evaluation.update(task_id=task["task_id"], attempt_id=attempt.name)
        write_json_atomic(attempt / "evaluation.json", evaluation)
        receipt["evaluation_sha256"] = full_sha256(attempt / "evaluation.json")
        write_json_atomic(attempt / "attempt.json", receipt)
        return attempt, receipt


def add_review(directory, attempt_id, review):
    """Append an attributed review, bound to the inspected bytes. Not approval."""
    directory = Path(directory).resolve()
    if _relative(attempt_id).name != attempt_id or not attempt_id.startswith("attempt_"):
        raise ValueError("invalid attempt id")
    if not isinstance(review, dict) or set(review) != {"reviewer", "verdict", "summary", "evidence", "human_corrections"}:
        raise ValueError("review requires reviewer, verdict, summary, evidence, human_corrections")
    if review["verdict"] not in {"supported", "rejected", "inconclusive", "blocked_data"}:
        raise ValueError("invalid research verdict")
    for key in ("reviewer", "summary"):
        if not isinstance(review[key], str) or not review[key].strip():
            raise ValueError(f"{key} must be nonempty")
    count = review["human_corrections"]
    if count is not None and (type(count) is not int or count < 0):
        raise ValueError("human_corrections must be null or a nonnegative integer")
    with _locked(directory):
        task = load_task(directory)
        attempt = directory / attempt_id
        receipt = _read(_bound_file(attempt, "attempt.json"))
        if (receipt.get("task_id") != task["task_id"] or receipt.get("task_sha256") != task["task_sha256"]
                or receipt.get("attempt_id") != attempt_id):
            raise ValueError("attempt does not belong to the frozen task")
        evaluation_path = _bound_file(attempt, "evaluation.json")
        if receipt.get("evaluation_sha256") != full_sha256(evaluation_path):
            raise ValueError("evaluation changed after attempt")
        evaluation = _read(evaluation_path)
        evidence = review["evidence"]
        if not isinstance(evidence, list) or not evidence or any(not isinstance(x, str) for x in evidence):
            raise ValueError("review must cite named evidence")
        known = {"@evaluation": {"path": str(evaluation_path), "sha256": full_sha256(evaluation_path)},
                 **evaluation.get("artifacts", {})}
        bound = {}
        for name in evidence:
            row = known.get(name)
            if row is None or full_sha256(row["path"]) != row["sha256"]:
                raise ValueError("unknown or changed evidence: " + name)
            bound[name] = row
        if review["verdict"] == "supported":
            # Attribution, not authentication: a cheap bar against the agent that
            # ran the attempt marking its own result supported.
            session = receipt.get("session_id")
            if isinstance(session, str) and session.strip().casefold() == review["reviewer"].strip().casefold():
                raise ValueError("the session that ran an attempt cannot mark it supported")
            if evaluation["integrity"] != "verified" or receipt["status"] != "complete":
                raise ValueError("cannot support a result with unverified integrity")
            fresh = audit_run(receipt["run_directory"], known["@manifest"]["sha256"])
            if fresh["integrity"] != "verified":
                raise ValueError("run evidence changed since evaluation")
        reviews = attempt / "reviews"
        reviews.mkdir(exist_ok=True)
        previous = sorted(reviews.glob("review_*.json"))
        record = {**review, "review_id": "review_" + uuid4().hex, "task_id": task["task_id"],
                  "attempt_id": attempt_id, "created_at": _now(), "evidence": bound,
                  "attempt_sha256": full_sha256(attempt / "attempt.json"),
                  "supersedes": [p.name for p in previous], "admission_eligible": False}
        if task["spec"]["kind"] == "rerun":
            # Every sibling trial is shown beside the verdict: selection stays visible.
            record["trial_family"] = _trial_family_summary(directory, task)
        path = reviews / (record["review_id"] + ".json")
        write_json_atomic(path, record)
        return path


__all__ = [
    "add_review",
    "audit_run",
    "create_task",
    "load_task",
    "run_task",
]
