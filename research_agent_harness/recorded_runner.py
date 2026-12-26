"""Run an unchanged script in a private, versioned, offline checkout.

The macOS launcher fences reads to declared inputs, checkout and Python/system
runtime, and fences writes to the new run. It never modifies the original tree.

Before a run starts, the policy's ``check_entrypoint`` sees the commit's archive,
``checkout`` selects the committed files the run gets and ``check_inputs`` sees
the declared inputs (``research_agent_harness.policy``); a refused run never gets
a directory. The worker is this package's own copy, staged
beside the checkout (``_stage_worker``), never code from the checkout. The
launcher, not the worker, fingerprints the checkout's sources before and after
the run: ``worker.json`` is written inside the fence by the process that runs the
entrypoint, so it is the worker's own account and never the evidence that the
code was unchanged. ``require_current_run`` refuses a recorded run whose commit
is no longer the tree's or whose inputs no longer hold the bytes it read.
"""
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import random
import runpy
import shutil
import site
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import uuid

from research_agent_harness._atomic import write_json_atomic
from research_agent_harness.policy import DEFAULT_REFERENCE, load_policy
from research_agent_harness.provenance import experiment_fingerprint, full_sha256, source_tree_fingerprint

#: The directory, beside a run's checkout, that holds the worker's copy of this package.
WORKER_ROOT = "harness"


class StaleRecordedRun(ValueError):
    """A recorded run the tree or its inputs no longer stand behind; ``field`` names where."""

    def __init__(self, run_dir, field, recorded, current):
        super().__init__(f"{run_dir}: {field}: the run recorded {recorded!r}, now {current!r}")
        self.field = field
        self.recorded = recorded
        self.current = current


def _relative(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value or PureWindowsPath(value).drive:
        raise ValueError("checkout paths must use portable relative POSIX paths")
    # POSIX rules on every host: Windows calls "/x" relative and joins it onto the drive root.
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or any(part in (".", "..") for part in path.parts):
        raise ValueError("checkout paths must be nonempty relative paths without traversal")
    return Path(value)


def committed_files(spec):
    """The committed files a run spec names beside its entry point (``files``, optional)."""
    files = spec.get("files", [])
    if not isinstance(files, list) or any(not isinstance(name, str) for name in files):
        raise ValueError("files must be a list of committed relative paths")
    return tuple(sorted({_relative(name).as_posix() for name in files}))


def select_checkout(rules, archive, entrypoint, files):
    """The committed paths the policy lets a run's checkout hold."""
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        committed = {member.name for member in source.getmembers() if member.isfile()}
    if entrypoint not in committed:
        raise ValueError("entrypoint must exist in the pinned commit")
    missing = sorted(set(files) - committed)
    if missing:
        raise ValueError("files must exist in the pinned commit: " + ", ".join(missing))
    chosen = rules.checkout(archive, entrypoint, files)
    if chosen is None:
        return committed
    chosen = set(chosen)
    if not {entrypoint, *files} <= chosen <= committed:
        raise ValueError("the policy's checkout must hold the entry point and the named files, all committed")
    return chosen


def _inventory(path):
    path = Path(path)
    if path.is_symlink() or not path.exists():
        raise ValueError(f"missing or symlink input: {path}")
    if path.is_file():
        return {".": full_sha256(path)}
    result = {}
    for item in sorted(path.rglob("*")):
        if item.is_symlink():
            raise ValueError(f"snapshot input contains symlink: {item}")
        if item.is_file():
            result[item.relative_to(path).as_posix()] = full_sha256(item)
    return result


def _stage_worker(run_dir):
    """Copy this package beside the checkout and return the copy's digest.

    The worker runs this copy: the checkout's own code never runs as the worker,
    and the run does not depend on the checkout containing this package.
    """
    package = Path(__file__).resolve().parent
    target = Path(run_dir) / WORKER_ROOT / package.name
    target.mkdir(parents=True)
    files = {}
    for path in sorted(package.glob("*.py")):
        shutil.copyfile(path, target / path.name)
        files[path.name] = full_sha256(target / path.name)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def require_current_run(run_dir, repo):
    """The manifest of a complete recorded run the tree and its inputs still stand behind.

    Refused, naming the field (``StaleRecordedRun``): a run that did not complete
    (``status``), a run pinned to another commit than the tree's HEAD (``git_commit``),
    an input that is gone (``inputs[i].source``) and an input file that was added,
    removed or changed since the launch hashed it (``inputs[i].files['<path>']``).
    """
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise StaleRecordedRun(run_dir, "status", manifest.get("status"), "complete")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if manifest.get("git_commit") != head:
        raise StaleRecordedRun(run_dir, "git_commit", manifest.get("git_commit"), head)
    for index, row in enumerate(manifest["inputs"]):
        try:
            files = _inventory(row["source"])
        except (OSError, ValueError) as exc:
            raise StaleRecordedRun(run_dir, f"inputs[{index}].source", row["source"], str(exc)) from exc
        for name in sorted(set(row["files"]) | set(files)):
            if row["files"].get(name) != files.get(name):
                raise StaleRecordedRun(run_dir, f"inputs[{index}].files[{name!r}]",
                                       row["files"].get(name), files.get(name))
    return manifest


# Read roots every fenced run gets besides the run directory, the interpreter's
# two prefixes and the declared inputs. /Library/Frameworks holds framework
# builds of Python and Tcl/Tk, not the rest of /Library; a Homebrew Python
# loads its libraries through /opt/homebrew/opt into /opt/homebrew/Cellar, not
# /opt/homebrew/etc or /opt/homebrew/var. /private/var/db is not a root: the
# symlinks /etc and /var are not readable here, so /etc/localtime and the zone
# files never resolve and a fenced run's local time is UTC (measured 2026-12-14).
_SYSTEM_READ_ROOTS = ("/System", "/usr", "/bin", "/sbin", "/dev", "/private/etc",
                      "/Library/Frameworks", "/opt/homebrew/opt", "/opt/homebrew/Cellar")


def _followed_links(path):
    """Every symlink the kernel follows on the way to the file ``path`` names, in order."""
    path = Path(path).absolute()
    links, done, rest = [], Path(path.anchor), list(reversed(path.parts[1:]))
    while rest:
        part = rest.pop()
        if part == "..":
            done = done.parent
            continue
        step = done / part
        if not step.is_symlink():
            done = step
            continue
        if len(links) == 40:  # past the kernel's own limit: a loop, not an interpreter
            raise ValueError(f"too many symlinks on the way to {path}")
        links.append(str(step))
        target = Path(os.readlink(step))
        if target.is_absolute():
            done = Path(target.anchor)
        rest.extend(reversed(target.parts[1:] if target.is_absolute() else target.parts))
    return links


def _profile(run_dir, inputs):
    roots = {str(run_dir.resolve()), str(Path(sys.prefix).resolve()), str(Path(sys.base_prefix).resolve()),
             *_SYSTEM_READ_ROOTS}
    # The interpreter's own site-packages: a Homebrew Python keeps them in
    # /opt/homebrew/lib, outside its prefix and outside every root above.
    roots.update(str(Path(path).resolve()) for path in site.getsitepackages())
    roots.update(str(Path(row["source"]).resolve()) for row in inputs)
    # Paths are Scheme string literals; JSON encoding safely quotes quotes and
    # backslashes. No shell interpolation is used anywhere in this launcher.
    read = " ".join(f"(subpath {json.dumps(root)})" for root in sorted(roots))
    # The interpreter as launched may be a symlink outside every root, such as
    # /opt/homebrew/bin/python3, and may lead through further links: a uv
    # environment names its Python through a directory link beside the real one.
    # sandbox-exec must read each of these links to start it, not what lies beside them.
    executable = {str(Path(sys.executable).absolute()), *_followed_links(sys.executable)}
    # dyld and Python traverse directory descriptors with openat. Permit only
    # those ancestor directories themselves, not their undeclared contents.
    ancestors = {str(parent) for root in (*roots, *executable) for parent in Path(root).parents}
    read += " " + " ".join(f"(literal {json.dumps(path)})" for path in sorted(ancestors | executable))
    return ("(version 1)\n(allow default)\n(deny network*)\n(deny mach-lookup)\n"
            "(deny appleevent-send)\n(deny file-read*)\n"
            f"(allow file-read* {read})\n"
            '(deny file-read* (subpath "/Library/Keychains"))\n(deny file-write*)\n'
            f"(allow file-write* (subpath {json.dumps(str(run_dir.resolve()))}) (literal \"/dev/null\"))\n")


def _worker(workspace, run_dir, spec, commit):
    """Runs in the fenced interpreter, capturing lazily loaded native binaries."""
    sys.dont_write_bytecode = True
    random.seed(spec["seed"])
    try:
        import numpy
    except ImportError:
        pass
    else:
        numpy.random.seed(spec["seed"])
    before = experiment_fingerprint(workspace)
    status, error = "complete", None
    old_argv = sys.argv
    try:
        sys.argv = [str(workspace / spec["entrypoint"]), *spec["args"]]
        try:
            runpy.run_path(sys.argv[0], run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise RuntimeError(f"entrypoint exited with {exc.code}") from exc
    except BaseException:
        status, error = "failed", traceback.format_exc()
    finally:
        sys.argv = old_argv
    after = experiment_fingerprint(workspace)
    stable = ("source_sha256", "source_files", "python", "platform", "architecture",
              "dependencies", "numerical_environment")
    if (any(before[key] != after[key] for key in stable)
            or any(after["native_extensions"].get(key) != value for key, value in before["native_extensions"].items())):
        status, error = "failed", "code or runtime changed during research"
    after["git_commit"] = commit  # archived checkout deliberately has no .git
    record = dict(status=status, error=error, experiment=after)
    write_json_atomic(run_dir / "worker.json", record)
    return 0 if status == "complete" else 1


def _kill_worker_group(pgid, *, deadline_seconds=5.0, pause_seconds=0.01):
    """SIGKILL every process left in the worker's group; done once the kernel says it is gone.

    macOS can answer EPERM, not ESRCH, for a group whose last member it is still
    tearing down: measured 2026-10-10 for reaped sandbox-exec workers under load,
    an empty group for up to about 0.1 s that then answers ESRCH. EPERM also means
    a live member this user may not signal, so it is retried, never taken as gone,
    and raised if it outlasts the deadline.
    """
    deadline = time.monotonic() + deadline_seconds
    while True:
        try:
            os.killpg(pgid, signal.SIGKILL)
            return
        except ProcessLookupError:
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(pause_seconds)


def _run_worker(command, *, timeout_seconds=None, **kwargs):
    """Own the entire worker process group, including on cancellation."""
    process = subprocess.Popen(command, start_new_session=True, **kwargs)
    outcome = None
    try:
        process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        outcome = "timed_out"
    except KeyboardInterrupt:
        outcome = "cancelled"
    finally:
        # A worker may have started children. None may keep writing after the
        # parent returns, even if the direct child has already exited normally.
        _kill_worker_group(process.pid)
        process.wait()
    return process.returncode, outcome


def run_recorded_script(repo, spec, output_root, *, timeout_seconds=None, policy=DEFAULT_REFERENCE):
    """Launch a tracked Python entrypoint from the pinned HEAD snapshot.

    spec = {entrypoint, args, seed, inputs:[{source,target}]} and, optionally,
    files:[committed path]. Input directories are linked read-only through the OS
    fence and hashed completely before/after. Untracked/dirty code is not silently
    substituted for the pinned commit. The policy (an import reference) refuses
    entry points and inputs, and selects the committed files the checkout holds,
    before the run directory exists.
    """
    if timeout_seconds is not None and (type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise ValueError("timeout_seconds must be finite and positive")
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file():
        raise RuntimeError("recorded legacy launcher currently requires macOS sandbox-exec")
    if not isinstance(spec, dict) or set(spec) - {"files"} != {"entrypoint", "args", "seed", "inputs"}:
        raise ValueError("recorded run requires entrypoint, args, seed and explicit inputs")
    entry = _relative(spec["entrypoint"])
    if (entry.suffix != ".py" or type(spec["seed"]) is not int or not 0 <= spec["seed"] < 2**32
            or not isinstance(spec["args"], list) or any(not isinstance(x, str) for x in spec["args"])
            or not isinstance(spec["inputs"], list)):
        raise ValueError("invalid recorded research specification")
    files = committed_files(spec)
    rules = load_policy(policy)
    repo, output_root = Path(repo).resolve(), Path(output_root).resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    # The policy sees the archive the run extracts from.
    archive = subprocess.check_output(["git", "archive", "--format=tar", commit], cwd=repo)
    rules.check_entrypoint(archive, entry.as_posix())
    chosen = select_checkout(rules, archive, entry.as_posix(), files)
    inputs = []
    for row in spec["inputs"]:
        if set(row) != {"source", "target"}:
            raise ValueError("inputs require exact source and target")
        target, source = _relative(row["target"]), Path(row["source"]).resolve(strict=True)
        if source == output_root or source in output_root.parents:
            raise ValueError("run outputs cannot live inside an input snapshot")
        if any(target == Path(old["target"]) or target in Path(old["target"]).parents
               or Path(old["target"]) in target.parents for old in inputs):
            raise ValueError("input targets overlap")
        inputs.append(dict(source=str(source), target=str(target), files=_inventory(source)))
    rules.check_inputs(inputs)
    normalized = dict(entrypoint=str(entry), args=list(spec["args"]), seed=spec["seed"],
                      inputs=[dict(source=row["source"], target=row["target"]) for row in inputs],
                      files=list(files))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    run_dir = output_root / f"research_{stamp}_{uuid.uuid4().hex}"
    run_dir.mkdir(parents=True, exist_ok=False)
    workspace = run_dir / "checkout"
    workspace.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        if any(member.issym() or member.islnk() for member in source.getmembers()):
            raise ValueError("code archive symlinks require an explicit snapshot")
        source.extractall(workspace, filter="data",
                          members=[member for member in source.getmembers() if member.name in chosen])
    worker_sha256 = _stage_worker(run_dir)
    baseline = _inventory(workspace)
    # Measured here, outside the fence: worker.json is written by the process that
    # runs the entrypoint, so the entrypoint can forge it.
    launcher_source = source_tree_fingerprint(workspace)
    for row in inputs:
        target = workspace / row["target"]
        if target.exists() or target.is_symlink():
            raise ValueError(f"input would replace a tracked file: {row['target']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(row["source"], target_is_directory=Path(row["source"]).is_dir())
    (run_dir / "spec.json").write_text(json.dumps(normalized, indent=2) + "\n")
    (run_dir / "profile.sb").write_text(_profile(run_dir, inputs))
    (run_dir / "scratch").mkdir()
    manifest = dict(schema_version=1, run_id=run_dir.name, status="running", git_commit=commit,
                    archive_sha256=hashlib.sha256(archive).hexdigest(), checkout_files=len(baseline),
                    inputs=inputs, spec=normalized,
                    launcher_source=launcher_source, policy=policy, worker_sha256=worker_sha256)
    manifest_path = run_dir / "manifest.json"
    write_json_atomic(manifest_path, manifest)
    env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
    # The staged worker comes first, so the checkout cannot shadow it.
    env.update(PYTHONPATH=os.pathsep.join([str(run_dir / WORKER_ROOT), str(workspace)]),
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONHASHSEED=str(spec["seed"]), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", TMPDIR=str(run_dir / "scratch"),
               **{rules.env_prefix + "_RUN_ID": run_dir.name, rules.env_prefix + "_RUN_DIR": str(run_dir)})
    with (run_dir / "stdout.log").open("w") as stdout, (run_dir / "stderr.log").open("w") as stderr:
        returncode, interruption = _run_worker(["/usr/bin/sandbox-exec", "-f", str(run_dir / "profile.sb"), sys.executable,
                                  "-P", "-m", "research_agent_harness.recorded_runner", "--worker", str(run_dir), commit],
                                 cwd=workspace, env=env, stdout=stdout, stderr=stderr,
                                 timeout_seconds=timeout_seconds)
    worker_path = run_dir / "worker.json"
    try:
        worker = json.loads(worker_path.read_text()) if worker_path.is_file() else {}
    except (OSError, ValueError):
        worker = {"status": "failed", "error": "unreadable worker receipt"}
    try:
        unchanged = all(row["files"] == _inventory(row["source"])
                        and (workspace / row["target"]).is_symlink()
                        and (workspace / row["target"]).resolve() == Path(row["source"])
                        for row in inputs)
    except (OSError, ValueError):
        unchanged = False
    try:
        source_unchanged = source_tree_fingerprint(workspace)["source_sha256"] == launcher_source["source_sha256"]
    except (OSError, ValueError):
        source_unchanged = False
    artifacts = {}
    links = {workspace / row["target"] for row in inputs}
    artifact_error = None
    try:
        for path in sorted(workspace.rglob("*")):
            if path in links or any(link in path.parents for link in links):
                continue
            if path.is_symlink():
                raise ValueError("research output symlink cannot become an artifact")
            if path.is_file():
                relative = path.relative_to(workspace).as_posix()
                digest = full_sha256(path)
                if baseline.get(relative) != digest:
                    artifacts[relative] = digest
    except (OSError, ValueError) as exc:
        artifact_error = str(exc)
    status = interruption or ("complete" if returncode == 0 and worker.get("status") == "complete"
                              and unchanged and source_unchanged and artifact_error is None else "failed")
    manifest.update(status=status, exit_code=returncode, input_files_unchanged=unchanged,
                    source_unchanged=source_unchanged,
                    worker_timeout_seconds=timeout_seconds,
                    worker=worker, artifacts=artifacts, artifact_error=artifact_error,
                    admission_eligible=False)  # execution success alone is never a research verdict
    write_json_atomic(manifest_path, manifest)
    return run_dir, status


__all__ = [
    "StaleRecordedRun",
    "committed_files",
    "require_current_run",
    "run_recorded_script",
    "select_checkout",
]


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--worker":
        raise SystemExit("internal worker: use python -m research_agent_harness.run_cli")
    directory = Path(sys.argv[2]).resolve()
    raise SystemExit(_worker(directory / "checkout", directory,
                             json.loads((directory / "spec.json").read_text()), sys.argv[3]))
