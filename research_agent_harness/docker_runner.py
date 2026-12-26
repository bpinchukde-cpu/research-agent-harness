"""Docker execution transport for local/remote Linux engines from all three host OSes.

Uses named volumes and docker cp, not host bind paths. The daemon may therefore
live on a different OS/server. It never mounts the Docker socket in the worker.

Before the engine is called or a run directory exists, the policy's
``check_entrypoint``, ``checkout`` and ``check_inputs`` run, as in the macOS
launcher; only the committed files ``checkout`` selects are copied in. The worker
is this package's copy staged beside the checkout, never code from the checkout or
the image. The host fingerprints the checkout's sources before the run and again
on the checkout restored from the container; the container's own ``worker.json``
is not the evidence for either.

The worker runs as an unprivileged user (``WORKER_USER``); only the staging
container runs as root, to create the run directory and hand the copied volumes
to that user. Operator limits ``cpus`` and ``memory_mib`` (frozen in the task's
execution) cap the worker container, which gets no swap beyond its memory, and
its log is capped at ``LOG_MAX_SIZE``. A worker killed for memory exits 137, a
failed run.
"""
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import uuid

from research_agent_harness._atomic import write_json_atomic
from research_agent_harness.docker_worker import RUN_ROOT
from research_agent_harness.policy import DEFAULT_REFERENCE, load_policy
from research_agent_harness.provenance import source_tree_fingerprint
from research_agent_harness.recorded_runner import (WORKER_ROOT, _inventory, _relative, _stage_worker,
                                                    committed_files, select_checkout)


#: The worker's user and group: not root, and no account in the image is needed.
WORKER_USER = "10001:10001"
#: The worker's container log; ``stdout.log``/``stderr.log`` hold at most this much.
LOG_MAX_SIZE = "64m"
#: Run by the root staging container before and after the host copies files in:
#: make the checkout directory, then give both volumes to ``WORKER_USER``.
_STAGE = (f"import os; from pathlib import Path; Path('{RUN_ROOT}/checkout').mkdir(parents=True, exist_ok=True)\n"
          f"for top in ('{RUN_ROOT}', '/inputs'):\n"
          "    for root, dirs, files in os.walk(top):\n"
          "        for name in [root, *(os.path.join(root, n) for n in dirs + files)]:\n"
          "            os.lchown(name, 10001, 10001)")


def check_limits(cpus, memory_mib):
    """Refuse operator limits that are not a finite positive CPU count and a positive MiB count."""
    if cpus is not None and (type(cpus) not in (int, float) or not math.isfinite(cpus) or cpus <= 0):
        raise ValueError("docker cpus must be a finite positive number")
    if memory_mib is not None and (type(memory_mib) is not int or memory_mib < 1):
        raise ValueError("docker memory_mib must be a positive integer")


def _command(context):
    return ["docker", "--context", context] if context else ["docker"]


def resolve_image(image, context=None):
    """Pin a pre-provisioned image ID on the selected engine. Never implicitly pull."""
    if not isinstance(image, str) or not image or image.startswith("-"):
        raise ValueError("docker backend requires a pre-provisioned image")
    try:
        result = subprocess.run([*_command(context), "image", "inspect", image], check=True,
                                capture_output=True, text=True, encoding="utf-8", timeout=30)
    except subprocess.CalledProcessError as exc:
        # No such image, or no engine behind the command; docker says which.
        raise ValueError(f"docker cannot inspect the image {image}: {(exc.stderr or '').strip()}") from exc
    record = json.loads(result.stdout)[0]
    if record.get("Os") != "linux" or not re.fullmatch(r"sha256:[a-f0-9]{64}", record.get("Id", "")):
        raise ValueError("docker research worker requires a Linux image with a content-addressed ID")
    return record["Id"]


def _restore(archive, run_dir, inputs):
    """Restore only research outputs/receipt; never follow container-created links."""
    expected_links = {"checkout/" + row["target"]: "/inputs/" + str(i) for i, row in enumerate(inputs)}
    seen = set()
    with tarfile.open(archive) as source:
        members = []
        for member in source.getmembers():
            name = member.name.removeprefix("./")
            if name in ("", "."):
                continue
            _relative(name)
            if name in expected_links:
                if member.issym() and member.linkname == expected_links[name]:
                    seen.add(name)
                    continue
                raise ValueError("worker replaced a declared input link")
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise ValueError("worker output contains a link or special file")
            # Host manifest/spec/logs remain authoritative; worker cannot replace them.
            if name.startswith("checkout/") or name in {"checkout", "worker.json", "input_check.json"}:
                member.name = name
                members.append(member)
        source.extractall(run_dir, members=members, filter="data")
    return seen == set(expected_links)


def run_docker_recorded_script(repo, spec, output_root, *, image, context=None, timeout_seconds,
                               cpus=None, memory_mib=None, policy=DEFAULT_REFERENCE):
    if type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("docker worker requires a finite positive timeout")
    check_limits(cpus, memory_mib)
    if not isinstance(spec, dict) or set(spec) - {"files"} != {"entrypoint", "args", "seed", "inputs"}:
        raise ValueError("recorded run requires entrypoint, args, seed and explicit inputs")
    entry = _relative(spec["entrypoint"])
    if (entry.suffix != ".py" or type(spec["seed"]) is not int or not 0 <= spec["seed"] < 2**32
            or not isinstance(spec["args"], list) or any(not isinstance(x, str) for x in spec["args"])
            or not isinstance(spec["inputs"], list)):
        raise ValueError("invalid recorded research specification")
    named = committed_files(spec)
    rules = load_policy(policy)
    repo, output_root = Path(repo).resolve(), Path(output_root).resolve()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    # The policy sees the archive the run extracts from, before the engine holds anything.
    archive = subprocess.check_output(["git", "archive", "--format=tar", commit], cwd=repo)
    rules.check_entrypoint(archive, entry.as_posix())
    chosen = select_checkout(rules, archive, entry.as_posix(), named)
    inputs = []
    for row in spec["inputs"]:
        if not isinstance(row, dict) or set(row) != {"source", "target"}:
            raise ValueError("inputs require exact source and target")
        target, source = _relative(row["target"]), Path(row["source"]).absolute()
        files = _inventory(source)
        source = source.resolve()
        if source == output_root or source in output_root.parents:
            raise ValueError("run outputs cannot live inside an input snapshot")
        if any(target == Path(old["target"]) or target in Path(old["target"]).parents
               or Path(old["target"]) in target.parents for old in inputs):
            raise ValueError("input targets overlap")
        inputs.append({"source": str(source), "target": target.as_posix(), "files": files})
    # Before the first engine call (the image pin).
    rules.check_inputs(inputs)
    image_id = resolve_image(image, context)
    run_dir = output_root / ("research_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex)
    workspace = run_dir / "checkout"
    workspace.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        if any(not (m.isfile() or m.isdir()) for m in source.getmembers()):
            raise ValueError("code archive links/special files require an explicit snapshot")
        source.extractall(workspace, filter="data",
                          members=[member for member in source.getmembers() if member.name in chosen])
    worker_sha256 = _stage_worker(run_dir)
    for row in inputs:
        target = workspace / row["target"]
        if target.exists() or target.is_symlink():
            raise ValueError("input would replace a tracked path")
    baseline = _inventory(workspace)
    # Measured on the host: the container writes worker.json and could forge it.
    launcher_source = source_tree_fingerprint(workspace)
    manifest = {"schema_version": 1, "run_id": run_dir.name, "status": "running", "git_commit": commit,
                "archive_sha256": hashlib.sha256(archive).hexdigest(), "checkout_files": len(baseline),
                "inputs": inputs, "spec": spec,
                "launcher_source": launcher_source, "policy": policy, "worker_sha256": worker_sha256,
                "execution": {"backend": "docker", "image": image_id, "context": context,
                              "cpus": cpus, "memory_mib": memory_mib, "user": WORKER_USER},
                "worker_timeout_seconds": timeout_seconds, "admission_eligible": False}
    write_json_atomic(run_dir / "manifest.json", manifest)
    write_json_atomic(run_dir / "spec.json", spec)
    docker = _command(context)
    name = "research-agent-" + uuid.uuid4().hex
    stage, worker, run_volume, input_volume = name + "-stage", name + "-worker", name + "-run", name + "-inputs"
    volumes, containers = [], []
    status, exit_code, worker_record, artifacts, unchanged, error = "failed", None, {}, {}, False, None
    source_unchanged = False

    def call(*args, **kwargs):
        return subprocess.run([*docker, *args], check=True, timeout=300, **kwargs)

    try:
        for volume in (run_volume, input_volume):
            call("volume", "create", volume, capture_output=True)
            volumes.append(volume)
        common = ["--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                  "--entrypoint", "python"]
        # Root only here, and only to chown: CHOWN is the one capability it gets back.
        call("create", "--name", stage, *common, "--user", "0:0", "--cap-add", "CHOWN",
             "--mount", f"type=volume,src={run_volume},dst={RUN_ROOT}",
             "--mount", f"type=volume,src={input_volume},dst=/inputs", image_id,
             "-c", _STAGE, capture_output=True)
        containers.append(stage)
        call("start", "-a", stage, capture_output=True)
        call("cp", str(run_dir) + "/.", stage + ":" + RUN_ROOT, capture_output=True)
        for index, row in enumerate(inputs):
            call("cp", row["source"], f"{stage}:/inputs/{index}", capture_output=True)
        # docker cp writes as root; the worker is not root, so hand it the copies.
        call("start", "-a", stage, capture_output=True)
        # The staged worker comes first, so neither the checkout nor the image can shadow it.
        env = {"PYTHONPATH": f"{RUN_ROOT}/{WORKER_ROOT}:{RUN_ROOT}/checkout",
               "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
               "PYTHONHASHSEED": str(spec["seed"]), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1", "TMPDIR": "/tmp",
               rules.env_prefix + "_RUN_ID": run_dir.name, rules.env_prefix + "_RUN_DIR": RUN_ROOT, "HOME": "/tmp"}
        env_args = [part for key, value in env.items() for part in ("--env", f"{key}={value}")]
        # The local driver compresses rotated files by default and refuses, at start
        # rather than at create, to compress with a single file.
        limits = ["--log-driver", "local", "--log-opt", f"max-size={LOG_MAX_SIZE}", "--log-opt", "max-file=1",
                  "--log-opt", "compress=false"]
        if cpus is not None:
            limits += ["--cpus", str(cpus)]
        if memory_mib is not None:
            limits += ["--memory", f"{memory_mib}m", "--memory-swap", f"{memory_mib}m"]
        call("create", "--name", worker, *common, "--user", WORKER_USER, *limits,
             "--init", "--read-only", "--pids-limit", "256",
             "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m", "--workdir", f"{RUN_ROOT}/checkout", *env_args,
             "--mount", f"type=volume,src={run_volume},dst={RUN_ROOT}",
             "--mount", f"type=volume,src={input_volume},dst=/inputs,readonly", image_id,
             "-P", "-m", "research_agent_harness.docker_worker", commit, capture_output=True)
        containers.append(worker)
        call("start", worker, capture_output=True)
        try:
            result = subprocess.run([*docker, "wait", worker], check=True, timeout=timeout_seconds,
                                    capture_output=True, text=True, encoding="utf-8")
            exit_code = int(result.stdout.strip())
            status = "complete" if exit_code == 0 else "failed"
        except subprocess.TimeoutExpired:
            status = "timed_out"
        except KeyboardInterrupt:
            status = "cancelled"
        finally:
            # Stop the container itself, not just the local Docker client.
            subprocess.run([*docker, "kill", worker], capture_output=True, timeout=30)
        with (run_dir / "stdout.log").open("wb") as stdout, (run_dir / "stderr.log").open("wb") as stderr:
            call("logs", worker, stdout=stdout, stderr=stderr)
        saved = run_dir / "container-output.tar"
        with saved.open("wb") as stream:
            call("cp", worker + ":" + RUN_ROOT + "/.", "-", stdout=stream, stderr=subprocess.PIPE)
        # The saved checkout is exactly the container's, so a source file the
        # run deleted is missing here too, not silently kept from the host copy.
        shutil.rmtree(workspace)
        links_ok = _restore(saved, run_dir, inputs)
        saved.unlink()
        try:
            source_unchanged = source_tree_fingerprint(workspace)["source_sha256"] == launcher_source["source_sha256"]
        except (OSError, ValueError):
            source_unchanged = False
        worker_record = json.loads((run_dir / "worker.json").read_text(encoding="utf-8")) if (run_dir / "worker.json").is_file() else {}
        uploaded = json.loads((run_dir / "input_check.json").read_text(encoding="utf-8")) if (run_dir / "input_check.json").is_file() else {}
        unchanged = (links_ok and uploaded == {"verified": True, "inputs": [{"target": row["target"], "files": row["files"]} for row in inputs]}
                     and all(_inventory(row["source"]) == row["files"] for row in inputs))
        artifacts = {path: digest for path, digest in _inventory(workspace).items() if baseline.get(path) != digest}
        if status == "complete" and (not unchanged or not source_unchanged
                                     or worker_record.get("status") != "complete"):
            status = "failed"
    except BaseException as exc:
        if status not in {"timed_out", "cancelled"}:
            status = "cancelled" if isinstance(exc, KeyboardInterrupt) else "failed"
        error = f"{type(exc).__name__}: {exc}"
        # The engine says why it refused on stderr, which the exception's text leaves out.
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            said = exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else exc.stderr
            error += f"; engine stderr: {said.strip()[-2000:]}"
    finally:
        cleanup_errors = []
        for kind, names in (("container", containers), ("volume", volumes)):
            for item in names:
                try:
                    call(kind, "rm", "--force", item, capture_output=True)
                except (OSError, subprocess.SubprocessError) as exc:
                    cleanup_errors.append(f"{item}: {exc}")
        if cleanup_errors and status == "complete":
            status = "failed"
        manifest.update(status=status, exit_code=exit_code, input_files_unchanged=unchanged,
                        source_unchanged=source_unchanged, worker=worker_record,
                        artifacts=artifacts, error=error, cleanup_errors=cleanup_errors)
        write_json_atomic(run_dir / "manifest.json", manifest)
    return run_dir, status


__all__ = [
    "LOG_MAX_SIZE",
    "WORKER_USER",
    "check_limits",
    "resolve_image",
    "run_docker_recorded_script",
]
