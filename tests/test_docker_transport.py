"""The container transport, driven end to end against a fake Docker engine.

`research_agent_harness/docker_runner.py::run_docker_recorded_script` was 101 uncovered
statements — the whole function. The two real-container tests beside it are
skipped unless ``HARNESS_DOCKER_TEST_IMAGE`` is set, which in CI it never is, so
the transport that carries every containerised recorded run had no offline
test at all.

What makes that a gap rather than an inconvenience: the container IS the fence,
and the fence is expressed entirely in the argv of ``docker create``. There is
no other artefact to inspect. A dropped ``--network none`` or an input volume
mounted without ``readonly`` would not fail any assertion, would not change the
manifest, and would produce a run that looks exactly like a fenced one.

So the tests below stand up a fake engine that records every command, simulates
the two volumes as directories, and plays the worker's part by writing the
receipt it would have written. Nothing here needs Docker, a network, or a
credential. The real ``git archive``, the real inventory hashing and the real
``_restore`` guard all run unchanged.
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

from research_agent_harness import docker_runner as module
from research_agent_harness.policy import Policy

IMAGE_ID = "sha256:" + "a" * 64
_REAL_RUN = subprocess.run
INPUT = "open_time_ms,note\n1700000000000,known input\n"


class FakeEngine:
    """A Docker daemon that keeps its volumes in a directory.

    Only the verbs this module uses are implemented; anything else is a test
    failure rather than a silent success, because a new command in the
    transport must be looked at rather than absorbed.
    """

    def __init__(self, root):
        self.root = Path(root)
        self.volumes = {}
        self.containers = {}
        self.calls = []
        self.removed = []
        self.worker_exit = "0"
        self.worker_status = "complete"
        self.worker_writes_link = True
        self.worker_edits_source = False
        self.worker_deletes_source = False
        self.wait_raises = None
        self.rm_fails = False
        self.start_fails = None
        self.stdout_text = b"worker said hello\n"

    # -- the two simulated mount points ------------------------------------
    @property
    def run_volume(self):
        return self.root / "run"

    @property
    def input_volume(self):
        return self.root / "inputs"

    def _path_for(self, destination):
        """`container:/run/research/x` -> the directory standing in for that volume."""
        _, _, inside = destination.partition(":")
        if inside.startswith("/run/research"):
            return self.run_volume / inside[len("/run/research"):].lstrip("/")
        if inside.startswith("/inputs"):
            return self.input_volume / inside[len("/inputs"):].lstrip("/")
        raise AssertionError(f"unexpected container path {inside}")

    # -- the worker's own part ---------------------------------------------
    def _play_worker(self):
        checkout = self.run_volume / "checkout"
        manifest = json.loads((self.run_volume / "manifest.json").read_text())
        checks = []
        for index, row in enumerate(manifest["inputs"]):
            if self.worker_writes_link:
                target = checkout / row["target"]
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.is_symlink():
                    target.symlink_to(f"/inputs/{index}")
            checks.append({"target": row["target"], "files": row["files"]})
        (checkout / "result.txt").write_text("research output")
        if self.worker_edits_source:
            (checkout / "entry.py").write_text("# rewritten during the run\n")
        if self.worker_deletes_source:
            (checkout / "entry.py").unlink()
        (self.run_volume / "input_check.json").write_text(
            json.dumps({"verified": True, "inputs": checks})
        )
        (self.run_volume / "worker.json").write_text(
            json.dumps({"status": self.worker_status, "error": None,
                        "experiment": {"git_commit": "fixture"}})
        )

    def _archive(self):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            for path in sorted(self.run_volume.rglob("*")):
                name = path.relative_to(self.run_volume).as_posix()
                if name in ("manifest.json", "spec.json", "stdout.log", "stderr.log"):
                    continue
                tar.add(path, arcname=name, recursive=False)
        return buffer.getvalue()

    # -- the daemon ---------------------------------------------------------
    def __call__(self, argv, **kwargs):
        if not argv or argv[0] != "docker":
            return _REAL_RUN(argv, **kwargs)
        self.calls.append(list(argv))
        rest = argv[1:]
        while rest and rest[0] == "--context":
            rest = rest[2:]
        verb = rest[0]
        stdout = b""

        if verb == "image":
            stdout = json.dumps([{"Os": "linux", "Id": IMAGE_ID}]).encode()
        elif verb == "volume" and rest[1] == "create":
            (self.root / rest[2].rsplit("-", 1)[-1]).mkdir(parents=True, exist_ok=True)
            self.volumes[rest[2]] = True
        elif verb == "create":
            name = rest[rest.index("--name") + 1]
            self.containers[name] = list(rest)
            (self.run_volume / "checkout").mkdir(parents=True, exist_ok=True)
        elif verb == "start":
            name = rest[-1]
            if name.endswith("-worker"):
                if self.start_fails is not None:
                    raise subprocess.CalledProcessError(1, argv, b"", self.start_fails)
                self._play_worker()
        elif verb == "cp":
            source, destination = rest[1], rest[2]
            if destination == "-":
                kwargs["stdout"].write(self._archive())
            elif source.endswith("/."):
                shutil.copytree(source[:-1], self._path_for(destination),
                                dirs_exist_ok=True)
            else:
                target = self._path_for(destination)
                target.parent.mkdir(parents=True, exist_ok=True)
                if Path(source).is_dir():
                    shutil.copytree(source, target, dirs_exist_ok=True)
                else:
                    shutil.copy2(source, target)
        elif verb == "wait":
            if self.wait_raises is not None:
                raise self.wait_raises
            stdout = (self.worker_exit + "\n").encode()
        elif verb == "kill":
            pass
        elif verb == "logs":
            kwargs["stdout"].write(self.stdout_text)
        elif verb in ("container", "volume") and rest[1] == "rm":
            if self.rm_fails:
                raise subprocess.CalledProcessError(1, argv, b"", b"in use")
            self.removed.append(rest[-1])
        else:
            raise AssertionError(f"unhandled docker command: {argv}")

        text = kwargs.get("text") or kwargs.get("encoding")
        payload = stdout.decode() if text else stdout
        return subprocess.CompletedProcess(argv, 0, payload, "" if text else b"")


@pytest.fixture
def stand(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "entry.py").write_text("pass\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
         "commit", "-qm", "fixture"],
        cwd=repo, check=True,
    )
    source = tmp_path / "data"
    source.mkdir()
    (source / "known.txt").write_text(INPUT)
    spec = {"entrypoint": "entry.py", "args": [], "seed": 42,
            "inputs": [{"source": str(source), "target": "data"}]}

    engine = FakeEngine(tmp_path / "engine")
    monkeypatch.setattr(subprocess, "run", engine)
    return repo, spec, tmp_path / "runs", source, engine


def _run(stand, **kwargs):
    repo, spec, output, _, _ = stand
    return module.run_docker_recorded_script(
        repo, spec, output, image="research:latest", timeout_seconds=30, **kwargs
    )


def _created(engine, suffix):
    for name, argv in engine.containers.items():
        if name.endswith(suffix):
            return argv
    raise AssertionError(f"no container ending in {suffix}")


# ── the happy path ───────────────────────────────────────────────────────────

def test_a_containerised_run_completes_and_records_its_pinned_image(stand):
    """The manifest names the content-addressed id, never the tag it was asked for.

    A tag moves; a run recorded against one cannot be repeated. The transport
    resolves the tag on the selected engine first and writes the sha256 into
    the manifest, and this is the assertion that keeps it doing so.
    """
    run_dir, status = _run(stand)
    assert status == "complete"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["execution"] == {"backend": "docker", "image": IMAGE_ID,
                                     "context": None, "cpus": None, "memory_mib": None,
                                     "user": module.WORKER_USER}
    assert manifest["exit_code"] == 0
    assert manifest["input_files_unchanged"] is True
    assert manifest["worker"]["status"] == "complete"
    assert manifest["admission_eligible"] is False
    assert manifest["error"] is None and manifest["cleanup_errors"] == []
    assert manifest["artifacts"] == {
        "result.txt": manifest["artifacts"].get("result.txt")
    }
    assert (run_dir / "checkout/result.txt").read_text() == "research output"
    assert (run_dir / "stdout.log").read_bytes() == b"worker said hello\n"
    assert not (run_dir / "container-output.tar").exists()


def test_the_worker_container_is_created_with_the_whole_fence(stand):
    """Every flag here is the fence; none of them has another expression.

    Asserted as a set of exact adjacent pairs rather than by substring, so a
    flag that moves to a different value — ``--network host``, an input volume
    without ``readonly`` — fails rather than still matching.
    """
    _run(stand)
    _, _, _, _, engine = stand
    argv = _created(engine, "-worker")
    pairs = list(zip(argv, argv[1:]))
    assert ("--network", "none") in pairs
    assert ("--cap-drop", "ALL") in pairs
    assert ("--security-opt", "no-new-privileges") in pairs
    assert "--read-only" in argv
    assert "--init" in argv
    assert ("--pids-limit", "256") in pairs
    assert ("--tmpfs", "/tmp:rw,nosuid,nodev,size=256m") in pairs
    assert ("--workdir", "/run/research/checkout") in pairs
    assert any(a == "--mount" and b.endswith("dst=/inputs,readonly") for a, b in pairs)
    assert argv[-3:] == ["-m", "research_agent_harness.docker_worker", argv[-1]]


def test_the_worker_is_not_root_and_only_the_stage_gets_chown_back(stand):
    """Root is needed once, to hand the copied volumes over; the worker never has it."""
    _run(stand)
    _, _, _, _, engine = stand
    worker, stage = _created(engine, "-worker"), _created(engine, "-stage")
    worker_pairs, stage_pairs = list(zip(worker, worker[1:])), list(zip(stage, stage[1:]))
    assert module.WORKER_USER != "0:0" and not module.WORKER_USER.startswith("0:")
    assert [b for a, b in worker_pairs if a == "--user"] == [module.WORKER_USER]
    assert "--cap-add" not in worker
    assert [b for a, b in stage_pairs if a == "--user"] == ["0:0"]
    assert [b for a, b in stage_pairs if a == "--cap-add"] == ["CHOWN"]
    assert ("--cap-drop", "ALL") in stage_pairs and ("--network", "none") in stage_pairs
    env = dict(part.split("=", 1) for a, part in worker_pairs if a == "--env")
    assert env["HOME"] == "/tmp"


def test_the_stage_hands_the_volumes_over_after_the_host_has_copied_into_them(stand):
    """docker cp writes as root, so the second chown pass comes after the last copy."""
    _run(stand)
    _, _, _, _, engine = stand
    calls = engine.calls

    def at(match):
        return [i for i, call in enumerate(calls) if match(call)]

    stage_starts = at(lambda c: c[1] == "start" and c[-1].endswith("-stage"))
    copies_in = at(lambda c: c[1] == "cp" and "-stage:" in c[-1])
    worker_create = at(lambda c: c[1] == "create" and c[c.index("--name") + 1].endswith("-worker"))
    assert len(stage_starts) == 2 and len(copies_in) == 2 and len(worker_create) == 1
    assert stage_starts[0] < min(copies_in) and max(copies_in) < stage_starts[1] < worker_create[0]


def test_the_stage_script_hands_every_path_of_both_volumes_to_the_worker(tmp_path, monkeypatch):
    """The script itself, run against two directories standing in for the volumes."""
    run, inputs = tmp_path / "run", tmp_path / "inputs"
    (run / "checkout/pkg").mkdir(parents=True)
    (run / "checkout/pkg/a.py").write_text("x")
    (run / "manifest.json").write_text("{}")
    (inputs / "0/sub").mkdir(parents=True)
    (inputs / "0/sub/bars.csv").write_text("t")
    owned = {}
    # The script runs in a Linux container; Windows has no lchown and its paths would be escapes in it.
    monkeypatch.setattr("os.lchown", lambda path, uid, gid: owned.__setitem__(Path(path), (uid, gid)), raising=False)
    exec(module._STAGE.replace("/run/research", run.as_posix()).replace("/inputs", inputs.as_posix()), {})
    every = {run, inputs, *run.rglob("*"), *inputs.rglob("*")}
    assert set(owned) == every
    assert set(owned.values()) == {tuple(int(x) for x in module.WORKER_USER.split(":"))}


def test_the_worker_log_is_capped_and_no_cpu_or_memory_limit_is_invented(stand):
    """Without operator limits only the log cap applies; a task frozen before them runs as frozen."""
    _run(stand)
    _, _, _, _, engine = stand
    argv = _created(engine, "-worker")
    pairs = list(zip(argv, argv[1:]))
    assert ("--log-driver", "local") in pairs
    assert ("--log-opt", f"max-size={module.LOG_MAX_SIZE}") in pairs
    assert ("--log-opt", "max-file=1") in pairs
    # A real engine refuses to start a single-file local log that compresses.
    assert ("--log-opt", "compress=false") in pairs
    assert "--cpus" not in argv and "--memory" not in argv and "--memory-swap" not in argv


def test_operator_limits_cap_the_worker_and_are_recorded(stand):
    run_dir, status = _run(stand, cpus=1.5, memory_mib=2048)
    _, _, _, _, engine = stand
    argv = _created(engine, "-worker")
    pairs = list(zip(argv, argv[1:]))
    assert status == "complete"
    assert ("--cpus", "1.5") in pairs
    assert ("--memory", "2048m") in pairs and ("--memory-swap", "2048m") in pairs
    stage = _created(engine, "-stage")
    assert "--cpus" not in stage and "--memory" not in stage
    execution = json.loads((run_dir / "manifest.json").read_text())["execution"]
    assert (execution["cpus"], execution["memory_mib"]) == (1.5, 2048)


@pytest.mark.parametrize("limits", [{"cpus": 0}, {"cpus": -1}, {"cpus": float("nan")},
                                    {"cpus": float("inf")}, {"cpus": True}, {"cpus": "2"},
                                    {"memory_mib": 0}, {"memory_mib": 1.5}, {"memory_mib": True},
                                    {"memory_mib": "4096"}])
def test_a_limit_that_is_not_a_positive_number_is_refused_before_the_engine_is_called(stand, limits):
    _, _, output, _, engine = stand
    with pytest.raises(ValueError, match="docker (cpus|memory_mib)"):
        _run(stand, **limits)
    assert engine.calls == [] and not output.exists()


def test_the_docker_socket_is_never_handed_to_the_worker(stand):
    """A worker that could reach the daemon could undo every flag above."""
    _run(stand)
    _, _, _, _, engine = stand
    for argv in engine.containers.values():
        joined = " ".join(argv)
        assert "docker.sock" not in joined
        assert "--privileged" not in argv
        assert not any(part.startswith("type=bind") for part in argv)


def test_the_seed_reaches_the_container_as_its_hash_seed_and_thread_counts_are_one(
    stand,
):
    """Reproducibility is environment as much as code.

    A worker with more than one BLAS thread can reorder a reduction, and an
    unpinned hash seed changes dict iteration — both make a rerun differ from
    its record without anything looking wrong.
    """
    _run(stand)
    _, _, _, _, engine = stand
    argv = _created(engine, "-worker")
    env = dict(part.split("=", 1) for a, part in zip(argv, argv[1:]) if a == "--env")
    assert env["PYTHONHASHSEED"] == "42"
    assert env["RESEARCH_AGENT_RUN_DIR"] == "/run/research"
    assert {env[key] for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                 "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")} == {"1"}


def test_every_container_and_volume_is_removed_even_on_the_happy_path(stand):
    """Named volumes outlive a run unless they are removed, and they hold inputs."""
    _run(stand)
    _, _, _, _, engine = stand
    assert len(engine.removed) == 4
    assert sum(name.endswith("-run") or name.endswith("-inputs")
               for name in engine.removed) == 2


def test_a_selected_engine_context_is_passed_to_every_command(stand):
    """The daemon may be on another host; a command without the context is local."""
    _run(stand, context="linux-server")
    _, _, _, _, engine = stand
    assert engine.calls
    assert all(call[1:3] == ["--context", "linux-server"] for call in engine.calls)


# ── what makes a run fail ────────────────────────────────────────────────────

def test_a_nonzero_container_exit_is_a_failed_run(stand):
    _, _, _, _, engine = stand
    engine.worker_exit = "3"
    run_dir, status = _run(stand)
    assert status == "failed"
    assert json.loads((run_dir / "manifest.json").read_text())["exit_code"] == 3


def test_a_worker_receipt_that_is_not_complete_overrides_a_zero_exit(stand):
    """Exit code and receipt must agree; the stricter of the two wins.

    A container can exit 0 having decided its own run failed — that is exactly
    what the worker does when the code changed underneath it.
    """
    _, _, _, _, engine = stand
    engine.worker_status = "failed"
    run_dir, status = _run(stand)
    assert status == "failed"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["exit_code"] == 0 and manifest["worker"]["status"] == "failed"


@pytest.mark.parametrize("change", ["edits", "deletes"])
def test_a_container_that_changes_tracked_source_is_a_failed_run(stand, change):
    """The container writes its own complete receipt; the host's fingerprint of
    the restored checkout decides. A deleted file must not be masked by the
    host's own copy of the checkout."""
    _, _, _, _, engine = stand
    setattr(engine, f"worker_{change}_source", True)
    run_dir, status = _run(stand)
    assert status == "failed"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["worker"]["status"] == "complete"
    assert manifest["source_unchanged"] is False
    assert (run_dir / "checkout/entry.py").exists() is (change == "edits")


def test_a_container_that_leaves_the_source_alone_is_recorded_unchanged(stand):
    run_dir, status = _run(stand)
    assert status == "complete"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["source_unchanged"] is True and manifest["launcher_source"]["source_files"] == 1


def test_a_missing_input_link_means_the_inputs_were_not_verified(stand):
    """``_restore`` reports whether every declared link came back.

    A container that never linked an input ran the entrypoint against a
    checkout without it — and a script that tolerates a missing file would
    still exit 0.
    """
    _, _, _, _, engine = stand
    engine.worker_writes_link = False
    run_dir, status = _run(stand)
    assert status == "failed"
    assert json.loads(
        (run_dir / "manifest.json").read_text())["input_files_unchanged"] is False


def test_a_timeout_is_a_terminal_status_and_not_a_failure_to_be_retried(stand):
    """``docker wait`` timing out leaves its own status on the manifest."""
    _, _, _, _, engine = stand
    engine.wait_raises = subprocess.TimeoutExpired(["docker", "wait"], 30)
    run_dir, status = _run(stand)
    assert status == "timed_out"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["exit_code"] is None
    assert manifest["worker_timeout_seconds"] == 30


def test_an_interrupt_while_waiting_is_recorded_as_cancelled(stand):
    """Ctrl-C is not a research verdict either, and the container is still killed."""
    _, _, _, _, engine = stand
    engine.wait_raises = KeyboardInterrupt()
    run_dir, status = _run(stand)
    assert status == "cancelled"
    assert any(call[1] == "kill" for call in engine.calls)
    assert len(engine.removed) == 4


def test_a_cleanup_failure_turns_a_complete_run_into_a_failed_one(stand):
    """A leaked volume still holds the inputs, so the run is not clean.

    Recorded here because it is the one place where a run that did everything
    right is still marked failed — and the reason is named in the manifest
    rather than left to be guessed from a log.
    """
    _, _, _, _, engine = stand
    engine.rm_fails = True
    run_dir, status = _run(stand)
    assert status == "failed"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert len(manifest["cleanup_errors"]) == 4
    assert manifest["worker"]["status"] == "complete"


def test_a_failure_inside_the_transport_is_named_in_the_manifest(stand):
    """The manifest is written in `finally`, so a crash still leaves a record.

    Without it a transport that died between `create` and `wait` would leave a
    run directory with a manifest that still said "running" — indistinguishable
    from one still in flight.
    """
    _, _, _, _, engine = stand
    engine.stdout_text = None            # `logs` will raise inside the try block
    run_dir, status = _run(stand)
    assert status == "failed"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["error"] and manifest["status"] == "failed"


def test_an_engine_refusal_carries_the_engine_stderr_into_the_manifest(stand):
    """`docker start` exits 1 and says why on stderr; the receipt keeps that reason.

    The first real-engine CI run (48910353000) failed every run at the worker's
    `docker start` with only "returned non-zero exit status 1" on record.
    """
    _, _, _, _, engine = stand
    engine.start_fails = b"Error response from daemon: the reason the engine gave\n"
    run_dir, status = _run(stand)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert status == "failed" and manifest["exit_code"] is None
    assert manifest["error"].endswith("engine stderr: Error response from daemon: the reason the engine gave")


# ── refusals before anything is created ──────────────────────────────────────

@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), "30", None])
def test_a_container_run_without_a_finite_positive_timeout_is_refused(stand, timeout):
    """Unlike the local launcher, the timeout here is required, not optional.

    A container with no deadline keeps a named volume and a worker alive until
    someone notices; the local launcher at least dies with its parent.
    """
    repo, spec, output, _, engine = stand
    with pytest.raises(ValueError, match="finite positive timeout"):
        module.run_docker_recorded_script(repo, spec, output, image="x",
                                          timeout_seconds=timeout)
    assert engine.calls == []


@pytest.mark.parametrize(
    "spec,message",
    [
        ({"entrypoint": "entry.py", "args": [], "seed": 1},
         "entrypoint, args, seed and explicit inputs"),
        ({"entrypoint": "entry.py", "args": [], "seed": 1, "inputs": [], "x": 1},
         "entrypoint, args, seed and explicit inputs"),
        ({"entrypoint": "entry.txt", "args": [], "seed": 1, "inputs": []},
         "invalid recorded research specification"),
        ({"entrypoint": "entry.py", "args": [], "seed": -1, "inputs": []},
         "invalid recorded research specification"),
        ({"entrypoint": "entry.py", "args": [3], "seed": 1, "inputs": []},
         "invalid recorded research specification"),
    ],
)
def test_the_specification_is_validated_before_the_image_is_resolved(
    stand, spec, message
):
    """The same four-key contract as the local launcher, refused as early.

    Asserting that no docker command ran is the point: a bad spec must not
    create a volume that then has to be cleaned up.
    """
    repo, _, output, _, engine = stand
    with pytest.raises(ValueError, match=message):
        module.run_docker_recorded_script(repo, spec, output, image="research:latest",
                                          timeout_seconds=30)
    assert engine.calls == []


@pytest.mark.parametrize("row", [{"source": "x"}, {"target": "y"}, "not a dict",
                                 {"source": "x", "target": "y", "mode": "ro"}])
def test_an_input_row_needs_exactly_a_source_and_a_target(stand, row):
    repo, spec, output, _, _ = stand
    with pytest.raises(ValueError, match="inputs require exact source and target"):
        module.run_docker_recorded_script(repo, {**spec, "inputs": [row]}, output,
                                          image="research:latest", timeout_seconds=30)


def test_two_inputs_may_not_be_mounted_over_one_another(stand, tmp_path):
    repo, spec, output, source, _ = stand
    with pytest.raises(ValueError, match="input targets overlap"):
        module.run_docker_recorded_script(
            repo,
            {**spec, "inputs": [{"source": str(source), "target": "data"},
                                {"source": str(source), "target": "data/inner"}]},
            output, image="research:latest", timeout_seconds=30,
        )


def test_outputs_cannot_live_inside_a_declared_input_snapshot(stand):
    repo, spec, output, _, _ = stand
    output.mkdir(parents=True)
    with pytest.raises(ValueError, match="outputs cannot live inside an input"):
        module.run_docker_recorded_script(
            repo, {**spec, "inputs": [{"source": str(output), "target": "data"}]},
            output, image="research:latest", timeout_seconds=30,
        )


def test_an_input_that_would_replace_tracked_code_is_refused(stand):
    repo, spec, output, source, _ = stand
    with pytest.raises(ValueError, match="would replace a tracked path"):
        module.run_docker_recorded_script(
            repo, {**spec, "inputs": [{"source": str(source), "target": "entry.py"}]},
            output, image="research:latest", timeout_seconds=30,
        )


def test_an_entrypoint_absent_from_the_pinned_commit_is_refused(stand):
    repo, spec, output, _, _ = stand
    (repo / "uncommitted.py").write_text("pass\n")
    with pytest.raises(ValueError, match="must exist in the pinned commit"):
        module.run_docker_recorded_script(
            repo, {**spec, "entrypoint": "uncommitted.py"}, output,
            image="research:latest", timeout_seconds=30,
        )


def test_a_link_committed_to_the_pinned_commit_is_refused(stand):
    """The archive must be self-contained; a link means it is not."""
    repo, spec, output, _, _ = stand
    (repo / "linked.py").symlink_to("entry.py")
    subprocess.run(["git", "add", "linked.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
         "commit", "-qm", "link"], cwd=repo, check=True)
    with pytest.raises(ValueError, match="links/special files require an explicit"):
        module.run_docker_recorded_script(repo, spec, output,
                                          image="research:latest", timeout_seconds=30)


# ── the checkout ─────────────────────────────────────────────────────────────

def _named_only(archive, entrypoint, files):
    return {entrypoint, *files}


#: Named as "test_docker_transport:NARROW" by the test below.
NARROW = Policy(name="narrow", checkout=_named_only)


@pytest.mark.parametrize("files, expected", [
    ([], {"entry.py"}), (["config/run.yaml"], {"entry.py", "config/run.yaml"}),
])
def test_only_the_selected_committed_files_reach_the_engine(stand, files, expected):
    """The run volume gets the policy's selection; a file it leaves out is not copied."""
    repo, spec, output, _, engine = stand
    for name in ("config/run.yaml", "reports/table.csv"):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text("fixture\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
         "commit", "-qm", "data"], cwd=repo, check=True)
    run_dir, status = module.run_docker_recorded_script(
        repo, {**spec, "files": files}, output, image="research:latest", timeout_seconds=30,
        policy="test_docker_transport:NARROW")
    assert status == "complete"
    copied = {path.relative_to(engine.run_volume / "checkout").as_posix()
              for path in (engine.run_volume / "checkout").rglob("*") if path.is_file()}
    assert copied - {"result.txt"} == expected
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["checkout_files"] == len(expected) and manifest["spec"]["files"] == files


def test_a_named_file_the_commit_lacks_stops_before_the_engine(stand):
    repo, spec, output, _, engine = stand
    with pytest.raises(ValueError, match="files must exist in the pinned commit: missing.yaml"):
        module.run_docker_recorded_script(repo, {**spec, "files": ["missing.yaml"]}, output,
                                          image="research:latest", timeout_seconds=30)
    assert engine.calls == [] and not output.exists()
