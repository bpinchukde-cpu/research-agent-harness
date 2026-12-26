"""The container transport's two guards: what image runs, and what comes back.

Measured 2026-09-22: `research_agent_harness/docker_runner.py` (then `research/docker_runner.py`) was at 30%. The module runs a
recorded research script inside a Linux container so a result is reproducible
from any of the three host operating systems, and it carries two guards that
are the whole reason the transport is safe to use:

* the image is PINNED to a content-addressed id on the selected engine, and
  never implicitly pulled. A tag can move; a sha256 cannot, and a run recorded
  against a tag is a run nobody can repeat;
* the archive that comes back is restored SELECTIVELY. A worker cannot replace
  a declared input link, cannot add a symlink or a device node, and cannot
  write outside the run directory. The host's own manifest, spec and logs stay
  authoritative.

Both are tested by handing them the thing they exist to refuse. Nothing here
runs docker: `resolve_image` is driven through a fake subprocess, and the
restore guard is given real tar files built in a temporary directory.
"""
from __future__ import annotations

import io
import json
import subprocess
import tarfile

import pytest

from research_agent_harness import docker_runner as dr

GOOD_ID = "sha256:" + "ab" * 32


def _inspect(payload):
    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps([payload]),
                                           stderr="")
    return run


# ── the image pin ────────────────────────────────────────────────────────────


def test_a_linux_image_with_a_content_addressed_id_is_pinned(monkeypatch):
    monkeypatch.setattr(dr.subprocess, "run",
                        _inspect({"Os": "linux", "Id": GOOD_ID}))
    assert dr.resolve_image("research-worker:2026-09") == GOOD_ID


@pytest.mark.parametrize("image", ["", None, 17, "--rm", "-it"])
def test_an_image_name_that_is_not_one_is_refused_before_docker_is_called(image):
    """Including anything that starts with a dash: that is an option, not an
    image, and passing it on would have docker read the next argument as one."""
    with pytest.raises(ValueError, match="pre-provisioned image"):
        dr.resolve_image(image)


def test_an_image_for_another_operating_system_is_refused(monkeypatch):
    """The recorded run is Linux, and a Windows image would run something else
    while reporting the same spec."""
    monkeypatch.setattr(dr.subprocess, "run",
                        _inspect({"Os": "windows", "Id": GOOD_ID}))
    with pytest.raises(ValueError, match="Linux image"):
        dr.resolve_image("whatever")


@pytest.mark.parametrize("bad_id", ["", "latest", "sha256:short",
                                    "sha512:" + "ab" * 32, "ab" * 32])
def test_an_image_without_a_content_addressed_id_is_refused(monkeypatch, bad_id):
    """A tag can move under a run; a digest cannot."""
    monkeypatch.setattr(dr.subprocess, "run",
                        _inspect({"Os": "linux", "Id": bad_id}))
    with pytest.raises(ValueError, match="content-addressed"):
        dr.resolve_image("whatever")


def test_the_engine_context_is_passed_to_every_docker_call(monkeypatch):
    """The daemon may live on another machine, so the context is not optional
    decoration -- inspecting the wrong engine pins the wrong image."""
    seen = {}

    def run(cmd, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0,
                                           stdout=json.dumps([{"Os": "linux",
                                                               "Id": GOOD_ID}]),
                                           stderr="")

    monkeypatch.setattr(dr.subprocess, "run", run)
    dr.resolve_image("img", context="remote-linux")
    assert seen["cmd"][:3] == ["docker", "--context", "remote-linux"]

    dr.resolve_image("img")
    assert seen["cmd"][:1] == ["docker"]
    assert "--context" not in seen["cmd"]


def test_an_engine_that_does_not_know_the_image_fails_rather_than_pulling(
        monkeypatch):
    """`check=True` on the inspect: never an implicit pull."""
    def run(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr="No such image")

    monkeypatch.setattr(dr.subprocess, "run", run)
    with pytest.raises(ValueError, match="absent:tag: No such image"):
        dr.resolve_image("absent:tag")


# ── the restore guard ────────────────────────────────────────────────────────


def _archive(tmp_path, entries, name="out.tar"):
    """entries: list of (name, kind, payload). kind in file|dir|sym|link|fifo."""
    path = tmp_path / name
    with tarfile.open(path, "w") as out:
        for entry_name, kind, payload in entries:
            info = tarfile.TarInfo(entry_name)
            if kind == "file":
                data = payload.encode()
                info.size = len(data)
                out.addfile(info, io.BytesIO(data))
            elif kind == "dir":
                info.type = tarfile.DIRTYPE
                out.addfile(info)
            elif kind == "sym":
                info.type = tarfile.SYMTYPE
                info.linkname = payload
                out.addfile(info)
            elif kind == "link":
                info.type = tarfile.LNKTYPE
                info.linkname = payload
                out.addfile(info)
            elif kind == "fifo":
                info.type = tarfile.FIFOTYPE
                out.addfile(info)
    return path


def _inputs(*targets):
    return [{"target": t} for t in targets]


def test_the_declared_input_links_are_accounted_for(tmp_path):
    """Every declared input must come back as the symlink the host put there,
    pointing where the host put it."""
    archive = _archive(tmp_path, [
        ("checkout/data/bars.parquet", "sym", "/inputs/0"),
        ("checkout/result.json", "file", "{}"),
        ("worker.json", "file", "{}"),
    ])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assert dr._restore(archive, run_dir, _inputs("data/bars.parquet")) is True
    assert (run_dir / "checkout/result.json").read_text() == "{}"
    assert not (run_dir / "checkout/data/bars.parquet").exists()   # not restored


def test_a_worker_that_replaced_a_declared_input_is_refused(tmp_path):
    """A file where the host put a link means the worker wrote over the input
    the run is supposed to be recorded against."""
    archive = _archive(tmp_path, [
        ("checkout/data/bars.parquet", "file", "not the input"),
    ])
    with pytest.raises(ValueError, match="replaced a declared input link"):
        dr._restore(archive, tmp_path, _inputs("data/bars.parquet"))


def test_a_declared_input_pointed_somewhere_else_is_refused(tmp_path):
    archive = _archive(tmp_path, [
        ("checkout/data/bars.parquet", "sym", "/etc/passwd"),
    ])
    with pytest.raises(ValueError, match="replaced a declared input link"):
        dr._restore(archive, tmp_path, _inputs("data/bars.parquet"))


def test_a_missing_input_link_is_reported_rather_than_passed(tmp_path):
    """The return value is the accounting: every declared input seen, or not."""
    archive = _archive(tmp_path, [("checkout/result.json", "file", "{}")])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assert dr._restore(archive, run_dir, _inputs("data/bars.parquet")) is False


@pytest.mark.parametrize("kind,payload", [("sym", "/etc/passwd"),
                                          ("sym", "../../secret"),
                                          ("link", "checkout/result.json"),
                                          ("fifo", None)])
def test_a_link_or_a_special_file_in_the_output_is_refused(tmp_path, kind,
                                                            payload):
    """The worker may write files and directories and nothing else."""
    archive = _archive(tmp_path, [("checkout/sneaky", kind, payload)])
    with pytest.raises(ValueError, match="link or special file"):
        dr._restore(archive, tmp_path, [])


@pytest.mark.parametrize("name", ["../escape.json", "checkout/../../escape",
                                  "/absolute/path",
                                  "C:/windows/path", "check\\out/x"])
def test_a_path_that_leaves_the_run_directory_is_refused(tmp_path, name):
    """Portable relative POSIX paths only: no traversal, no drive letters, no
    backslashes."""
    archive = _archive(tmp_path, [(name, "file", "x")])
    with pytest.raises(ValueError):
        dr._restore(archive, tmp_path, [])


def test_a_dot_inside_a_path_is_normalised_away_rather_than_refused(tmp_path):
    """Measured: pathlib drops a bare "." segment, so "checkout/./x" is
    "checkout/x" and lands inside the run directory. It is not an escape and
    is not treated as one."""
    archive = _archive(tmp_path, [("checkout/./x", "file", "y")])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    dr._restore(archive, run_dir, [])
    assert (run_dir / "checkout" / "x").read_text() == "y"


def test_only_the_checkout_and_the_two_receipts_are_restored(tmp_path):
    """The host's manifest, spec and logs stay authoritative -- a worker cannot
    replace the record of what it was asked to do."""
    archive = _archive(tmp_path, [
        ("checkout/result.json", "file", "worker"),
        ("worker.json", "file", "worker"),
        ("input_check.json", "file", "worker"),
        ("manifest.json", "file", "REPLACED"),
        ("spec.json", "file", "REPLACED"),
        ("stdout.log", "file", "REPLACED"),
    ])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text("host")
    (run_dir / "spec.json").write_text("host")
    dr._restore(archive, run_dir, [])
    assert (run_dir / "checkout/result.json").read_text() == "worker"
    assert (run_dir / "worker.json").read_text() == "worker"
    assert (run_dir / "input_check.json").read_text() == "worker"
    assert (run_dir / "manifest.json").read_text() == "host"
    assert (run_dir / "spec.json").read_text() == "host"
    assert not (run_dir / "stdout.log").exists()


def test_a_leading_dot_slash_is_stripped_before_the_name_is_judged(tmp_path):
    """tar writes "./checkout/x" as readily as "checkout/x", and a guard that
    only knew the second spelling would let the first through unexamined."""
    archive = _archive(tmp_path, [("./checkout/result.json", "file", "{}")])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    dr._restore(archive, run_dir, [])
    assert (run_dir / "checkout/result.json").read_text() == "{}"


def test_the_archives_own_root_entries_are_skipped_without_complaint(tmp_path):
    archive = _archive(tmp_path, [(".", "dir", None),
                                  ("checkout", "dir", None),
                                  ("checkout/result.json", "file", "{}")])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    dr._restore(archive, run_dir, [])
    assert (run_dir / "checkout/result.json").exists()


def test_the_docker_command_is_built_with_and_without_a_context():
    assert dr._command(None) == ["docker"]
    assert dr._command("") == ["docker"]
    assert dr._command("remote") == ["docker", "--context", "remote"]
