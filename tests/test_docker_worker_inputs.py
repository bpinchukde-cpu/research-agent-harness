"""The container side of a recorded run, which no test had ever entered.

`research_agent_harness/docker_worker.py` (then `research/docker_worker.py`) is 25 statements at zero coverage. It runs inside
the Linux container, between the upload and the research itself, and it holds
the one check that makes a containerised run as trustworthy as a local one: the
uploaded inputs are re-hashed against the inventory frozen on the host before
anything is linked into the checkout.

Without that check a recorded run on a remote engine would prove only that
SOMETHING was at ``/inputs/0`` — the manifest would still name the hashes the
host computed, and the receipt would still say the run completed. The whole
point of shipping the inventory into the container is that the container
verifies it there.

The module addresses ``/run/research`` and ``/inputs`` as absolute literals, so the
tests redirect its ``Path`` at two roots under ``tmp_path``. Nothing else about
the module is stubbed: the real ``_inventory`` hashes real files, the real
symlinks are created, and the real ``_worker`` runs the entrypoint.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from research_agent_harness import docker_worker as module


def _redirect(tmp_path):
    """Map the container's two absolute roots onto a temporary directory."""
    mapping = (("/run/research", tmp_path / "run"), ("/inputs", tmp_path / "inputs"))

    def factory(value):
        text = str(value)
        for prefix, target in mapping:
            if text == prefix or text.startswith(prefix + "/"):
                return Path(str(target) + text[len(prefix):])
        return Path(text)

    return factory


@pytest.fixture
def container(tmp_path, monkeypatch):
    """A run directory and an uploaded input, laid out as the container sees them."""
    run = tmp_path / "run"
    checkout = run / "checkout"
    checkout.mkdir(parents=True)
    (checkout / "entry.py").write_text(
        "from pathlib import Path\n"
        "Path('out.txt').write_text(Path('data/known.txt').read_text())\n"
    )
    uploaded = tmp_path / "inputs" / "0"
    uploaded.mkdir(parents=True)
    (uploaded / "known.txt").write_text("known input")

    from research_agent_harness.recorded_runner import _inventory

    manifest = {"inputs": [{"target": "data", "files": _inventory(uploaded)}]}
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "spec.json").write_text(
        json.dumps({"entrypoint": "entry.py", "args": [], "seed": 7})
    )
    monkeypatch.setattr(module, "Path", _redirect(tmp_path))
    monkeypatch.chdir(tmp_path)
    return run, checkout, uploaded, manifest


def test_the_container_links_each_verified_input_and_runs_the_entrypoint(container):
    """The happy path, end to end inside the container.

    The entrypoint reads through the link it was given, so the assertion on its
    output is also the assertion that the link points where the manifest said.
    """
    run, checkout, uploaded, _ = container
    assert module.main("deadbeef") == 0

    assert (checkout / "data").is_symlink()
    assert (checkout / "data").resolve() == uploaded.resolve()
    assert (checkout / "out.txt").read_text() == "known input"

    receipt = json.loads((run / "worker.json").read_text())
    assert receipt["status"] == "complete"
    assert receipt["experiment"]["git_commit"] == "deadbeef"


def test_the_uploaded_inputs_are_rehashed_against_the_frozen_inventory(container):
    """A byte different from the host's inventory stops the run before it starts.

    This is the check the module exists for. Note what it is NOT: it is not a
    size or name comparison — the file below keeps both and changes one byte.
    """
    run, checkout, uploaded, _ = container
    (uploaded / "known.txt").write_text("known inpuT")
    with pytest.raises(ValueError, match="does not match its frozen inventory"):
        module.main("deadbeef")
    assert not (checkout / "data").exists()
    assert not (run / "input_check.json").exists()


def test_an_extra_file_in_the_upload_is_a_mismatch_too(container):
    """The inventory is the complete listing, so an addition fails it.

    A container that accepted extra files would let an upload carry anything
    alongside the declared input — and the research would read it.
    """
    run, _, uploaded, _ = container
    (uploaded / "extra.txt").write_text("not declared")
    with pytest.raises(ValueError, match="does not match its frozen inventory"):
        module.main("deadbeef")


def test_a_missing_upload_is_refused_by_the_inventory_rather_than_ignored(container):
    """No upload at all is not an empty input."""
    run, _, uploaded, _ = container
    (uploaded / "known.txt").unlink()
    uploaded.rmdir()
    with pytest.raises(ValueError, match="missing or symlink input"):
        module.main("deadbeef")


def test_the_verification_receipt_names_every_target_and_its_hashes(container):
    """``input_check.json`` is the container's own statement, written before the run.

    The host reads it back; without the per-target hashes it would say only
    that some check ran, which is not evidence of anything.
    """
    run, _, _, manifest = container
    module.main("deadbeef")
    check = json.loads((run / "input_check.json").read_text())
    assert check["verified"] is True
    assert check["inputs"] == [{"target": "data",
                                "files": manifest["inputs"][0]["files"]}]


def test_the_entrypoint_runs_with_the_checkout_as_its_working_directory(container):
    """``os.chdir`` is what makes a legacy script's relative paths mean the checkout.

    The entrypoint writes to a relative path; the assertion is on where the
    file landed, not on the call.
    """
    run, checkout, _, _ = container
    module.main("deadbeef")
    assert (checkout / "out.txt").is_file()
    assert not (run / "out.txt").exists()


def test_a_nested_input_target_has_its_parent_directories_created(tmp_path, monkeypatch):
    """Targets may sit several levels down, and the checkout will not have them."""
    run = tmp_path / "run"
    checkout = run / "checkout"
    checkout.mkdir(parents=True)
    (checkout / "entry.py").write_text("pass\n")
    uploaded = tmp_path / "inputs" / "0"
    uploaded.mkdir(parents=True)
    (uploaded / "known.txt").write_text("known input")

    from research_agent_harness.recorded_runner import _inventory

    (run / "manifest.json").write_text(json.dumps(
        {"inputs": [{"target": "a/b/c", "files": _inventory(uploaded)}]}))
    (run / "spec.json").write_text(
        json.dumps({"entrypoint": "entry.py", "args": [], "seed": 7}))
    monkeypatch.setattr(module, "Path", _redirect(tmp_path))
    monkeypatch.chdir(tmp_path)

    assert module.main("deadbeef") == 0
    assert (checkout / "a/b/c").is_symlink()


def test_a_traversing_input_target_is_refused_inside_the_container_too(container):
    """The host validates targets; the container does not trust that it did.

    ``_relative`` is called again here, so a manifest that reached the container
    with ``..`` in a target cannot write outside the checkout.
    """
    run, _, uploaded, _ = container
    from research_agent_harness.recorded_runner import _inventory

    (run / "manifest.json").write_text(json.dumps(
        {"inputs": [{"target": "../escape", "files": _inventory(uploaded)}]}))
    with pytest.raises(ValueError, match="without traversal"):
        module.main("deadbeef")


def test_a_failed_entrypoint_is_reported_by_the_exit_code(container):
    """The container's exit code is the worker's verdict, not the linking's."""
    run, checkout, _, _ = container
    (checkout / "entry.py").write_text("raise RuntimeError('no data')\n")
    assert module.main("deadbeef") == 1
    receipt = json.loads((run / "worker.json").read_text())
    assert receipt["status"] == "failed"
    assert "no data" in receipt["error"]


@pytest.mark.filterwarnings(
    "ignore:.*found in sys.modules after import of package.*:RuntimeWarning"
)
def test_the_module_run_as_a_script_exits_on_the_workers_status(container, monkeypatch):
    """``python -m research_agent_harness.docker_worker <commit>`` is how the container starts it."""
    import pathlib
    import runpy
    import sys

    # `runpy` executes a fresh copy of the module, so the redirect installed on
    # the imported one is gone. The fresh copy binds `Path` from `pathlib` at
    # execution time, which is the only seam left; every other module involved
    # bound its own `Path` long before this test ran.
    run_dir = container[0]
    monkeypatch.setattr(pathlib, "Path", _redirect(run_dir.parent))
    monkeypatch.setattr(sys, "argv", ["research_agent_harness.docker_worker", "deadbeef"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("research_agent_harness.docker_worker", run_name="__main__")
    assert exit_info.value.code == 0
