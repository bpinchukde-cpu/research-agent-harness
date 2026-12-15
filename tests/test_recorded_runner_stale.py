"""When a recorded run is stale: ``require_current_run`` names the first field the tree
or the inputs no longer stand behind.

The worker inside the fence is not what these tests are about, so it is replaced by a
stand-in that writes the receipt a completed worker writes; the launcher around it is
the real one.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from research_agent_harness import recorded_runner
from research_agent_harness.recorded_runner import StaleRecordedRun, require_current_run, run_recorded_script

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="macOS offline process fence")


def _git(repo, *args):
    return subprocess.run(["git", "-c", "user.name=fixture", "-c", "user.email=fixture@example.invalid",
                           *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def stand(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "entry.py").write_text("pass\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "fixture")

    def completed_worker(command, **_kwargs):
        run_dir = Path(command[command.index("--worker") + 1])
        (run_dir / "worker.json").write_text(json.dumps({"status": "complete"}))
        return 0, None
    monkeypatch.setattr(recorded_runner, "_run_worker", completed_worker)
    return repo, tmp_path / "runs"


def spec_of(*inputs):
    return {"entrypoint": "entry.py", "args": [], "seed": 1,
            "inputs": [{"source": str(source), "target": target} for source, target in inputs]}


@pytest.fixture
def recorded(stand, tmp_path):
    repo, output = stand
    store = tmp_path / "store"
    (store / "klines_1m").mkdir(parents=True)
    (store / "klines_1m" / "AAA.parquet").write_bytes(b"first bytes")
    run_dir, status = run_recorded_script(repo, spec_of((store, "data")), output)
    assert status == "complete"
    return repo, run_dir, store


def test_a_complete_run_whose_commit_and_inputs_stand_is_current(recorded):
    repo, run_dir, _store = recorded
    manifest = require_current_run(run_dir, repo)
    assert manifest["git_commit"] == _git(repo, "rev-parse", "HEAD")


def test_a_run_pinned_to_another_commit_is_stale(recorded):
    repo, run_dir, _store = recorded
    pinned = _git(repo, "rev-parse", "HEAD")
    (repo / "entry.py").write_text("print('changed')\n")
    _git(repo, "commit", "-qam", "move on")
    with pytest.raises(StaleRecordedRun) as refused:
        require_current_run(run_dir, repo)
    assert refused.value.field == "git_commit" and refused.value.recorded == pinned
    assert refused.value.current == _git(repo, "rev-parse", "HEAD")


def test_an_input_file_that_changed_or_appeared_is_named(recorded):
    repo, run_dir, store = recorded
    original = (store / "klines_1m" / "AAA.parquet").read_bytes()
    (store / "klines_1m" / "AAA.parquet").write_bytes(b"other bytes")
    with pytest.raises(StaleRecordedRun) as refused:
        require_current_run(run_dir, repo)
    assert refused.value.field == "inputs[0].files['klines_1m/AAA.parquet']"
    assert refused.value.recorded != refused.value.current
    (store / "klines_1m" / "AAA.parquet").write_bytes(original)
    require_current_run(run_dir, repo)
    (store / "klines_1m" / "BBB.parquet").write_bytes(b"new file")
    with pytest.raises(StaleRecordedRun, match=r"inputs\[0\].files\['klines_1m/BBB.parquet'\]: "
                                               r"the run recorded None, now '") as refused:
        require_current_run(run_dir, repo)
    assert refused.value.recorded is None


def test_an_input_that_is_gone_is_named(recorded):
    repo, run_dir, store = recorded
    (store / "klines_1m" / "AAA.parquet").unlink()
    (store / "klines_1m").rmdir()
    store.rmdir()
    with pytest.raises(StaleRecordedRun, match=r"inputs\[0\].source: the run recorded '.*store', "
                                               r"now 'missing or symlink input: ") as refused:
        require_current_run(run_dir, repo)
    assert refused.value.field == "inputs[0].source"


def test_a_run_that_did_not_complete_is_no_recorded_result(recorded):
    repo, run_dir, _store = recorded
    manifest = json.loads((run_dir / "manifest.json").read_text())
    (run_dir / "manifest.json").write_text(json.dumps({**manifest, "status": "timed_out"}))
    with pytest.raises(StaleRecordedRun, match="status: the run recorded 'timed_out', now 'complete'"):
        require_current_run(run_dir, repo)
