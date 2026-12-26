"""Records another process replaces while they are read: Windows refuses such an access for a moment."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from harness_support import subprocess_env
from research_agent_harness import _atomic
from research_agent_harness._atomic import read_json, write_json_atomic


def _refused(times, access):
    """``access``, refused with PermissionError the first ``times`` times."""
    calls = []

    def attempt(*args, **kwargs):
        calls.append(args)
        if len(calls) <= times:
            raise PermissionError(13, "Permission denied")
        return access(*args, **kwargs)
    return attempt, calls


def test_a_record_is_readable_and_replaceable_while_another_process_uses_it(tmp_path):
    record = tmp_path / "launch.json"
    write_json_atomic(record, {"count": 0})
    code = ("import sys\nfrom research_agent_harness._atomic import write_json_atomic\n"
            "for count in range(1, 401):\n    write_json_atomic(sys.argv[1], {'count': count})\n")
    writer = subprocess.Popen([sys.executable, "-c", code, str(record)], env=subprocess_env(),
                              stderr=subprocess.PIPE, text=True)
    seen = [0]
    try:
        while writer.poll() is None:
            seen.append(read_json(record)["count"])
        _, stderr = writer.communicate(timeout=10)
    finally:
        writer.kill()
        writer.wait(timeout=10)
    assert writer.returncode == 0, stderr
    assert seen == sorted(seen) and len(set(seen)) > 2, "the reader never overlapped the writer"
    assert read_json(record) == {"count": 400}
    assert [path.name for path in tmp_path.iterdir()] == ["launch.json"]


def test_a_refusal_that_passes_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(_atomic, "_SHARING_DEADLINE", 60)
    record = tmp_path / "launch.json"
    replace, renames = _refused(3, os.replace)
    monkeypatch.setattr(os, "replace", replace)
    write_json_atomic(record, {"status": "complete"})
    read_text, reads = _refused(3, Path.read_text)
    monkeypatch.setattr(Path, "read_text", read_text)
    assert read_json(record) == {"status": "complete"}
    assert (len(renames), len(reads)) == (4, 4)


def test_a_refusal_that_lasts_is_raised_and_keeps_the_old_record(tmp_path, monkeypatch):
    monkeypatch.setattr(_atomic, "_SHARING_DEADLINE", .05)
    record = tmp_path / "launch.json"
    write_json_atomic(record, {"status": "running"})
    replace, renames = _refused(10**6, os.replace)
    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(PermissionError):
        write_json_atomic(record, {"status": "complete"})
    assert len(renames) > 1
    assert json.loads(record.read_text(encoding="utf-8")) == {"status": "running"}
    assert [path.name for path in tmp_path.iterdir()] == ["launch.json"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX never refuses an access for a rename")
def test_posix_raises_a_refusal_at_once(tmp_path, monkeypatch):
    read_text, reads = _refused(1, Path.read_text)
    monkeypatch.setattr(Path, "read_text", read_text)
    with pytest.raises(PermissionError):
        read_json(tmp_path / "launch.json")
    assert len(reads) == 1
