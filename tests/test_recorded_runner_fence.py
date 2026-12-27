"""The recorded runner's fence: what the sandbox allows, and what it hashes.

Measured 2026-09-22: `research/recorded_runner.py` was at 74%. It runs an
unchanged legacy script in a private, versioned, OFFLINE checkout, and the
word offline is a claim made by one function -- `_profile`, which builds the
macOS sandbox profile as a string. A profile that forgot a deny, or allowed a
write outside the run directory, would leave every recorded result carrying a
guarantee it does not have.

So the profile is asserted clause by clause rather than run: it is text, and
text is checkable without a sandbox. The other two guards -- the input
inventory that refuses symlinks, and the worker launcher that owns the whole
process group -- are exercised directly.
"""
from __future__ import annotations

import json
import site
import subprocess
import sys
import time
from pathlib import Path

import pytest

from research_agent_harness import recorded_runner as rr

# The recorded launcher runs only under macOS sandbox-exec; Windows computes through Docker.
posix_launcher = pytest.mark.skipif(
    sys.platform == "win32", reason="the launcher owns a POSIX process group (os.killpg); Windows has none")


# ── the path guard ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("value", ["data/bars.parquet", "a/b/c.txt", "x"])
def test_a_portable_relative_path_is_accepted(value):
    assert rr._relative(value) == Path(value)


@pytest.mark.parametrize("value", ["./a", "a/./b"])
def test_a_bare_dot_segment_is_normalised_away_by_pathlib_and_accepted(value):
    """Measured: pathlib drops a "." segment before the traversal check sees
    it, so "./a" is "a". It resolves inside the checkout and is not an escape
    -- unlike "..", which pathlib keeps and the check refuses."""
    assert ".." not in rr._relative(value).parts


@pytest.mark.parametrize("value", ["", None, 7, "/absolute", "C:/drive",
                                   "back\\slash", "has:colon", "..",
                                   "a/../b", "../escape"])
def test_anything_that_is_not_one_is_refused(value):
    """No traversal, no drive letters, no backslashes, nothing empty. The
    checkout is built from these strings, so a path that escapes it escapes the
    fence with it."""
    with pytest.raises(ValueError):
        rr._relative(value)


# ── the inventory ────────────────────────────────────────────────────────────


def test_a_single_file_is_hashed_under_its_own_marker(tmp_path):
    target = tmp_path / "bars.parquet"
    target.write_bytes(b"payload")
    inventory = rr._inventory(target)
    assert list(inventory) == ["."]
    assert len(inventory["."]) == 64


def test_a_directory_is_hashed_file_by_file_under_posix_keys(tmp_path):
    root = tmp_path / "tree"
    (root / "nested").mkdir(parents=True)
    (root / "a.txt").write_bytes(b"a")
    (root / "nested" / "b.txt").write_bytes(b"b")
    inventory = rr._inventory(root)
    assert sorted(inventory) == ["a.txt", "nested/b.txt"]
    assert inventory["a.txt"] != inventory["nested/b.txt"]


def test_the_same_bytes_hash_the_same_and_a_changed_byte_does_not(tmp_path):
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.write_bytes(b"identical")
    second.write_bytes(b"identical")
    assert rr._inventory(first) == rr._inventory(second)
    second.write_bytes(b"identicaX")
    assert rr._inventory(first) != rr._inventory(second)


def test_an_input_that_is_a_symlink_is_refused(tmp_path):
    """A link is a declaration about a file somewhere else, and the fence is
    built from the declared sources."""
    real = tmp_path / "real.txt"
    real.write_bytes(b"x")
    link = tmp_path / "link.txt"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="missing or symlink input"):
        rr._inventory(link)


def test_a_symlink_hiding_inside_a_declared_tree_is_refused(tmp_path):
    """The root can be honest while the tree is not, and the snapshot would
    then hash a file the run never reads through that path."""
    root = tmp_path / "tree"
    root.mkdir()
    (root / "real.txt").write_bytes(b"x")
    (root / "sneaky").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="contains symlink"):
        rr._inventory(root)


def test_an_input_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(ValueError, match="missing or symlink input"):
        rr._inventory(tmp_path / "absent")


def test_an_empty_directory_inventories_to_nothing_rather_than_raising(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    assert rr._inventory(root) == {}


# ── the sandbox profile ──────────────────────────────────────────────────────


def _profile(tmp_path, inputs=()):
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    return rr._profile(run_dir, [{"source": str(s)} for s in inputs]), run_dir


def test_the_profile_denies_the_network(tmp_path):
    """"Offline" is a claim this one line makes. A recorded run that could
    reach a venue is not a recorded run."""
    text, _ = _profile(tmp_path)
    assert "(deny network*)" in text


def test_the_profile_denies_the_three_side_channels_a_script_could_reach(tmp_path):
    """mach-lookup and apple events are how a process on this machine talks to
    another one without a socket."""
    text, _ = _profile(tmp_path)
    assert "(deny mach-lookup)" in text
    assert "(deny appleevent-send)" in text


def test_reading_is_denied_first_and_allowed_only_where_it_is_named(tmp_path):
    """Order matters in this dialect: a blanket deny followed by the allows.
    The other way round and the deny would take everything back."""
    text, _ = _profile(tmp_path)
    deny = text.index("(deny file-read*)")
    allow = text.index("(allow file-read*")
    assert deny < allow


def test_the_keychains_are_denied_after_the_allows_and_not_before(tmp_path):
    """No root covers /Library/Keychains any more, but a declared input or a
    prefix under /Library could; the deny only bites if it comes AFTER the
    allows."""
    text, _ = _profile(tmp_path)
    allow = text.index("(allow file-read*")
    keychains = text.index('(deny file-read* (subpath "/Library/Keychains"))')
    assert allow < keychains


def test_writing_is_denied_everywhere_except_the_run_and_the_bit_bucket(tmp_path):
    """The runner never modifies the original tree, and this is the line that
    makes that true rather than intended."""
    text, run_dir = _profile(tmp_path)
    assert "(deny file-write*)" in text
    allow = text[text.index("(allow file-write*"):]
    assert json.dumps(str(run_dir.resolve())) in allow
    assert '(literal "/dev/null")' in allow
    assert text.index("(deny file-write*)") < text.index("(allow file-write*")


def test_every_declared_input_is_readable_and_nothing_else_is(tmp_path):
    source = tmp_path / "inputs" / "bars"
    source.mkdir(parents=True)
    other = tmp_path / "secrets"
    other.mkdir()
    text, _ = _profile(tmp_path, inputs=[source])
    assert f"(subpath {json.dumps(str(source.resolve()))})" in text
    assert json.dumps(str(other.resolve())) not in text


def test_an_ancestor_is_named_as_a_literal_and_not_as_a_subtree(tmp_path):
    """dyld and Python traverse directories with openat, so the ancestors must
    be openable -- but naming them as subpaths would hand over every sibling
    they contain."""
    source = tmp_path / "deep" / "nested" / "input"
    source.mkdir(parents=True)
    text, _ = _profile(tmp_path, inputs=[source])
    parent = json.dumps(str(source.parent.resolve()))
    assert f"(literal {parent})" in text
    assert f"(subpath {parent})" not in text


@pytest.mark.skipif(sys.platform == "win32", reason="Windows forbids a quote in a file name")
def test_a_path_with_a_quote_in_it_is_encoded_rather_than_interpolated(tmp_path):
    """The profile is Scheme string literals built by JSON encoding: no shell
    is involved anywhere in the launcher, and a directory named with a quote
    must not end one."""
    odd = tmp_path / 'we"ird'
    odd.mkdir()
    text, _ = _profile(tmp_path, inputs=[odd])
    encoded = json.dumps(str(odd.resolve()))
    assert '\\"' in encoded                    # the quote really is escaped
    assert encoded in text
    assert f'(subpath {encoded})' in text
    assert str(odd.resolve()) not in text      # and the raw form never appears


def test_the_profile_is_the_same_for_the_same_inputs(tmp_path):
    """Sorted, so two runs of one spec produce byte-identical fences."""
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    one, _ = _profile(tmp_path, inputs=[first, second])
    two, _ = _profile(tmp_path, inputs=[second, first])
    assert one == two


def test_the_interpreters_own_prefixes_are_readable(tmp_path):
    """A fenced run still has to import Python itself."""
    text, _ = _profile(tmp_path)
    assert json.dumps(str(Path(sys.prefix).resolve())) in text
    assert json.dumps(str(Path(sys.base_prefix).resolve())) in text


def test_the_interpreters_site_packages_and_executable_are_readable(tmp_path):
    """A Homebrew Python keeps site-packages in /opt/homebrew/lib, and the
    executable may be a symlink outside every root."""
    text, _ = _profile(tmp_path)
    for path in site.getsitepackages():
        assert f"(subpath {json.dumps(str(Path(path).resolve()))})" in text
    assert f"(literal {json.dumps(str(Path(sys.executable).absolute()))})" in text


@pytest.fixture
def linked_interpreter(tmp_path, monkeypatch):
    """This interpreter under the two links of a uv environment: bin/python points
    into a directory link, which points at the real installation."""
    real = Path(sys.executable).resolve()
    environment, installs = tmp_path / "environment", tmp_path / "installs"
    environment.mkdir()
    installs.mkdir()
    alias = installs / "python-minor"
    alias.symlink_to(real.parent, target_is_directory=True)
    python = environment / "python"
    python.symlink_to(alias / real.name)
    (installs / "beside.txt").write_text("synthetic marker")
    monkeypatch.setattr(sys, "executable", str(python))
    return python, alias


@pytest.mark.skipif(sys.platform == "win32", reason="Windows needs a privilege to create a symlink")
def test_every_link_to_the_interpreter_is_readable_and_nothing_beside_it(tmp_path, linked_interpreter):
    python, alias = linked_interpreter
    text, _ = _profile(tmp_path)
    for link in (python, alias):
        assert f"(literal {json.dumps(str(link))})" in text
        assert f"(subpath {json.dumps(str(link))})" not in text
        assert f"(subpath {json.dumps(str(link.parent))})" not in text


@pytest.mark.skipif(sys.platform == "win32", reason="Windows needs a privilege to create a symlink")
def test_relative_links_are_followed_from_where_they_lie(tmp_path):
    root = tmp_path.resolve()
    (root / "a" / "real").mkdir(parents=True)
    (root / "a" / "real" / "python").write_text("")
    (root / "b").mkdir()
    (root / "b" / "near").symlink_to("../a/far")
    (root / "a" / "far").symlink_to("real", target_is_directory=True)
    assert rr._followed_links(root / "b" / "near" / "python") == [str(root / "b" / "near"), str(root / "a" / "far")]
    assert rr._followed_links(root / "a" / "real" / "python") == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows needs a privilege to create a symlink")
def test_a_loop_of_links_is_refused_rather_than_followed_forever(tmp_path):
    (tmp_path / "one").symlink_to("two")
    (tmp_path / "two").symlink_to("one")
    with pytest.raises(ValueError, match="too many symlinks"):
        rr._followed_links(tmp_path / "one")


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS offline process fence")
def test_an_interpreter_behind_two_links_starts_inside_the_fence(tmp_path, linked_interpreter):
    """`uv venv` lays an environment out like this; the fenced run failed to start there."""
    python, alias = linked_interpreter
    text, run_dir = _profile(tmp_path)
    fence = ["/usr/bin/sandbox-exec", "-p", text]
    started = subprocess.run([*fence, str(python), "-I", "-S", "-c", "print('started')"], cwd=run_dir,
                             capture_output=True, text=True, timeout=30)
    assert started.returncode == 0 and started.stdout == "started\n", started.stderr
    beside = subprocess.run([*fence, "/bin/cat", str(alias.parent / "beside.txt")],
                            capture_output=True, text=True, timeout=30)
    assert beside.returncode != 0 and "Operation not permitted" in beside.stderr


@pytest.mark.parametrize("broad", ["/Library", "/opt/homebrew", "/private/var/db", "/private/var"])
def test_no_broad_system_tree_is_a_read_root(tmp_path, broad):
    """These trees hold other programs' data and settings
    (/opt/homebrew/var, /Library/Application Support, /private/var/db/auth.db).
    Only the parts an interpreter needs are roots; the tree itself is at most
    an openable ancestor."""
    text, _ = _profile(tmp_path)
    assert f"(subpath {json.dumps(broad)})" not in text


# ── the worker launcher ──────────────────────────────────────────────────────


@posix_launcher
def test_a_worker_that_finishes_reports_its_own_return_code():
    code, outcome = rr._run_worker([sys.executable, "-c", "raise SystemExit(3)"])
    assert code == 3
    assert outcome is None


@posix_launcher
def test_a_worker_past_its_deadline_is_reported_as_timed_out():
    started = time.monotonic()
    code, outcome = rr._run_worker(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout_seconds=0.5)
    assert outcome == "timed_out"
    assert time.monotonic() - started < 20.0


@posix_launcher
def test_a_child_the_worker_started_does_not_outlive_it(tmp_path):
    """A worker may start children, and one may keep WRITING after the parent
    returns -- so the launcher owns the whole process group and kills it.

    The grandchild writes for 15 s and the spawner lives 3 s, so a launcher
    that skipped the group kill returns when the spawner exits, with the
    grandchild still writing, and fails here in about 4 s. Measured 2026-10-10
    (#1477, hand mutant M8 -- killpg a no-op): the earlier spawner slept 30 s
    and its grandchild stopped writing after 10 s, so that launcher passed."""
    marker = tmp_path / "still_alive.txt"
    grandchild = tmp_path / "grandchild.py"
    grandchild.write_text(
        "import time\n"
        "end = time.monotonic() + 15\n"
        "while time.monotonic() < end:\n"
        f"    with open({str(marker)!r}, 'a') as handle:\n"
        "        handle.write('x')\n"
        "    time.sleep(0.05)\n",
        encoding="utf-8")
    spawner = tmp_path / "spawner.py"
    spawner.write_text(
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, {str(grandchild)!r}])\n"
        "time.sleep(3)\n",
        encoding="utf-8")
    _, outcome = rr._run_worker([sys.executable, str(spawner)], timeout_seconds=0.6)
    assert outcome == "timed_out"
    time.sleep(0.4)
    size_after_kill = marker.stat().st_size if marker.exists() else 0
    time.sleep(0.6)
    size_later = marker.stat().st_size if marker.exists() else 0
    assert size_later == size_after_kill


@posix_launcher
def test_the_launcher_passes_its_keyword_arguments_through(tmp_path):
    out = tmp_path / "out.txt"
    with out.open("w") as handle:
        code, outcome = rr._run_worker(
            [sys.executable, "-c", "print('hello from the fence')"],
            stdout=handle, stderr=subprocess.DEVNULL)
    assert code == 0 and outcome is None
    assert "hello from the fence" in out.read_text()
