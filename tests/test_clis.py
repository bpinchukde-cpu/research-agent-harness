"""The harness's command lines, driven in-process.

Each command is a thin shell over the library: it parses the operator's
arguments, calls the library, prints what came back and turns the outcome into
an exit status. The libraries have their own tests; these pin the shells: which
call each argument reaches, what each outcome exits with, and how an error is
reported. Agent grading is offline and cheap, so it runs for real; where a
command would launch a worker process or a container, a recording fake stands in
for it. Nothing here starts a process or contacts a network.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from research_agent_harness import eval_cli as eval_tool, run_cli as recorded_tool, task_cli as task_tool
from research_agent_harness import task_service
from research_agent_harness.agent_eval import load_dataset
from research_agent_harness.policy import DEFAULT_REFERENCE
from test_agent_eval import reference_submission

DATASET = Path(__file__).resolve().parents[1] / "evals/cases.json"


class Recorder:
    """A library call that records its arguments and answers as told."""

    def __init__(self, result=None, error=None):
        self.calls, self.result, self.error = [], result, error

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return self.result


def cli(monkeypatch, tool, *argv):
    monkeypatch.setattr(sys, "argv", [Path(tool.__file__).name, *argv])
    return tool.main()


# ── research_agent_harness.task_cli ────────────────────────────────────────────

def test_create_freezes_the_spec_file_it_was_given(monkeypatch, tmp_path, capsys):
    spec = {"goal": "audit a saved run", "kind": "audit"}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    create = Recorder(result=tmp_path / "task_1")
    monkeypatch.setattr(task_tool, "create_task", create)

    assert cli(monkeypatch, task_tool, "create", str(tmp_path / "spec.json"), "--repo", str(tmp_path)) == 0
    assert cli(monkeypatch, task_tool, "create", str(tmp_path / "spec.json"),
               "--repo", str(tmp_path), "--output-root", str(tmp_path / "tasks"), "--policy", "rules:POLICY") == 0

    assert create.calls == [((spec, tmp_path, Path("output/agent_tasks")), {"policy": DEFAULT_REFERENCE}),
                            ((spec, tmp_path, tmp_path / "tasks"), {"policy": "rules:POLICY"})]
    assert capsys.readouterr().out == f"{tmp_path / 'task_1'}\n" * 2


@pytest.mark.parametrize("status,code", [("complete", 0), ("failed", 1), ("timeout", 1)])
def test_run_exits_zero_only_for_a_complete_receipt(monkeypatch, tmp_path, capsys, status, code):
    run = Recorder(result=(tmp_path / "attempt_1", {"status": status, "exit_code": 3}))
    monkeypatch.setattr(task_tool, "run_task", run)

    assert cli(monkeypatch, task_tool, "run", str(tmp_path), "--session-id", "s1",
               "--model", "m1") == code

    assert run.calls == [((tmp_path,), {"session_id": "s1", "model": "m1"})]
    assert json.loads(capsys.readouterr().out) == {
        "attempt": str(tmp_path / "attempt_1"), "status": status, "exit_code": 3}


def test_run_without_session_or_model_passes_none(monkeypatch, tmp_path):
    run = Recorder(result=(tmp_path / "attempt_1", {"status": "complete"}))
    monkeypatch.setattr(task_tool, "run_task", run)
    assert cli(monkeypatch, task_tool, "run", str(tmp_path)) == 0
    assert run.calls == [((tmp_path,), {"session_id": None, "model": None})]


def test_review_appends_the_file_to_the_named_attempt(monkeypatch, tmp_path, capsys):
    review = {"reviewer": "owner", "verdict": "inconclusive"}
    (tmp_path / "review.json").write_text(json.dumps(review))
    add = Recorder(result="review_1")
    monkeypatch.setattr(task_tool, "add_review", add)

    assert cli(monkeypatch, task_tool, "review", str(tmp_path), "attempt_2",
               str(tmp_path / "review.json")) == 0

    assert add.calls == [((tmp_path, "attempt_2", review), {})]
    assert capsys.readouterr().out == "review_1\n"


class Terminal:
    """Standard input as the review command sees it: a terminal or not, and one typed line."""

    def __init__(self, line="", terminal=True):
        self.line, self.terminal = line, terminal

    def isatty(self):
        return self.terminal

    def readline(self):
        assert self.terminal, "nothing is read without a terminal"
        return self.line


@pytest.mark.parametrize("stdin", [Terminal("attempt_2\n", terminal=False), Terminal("yes\n"),
                                   Terminal("attempt_1\n"), Terminal("")])
def test_supported_is_refused_unless_a_person_types_the_attempt(monkeypatch, tmp_path, capsys, stdin):
    (tmp_path / "review.json").write_text(json.dumps({"reviewer": "owner", "verdict": "supported"}))
    add = Recorder(result="review_1")
    monkeypatch.setattr(task_tool, "add_review", add)
    monkeypatch.setattr(sys, "stdin", stdin)

    with pytest.raises(SystemExit) as refused:
        cli(monkeypatch, task_tool, "review", str(tmp_path), "attempt_2", str(tmp_path / "review.json"))

    assert refused.value.code == 2 and add.calls == []
    assert "supported needs a person" in capsys.readouterr().err


def test_supported_is_recorded_once_a_person_types_the_attempt(monkeypatch, tmp_path, capsys):
    review = {"reviewer": "owner", "verdict": "supported"}
    (tmp_path / "review.json").write_text(json.dumps(review))
    add = Recorder(result="review_1")
    monkeypatch.setattr(task_tool, "add_review", add)
    monkeypatch.setattr(sys, "stdin", Terminal("attempt_2\n"))

    assert cli(monkeypatch, task_tool, "review", str(tmp_path), "attempt_2", str(tmp_path / "review.json")) == 0

    assert add.calls == [((tmp_path, "attempt_2", review), {})]
    assert capsys.readouterr().out == "review_1\n"


def test_recover_launch_requires_and_forwards_the_operator_reason(monkeypatch, tmp_path, capsys):
    recover = Recorder(result={"status": "failed", "request_id": "launch_1"})
    monkeypatch.setattr(task_tool, "recover_launch", recover)

    with pytest.raises(SystemExit) as refused:
        cli(monkeypatch, task_tool, "recover-launch", str(tmp_path), "launch_1")
    assert refused.value.code == 2 and recover.calls == []
    capsys.readouterr()

    assert cli(monkeypatch, task_tool, "recover-launch", str(tmp_path), "launch_1",
               "--reason", "worker host lost") == 0
    assert recover.calls == [((tmp_path, "launch_1"), {"reason": "worker host lost"})]
    assert json.loads(capsys.readouterr().out) == recover.result


def test_show_lists_the_recorded_attempts_in_name_order(monkeypatch, tmp_path, capsys):
    for name in ("attempt_2", "attempt_1"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "attempt.json").write_text(json.dumps({"id": name}))
    (tmp_path / "attempt_3").mkdir()  # no record yet: not an attempt to show
    load = Recorder(result={"goal": "g", "task_sha256": "abc"})
    monkeypatch.setattr(task_tool, "load_task", load)

    assert cli(monkeypatch, task_tool, "show", str(tmp_path)) == 0

    assert load.calls == [((tmp_path,), {})]
    assert json.loads(capsys.readouterr().out) == {
        "task": {"goal": "g", "task_sha256": "abc"},
        "attempts": [{"id": "attempt_1"}, {"id": "attempt_2"}]}


@pytest.mark.parametrize("error", [ValueError("task changed after creation"),
                                   KeyError("status"), OSError("disk unavailable")])
def test_library_errors_exit_2_with_their_reason(monkeypatch, tmp_path, capsys, error):
    monkeypatch.setattr(task_tool, "load_task", Recorder(error=error))
    with pytest.raises(SystemExit) as done:
        cli(monkeypatch, task_tool, "show", str(tmp_path))
    assert done.value.code == 2
    assert capsys.readouterr().err == f"research task: {error}\n"


def test_a_missing_spec_is_reported_before_anything_is_created(monkeypatch, tmp_path, capsys):
    create = Recorder()
    monkeypatch.setattr(task_tool, "create_task", create)
    with pytest.raises(SystemExit) as done:
        cli(monkeypatch, task_tool, "create", str(tmp_path / "absent.json"), "--repo", str(tmp_path))
    assert done.value.code == 2 and create.calls == []
    assert capsys.readouterr().err.startswith("research task: [Errno 2]")


def test_an_unexpected_error_is_not_dressed_as_a_usage_error(monkeypatch, tmp_path):
    monkeypatch.setattr(task_tool, "load_task", Recorder(error=RuntimeError("bug")))
    with pytest.raises(RuntimeError, match="bug"):
        cli(monkeypatch, task_tool, "show", str(tmp_path))


# ── python -m research_agent_harness.task_service ──────────────────────────────

@pytest.mark.parametrize("argv", [[], ["task"], ["task", "launch_1", "extra"]])
def test_the_launcher_needs_exactly_a_task_and_a_launch_id(monkeypatch, argv):
    launch = Recorder(result={"status": "complete"})
    monkeypatch.setattr(task_service, "execute_launch", launch)
    with pytest.raises(SystemExit, match="requires task directory and reserved launch ID"):
        task_service._main(argv)
    assert launch.calls == []


@pytest.mark.parametrize("status,code", [("complete", 0), ("failed", 1), ("quarantined", 1)])
def test_the_launcher_exits_on_the_launch_outcome(monkeypatch, status, code):
    launch = Recorder(result={"status": status})
    monkeypatch.setattr(task_service, "execute_launch", launch)
    assert task_service._main(["task", "launch_1"]) == code
    assert launch.calls == [(("task", "launch_1"), {})]


# ── research_agent_harness.run_cli ─────────────────────────────────────────────

def recorded_spec(tmp_path):
    spec = {"entrypoint": "evals/research_agent/smoke.py", "args": [], "seed": 42, "inputs": []}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    return spec


@pytest.mark.parametrize("status,code", [("complete", 0), ("failed", 1)])
def test_the_macos_backend_runs_the_recorded_script_runner(monkeypatch, tmp_path, capsys,
                                                           status, code):
    spec = recorded_spec(tmp_path)
    runner, docker = Recorder(result=(tmp_path / "run_1", status)), Recorder()
    monkeypatch.setattr(recorded_tool, "run_recorded_script", runner)
    monkeypatch.setattr("research_agent_harness.docker_runner.run_docker_recorded_script", docker)

    assert cli(monkeypatch, recorded_tool, str(tmp_path / "spec.json"), "--output-root",
               str(tmp_path / "runs"), "--backend", "macos", "--timeout-seconds", "30", "--repo", str(tmp_path)) == code

    assert runner.calls == [((tmp_path, spec, tmp_path / "runs"), {"timeout_seconds": 30.0, "policy": DEFAULT_REFERENCE})]
    assert docker.calls == []
    assert capsys.readouterr().out == f"{status}: {tmp_path / 'run_1'}\n"


def test_the_docker_backend_passes_its_image_and_context(monkeypatch, tmp_path, capsys):
    spec = recorded_spec(tmp_path)
    runner, docker = Recorder(), Recorder(result=(tmp_path / "run_2", "complete"))
    monkeypatch.setattr(recorded_tool, "run_recorded_script", runner)
    monkeypatch.setattr("research_agent_harness.docker_runner.run_docker_recorded_script", docker)

    assert cli(monkeypatch, recorded_tool, str(tmp_path / "spec.json"), "--output-root",
               str(tmp_path / "runs"), "--backend", "docker", "--image", "harness:local",
               "--docker-context", "colima", "--repo", str(tmp_path)) == 0

    assert runner.calls == []
    assert docker.calls == [((tmp_path, spec, tmp_path / "runs"),
                             {"timeout_seconds": None, "policy": DEFAULT_REFERENCE,
                              "image": "harness:local", "context": "colima"})]
    assert capsys.readouterr().out == f"complete: {tmp_path / 'run_2'}\n"


@pytest.mark.parametrize("platform,backend", [("darwin", "macos"), ("linux", "docker")])
def test_the_default_backend_follows_the_host(monkeypatch, tmp_path, platform, backend):
    recorded_spec(tmp_path)
    runner = Recorder(result=(tmp_path / "run", "complete"))
    docker = Recorder(result=(tmp_path / "run", "complete"))
    monkeypatch.setattr(recorded_tool, "run_recorded_script", runner)
    monkeypatch.setattr("research_agent_harness.docker_runner.run_docker_recorded_script", docker)
    # main() reads only sys.platform; the process-wide value is left alone.
    monkeypatch.setattr(recorded_tool, "sys", SimpleNamespace(platform=platform))

    cli(monkeypatch, recorded_tool, str(tmp_path / "spec.json"), "--output-root", str(tmp_path), "--repo", str(tmp_path))

    assert (len(runner.calls), len(docker.calls)) == ((1, 0) if backend == "macos" else (0, 1))


# ── research_agent_harness.eval_cli (the real, deterministic grader) ───────────

def test_prepare_exports_answer_free_packets(monkeypatch, tmp_path, capsys):
    packets = tmp_path / "packets"
    assert cli(monkeypatch, eval_tool, "--dataset", str(DATASET), "prepare", str(packets), "--model", "declared",
               "--context-variant", "baseline", "--token-budget-per-case", "1000") == 0

    assert capsys.readouterr().out == f"{packets}\n"
    cases = sorted(packets.glob("case_*.json"))
    assert len(cases) == len(load_dataset(DATASET)["cases"])
    assert all("expected" not in json.loads(path.read_text()) for path in cases)
    template = json.loads((packets / "responses.json").read_text())
    assert template["configuration"] == {"model": "declared", "context_variant": "baseline",
                                         "token_budget_per_case": 1000}


def score_file(tmp_path, name, submission):
    path = tmp_path / name
    path.write_text(json.dumps(submission))
    return path


def test_score_and_compare_write_their_results_once(monkeypatch, tmp_path, capsys):
    dataset = load_dataset(DATASET)
    full = reference_submission(dataset)
    short = dict(full, responses=full["responses"][1:])
    dropped = full["responses"][0]["case_id"]

    for name, submission in (("full", full), ("short", short)):
        assert cli(monkeypatch, eval_tool, "--dataset", str(DATASET), "score", str(score_file(tmp_path, name, submission)),
                   "--output", str(tmp_path / f"{name}.score.json")) == 0
        written = json.loads((tmp_path / f"{name}.score.json").read_text())
        assert json.loads(capsys.readouterr().out) == written
    assert json.loads((tmp_path / "full.score.json").read_text())["passed"] == len(dataset["cases"])

    compare = ["compare", str(tmp_path / "full.score.json"), str(tmp_path / "short.score.json"),
               "--output", str(tmp_path / "compare.json")]
    assert cli(monkeypatch, eval_tool, "--dataset", str(DATASET), *compare) == 0
    result = json.loads((tmp_path / "compare.json").read_text())
    assert (result["regressed"], result["improved"]) == ([dropped], [])
    capsys.readouterr()

    before = (tmp_path / "compare.json").read_bytes()
    with pytest.raises(SystemExit) as done:
        cli(monkeypatch, eval_tool, "--dataset", str(DATASET), *compare)
    assert done.value.code == 2
    assert capsys.readouterr().err == (
        "agent eval: output exists; choose a new path to retain comparison history\n")
    assert (tmp_path / "compare.json").read_bytes() == before


def broken_inputs(tmp_path):
    dataset = load_dataset(DATASET)
    score = {"dataset_sha256": "x", "evaluator_sha256": "y", "split": "s", "cases": [],
             "exact_pass_rate": 1.0}
    return {
        "ValueError": ["score", str(score_file(tmp_path, "other.json", dict(
            reference_submission(dataset), dataset_sha256="0" * 64)))],
        "OSError": ["score", str(tmp_path / "absent.json")],
        "KeyError": ["compare", str(score_file(tmp_path, "a.json", score)),
                     str(score_file(tmp_path, "b.json", {"split": "s"}))],
        "TypeError": ["compare", str(score_file(tmp_path, "c.json", dict(score, configuration=[]))),
                      str(score_file(tmp_path, "d.json", dict(score, configuration=[])))],
    }


@pytest.mark.parametrize("kind", ["ValueError", "OSError", "KeyError", "TypeError"])
def test_grading_errors_exit_2_and_write_nothing(monkeypatch, tmp_path, capsys, kind):
    argv = broken_inputs(tmp_path)[kind]
    with pytest.raises(SystemExit) as done:
        cli(monkeypatch, eval_tool, "--dataset", str(DATASET), *argv, "--output", str(tmp_path / "result.json"))
    assert done.value.code == 2
    assert capsys.readouterr().err.startswith("agent eval: ")
    assert not (tmp_path / "result.json").exists()


def test_a_dataset_with_repeated_cases_is_refused(monkeypatch, tmp_path, capsys):
    (tmp_path / "cases.json").write_text(json.dumps({"cases": [{"case_id": "a"},
                                                               {"case_id": "a"}]}))
    with pytest.raises(SystemExit) as done:
        cli(monkeypatch, eval_tool, "--dataset", str(tmp_path / "cases.json"), "prepare",
            str(tmp_path / "packets"), "--model", "m", "--context-variant", "v",
            "--token-budget-per-case", "1")
    assert done.value.code == 2
    assert capsys.readouterr().err == "agent eval: dataset requires unique, nonempty cases\n"
