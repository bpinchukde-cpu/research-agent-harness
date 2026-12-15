"""Agent-eval grader: every refusal and every per-case error code, one at a time."""
from __future__ import annotations

import json
from copy import deepcopy

import pytest

from research_agent_harness.agent_eval import _pointer, compare, load_dataset, prepare, score
from test_agent_eval import dataset as saved_dataset
from test_agent_eval import reference_submission

dataset = saved_dataset


@pytest.mark.parametrize("cases", [[], [{"case_id": "a"}, {"case_id": "a"}]])
def test_a_dataset_needs_unique_nonempty_cases(tmp_path, cases):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"split": "x", "cases": cases}))
    with pytest.raises(ValueError, match="unique, nonempty cases"):
        load_dataset(path)


@pytest.mark.parametrize("budget", [0, -5, 1.5, True, "1000"])
def test_prepare_refuses_a_budget_that_is_not_a_positive_integer(dataset, tmp_path, budget):
    with pytest.raises(ValueError, match="token budget must be a positive integer"):
        prepare(dataset, tmp_path / "p", model="m", context_variant="c", token_budget_per_case=budget)
    assert not (tmp_path / "p").exists()


@pytest.mark.parametrize("model, variant", [(" ", "c"), ("m", "")])
def test_prepare_refuses_an_undeclared_model_or_variant(dataset, tmp_path, model, variant):
    with pytest.raises(ValueError, match="declare model and context variant"):
        prepare(dataset, tmp_path / "p", model=model, context_variant=variant,
                token_budget_per_case=100)


@pytest.mark.parametrize("pointer", ["conclusion", "", None, 3])
def test_a_pointer_must_start_with_a_slash(pointer):
    with pytest.raises(ValueError, match="evidence pointer must start with /"):
        _pointer({"conclusion": "x"}, pointer)


def test_pointer_follows_rfc6901_escapes_and_list_indices():
    value = {"a/b": {"m~n": [10, {"k": "v"}]}, "~1": "tilde-one", "/": "slash"}
    assert _pointer(value, "/a~1b/m~0n/1/k") == "v"
    assert _pointer(value, "/a~1b/m~0n/0") == 10
    # "~01" is the key "~1", not "/": "~1" must be decoded before "~0".
    assert _pointer(value, "/~01") == "tilde-one"


# ── per-case error codes ───────────────────────────────────────────────────────

def _case_errors(dataset, index, mutate):
    submission = reference_submission(dataset)
    mutate(submission["responses"][index])
    result = score(dataset, submission)
    others = [row for i, row in enumerate(result["cases"]) if i != index]
    assert all(row["passed"] for row in others)
    return result["cases"][index]["errors"]


def _with_findings(dataset):
    return next(i for i, case in enumerate(dataset["cases"]) if case["expected"]["findings"])


@pytest.mark.parametrize("rationale", [None, "   ", 3])
def test_a_response_without_a_rationale_fails(dataset, rationale):
    assert _case_errors(dataset, 0, lambda r: r.update(rationale=rationale)) == ["missing_rationale"]


@pytest.mark.parametrize("findings", [None, "none", [{"code": "x"}, "not a finding"]])
def test_malformed_findings_fail_without_grading_further(dataset, findings):
    assert _case_errors(dataset, 0, lambda r: r.update(findings=findings)) == ["malformed_findings"]


@pytest.mark.parametrize("citations", [None, [], "pointer"])
def test_a_finding_without_evidence_fails(dataset, citations):
    index = _with_findings(dataset)
    errors = _case_errors(dataset, index, lambda r: r["findings"][0].update(evidence=citations))
    # The finding is skipped after this error: no second complaint about its pointers.
    assert errors == ["missing_evidence"]


# ── submission refusals ────────────────────────────────────────────────────────

@pytest.mark.parametrize("mutate", [
    lambda c: c.pop("model"),
    lambda c: c.update(extra=1),
    lambda c: c.update(model=" "),
    lambda c: c.update(context_variant=None),
    lambda c: c.update(token_budget_per_case=0),
    lambda c: c.update(token_budget_per_case=True),
])
def test_score_refuses_an_undeclared_configuration(dataset, mutate):
    submission = reference_submission(dataset)
    mutate(submission["configuration"])
    with pytest.raises(ValueError, match="declare model, context_variant and a positive"):
        score(dataset, submission)


def test_score_refuses_a_non_mapping_configuration(dataset):
    submission = reference_submission(dataset)
    submission["configuration"] = ["control"]
    with pytest.raises(ValueError, match="declare model, context_variant"):
        score(dataset, submission)


@pytest.mark.parametrize("responses", [None, {"case_01": {}}, [["case_01"]]])
def test_score_refuses_responses_that_are_not_a_list_of_objects(dataset, responses):
    submission = reference_submission(dataset)
    submission["responses"] = responses
    with pytest.raises(ValueError, match="responses must be a list of objects"):
        score(dataset, submission)


# ── comparison refusals ────────────────────────────────────────────────────────

@pytest.mark.parametrize("key", ["dataset_sha256", "evaluator_sha256", "split"])
def test_compare_refuses_results_from_different_suites(dataset, key):
    baseline = score(dataset, reference_submission(dataset))
    candidate = deepcopy(baseline)
    candidate[key] = "other"
    with pytest.raises(ValueError, match="comparison requires matching " + key):
        compare(baseline, candidate)


def test_compare_refuses_a_different_token_budget(dataset):
    baseline = score(dataset, reference_submission(dataset))
    candidate = deepcopy(baseline)
    candidate["configuration"]["token_budget_per_case"] = 2000
    with pytest.raises(ValueError, match="fixed token_budget_per_case"):
        compare(baseline, candidate)


def test_compare_refuses_results_over_different_cases(dataset):
    baseline = score(dataset, reference_submission(dataset))
    candidate = deepcopy(baseline)
    candidate["cases"] = candidate["cases"][::-1]
    with pytest.raises(ValueError, match="comparison requires the same cases"):
        compare(baseline, candidate)
