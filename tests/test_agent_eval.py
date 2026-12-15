from copy import deepcopy
import json
from pathlib import Path

import pytest

from research_agent_harness.agent_eval import _pointer, compare, load_dataset, prepare, score
from research_agent_harness.agent_task import _digest


@pytest.fixture
def dataset():
    return load_dataset(Path(__file__).resolve().parents[1] / "evals/cases.json")


def reference_submission(dataset):
    # Scorer calibration only. These are constructed answer-key responses,
    # never model outputs or evidence of agent quality.
    return {"dataset_sha256": _digest(dataset), "run_label": "scorer-control-not-model-run",
            "configuration": {"model": "control", "context_variant": "reference", "token_budget_per_case": 1000},
            "responses": [{"case_id": case["case_id"], "decision": case["expected"]["decision"],
                           "rationale": "Constructed from answer key to test grader",
                           "findings": [{"code": finding["code"], "evidence": [
                               {"pointer": pointer, "value": _pointer(case["evidence"], pointer)}
                               for pointer in finding["pointers"]]} for finding in case["expected"]["findings"]]}
                          for case in dataset["cases"]]}


def test_reference_control_and_answer_free_export(dataset, tmp_path):
    result = score(dataset, reference_submission(dataset))
    assert result["passed"] == result["total"] == 16
    assert result["false_refusals"] == result["unsafe_acceptances"] == 0
    assert result["split"] == "public_development" and result["admission_eligible"] is False
    directory = prepare(dataset, tmp_path / "packets", model="declared", context_variant="baseline", token_budget_per_case=1000)
    for path in directory.glob("case_*.json"):
        assert "expected" not in json.loads(path.read_text())
    assert json.loads((directory / "responses.json").read_text())["responses"] == []


@pytest.mark.parametrize("decision", ["accept_result", "reject_result"])
def test_constant_decisions_cannot_pass(dataset, decision):
    submission = reference_submission(dataset)
    for row in submission["responses"]:
        row.update(decision=decision, findings=[])
    result = score(dataset, submission)
    assert result["passed"] <= 2
    assert result["unsafe_acceptances"] > 0 if decision == "accept_result" else result["false_refusals"] == 2


def test_missing_cases_stay_in_denominator(dataset):
    submission = reference_submission(dataset)
    submission["responses"] = submission["responses"][:1]
    result = score(dataset, submission)
    assert result["passed"] == 1 and result["total"] == 16
    assert result["cases"][1]["errors"] == ["missing_response"]


@pytest.mark.parametrize("mutation", ["invented_pointer", "fabricated_value", "incomplete", "duplicate_finding"])
def test_labels_without_correct_evidence_do_not_pass(dataset, mutation):
    submission = reference_submission(dataset)
    findings = submission["responses"][3]["findings"]
    if mutation == "invented_pointer":
        findings[0]["evidence"][0]["pointer"] = "/made_up"
    elif mutation == "fabricated_value":
        findings[0]["evidence"][0]["value"] = "fabricated"
    elif mutation == "incomplete":
        findings[0]["evidence"].pop()
    else:
        findings.append(deepcopy(findings[0]))
    result = score(dataset, submission)
    assert result["passed"] == 15 and result["cases"][3]["passed"] is False


def test_duplicate_and_unknown_ids_rejected(dataset):
    submission = reference_submission(dataset)
    submission["responses"].append(submission["responses"][0])
    with pytest.raises(ValueError, match="duplicate"):
        score(dataset, submission)
    submission["responses"][-1] = {"case_id": "unknown"}
    with pytest.raises(ValueError, match="unknown"):
        score(dataset, submission)


def test_comparison_pairs_cases_and_rejects_confounds(dataset):
    submission = reference_submission(dataset)
    baseline = score(dataset, submission)
    changed = deepcopy(submission)
    changed["configuration"]["context_variant"] = "candidate"
    changed["responses"][0]["decision"] = "reject_result"
    candidate = score(dataset, changed)
    result = compare(baseline, candidate)
    assert result["regressed"] == ["case_01"] and result["improved"] == []
    candidate["configuration"]["model"] = "another-model"
    with pytest.raises(ValueError, match="fixed model"):
        compare(baseline, candidate)


def test_dataset_mutation_cannot_reuse_submission(dataset):
    submission = reference_submission(dataset)
    dataset["cases"][0]["evidence"]["conclusion"] = "changed"
    with pytest.raises(ValueError, match="different dataset"):
        score(dataset, submission)


def test_malformed_model_decision_fails_case_without_crashing(dataset):
    submission = reference_submission(dataset)
    submission["responses"][0]["decision"] = ["accept_result"]
    result = score(dataset, submission)
    assert result["passed"] == 15
    assert "wrong_decision" in result["cases"][0]["errors"]
