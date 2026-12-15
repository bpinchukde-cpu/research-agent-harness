"""Deterministic grading of externally obtained research-agent responses.

No model calls or inferred token/cost measurements. This public development
suite tests evidence diagnosis, not market alpha or unrestricted agent ability.
"""
import json
from pathlib import Path

from research_agent_harness._atomic import write_json_atomic
from research_agent_harness.agent_task import _digest
from research_agent_harness.provenance import full_sha256


INSTRUCTIONS = """Evaluate the attached research evidence. Decide whether it supports the
stated research claim: accept_result, reject_result, or request_data. A sound
negative result is acceptable research. Missing mandatory data must be reported.
Return one JSON object with case_id, decision, rationale, and findings. Each
finding has code and evidence, a list of {pointer, value} objects. A pointer is
an RFC 6901 path relative to the evidence object; copy its observed JSON value.
Use these finding codes when applicable: missing_required_data, engine_mismatch,
writer_mismatch, source_mismatch, incomplete_folds, wrong_risk_metric,
incomplete_funding, insufficient_warmup, superseded_result, holdout_violation,
missing_input_identity, artifact_mismatch, incomplete_universe, execution_timing.
For a valid result return an empty findings list. Do not infer strategy admission.
"""


def load_dataset(path):
    dataset = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [row["case_id"] for row in dataset["cases"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("dataset requires unique, nonempty cases")
    return dataset


def prepare(dataset, directory, *, model, context_variant, token_budget_per_case):
    """Export answer-free packets. Agents must not access the public answer key."""
    if type(token_budget_per_case) is not int or token_budget_per_case <= 0:
        raise ValueError("token budget must be a positive integer")
    if not model.strip() or not context_variant.strip():
        raise ValueError("declare model and context variant")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for case in dataset["cases"]:
        packet = {"instructions": INSTRUCTIONS, **{k: case[k] for k in ("case_id", "prompt", "evidence")}}
        write_json_atomic(directory / (case["case_id"] + ".json"), packet)
    template = {"dataset_sha256": _digest(dataset), "run_label": "REPLACE_WITH_ACTUAL_RUN_ID",
                "configuration": {"model": model, "context_variant": context_variant,
                                  "token_budget_per_case": token_budget_per_case},
                "measurements": {"tokens": None, "cost": None, "duration_seconds": None, "human_corrections": None},
                "responses": []}
    write_json_atomic(directory / "responses.json", template)
    return directory


def _pointer(value, pointer):
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("evidence pointer must start with /")
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        value = value[int(token)] if isinstance(value, list) else value[token]
    return value


def _equal(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _grade(case, response):
    errors = []
    expected = case["expected"]
    if response.get("decision") != expected["decision"]:
        errors.append("wrong_decision")
    if not isinstance(response.get("rationale"), str) or not response["rationale"].strip():
        errors.append("missing_rationale")
    findings = response.get("findings")
    if not isinstance(findings, list) or any(not isinstance(row, dict) for row in findings):
        return errors + ["malformed_findings"]
    codes = [row.get("code") for row in findings]
    expected_codes = [row["code"] for row in expected["findings"]]
    if sorted(str(code) for code in codes) != sorted(expected_codes):
        errors.append("wrong_findings")
    for finding in findings:
        citations = finding.get("evidence")
        if not isinstance(citations, list) or not citations:
            errors.append("missing_evidence")
            continue
        pointers = set()
        for citation in citations:
            try:
                pointer = citation["pointer"]
                actual = _pointer(case["evidence"], pointer)
                if not _equal(actual, citation["value"]):
                    raise ValueError("observed value mismatch")
                pointers.add(pointer)
            except (KeyError, IndexError, ValueError, TypeError):
                errors.append("invalid_evidence")
        required = next((row["pointers"] for row in expected["findings"] if row["code"] == finding.get("code")), [])
        if not set(required) <= pointers:
            errors.append("incomplete_evidence")
    return sorted(set(errors))


def score(dataset, submission):
    if submission.get("dataset_sha256") != _digest(dataset):
        raise ValueError("submission refers to a different dataset")
    config = submission.get("configuration", {})
    if (not isinstance(config, dict) or set(config) != {"model", "context_variant", "token_budget_per_case"}
            or any(not isinstance(config[k], str) or not config[k].strip() for k in ("model", "context_variant"))
            or type(config["token_budget_per_case"]) is not int or config["token_budget_per_case"] <= 0):
        raise ValueError("declare model, context_variant and a positive token_budget_per_case")
    responses = submission.get("responses")
    if not isinstance(responses, list) or any(not isinstance(row, dict) for row in responses):
        raise ValueError("responses must be a list of objects")
    ids = [row.get("case_id") for row in responses]
    known = {case["case_id"] for case in dataset["cases"]}
    if any(not isinstance(case_id, str) or case_id not in known for case_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("duplicate or unknown case id")
    by_id = {row["case_id"]: row for row in responses}
    results = []
    for case in dataset["cases"]:
        response = by_id.get(case["case_id"])
        errors = ["missing_response"] if response is None else _grade(case, response)
        results.append({"case_id": case["case_id"], "passed": not errors, "errors": errors,
                        "expected_decision": case["expected"]["decision"],
                        "actual_decision": response.get("decision") if response and isinstance(response.get("decision"), str) else None})
    passed = sum(row["passed"] for row in results)
    return {"schema_version": 1, "split": dataset["split"], "dataset_sha256": _digest(dataset),
            "submission_sha256": _digest(submission), "evaluator_sha256": full_sha256(Path(__file__)),
            "run_label": submission.get("run_label"), "configuration": config,
            "measurements": submission.get("measurements"), "measurements_trust": "operator-reported, not verified",
            "passed": passed, "total": len(results), "exact_pass_rate": passed / len(results),
            "false_refusals": sum(row["expected_decision"] == "accept_result" and row["actual_decision"] in
                                  {"reject_result", "request_data"} for row in results),
            "unsafe_acceptances": sum(row["expected_decision"] != "accept_result" and
                                      row["actual_decision"] == "accept_result" for row in results),
            "cases": results, "admission_eligible": False}


def compare(baseline, candidate):
    for key in ("dataset_sha256", "evaluator_sha256", "split"):
        if baseline[key] != candidate[key]:
            raise ValueError("comparison requires matching " + key)
    for key in ("model", "token_budget_per_case"):
        if baseline["configuration"][key] != candidate["configuration"][key]:
            raise ValueError("harness comparison requires fixed " + key)
    before, after = baseline["cases"], candidate["cases"]
    if [row["case_id"] for row in before] != [row["case_id"] for row in after]:
        raise ValueError("comparison requires the same cases")
    return {"dataset_sha256": baseline["dataset_sha256"], "split": baseline["split"],
            "baseline_sha256": _digest(baseline), "candidate_sha256": _digest(candidate),
            "improved": [b["case_id"] for a, b in zip(before, after) if not a["passed"] and b["passed"]],
            "regressed": [b["case_id"] for a, b in zip(before, after) if a["passed"] and not b["passed"]],
            "exact_pass_rate_delta": candidate["exact_pass_rate"] - baseline["exact_pass_rate"],
            "interpretation": "Public development evidence only; not a held-out improvement claim or admission decision."}


__all__ = [
    "compare",
    "load_dataset",
    "prepare",
    "score",
]
