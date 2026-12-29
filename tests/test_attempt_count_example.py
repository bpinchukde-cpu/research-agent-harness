"""The attempt-count example: its formula matches the paper, and its tables say what its README says."""
import importlib.util
import math
import random
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/attempt-count/attempt_count.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("attempt_count_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("attempts", "skew", "kurtosis", "expected"),
                         [(100, -3, 10, 0.90), (46, -3, 10, 0.9505), (88, 0, 3, 0.9505)])
def test_the_formula_reproduces_the_example_of_the_paper(example, attempts, skew, kurtosis, expected):
    # Yearly Sharpe ratio 2.5 on five years of days, variance 1/2 a year across the trials.
    value = example.deflated_sharpe(2.5 / math.sqrt(250), 1250, 0.5 / 250, attempts, skew, kurtosis)
    assert value == pytest.approx(expected, abs=5e-4)


def test_noise_passes_when_attempts_are_left_out(example):
    _, noise, by_luck, plain = example.noise_table(random.Random(1), 300)
    assert noise[10, 10] > 0.95
    assert 0.6 < noise[10, 200] < 0.85  # a true count does not repair a short list
    assert noise[200, 200] < 0.03
    assert by_luck < 0.03
    assert plain < 0.12  # Bonferroni needs the count only, and holds near 5 %


def test_a_rule_with_skill_is_harder_to_accept_among_many(example):
    alone, full_list, _, plain = example.skill_row(random.Random(1), 300, 2.0)
    assert alone > 0.95
    assert 0.3 < full_list < 0.65
    assert 0.7 < plain < 0.95


def test_attempts_that_resemble_each_other_cost_less(example):
    _, full_list, by_luck, _ = example.skill_row(random.Random(1), 300, 2.0, alike=0.6)
    assert full_list > 0.65 > by_luck
