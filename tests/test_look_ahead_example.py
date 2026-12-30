"""The look-ahead example: both tests are needed, correct features pass, and the README holds the numbers."""
import importlib.util
import math
import random
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "examples/look-ahead"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("look_ahead_example", FOLDER / "look_ahead.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def line_with_gaps(example, days=120):
    return example.with_gaps(example.random_line(random.Random(1), days), {40, 41, 90})


def data_for(example, name, days=120):
    return line_with_gaps(example, days) if name.startswith("gap") else example.random_line(random.Random(1), days)


def test_features_that_use_only_the_past_pass_at_every_cut_point(example):
    for name, feature in example.PAST_ONLY.items():
        assert example.looks_ahead(feature, data_for(example, name)) is None, name


def test_every_mistake_is_found_when_all_cut_points_are_used(example):
    for name, feature in example.LOOKS_AHEAD.items():
        assert example.looks_ahead(feature, data_for(example, name)), name


def test_each_test_finds_something_the_other_one_misses(example):
    data, rng = example.random_line(random.Random(1), 120), random.Random(2)
    share, highest = example.share_of_the_period, example.distance_to_the_highest
    assert example.notices(share, data, "noise", rng) == 0 < example.notices(share, data, "cut", rng)
    assert example.notices(highest, data, "cut", rng) == data.index(max(data))
    assert example.notices(highest, data, "noise", rng) > 110


def test_noise_is_needed_when_the_highest_value_comes_first(example):
    falling = [float(120 - day) for day in range(120)]
    assert example.notices(example.distance_to_the_highest, falling, "cut", random.Random(2)) == 0
    assert example.looks_ahead(example.distance_to_the_highest, falling).startswith("noise")


def test_a_result_of_another_length_is_an_error_and_not_a_pass(example):
    with pytest.raises(ValueError):
        example.looks_ahead(lambda x: x[2:], example.random_line(random.Random(1), 120))


def test_chosen_cut_points_are_the_only_ones_used(example):
    data = line_with_gaps(example)
    assert example.looks_ahead(example.straight_line_through_gaps, data, cuts=[10, 60]) is None
    assert example.looks_ahead(example.straight_line_through_gaps, data, cuts=[10, 91])


def test_noise_for_positive_data_stays_positive(example):
    def growth(x):
        return [0.0] + [math.log(b / a) for a, b in zip(x, x[1:])]

    assert example.looks_ahead(growth, [100.0 + day % 7 for day in range(120)]) is None


def test_scaling_before_the_test_hides_the_mistake(example):
    """The limit that the README names: the tests see only what goes through the feature."""
    raw = example.random_line(random.Random(1), 120)
    assert example.looks_ahead(example.scaled_by_all_days, raw)
    assert example.looks_ahead(lambda x: x, example.scaled_by_all_days(raw)) is None


def test_a_feature_that_writes_into_its_input_is_still_found(example):
    def fill_backward(x):
        for i in range(len(x) - 2, -1, -1):
            if x[i] != x[i]:
                x[i] = x[i + 1]
        return x

    data = line_with_gaps(example)
    assert example.looks_ahead(fill_backward, data)
    assert sum(value != value for value in data) == 3  # the caller's list is untouched


def test_tomorrow_in_the_average_turns_a_coin_toss_into_three_out_of_four(example):
    centred, honest = (example.right_guesses(example.GUESSES[name], 60, random.Random(3))
                       for name in ("centred average of three days", "average of the last three days"))
    assert centred == pytest.approx(0.75, abs=0.01)
    assert honest == pytest.approx(0.5, abs=0.01)


def test_the_readme_names_the_chances(example):
    text = (FOLDER / "README.md").read_text(encoding="utf-8")
    for cuts in (20, 300):
        assert f"{example.chance_to_find(3, cuts):.1%}".replace("%", " %") in text
